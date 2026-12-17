"""Scarica da ERA5 vento e umidita' in quota e li scrive negli array nuovi dello store in quota.

`u`/`v` a 850 e 700 hPa e `q` a 850 hPa vanno in `u850 v850 q850 u700 v700` di
`era5_slots_g_6h_quota.zarr`, creati vuoti da `costruisci_store_quota.py`. `q` a 700 hPa arriva con
la stessa richiesta e serve solo a controllare l'allineamento contro il `q700` gia' nello store
(stessi slot entro l'impacchettamento GRIB, scarto molto piu' grande spostandosi di uno slot); poi
si scarta.

Richieste a `reanalysis-era5-pressure-levels` di `--mesi-per-richiesta` mesi consecutivi, o di
`--anni-per-richiesta` anni interi consecutivi (744 campi al mese, 8760 all'anno; il limite del
CDS e' 60000 per richiesta, endpoint /costing il 03/11/2026), UNA ALLA VOLTA in coda: dal
22/10/2026 ECMWF disattiva gli account che inviano richieste in parallelo. Quando una richiesta e'
pronta si invia la successiva e si scarica la prima mentre l'altra aspetta in coda; il download
riprende con Range dopo una connessione caduta. `--prima-dal` porta avanti le richieste da quel
mese in poi. Un thread scarica finche' sul disco restano al piu' `--anticipo` mesi da ingerire; il
thread principale aspetta che la memoria impegnata scenda sotto `--soglia-memoria`, decodifica
con eccodes, controlla griglia e istanti contro lo store, valori finiti e plausibili e
l'allineamento di q700, scrive per regione sull'asse degli slot, rilegge e cancella il GRIB.

Ripartibile: manifest `<store>_manifest.json` con lo stato di ogni mese (richiesto, scaricato,
controllato, verificato), lo SHA-256 del GRIB e l'ID della richiesta in corso, che alla
ripartenza si riprende invece di inviarne un'altra. Si ferma con il file `<manifest>.ferma`, sotto
`--disco-minimo-gb` di disco libero o se gli array in quota superano `--budget-gb`; si riparte
rilanciando lo stesso comando.

Uso (dalla radice del progetto, con `OPENBLAS_NUM_THREADS=1`):
    python scripts/scarica_quota_era5.py --prova
    python scripts/scarica_quota_era5.py --solo-scaricamento --mesi 2002-01 2002-07
    python scripts/scarica_quota_era5.py --misura-keepbits 6 7 8 9 10 11 12 --mesi 2002-01 2002-07
    python scripts/scarica_quota_era5.py
"""

from __future__ import annotations

import argparse
import calendar
import ctypes
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from costruisci_store_quota import (
    CAMPI_QUOTA,
    DESTINAZIONE,
    codec_quota,
    con_ripetizioni,
    percorso_registro,
    scrivi_json,
    sha256_file,
)

from dwf.data.download import PRESSURE_DATASET, scarica_con_ripresa
from dwf.variables import pressure_variable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Fuori da OneDrive: ogni GRIB (~150 MB al mese) vive poco e non va sincronizzato.
CARTELLA_GRIB = Path(tempfile.gettempdir()) / "dwf_raw_quota_era5"
CONTROLLO_Q700 = "q700"
# Nome interno -> (short name GRIB, livello): i cinque campi nuovi piu' il controllo.
CAMPI_GRIB: dict[str, tuple[str, int]] = {
    nome: (pressure_variable(variabile).short_name, livello)
    for nome, (variabile, livello) in {
        **CAMPI_QUOTA, CONTROLLO_Q700: ("specific_humidity", 700),
    }.items()
}
VARIABILI_CDS = sorted({variabile for variabile, _ in CAMPI_QUOTA.values()})
LIVELLI_CDS = sorted({livello for _, livello in CAMPI_QUOTA.values()})
SOGLIA_MEMORIA = 90.0
DISCO_MINIMO_GB = 20.0
BUDGET_GB = 18.0
# Un anno per richiesta (8760 campi, ~1,8 GB): con la coda del CDS piena (03/11/2026, ~8500
# richieste in attesa) pesa l'attesa per richiesta, non la dimensione.
MESI_PER_RICHIESTA = 12
# Anni interi per richiesta: la coda del CDS (2-6 ore il 15-17/12/2026) pesa per richiesta. Quattro
# anni sono 35040 campi e ~7,4 GB di GRIB sul disco finche' non sono ingeriti.
ANNI_PER_RICHIESTA = 4
LIMITE_CAMPI_CDS = 60000
# Mesi scaricati e non ancora ingeriti (~150 MB l'uno): lo scaricamento prosegue mentre
# l'ingestione aspetta la memoria, per esempio durante un addestramento.
ANTICIPO = 24
VENTO_MASSIMO = 120.0
UMIDITA_MASSIMA = 0.04
TENTATIVI = 3
ATTESE_RIPROVA_S = (600, 1800)
PAUSA_S = 30
PAUSA_MEMORIA_S = 60
MB_PER_MESE = 160.0


class ErroreDati(RuntimeError):
    """Il GRIB non e' coerente con lo store: niente si scrive."""


class Fermata(RuntimeError):
    """Arresto ordinato: file `.ferma`, disco, budget o errore del CDS."""


# --------------------------------------------------------------------------- #
# Asse dello store, mesi e richieste
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Griglia:
    """Latitudini decrescenti e longitudini crescenti dello store."""

    latitudini: np.ndarray
    longitudini: np.ndarray

    @property
    def forma(self) -> tuple[int, int]:
        return len(self.latitudini), len(self.longitudini)

    @property
    def area(self) -> list[float]:
        """Area CDS: [nord, ovest, sud, est]."""
        return [float(self.latitudini[0]), float(self.longitudini[0]),
                float(self.latitudini[-1]), float(self.longitudini[-1])]


@dataclass(frozen=True)
class Mese:
    """Gli slot di un mese: posizioni contigue nello store e istanti in minuti dall'epoca."""

    chiave: str
    anno: int
    mese: int
    giorni: tuple[int, ...]
    ore: tuple[int, ...]
    inizio: int
    fine: int
    minuti: tuple[int, ...]

    @property
    def completo(self) -> bool:
        """Tutti i giorni del mese di calendario."""
        return len(self.giorni) == calendar.monthrange(self.anno, self.mese)[1]


@dataclass(frozen=True)
class Richiesta:
    """Una richiesta al CDS, un solo GRIB: mesi consecutivi dello stesso anno o anni interi."""

    mesi: tuple[Mese, ...]

    @property
    def nome(self) -> str:
        primo, ultimo = self.mesi[0].chiave, self.mesi[-1].chiave
        return primo if primo == ultimo else f"{primo}_{ultimo}"

    def grib(self, cartella: Path) -> Path:
        return cartella / f"quota_{self.nome}.grib"


def minuti_da_epoca(tempi: np.ndarray) -> np.ndarray:
    return np.asarray(tempi).astype("datetime64[m]").astype(np.int64)


def mesi_dello_store(tempi: np.ndarray) -> list[Mese]:
    """Raggruppa l'asse degli slot per mese; ogni mese deve essere giorni x ore completo."""
    minuti = minuti_da_epoca(tempi)
    if len(minuti) == 0 or not (np.diff(minuti) > 0).all():
        raise ErroreDati("Asse degli slot vuoto o non strettamente crescente")
    giorni = np.asarray(tempi).astype("datetime64[D]")
    mesi_calendario = np.asarray(tempi).astype("datetime64[M]")
    confini = np.flatnonzero(np.diff(mesi_calendario.astype(np.int64))) + 1
    risultato: list[Mese] = []
    for inizio, fine in zip(np.r_[0, confini], np.r_[confini, len(minuti)], strict=True):
        etichetta = str(mesi_calendario[inizio])
        anno, mese = (int(parte) for parte in etichetta.split("-"))
        giorni_mese = sorted({int(str(giorno)[8:10]) for giorno in giorni[inizio:fine]})
        ore = sorted({int((valore // 60) % 24) for valore in minuti[inizio:fine]})
        if fine - inizio != len(giorni_mese) * len(ore):
            raise ErroreDati(f"{etichetta}: {fine - inizio} slot, attesi giorni x ore")
        risultato.append(Mese(
            chiave=etichetta, anno=anno, mese=mese, giorni=tuple(giorni_mese), ore=tuple(ore),
            inizio=int(inizio), fine=int(fine),
            minuti=tuple(int(valore) for valore in minuti[inizio:fine]),
        ))
    return risultato


def anni_interi(gruppo: list[Mese]) -> bool:
    """Anni di calendario consecutivi e completi, con le stesse ore."""
    return (
        len(gruppo) % 12 == 0 and all(mese.completo for mese in gruppo)
        and all(mese.ore == gruppo[0].ore for mese in gruppo)
        and [(mese.anno, mese.mese) for mese in gruppo] == [
            (gruppo[0].anno + posizione // 12, posizione % 12 + 1)
            for posizione in range(len(gruppo))
        ]
    )


def raggruppa_richieste(
    mesi: list[Mese], per_richiesta: int, anni_per_richiesta: int = 1,
) -> list[Richiesta]:
    """Mesi consecutivi dello stesso anno, al massimo `per_richiesta`; un mese parziale da solo.
    Poi gli anni interi consecutivi si uniscono, al massimo `anni_per_richiesta`.

    Il CDS restituisce il prodotto anni x mesi x giorni x ore: un mese parziale in un gruppo
    porterebbe con se' giorni non richiesti negli altri mesi, un anno incompleto mesi non richiesti
    negli altri anni.
    """
    gruppi = _raggruppa_nell_anno(mesi, per_richiesta)
    uniti: list[list[Mese]] = []
    for gruppo in gruppi:
        ultimo = uniti[-1] if uniti else None
        if (
            ultimo is not None and len(ultimo) // 12 < anni_per_richiesta
            and anni_interi(ultimo) and anni_interi(gruppo)
            and ultimo[-1].anno + 1 == gruppo[0].anno and ultimo[-1].ore == gruppo[0].ore
        ):
            ultimo.extend(gruppo)
        else:
            uniti.append(list(gruppo))
    campi_per_slot = len(VARIABILI_CDS) * len(LIVELLI_CDS)
    for gruppo in uniti:
        campi = campi_per_slot * sum(mese.fine - mese.inizio for mese in gruppo)
        if campi > LIMITE_CAMPI_CDS:
            raise ValueError(
                f"{gruppo[0].chiave}..{gruppo[-1].chiave}: {campi} campi, oltre il limite CDS "
                f"di {LIMITE_CAMPI_CDS}"
            )
    return [Richiesta(tuple(gruppo)) for gruppo in uniti]


def _raggruppa_nell_anno(mesi: list[Mese], per_richiesta: int) -> list[list[Mese]]:
    gruppi: list[list[Mese]] = []
    for mese in mesi:
        ultimo = gruppi[-1] if gruppi else None
        if (
            ultimo is not None and len(ultimo) < per_richiesta and mese.completo
            and ultimo[-1].completo and ultimo[-1].anno == mese.anno
            and ultimo[-1].mese + 1 == mese.mese and ultimo[-1].ore == mese.ore
        ):
            ultimo.append(mese)
        else:
            gruppi.append([mese])
    return gruppi


def prima_dal(richieste: list[Richiesta], chiave: str | None) -> list[Richiesta]:
    """Le richieste che iniziano da `chiave` (AAAA-MM) in poi davanti, ciascun gruppo in ordine.

    L'ingestione scrive per regione e non dipende dall'ordine dei mesi.
    """
    if chiave is None:
        return list(richieste)
    avanti = [richiesta for richiesta in richieste if richiesta.mesi[0].chiave >= chiave]
    return avanti + [richiesta for richiesta in richieste if richiesta.mesi[0].chiave < chiave]


def richiesta_cds(richiesta: Richiesta, griglia: Griglia) -> dict[str, Any]:
    """Dizionario della richiesta, con le chiavi del modulo web del dataset."""
    giorni = sorted({giorno for mese in richiesta.mesi for giorno in mese.giorni})
    return {
        "product_type": ["reanalysis"],
        "variable": list(VARIABILI_CDS),
        "pressure_level": [str(livello) for livello in LIVELLI_CDS],
        "year": [f"{anno:04d}" for anno in sorted({mese.anno for mese in richiesta.mesi})],
        "month": [f"{numero:02d}" for numero in sorted({mese.mese for mese in richiesta.mesi})],
        "day": [f"{giorno:02d}" for giorno in giorni],
        "time": [f"{ora:02d}:00" for ora in richiesta.mesi[0].ore],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": griglia.area,
    }


def apri_asse(store: Path) -> tuple[list[Mese], Griglia]:
    import xarray as xr

    dataset = xr.open_zarr(store, consolidated=True, chunks=None)
    griglia = Griglia(
        latitudini=np.asarray(dataset.latitude.values, dtype=np.float64),
        longitudini=np.asarray(dataset.longitude.values, dtype=np.float64),
    )
    if not (np.diff(griglia.latitudini) < 0).all() or not (np.diff(griglia.longitudini) > 0).all():
        raise ErroreDati("Lo store non ha latitudini decrescenti e longitudini crescenti")
    return mesi_dello_store(np.asarray(dataset.valid_time.values)), griglia


# --------------------------------------------------------------------------- #
# GRIB: indice dei messaggi, decodifica, controlli
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Messaggio:
    posizione: int
    lunghezza: int
    nome: str
    livello: int
    minuti: int
    passo: float
    expver: str | None


def _chiave(gid: int, nome: str) -> Any:
    import eccodes

    try:
        return eccodes.codes_get(gid, nome)
    except eccodes.KeyValueNotFoundError:
        return None


def controlla_geometria(gid: int, griglia: Griglia, descrizione: str) -> None:
    """Griglia regolare dello store, da nord a sud e da ovest a est, senza bitmap."""
    attese = {
        "gridType": "regular_ll", "Ni": griglia.forma[1], "Nj": griglia.forma[0],
        "iScansNegatively": 0, "jScansPositively": 0, "jPointsAreConsecutive": 0,
        "bitmapPresent": 0,
    }
    for chiave, atteso in attese.items():
        if (trovato := _chiave(gid, chiave)) != atteso:
            raise ErroreDati(f"{descrizione}: {chiave}={trovato!r}, atteso {atteso!r}")

    def gradi(chiave: str, longitudine: bool = False) -> float:
        valore = float(_chiave(gid, chiave))
        return (valore + 180.0) % 360.0 - 180.0 if longitudine else valore

    confronti = {
        "latitudeOfFirstGridPointInDegrees": (
            gradi("latitudeOfFirstGridPointInDegrees"), griglia.latitudini[0]),
        "latitudeOfLastGridPointInDegrees": (
            gradi("latitudeOfLastGridPointInDegrees"), griglia.latitudini[-1]),
        "longitudeOfFirstGridPointInDegrees": (
            gradi("longitudeOfFirstGridPointInDegrees", True), griglia.longitudini[0]),
        "longitudeOfLastGridPointInDegrees": (
            gradi("longitudeOfLastGridPointInDegrees", True), griglia.longitudini[-1]),
        "iDirectionIncrementInDegrees": (
            gradi("iDirectionIncrementInDegrees"), griglia.longitudini[1] - griglia.longitudini[0]),
        "jDirectionIncrementInDegrees": (
            gradi("jDirectionIncrementInDegrees"), griglia.latitudini[0] - griglia.latitudini[1]),
    }
    for chiave, (trovato, atteso) in confronti.items():
        if abs(trovato - float(atteso)) > 1e-6:
            raise ErroreDati(f"{descrizione}: {chiave}={trovato}, atteso {float(atteso)}")


def _minuti_validi(gid: int) -> int:
    """Istante valido del messaggio in minuti dall'epoca."""
    data, ora = int(_chiave(gid, "validityDate")), int(_chiave(gid, "validityTime"))
    istante = np.datetime64(
        f"{data // 10000:04d}-{data // 100 % 100:02d}-{data % 100:02d}"
        f"T{ora // 100:02d}:{ora % 100:02d}", "m",
    )
    return int(istante.astype(np.int64))


def indicizza_grib(percorso: Path, griglia: Griglia) -> list[Messaggio]:
    """Legge le sole intestazioni: posizione, campo, istante valido e passo di ogni messaggio.

    La posizione e' la somma delle lunghezze precedenti, verificata sui byte `GRIB`/`7777`: la
    chiave `offset` di eccodes e' un long C, a 32 bit su Windows, e oltre 2 GiB vale 0.
    """
    import eccodes

    messaggi: list[Messaggio] = []
    posizione = 0
    with percorso.open("rb") as file, percorso.open("rb") as verifica:
        while (gid := eccodes.codes_grib_new_from_file(file, headers_only=True)) is not None:
            try:
                descrizione = f"{percorso.name} messaggio {len(messaggi) + 1}"
                controlla_geometria(gid, griglia, descrizione)
                if (livello := _chiave(gid, "typeOfLevel")) != "isobaricInhPa":
                    raise ErroreDati(f"{descrizione}: livello di tipo {livello!r}")
                lunghezza = int(_chiave(gid, "totalLength"))
                verifica.seek(posizione)
                inizio = verifica.read(4)
                verifica.seek(posizione + lunghezza - 4)
                if inizio != b"GRIB" or verifica.read(4) != b"7777":
                    raise ErroreDati(
                        f"{descrizione}: messaggi non contigui (atteso a byte {posizione})"
                    )
                passo = 2.0 ** int(_chiave(gid, "binaryScaleFactor")) * 10.0 ** -int(
                    _chiave(gid, "decimalScaleFactor")
                )
                expver = _chiave(gid, "expver")
                messaggi.append(Messaggio(
                    posizione=posizione,
                    lunghezza=lunghezza,
                    nome=str(_chiave(gid, "shortName")),
                    livello=int(_chiave(gid, "level")),
                    minuti=_minuti_validi(gid),
                    passo=passo,
                    expver=None if expver is None else str(expver),
                ))
                posizione += lunghezza
            finally:
                eccodes.codes_release(gid)
    if posizione != percorso.stat().st_size:
        raise ErroreDati(
            f"{percorso.name}: {percorso.stat().st_size - posizione} byte dopo l'ultimo messaggio"
        )
    return messaggi


def controlla_copertura(indice: list[Messaggio], richiesta: Richiesta) -> None:
    """Il GRIB contiene esattamente i campi richiesti, uno per slot dei mesi della richiesta."""
    attesi = {minuti for mese in richiesta.mesi for minuti in mese.minuti}
    estranei = sum(1 for messaggio in indice if messaggio.minuti not in attesi)
    if estranei or len(indice) != len(attesi) * len(CAMPI_GRIB):
        raise ErroreDati(
            f"{richiesta.nome}: {len(indice)} messaggi ({estranei} fuori dai mesi richiesti), "
            f"attesi {len(attesi) * len(CAMPI_GRIB)}"
        )


def messaggi_del_mese(indice: list[Messaggio], mese: Mese) -> dict[str, list[Messaggio]]:
    """Per ogni campo i messaggi del mese, uno per slot: istanti mancanti o doppi fermano tutto."""
    attesi = set(mese.minuti)
    per_chiave: dict[tuple[str, int], list[Messaggio]] = {}
    for messaggio in indice:
        if messaggio.minuti in attesi:
            per_chiave.setdefault((messaggio.nome, messaggio.livello), []).append(messaggio)
    inattesi = sorted(set(per_chiave) - set(CAMPI_GRIB.values()))
    if inattesi:
        raise ErroreDati(f"{mese.chiave}: campi inattesi nel GRIB {inattesi}")
    risultato: dict[str, list[Messaggio]] = {}
    for nome, chiave in CAMPI_GRIB.items():
        voci = per_chiave.get(chiave, [])
        istanti = [voce.minuti for voce in voci]
        if len(istanti) != len(attesi) or set(istanti) != attesi:
            raise ErroreDati(
                f"{mese.chiave} {nome}: {len(istanti)} messaggi ({len(set(istanti))} istanti "
                f"distinti) per {len(attesi)} slot"
            )
        risultato[nome] = voci
    return risultato


def decodifica(
    percorso: Path, messaggi: list[Messaggio], mese: Mese, forma: tuple[int, int]
) -> np.ndarray:
    """I campi in ordine di slot, `(slot, lat, lon)` in float32 come lo store."""
    import eccodes

    posizione_di = {minuti: indice for indice, minuti in enumerate(mese.minuti)}
    campo = np.full((len(mese.minuti), *forma), np.nan, dtype=np.float32)
    with percorso.open("rb") as file:
        for messaggio in messaggi:
            file.seek(messaggio.posizione)
            gid = eccodes.codes_new_from_message(file.read(messaggio.lunghezza))
            try:
                # Un indice sbagliato non deve leggere in silenzio un altro campo o istante.
                letto = (str(_chiave(gid, "shortName")), int(_chiave(gid, "level")),
                         _minuti_validi(gid))
                if letto != (messaggio.nome, messaggio.livello, messaggio.minuti):
                    raise ErroreDati(
                        f"{percorso.name} a byte {messaggio.posizione}: letto {letto}, atteso "
                        f"{(messaggio.nome, messaggio.livello, messaggio.minuti)}"
                    )
                valori = eccodes.codes_get_values(gid)
            finally:
                eccodes.codes_release(gid)
            campo[posizione_di[messaggio.minuti]] = np.asarray(valori, np.float32).reshape(forma)
    return campo


def controlla_valori(nome: str, campo: np.ndarray) -> dict[str, float]:
    """Valori finiti e fisicamente plausibili: vento sotto 120 m/s, umidita' in [0, 0.04)."""
    if not np.isfinite(campo).all():
        raise ErroreDati(f"{nome}: {int((~np.isfinite(campo)).sum())} valori non finiti")
    minimo, massimo = float(campo.min()), float(campo.max())
    if nome.startswith(("u", "v")) and max(abs(minimo), abs(massimo)) >= VENTO_MASSIMO:
        raise ErroreDati(f"{nome}: vento fuori scala ({minimo:.1f}..{massimo:.1f} m/s)")
    if nome.startswith("q") and not (minimo >= 0.0 and massimo < UMIDITA_MASSIMA):
        raise ErroreDati(
            f"{nome}: umidita' fuori da [0, {UMIDITA_MASSIMA}) ({minimo:.3g}..{massimo:.3g})"
        )
    return {"minimo": minimo, "massimo": massimo, "media": float(campo.mean(dtype=np.float64))}


def confronta_q700(scaricato: np.ndarray, archiviato: np.ndarray, passo: float) -> dict[str, Any]:
    """q700 appena scaricato contro quello dello store sugli stessi slot.

    Uguali entro due passi di impacchettamento GRIB; spostati di uno slot devono differire molto
    di piu', altrimenti il confronto non distinguerebbe un asse sfasato.
    """
    validi = np.isfinite(archiviato).all(axis=(1, 2))
    if not validi.any():
        return {"slot_confrontati": 0, "nota": "q700 assente nello store per questo mese"}
    differenza = np.abs(scaricato[validi] - archiviato[validi])
    scarto = float(differenza.max())
    tolleranza = 2.0 * passo
    esito: dict[str, Any] = {
        "slot_confrontati": int(validi.sum()),
        "scarto_massimo": scarto,
        "tolleranza": tolleranza,
        "frazione_identici": float((differenza == 0).mean()),
    }
    del differenza
    coppie = validi[1:] & validi[:-1]
    if coppie.any():
        esito["scarto_sfasato_uno_slot"] = float(
            np.abs(scaricato[1:][coppie] - archiviato[:-1][coppie]).max()
        )
    if scarto > tolleranza:
        raise ErroreDati(f"q700 non allineato allo store: scarto {scarto:.3g} > {tolleranza:.3g}")
    if esito.get("scarto_sfasato_uno_slot", np.inf) <= 10.0 * tolleranza:
        raise ErroreDati(f"q700: lo spostamento di uno slot non cambia il confronto ({esito})")
    return esito


def errori_arrotondamento(
    originale: np.ndarray, arrotondato: np.ndarray, blocco: int = 8
) -> dict[str, float]:
    """Errore assoluto e relativo dell'arrotondamento, a blocchi di slot per non copiare tutto."""
    massimo_ass = massimo_rel = somma_ass = somma_rel = 0.0
    n_ass = n_rel = 0
    for inizio in range(0, len(originale), blocco):
        vero = originale[inizio:inizio + blocco]
        differenza = np.abs(arrotondato[inizio:inizio + blocco] - vero)
        grandezza = np.abs(vero)
        positivi = grandezza > 0
        relativo = differenza[positivi] / grandezza[positivi]
        massimo_ass = max(massimo_ass, float(differenza.max()))
        somma_ass += float(differenza.sum(dtype=np.float64))
        n_ass += differenza.size
        if relativo.size:
            massimo_rel = max(massimo_rel, float(relativo.max()))
            somma_rel += float(relativo.sum(dtype=np.float64))
            n_rel += relativo.size
    return {
        "max_assoluto": massimo_ass,
        "medio_assoluto": somma_ass / max(n_ass, 1),
        "max_relativo": massimo_rel,
        "medio_relativo": somma_rel / max(n_rel, 1),
    }


# --------------------------------------------------------------------------- #
# Controllo e scrittura di un mese
# --------------------------------------------------------------------------- #


def keepbits_dello_store(store: Path) -> int:
    """I bit di mantissa degli array in quota, uguali per tutti; errore se mancano."""
    trovati = set()
    for nome in CAMPI_QUOTA:
        percorso = store / nome / ".zarray"
        if not percorso.is_file():
            raise FileNotFoundError(
                f"Manca l'array {nome}: prima `costruisci_store_quota.py aggiungi`"
            )
        filtri = json.loads(percorso.read_text(encoding="utf-8")).get("filters") or []
        trovati.update(filtro["keepbits"] for filtro in filtri if filtro.get("id") == "bitround")
    if len(trovati) != 1:
        raise ErroreDati(f"keepbits degli array in quota non univoci: {sorted(trovati)}")
    return int(trovati.pop())


def controlla_mese(
    store: Path, grib: Path, indice: list[Messaggio], mese: Mese, griglia: Griglia
) -> dict[str, Any]:
    """Tutti i controlli del mese, un campo alla volta per tenere bassa la memoria."""
    import zarr

    per_campo = messaggi_del_mese(indice, mese)
    esito: dict[str, Any] = {
        "slot": [mese.inizio, mese.fine],
        "expver": sorted({str(voce.expver) for voci in per_campo.values() for voce in voci}),
        "campi": {},
    }
    for nome, messaggi in per_campo.items():
        campo = decodifica(grib, messaggi, mese, griglia.forma)
        esito["campi"][nome] = controlla_valori(nome, campo)
        if nome == CONTROLLO_Q700:
            q700 = zarr.open_array(str(store / CONTROLLO_Q700), mode="r")
            archiviato = np.asarray(q700[mese.inizio:mese.fine])
            esito["q700"] = confronta_q700(campo, archiviato, max(m.passo for m in messaggi))
            del archiviato
        del campo
    return esito


def scrivi_mese(
    store: Path, grib: Path, indice: list[Messaggio], mese: Mese, griglia: Griglia, keepbits: int
) -> dict[str, Any]:
    """Scrive i cinque campi nella regione del mese e li rilegge: devono valere BitRound(campo)."""
    import zarr

    filtro, _ = codec_quota(keepbits)
    per_campo = messaggi_del_mese(indice, mese)
    regione = slice(mese.inizio, mese.fine)
    esito: dict[str, Any] = {}
    for nome in CAMPI_QUOTA:
        campo = decodifica(grib, per_campo[nome], mese, griglia.forma)
        array = zarr.open_array(str(store / nome), mode="r+", zarr_format=2)
        # Riscrivere la stessa regione e' idempotente: si ripete se OneDrive blocca un chunk.
        con_ripetizioni(
            lambda array=array, campo=campo: array.__setitem__(regione, campo),
            f"{mese.chiave} {nome}",
        )
        letto = np.asarray(array[regione])
        atteso = np.asarray(filtro.encode(campo)).view(np.float32)
        if letto.dtype != np.float32 or not np.array_equal(
            letto.view(np.int32), atteso.view(np.int32)
        ):
            raise ErroreDati(
                f"{mese.chiave} {nome}: la rilettura non coincide con BitRound({keepbits})"
            )
        esito[nome] = errori_arrotondamento(campo, letto)
        del campo, letto, atteso
    return esito


# --------------------------------------------------------------------------- #
# Ambiente: memoria, disco, priorita', manifest, blocco
# --------------------------------------------------------------------------- #


class _InformazioniPrestazioni(ctypes.Structure):
    """PERFORMANCE_INFORMATION di psapi `GetPerformanceInfo` (dimensioni in pagine)."""

    _fields_ = (
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    )


def memoria_impegnata() -> float:
    """Memoria impegnata in percentuale del limite: oltre il limite l'addestramento cade (1455)."""
    if os.name == "nt":
        informazioni = _InformazioniPrestazioni()
        informazioni.cb = ctypes.sizeof(informazioni)
        if ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(informazioni), informazioni.cb):
            return 100.0 * informazioni.CommitTotal / max(informazioni.CommitLimit, 1)
    import psutil

    return float(psutil.virtual_memory().percent)


def priorita_bassa() -> None:
    """Priorita' sotto la normale: l'addestramento sulla stessa macchina viene prima."""
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)


def adesso_utc() -> str:
    return f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"


def stampa(testo: str) -> None:
    print(f"[{adesso_utc()}] {testo}", flush=True)


def disco_libero_gb(cartella: Path) -> float:
    return shutil.disk_usage(cartella).free / 1e9


def byte_array_quota(store: Path) -> int:
    totale = 0
    for nome in CAMPI_QUOTA:
        with os.scandir(store / nome) as voci:
            totale += sum(voce.stat().st_size for voce in voci if voce.is_file())
    return totale


def processo_vivo(pid: int) -> bool:
    import psutil

    try:
        return "python" in psutil.Process(pid).name().lower()
    except psutil.Error:
        return False


@contextmanager
def blocco_processo(percorso: Path) -> Iterator[None]:
    """Un solo processo per manifest; il blocco lasciato da un processo morto si riprende."""
    if percorso.exists():
        try:
            pid = int(percorso.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            pid = 0
        if pid and pid != os.getpid() and processo_vivo(pid):
            raise SystemExit(f"Gia' in corso (PID {pid}, {percorso})")
        percorso.unlink(missing_ok=True)
    descrittore = os.open(percorso, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descrittore, f"{os.getpid()} {adesso_utc()}\n".encode())
    finally:
        os.close(descrittore)
    try:
        yield
    finally:
        percorso.unlink(missing_ok=True)


class Manifest:
    """Stato per mese, riscritto per intero e in modo atomico a ogni cambiamento."""

    def __init__(self, percorso: Path) -> None:
        self.percorso = percorso
        self._lock = threading.Lock()
        self.dati: dict[str, Any] = (
            json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {"mesi": {}}
        )

    def mese(self, chiave: str) -> dict[str, Any]:
        with self._lock:
            return dict(self.dati["mesi"].get(chiave, {}))

    def conta(self, stato: str) -> int:
        with self._lock:
            return sum(1 for voce in self.dati["mesi"].values() if voce.get("stato") == stato)

    def aggiorna(self, chiave: str | None = None, **campi: Any) -> None:
        with self._lock:
            voce = self.dati if chiave is None else self.dati["mesi"].setdefault(chiave, {})
            voce.update(campi)
            scrivi_json(self.percorso, self.dati)


def avviate_davanti(
    richieste: list[Richiesta], manifest: Manifest, cartella: Path
) -> list[Richiesta]:
    """Davanti le richieste gia' inviate o col GRIB sul disco, nell'ordine dato.

    Una richiesta in coda sul CDS va ripresa prima di inviarne un'altra: due in coda insieme
    sullo stesso account non sono ammesse.
    """

    def avviata(richiesta: Richiesta) -> bool:
        nome = richiesta.grib(cartella).name
        voce = manifest.mese(richiesta.mesi[0].chiave)
        return (voce.get("grib") == nome and (cartella / nome).is_file()) or (
            bool(voce.get("richiesta_in_corso")) and voce.get("grib_in_corso") == nome
        )

    return [r for r in richieste if avviata(r)] + [r for r in richieste if not avviata(r)]


def grib_valido(richiesta: Richiesta, cartella: Path, manifest: Manifest) -> bool:
    """Il GRIB della richiesta e' sul disco con byte e SHA-256 registrati al download."""
    percorso = richiesta.grib(cartella)
    registrato = manifest.mese(richiesta.mesi[0].chiave)
    return (
        percorso.is_file() and registrato.get("grib") == percorso.name
        and registrato.get("byte") == percorso.stat().st_size
        and registrato.get("sha256") == sha256_file(percorso)
    )


def richieste_da_fare(
    mesi: list[Mese], manifest: Manifest, cartella: Path, per_richiesta: int,
    anni_per_richiesta: int = 1,
) -> list[Richiesta]:
    """Richieste per i mesi non ancora verificati, nell'ordine dell'asse.

    Un GRIB ancora sul disco resta la richiesta con cui e' stato scaricato, mesi gia' verificati
    compresi (l'ingestione li salta): ripartire, anche con un altro `--mesi-per-richiesta`, non
    riscarica nulla. Allo stesso modo una richiesta gia' inviata tiene i suoi mesi, cosi' si
    riprende invece di restare in coda accanto a una nuova. Gli altri mesi si raggruppano di nuovo.
    """
    per_grib: dict[str, list[Mese]] = {}
    per_coda: dict[str, list[Mese]] = {}
    for mese in mesi:
        voce = manifest.mese(mese.chiave)
        if nome := voce.get("grib"):
            per_grib.setdefault(nome, []).append(mese)
        if voce.get("richiesta_in_corso") and (nome := voce.get("grib_in_corso")):
            per_coda.setdefault(nome, []).append(mese)
    richieste: list[Richiesta] = []
    sciolti: list[Mese] = []
    for mese in mesi:
        voce = manifest.mese(mese.chiave)
        if voce.get("stato") == "verificato":
            continue
        # Un GRIB sul disco, o una richiesta gia' inviata, tiene i mesi con cui e' nato.
        nome, gruppi = voce.get("grib"), per_grib
        if not (nome and (cartella / nome).is_file()):
            nome = voce.get("grib_in_corso") if voce.get("richiesta_in_corso") else None
            gruppi = per_coda
        if nome:
            gruppo = Richiesta(tuple(gruppi[nome]))
            if gruppo.grib(cartella).name == nome:
                if gruppo not in richieste:
                    if sciolti:
                        richieste += raggruppa_richieste(sciolti, per_richiesta,
                                                         anni_per_richiesta)
                        sciolti = []
                    richieste.append(gruppo)
                continue
        sciolti.append(mese)
    if sciolti:
        richieste += raggruppa_richieste(sciolti, per_richiesta, anni_per_richiesta)
    return richieste


# --------------------------------------------------------------------------- #
# Lavoro: scaricamento in un thread, controllo e ingestione nel principale
# --------------------------------------------------------------------------- #


@dataclass
class Lavoro:
    store: Path
    cartella: Path
    manifest: Manifest
    griglia: Griglia
    richieste: list[Richiesta]
    solo_scaricamento: bool
    anticipo: int
    soglia_memoria: float
    disco_minimo_gb: float
    budget_gb: float
    env_file: Path
    keepbits: int | None = None
    mesi_totali: int | None = None
    scaricate: dict[str, bool] = field(default_factory=dict)
    # Mesi i cui GRIB sono sul disco (o in arrivo) e non ancora cancellati.
    mesi_in_disco: int = 0
    motivo_fermata: str | None = None
    condizione: threading.Condition = field(default_factory=threading.Condition)

    @property
    def file_ferma(self) -> Path:
        return self.manifest.percorso.with_name(self.manifest.percorso.name + ".ferma")

    def ferma(self, motivo: str) -> None:
        with self.condizione:
            if self.motivo_fermata is None:
                self.motivo_fermata = motivo
            self.condizione.notify_all()

    def controlla_arresto(self) -> None:
        if self.file_ferma.exists():
            self.ferma(f"trovato {self.file_ferma.name}")
        if self.motivo_fermata is not None:
            raise Fermata(self.motivo_fermata)

    def _attendi(self, secondi: float) -> None:
        fine = time.monotonic() + secondi
        while (resto := fine - time.monotonic()) > 0:
            self.controlla_arresto()
            with self.condizione:
                self.condizione.wait(timeout=min(PAUSA_S, resto))
        self.controlla_arresto()

    # --- scaricamento ---

    def _cliente(self) -> Any:
        from dwf.credentials import require_credentials

        require_credentials(self.env_file)
        import cdsapi

        # debug=False: a quel livello il client registrerebbe la chiave nei log.
        legacy = cdsapi.Client(quiet=False, debug=False, progress=False, wait_until_complete=True)
        return legacy.client

    def _invia_o_riprendi(self, cliente: Any, richiesta: Richiesta) -> Any:
        """Riprende la richiesta gia' inviata per questi mesi se e' in coda, in corso o pronta.

        Inviarne un'altra a ogni ripartenza (o a ogni errore di rete durante l'attesa) ne terrebbe
        due in parallelo sullo stesso account.
        """
        nome = richiesta.grib(self.cartella).name
        registrato = self.manifest.mese(richiesta.mesi[0].chiave)
        in_corso = registrato.get("richiesta_in_corso")
        if in_corso and registrato.get("grib_in_corso") == nome:
            try:
                remoto = cliente.get_remote(in_corso)
                stato = remoto.status
            except Exception as errore:  # scaduta o cancellata sul CDS: se ne invia una nuova
                stato = f"{type(errore).__name__}: {str(errore)[:200]}"
            else:
                if stato in ("accepted", "running", "successful"):
                    stampa(f"{richiesta.nome}: riprendo la richiesta {in_corso} ({stato})")
                    return remoto
            stampa(f"{richiesta.nome}: la richiesta {in_corso} non si riprende ({stato})")
        remoto = cliente.submit(PRESSURE_DATASET, richiesta_cds(richiesta, self.griglia))
        for mese in richiesta.mesi:
            self.manifest.aggiorna(mese.chiave, richiesta_in_corso=remoto.request_id,
                                   grib_in_corso=nome, inviato_utc=adesso_utc())
        stampa(f"{richiesta.nome}: inviata la richiesta {remoto.request_id}")
        return remoto

    def _invia_successiva(self, cliente: Any, successiva: Richiesta | None) -> None:
        """Mette in coda la richiesta successiva mentre si scarica una gia' pronta.

        Sul CDS resta una sola richiesta in coda o in lavorazione: quella pronta e' finita, ne
        resta solo il file. Un errore qui non conta: la successiva si invia di nuovo al suo turno.
        """
        if successiva is None or self.scaricate.get(successiva.nome):
            return
        try:
            self._invia_o_riprendi(cliente, successiva)
        except Exception as errore:  # il client CDS solleva errori generici
            stampa(f"{successiva.nome}: invio anticipato non riuscito ({type(errore).__name__}: "
                   f"{str(errore)[:200]}), si riprova al suo turno")

    def _scarica_risultati(self, risultati: Any, parziale: Path) -> None:
        """Il file pronto in `parziale`, ripreso con Range dopo ogni connessione caduta.

        Un rifiuto del server dei file (link scaduto) non e' un rifiuto della richiesta: il
        tentativo successivo riprende la richiesta e chiede il link di nuovo.
        """
        import requests

        try:
            scarica_con_ripresa(
                risultati.location, int(risultati.content_length), parziale, dormi=self._attendi
            )
        except requests.HTTPError as errore:
            raise RuntimeError(f"download rifiutato: {str(errore)[:300]}") from None

    def _scarica(
        self, cliente: Any, richiesta: Richiesta, successiva: Richiesta | None = None,
    ) -> None:
        import requests

        destinazione = richiesta.grib(self.cartella)
        # Il parziale resta fra un tentativo e l'altro: `scarica_con_ripresa` lo riprende se e'
        # dello stesso file, altrimenti ricomincia.
        parziale = destinazione.with_name(destinazione.name + ".partial")
        chiavi = [mese.chiave for mese in richiesta.mesi]
        for tentativo in range(1, TENTATIVI + 1):
            self.controlla_arresto()
            for chiave in chiavi:
                self.manifest.aggiorna(chiave, stato="richiesto", richiesto_utc=adesso_utc(),
                                       tentativo=tentativo)
            avvio = time.monotonic()
            try:
                remoto = self._invia_o_riprendi(cliente, richiesta)
                risultati = remoto.get_results()
                pronto = time.monotonic()
                self._invia_successiva(cliente, successiva)
                self._scarica_risultati(risultati, parziale)
                scaricato = time.monotonic()
            except Fermata:
                raise
            except requests.HTTPError as errore:
                stato = getattr(errore.response, "status_code", None)
                if stato is not None and 400 <= stato < 500:
                    # Richiesta rifiutata o account bloccato: ripeterla peggiorerebbe le cose.
                    self.ferma(f"CDS ha rifiutato {richiesta.nome}: {str(errore)[:500]}")
                    raise Fermata(str(self.motivo_fermata)) from None
                messaggio = f"{type(errore).__name__}: {str(errore)[:500]}"
            except Exception as errore:  # il client CDS solleva errori generici
                messaggio = f"{type(errore).__name__}: {str(errore)[:500]}"
            else:
                byte = parziale.stat().st_size if parziale.exists() else 0
                if byte > 0:
                    impronta = sha256_file(parziale)
                    con_ripetizioni(lambda: parziale.replace(destinazione), destinazione.name)
                    for chiave in chiavi:
                        self.manifest.aggiorna(
                            chiave, stato="scaricato", scaricato_utc=adesso_utc(),
                            grib=destinazione.name, byte=byte, sha256=impronta,
                            richiesta_id=remoto.request_id, richiesta_in_corso=None,
                            secondi_coda_elaborazione=round(pronto - avvio, 1),
                            secondi_scaricamento=round(scaricato - pronto, 1),
                        )
                    stampa(
                        f"{richiesta.nome}: richiesta {remoto.request_id} pronta in "
                        f"{(pronto - avvio) / 60:.1f} min, {byte / 2**20:.0f} MB scaricati in "
                        f"{scaricato - pronto:.0f} s"
                    )
                    return
                messaggio = "il CDS ha restituito un file vuoto"
            stampa(f"{richiesta.nome}: tentativo {tentativo}/{TENTATIVI} fallito: {messaggio}")
            for chiave in chiavi:
                self.manifest.aggiorna(chiave, stato="fallito", errore=messaggio)
            if tentativo < TENTATIVI:
                self._attendi(ATTESE_RIPROVA_S[tentativo - 1])
        self.ferma(f"{richiesta.nome}: {TENTATIVI} tentativi falliti")
        raise Fermata(str(self.motivo_fermata))

    def scaricatore(self) -> None:
        """Una richiesta alla volta, al piu' `anticipo` mesi sul disco non ancora ingeriti."""
        try:
            cliente = self._cliente()
            for posizione, richiesta in enumerate(self.richieste):
                if self.scaricate.get(richiesta.nome):
                    continue
                successiva = next(
                    (altra for altra in self.richieste[posizione + 1:]
                     if not self.scaricate.get(altra.nome)),
                    None,
                )
                with self.condizione:
                    while (
                        self.mesi_in_disco > 0
                        and self.mesi_in_disco + len(richiesta.mesi) > self.anticipo
                        and self.motivo_fermata is None
                    ):
                        self.condizione.wait(timeout=PAUSA_S)
                        if self.file_ferma.exists():
                            self.motivo_fermata = f"trovato {self.file_ferma.name}"
                self.controlla_arresto()
                libero = disco_libero_gb(self.cartella)
                if libero < self.disco_minimo_gb + len(richiesta.mesi) * MB_PER_MESE / 1000:
                    self.ferma(f"disco libero {libero:.1f} GB sotto {self.disco_minimo_gb:g} GB")
                    return
                with self.condizione:
                    self.mesi_in_disco += len(richiesta.mesi)
                self._scarica(cliente, richiesta, successiva)
                with self.condizione:
                    self.scaricate[richiesta.nome] = True
                    self.condizione.notify_all()
        except Fermata:
            return
        except Exception as errore:  # un errore inatteso ferma tutto, non solo il thread
            self.ferma(f"scaricatore: {type(errore).__name__}: {str(errore)[:500]}")

    # --- controllo e ingestione ---

    def _aspetta_scaricata(self, richiesta: Richiesta) -> None:
        with self.condizione:
            while not self.scaricate.get(richiesta.nome):
                if self.file_ferma.exists() and self.motivo_fermata is None:
                    self.motivo_fermata = f"trovato {self.file_ferma.name}"
                if self.motivo_fermata is not None:
                    raise Fermata(self.motivo_fermata)
                self.condizione.wait(timeout=PAUSA_S)

    def _aspetta_memoria(self, chiave: str) -> None:
        inizio = None
        while (impegnata := memoria_impegnata()) > self.soglia_memoria:
            if inizio is None:
                inizio = time.monotonic()
                stampa(
                    f"{chiave}: memoria impegnata {impegnata:.1f}% oltre "
                    f"{self.soglia_memoria:g}%, attendo"
                )
            self._attendi(PAUSA_MEMORIA_S)
        if inizio is not None:
            stampa(
                f"{chiave}: riparto dopo {(time.monotonic() - inizio) / 60:.0f} min "
                f"(memoria {impegnata:.1f}%)"
            )

    def _resoconto(self, chiave: str, fatti: list[float]) -> None:
        totali = self.mesi_totali or sum(len(richiesta.mesi) for richiesta in self.richieste)
        verificati = self.manifest.conta("verificato")
        stima = ""
        if len(fatti) >= 2:
            ultimi = fatti[-11:]
            ritmo = (ultimi[-1] - ultimi[0]) / (len(ultimi) - 1)
            ore_rimaste = ritmo * (totali - verificati) / 3600
            stima = f", {ritmo / 60:.1f} min/mese, fine fra ~{ore_rimaste:.1f} h"
        occupati = byte_array_quota(self.store) / 1e9
        proiezione = occupati * totali / max(verificati, 1)
        stampa(
            f"{chiave}: verificato ({verificati}/{totali}{stima}); array in quota "
            f"{occupati:.2f} GB (a fine lavoro ~{proiezione:.1f} GB), disco libero "
            f"{disco_libero_gb(self.store):.1f} GB"
        )
        # Dopo un anno di mesi la stagione e' mediata: oltre il budget conviene fermarsi subito.
        if occupati > self.budget_gb or (verificati >= 12 and proiezione > self.budget_gb):
            self.ferma(
                f"array in quota {occupati:.2f} GB, a fine lavoro ~{proiezione:.1f} GB: "
                f"oltre il budget di {self.budget_gb:g} GB"
            )

    def ingestore(self) -> None:
        """Controlla e, salvo `solo_scaricamento`, scrive e rilegge i mesi in ordine."""
        finale = "controllato" if self.solo_scaricamento else "verificato"
        fatti: list[float] = []
        for richiesta in self.richieste:
            if all(self.manifest.mese(mese.chiave).get("stato") in (finale, "verificato")
                   for mese in richiesta.mesi):
                continue
            self._aspetta_scaricata(richiesta)
            grib = richiesta.grib(self.cartella)
            indice: list[Messaggio] | None = None
            for mese in richiesta.mesi:
                if self.manifest.mese(mese.chiave).get("stato") in (finale, "verificato"):
                    continue
                self.controlla_arresto()
                self._aspetta_memoria(mese.chiave)
                if disco_libero_gb(self.store) < self.disco_minimo_gb:
                    self.ferma(f"disco libero sotto {self.disco_minimo_gb:g} GB")
                    self.controlla_arresto()
                avvio = time.monotonic()
                try:
                    if indice is None:
                        indice = indicizza_grib(grib, self.griglia)
                        controlla_copertura(indice, richiesta)
                    controlli = controlla_mese(self.store, grib, indice, mese, self.griglia)
                    self.manifest.aggiorna(mese.chiave, stato="controllato",
                                           controllato_utc=adesso_utc(), controlli=controlli)
                    if self.solo_scaricamento:
                        stampa(f"{mese.chiave}: controllato, q700 {controlli['q700']}")
                        continue
                    self.manifest.aggiorna(mese.chiave, stato="in_scrittura")
                    errori = scrivi_mese(
                        self.store, grib, indice, mese, self.griglia, int(self.keepbits or 0)
                    )
                except ErroreDati as errore:
                    self.manifest.aggiorna(mese.chiave, stato="scartato", errore=str(errore)[:1000])
                    self.ferma(f"{mese.chiave}: {errore}")
                    raise Fermata(str(self.motivo_fermata)) from None
                self.manifest.aggiorna(
                    mese.chiave, stato="verificato", verificato_utc=adesso_utc(),
                    errore_bitround=errori, secondi_ingestione=round(time.monotonic() - avvio, 1),
                )
                fatti.append(time.monotonic())
                self._resoconto(mese.chiave, fatti)
                self.controlla_arresto()
            if not self.solo_scaricamento:
                con_ripetizioni(lambda percorso=grib: percorso.unlink(missing_ok=True), grib.name)
                for mese in richiesta.mesi:
                    self.manifest.aggiorna(mese.chiave, grib_cancellato_utc=adesso_utc())
                with self.condizione:
                    self.mesi_in_disco -= len(richiesta.mesi)
                    self.condizione.notify_all()


def verifica_finale(store: Path, soglia_memoria: float) -> dict[str, Any]:
    """Ogni array in quota ha tutti i chunk e nessun valore non finito su tutto l'asse."""
    import zarr

    esito: dict[str, Any] = {}
    for nome in CAMPI_QUOTA:
        array = zarr.open_array(str(store / nome), mode="r", zarr_format=2)
        passo = array.chunks[0]
        non_finiti = 0
        for inizio in range(0, array.shape[0], passo):
            while memoria_impegnata() > soglia_memoria:
                time.sleep(PAUSA_MEMORIA_S)
            blocco = np.asarray(array[inizio:inizio + passo])
            non_finiti += int((~np.isfinite(blocco)).sum())
        with os.scandir(store / nome) as voci:
            chunk = sum(1 for voce in voci if voce.is_file() and not voce.name.startswith("."))
        esito[nome] = {"non_finiti": non_finiti, "chunk": chunk,
                       "chunk_attesi": -(-array.shape[0] // passo)}
    esito["corretto"] = all(
        esito[nome]["non_finiti"] == 0 and esito[nome]["chunk"] == esito[nome]["chunk_attesi"]
        for nome in CAMPI_QUOTA
    )
    return esito


# --------------------------------------------------------------------------- #
# Misura di keepbits su mesi gia' scaricati
# --------------------------------------------------------------------------- #


def misura_keepbits(
    cartella: Path, manifest: Manifest, richieste: list[Richiesta], griglia: Griglia,
    candidati: list[int], livelli_zstd: list[int], slot_per_chunk: int, valori_per_array: int,
) -> dict[str, Any]:
    """Byte per valore ed errori di BitRound + Blosc zstd/bitshuffle su campi veri, per K."""
    from numcodecs import BitRound, Blosc

    riferimento = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
    misure: dict[str, dict[str, Any]] = {}
    for richiesta in richieste:
        if not grib_valido(richiesta, cartella, manifest):
            raise FileNotFoundError(f"GRIB di {richiesta.nome} assente o diverso dal manifest")
        grib = richiesta.grib(cartella)
        indice = indicizza_grib(grib, griglia)
        for mese in richiesta.mesi:
            per_campo = messaggi_del_mese(indice, mese)
            for nome in CAMPI_QUOTA:
                campo = decodifica(grib, per_campo[nome], mese, griglia.forma)
                campo = campo[: len(campo) // slot_per_chunk * slot_per_chunk]
                inizi = range(0, len(campo), slot_per_chunk)
                voce = misure.setdefault(nome, {"valori": 0, "lz4_senza_arrotondare": 0, "k": {}})
                voce["valori"] += campo.size
                voce["lz4_senza_arrotondare"] += sum(
                    len(riferimento.encode(campo[i:i + slot_per_chunk])) for i in inizi
                )
                for k in candidati:
                    arrotondato = np.asarray(BitRound(keepbits=k).encode(campo)).view(np.float32)
                    per_k = voce["k"].setdefault(str(k), {"errori": [], "zstd": {}})
                    per_k["errori"].append(errori_arrotondamento(campo, arrotondato))
                    for livello in livelli_zstd:
                        compressore = Blosc(cname="zstd", clevel=livello, shuffle=Blosc.BITSHUFFLE)
                        inizio = time.perf_counter()
                        compressi = [compressore.encode(arrotondato[i:i + slot_per_chunk])
                                     for i in inizi]
                        codifica_s = time.perf_counter() - inizio
                        inizio = time.perf_counter()
                        for compresso in compressi:
                            compressore.decode(compresso)
                        decodifica_s = time.perf_counter() - inizio
                        somma = per_k["zstd"].setdefault(
                            str(livello),
                            {"byte": 0, "codifica_s": 0.0, "decodifica_s": 0.0, "chunk": 0},
                        )
                        somma["byte"] += sum(len(compresso) for compresso in compressi)
                        somma["codifica_s"] += codifica_s
                        somma["decodifica_s"] += decodifica_s
                        somma["chunk"] += len(compressi)
                    del arrotondato
                del campo
    sintesi: dict[str, Any] = {
        "valori_per_array": valori_per_array,
        "lz4_senza_arrotondare_byte_per_valore": {
            nome: voce["lz4_senza_arrotondare"] / voce["valori"] for nome, voce in misure.items()
        },
        "per_k": {},
    }
    for k in candidati:
        for livello in livelli_zstd:
            somme = {nome: voce["k"][str(k)]["zstd"][str(livello)] for nome, voce in misure.items()}
            byte_per_valore = {
                nome: somme[nome]["byte"] / misure[nome]["valori"] for nome in misure
            }
            chunk = sum(somma["chunk"] for somma in somme.values())
            sintesi["per_k"][f"k{k}_zstd{livello}"] = {
                "byte_per_valore": byte_per_valore,
                "stima_gb_cinque_array": sum(byte_per_valore.values()) * valori_per_array / 1e9,
                "ms_codifica_chunk": 1000 * sum(s["codifica_s"] for s in somme.values()) / chunk,
                "ms_decodifica_chunk": 1000 * sum(s["decodifica_s"] for s in somme.values())
                / chunk,
                "errori": {
                    nome: {
                        chiave: max(e[chiave] for e in voce["k"][str(k)]["errori"])
                        if chiave.startswith("max") else
                        float(np.mean([e[chiave] for e in voce["k"][str(k)]["errori"]]))
                        for chiave in ("max_assoluto", "medio_assoluto", "max_relativo",
                                       "medio_relativo")
                    }
                    for nome, voce in misure.items()
                },
            }
    return sintesi


# --------------------------------------------------------------------------- #
# Ingresso
# --------------------------------------------------------------------------- #


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=DESTINAZIONE)
    parser.add_argument("--cartella-grib", type=Path, default=CARTELLA_GRIB)
    parser.add_argument("--mesi", nargs="+", help="solo questi mesi AAAA-MM")
    parser.add_argument("--mesi-per-richiesta", type=int, default=MESI_PER_RICHIESTA)
    parser.add_argument("--anni-per-richiesta", type=int, default=ANNI_PER_RICHIESTA,
                        help="anni interi consecutivi uniti in una richiesta")
    parser.add_argument("--prima-dal", metavar="AAAA-MM",
                        help="prima le richieste da questo mese in poi, poi le altre")
    parser.add_argument("--anticipo", type=int, default=ANTICIPO)
    parser.add_argument("--soglia-memoria", type=float, default=SOGLIA_MEMORIA)
    parser.add_argument("--disco-minimo-gb", type=float, default=DISCO_MINIMO_GB)
    parser.add_argument("--budget-gb", type=float, default=BUDGET_GB)
    parser.add_argument("--solo-scaricamento", action="store_true",
                        help="scarica e controlla, senza scrivere ne' cancellare i GRIB")
    parser.add_argument("--misura-keepbits", type=int, nargs="+", metavar="K")
    parser.add_argument("--clevel", type=int, nargs="+", default=[5, 9])
    parser.add_argument("--uscita-misura", type=Path)
    parser.add_argument("--prova", action="store_true", help="piano senza rete")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    argomenti = parser.parse_args(argv)
    if not 1 <= argomenti.mesi_per_richiesta <= 12:
        parser.error("--mesi-per-richiesta fra 1 e 12")
    # Sei anni sono 52596 campi, sette oltre il limite CDS di 60000.
    if not 1 <= argomenti.anni_per_richiesta <= 6:
        parser.error("--anni-per-richiesta fra 1 e 6")
    if argomenti.prima_dal is not None and not re.fullmatch(
        r"\d{4}-(0[1-9]|1[0-2])", argomenti.prima_dal
    ):
        parser.error("--prima-dal nella forma AAAA-MM")
    if not 1 <= argomenti.anticipo <= 60:
        parser.error("--anticipo fra 1 e 60")
    if not 50.0 <= argomenti.soglia_memoria <= 99.0:
        parser.error("--soglia-memoria fra 50 e 99")
    return argomenti


def prepara(argomenti: argparse.Namespace) -> tuple[Path, list[Mese], Griglia, list[Richiesta]]:
    store = argomenti.store.resolve()
    registro = percorso_registro(store)
    if not registro.is_file() or "controllo_clone" not in json.loads(
        registro.read_text(encoding="utf-8")
    ):
        raise SystemExit(
            f"Store non pronto ({registro.name}): prima `costruisci_store_quota.py clona`"
        )
    mesi, griglia = apri_asse(store)
    if argomenti.mesi:
        sconosciuti = set(argomenti.mesi) - {mese.chiave for mese in mesi}
        if sconosciuti:
            raise SystemExit(f"Mesi fuori dall'asse dello store: {sorted(sconosciuti)}")
        mesi = [mese for mese in mesi if mese.chiave in set(argomenti.mesi)]
    richieste = raggruppa_richieste(
        mesi, argomenti.mesi_per_richiesta, argomenti.anni_per_richiesta
    )
    return store, mesi, griglia, prima_dal(richieste, argomenti.prima_dal)


def esegui(argomenti: argparse.Namespace) -> int:
    store, mesi, griglia, richieste = prepara(argomenti)
    cartella = argomenti.cartella_grib.resolve()
    cartella.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(store.with_name(store.stem + "_manifest.json"))
    verificati = sum(1 for mese in mesi if manifest.mese(mese.chiave).get("stato") == "verificato")
    stampa(
        f"{len(mesi)} mesi ({mesi[0].chiave}..{mesi[-1].chiave}) in {len(richieste)} richieste, "
        f"{verificati} gia' verificati; area {griglia.area}, griglia {griglia.forma}; "
        f"disco libero {disco_libero_gb(cartella):.1f} GB, memoria {memoria_impegnata():.1f}%"
    )
    if argomenti.prova:
        print(json.dumps(richiesta_cds(richieste[0], griglia), indent=1), flush=True)
        return 0
    if argomenti.misura_keepbits:
        import zarr

        q700 = zarr.open_array(str(store / CONTROLLO_Q700), mode="r")
        sintesi = misura_keepbits(
            cartella, manifest, richieste, griglia, argomenti.misura_keepbits, argomenti.clevel,
            q700.chunks[0], int(np.prod(q700.shape)),
        )
        testo = json.dumps(sintesi, indent=1, sort_keys=True)
        if argomenti.uscita_misura:
            argomenti.uscita_misura.write_text(testo + "\n", encoding="utf-8")
        print(testo, flush=True)
        return 0

    priorita_bassa()
    keepbits = None if argomenti.solo_scaricamento else keepbits_dello_store(store)
    da_fare = sum(1 for mese in mesi if manifest.mese(mese.chiave).get("stato") != "verificato")
    richieste = avviate_davanti(prima_dal(
        richieste_da_fare(mesi, manifest, cartella, argomenti.mesi_per_richiesta,
                          argomenti.anni_per_richiesta),
        argomenti.prima_dal,
    ), manifest, cartella)
    in_richiesta = sum(len(richiesta.mesi) for richiesta in richieste)
    stampa(f"da fare {da_fare} mesi in {len(richieste)} richieste")
    lavoro = Lavoro(
        store=store, cartella=cartella, manifest=manifest, griglia=griglia, richieste=richieste,
        solo_scaricamento=argomenti.solo_scaricamento,
        anticipo=in_richiesta if argomenti.solo_scaricamento else argomenti.anticipo,
        soglia_memoria=argomenti.soglia_memoria, disco_minimo_gb=argomenti.disco_minimo_gb,
        budget_gb=argomenti.budget_gb, env_file=argomenti.env_file, keepbits=keepbits,
        mesi_totali=len(mesi),
    )
    with blocco_processo(manifest.percorso.with_name(manifest.percorso.name + ".lock")):
        manifest.aggiorna(avvio_utc=adesso_utc(), pid=os.getpid(), keepbits=keepbits,
                          mesi_per_richiesta=argomenti.mesi_per_richiesta,
                          anni_per_richiesta=argomenti.anni_per_richiesta)
        # Un parziale di una richiesta ancora da fare si riprende; gli altri si cancellano.
        da_riprendere = {richiesta.grib(cartella).name + ".partial" for richiesta in richieste}
        for parziale in cartella.glob("*.partial"):
            if parziale.name not in da_riprendere:
                parziale.unlink()
        for descrittore in cartella.glob("*.partial.json"):
            if descrittore.name.removesuffix(".json") not in da_riprendere:
                descrittore.unlink()
        if not argomenti.solo_scaricamento:
            # GRIB che nessun mese da ingerire usa piu' (mesi verificati, raggruppamento cambiato).
            in_uso = {voce.get("grib") for voce in manifest.dati["mesi"].values()
                      if voce.get("stato") != "verificato"}
            for avanzo in cartella.glob("quota_*.grib"):
                if avanzo.name not in in_uso:
                    avanzo.unlink()
        for richiesta in richieste:
            if grib_valido(richiesta, cartella, manifest):
                lavoro.scaricate[richiesta.nome] = True
                lavoro.mesi_in_disco += len(richiesta.mesi)
        threading.Thread(target=lavoro.scaricatore, name="scaricatore", daemon=True).start()
        try:
            lavoro.ingestore()
        except Fermata as fermata:
            stampa(f"FERMATO: {fermata}; si riprende rilanciando lo stesso comando")
            return 2
        if argomenti.solo_scaricamento or argomenti.mesi or manifest.dati.get("completo"):
            stampa("FINE")
            return 0
        stampa("tutti i mesi verificati: controllo finale degli array in quota")
        finale = verifica_finale(store, argomenti.soglia_memoria)
        manifest.aggiorna(verifica_finale=finale, completo=finale["corretto"],
                          completato_utc=adesso_utc())
        stampa(f"verifica finale: {json.dumps(finale, sort_keys=True)}")
        stampa("FINE")
        return 0 if finale["corretto"] else 1


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    if argomenti.prova or argomenti.misura_keepbits:
        return esegui(argomenti)
    from dwf.registro import registra_esecuzione

    with registra_esecuzione("scarica_quota_era5"):
        return esegui(argomenti)


if __name__ == "__main__":
    raise SystemExit(main())
