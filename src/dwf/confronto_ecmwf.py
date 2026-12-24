"""Confronto con i modelli di ECMWF: IFS HRES e' la base, AIFS Single il bersaglio da battere.

Calcoli comuni, senza torch. Ogni previsione, nostra o di ECMWF, diventa lo stesso dizionario di
campi `(scadenza, lat, lon)` sulla griglia del dominio (`CAMPI`), passa per le stesse somme degli
errori e per la stessa interpolazione alle stazioni (`misura_corsa`) e si salva nello stesso formato
(`salva_corsa`): le differenze fra i modelli non vengono dai conti. Le corse di ECMWF le misura
`scripts/scarica_confronto_ecmwf.py`; la nostra rete e il rapporto sono in
`scripts/confronta_ecmwf.py`.

I giudici sono tre, perche' nessuno e' neutrale su tutto: le stazioni (temperatura e pioggia);
ERA5, su cui la nostra rete e' addestrata e che quindi la favorisce; l'analisi IFS, da cui partono
le corse di ECMWF e che quindi favorisce loro (non ha la pioggia). Un vantaggio e' solido se regge
con tutti.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dwf.data.operational import cumulata_monotona
from dwf.data.stazioni import salva_atomico
from dwf.data.topography import quota_in_metri
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM, conteggi_da_eventi, somme_24h
from dwf.osservazioni import Stazione
from dwf.punto import GRADIENTE_TERMICO_K_PER_M, interpola_al_punto
from dwf.valutazione_quota import Gruppi, gruppi_di_valutazione, intervallo_variazione_relativa

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from dwf.config import Config

SCADENZE_ORE = tuple(range(6, 121, 6))
GIORNI = len(SCADENZE_ORE) // SLOT_PER_GIORNO
# t2m in gradi C, vento in m/s, tcc in 0-1, pioggia e neve in mm nelle 6 ore che finiscono alla
# scadenza (per una previsione probabilistica il valore atteso), p_tp probabilita' di almeno
# `SOGLIA_PIOGGIA_MM` (0 o 1 per una corsa deterministica).
CAMPI = ("t2m", "u10", "v10", "tcc", "tp6", "sf6", "p_tp")
CAMPI_ALLE_STAZIONI = ("t2m", "tp6", "p_tp")
SOGLIA_PIOGGIA_MM = 0.1
# I decimi di mm in float32 cadono di pochissimo sopra o sotto la soglia.
TOLLERANZA_PIOGGIA_MM = 1e-4
# Nodi conservati di ogni corsa, per rifare i conti sulle Dolomiti senza riscaricarla: nord, sud,
# ovest, est, come le corse IFS di D41 (`datasets/ifs_corse_dolomiti`).
RIQUADRO = (48.0, 45.25, 10.5, 14.5)
VERSIONE_FORMATO = 1

QUANTITA = (
    "n",
    "t2m_abs", "t2m_err", "t2m_quad", "t2m_salti", "t2m_salti_veri",
    "vento_abs", "vento_err", "vento_quad", "vento_salti", "vento_salti_veri",
    "tcc_abs", "tcc_err",
    "tp_n", "tp_abs", "tp_err", "tp_brier", "tp_colpi", "tp_falsi", "tp_mancati",
)  # fmt: skip

# Unita' dichiarate nel GRIB -> (fattore, scarto) verso quelle di `CAMPI`. IFS e AIFS pubblicano
# gli stessi campi in unita' diverse: precipitazioni in m e in kg m-2, nuvole in 0-1 e in %.
CONVERSIONI: dict[str, dict[str, tuple[float, float]]] = {
    "t2m": {"K": (1.0, -273.15)},
    "u10": {"m s**-1": (1.0, 0.0)},
    "v10": {"m s**-1": (1.0, 0.0)},
    "tcc": {"(0 - 1)": (1.0, 0.0), "%": (0.01, 0.0)},
    "tp": {"m": (1000.0, 0.0), "kg m**-2": (1.0, 0.0)},
    "sf": {"m of water equivalent": (1000.0, 0.0), "m": (1000.0, 0.0), "kg m**-2": (1.0, 0.0)},
}


class ConfrontoError(RuntimeError):
    """Corsa, verita' o file del confronto incompleti o incoerenti."""


@dataclass(frozen=True, slots=True)
class ModelloEcmwf:
    """Un modello deterministico di Open Data e la sua parte nel confronto."""

    nome: str
    percorso: str
    ruolo: str


MODELLI_ECMWF = {
    "ifs": ModelloEcmwf("IFS HRES", "ifs", "base"),
    "aifs": ModelloEcmwf("AIFS Single", "aifs-single", "bersaglio"),
}


@dataclass(frozen=True, slots=True)
class Dominio:
    """Nodi della griglia, quota di ERA5 in metri e gruppi di celle su cui si sommano gli errori."""

    latitudini: np.ndarray
    longitudini: np.ndarray
    quota_m: np.ndarray
    gruppi: Gruppi


def leggi_dominio(config: Config) -> Dominio:
    """Griglia, orografia e gruppi (dominio e Dolomiti, per fascia di quota) degli store statici."""
    import zarr

    statici = zarr.open_group(config.static_path, mode="r")
    latitudini, longitudini = statici["latitude"][:], statici["longitude"][:]
    quota = quota_in_metri(statici["z"][:])
    fuoco = config.training.spatial_weighting
    gruppi = gruppi_di_valutazione(
        quota,
        statici["lsm"][:],
        latitudini,
        longitudini,
        center_lat=fuoco.focus_lat,
        center_lon=fuoco.focus_lon,
        radius_deg=fuoco.focus_radius_deg,
    )
    return Dominio(latitudini, longitudini, quota, gruppi)


def leggi_stazioni_dei_punti(store: Path) -> list[Stazione]:
    """Le stazioni dello store per stazione, nell'ordine delle sue colonne."""
    import zarr

    voci = json.loads(zarr.open_group(store, mode="r").attrs["stazioni"])
    return [
        Stazione(v["fonte"], str(v["id"]), v["nome"], v["lat"], v["lon"], v["quota_m"])
        for v in voci
    ]


class VeritaSullaGriglia:
    """I campi osservati alle scadenze di una corsa, da uno store `(slot, lat, lon)` ogni 6 ore in
    unita' ERA5 (K, m/s, 0-1, m)."""

    def __init__(self, percorso: Path, *, con_pioggia: bool) -> None:
        import zarr

        self.percorso = Path(percorso)
        self.con_pioggia = con_pioggia
        self._store = zarr.open_group(self.percorso, mode="r")
        tempo = self._store["valid_time"]
        origine = np.datetime64(tempo.attrs["units"].split("since ")[1].replace(" ", "T"))
        self.istanti = origine + tempo[:].astype("timedelta64[h]")

    def leggi(self, corsa: datetime) -> dict[str, np.ndarray]:
        """`CAMPI` meno `p_tp` (senza tp6 e sf6 se lo store non ha la pioggia)."""
        attesi = np.array([np.datetime64(corsa + timedelta(hours=ore)) for ore in SCADENZE_ORE])
        primo = int(np.searchsorted(self.istanti, attesi[0]))
        tratto = slice(primo, primo + len(attesi))
        if not np.array_equal(self.istanti[tratto], attesi):
            raise ConfrontoError(f"{self.percorso.name} non copre le scadenze della corsa {corsa}")
        campi = {nome: self._store[nome][tratto] for nome in ("t2m", "u10", "v10", "tcc")}
        campi["t2m"] = campi["t2m"] - np.float32(273.15)
        if self.con_pioggia:
            campi["tp6"] = 1000.0 * np.maximum(self._store["tp"][tratto], 0.0)
            campi["sf6"] = np.clip(1000.0 * self._store["sf"][tratto], 0.0, campi["tp6"])
        incompleti = [nome for nome, valori in campi.items() if not np.isfinite(valori).all()]
        if incompleti:
            raise ConfrontoError(f"{self.percorso.name}, corsa {corsa}: {incompleti} non finiti")
        return campi


def in_unita_comuni(campo: str, valori: np.ndarray, unita: str) -> np.ndarray:
    """`valori` di un messaggio nelle unita' di `CAMPI`; errore se l'unita' non e' nota."""
    if unita not in CONVERSIONI[campo]:
        raise ConfrontoError(f"{campo}: unita' {unita!r} inattese, note {list(CONVERSIONI[campo])}")
    fattore, scarto = CONVERSIONI[campo][unita]
    return (np.asarray(valori) * fattore + scarto).astype(np.float32)


def piove(millimetri: np.ndarray) -> np.ndarray:
    """Dove cadono almeno `SOGLIA_PIOGGIA_MM`."""
    return np.asarray(millimetri) >= SOGLIA_PIOGGIA_MM - TOLLERANZA_PIOGGIA_MM


def campi_della_corsa(passi: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Una corsa di ECMWF nei `CAMPI`: t2m, u10, v10 e tcc agli step di `SCADENZE_ORE`, tp e sf
    cumulate dall'inizio della corsa, gia' nelle unita' comuni."""

    def in_6_ore(cumulata: np.ndarray) -> np.ndarray:
        incrementi = np.diff(cumulata_monotona(cumulata), axis=0, prepend=0.0)
        return np.maximum(incrementi, 0.0).astype(np.float32)

    pioggia = in_6_ore(passi["tp"])
    return {
        "t2m": passi["t2m"],
        "u10": passi["u10"],
        "v10": passi["v10"],
        "tcc": np.clip(passi["tcc"], 0.0, 1.0),
        "tp6": pioggia,
        "sf6": np.minimum(in_6_ore(passi["sf"]), pioggia),
        "p_tp": piove(pioggia).astype(np.float32),
    }


def _salti(campo: np.ndarray) -> np.ndarray:
    """|differenza| con la cella a est, zero nell'ultima colonna: quanto il campo e' dettagliato."""
    salti = np.zeros_like(campo)
    salti[..., :-1] = np.abs(np.diff(campo, axis=-1))
    return salti


def _quantita(
    previsti: Mapping[str, np.ndarray], veri: Mapping[str, np.ndarray]
) -> Iterator[tuple[str, np.ndarray]]:
    """I campi da sommare, uno alla volta per non tenerli tutti in memoria."""
    yield "n", np.ones_like(previsti["t2m"])
    vento, vento_vero = (np.hypot(campi["u10"], campi["v10"]) for campi in (previsti, veri))
    for nome, previsto, vero in (
        ("t2m", previsti["t2m"], veri["t2m"]),
        ("vento", vento, vento_vero),
        ("tcc", previsti["tcc"], veri["tcc"]),
    ):
        errore = previsto - vero
        yield f"{nome}_abs", np.abs(errore)
        yield f"{nome}_err", errore
        if nome != "tcc":
            yield f"{nome}_quad", errore**2
            yield f"{nome}_salti", _salti(previsto)
            yield f"{nome}_salti_veri", _salti(vero)
    if "tp6" in veri:
        yield from _quantita_della_pioggia(previsti["tp6"], previsti["p_tp"], veri["tp6"])


def _quantita_della_pioggia(
    previsti_mm: np.ndarray, probabilita: np.ndarray, osservati_mm: np.ndarray
) -> Iterator[tuple[str, np.ndarray]]:
    """Le quantita' `tp_*`; zero dove manca l'osservazione."""
    valido = np.isfinite(osservati_mm)
    osservata = piove(osservati_mm) & valido
    prevista = (probabilita >= 0.5) & valido
    errore = np.where(valido, previsti_mm - osservati_mm, 0.0)
    yield "tp_n", valido
    yield "tp_abs", np.abs(errore)
    yield "tp_err", errore
    yield "tp_brier", np.where(valido, (probabilita - osservata) ** 2, 0.0)
    yield "tp_colpi", prevista & osservata
    yield "tp_falsi", prevista & ~osservata
    yield "tp_mancati", ~prevista & osservata


def somme_sulla_griglia(
    previsti: Mapping[str, np.ndarray], veri: Mapping[str, np.ndarray], maschere: np.ndarray
) -> np.ndarray:
    """Somme `(scadenza, gruppo, QUANTITA)` sulle celle di ogni maschera `(gruppo, lat, lon)`; le
    quantita' della pioggia restano a zero, conteggio compreso, se la verita' non la ha."""
    piatte = maschere.reshape(len(maschere), -1).T.astype(np.float64)
    somme = np.zeros((len(previsti["t2m"]), len(maschere), len(QUANTITA)))
    for nome, campo in _quantita(previsti, veri):
        valori = np.asarray(campo, dtype=np.float64).reshape(len(campo), -1)
        somme[..., QUANTITA.index(nome)] = valori @ piatte
    return somme


def conteggi_24h(
    previsti_mm: np.ndarray,
    osservati_mm: np.ndarray,
    maschere: np.ndarray,
    eventi: np.ndarray | None = None,
) -> np.ndarray:
    """Contingenze `(giorno, soglia, gruppo, [colpi, falsi, mancati, negativi])` degli accumuli di
    24 ore alle `SOGLIE_MM`, dagli accumuli a 6 ore. Con `eventi` `(soglia, giorno, lat, lon)` il
    si' o no previsto e' gia' deciso (le teste per soglia della nostra rete)."""
    osservati = somme_24h(osservati_mm)
    if eventi is None:
        previsti = somme_24h(previsti_mm)
        eventi = np.stack([previsti >= soglia for soglia in SOGLIE_MM])
    return np.stack(
        [
            conteggi_da_eventi(eventi[:, [giorno]], osservati[[giorno]], maschere)
            for giorno in range(len(osservati))
        ]
    )


def alle_stazioni(
    campo: np.ndarray, dominio: Dominio, stazioni: Sequence[Stazione]
) -> np.ndarray:
    """Campo `(..., lat, lon)` interpolato (bilineare) alle stazioni: `(..., stazione)`."""
    valori = [
        interpola_al_punto(campo, dominio.latitudini, dominio.longitudini, s.lat, s.lon)
        for s in stazioni
    ]
    return np.stack(valori, axis=-1).astype(np.float32)


def misura_corsa(
    campi: Mapping[str, np.ndarray],
    corsa: datetime,
    dominio: Dominio,
    era5: VeritaSullaGriglia,
    analisi_ifs: VeritaSullaGriglia,
    stazioni: Sequence[Stazione],
    quota_modello_m: np.ndarray,
    *,
    eventi_neve: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Tutto cio' che il rapporto usa di una previsione nei `CAMPI`: somme contro ERA5 e contro
    l'analisi IFS, contingenze a 24 ore, valori alle stazioni con la quota del modello in quel
    punto, e i nodi del `RIQUADRO`."""
    mancanti = [nome for nome in CAMPI if nome not in campi]
    guasti = [
        nome for nome in CAMPI if nome in campi and not np.isfinite(campi[nome]).all()
    ]
    if mancanti or guasti:
        raise ConfrontoError(f"corsa {corsa}: campi mancanti {mancanti}, non finiti {guasti}")
    maschere = dominio.gruppi.maschere
    veri = era5.leggi(corsa)
    contenuto = {
        "corsa": np.array(corsa.isoformat()),
        "gruppi": np.array(dominio.gruppi.nomi),
        "quantita": np.array(QUANTITA),
        "somme_era5": somme_sulla_griglia(campi, veri, maschere),
        "pioggia24_era5": conteggi_24h(campi["tp6"], veri["tp6"], maschere),
        "neve24_era5": conteggi_24h(campi["sf6"], veri["sf6"], maschere, eventi_neve),
        "somme_ifs": somme_sulla_griglia(campi, analisi_ifs.leggi(corsa), maschere),
        "stazioni_id": np.array([f"{s.fonte}/{s.id}" for s in stazioni]),
        "stazioni_quota_modello": alle_stazioni(quota_modello_m, dominio, stazioni),
    }
    for nome in CAMPI_ALLE_STAZIONI:
        contenuto[f"stazioni_{nome}"] = alle_stazioni(campi[nome], dominio, stazioni)
    nord, sud, ovest, est = RIQUADRO
    righe = np.flatnonzero((dominio.latitudini <= nord) & (dominio.latitudini >= sud))
    colonne = np.flatnonzero((dominio.longitudini >= ovest) & (dominio.longitudini <= est))
    contenuto["riquadro_lat"] = dominio.latitudini[righe]
    contenuto["riquadro_lon"] = dominio.longitudini[colonne]
    contenuto["riquadro_quota"] = quota_modello_m[np.ix_(righe, colonne)].astype(np.float32)
    for nome in CAMPI:
        contenuto[f"riquadro_{nome}"] = campi[nome][:, righe[0] : righe[-1] + 1][
            ..., colonne[0] : colonne[-1] + 1
        ].astype(np.float32)
    return contenuto


def percorso_corsa(cartella: Path, corsa: datetime) -> Path:
    """Il file di una corsa nella cartella di un modello."""
    return cartella / f"{corsa:%Y%m%d%H}.npz"


def salva_corsa(percorso: Path, contenuto: Mapping[str, np.ndarray]) -> None:
    """Scrive in modo atomico il contenuto di `misura_corsa` con la versione del formato."""
    memoria = io.BytesIO()
    np.savez_compressed(memoria, versione_formato=np.int64(VERSIONE_FORMATO), **contenuto)
    salva_atomico(percorso, memoria.getvalue())


def leggi_corsa(percorso: Path) -> dict[str, np.ndarray]:
    """Rilegge un file di `salva_corsa`; errore se e' di un'altra versione del formato."""
    with np.load(percorso, allow_pickle=False) as file:
        contenuto = {nome: file[nome] for nome in file.files}
    versione = int(contenuto.pop("versione_formato", 0))
    if versione != VERSIONE_FORMATO:
        raise ConfrontoError(f"{percorso}: formato {versione}, atteso {VERSIONE_FORMATO}")
    return contenuto


# --------------------------------------------------------------------------- #
# Misure e confronti
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Misura:
    """Una misura come rapporto fra due somme, `fattore * numeratore / denominatore`; con `radice`
    la radice quadrata del rapporto (RMSE). Piu' basso e' meglio."""

    chiave: str
    titolo: str
    numeratore: str
    denominatore: str
    fattore: float = 1.0
    radice: bool = False

    def coppia(self, somme: np.ndarray) -> np.ndarray:
        """Numeratore e denominatore sull'ultimo asse di `somme` `(..., QUANTITA)`."""
        return somme[
            ..., [QUANTITA.index(self.numeratore), QUANTITA.index(self.denominatore)]
        ]

    def valore(self, somme: np.ndarray) -> np.ndarray:
        """La misura da somme `(..., QUANTITA)`; NaN dove il denominatore e' zero."""
        numeratore, denominatore = np.moveaxis(self.coppia(somme), -1, 0)
        rapporto = np.full(np.shape(numeratore), np.nan)
        np.divide(numeratore, denominatore, out=rapporto, where=denominatore > 0)
        rapporto *= self.fattore
        return np.sqrt(rapporto) if self.radice else rapporto


T2M_MAE = Misura("t2m_mae", "Temperatura, MAE (C)", "t2m_abs", "n")
T2M_RMSE = Misura("t2m_rmse", "Temperatura, RMSE (C)", "t2m_quad", "n", radice=True)
VENTO_MAE = Misura("vento_mae", "Vento, MAE (m/s)", "vento_abs", "n")
VENTO_RMSE = Misura("vento_rmse", "Vento, RMSE (m/s)", "vento_quad", "n", radice=True)
TCC_MAE = Misura("tcc_mae", "Nuvole, MAE (punti %)", "tcc_abs", "n", fattore=100.0)
TP_MAE = Misura("tp_mae", "Pioggia in 6 ore, MAE (mm)", "tp_abs", "tp_n")
TP_BRIER = Misura("tp_brier", "Pioggia si' o no in 6 ore, Brier", "tp_brier", "tp_n")

MISURE_PER_GIUDICE: dict[str, tuple[Misura, ...]] = {
    "stazioni": (T2M_MAE, T2M_RMSE, TP_MAE, TP_BRIER),
    "era5": (T2M_MAE, T2M_RMSE, VENTO_MAE, VENTO_RMSE, TCC_MAE, TP_MAE, TP_BRIER),
    "analisi_ifs": (T2M_MAE, T2M_RMSE, VENTO_MAE, VENTO_RMSE, TCC_MAE),
}


class Variazione(NamedTuple):
    """Variazione relativa di una misura (candidata / riferimento - 1) e intervallo al 95%."""

    stima: np.ndarray
    basso: np.ndarray
    alto: np.ndarray


def raccogli_giorni(somme: np.ndarray) -> np.ndarray:
    """Somme `(finestra, scadenza, ...)` per giorno di scadenza, con i giorni insieme in coda:
    `(finestra, GIORNI + 1, ...)`; accetta anche somme gia' per giorno."""
    if somme.shape[1] == len(SCADENZE_ORE):
        somme = somme.reshape(len(somme), GIORNI, SLOT_PER_GIORNO, *somme.shape[2:]).sum(axis=2)
    if somme.shape[1] != GIORNI:
        raise ConfrontoError(f"somme con {somme.shape[1]} tempi, attesi {GIORNI} giorni")
    return np.concatenate([somme, somme.sum(axis=1, keepdims=True)], axis=1)


def variazione(
    candidata: np.ndarray, riferimento: np.ndarray, misura: Misura, blocchi: np.ndarray
) -> Variazione:
    """Variazione appaiata di `misura` da somme `(finestra, ..., QUANTITA)` sulle stesse finestre,
    con l'intervallo jackknife-t a blocchi di D44."""
    with np.errstate(divide="ignore", invalid="ignore"):
        stima = misura.valore(candidata.sum(axis=0)) / misura.valore(riferimento.sum(axis=0)) - 1.0
    basso, alto = intervallo_variazione_relativa(
        misura.coppia(candidata), misura.coppia(riferimento), blocchi
    )
    if misura.radice:
        # L'intervallo e' sul logaritmo del rapporto dei quadrati: per la radice si dimezza.
        basso, alto = np.sqrt(1.0 + basso) - 1.0, np.sqrt(1.0 + alto) - 1.0
    return Variazione(stima, basso, alto)


def esito(basso: float, alto: float) -> str:
    """Verdetto di una variazione d'errore: `meglio` o `peggio` solo se l'intervallo sta tutto da
    una parte dello zero, altrimenti `pari`."""
    if not (np.isfinite(basso) and np.isfinite(alto)):
        return "non stimabile"
    if alto < 0.0:
        return "meglio"
    return "peggio" if basso > 0.0 else "pari"


def ets(tabella: np.ndarray) -> np.ndarray:
    """Equitable threat score da contingenze `(..., [colpi, falsi, mancati, negativi])`: 1 e'
    perfetto, 0 e' il caso; NaN senza eventi."""
    colpi, falsi, mancati, negativi = np.moveaxis(np.asarray(tabella, dtype=np.float64), -1, 0)
    totale = colpi + falsi + mancati + negativi
    with np.errstate(divide="ignore", invalid="ignore"):
        casuali = (colpi + falsi) * (colpi + mancati) / totale
        return (colpi - casuali) / (colpi + falsi + mancati - casuali)


def bias_di_frequenza(tabella: np.ndarray) -> np.ndarray:
    """Eventi previsti / eventi osservati da contingenze `(..., 4)`; NaN senza eventi osservati."""
    colpi, falsi, mancati, _ = np.moveaxis(np.asarray(tabella, dtype=np.float64), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(colpi + mancati > 0, (colpi + falsi) / (colpi + mancati), np.nan)


def t2m_alla_quota(t2m: np.ndarray, quota_modello_m: np.ndarray, quota_m: np.ndarray) -> np.ndarray:
    """Temperature `(..., stazione)` riportate dalla quota del modello a quella della stazione."""
    return t2m + GRADIENTE_TERMICO_K_PER_M * (quota_m - quota_modello_m)


def senza_errore_medio(previste: np.ndarray, vere: np.ndarray) -> np.ndarray:
    """Previsioni `(finestra, scadenza, stazione)` meno il loro errore medio per scadenza e
    stazione: a ogni modello, allo stesso modo, quello che toglierebbe una correzione locale."""
    valide = np.isfinite(vere)
    numero = valide.sum(axis=0)
    somma = np.where(valide, previste - vere, 0.0).sum(axis=0)
    medio = np.divide(somma, numero, out=np.zeros_like(somma), where=numero > 0)
    return previste - medio


def somme_alle_stazioni(
    t2m: np.ndarray,
    t2m_vera: np.ndarray,
    tp6: np.ndarray,
    p_tp: np.ndarray,
    tp6_vera: np.ndarray,
    maschere: np.ndarray,
) -> np.ndarray:
    """Somme `(finestra, scadenza, gruppo, QUANTITA)` da valori `(finestra, scadenza, stazione)`;
    `maschere` `(gruppo, stazione)`. Vento e nuvole restano a zero: alle stazioni non ci sono."""
    valide = np.isfinite(t2m_vera)
    errore = np.where(valide, t2m - t2m_vera, 0.0)
    campi = {
        "n": valide,
        "t2m_abs": np.abs(errore),
        "t2m_err": errore,
        "t2m_quad": errore**2,
        **dict(_quantita_della_pioggia(tp6, p_tp, tp6_vera)),
    }
    somme = np.zeros((*t2m.shape[:2], len(maschere), len(QUANTITA)))
    piatte = maschere.T.astype(np.float64)
    for nome, valori in campi.items():
        somme[..., QUANTITA.index(nome)] = np.asarray(valori, dtype=np.float64) @ piatte
    return somme


def conteggi_24h_alle_stazioni(
    tp6: np.ndarray, tp6_vera: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """Contingenze `(finestra, giorno, soglia, gruppo, 4)` della pioggia in 24 ore alle stazioni;
    un giorno conta solo con le quattro osservazioni."""
    forma = (len(tp6), GIORNI, SLOT_PER_GIORNO, tp6.shape[-1])
    previsti = tp6.astype(np.float64).reshape(forma).sum(axis=2)
    osservati = tp6_vera.astype(np.float64).reshape(forma).sum(axis=2)
    tabelle = [
        [
            conteggi_da_eventi(
                np.stack([previsti[finestra, [giorno], None] >= s for s in SOGLIE_MM]),
                osservati[finestra, [giorno], None],
                maschere[:, None],
            )
            for giorno in range(GIORNI)
        ]
        for finestra in range(len(tp6))
    ]
    return np.array(tabelle)
