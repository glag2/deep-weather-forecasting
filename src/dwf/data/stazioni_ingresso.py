"""Osservazioni di stazione come ingresso di H: celle, quota, valori a 6 ore e campi densi.

Lo store storico (`scripts/costruisci_stazioni_ingresso.py`, `stazioni_ingresso_una_6h.zarr`) ha
l'asse `slot` dello store ERA5 (stessa origine, passo 6 h) e un asse `cella` con le celle della
griglia che contengono almeno una stazione attiva: `t2m` in gradi C, riportata alla quota ERA5
della cella con -6,5 C/km, e `tp6`, mm nelle 6 ore che finiscono allo slot. Ogni variabile di
una cella viene da una sola stazione, la piu' vicina alla quota della cella fra quelle che la
misurano ancora (`una_per_cella`); NaN dove manca. Lo store della prova A22
(`stazioni_ingresso_6h.zarr`) mediava invece tutte le stazioni della cella. Lo store recente
(`store_recente`, `scripts/aggiorna_stazioni_ingresso.py`) ha le stesse celle e continua l'asse
in esercizio: lo store storico non si tocca, i worker di una corsa lo riaprono a ogni ripresa.

Uso:
    attive = variabili_attive(serie, giorni=30)
    celle = una_per_cella(assegna_celle(stazioni, latitudini, longitudini, quota_m), attive)
    valori = valori_alle_celle(serie, celle, istanti)          # (slot, cella) per variabile
    campi = stazioni_per_istanti(istanti, [store_storico, store_recente(store_storico)])
    # `campi[STAZIONI_T2M]` (gradi C) e `campi[STAZIONI_TP]` (m) vanno in `aggiunti`

Stazioni come punti (`stazioni_punti_6h.zarr`, attributo `tipo` = "punti"): asse `stazione` al
posto di `cella`, tutte le stazioni attive, valori alla quota della stazione senza gradiente
(`valori_alle_stazioni`); la rete riceve un token per stazione (`metadati_stazioni`,
`dwf.data.features.token_stazioni`).
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dwf.data.features import RETI_STAZIONI, STAZIONI_T2M, STAZIONI_TP, ritenta_se_bloccato
from dwf.osservazioni import Stazione, valori_agli_slot
from dwf.persistence import rimuovi_cartella

# Variabile dello store per ciascun canale e fattore verso l'unita' di lavoro (C per `t2m`, m per
# `tp`).
VARIABILI_STORE = {STAZIONI_T2M: ("t2m", 1.0), STAZIONI_TP: ("tp6", 1e-3)}
# Colonna della tabella oraria di `dwf.osservazioni` da cui nasce ogni variabile dello store.
COLONNE_ORARIE = {"t2m": "t2m_c", "tp6": "tp_mm"}
GRADIENTE_C_PER_M = -0.0065
GRAVITA = 9.80665
PASSO_SLOT = timedelta(hours=6)
SUFFISSO_STORICO = "_6h.zarr"
SUFFISSO_RECENTE = "_recente.zarr"
TIPO_PUNTI = "punti"


class StazioniError(RuntimeError):
    """Store, celle o istanti delle stazioni incoerenti."""


@dataclass(frozen=True)
class StazioneCella:
    """Una stazione con la cella della griglia che la contiene e la quota ERA5 della cella."""

    fonte: str
    id: str
    nome: str
    lat: float
    lon: float
    quota_m: float
    cella: int
    riga: int
    colonna: int
    quota_cella_m: float
    # Variabili dello store che la stazione da' alla sua cella; senza il campo (store A22) tutte.
    variabili: tuple[str, ...] = ("t2m", "tp6")


def assegna_celle(
    stazioni: Sequence[Stazione],
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    quota_griglia_m: np.ndarray,
) -> list[StazioneCella]:
    """La cella piu' vicina a ogni stazione dentro il dominio; le celle si numerano in ordine
    di (riga, colonna). Una stazione oltre mezzo passo dal bordo resta fuori."""
    latitudini = np.asarray(latitudini, dtype=np.float64)
    longitudini = np.asarray(longitudini, dtype=np.float64)
    passo_lat = abs(float(latitudini[1] - latitudini[0]))
    passo_lon = abs(float(longitudini[1] - longitudini[0]))
    posizioni = []
    for stazione in stazioni:
        riga = int(np.abs(latitudini - stazione.lat).argmin())
        colonna = int(np.abs(longitudini - stazione.lon).argmin())
        if (
            abs(latitudini[riga] - stazione.lat) > passo_lat / 2 + 1e-9
            or abs(longitudini[colonna] - stazione.lon) > passo_lon / 2 + 1e-9
        ):
            continue
        posizioni.append((stazione, riga, colonna))
    celle = sorted({(riga, colonna) for _, riga, colonna in posizioni})
    numero = {cella: indice for indice, cella in enumerate(celle)}
    return [
        StazioneCella(
            stazione.fonte, stazione.id, stazione.nome, stazione.lat, stazione.lon,
            stazione.quota_m, numero[(riga, colonna)], riga, colonna,
            float(quota_griglia_m[riga, colonna]),
        )
        for stazione, riga, colonna in sorted(posizioni, key=lambda voce: (voce[1], voce[2]))
    ]


def variabili_attive(
    serie: Mapping[tuple[str, str], pd.DataFrame], giorni: float
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Per (fonte, id), le variabili dello store con un dato negli ultimi `giorni` prima
    dell'ultimo dato della sua rete: quelle che una previsione puo' ancora ricevere. Le reti
    si scaricano in giorni diversi, quindi il riferimento e' per rete e non globale."""
    ultimi: dict[tuple[tuple[str, str], str], pd.Timestamp] = {}
    for chiave, tabella in serie.items():
        for nome, colonna in COLONNE_ORARIE.items():
            if colonna in tabella:
                valide = tabella[colonna].dropna()
                if not valide.empty:
                    ultimi[(chiave, nome)] = valide.index.max()
    fine_rete: dict[str, pd.Timestamp] = {}
    for ((fonte, _), _), istante in ultimi.items():
        fine_rete[fonte] = max(fine_rete.get(fonte, istante), istante)
    attive: dict[tuple[str, str], list[str]] = {}
    for (chiave, nome), istante in ultimi.items():
        if istante >= fine_rete[chiave[0]] - pd.Timedelta(days=giorni):
            attive.setdefault(chiave, []).append(nome)
    return {chiave: tuple(nomi) for chiave, nomi in attive.items()}


def una_per_cella(
    celle: Sequence[StazioneCella], attive: Mapping[tuple[str, str], Sequence[str]]
) -> list[StazioneCella]:
    """Per ogni cella e variabile la sola stazione attiva con la quota piu' vicina a quella
    ERA5 della cella (a parita', l'ordine di fonte e id). La media di vetta e fondovalle,
    ridotte alla quota con un gradiente fisso, sbaglia proprio nelle inversioni invernali.
    Le stazioni mai scelte escono e le celle si rinumerano in ordine di (riga, colonna)."""
    per_cella: dict[int, list[StazioneCella]] = {}
    for voce in celle:
        per_cella.setdefault(voce.cella, []).append(voce)
    scelte: dict[tuple[str, str], list[str]] = {}
    for voci in per_cella.values():
        for nome in COLONNE_ORARIE:
            candidate = [voce for voce in voci if nome in attive.get((voce.fonte, voce.id), ())]
            if candidate:
                vicina = min(
                    candidate,
                    key=lambda voce: (abs(voce.quota_m - voce.quota_cella_m), voce.fonte, voce.id),
                )
                scelte.setdefault((vicina.fonte, vicina.id), []).append(nome)
    tenute = [voce for voce in celle if (voce.fonte, voce.id) in scelte]
    numero = {
        cella: indice
        for indice, cella in enumerate(sorted({(voce.riga, voce.colonna) for voce in tenute}))
    }
    return [
        replace(
            voce,
            cella=numero[(voce.riga, voce.colonna)],
            variabili=tuple(scelte[(voce.fonte, voce.id)]),
        )
        for voce in tenute
    ]


def store_recente(storico: Path) -> Path:
    """Lo store recente che continua `storico`: `<nome>_6h.zarr` -> `<nome>_recente.zarr`."""
    storico = Path(storico)
    if not storico.name.endswith(SUFFISSO_STORICO):
        raise StazioniError(f"Lo store storico deve finire per {SUFFISSO_STORICO}: {storico}")
    return storico.with_name(storico.name.removesuffix(SUFFISSO_STORICO) + SUFFISSO_RECENTE)


def celle_uniche(celle: Sequence[StazioneCella]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Riga, colonna e quota ERA5 di ogni cella, nell'ordine dei numeri di cella."""
    per_numero = {voce.cella: voce for voce in celle}
    ordine = range(len(per_numero))
    if sorted(per_numero) != list(ordine):
        raise StazioniError("Numeri di cella non consecutivi")
    return (
        np.array([per_numero[n].riga for n in ordine], dtype=np.int32),
        np.array([per_numero[n].colonna for n in ordine], dtype=np.int32),
        np.array([per_numero[n].quota_cella_m for n in ordine], dtype=np.float32),
    )


def riduci_alla_quota(
    t2m_c: np.ndarray, quota_stazione_m: float, quota_cella_m: float
) -> np.ndarray:
    """Temperatura della stazione portata alla quota della cella con il gradiente standard."""
    return t2m_c + GRADIENTE_C_PER_M * (quota_cella_m - quota_stazione_m)


def valori_alle_celle(
    serie: Mapping[tuple[str, str], pd.DataFrame],
    celle: Sequence[StazioneCella],
    istanti: Sequence[datetime],
) -> dict[str, np.ndarray]:
    """`t2m` (gradi C alla quota della cella) e `tp6` (mm) `(istante, cella)`: per ogni variabile
    media delle stazioni valide che la danno alla cella (`StazioneCella.variabili`; una sola
    con `una_per_cella`); NaN dove nessuna. `serie` va da (fonte, id) alla tabella oraria UTC
    di `dwf.osservazioni` (colonne `t2m_c`, `tp_mm`)."""
    n_celle = len({voce.cella for voce in celle})
    somme = {nome: np.zeros((len(istanti), n_celle)) for nome in ("t2m", "tp6")}
    conteggi = {nome: np.zeros((len(istanti), n_celle)) for nome in ("t2m", "tp6")}
    for voce in celle:
        tabella = serie.get((voce.fonte, voce.id))
        if tabella is None or tabella.empty:
            continue
        t2m, tp6 = valori_agli_slot(tabella, list(istanti))
        t2m = riduci_alla_quota(t2m, voce.quota_m, voce.quota_cella_m)
        for nome, valori in (("t2m", t2m), ("tp6", tp6)):
            if nome not in voce.variabili:
                continue
            validi = np.isfinite(valori)
            somme[nome][validi, voce.cella] += valori[validi]
            conteggi[nome][validi, voce.cella] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            nome: np.where(
                conteggi[nome] > 0, somme[nome] / conteggi[nome], np.nan
            ).astype(np.float32)
            for nome in somme
        }


def campi_densi(
    valori: np.ndarray, righe: np.ndarray, colonne: np.ndarray, forma: tuple[int, int]
) -> np.ndarray:
    """Da `(istante, cella)` a `(istante, lat, lon)`: NaN fuori dalle celle con stazioni."""
    campi = np.full((valori.shape[0], *forma), np.nan, dtype=np.float32)
    campi[:, righe, colonne] = valori
    return campi


def valori_alle_stazioni(
    serie: Mapping[tuple[str, str], pd.DataFrame],
    stazioni: Sequence[StazioneCella],
    istanti: Sequence[datetime],
) -> dict[str, np.ndarray]:
    """`t2m` (gradi C alla quota della stazione, senza gradiente) e `tp6` (mm)
    `(istante, stazione)` nell'ordine di `stazioni`; NaN dove manca il dato."""
    valori = {nome: np.full((len(istanti), len(stazioni)), np.nan, dtype=np.float32)
              for nome in ("t2m", "tp6")}
    for posizione, voce in enumerate(stazioni):
        tabella = serie.get((voce.fonte, voce.id))
        if tabella is None or tabella.empty:
            continue
        t2m, tp6 = valori_agli_slot(tabella, list(istanti))
        valori["t2m"][:, posizione] = t2m
        valori["tp6"][:, posizione] = tp6
    return valori


def metadati_stazioni(
    stazioni: Sequence[StazioneCella], latitudini: np.ndarray, longitudini: np.ndarray
) -> np.ndarray:
    """`(stazione, STAZIONE_GEOMETRIA + STAZIONE_DESCRITTORI)` per i token: posizione esatta in
    celle della griglia (latitudini decrescenti come in ERA5), coseno della latitudine, quote in
    km, scarto dalla quota ERA5 della cella piu' vicina, latitudine e longitudine, rete."""
    latitudini = np.asarray(latitudini, dtype=np.float64)
    longitudini = np.asarray(longitudini, dtype=np.float64)
    passo_lat = float(latitudini[0] - latitudini[1])
    passo_lon = float(longitudini[1] - longitudini[0])
    righe = []
    for voce in stazioni:
        reti = [1.0 if voce.fonte == rete else 0.0 for rete in RETI_STAZIONI]
        righe.append([
            (latitudini[0] - voce.lat) / passo_lat,
            (voce.lon - longitudini[0]) / passo_lon,
            np.cos(np.radians(voce.lat)),
            voce.quota_m / 1000.0,
            voce.quota_cella_m / 1000.0,
            (voce.quota_m - voce.quota_cella_m) / 1000.0,
            voce.lat / 90.0,
            voce.lon / 180.0,
            *reti,
        ])
    return np.asarray(righe, dtype=np.float32).reshape(len(stazioni), -1)


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


# I file appena scritti restano bloccati per qualche istante (scansioni, OneDrive): la rinomina
# della cartella fallisce con WinError 5 finche' non si liberano.
_rinomina = ritenta_se_bloccato(os.replace)


def _sostituisci_store(dati: Any, percorso: Path) -> None:
    """Scrive accanto e poi rinomina: una scrittura fallita lascia intatto lo store di prima."""
    # `to_zarr(mode="w")` cancellerebbe prima lo store, e su OneDrive rmdir fallisce (WinError 5).
    nuovo = percorso.with_name(percorso.name + ".nuovo")
    vecchio = percorso.with_name(percorso.name + ".vecchio")
    for avanzo in (nuovo, vecchio):
        if avanzo.exists():
            ritenta_se_bloccato(rimuovi_cartella)(avanzo)
    dati.to_zarr(nuovo, mode="w-", consolidated=True)
    if percorso.exists():
        _rinomina(percorso, vecchio)
    try:
        _rinomina(nuovo, percorso)
    except OSError:
        if vecchio.exists():
            _rinomina(vecchio, percorso)
        raise
    if vecchio.exists():
        # Se resta bloccato lo toglie la scrittura successiva.
        with contextlib.suppress(OSError):
            rimuovi_cartella(vecchio)


def scrivi_store(
    percorso: Path,
    istanti: Sequence[datetime],
    valori: Mapping[str, np.ndarray],
    celle: Sequence[StazioneCella],
    *,
    primo_slot: int,
    attributi: Mapping[str, object] | None = None,
) -> None:
    """Scrive lo store intero, sostituendo quello che c'era (pochi MB: si riscrive ogni volta)."""
    import xarray as xr

    righe, colonne, quote = celle_uniche(celle)
    dati = xr.Dataset(
        {
            nome: (("slot", "cella"), np.asarray(valori[nome], dtype=np.float32))
            for nome in ("t2m", "tp6")
        },
        coords={
            "slot": np.arange(primo_slot, primo_slot + len(istanti), dtype=np.int64),
            "valid_time": ("slot", pd.DatetimeIndex(istanti).values.astype("datetime64[ns]")),
            "cella": np.arange(len(righe), dtype=np.int32),
            "riga": ("cella", righe),
            "colonna": ("cella", colonne),
            "quota_cella_m": ("cella", quote),
        },
        attrs={
            "stazioni": json.dumps([asdict(voce) for voce in celle], ensure_ascii=False),
            "unita": "t2m gradi C alla quota ERA5 della cella (-6,5 C/km); tp6 mm nelle 6 h che "
                     "finiscono allo slot; per variabile media delle stazioni che la danno alla "
                     "cella (attributo stazioni, campo variabili)",
            **dict(attributi or {}),
        },
    )
    _sostituisci_store(dati, Path(percorso))


def scrivi_store_punti(
    percorso: Path,
    istanti: Sequence[datetime],
    valori: Mapping[str, np.ndarray],
    stazioni: Sequence[StazioneCella],
    *,
    primo_slot: int,
    attributi: Mapping[str, object] | None = None,
) -> None:
    """Come `scrivi_store`, con l'asse `stazione` nell'ordine di `stazioni` e `tipo` = punti."""
    import xarray as xr

    dati = xr.Dataset(
        {
            nome: (("slot", "stazione"), np.asarray(valori[nome], dtype=np.float32))
            for nome in ("t2m", "tp6")
        },
        coords={
            "slot": np.arange(primo_slot, primo_slot + len(istanti), dtype=np.int64),
            "valid_time": ("slot", pd.DatetimeIndex(istanti).values.astype("datetime64[ns]")),
            "stazione": np.arange(len(stazioni), dtype=np.int32),
        },
        attrs={
            "tipo": TIPO_PUNTI,
            "stazioni": json.dumps([asdict(voce) for voce in stazioni], ensure_ascii=False),
            "unita": "t2m gradi C alla quota della stazione; tp6 mm nelle 6 h che finiscono "
                     "allo slot",
            **dict(attributi or {}),
        },
    )
    _sostituisci_store(dati, Path(percorso))


def stazioni_punti_per_istanti(
    istanti: Sequence[datetime], archivi: Sequence[Path]
) -> tuple[dict[str, np.ndarray], list[StazioneCella]]:
    """`STAZIONI_T2M` e `STAZIONI_TP` `(istante, stazione)` nelle unita' di lavoro e le stazioni
    degli store per stazione. Per ogni istante vale il primo store che lo contiene; uno store
    assente non conta. Gli store devono avere le stesse stazioni."""
    import xarray as xr

    presenti = [Path(percorso) for percorso in archivi if Path(percorso).exists()]
    if not presenti:
        raise StazioniError(f"Nessuno store delle stazioni fra {[str(p) for p in archivi]}")
    stazioni = celle_dello_store(presenti[0])
    valori = {nome: np.full((len(istanti), len(stazioni)), np.nan, dtype=np.float32)
              for nome in VARIABILI_STORE}
    da_coprire = {
        np.datetime64(_senza_fuso(istante), "ns"): posizione
        for posizione, istante in enumerate(istanti)
    }
    for percorso in presenti:
        if celle_dello_store(percorso) != stazioni:
            raise StazioniError("Gli store delle stazioni hanno stazioni diverse")
        with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
            tempi = np.asarray(dati["valid_time"].values).astype("datetime64[ns]")
            for indice, tempo in enumerate(tempi):
                posizione = da_coprire.pop(tempo, None)
                if posizione is None:
                    continue
                for nome, (variabile, fattore) in VARIABILI_STORE.items():
                    valori[nome][posizione] = (
                        np.asarray(dati[variabile].isel(slot=indice).values, dtype=np.float32)
                        * np.float32(fattore)
                    )
    return valori, stazioni


def _senza_fuso(istante: datetime) -> pd.Timestamp:
    tempo = pd.Timestamp(istante)
    return tempo.tz_convert("UTC").tz_localize(None) if tempo.tzinfo is not None else tempo


def celle_dello_store(percorso: Path) -> list[StazioneCella]:
    """Le stazioni e le loro celle, come le ha scritte lo store."""
    import xarray as xr

    with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
        voci = json.loads(dati.attrs["stazioni"])
    for voce in voci:
        if "variabili" in voce:
            voce["variabili"] = tuple(voce["variabili"])
    return [StazioneCella(**voce) for voce in voci]


def stazioni_per_istanti(
    istanti: Sequence[datetime], archivi: Sequence[Path], forma: tuple[int, int]
) -> dict[str, np.ndarray]:
    """Campi `(istante, lat, lon)` di `STAZIONI_T2M` e `STAZIONI_TP` nelle unita' di lavoro, come
    in addestramento. Per ogni istante vale il primo store che lo contiene; uno store assente
    non conta. Gli store devono avere le stesse celle."""
    import xarray as xr

    aperti = [
        xr.open_zarr(percorso, consolidated=True, chunks=None)
        for percorso in archivi
        if Path(percorso).exists()
    ]
    if not aperti:
        raise StazioniError(f"Nessuno store delle stazioni fra {[str(p) for p in archivi]}")
    try:
        righe = np.asarray(aperti[0]["riga"].values)
        colonne = np.asarray(aperti[0]["colonna"].values)
        for dati in aperti[1:]:
            if not (
                np.array_equal(dati["riga"].values, righe)
                and np.array_equal(dati["colonna"].values, colonne)
            ):
                raise StazioniError("Gli store delle stazioni hanno celle diverse")
        posizioni = [
            {tempo: indice for indice, tempo in
             enumerate(np.asarray(dati["valid_time"].values).astype("datetime64[ns]"))}
            for dati in aperti
        ]
        valori = {nome: np.full((len(istanti), len(righe)), np.nan, dtype=np.float32)
                  for nome in VARIABILI_STORE}
        for posizione_istante, istante in enumerate(istanti):
            tempo = pd.Timestamp(istante)
            if tempo.tzinfo is not None:
                tempo = tempo.tz_convert("UTC").tz_localize(None)
            chiave = np.datetime64(tempo, "ns")
            for dati, indice in zip(aperti, posizioni, strict=True):
                posizione = indice.get(chiave)
                if posizione is None:
                    continue
                for nome, (variabile, fattore) in VARIABILI_STORE.items():
                    valori[nome][posizione_istante] = (
                        np.asarray(dati[variabile].isel(slot=posizione).values, dtype=np.float32)
                        * np.float32(fattore)
                    )
                break
    finally:
        for dati in aperti:
            dati.close()
    return {nome: campi_densi(valori[nome], righe, colonne, forma) for nome in VARIABILI_STORE}


__all__ = [
    "COLONNE_ORARIE",
    "GRADIENTE_C_PER_M",
    "STAZIONI_T2M",
    "STAZIONI_TP",
    "TIPO_PUNTI",
    "VARIABILI_STORE",
    "StazioneCella",
    "StazioniError",
    "assegna_celle",
    "campi_densi",
    "celle_dello_store",
    "celle_uniche",
    "metadati_stazioni",
    "riduci_alla_quota",
    "scrivi_store",
    "scrivi_store_punti",
    "stazioni_per_istanti",
    "stazioni_punti_per_istanti",
    "store_recente",
    "una_per_cella",
    "valori_alle_celle",
    "valori_alle_stazioni",
    "variabili_attive",
]
