"""Verifica di P alle stazioni del cerchio delle Dolomiti e ai campi neve Meteotrentino.

Contratto, annotazione del 24/11/2026. Per ogni emissione delle 00 UTC con i campi delle Dolomiti
dei due modelli (`datasets/previsioni/<emissione>_<modello>_dolomiti.npz`):

- alle stazioni d'ingresso nel cerchio delle Dolomiti, il prodotto al punto (interpolazione
  bilineare e gradiente verso la quota della stazione, `dwf.punto`) contro le osservazioni
  successive all'emissione dello store recente: t2m (MAE, bias, percentili dell'errore assoluto) e
  pioggia (Brier dell'occorrenza a 6 h, MAE della somma di 24 h). Riferimenti: IFS delle 00 UTC
  (indicativo), persistenza diurna e climatologia della stazione, ERA5 dello store di verifica.
  La t2m vera e' quella all'istante dello slot (decisione dell'autore del 06/12/2026): per le
  fonti con medie orarie (ARPAV, MeteoSvizzera) la stima `dwf.osservazioni.verita_agli_slot`
  dalle serie orarie degli archivi, (m(t) + m(t + 1 h)) / 2, letti per intero alla verifica; per
  le altre il valore dello store, gia' all'ora piena. La climatologia della stazione usa la stessa
  t2m, la persistenza solo osservazioni disponibili all'emissione: la stessa t2m negli slot prima
  dell'emissione, in quello dell'emissione la t2m dello store (per ARPAV la media dell'ora che
  finisce li', perche' la stima all'istante vorrebbe l'ora dopo). Gli store d'ingresso restano
  come sono;
- ai campi neve Meteotrentino, la SWE attesa sulle 24 h del rilievo del mattino (06-06 UTC, giorni
  1-4) alla cella piu' vicina: POD, FAR, bias e SEDI alle soglie, MAE e bias nei giorni nevosi
  (osservata o almeno una previsione da 1 mm: gli stessi casi per tutte le previsioni).
  Riferimenti: IFS, persistenza del rilievo del giorno dell'emissione, ERA5.

Le coppie sono appaiate (osservazione e tutte le previsioni); gli intervalli al 95% nominale
(copertura per caso in `dwf.valutazione_quota`) sono a blocchi di 10 giorni di emissione (D44; non
stimabili con meno di due blocchi, solo indicativi con meno di dieci): jackknife-t per le
variazioni % e le differenze di SEDI di H contro gli altri (`intervallo_variazione_relativa`,
`intervallo_jackknife_t`), bootstrap per le metriche di una previsione. I risultati sono anche per
fascia di quota della stazione o del campo. ERA5 entra se lo store di verifica esiste; allora
un'emissione senza ERA5 completo resta fuori. Senza `--da` si parte dalla prima emissione dopo il
congelamento di P (D43, `verifica_p.inizio_di_p`); i blocchi contano i giorni dalla prima
emissione verificata.

Uso:
    python scripts/verifica_p_stazioni.py                                  # P, dal congelamento
    python scripts/verifica_p_stazioni.py --da 2026-11-24 --a 2026-11-30   # prove a secco
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.meteotrentino import leggi_campi, leggi_rilievi
from dwf.data.topography import quota_in_metri
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM, conteggi_per_gruppo, sedi
from dwf.osservazioni import (
    FONTI_CON_MEDIE_ORARIE,
    leggi_arpav,
    leggi_meteoswiss,
    verita_agli_slot,
)
from dwf.punto import correggi_t2m_per_quota, pesi_bilineari
from dwf.registro import registra_esecuzione
from dwf.slots import diurnal_reference_index
from dwf.valutazione_quota import (
    FASCE_QUOTA_M,
    blocchi_di_giorni,
    cerchio_di_focus,
    intervallo_jackknife_t,
    intervallo_variazione_relativa,
)

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.valuta_per_quota import BLOCCHI_MINIMI, _rapporto, nota_sui_blocchi  # noqa: E402
from scripts.verifica_neve_campi import (  # noqa: E402
    CARTELLA,
    _numero,
    celle_piu_vicine,
    con_totale,
    errori_nei_giorni_nevosi,
    giorni_con_evento,
    giorni_nevosi_comuni,
    intervallo,
    osservati_allineati,
)
from scripts.verifica_p import (  # noqa: E402
    ARCHIVIO_STEP,
    CARTELLA_PREVISIONI,
    CLIMATOLOGIA,
    CONFIG_P,
    CONFIG_VERIFICA,
    FINE_P,
    GIORNI_PER_BLOCCO,
    IFS,
    MODELLI,
    NOMI,
    PERSISTENZA,
    Verita,
    campi_ifs,
    emissioni_disponibili,
    inizio_di_p,
    leggi_verita,
)

STORE_STAZIONI = RADICE / "datasets" / "stazioni_punti_6h.zarr"
STORE_RECENTE = RADICE / "datasets" / "stazioni_punti_recente.zarr"
CARTELLA_STAZIONI = RADICE / "datasets" / "stazioni"
# Lettore e cartella (sotto `CARTELLA_STAZIONI`) delle serie orarie delle fonti con medie orarie,
# da cui la t2m vera all'istante.
LETTORI_ORARI = {
    "arpav": (leggi_arpav, Path("arpav")),
    "meteoswiss": (leggi_meteoswiss, Path("meteoswiss") / "ogd-smn"),
}
VERITA_T2M = (
    "t2m all'istante dello slot: per ARPAV (e MeteoSvizzera) stimata dalle medie orarie "
    "dell'archivio, (m(t) + m(t + 1 h)) / 2, per le altre reti il valore dello store all'ora piena"
)
ERA5 = "ERA5"
NOMI_FASCE = tuple(nome for nome, _, _ in FASCE_QUOTA_M)
TUTTE = "tutte"
VALORI_CLIMA_MINIMI = 20
LIVELLI_PERCENTILI = (50, 90, 95)
# Istogrammi dell'errore assoluto per i percentili ricampionati: passo e fondo scala in gradi.
PASSO_ISTOGRAMMA = 0.02
FONDO_ISTOGRAMMA = 30.0
GIORNI_EVENTO_MINIMI = 15
# Gli store sono float32: 0,1 mm esatti letti in float64 superano 0,1 di 1,5e-9 mm.
MARGINE_SOGLIA_MM = 1e-6


def soglia_osservata_mm(soglia_tp: float) -> float:
    """Soglia in mm della pioggia osservata per l'occorrenza oltre `soglia_tp` (m), che lascia
    fuori il valore uguale alla soglia anche dopo il passaggio da float32."""
    return 1000.0 * soglia_tp + MARGINE_SOGLIA_MM


# --------------------------------------------------------------------------- #
# Stazioni, interpolazione e riferimenti
# --------------------------------------------------------------------------- #


class Stazioni(NamedTuple):
    """Stazioni scelte: posizione nello store puntuale, anagrafica e quota."""

    indici: np.ndarray
    nomi: tuple[str, ...]
    fonti: tuple[str, ...]
    lat: np.ndarray
    lon: np.ndarray
    quota_m: np.ndarray


def stazioni_del_cerchio(
    anagrafica: Sequence[Mapping],
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    *,
    centro_lat: float,
    centro_lon: float,
    raggio_gradi: float,
) -> tuple[Stazioni, int]:
    """Stazioni con quota nota nel cerchio dei gruppi `dolomiti/*` e dentro il riquadro dei file
    di P, e quante del cerchio ne restano fuori."""
    lat = np.array([float(voce["lat"]) for voce in anagrafica])
    lon = np.array([float(voce["lon"]) for voce in anagrafica])
    quota = np.array([
        np.nan if voce.get("quota_m") is None else float(voce["quota_m"]) for voce in anagrafica
    ])
    # `cerchio_di_focus` lavora su assi di griglia: la diagonale da' ogni stazione col suo punto.
    nel_cerchio = np.diagonal(
        cerchio_di_focus(
            lat, lon, center_lat=centro_lat, center_lon=centro_lon, radius_deg=raggio_gradi
        )
    ) & np.isfinite(quota)
    nel_riquadro = (
        (lat >= np.min(latitudini)) & (lat <= np.max(latitudini))
        & (lon >= np.min(longitudini)) & (lon <= np.max(longitudini))
    )
    scelte = np.flatnonzero(nel_cerchio & nel_riquadro)
    stazioni = Stazioni(
        scelte,
        tuple(str(anagrafica[indice]["nome"]) for indice in scelte),
        tuple(str(anagrafica[indice]["fonte"]) for indice in scelte),
        lat[scelte],
        lon[scelte],
        quota[scelte],
    )
    return stazioni, int((nel_cerchio & ~nel_riquadro).sum())


def maschere_per_fascia(quote: np.ndarray) -> np.ndarray:
    """(gruppo, elemento): tutti, poi ogni fascia di `FASCE_QUOTA_M`."""
    quote = np.asarray(quote, dtype=np.float64)
    return np.stack([
        np.ones(quote.size, dtype=bool),
        *((quote >= minimo) & (quote < massimo) for _, minimo, massimo in FASCE_QUOTA_M),
    ])


def serie_orarie_della_verita(fonti: Sequence[str]) -> dict[tuple[str, str], pd.DataFrame]:
    """Serie orarie per (fonte, codice) delle fonti con medie orarie fra `fonti`, dagli archivi in
    `CARTELLA_STAZIONI` con tutti gli anni: servono anche alla climatologia."""
    serie: dict[tuple[str, str], pd.DataFrame] = {}
    for fonte in sorted(set(fonti) & FONTI_CON_MEDIE_ORARIE):
        lettore, cartella = LETTORI_ORARI[fonte]
        for stazione, tabella in lettore(CARTELLA_STAZIONI / cartella).items():
            serie[(fonte, stazione.id)] = tabella
    return serie


def t2m_vera(
    t2m: np.ndarray,
    istanti: pd.DatetimeIndex,
    fonti: Sequence[str],
    codici: Sequence[str],
    serie: Mapping[tuple[str, str], pd.DataFrame],
) -> np.ndarray:
    """La t2m vera (slot, stazione) agli `istanti` dalla `t2m` di uno store: per le fonti con medie
    orarie il valore all'istante dalle loro `serie` orarie (`verita_agli_slot`, NaN senza la serie
    o senza una delle due ore), per le altre il valore dello store, gia' all'ora piena."""
    vera = np.array(t2m, dtype=np.float64)
    elenco = list(istanti)
    for colonna, (fonte, codice) in enumerate(zip(fonti, codici, strict=True)):
        if fonte not in FONTI_CON_MEDIE_ORARIE:
            continue
        tabella = serie.get((fonte, codice))
        vera[:, colonna] = (
            np.nan if tabella is None else verita_agli_slot(tabella, elenco, fonte)[0]
        )
    return vera


class Interpolazione(NamedTuple):
    """Per stazione i quattro nodi del riquadro (indici piatti) e i loro pesi bilineari."""

    indici: np.ndarray
    pesi: np.ndarray


def interpolazione_bilineare(
    latitudini: np.ndarray, longitudini: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> Interpolazione:
    """I pesi di `dwf.punto.pesi_bilineari` per ogni stazione."""
    indici, pesi = [], []
    for punto_lat, punto_lon in zip(lat, lon, strict=True):
        righe, colonne, pesi_nodi = pesi_bilineari(latitudini, longitudini, punto_lat, punto_lon)
        indici.append([riga * len(longitudini) + colonna for riga in righe for colonna in colonne])
        pesi.append(pesi_nodi.ravel())
    return Interpolazione(np.array(indici, dtype=np.int64), np.array(pesi, dtype=np.float64))


def interpola(campo: np.ndarray, interpolazione: Interpolazione) -> np.ndarray:
    """Campo (..., lat, lon) alle stazioni: (..., stazione)."""
    valori = np.asarray(campo, dtype=np.float64)
    piatto = valori.reshape(*valori.shape[:-2], -1)
    return (piatto[..., interpolazione.indici] * interpolazione.pesi).sum(axis=-1)


def prodotto_alle_stazioni(
    campi: Mapping[str, np.ndarray],
    interpolazione: Interpolazione,
    quota_griglia: np.ndarray,
    quota_stazioni: np.ndarray,
) -> dict[str, np.ndarray]:
    """t2m portata dalla quota della griglia a quella della stazione, probabilita' di pioggia e
    quantita' attesa a 6 h; (scadenza, stazione), unita' dei file di P."""
    return {
        "t2m": correggi_t2m_per_quota(
            interpola(campi["t2m"], interpolazione), quota_griglia, quota_stazioni
        ),
        "prob": interpola(campi["prob_precipitazione"], interpolazione),
        "pioggia_mm": interpola(campi["precipitazione_mm"], interpolazione),
    }


def persistenza_alle_stazioni(
    t2m_prima: np.ndarray, pioggia_prima: np.ndarray, uscite: int, soglia_mm: float
) -> dict[str, np.ndarray]:
    """Dalle osservazioni dei `SLOT_PER_GIORNO` slot fino all'emissione (slot, stazione): per ogni
    scadenza quella alla stessa ora, per le 24 h la somma delle ultime 24 h."""
    indici = [
        diurnal_reference_index(scadenza, SLOT_PER_GIORNO, SLOT_PER_GIORNO)
        for scadenza in range(uscite)
    ]
    pioggia = np.asarray(pioggia_prima, dtype=np.float64)[indici]
    return {
        "t2m": np.asarray(t2m_prima, dtype=np.float64)[indici],
        "prob": np.where(np.isfinite(pioggia), pioggia > soglia_mm, np.nan),
        "somma24_mm": np.broadcast_to(
            np.asarray(pioggia_prima, dtype=np.float64).sum(axis=0),
            (uscite // SLOT_PER_GIORNO, pioggia.shape[1]),
        ),
    }


class ClimaStazioni(NamedTuple):
    """Per (mese, ora, stazione) t2m media e frequenza della pioggia oltre soglia in 6 h; per
    (mese, stazione) la somma media di 24 h (00-24 UTC). NaN sotto `VALORI_CLIMA_MINIMI` valori."""

    t2m: np.ndarray
    occorrenza: np.ndarray
    somma24_mm: np.ndarray


def _media_con_minimo(valori: np.ndarray, minimo: int) -> np.ndarray:
    numero = np.isfinite(valori).sum(axis=0)
    somma = np.nansum(valori, axis=0)
    return np.where(numero >= minimo, somma / np.maximum(numero, 1), np.nan)


def climatologia_stazioni(
    t2m: np.ndarray,
    pioggia: np.ndarray,
    istanti: pd.DatetimeIndex,
    soglia_mm: float,
    minimo: int = VALORI_CLIMA_MINIMI,
) -> ClimaStazioni:
    """Climatologia delle serie a 6 ore (slot, stazione) su istanti consecutivi."""
    if len(istanti) > 1 and not (np.diff(istanti.to_numpy()) == np.timedelta64(6, "h")).all():
        raise ValueError("Le serie delle stazioni non hanno slot consecutivi a 6 ore")
    t2m = np.asarray(t2m, dtype=np.float64)
    pioggia = np.asarray(pioggia, dtype=np.float64)
    oltre = np.where(np.isfinite(pioggia), pioggia > soglia_mm, np.nan)
    mesi = istanti.month.to_numpy() - 1
    ore = istanti.hour.to_numpy() // 6
    forma = (12, SLOT_PER_GIORNO, t2m.shape[1])
    medie, frequenze = np.full(forma, np.nan), np.full(forma, np.nan)
    for mese in range(12):
        for ora in range(SLOT_PER_GIORNO):
            scelti = (mesi == mese) & (ore == ora)
            medie[mese, ora] = _media_con_minimo(t2m[scelti], minimo)
            frequenze[mese, ora] = _media_con_minimo(oltre[scelti], minimo)
    # Giorni 00-24 UTC: gli slot delle 06, 12 e 18 e quello delle 00 del giorno dopo.
    primo = int(np.argmax(ore == 1)) if (ore == 1).any() else len(istanti)
    giorni = (len(istanti) - primo) // SLOT_PER_GIORNO
    coda = primo + giorni * SLOT_PER_GIORNO
    somme = pioggia[primo:coda].reshape(giorni, SLOT_PER_GIORNO, -1).sum(axis=1)
    mesi_giorni = mesi[primo:coda:SLOT_PER_GIORNO]
    somma24 = np.full((12, t2m.shape[1]), np.nan)
    for mese in range(12):
        somma24[mese] = _media_con_minimo(somme[mesi_giorni == mese], minimo)
    return ClimaStazioni(medie, frequenze, somma24)


def climatologia_alle_scadenze(
    clima: ClimaStazioni, istanti: Sequence[datetime], giorni: Sequence[date]
) -> dict[str, np.ndarray]:
    """La climatologia per gli `istanti` delle scadenze e i `giorni` 00-24 UTC."""
    mesi = [istante.month - 1 for istante in istanti]
    ore = [istante.hour // 6 for istante in istanti]
    return {
        "t2m": clima.t2m[mesi, ore],
        "prob": clima.occorrenza[mesi, ore],
        "somma24_mm": clima.somma24_mm[[giorno.month - 1 for giorno in giorni]],
    }


def somma_24h(serie_6h: np.ndarray) -> np.ndarray:
    """Somme 00-24 UTC (giorno, ...) di una serie (scadenza, ...) emessa alle 00 UTC."""
    valori = np.asarray(serie_6h, dtype=np.float64)
    giorni = valori.shape[0] // SLOT_PER_GIORNO
    return valori[: giorni * SLOT_PER_GIORNO].reshape(
        giorni, SLOT_PER_GIORNO, *valori.shape[1:]
    ).sum(axis=1)


# --------------------------------------------------------------------------- #
# Neve ai campi
# --------------------------------------------------------------------------- #


def swe_attesa_6h(campi: Mapping[str, np.ndarray]) -> np.ndarray:
    """SWE attesa a 6 ore (mm) dei campi di P o di IFS: la `neve_swe_mm` del prodotto."""
    probabilita = np.asarray(campi["prob_precipitazione"], dtype=np.float64)
    frazione = np.zeros_like(probabilita)
    np.divide(campi["prob_neve"], probabilita, out=frazione, where=probabilita > 0)
    return np.asarray(campi["precipitazione_mm"], dtype=np.float64) * frazione


def swe_era5_6h(tp: np.ndarray, sf: np.ndarray, soglia_tp: float) -> np.ndarray:
    """SWE di ERA5 a 6 ore (mm), la verita' di `neve_della_finestra`: `tp` x frazione di neve."""
    tp = np.asarray(tp, dtype=np.float64)
    neve = np.clip(np.asarray(sf, dtype=np.float64), 0.0, tp)
    return 1000.0 * np.where(tp > soglia_tp, neve, 0.0)


def swe_06_06(swe_6h: np.ndarray) -> np.ndarray:
    """Somme 06-06 UTC (giorno, ...) di una serie (scadenza, ...) emessa alle 00 UTC.

    Il giorno k (da 1) sono le scadenze da +24k-12 a +24k+6 h (indici 4k-3...4k): finiscono alle
    06 UTC del giorno dell'emissione + k, la data del rilievo del mattino. Il giorno che finirebbe
    dopo l'ultima scadenza resta fuori.
    """
    valori = np.asarray(swe_6h, dtype=np.float64)
    giorni = (valori.shape[0] - 1) // SLOT_PER_GIORNO
    return np.stack([
        valori[SLOT_PER_GIORNO * giorno + 1 : SLOT_PER_GIORNO * (giorno + 1) + 1].sum(axis=0)
        for giorno in range(giorni)
    ])


# --------------------------------------------------------------------------- #
# Somme, bootstrap e metriche
# --------------------------------------------------------------------------- #


def appaia(*serie: np.ndarray) -> list[np.ndarray]:
    """Le stesse coppie per tutte le serie: NaN dove una qualunque non e' finita."""
    valide = np.logical_and.reduce([np.isfinite(valori) for valori in serie])
    return [np.where(valide, valori, np.nan) for valori in serie]


def somme_per_giorno(valori: np.ndarray, maschere: np.ndarray, per_giorno: int) -> np.ndarray:
    """Somme e conteggi dei valori finiti (emissione, 1 + giorno, gruppo, 2) da (emissione,
    scadenza, elemento); l'indice 0 dei giorni li somma tutti."""
    validi = np.isfinite(valori)
    emissioni, scadenze = valori.shape[:2]
    giorni = scadenze // per_giorno
    forma = (emissioni, giorni, per_giorno, valori.shape[2])
    somme = np.where(validi, valori, 0.0)[:, : giorni * per_giorno].reshape(forma).sum(axis=2)
    conteggi = validi[:, : giorni * per_giorno].reshape(forma).sum(axis=2)
    piatte = maschere.astype(np.float64).T
    return con_totale(np.stack([somme @ piatte, conteggi @ piatte], axis=-1))


def pesi_bootstrap(blocchi: np.ndarray, *, ripetizioni: int, seme: int) -> np.ndarray:
    """Peso di ogni emissione in ogni ripetizione (ripetizione, emissione), con le stesse estrazioni
    di `valuta_per_quota.ricampiona_a_blocchi`; tutti NaN con meno di `BLOCCHI_MINIMI` blocchi
    distinti, cosi' medie e intervalli ricampionati risultano non stimabili."""
    etichette, inverso = np.unique(blocchi, return_inverse=True)
    if etichette.size < BLOCCHI_MINIMI:
        return np.full((ripetizioni, np.size(blocchi)), np.nan)
    generatore = np.random.default_rng(seme)
    estratti = generatore.integers(0, etichette.size, size=(ripetizioni, etichette.size))
    pesi = np.stack([np.bincount(riga, minlength=etichette.size) for riga in estratti])
    return pesi[:, inverso].astype(np.float64)


def media_ricampionata(somme: np.ndarray, pesi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Media puntuale e ricampionata (ripetizione, ...) da somme (emissione, ..., 2)."""
    totali = somme.sum(axis=0)
    ricampionate = np.tensordot(pesi, somme, axes=(1, 0))
    return (
        _rapporto(totali[..., 0], totali[..., 1]),
        _rapporto(ricampionate[..., 0], ricampionate[..., 1]),
    )


def percentili_ricampionati(
    valori: np.ndarray, pesi: np.ndarray, livelli: Sequence[float] = LIVELLI_PERCENTILI
) -> tuple[np.ndarray, np.ndarray]:
    """Percentili dei valori finiti di (emissione, ...), puntuali (livello,) e ricampionati
    (ripetizione, livello), dagli istogrammi per emissione con passo `PASSO_ISTOGRAMMA`."""
    classi = round(FONDO_ISTOGRAMMA / PASSO_ISTOGRAMMA)
    istogrammi = np.zeros((valori.shape[0], classi))
    for emissione in range(valori.shape[0]):
        dati = valori[emissione][np.isfinite(valori[emissione])]
        posizioni = np.minimum((dati / PASSO_ISTOGRAMMA).astype(np.int64), classi - 1)
        istogrammi[emissione] = np.bincount(posizioni, minlength=classi)
    cumulate = np.cumsum(
        np.concatenate([istogrammi.sum(axis=0, keepdims=True), pesi @ istogrammi]), axis=1
    )
    risultato = np.full((cumulate.shape[0], len(livelli)), np.nan)
    for posizione, livello in enumerate(livelli):
        classe = np.argmax(cumulate >= cumulate[:, -1:] * livello / 100.0, axis=1)
        risultato[:, posizione] = np.where(
            cumulate[:, -1] > 0, (classe + 0.5) * PASSO_ISTOGRAMMA, np.nan
        )
    return risultato[0], risultato[1:]


def _con_ic(puntuale: float, ricampionate: np.ndarray, cifre: int = 3) -> str:
    basso, alto = intervallo(ricampionate)
    return (
        f"{_numero(float(puntuale), cifre)} "
        f"[{_numero(float(basso), cifre)}, {_numero(float(alto), cifre)}]"
    )


def _variazione(candidata: np.ndarray, riferimento: np.ndarray, blocchi: np.ndarray) -> str:
    """Variazione % della candidata rispetto al riferimento [IC 95% jackknife-t] da somme e
    conteggi appaiati (emissione, 2) di una cella di `somme_per_giorno`."""
    totale_c, totale_r = candidata.sum(axis=0), riferimento.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        puntuale = 100.0 * ((totale_c[0] / totale_c[1]) / (totale_r[0] / totale_r[1]) - 1.0)
    if not np.isfinite(puntuale):
        return "-"
    basso, alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
    return (
        f"{puntuale:+.1f}% [{_numero(100.0 * float(basso), 1)}, {_numero(100.0 * float(alto), 1)}]"
    )


def _giorno(indice: int, giorni: int) -> str:
    return f"1-{giorni}" if indice == 0 else str(indice)


# --------------------------------------------------------------------------- #
# Stazioni: raccolta e stampa
# --------------------------------------------------------------------------- #


class CoppieStazioni(NamedTuple):
    """Previsioni e osservazioni appaiate alle stazioni, previsioni nell'ordine di `nomi`."""

    nomi: tuple[str, ...]
    emissioni: list[datetime]
    t2m: np.ndarray
    t2m_oss: np.ndarray
    prob: np.ndarray
    occorrenza: np.ndarray
    somma24: np.ndarray
    somma24_oss: np.ndarray


class Serie(NamedTuple):
    """Osservazioni (slot, stazione) dello store recente e il loro asse dei tempi: la t2m vera e
    quella dello store (per ARPAV la media dell'ora che finisce allo slot, il valore disponibile
    allora), che senza `t2m_dello_store` e' la stessa."""

    istanti: pd.DatetimeIndex
    t2m: np.ndarray
    pioggia: np.ndarray
    t2m_dello_store: np.ndarray | None = None

    def finestra(self, primo: datetime, slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """t2m vera, pioggia e t2m dello store degli `slot` istanti da `primo`; NaN dove lo store
        non arriva."""
        richiesti = pd.date_range(primo, periods=slot, freq="6h")
        posizioni = self.istanti.get_indexer(richiesti)
        dentro = posizioni >= 0
        dello_store = self.t2m if self.t2m_dello_store is None else self.t2m_dello_store
        uscita = []
        for valori in (self.t2m, self.pioggia, dello_store):
            risultato = np.full((slot, valori.shape[1]), np.nan)
            risultato[dentro] = valori[posizioni[dentro]]
            uscita.append(risultato)
        return uscita[0], uscita[1], uscita[2]


def raccogli_stazioni(
    emissioni: Sequence,
    stazioni: Stazioni,
    interpolazione: Interpolazione,
    quota_griglia: np.ndarray,
    osservate: Serie,
    clima: ClimaStazioni,
    corse_ifs: Mapping[datetime, Mapping[str, np.ndarray]],
    verita: Verita | None,
    uscite: int,
    soglia_tp: float,
) -> CoppieStazioni:
    """Previsioni e osservazioni alle stazioni per ogni emissione, appaiate."""
    soglia_mm = soglia_osservata_mm(soglia_tp)
    nomi = (
        *(NOMI[modello] for modello in MODELLI), IFS, PERSISTENZA, CLIMATOLOGIA,
        *((ERA5,) if verita is not None else ()),
    )
    raccolte: dict[str, list[list[np.ndarray]]] = {nome: [[], [], []] for nome in nomi}
    osservazioni: list[list[np.ndarray]] = [[], [], []]
    for emissione in emissioni:
        istante = emissione.istante
        t2m_oss, pioggia_oss, t2m_dello_store = osservate.finestra(
            istante - timedelta(hours=6 * (SLOT_PER_GIORNO - 1)), SLOT_PER_GIORNO + uscite
        )
        istanti = [istante + timedelta(hours=6 * (passo + 1)) for passo in range(uscite)]
        giorni = [istante.date() + timedelta(days=g) for g in range(uscite // SLOT_PER_GIORNO)]
        prodotti = {
            NOMI[modello]: prodotto_alle_stazioni(
                dict(np.load(emissione.file[modello])), interpolazione, quota_griglia,
                stazioni.quota_m,
            )
            for modello in MODELLI
        }
        prodotti[IFS] = prodotto_alle_stazioni(
            corse_ifs[istante], interpolazione, quota_griglia, stazioni.quota_m
        )
        for nome in (*(NOMI[modello] for modello in MODELLI), IFS):
            prodotti[nome]["somma24_mm"] = somma_24h(prodotti[nome]["pioggia_mm"])
        # Allo slot dell'emissione la t2m vera vuole m(t + 1 h), un'ora dopo: si usa lo store.
        t2m_prima = t2m_oss[:SLOT_PER_GIORNO].copy()
        t2m_prima[-1] = t2m_dello_store[SLOT_PER_GIORNO - 1]
        prodotti[PERSISTENZA] = persistenza_alle_stazioni(
            t2m_prima, pioggia_oss[:SLOT_PER_GIORNO], uscite, soglia_mm
        )
        prodotti[CLIMATOLOGIA] = climatologia_alle_scadenze(clima, istanti, giorni)
        if verita is not None:
            finestra = verita.finestra(istante - timedelta(hours=6 * (SLOT_PER_GIORNO - 1)),
                                       SLOT_PER_GIORNO + uscite)
            tp = finestra["tp"][SLOT_PER_GIORNO:]
            prodotti[ERA5] = prodotto_alle_stazioni(
                {
                    "t2m": finestra["t2m"][SLOT_PER_GIORNO:],
                    "prob_precipitazione": (tp > soglia_tp).astype(np.float64),
                    "precipitazione_mm": 1000.0 * tp,
                },
                interpolazione, quota_griglia, stazioni.quota_m,
            )
            prodotti[ERA5]["somma24_mm"] = somma_24h(prodotti[ERA5]["pioggia_mm"])
        dopo = pioggia_oss[SLOT_PER_GIORNO:]
        osservazioni[0].append(t2m_oss[SLOT_PER_GIORNO:])
        osservazioni[1].append(np.where(np.isfinite(dopo), dopo > soglia_mm, np.nan))
        osservazioni[2].append(somma_24h(dopo))
        for nome in nomi:
            for raccolta, chiave in zip(raccolte[nome], ("t2m", "prob", "somma24_mm"), strict=True):
                raccolta.append(np.asarray(prodotti[nome][chiave], dtype=np.float64))
    previsti = [
        np.stack([np.stack(raccolte[nome][indice]) for nome in nomi]) for indice in range(3)
    ]
    osservati = [np.stack(valori) for valori in osservazioni]
    appaiati = [appaia(osservati[indice], *previsti[indice]) for indice in range(3)]
    return CoppieStazioni(
        nomi,
        [emissione.istante for emissione in emissioni],
        np.stack(appaiati[0][1:]), appaiati[0][0],
        np.stack(appaiati[1][1:]), appaiati[1][0],
        np.stack(appaiati[2][1:]), appaiati[2][0],
    )


def stampa_stazioni(
    coppie: CoppieStazioni,
    maschere: np.ndarray,
    gruppi: Sequence[str],
    pesi: np.ndarray,
    blocchi: np.ndarray,
    giorni_per_blocco: int,
) -> None:
    """t2m, Brier della pioggia a 6 h e MAE delle 24 h per gruppo e giorno, H contro gli altri;
    `pesi` del bootstrap per le metriche di una previsione, `blocchi` per le variazioni."""
    errori = coppie.t2m - coppie.t2m_oss[None]
    assoluti = np.abs(errori)
    misure = {
        "MAE": [somme_per_giorno(valori, maschere, SLOT_PER_GIORNO) for valori in assoluti],
        "bias": [somme_per_giorno(valori, maschere, SLOT_PER_GIORNO) for valori in errori],
        "Brier": [
            somme_per_giorno((valori - coppie.occorrenza) ** 2, maschere, SLOT_PER_GIORNO)
            for valori in coppie.prob
        ],
        "MAE24": [
            somme_per_giorno(np.abs(valori - coppie.somma24_oss), maschere, 1)
            for valori in coppie.somma24
        ],
    }
    medie = {
        chiave: [media_ricampionata(somme, pesi) for somme in elenco]
        for chiave, elenco in misure.items()
    }
    giorni = misure["MAE"][0].shape[1] - 1
    print(
        "\n== t2m alle stazioni (C, gradiente -0,56 K/100 m): MAE [IC 95%], bias, percentili "
        "50/90/95 dell'errore assoluto [IC 95%]; per le altre previsioni la variazione del MAE "
        "di H contro di loro [IC 95% jackknife-t] (negativa = H meglio); intervalli a blocchi di "
        f"{giorni_per_blocco} giorni di emissione"
    )
    for colonna, gruppo in enumerate(gruppi):
        for giorno in range(1 + giorni):
            coppie_n = int(misure["MAE"][0][:, giorno, colonna, 1].sum())
            print(f"{gruppo} g{_giorno(giorno, giorni)} ({coppie_n} coppie)")
            for indice, nome in enumerate(coppie.nomi):
                puntuale, ricampionate = medie["MAE"][indice]
                bias = medie["bias"][indice][0][giorno, colonna]
                scelte = _valori_del_gruppo(assoluti[indice], maschere[colonna], giorno)
                percentili, percentili_r = percentili_ricampionati(scelte, pesi)
                testo = " ".join(
                    f"P{livello} {_con_ic(percentili[p], percentili_r[:, p], 2)}"
                    for p, livello in enumerate(LIVELLI_PERCENTILI)
                )
                confronto = ""
                if indice:
                    confronto = "  H: " + _variazione(
                        misure["MAE"][0][:, giorno, colonna],
                        misure["MAE"][indice][:, giorno, colonna],
                        blocchi,
                    )
                mae = _con_ic(puntuale[giorno, colonna], ricampionate[:, giorno, colonna])
                print(f"  {nome:<12} MAE {mae} bias {_numero(float(bias))} {testo}{confronto}")
    for chiave, titolo in (
        ("Brier", "pioggia a 6 h alle stazioni: Brier dell'occorrenza (> 0,1 mm)"),
        ("MAE24", "pioggia a 24 h (00-24 UTC) alle stazioni: MAE in mm"),
    ):
        print(
            f"\n== {titolo} [IC 95%]; per le altre previsioni la variazione di H contro di loro "
            "[IC 95% jackknife-t] (negativa = H meglio); intervalli a blocchi di "
            f"{giorni_per_blocco} giorni di emissione"
        )
        for colonna, gruppo in enumerate(gruppi):
            for giorno in range(1 + giorni):
                coppie_n = int(misure[chiave][0][:, giorno, colonna, 1].sum())
                parti = []
                for indice, nome in enumerate(coppie.nomi):
                    puntuale, ricampionate = medie[chiave][indice]
                    valore = _con_ic(puntuale[giorno, colonna], ricampionate[:, giorno, colonna])
                    testo = f"{nome} {valore}"
                    if indice:
                        testo += " H: " + _variazione(
                            misure[chiave][0][:, giorno, colonna],
                            misure[chiave][indice][:, giorno, colonna],
                            blocchi,
                        )
                    parti.append(testo)
                etichetta = _giorno(giorno, giorni)
                print(f"{gruppo:<10} g{etichetta:<4} n {coppie_n:>6} | " + " | ".join(parti))


def _valori_del_gruppo(valori: np.ndarray, maschera: np.ndarray, giorno: int) -> np.ndarray:
    """(emissione, coppie) dei valori del gruppo nel giorno (0 = tutti), per i percentili."""
    if giorno:
        valori = valori[:, SLOT_PER_GIORNO * (giorno - 1) : SLOT_PER_GIORNO * giorno]
    return valori[:, :, maschera].reshape(valori.shape[0], -1)


# --------------------------------------------------------------------------- #
# Campi neve: raccolta e stampa
# --------------------------------------------------------------------------- #


class CoppieCampi(NamedTuple):
    """SWE 06-06 UTC (previsione, emissione, giorno, campo) e rilievi (emissione, giorno, campo)."""

    nomi: tuple[str, ...]
    emissioni: list[datetime]
    date: np.ndarray
    swe: np.ndarray
    osservata: np.ndarray


def raccogli_campi(
    emissioni: Sequence,
    righe: np.ndarray,
    colonne: np.ndarray,
    rilievi: pd.DataFrame,
    codici: Sequence[str],
    corse_ifs: Mapping[datetime, Mapping[str, np.ndarray]],
    verita: Verita | None,
    uscite: int,
    soglia_tp: float,
) -> CoppieCampi:
    """SWE attesa 06-06 UTC alla cella piu' vicina a ogni campo e rilievi, appaiati."""
    nomi = (
        *(NOMI[modello] for modello in MODELLI), IFS, PERSISTENZA,
        *((ERA5,) if verita is not None else ()),
    )
    giorni = (uscite - 1) // SLOT_PER_GIORNO
    base = np.array(
        [np.datetime64(emissione.istante.date(), "D") for emissione in emissioni],
        dtype="datetime64[D]",
    )
    date_rilievo = base[:, None] + np.arange(1, giorni + 1)
    osservata = osservati_allineati(rilievi, date_rilievo, codici)
    persistenza = osservati_allineati(rilievi, base[:, None], codici)
    previsioni: dict[str, list[np.ndarray]] = {nome: [] for nome in nomi}
    for emissione in emissioni:
        for modello in MODELLI:
            campi = dict(np.load(emissione.file[modello]))
            previsioni[NOMI[modello]].append(swe_06_06(swe_attesa_6h(campi))[:, righe, colonne])
        corsa = swe_attesa_6h(corse_ifs[emissione.istante])
        previsioni[IFS].append(swe_06_06(corsa)[:, righe, colonne])
        if verita is not None:
            finestra = verita.finestra(emissione.istante + timedelta(hours=6), uscite)
            previsioni[ERA5].append(
                swe_06_06(swe_era5_6h(finestra["tp"], finestra["sf"], soglia_tp))[:, righe, colonne]
            )
    previsioni[PERSISTENZA] = list(np.broadcast_to(persistenza, osservata.shape))
    appaiati = appaia(osservata, *(np.stack(previsioni[nome]) for nome in nomi))
    return CoppieCampi(
        nomi, [e.istante for e in emissioni], date_rilievo, np.stack(appaiati[1:]), appaiati[0]
    )


def somme_campi(
    swe: np.ndarray, osservata: np.ndarray, maschere: np.ndarray, nevosi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per emissione: contingenze (emissione, soglia, 1 + giorno, gruppo, 4) ed errori sulle
    coppie `nevosi` (emissione, giorno, campo) di `giorni_nevosi_comuni`, le stesse per tutte le
    previsioni: (emissione, 1 + giorno, gruppo, [somma |e|, somma e, n])."""
    contingenze = np.stack([
        np.stack([
            conteggi_per_gruppo(swe[emissione, [g]], osservata[emissione, [g]], maschere)
            for g in range(swe.shape[1])
        ], axis=1)
        for emissione in range(swe.shape[0])
    ])
    errori = errori_nei_giorni_nevosi(swe, osservata, nevosi, maschere)
    return con_totale(contingenze), con_totale(errori)


def metriche_contingenza(tabelle: np.ndarray) -> dict[str, np.ndarray]:
    """POD, FAR (falsi allarmi / eventi previsti), bias e SEDI da [successi, falsi, mancati,
    negativi] sull'ultimo asse."""
    successi, falsi, mancati, negativi = np.moveaxis(tabelle, -1, 0)
    pod = _rapporto(successi, successi + mancati)
    # Con tassi NaN `sedi` restituisce NaN, ma np.vectorize lo segnala come valore non valido.
    with np.errstate(invalid="ignore"):
        indice = np.vectorize(sedi, otypes=[np.float64])(pod, _rapporto(falsi, falsi + negativi))
    return {
        "pod": pod,
        "far": _rapporto(falsi, successi + falsi),
        "bias": _rapporto(successi + falsi, successi + mancati),
        "sedi": indice,
    }


def _differenza_sedi(prima: np.ndarray, seconda: np.ndarray) -> np.ndarray:
    """SEDI di `prima` meno quello di `seconda` da tabelle [successi, falsi, mancati, negativi]."""
    return metriche_contingenza(prima)["sedi"] - metriche_contingenza(seconda)["sedi"]


def stampa_campi(
    coppie: CoppieCampi,
    maschere: np.ndarray,
    gruppi: Sequence[str],
    pesi: np.ndarray,
    blocchi: np.ndarray,
    giorni_per_blocco: int,
) -> None:
    """Contingenze della SWE attesa alle soglie ed errori nei giorni nevosi, H contro gli altri;
    `pesi` del bootstrap per le metriche di una previsione, `blocchi` per il jackknife-t delle
    differenze di SEDI e delle variazioni del MAE."""
    nevosi = giorni_nevosi_comuni(coppie.swe, coppie.osservata)
    somme = [somme_campi(swe, coppie.osservata, maschere, nevosi) for swe in coppie.swe]
    giorni_evento = giorni_con_evento(coppie.date, coppie.osservata, maschere)
    giorni = coppie.swe.shape[2]
    print(
        "\n== campi neve Meteotrentino: SWE attesa sulle 24 h del rilievo (06-06 UTC) >= soglia; "
        "POD, FAR (falsi allarmi / eventi previsti), bias, SEDI [IC 95%]; per le altre previsioni "
        "la differenza di SEDI di H contro di loro [IC 95% jackknife-t] (positiva = H meglio); "
        f"g_ev = date con evento (sotto {GIORNI_EVENTO_MINIMI} descrittiva); intervalli a blocchi "
        f"di {giorni_per_blocco} giorni di emissione"
    )
    contingenze = [np.tensordot(pesi, tabelle, axes=(1, 0)) for tabelle, _ in somme]
    puntuali = [metriche_contingenza(tabelle.sum(axis=0)) for tabelle, _ in somme]
    ricampionate = [metriche_contingenza(tabelle) for tabelle in contingenze]
    differenze_sedi = [
        intervallo_jackknife_t(_differenza_sedi, (somme[0][0], tabelle), blocchi)
        for tabelle, _ in somme[1:]
    ]
    for colonna, gruppo in enumerate(gruppi):
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(1 + giorni):
                cella = (posizione, giorno, colonna)
                eventi_giorni = int(giorni_evento[cella])
                nota = "  descrittiva" if eventi_giorni < GIORNI_EVENTO_MINIMI else ""
                etichetta = _giorno(giorno, giorni)
                print(f"{gruppo} {soglia:g} mm g{etichetta} (g_ev {eventi_giorni}){nota}")
                for indice, nome in enumerate(coppie.nomi):
                    metriche = puntuali[indice]
                    sedi_r = ricampionate[indice]["sedi"][(slice(None), *cella)]
                    testo = (
                        f"  {nome:<12} POD {_numero(float(metriche['pod'][cella]))} "
                        f"FAR {_numero(float(metriche['far'][cella]))} "
                        f"bias {_numero(float(metriche['bias'][cella]), 2)} "
                        f"SEDI {_con_ic(metriche['sedi'][cella], sedi_r)}"
                    )
                    if indice:
                        differenza = puntuali[0]["sedi"][cella] - metriche["sedi"][cella]
                        basso, alto = (estremo[cella] for estremo in differenze_sedi[indice - 1])
                        testo += (
                            f"  H: {_numero(float(differenza))} "
                            f"[{_numero(float(basso))}, {_numero(float(alto))}]"
                        )
                    print(testo)
    print(
        "\n== SWE nei giorni con neve osservata o prevista da almeno una previsione (>= 1 mm), gli "
        "stessi per tutte: MAE [IC 95%] e bias in mm; per le altre previsioni la variazione del "
        "MAE di H contro di loro [IC 95% jackknife-t]; intervalli a blocchi di "
        f"{giorni_per_blocco} giorni di emissione"
    )
    medie = [media_ricampionata(errori[..., [0, 2]], pesi) for _, errori in somme]
    for colonna, gruppo in enumerate(gruppi):
        for giorno in range(1 + giorni):
            numero = int(somme[0][1][:, giorno, colonna, 2].sum())
            parti = []
            for indice, nome in enumerate(coppie.nomi):
                puntuale, ricampionate_mae = medie[indice]
                totali = somme[indice][1].sum(axis=0)
                bias = _rapporto(totali[..., 1], totali[..., 2])[giorno, colonna]
                mae = _con_ic(puntuale[giorno, colonna], ricampionate_mae[:, giorno, colonna], 2)
                testo = f"{nome} {mae} bias {_numero(float(bias), 2)}"
                if indice:
                    testo += " H: " + _variazione(
                        somme[0][1][:, giorno, colonna][:, [0, 2]],
                        somme[indice][1][:, giorno, colonna][:, [0, 2]],
                        blocchi,
                    )
                parti.append(testo)
            etichetta = _giorno(giorno, giorni)
            print(f"{gruppo:<10} g{etichetta:<4} n {numero:>5} | " + " | ".join(parti))


# --------------------------------------------------------------------------- #
# Ingresso
# --------------------------------------------------------------------------- #


def _anagrafica(store: xr.Dataset) -> list[dict]:
    voci = store.attrs["stazioni"]
    return json.loads(voci) if isinstance(voci, str) else list(voci)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--da",
        type=date.fromisoformat,
        default=None,
        help="primo giorno; senza, la prima emissione dopo il congelamento di P (D43)",
    )
    parser.add_argument("--a", type=date.fromisoformat, default=FINE_P)
    parser.add_argument("--previsioni", type=Path, default=CARTELLA_PREVISIONI)
    parser.add_argument("--ripetizioni", type=int, default=1000)
    parser.add_argument("--giorni-per-blocco", type=int, default=GIORNI_PER_BLOCCO)
    parser.add_argument("--seme", type=int, default=0)
    args = parser.parse_args()
    if min(args.ripetizioni, args.giorni_per_blocco) < 1:
        parser.error("--ripetizioni e --giorni-per-blocco devono essere positivi")
    if args.da is None:
        args.da, origine = inizio_di_p()
        print(f"inizio della verifica di P: {args.da} ({origine})")
    if args.a < args.da:
        parser.error("--a viene prima di --da")

    config = Config.load(CONFIG_P, project_root=RADICE)
    config_verifica = Config.load(CONFIG_VERIFICA, project_root=RADICE)
    soglia_tp = next(float(b.threshold) for b in config.targets if b.name == "tp")
    uscite = config.windows.output_slots
    emissioni, escluse = emissioni_disponibili(args.previsioni, MODELLI, args.da, args.a)
    if not emissioni:
        raise SystemExit(f"Nessuna emissione con i campi delle Dolomiti di {', '.join(MODELLI)}")
    with np.load(emissioni[0].file[MODELLI[0]]) as primo:
        riquadro = primo["riquadro"].tolist()
        latitudini, longitudini = primo["latitudini"], primo["longitudini"]
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statici:
        quota_riquadro = quota_in_metri(np.asarray(statici["z"].isel(
            latitude=slice(riquadro[0], riquadro[1]), longitude=slice(riquadro[2], riquadro[3])
        ).values))

    verita = None
    if config_verifica.zarr_path.exists():
        verita = leggi_verita(config_verifica, latitudini, longitudini)
    corse_ifs: dict[datetime, dict[str, np.ndarray]] = {}
    usate = []
    for emissione in emissioni:
        corsa = campi_ifs(
            emissione.istante, uscite, latitudini, longitudini, soglia_tp, ARCHIVIO_STEP,
            config_verifica.tables_dir / "ifs",
        )
        if corsa is None:
            escluse.append(f"{emissione.istante:%Y-%m-%d}: step IFS mancanti")
            continue
        if verita is not None and verita.finestra(
            emissione.istante - timedelta(hours=6 * (SLOT_PER_GIORNO - 1)), SLOT_PER_GIORNO + uscite
        ) is None:
            escluse.append(f"{emissione.istante:%Y-%m-%d}: ERA5 incompleto")
            continue
        corse_ifs[emissione.istante] = corsa
        usate.append(emissione)
    if not usate:
        raise SystemExit("Nessuna emissione con IFS (ed ERA5, se c'e' lo store) completi")
    blocchi = blocchi_di_giorni([emissione.istante for emissione in usate], args.giorni_per_blocco)
    pesi = pesi_bootstrap(blocchi, ripetizioni=args.ripetizioni, seme=args.seme)
    distinti = np.unique(blocchi).size
    print(
        f"verifica di P alle stazioni e ai campi neve: {len(usate)} emissioni delle 00 UTC dal "
        f"{args.da} al {args.a} in {distinti} blocchi da {args.giorni_per_blocco} giorni di "
        f"emissione, il primo dal {usate[0].istante:%Y-%m-%d}"
        + nota_sui_blocchi(distinti)
        + f"; modelli {', '.join(MODELLI)}; ERA5: "
        + (f"store fino al {verita.istanti[-1]:%Y-%m-%d %H} UTC" if verita is not None
           else "store di verifica assente, fuori dai riferimenti")
    )
    for motivo in escluse:
        print(f"esclusa {motivo}")

    with xr.open_zarr(STORE_STAZIONI, consolidated=None) as storico, \
            xr.open_zarr(STORE_RECENTE, consolidated=None) as recente:
        anagrafica = _anagrafica(storico)
        if [voce["id"] for voce in _anagrafica(recente)] != [voce["id"] for voce in anagrafica]:
            raise SystemExit("Stazioni diverse fra lo store storico e quello recente")
        pesi_cerchio = config.training.spatial_weighting
        stazioni, fuori = stazioni_del_cerchio(
            anagrafica, latitudini, longitudini, centro_lat=pesi_cerchio.focus_lat,
            centro_lon=pesi_cerchio.focus_lon, raggio_gradi=pesi_cerchio.focus_radius_deg,
        )
        codici = [str(anagrafica[indice]["id"]) for indice in stazioni.indici]
        serie_orarie = serie_orarie_della_verita(stazioni.fonti)
        storici = storico.isel(stazione=stazioni.indici)
        istanti_storici = pd.DatetimeIndex(pd.to_datetime(storici["valid_time"].values))
        clima = climatologia_stazioni(
            t2m_vera(storici["t2m"].values, istanti_storici, stazioni.fonti, codici, serie_orarie),
            storici["tp6"].values,
            istanti_storici,
            soglia_osservata_mm(soglia_tp),
        )
        recenti = recente.isel(stazione=stazioni.indici)
        istanti_recenti = pd.DatetimeIndex(pd.to_datetime(recenti["valid_time"].values))
        osservate = Serie(
            istanti_recenti,
            t2m_vera(recenti["t2m"].values, istanti_recenti, stazioni.fonti, codici, serie_orarie),
            np.asarray(recenti["tp6"].values, dtype=np.float64),
            t2m_dello_store=np.asarray(recenti["t2m"].values, dtype=np.float64),
        )
    interpolazione = interpolazione_bilineare(latitudini, longitudini, stazioni.lat, stazioni.lon)
    quota_griglia = interpola(quota_riquadro, interpolazione)
    maschere = maschere_per_fascia(stazioni.quota_m)
    gruppi = (TUTTE, *NOMI_FASCE)
    print(
        f"\n######## stazioni del cerchio delle Dolomiti: {len(stazioni.indici)} (fuori dal "
        f"riquadro {fuori}); per fascia " + ", ".join(
            f"{nome} {int(maschera.sum())}" for nome, maschera in zip(gruppi, maschere, strict=True)
        ) + "; reti " + ", ".join(
            f"{fonte} {stazioni.fonti.count(fonte)}" for fonte in sorted(set(stazioni.fonti))
        )
    )
    con_medie = [
        (fonte, codice)
        for fonte, codice in zip(stazioni.fonti, codici, strict=True)
        if fonte in FONTI_CON_MEDIE_ORARIE
    ]
    print(
        f"verita' t2m: {VERITA_T2M}; {len(con_medie)} stazioni con medie orarie, "
        f"{sum(chiave not in serie_orarie for chiave in con_medie)} senza serie oraria "
        "nell'archivio: fuori dalla t2m"
    )
    # Le serie orarie di tutti gli anni (~0,7 GB per ARPAV) non servono piu'.
    del serie_orarie
    coppie = raccogli_stazioni(
        usate, stazioni, interpolazione, quota_griglia, osservate, clima, corse_ifs, verita,
        uscite, soglia_tp,
    )
    stampa_stazioni(coppie, maschere, gruppi, pesi, blocchi, args.giorni_per_blocco)

    campi = [
        campo for campo in leggi_campi(CARTELLA).values()
        if np.min(latitudini) <= campo.lat <= np.max(latitudini)
        and np.min(longitudini) <= campo.lon <= np.max(longitudini)
    ]
    codici = [campo.codice for campo in campi]
    rilievi = leggi_rilievi(CARTELLA)
    rilievi = rilievi[rilievi["campo"].isin(codici) & rilievi["swe_mm"].notna()]
    righe, colonne = celle_piu_vicine(campi, latitudini, longitudini)
    quote_campi = np.array([campo.quota_m for campo in campi], dtype=np.float64)
    maschere_campi = maschere_per_fascia(quote_campi)
    coppie_campi = raccogli_campi(
        usate, righe, colonne, rilievi, codici, corse_ifs, verita, uscite, soglia_tp
    )
    print(
        f"\n######## campi neve Meteotrentino: {len(campi)} campi, per fascia " + ", ".join(
            f"{nome} {int(maschera.sum())}"
            for nome, maschera in zip(gruppi, maschere_campi, strict=True)
        ) + f"; coppie emissione-giorno-campo con rilievo e previsioni "
        f"{int(np.isfinite(coppie_campi.osservata).sum())}"
    )
    stampa_campi(coppie_campi, maschere_campi, gruppi, pesi, blocchi, args.giorni_per_blocco)


if __name__ == "__main__":
    with registra_esecuzione("verifica_p_stazioni"):
        main()
