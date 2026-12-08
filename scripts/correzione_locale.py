"""Correzione locale sopra IFS: previsioni alle stazioni delle Dolomiti tarate sulle osservazioni.

Corregge la corsa IFS delle 00 UTC (+6...+120 h, storico di `scripts/scarica_storico_ifs.py`) con le
osservazioni delle stazioni d'ingresso del cerchio (store puntuale storico e recente) e coi rilievi
dei campi neve Meteotrentino:
- t2m: per stazione e scadenza, regressione lineare dell'anomalia dalla climatologia della stazione
  su anomalia di IFS portata alla quota della stazione, anomalia osservata all'emissione e stagione;
  la variante ricca aggiunge l'anomalia di IFS per la stagione, il vento a 10 m di IFS e l'errore
  della corsa del giorno prima alla stessa ora, gia' osservato all'emissione;
- occorrenza della pioggia a 6 h: per scadenza, regressione logistica su tutte le stazioni (pioggia
  di IFS, frequenza climatologica della stazione; la nuvolosita' di IFS e' nello storico solo dal
  21/11/2025); la variante ricca aggiunge il massimo della pioggia di IFS sulle celle e sulle
  scadenze accanto;
- pioggia a 24 h (00-24 UTC) e SWE 06-06 ai campi neve: per giorno di scadenza, regressione mediana
  sulla radice cubica, quindi una previsione della mediana; la SWE di IFS viene dalla neve (sf),
  pubblicata dal 21/11/2025.
La climatologia delle stazioni usa solo gli anni prima del primo giorno dello storico IFS.

Valutazione a origine mobile: ogni mese si stima sui soli giorni precedenti, lasciando fuori quelli
le cui osservazioni arrivano nel mese. Prima si sceglie la variante di t2m e della pioggia sui mesi
di sviluppo (gennaio-agosto 2025, prima della prova): la ricca solo se abbassa il MAE o il Brier di
tutte le stazioni sui giorni 1-5 di almeno `SOGLIA_SCELTA_PERCENTO`. Poi la prova confronta la
correzione con IFS (lo stesso prodotto al punto di `scripts/verifica_p_stazioni.py`), persistenza e
climatologia, con intervalli al 95% a blocchi di 5 giorni di emissione: jackknife-t per le
variazioni e la regola D40 (`intervallo_variazione_relativa`), bootstrap per le medie.

Uso:
    python -u scripts/correzione_locale.py --prova-da 2025-09-01 --prova-a 2026-11-30
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import maximum_filter

from dwf.config import Config
from dwf.data.meteotrentino import leggi_campi, leggi_rilievi
from dwf.data.stazioni import RAGGIO_TERRA_KM
from dwf.data.topography import quota_in_metri
from dwf.neve24 import SLOT_PER_GIORNO
from dwf.punto import VIGO_DI_CADORE
from dwf.registro import registra_esecuzione
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_variazione_relativa
from scripts.scarica_storico_ifs import CARTELLA_STORICO, PRIMO_GIORNO_MIRROR, SCADENZE
from scripts.verifica_neve_campi import CARTELLA, _numero, celle_piu_vicine, osservati_allineati
from scripts.verifica_p import CAMPI_STEP, CONFIG_P, RADICE, campi_da_step
from scripts.verifica_p_stazioni import (
    NOMI_FASCE,
    STORE_RECENTE,
    STORE_STAZIONI,
    TUTTE,
    _anagrafica,
    _con_ic,
    _variazione,
    climatologia_alle_scadenze,
    climatologia_stazioni,
    interpola,
    interpolazione_bilineare,
    maschere_per_fascia,
    media_ricampionata,
    persistenza_alle_stazioni,
    pesi_bootstrap,
    prodotto_alle_stazioni,
    soglia_osservata_mm,
    somma_24h,
    somme_per_giorno,
    stazioni_del_cerchio,
    swe_06_06,
    swe_attesa_6h,
)

CORREZIONE = "correzione"
IFS = "IFS"
PERSISTENZA = "persistenza"
CLIMATOLOGIA = "climatologia"
METODI = (CORREZIONE, IFS, PERSISTENZA, CLIMATOLOGIA)
VIGO = "vigo"
RAGGIO_VIGO_KM = 10.0
RIGHE_MINIME = 60
RIDGE = 1.0
GIORNI_SWE = (SCADENZE - 1) // SLOT_PER_GIORNO
SOGLIE_SWE_MM = (1.0, 10.0)
VARIANTI = ("base", "ricca")
SOGLIA_SCELTA_PERCENTO = 1.0
MASSIMO_FASCIA_PERCENTO = 2.0


# --------------------------------------------------------------------------- #
# Regressioni
# --------------------------------------------------------------------------- #


def _righe_valide(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    valide = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if valide.sum() < RIGHE_MINIME:
        return None
    return x[valide], y[valide]


def _penalita(colonne: int, ridge: float) -> np.ndarray:
    penalita = ridge * np.eye(colonne)
    penalita[0, 0] = 0.0
    return penalita


def regressione_ridge(x: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray | None:
    """Minimi quadrati con penalita' sui coefficienti oltre l'intercetta (colonna 0 di `x`)."""
    righe = _righe_valide(x, y)
    if righe is None:
        return None
    a, b = righe
    return np.linalg.solve(a.T @ a + _penalita(a.shape[1], ridge), a.T @ b)


def regressione_logistica(
    x: np.ndarray, y: np.ndarray, ridge: float = RIDGE, iterazioni: int = 30
) -> np.ndarray | None:
    """Regressione logistica di `y` in {0, 1} col metodo di Newton e la stessa penalita'."""
    righe = _righe_valide(x, y)
    if righe is None:
        return None
    a, b = righe
    penalita = _penalita(a.shape[1], ridge)
    coefficienti = np.zeros(a.shape[1])
    for _ in range(iterazioni):
        probabilita = 1.0 / (1.0 + np.exp(-np.clip(a @ coefficienti, -30.0, 30.0)))
        gradiente = a.T @ (b - probabilita) - penalita @ coefficienti
        hessiana = (a * (probabilita * (1.0 - probabilita))[:, None]).T @ a + penalita
        passo = np.linalg.solve(hessiana, gradiente)
        coefficienti += passo
        if np.max(np.abs(passo)) < 1e-6:
            break
    return coefficienti


def regressione_mediana(
    x: np.ndarray, y: np.ndarray, iterazioni: int = 50, minimo: float = 1e-3
) -> np.ndarray | None:
    """Regressione della mediana (errore assoluto minimo) con minimi quadrati ripesati."""
    righe = _righe_valide(x, y)
    if righe is None:
        return None
    a, b = righe
    coefficienti = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(iterazioni):
        pesi = 1.0 / np.maximum(np.abs(b - a @ coefficienti), minimo)
        nuovi = np.linalg.solve(
            (a * pesi[:, None]).T @ a + 1e-9 * np.eye(a.shape[1]), (a * pesi[:, None]).T @ b
        )
        if np.max(np.abs(nuovi - coefficienti)) < 1e-6:
            return nuovi
        coefficienti = nuovi
    return coefficienti


def _logit(probabilita: np.ndarray) -> np.ndarray:
    limitata = np.clip(probabilita, 1e-3, 1.0 - 1e-3)
    return np.log(limitata / (1.0 - limitata))


# --------------------------------------------------------------------------- #
# Dati
# --------------------------------------------------------------------------- #


class Osservazioni(NamedTuple):
    """Serie a 6 ore regolari (slot, stazione) delle stazioni scelte, storico e recente insieme."""

    istanti: pd.DatetimeIndex
    t2m: np.ndarray
    tp6: np.ndarray

    def posizione(self, istante: datetime) -> int:
        return int((pd.Timestamp(istante) - self.istanti[0]) / pd.Timedelta(hours=6))


def leggi_osservazioni(indici: np.ndarray) -> Osservazioni:
    """Store storico e recente delle stazioni `indici`, su un asse a 6 ore senza buchi."""
    parti, elenchi = [], []
    for percorso in (STORE_STAZIONI, STORE_RECENTE):
        with xr.open_zarr(percorso, consolidated=None) as store:
            elenchi.append([voce["id"] for voce in _anagrafica(store)])
            scelte = store.isel(stazione=indici)
            parti.append(
                (
                    pd.DatetimeIndex(pd.to_datetime(scelte["valid_time"].values)),
                    np.asarray(scelte["t2m"].values, dtype=np.float32),
                    np.asarray(scelte["tp6"].values, dtype=np.float32),
                )
            )
    if elenchi[0] != elenchi[1]:
        raise SystemExit("Stazioni diverse fra lo store storico e quello recente")
    asse = pd.date_range(parti[0][0][0], parti[-1][0][-1], freq="6h")
    t2m = np.full((asse.size, indici.size), np.nan, dtype=np.float32)
    tp6 = np.full_like(t2m, np.nan)
    for istanti, valori_t2m, valori_tp6 in parti:
        posizioni = asse.get_indexer(istanti)
        t2m[posizioni], tp6[posizioni] = valori_t2m, valori_tp6
    return Osservazioni(asse, t2m, tp6)


class Dati(NamedTuple):
    """Per emissione (giorno, scadenza, stazione) e (giorno, giorno di scadenza, campo neve)."""

    giorni: list[date]
    ifs_t2m: np.ndarray
    ifs_prob: np.ndarray
    ifs_pioggia: np.ndarray
    ifs_tp6: np.ndarray
    ifs_tp6_vicino: np.ndarray
    ifs_vento: np.ndarray
    oss_t2m: np.ndarray
    oss_tp6: np.ndarray
    pers_t2m: np.ndarray
    pers_prob: np.ndarray
    pers_somma24: np.ndarray
    clima_t2m: np.ndarray
    clima_prob: np.ndarray
    clima_somma24: np.ndarray
    anomalia_emissione: np.ndarray
    angolo_anno: np.ndarray
    ifs_swe: np.ndarray
    oss_swe: np.ndarray
    pers_swe: np.ndarray
    errore_ieri: np.ndarray


class Contesto(NamedTuple):
    """Stazioni, interpolazione e campi neve fissi per tutte le emissioni."""

    nomi: tuple[str, ...]
    quota_m: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    interpolazione: object
    quota_griglia: np.ndarray
    righe_campi: np.ndarray
    colonne_campi: np.ndarray
    codici_campi: list[str]
    rilievi: pd.DataFrame


def massimo_vicino(campo: np.ndarray) -> np.ndarray:
    """Massimo di un campo (scadenza, lat, lon) sulle celle e sulle scadenze accanto."""
    return maximum_filter(np.asarray(campo, dtype=np.float64), size=3, mode="nearest")


def errore_del_giorno_prima(
    giorni: Sequence[date], oss_t2m: np.ndarray, ifs_t2m: np.ndarray
) -> np.ndarray:
    """(giorno, scadenza, stazione): osservata meno IFS della corsa del giorno prima nelle sue
    prime 24 h (06, 12, 18 e 24 UTC, gia' osservate all'emissione) alla stessa ora della scadenza;
    NaN dove quella corsa manca."""
    errore = np.full(oss_t2m.shape, np.nan, dtype=np.float32)
    posizioni = {giorno: indice for indice, giorno in enumerate(giorni)}
    ore = np.arange(oss_t2m.shape[1]) % SLOT_PER_GIORNO
    for indice, giorno in enumerate(giorni):
        prima = posizioni.get(giorno - timedelta(days=1))
        if prima is not None:
            errore[indice] = (oss_t2m[prima] - ifs_t2m[prima])[ore]
    return errore


def leggi_dati(
    cartella_ifs: Path,
    contesto: Contesto,
    osservazioni: Osservazioni,
    clima,
    soglia_tp: float,
) -> Dati:
    """Le corse IFS salvate con osservazioni, persistenza e climatologia per le stesse scadenze."""
    soglia_mm = soglia_osservata_mm(soglia_tp)
    raccolte: dict[str, list[np.ndarray]] = {
        campo: [] for campo in Dati._fields if campo not in ("giorni", "errore_ieri")
    }
    giorni, riquadro = [], None
    for file in sorted(cartella_ifs.glob("*_ifs_dolomiti.npz")):
        giorno = datetime.strptime(file.name[:10], "%Y%m%d%H").date()
        emissione = datetime(giorno.year, giorno.month, giorno.day)
        zero = osservazioni.posizione(emissione)
        if zero - SLOT_PER_GIORNO + 1 < 0 or zero + SCADENZE >= osservazioni.istanti.size:
            continue
        with np.load(file) as salvato:
            cumulate = {nome: np.asarray(salvato[nome], dtype=np.float64) for nome in CAMPI_STEP}
            assi = (salvato["latitudini"], salvato["longitudini"])
        riquadro = assi if riquadro is None else riquadro
        if not all(np.array_equal(a, b) for a, b in zip(assi, riquadro, strict=True)):
            raise SystemExit(f"{file.name}: riquadro diverso da quello delle altre corse")
        campi = campi_da_step(cumulate, soglia_tp)
        prodotto = prodotto_alle_stazioni(
            campi, contesto.interpolazione, contesto.quota_griglia, contesto.quota_m
        )
        tp6 = 1000.0 * np.maximum(np.diff(cumulate["tp"], axis=0, prepend=0.0), 0.0)
        prima = slice(zero - SLOT_PER_GIORNO + 1, zero + 1)
        dopo = slice(zero + 1, zero + 1 + SCADENZE)
        persistenza = persistenza_alle_stazioni(
            osservazioni.t2m[prima], osservazioni.tp6[prima], SCADENZE, soglia_mm
        )
        istanti = [emissione + timedelta(hours=6 * (passo + 1)) for passo in range(SCADENZE)]
        clima_scadenze = climatologia_alle_scadenze(
            clima, istanti, [giorno + timedelta(days=g) for g in range(SCADENZE // SLOT_PER_GIORNO)]
        )
        date_rilievo = np.datetime64(giorno, "D") + np.arange(1, GIORNI_SWE + 1).astype(
            "timedelta64[D]"
        )
        swe_ifs = swe_06_06(swe_attesa_6h(campi))[:, contesto.righe_campi, contesto.colonne_campi]
        if np.isnan(cumulate["sf"]).all():
            # Senza sf la SWE dei giorni asciutti sarebbe 0 e quella dei piovosi NaN: tutta NaN.
            swe_ifs = np.full_like(swe_ifs, np.nan)
        valori = {
            "ifs_t2m": prodotto["t2m"],
            "ifs_prob": prodotto["prob"],
            "ifs_pioggia": prodotto["pioggia_mm"],
            "ifs_tp6": interpola(tp6, contesto.interpolazione),
            "ifs_tp6_vicino": interpola(massimo_vicino(tp6), contesto.interpolazione),
            "ifs_vento": interpola(
                np.hypot(cumulate["u10"], cumulate["v10"]), contesto.interpolazione
            ),
            "oss_t2m": osservazioni.t2m[dopo],
            "oss_tp6": osservazioni.tp6[dopo],
            "pers_t2m": persistenza["t2m"],
            "pers_prob": persistenza["prob"],
            "pers_somma24": persistenza["somma24_mm"],
            "clima_t2m": clima_scadenze["t2m"],
            "clima_prob": clima_scadenze["prob"],
            "clima_somma24": clima_scadenze["somma24_mm"],
            "anomalia_emissione": osservazioni.t2m[zero] - clima.t2m[giorno.month - 1, 0],
            "angolo_anno": np.array(
                [2.0 * np.pi * istante.timetuple().tm_yday / 365.25 for istante in istanti]
            ),
            "ifs_swe": swe_ifs,
            "oss_swe": osservati_allineati(contesto.rilievi, date_rilievo, contesto.codici_campi),
            "pers_swe": osservati_allineati(
                contesto.rilievi, np.array([np.datetime64(giorno, "D")]), contesto.codici_campi
            ),
        }
        for nome, valore in valori.items():
            raccolte[nome].append(np.asarray(valore, dtype=np.float32))
        giorni.append(giorno)
    if not giorni:
        raise SystemExit(f"Nessuna corsa IFS con osservazioni in {cartella_ifs}")
    impilati = {nome: np.stack(elenco) for nome, elenco in raccolte.items()}
    impilati["errore_ieri"] = errore_del_giorno_prima(
        giorni, impilati["oss_t2m"], impilati["ifs_t2m"]
    )
    return Dati(giorni, **impilati)


# --------------------------------------------------------------------------- #
# Correzione
# --------------------------------------------------------------------------- #


def predittori_t2m(
    dati: Dati, giorni: np.ndarray, scadenza: int, stazione: int, variante: str = "base"
) -> np.ndarray:
    anomalia_ifs = (
        dati.ifs_t2m[giorni, scadenza, stazione] - dati.clima_t2m[giorni, scadenza, stazione]
    )
    anomalia_zero = np.nan_to_num(dati.anomalia_emissione[giorni, stazione], nan=0.0)
    angolo = dati.angolo_anno[giorni, scadenza]
    colonne = [np.ones(giorni.size), anomalia_ifs, anomalia_zero, np.sin(angolo), np.cos(angolo)]
    if variante == "ricca":
        colonne += [
            anomalia_ifs * np.sin(angolo),
            anomalia_ifs * np.cos(angolo),
            dati.ifs_vento[giorni, scadenza, stazione],
            np.nan_to_num(dati.errore_ieri[giorni, scadenza, stazione], nan=0.0),
        ]
    return np.column_stack(colonne)


def predittori_pioggia(
    dati: Dati, giorni: np.ndarray, scadenza: int, soglia_mm: float, variante: str = "base"
) -> np.ndarray:
    tp6 = dati.ifs_tp6[giorni, scadenza]
    frequenza = dati.clima_prob[giorni, scadenza]
    frequenza = np.where(np.isfinite(frequenza), frequenza, np.nanmean(frequenza))
    colonne = [
        np.ones_like(tp6),
        np.cbrt(tp6),
        (tp6 > soglia_mm).astype(np.float64),
        _logit(frequenza),
    ]
    if variante == "ricca":
        colonne.append(np.cbrt(dati.ifs_tp6_vicino[giorni, scadenza]))
    return np.stack(colonne, axis=-1).reshape(-1, len(colonne))


def corregge_t2m(
    dati: Dati, addestramento: np.ndarray, prova: np.ndarray, variante: str
) -> tuple[np.ndarray, int, int]:
    """t2m (giorno, scadenza, stazione) dei giorni di `prova` stimata sui giorni `addestramento`,
    e per quante stazioni e scadenze con osservazioni di prova c'e' la stima su quante sono (dove
    manca resta IFS)."""
    t2m = dati.ifs_t2m[prova].astype(np.float64)
    stimate = osservate = 0
    for scadenza in range(SCADENZE):
        for stazione in range(t2m.shape[2]):
            if not np.isfinite(dati.oss_t2m[prova, scadenza, stazione]).any():
                continue
            osservate += 1
            obiettivo = (
                dati.oss_t2m[addestramento, scadenza, stazione]
                - dati.clima_t2m[addestramento, scadenza, stazione]
            )
            coefficienti = regressione_ridge(
                predittori_t2m(dati, addestramento, scadenza, stazione, variante), obiettivo
            )
            if coefficienti is None:
                continue
            stimata = (
                dati.clima_t2m[prova, scadenza, stazione]
                + predittori_t2m(dati, prova, scadenza, stazione, variante) @ coefficienti
            )
            stimate += int(np.isfinite(stimata).any())
            t2m[:, scadenza, stazione] = np.where(
                np.isfinite(stimata), stimata, t2m[:, scadenza, stazione]
            )
    return t2m, stimate, osservate


def corregge_pioggia(
    dati: Dati, addestramento: np.ndarray, prova: np.ndarray, soglia_mm: float, variante: str
) -> np.ndarray:
    """Probabilita' di pioggia oltre soglia in 6 h (giorno, scadenza, stazione) dei giorni di
    `prova`; dove la stima manca resta IFS."""
    prob = dati.ifs_prob[prova].astype(np.float64)
    for scadenza in range(SCADENZE):
        osservata = dati.oss_tp6[addestramento, scadenza].ravel()
        coefficienti = regressione_logistica(
            predittori_pioggia(dati, addestramento, scadenza, soglia_mm, variante),
            np.where(np.isfinite(osservata), osservata > soglia_mm, np.nan),
        )
        if coefficienti is None:
            continue
        lineare = predittori_pioggia(dati, prova, scadenza, soglia_mm, variante) @ coefficienti
        stimata = (1.0 / (1.0 + np.exp(-np.clip(lineare, -30.0, 30.0)))).reshape(prova.size, -1)
        prob[:, scadenza] = np.where(np.isfinite(stimata), stimata, prob[:, scadenza])
    return prob


def corregge_somme(
    dati: Dati, addestramento: np.ndarray, prova: np.ndarray
) -> dict[str, np.ndarray]:
    """Somma di 24 h (giorno, giorno di scadenza, stazione) e SWE 06-06 (giorno, giorno di
    scadenza, campo) dei giorni di `prova`; dove la stima manca resta IFS."""
    somma24 = _mediana_per_giorno(
        somma_24h(np.moveaxis(dati.ifs_tp6, 1, 0)).swapaxes(0, 1),
        dati.clima_somma24,
        _somma_24h_osservata(dati.oss_tp6),
        addestramento,
        prova,
        somma_24h(np.moveaxis(dati.ifs_pioggia, 1, 0)).swapaxes(0, 1),
    )
    swe = _mediana_per_giorno(
        dati.ifs_swe,
        None,
        dati.oss_swe,
        addestramento,
        prova,
        dati.ifs_swe,
    )
    return {"somma24": somma24, "swe": swe}


def _somma_24h_osservata(tp6: np.ndarray) -> np.ndarray:
    return somma_24h(np.moveaxis(tp6, 1, 0)).swapaxes(0, 1)


def _mediana_per_giorno(
    ifs: np.ndarray,
    clima: np.ndarray | None,
    osservata: np.ndarray,
    addestramento: np.ndarray,
    prova: np.ndarray,
    riserva: np.ndarray,
) -> np.ndarray:
    """Per giorno di scadenza: mediana della radice cubica dell'osservata su radice cubica di IFS
    (e della climatologia), riportata al cubo; dove la stima manca resta `riserva`."""
    previsione = riserva[prova].astype(np.float64)
    for giorno in range(ifs.shape[1]):
        colonne = [np.cbrt(ifs[:, giorno])]
        if clima is not None:
            colonne.append(np.cbrt(clima[:, giorno]))
        x = np.stack([np.ones_like(colonne[0]), *colonne], axis=-1)
        coefficienti = regressione_mediana(
            x[addestramento].reshape(-1, x.shape[-1]),
            np.cbrt(osservata[addestramento, giorno]).ravel(),
        )
        if coefficienti is not None:
            stimata = np.maximum(x[prova] @ coefficienti, 0.0) ** 3
            previsione[:, giorno] = np.where(np.isfinite(stimata), stimata, previsione[:, giorno])
    return previsione


# --------------------------------------------------------------------------- #
# Valutazione
# --------------------------------------------------------------------------- #


def mesi_di_prova(giorni: Sequence[date], da: date, a: date) -> list[tuple[date, date]]:
    """Per ogni mese di calendario fra `da` e `a` che ha emissioni, il suo primo e ultimo giorno
    ristretti a `da`-`a`."""
    mesi = sorted({(giorno.year, giorno.month) for giorno in giorni if da <= giorno <= a})
    return [
        (
            max(date(anno, mese, 1), da),
            min((pd.Timestamp(anno, mese, 1) + pd.offsets.MonthEnd(0)).date(), a),
        )
        for anno, mese in mesi
    ]


def giorni_del_mese(giorni: np.ndarray, inizio: date, fine: date) -> tuple[np.ndarray, np.ndarray]:
    """Indici dei giorni di stima, le cui osservazioni finiscono prima del mese di `inizio`, e di
    quelli da `inizio` a `fine` (stesso mese): il refit parte dal primo del mese anche se la
    prova no."""
    ultimo = inizio.replace(day=1) - timedelta(days=SCADENZE // SLOT_PER_GIORNO + 1)
    return np.flatnonzero(giorni < ultimo), np.flatnonzero((giorni >= inizio) & (giorni <= fine))


def scegli_varianti(
    dati: Dati, giorni: np.ndarray, mesi: Sequence[tuple[date, date]], soglia_mm: float
) -> tuple[str, str]:
    """Varianti di t2m e della pioggia scelte sui mesi di sviluppo a origine mobile: la ricca solo
    se abbassa il MAE (t2m) o il Brier (pioggia) di tutte le stazioni sui giorni 1-5 di almeno
    `SOGLIA_SCELTA_PERCENTO`, sulle coppie che hanno entrambe le varianti e IFS."""
    if not mesi:
        print("sviluppo: nessun mese con emissioni, varianti base", flush=True)
        return "base", "base"
    somme = {
        (variabile, nome): 0.0 for variabile in ("t2m", "pioggia") for nome in (*VARIANTI, IFS)
    }
    conteggi = {"t2m": 0, "pioggia": 0}
    for inizio, fine in mesi:
        addestramento, prova = giorni_del_mese(giorni, inizio, fine)
        oss_tp6 = dati.oss_tp6[prova]
        osservate = {
            "t2m": dati.oss_t2m[prova].astype(np.float64),
            "pioggia": np.where(np.isfinite(oss_tp6), oss_tp6 > soglia_mm, np.nan),
        }
        previste = {("t2m", IFS): dati.ifs_t2m[prova], ("pioggia", IFS): dati.ifs_prob[prova]}
        for variante in VARIANTI:
            previste["t2m", variante] = corregge_t2m(dati, addestramento, prova, variante)[0]
            previste["pioggia", variante] = corregge_pioggia(
                dati, addestramento, prova, soglia_mm, variante
            )
        for variabile, osservata in osservate.items():
            valide = np.isfinite(osservata) & np.logical_and.reduce(
                [np.isfinite(previste[variabile, nome]) for nome in (*VARIANTI, IFS)]
            )
            conteggi[variabile] += int(valide.sum())
            for nome in (*VARIANTI, IFS):
                errore = previste[variabile, nome][valide] - osservata[valide]
                somme[variabile, nome] += float(
                    np.abs(errore).sum() if variabile == "t2m" else (errore**2).sum()
                )
        print(f"  sviluppo {inizio:%Y-%m}: {addestramento.size} giorni di stima", flush=True)
    scelte = []
    for variabile, misura in (("t2m", "MAE"), ("pioggia", "Brier")):
        medie = {
            nome: somme[variabile, nome] / max(conteggi[variabile], 1) for nome in (*VARIANTI, IFS)
        }
        variazione = 100.0 * (medie["ricca"] / medie["base"] - 1.0)
        scelte.append("ricca" if variazione <= -SOGLIA_SCELTA_PERCENTO else "base")
        print(
            f"sviluppo {variabile}: {misura} su {conteggi[variabile]} coppie, IFS "
            f"{medie[IFS]:.4f}, base {medie['base']:.4f}, ricca {medie['ricca']:.4f} "
            f"({variazione:+.2f}%): scelta {scelte[-1]}",
            flush=True,
        )
    return scelte[0], scelte[1]


def gruppi_di_stazioni(contesto: Contesto) -> tuple[tuple[str, ...], np.ndarray]:
    """Tutte, per fascia di quota e quelle entro `RAGGIO_VIGO_KM` da Vigo."""
    distanze = RAGGIO_TERRA_KM * np.hypot(
        np.radians(contesto.lat - VIGO_DI_CADORE[0]),
        np.radians(contesto.lon - VIGO_DI_CADORE[1])
        * np.cos(np.radians((contesto.lat + VIGO_DI_CADORE[0]) / 2.0)),
    )
    maschere = np.vstack([maschere_per_fascia(contesto.quota_m), distanze <= RAGGIO_VIGO_KM])
    return (TUTTE, *NOMI_FASCE, VIGO), maschere


def stampa_confronto(
    titolo: str,
    valori: dict[str, np.ndarray],
    maschere: np.ndarray,
    gruppi: Sequence[str],
    pesi: np.ndarray,
    blocchi: np.ndarray,
    per_giorno: int,
    *,
    variazioni: bool = True,
) -> dict[str, np.ndarray]:
    """Media per gruppo e giorno di ogni metodo [IC 95% bootstrap] e variazione della correzione
    contro gli altri [IC 95% jackknife-t] (negativa = correzione meglio); `valori` (giorno,
    scadenza, stazione). Rende le somme per emissione (emissione, 1 + giorno, gruppo, 2)."""
    somme = {
        metodo: somme_per_giorno(errori, maschere, per_giorno) for metodo, errori in valori.items()
    }
    medie = {metodo: media_ricampionata(somma, pesi) for metodo, somma in somme.items()}
    coppie = somme[CORREZIONE][..., 1].sum(axis=0)
    sottotitolo = (
        "; variazione della correzione contro gli altri [IC 95% jackknife-t] (negativa = meglio)"
    )
    print(f"\n== {titolo} [IC 95%]" + (sottotitolo if variazioni else ""))
    giorni = coppie.shape[0] - 1
    for colonna, gruppo in enumerate(gruppi):
        for giorno in range(1 + giorni):
            parti = []
            for metodo, (puntuale, ricampionate) in medie.items():
                valore = _con_ic(puntuale[giorno, colonna], ricampionate[:, giorno, colonna])
                testo = f"{metodo} {valore}"
                if variazioni and metodo != CORREZIONE:
                    testo += " corr: " + _variazione(
                        somme[CORREZIONE][:, giorno, colonna],
                        somme[metodo][:, giorno, colonna],
                        blocchi,
                    )
                parti.append(testo)
            etichetta = f"1-{giorni}" if giorno == 0 else str(giorno)
            numero = int(coppie[giorno, colonna])
            print(f"{gruppo:<10} g{etichetta:<4} n {numero:>7} | " + " | ".join(parti))
    return somme


def esito_della_regola(
    somme_t2m: dict[str, np.ndarray],
    somme_brier: dict[str, np.ndarray],
    gruppi: Sequence[str],
    blocchi: np.ndarray,
) -> bool:
    """Regola D40, fissata prima dei risultati, sui giorni 1-5: MAE di t2m e Brier della pioggia a
    6 h di tutte le stazioni sotto IFS con IC 95% sotto lo zero, e nessuna fascia di quota con il
    MAE di t2m oltre `MASSIMO_FASCIA_PERCENTO` sopra IFS (stima puntuale). Somme di
    `stampa_confronto`; dal 05/12/2026 l'IC e' jackknife-t (la prova del 02/12 usava il percentile
    del bootstrap)."""

    def variazione(somme: dict[str, np.ndarray], gruppo: str) -> tuple[float, ...]:
        colonna = gruppi.index(gruppo)
        candidata, riferimento = somme[CORREZIONE][:, 0, colonna], somme[IFS][:, 0, colonna]
        totale_c, totale_r = candidata.sum(axis=0), riferimento.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            puntuale = 100.0 * ((totale_c[0] / totale_c[1]) / (totale_r[0] / totale_r[1]) - 1.0)
        basso, alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
        return float(puntuale), 100.0 * float(basso), 100.0 * float(alto)

    print("\n== Regola D40 (fissata prima dei risultati): correzione contro IFS, giorni 1-5")
    condizioni = []
    for nome, somme in (("MAE di t2m", somme_t2m), ("Brier della pioggia a 6 h", somme_brier)):
        puntuale, basso, alto = variazione(somme, TUTTE)
        meglio = bool(alto < 0.0)
        condizioni.append(meglio)
        giudizio = "meglio di IFS" if meglio else "non meglio di IFS"
        print(f"  {nome}, tutte: {puntuale:+.1f}% [{basso:+.1f}, {alto:+.1f}]: {giudizio}")
    for fascia in NOMI_FASCE:
        puntuale, _, _ = variazione(somme_t2m, fascia)
        # Una fascia senza coppie non puo' superare IFS.
        entro = not puntuale > MASSIMO_FASCIA_PERCENTO
        condizioni.append(entro)
        valore = f"{puntuale:+.1f}%" if np.isfinite(puntuale) else "nessuna coppia"
        giudizio = "entro" if entro else "oltre"
        print(
            f"  MAE di t2m, fascia {fascia}: {valore}: {giudizio} il +{MASSIMO_FASCIA_PERCENTO:g}%"
        )
    vince = all(condizioni)
    print(f"ESITO: la correzione {'batte' if vince else 'non batte'} IFS secondo la regola D40")
    return vince


def stampa_neve(previsioni: dict[str, np.ndarray], osservata: np.ndarray) -> None:
    """Ai campi neve, sulle coppie che hanno tutti i metodi: MAE nei giorni nevosi (osservata o
    prevista da un metodo da 1 mm), POD e FAR per soglia."""
    print(
        "\n== campi neve Meteotrentino, SWE 06-06 UTC: MAE nei giorni nevosi, POD e FAR per soglia"
    )
    valide = np.isfinite(osservata) & np.logical_and.reduce(
        [np.isfinite(prevista) for prevista in previsioni.values()]
    )
    nevosi = valide & np.logical_or.reduce(
        [osservata >= 1.0, *(prevista >= 1.0 for prevista in previsioni.values())]
    )
    for metodo, prevista in previsioni.items():
        parti = [f"MAE {np.abs(prevista - osservata)[nevosi].mean():.2f} mm su {int(nevosi.sum())}"]
        for soglia in SOGLIE_SWE_MM:
            evento, previsto = osservata >= soglia, prevista >= soglia
            presi = (evento & previsto & valide).sum()
            osservati, previsti = (evento & valide).sum(), (previsto & valide).sum()
            # Senza eventi osservati (previsti) il POD (il FAR) non e' definito: "-".
            pod = presi / osservati if osservati else np.nan
            far = 1.0 - presi / previsti if previsti else np.nan
            parti.append(
                f">= {soglia:g} mm POD {_numero(pod, 2)} FAR {_numero(far, 2)} "
                f"(eventi {int(osservati)})"
            )
        print(f"  {metodo:<13} " + " | ".join(parti))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prova-da", type=date.fromisoformat, default=date(2025, 9, 1))
    parser.add_argument("--prova-a", type=date.fromisoformat, default=date(2026, 11, 30))
    parser.add_argument("--cartella-ifs", type=Path, default=CARTELLA_STORICO)
    parser.add_argument("--sviluppo-da", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--sviluppo-a", type=date.fromisoformat, default=date(2025, 8, 31))
    parser.add_argument("--t2m", choices=("sviluppo", *VARIANTI), default="sviluppo")
    parser.add_argument("--pioggia", choices=("sviluppo", *VARIANTI), default="sviluppo")
    parser.add_argument("--ripetizioni", type=int, default=1000)
    parser.add_argument("--seme", type=int, default=0)
    args = parser.parse_args()
    if args.sviluppo_a >= args.prova_da:
        parser.error("i mesi di sviluppo devono finire prima della prova")

    config = Config.load(CONFIG_P, project_root=RADICE)
    soglia_tp = next(float(b.threshold) for b in config.targets if b.name == "tp")
    soglia_mm = soglia_osservata_mm(soglia_tp)
    primo = next(iter(sorted(args.cartella_ifs.glob("*_ifs_dolomiti.npz"))), None)
    if primo is None:
        raise SystemExit(f"Nessuna corsa IFS in {args.cartella_ifs}")
    with np.load(primo) as salvato:
        latitudini, longitudini = salvato["latitudini"], salvato["longitudini"]
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statici:
        quote = quota_in_metri(
            np.asarray(statici["z"].sel(latitude=latitudini, longitude=longitudini).values)
        )
    with xr.open_zarr(STORE_STAZIONI, consolidated=None) as storico:
        anagrafica = _anagrafica(storico)
    pesi_cerchio = config.training.spatial_weighting
    stazioni, _ = stazioni_del_cerchio(
        anagrafica,
        latitudini,
        longitudini,
        centro_lat=pesi_cerchio.focus_lat,
        centro_lon=pesi_cerchio.focus_lon,
        raggio_gradi=pesi_cerchio.focus_radius_deg,
    )
    interpolazione = interpolazione_bilineare(latitudini, longitudini, stazioni.lat, stazioni.lon)
    campi_neve = [
        campo
        for campo in leggi_campi(CARTELLA).values()
        if np.min(latitudini) <= campo.lat <= np.max(latitudini)
        and np.min(longitudini) <= campo.lon <= np.max(longitudini)
    ]
    righe, colonne = celle_piu_vicine(campi_neve, latitudini, longitudini)
    codici = [campo.codice for campo in campi_neve]
    rilievi = leggi_rilievi(CARTELLA)
    rilievi = rilievi[rilievi["campo"].isin(codici) & rilievi["swe_mm"].notna()]
    contesto = Contesto(
        stazioni.nomi,
        stazioni.quota_m,
        stazioni.lat,
        stazioni.lon,
        interpolazione,
        interpola(quote, interpolazione),
        righe,
        colonne,
        codici,
        rilievi,
    )
    osservazioni = leggi_osservazioni(stazioni.indici)
    fino = osservazioni.posizione(
        datetime(PRIMO_GIORNO_MIRROR.year, PRIMO_GIORNO_MIRROR.month, PRIMO_GIORNO_MIRROR.day)
    )
    clima = climatologia_stazioni(
        osservazioni.t2m[:fino], osservazioni.tp6[:fino], osservazioni.istanti[:fino], soglia_mm
    )
    dati = leggi_dati(args.cartella_ifs, contesto, osservazioni, clima, soglia_tp)
    giorni = np.array(dati.giorni)
    mesi = mesi_di_prova(dati.giorni, args.prova_da, args.prova_a)
    print(
        f"correzione locale: {len(dati.giorni)} corse IFS dal {dati.giorni[0]} al "
        f"{dati.giorni[-1]}, "
        f"{len(stazioni.indici)} stazioni, {len(codici)} campi neve; prova a origine mobile su "
        f"{len(mesi)} mesi dal {args.prova_da} al {args.prova_a}",
        flush=True,
    )
    variante_t2m, variante_pioggia = args.t2m, args.pioggia
    if "sviluppo" in (variante_t2m, variante_pioggia):
        scelte = scegli_varianti(
            dati, giorni, mesi_di_prova(dati.giorni, args.sviluppo_da, args.sviluppo_a), soglia_mm
        )
        variante_t2m = scelte[0] if variante_t2m == "sviluppo" else variante_t2m
        variante_pioggia = scelte[1] if variante_pioggia == "sviluppo" else variante_pioggia
    print(f"varianti della prova: t2m {variante_t2m}, pioggia {variante_pioggia}", flush=True)
    risultati: dict[str, list[np.ndarray]] = {"t2m": [], "prob": [], "somma24": [], "swe": []}
    prova_tutti = []
    for inizio, fine in mesi:
        addestramento, prova = giorni_del_mese(giorni, inizio, fine)
        t2m, stimate, osservate = corregge_t2m(dati, addestramento, prova, variante_t2m)
        risultati["t2m"].append(t2m)
        risultati["prob"].append(
            corregge_pioggia(dati, addestramento, prova, soglia_mm, variante_pioggia)
        )
        for chiave, valore in corregge_somme(dati, addestramento, prova).items():
            risultati[chiave].append(valore)
        prova_tutti.append(prova)
        print(
            f"  {inizio:%Y-%m}: stimata su {addestramento.size} giorni, {prova.size} di prova; "
            f"t2m stimata per {stimate} delle {osservate} stazioni e scadenze osservate",
            flush=True,
        )
    prova = np.concatenate(prova_tutti)
    corrette = {chiave: np.concatenate(valori) for chiave, valori in risultati.items()}
    blocchi = blocchi_di_giorni([datetime(g.year, g.month, g.day) for g in giorni[prova]], 5)
    pesi = pesi_bootstrap(blocchi, ripetizioni=args.ripetizioni, seme=args.seme)
    gruppi, maschere = gruppi_di_stazioni(contesto)

    oss_t2m = dati.oss_t2m[prova].astype(np.float64)
    occorrenza = np.where(np.isfinite(dati.oss_tp6[prova]), dati.oss_tp6[prova] > soglia_mm, np.nan)
    somma24_oss = _somma_24h_osservata(dati.oss_tp6[prova])
    previsti_t2m = {
        CORREZIONE: corrette["t2m"],
        IFS: dati.ifs_t2m[prova],
        PERSISTENZA: dati.pers_t2m[prova],
        CLIMATOLOGIA: dati.clima_t2m[prova],
    }
    previsti_prob = {
        CORREZIONE: corrette["prob"],
        IFS: dati.ifs_prob[prova],
        PERSISTENZA: dati.pers_prob[prova],
        CLIMATOLOGIA: dati.clima_prob[prova],
    }
    previsti_24 = {
        CORREZIONE: corrette["somma24"],
        IFS: somma_24h(np.moveaxis(dati.ifs_pioggia[prova], 1, 0)).swapaxes(0, 1),
        PERSISTENZA: dati.pers_somma24[prova],
        CLIMATOLOGIA: dati.clima_somma24[prova],
    }
    valide_t2m = np.isfinite(oss_t2m) & np.logical_and.reduce(
        [np.isfinite(v) for v in previsti_t2m.values()]
    )
    valide_prob = np.isfinite(occorrenza) & np.logical_and.reduce(
        [np.isfinite(v) for v in previsti_prob.values()]
    )
    valide_24 = np.isfinite(somma24_oss) & np.logical_and.reduce(
        [np.isfinite(v) for v in previsti_24.values()]
    )
    somme_t2m = stampa_confronto(
        "t2m alle stazioni: MAE in C",
        {m: np.where(valide_t2m, np.abs(v - oss_t2m), np.nan) for m, v in previsti_t2m.items()},
        maschere,
        gruppi,
        pesi,
        blocchi,
        SLOT_PER_GIORNO,
    )
    stampa_confronto(
        "t2m alle stazioni: errore medio (bias) in C",
        {m: np.where(valide_t2m, v - oss_t2m, np.nan) for m, v in previsti_t2m.items()},
        maschere[:1],
        gruppi[:1],
        pesi,
        blocchi,
        SLOT_PER_GIORNO,
        variazioni=False,
    )
    somme_brier = stampa_confronto(
        "pioggia a 6 h alle stazioni: Brier dell'occorrenza",
        {m: np.where(valide_prob, (v - occorrenza) ** 2, np.nan) for m, v in previsti_prob.items()},
        maschere,
        gruppi,
        pesi,
        blocchi,
        SLOT_PER_GIORNO,
    )
    stampa_confronto(
        "pioggia a 24 h (00-24 UTC) alle stazioni: MAE in mm",
        {m: np.where(valide_24, np.abs(v - somma24_oss), np.nan) for m, v in previsti_24.items()},
        maschere,
        gruppi,
        pesi,
        blocchi,
        1,
    )
    stampa_neve(
        {
            CORREZIONE: corrette["swe"],
            IFS: dati.ifs_swe[prova],
            PERSISTENZA: np.broadcast_to(dati.pers_swe[prova], dati.oss_swe[prova].shape),
        },
        dati.oss_swe[prova],
    )
    esito_della_regola(somme_t2m, somme_brier, gruppi, blocchi)


if __name__ == "__main__":
    with registra_esecuzione("correzione_locale"):
        main()
