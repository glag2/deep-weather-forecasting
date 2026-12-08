"""Verifica di P contro ERA5 sul cerchio delle Dolomiti: i due modelli, persistenza e climatologia.

Per ogni emissione delle 00 UTC del periodo legge i campi salvati dalla giornata di P
(`datasets/previsioni/<emissione>_<modello>_dolomiti.npz`, dal 23/11/2026 sera) e li confronta con
lo store di verifica ERA5 (`configs/verifica_era5_p.yaml`) con il codice di
`scripts/valuta_per_quota.py`: i campi decodificati si riscrivono nel layout delle uscite di H,
come persistenza e climatologia in `scripts/valuta_periodo_r.py`. Riferimenti: la corsa IFS delle
00 UTC del giorno dell'emissione alle stesse scadenze (step archiviati in
`datasets/operational_forecast_steps`, deterministica: probabilita' 0/1), persistenza diurna
da ERA5 (le ultime 24 h prima dell'emissione) e climatologia dell'addestramento del fold 94 (per
cella, mese e ora; neve a 24 h per cella e mese). Gruppi: il cerchio delle Dolomiti intero e per
fascia di quota. Un'emissione entra solo se c'e' per tutti i modelli, completa come per il
pianificatore (`controlla_archivi.previsione_completa`), e per IFS e se ERA5 copre le
24 h prima e le sue 20 scadenze: le altre si contano, giorno per giorno dal calendario atteso
(mancanti, parziali o non ancora dovute). Variazioni e BSS contro i riferimenti hanno intervalli
al 95% jackknife-t a blocchi di 10 giorni di emissione (D44, `intervallo_variazione_relativa`), non
stimabili con meno di due blocchi; per la neve a 24 h il BSS delle teste per soglia con le date con
evento (sotto 15 la soglia e' descrittiva) e l'affidabilita'. Senza `--da` la verifica parte dalla
prima emissione dopo il congelamento di P (D43, `inizio_di_p`); i blocchi contano i giorni dalla
prima emissione verificata.

Uso:
    python scripts/verifica_p.py                                  # P, dal congelamento
    python scripts/verifica_p.py --da 2026-11-20 --a 2026-11-30   # prove a secco
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
import warnings
import zipfile
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import xarray as xr

from dwf.config import Config
from dwf.data.archivio_ifs import ConversioneIFSException, _indici_griglia, _ritaglia
from dwf.data.corse_ifs import cumulata_monotona
from dwf.data.dataset import build_targets, split_bounds, target_specs, usable_mask
from dwf.data.features import NormStats, ritenta_se_bloccato, to_working_units
from dwf.data.topography import quota_in_metri
from dwf.models.heads import OutputLayout
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM
from dwf.registro import registra_esecuzione
from dwf.tables import NORM_STATS, read_table
from dwf.train import fold_dir
from dwf.valutazione_quota import (
    METRICHE,
    QUANTITA,
    Gruppi,
    blocchi_di_giorni,
    gruppi_di_valutazione,
    intervallo_variazione_relativa,
    metriche_da_somme,
    somme_per_gruppo,
)

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.controlla_archivi import (  # noqa: E402
    PrevisioneIlleggibile,
    inizio_di_p,
    previsione_completa,
)
from scripts.valuta_per_quota import (  # noqa: E402
    LIMITI_AFFIDABILITA,
    _rapporto,
    campi_della_finestra,
    neve_della_finestra,
    stampa_confronto,
    stampa_tabella,
)
from scripts.valuta_periodo_r import (  # noqa: E402
    FRAZIONE_IGNOTA,
    TABELLE_CLIMA,
    VARIABILI_CLIMA,
    Climatologia,
    _etichetta_giorno,
    climatologia_di_addestramento,
    date_con_evento,
    logit,
    media_normalizzata,
    previsione_climatologica,
    previsione_di_persistenza,
    previsione_nel_layout,
    scomposizione_brier,
)
from scripts.verifica_neve_campi import _numero, con_totale  # noqa: E402

# D43: P si verifica dalla prima emissione dopo il congelamento (`inizio_di_p`) a FINE_P.
FINE_P = date(2027, 4, 30)
# D44 (decisione dell'autore prima di ogni risultato di P): blocchi di 10 giorni di emissione.
GIORNI_PER_BLOCCO = 10
CONFIG_P = RADICE / "configs" / "h_6h_5g_finale.yaml"
CONFIG_VERIFICA = RADICE / "configs" / "verifica_era5_p.yaml"
FOLD_P = 94
MODELLI = ("h_6h_5g_finale", "h_6h_5g_base40")
NOMI = {"h_6h_5g_finale": "H", "h_6h_5g_base40": "sicurezza"}
IFS = "IFS"
PERSISTENZA = "persistenza"
CLIMATOLOGIA = "climatologia"
CARTELLA_PREVISIONI = RADICE / "datasets" / "previsioni"
ARCHIVIO_STEP = RADICE / "datasets" / "operational_forecast_steps"
CAMPI_STEP = ("t2m", "tcc", "u10", "v10", "tp", "sf")
SUFFISSO_DOLOMITI = "_dolomiti.npz"
GIORNI_EVENTO_MINIMI = 15
VERSIONE_CLIMA = 1
# Formato della cache di `campi_ifs` (chiave `versione`): le cache senza, di prima del 05/12/2026,
# con o senza `scadenze`, si leggono come prima; una versione sconosciuta si ricostruisce.
VERSIONE_CACHE_IFS = 1
# Cio' che np.load solleva su un npz troncato da una scrittura interrotta.
NPZ_TRONCATO = (EOFError, ValueError, zipfile.BadZipFile)
# Un'emissione e' dovuta 24 h dopo le 00 UTC, il limite oltre il quale `previsione_operativa.py`
# la segna in ritardo (`RITARDO_MASSIMO`).
DOVUTA_DOPO = timedelta(hours=24)


class Emissione(NamedTuple):
    istante: datetime
    # Modello -> file dei campi delle Dolomiti.
    file: dict[str, Path]


def emissioni_disponibili(
    cartella: Path,
    modelli: Sequence[str],
    da: date,
    a: date,
    adesso: datetime | None = None,
) -> tuple[list[Emissione], list[str]]:
    """Emissioni delle 00 UTC dal `da` all'`a` con la previsione completa di tutti i `modelli`
    (`controlla_archivi.previsione_completa`, lo stesso contratto del pianificatore di P) e i loro
    campi delle Dolomiti, e le escluse dal calendario atteso, non dai soli file presenti: per ogni
    giorno gia' dovuto (emissione piu' `DOVUTA_DOPO` entro `adesso`, UTC) i modelli mancanti
    (nessun file dell'emissione) o parziali (previsione incompleta, o completa senza i campi delle
    Dolomiti); in una riga sola i giorni non ancora dovuti. Un file che c'e' ma non si legge
    solleva `PrevisioneIlleggibile`."""
    adesso = datetime.now(UTC).replace(tzinfo=None) if adesso is None else adesso
    complete: list[Emissione] = []
    escluse: list[str] = []
    non_dovute: list[date] = []
    for scarto in range((a - da).days + 1):
        giorno = da + timedelta(days=scarto)
        istante = datetime(giorno.year, giorno.month, giorno.day)
        file: dict[str, Path] = {}
        stati: list[str] = []
        for modello in modelli:
            base = cartella / f"{istante:%Y%m%d%H}_{modello}"
            dolomiti = cartella / f"{base.name}{SUFFISSO_DOLOMITI}"
            completa = previsione_completa(base)
            if completa and dolomiti.is_file():
                file[modello] = dolomiti
            elif completa:
                stati.append(f"{modello} parziale (senza campi delle Dolomiti)")
            elif dolomiti.exists() or any(cartella.glob(f"{base.name}.*")):
                stati.append(f"{modello} parziale (previsione incompleta)")
            else:
                stati.append(f"{modello} mancante")
        if not stati:
            complete.append(Emissione(istante, file))
        elif istante + DOVUTA_DOPO > adesso:
            non_dovute.append(giorno)
        else:
            escluse.append(f"{giorno}: {', '.join(stati)}")
    if non_dovute:
        escluse.append(
            f"{non_dovute[0]} - {non_dovute[-1]}: {len(non_dovute)} emissioni non ancora dovute"
        )
    return complete, escluse


def campi_da_step(cumulate: dict[str, np.ndarray], soglia_tp: float) -> dict[str, np.ndarray]:
    """Una corsa IFS (scadenza, lat, lon) nei campi dei file di P, come previsione deterministica.

    `cumulate` ha i campi istantanei agli step +6, +12, ... nelle unita' di lavoro e `tp`, `sf`
    cumulate dall'inizio della corsa (m): gli accumuli a 6 ore sono le differenze fra step
    consecutivi della cumulata resa non decrescente (`cumulata_monotona`). Probabilita' di
    pioggia 0/1 sopra la soglia di occorrenza, quantita' e frazione di neve di IFS, teste per
    soglia 0/1 dalla neve di IFS sulle 24 h (NaN prima di +24 h).
    """
    accumuli = {
        nome: np.maximum(np.diff(cumulata_monotona(cumulate[nome]), axis=0, prepend=0.0), 0.0)
        for nome in ("tp", "sf")
    }
    bagnato = accumuli["tp"] > soglia_tp
    frazione = np.zeros_like(accumuli["tp"])
    np.divide(accumuli["sf"], accumuli["tp"], out=frazione, where=bagnato)
    np.clip(frazione, 0.0, 1.0, out=frazione)
    probabilita = bagnato.astype(np.float64)
    neve_mm = 1000.0 * accumuli["tp"] * frazione * probabilita
    campi = {
        "t2m": cumulate["t2m"],
        "nuvolosita_pct": 100.0 * np.clip(cumulate["tcc"], 0.0, 1.0),
        "u10": cumulate["u10"],
        "v10": cumulate["v10"],
        "prob_precipitazione": probabilita,
        "precipitazione_mm": 1000.0 * accumuli["tp"] * probabilita,
        "prob_neve": probabilita * frazione,
    }
    for soglia in SOGLIE_MM:
        teste = np.full(neve_mm.shape, np.nan)
        for fine in range(SLOT_PER_GIORNO - 1, neve_mm.shape[0], SLOT_PER_GIORNO):
            teste[fine] = neve_mm[fine - SLOT_PER_GIORNO + 1 : fine + 1].sum(axis=0) >= soglia
        campi[f"p_neve24_ge_{soglia:g}mm"] = teste
    return campi


def decodifica_step(
    percorso: Path,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    richiesti: tuple[str, ...] = CAMPI_STEP,
) -> dict[str, np.ndarray]:
    """I campi di `CAMPI_STEP` di un GRIB degli step IFS sulle celle date, unita' di lavoro;
    ConversioneIFSException se manca uno dei `richiesti`."""
    import cfgrib

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib.xarray_store")
        gruppi = cfgrib.open_datasets(str(percorso), backend_kwargs={"indexpath": ""})
    campi: dict[str, np.ndarray] = {}
    try:
        for gruppo in gruppi:
            indici = _indici_griglia(
                gruppo.latitude.values, gruppo.longitude.values, latitudini, longitudini
            )
            for nome in gruppo.data_vars:
                if nome in CAMPI_STEP:
                    campi[nome] = to_working_units(nome, _ritaglia(gruppo[nome], *indici))
    finally:
        for gruppo in gruppi:
            gruppo.close()
    mancanti = sorted(set(richiesti) - set(campi))
    if mancanti:
        raise ConversioneIFSException(f"{percorso.name}: mancano {', '.join(mancanti)}")
    return campi


def _corsa_in_cache(
    cache: Path, latitudini: np.ndarray, longitudini: np.ndarray
) -> dict[str, np.ndarray] | None:
    """I campi cumulati (step, lat, lon) salvati da `campi_ifs`; None se la versione del formato
    non e' nota (`VERSIONE_CACHE_IFS`), se la griglia e' un'altra o se un campo manca o non ha
    tutti gli step dichiarati (le cache senza `scadenze`, scritte prima del 05/12/2026, hanno gli
    step sul primo asse)."""
    with np.load(cache) as salvato:
        versione = int(salvato["versione"]) if "versione" in salvato.files else 0
        if not (
            versione in (0, VERSIONE_CACHE_IFS)
            and np.array_equal(salvato["latitudini"], latitudini)
            and np.array_equal(salvato["longitudini"], longitudini)
            and set(CAMPI_STEP) <= set(salvato.files)
        ):
            return None
        campi = {nome: salvato[nome] for nome in CAMPI_STEP}
        passi = int(salvato["scadenze"]) if "scadenze" in salvato.files else len(campi["t2m"])
    forma = (passi, len(latitudini), len(longitudini))
    return campi if all(valori.shape == forma for valori in campi.values()) else None


def campi_ifs(
    emissione: datetime,
    scadenze: int,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    soglia_tp: float,
    archivio: Path,
    cartella_cache: Path,
) -> dict[str, np.ndarray] | None:
    """La corsa IFS dell'emissione alle prime `scadenze` (+6, +12, ... h), salvata in
    `cartella_cache` col numero di step e `VERSIONE_CACHE_IFS`; None se manca uno step. Riusa una
    cache della stessa griglia con almeno `scadenze` step, tagliata ai primi: `tp` e `sf` vi sono
    cumulate dall'inizio della corsa, quindi i primi step sono quelli di una corsa piu' corta. La
    cache si scrive su `<nome>.parziale.npz` e poi si rinomina (la cartella la leggono anche D41 e
    `scarica_storico_ifs.py`); una troncata si ricostruisce."""
    cache = cartella_cache / f"{emissione:%Y%m%d%H}_ifs_dolomiti.npz"
    if cache.exists():
        try:
            salvate = _corsa_in_cache(cache, latitudini, longitudini)
        except NPZ_TRONCATO:
            salvate = None
        if salvate is not None and len(salvate["t2m"]) >= scadenze:
            return campi_da_step(
                {nome: valori[:scadenze] for nome, valori in salvate.items()}, soglia_tp
            )
    corsa = archivio / f"{emissione:%Y%m%d}" / f"{emissione:%H}z"
    percorsi = [
        corsa / f"{emissione:%Y%m%d%H}0000-{6 * passo}h-oper-fc.selected.grib2"
        for passo in range(1, scadenze + 1)
    ]
    if not all(percorso.is_file() for percorso in percorsi):
        return None
    passi = [decodifica_step(percorso, latitudini, longitudini) for percorso in percorsi]
    cumulate = {nome: np.stack([passo[nome] for passo in passi]) for nome in CAMPI_STEP}
    cartella_cache.mkdir(parents=True, exist_ok=True)
    parziale = cache.with_name(f"{cache.name}.parziale.npz")
    np.savez_compressed(
        parziale,
        versione=VERSIONE_CACHE_IFS,
        latitudini=latitudini,
        longitudini=longitudini,
        scadenze=scadenze,
        **cumulate,
    )
    ritenta_se_bloccato(parziale.replace)(cache)
    return campi_da_step(cumulate, soglia_tp)


def previsione_dai_campi(
    campi: dict[str, np.ndarray], stats: NormStats, layout: OutputLayout
) -> torch.Tensor:
    """I campi decodificati di `dwf.predict.Forecast` riscritti nel layout delle uscite di H.

    Quantita' condizionata = attesa / probabilita', frazione di neve = probabilita' di neve /
    probabilita'; le teste per soglia valgono alle scadenze che chiudono le 24 h (NaN prima).
    """
    probabilita = np.asarray(campi["prob_precipitazione"], dtype=np.float64)
    bagnato = probabilita > 0
    condizionata_m = np.zeros_like(probabilita)
    np.divide(campi["precipitazione_mm"], 1000.0 * probabilita, out=condizionata_m, where=bagnato)
    frazione = np.full_like(probabilita, FRAZIONE_IGNOTA)
    np.divide(campi["prob_neve"], probabilita, out=frazione, where=bagnato)
    nuvole = np.asarray(campi["nuvolosita_pct"]) / 100.0
    valori = {
        ("t2m", "mean"): media_normalizzata(stats, "t2m", campi["t2m"]),
        ("tcc", "mean"): media_normalizzata(stats, "tcc", nuvole),
        ("u10", "mean"): media_normalizzata(stats, "u10", campi["u10"]),
        ("v10", "mean"): media_normalizzata(stats, "v10", campi["v10"]),
        ("tp", "occurrence_logit"): logit(probabilita),
        ("tp", "amount"): stats.normalize("tp", condizionata_m),
        ("sf", "fraction_logit"): logit(np.clip(frazione, 0.0, 1.0)),
    }
    for posizione, componente in enumerate(layout.threshold_components("sf")):
        teste = np.asarray(campi[f"p_neve24_ge_{SOGLIE_MM[posizione]:g}mm"], dtype=np.float64)
        valori[("sf", componente)] = logit(np.nan_to_num(teste, nan=0.5))
    return previsione_nel_layout(layout, probabilita.shape[1:], valori)


class Verita(NamedTuple):
    """ERA5 dello store di verifica nelle unita' di lavoro, (slot, lat, lon) per variabile."""

    istanti: pd.DatetimeIndex
    campi: dict[str, np.ndarray]

    def finestra(self, primo: datetime, slot: int) -> dict[str, np.ndarray] | None:
        """Gli `slot` istanti a 6 ore da `primo`; None se ne manca uno o non e' finito."""
        inizio = self.istanti.get_indexer([pd.Timestamp(primo)])[0]
        if inizio < 0 or inizio + slot > len(self.istanti):
            return None
        fetta = {nome: valori[inizio : inizio + slot] for nome, valori in self.campi.items()}
        if not all(np.isfinite(valori).all() for valori in fetta.values()):
            return None
        return fetta


def leggi_verita(
    config_verifica: Config, latitudini: np.ndarray, longitudini: np.ndarray
) -> Verita:
    """ERA5 dello store di verifica; si ferma se la sua griglia non e' quella dei file di P."""
    with xr.open_zarr(config_verifica.zarr_path, consolidated=True, chunks=None) as store:
        for nome, attese in (("latitude", latitudini), ("longitude", longitudini)):
            valori = store[nome].values
            if valori.shape != attese.shape or not np.allclose(valori, attese, atol=1e-4):
                raise SystemExit(
                    f"{nome} di {config_verifica.zarr_path.name} diverse da quelle dei file di P"
                )
        istanti = pd.DatetimeIndex(pd.to_datetime(store["valid_time"].values))
        campi = {
            nome: to_working_units(nome, np.asarray(store[nome].values, dtype=np.float32))
            for nome in VARIABILI_CLIMA
        }
    return Verita(istanti, campi)


def climatologia_del_riquadro(
    config: Config, fold: int, riquadro: Sequence[int], soglia_tp: float, cartella: Path
) -> tuple[Climatologia, tuple[int, int]]:
    """Climatologia dell'addestramento del fold sulle celle del riquadro, salvata in `cartella`."""
    inizio, fine = split_bounds(config, fold, "train")
    prima_riga, ultima_riga, prima_colonna, ultima_colonna = (int(valore) for valore in riquadro)
    metadati = config.zarr_path / ".zmetadata"
    chiave = hashlib.sha256(
        json.dumps(
            {
                "versione": VERSIONE_CLIMA,
                "store": [config.zarr_path.name, hashlib.sha256(metadati.read_bytes()).hexdigest()],
                "confini": [inizio, fine],
                "riquadro": [prima_riga, ultima_riga, prima_colonna, ultima_colonna],
                "soglia_tp": soglia_tp,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    percorso = cartella / f"climatologia_fold{fold}_dolomiti.npz"
    if percorso.exists():
        with np.load(percorso, allow_pickle=False) as salvato:
            if str(salvato["chiave"]) == chiave:
                return Climatologia(
                    **{nome: salvato[nome] for nome in TABELLE_CLIMA},
                    slot=int(salvato["slot"]),
                    giorni=int(salvato["giorni"]),
                ), (inizio, fine)
    print(f"climatologia del fold {fold} sul riquadro, slot {inizio}-{fine}: calcolo", flush=True)
    avvio = time.perf_counter()
    with xr.open_zarr(config.zarr_path, consolidated=True, chunks=None) as store:
        riquadrato = store.isel(
            latitude=slice(prima_riga, ultima_riga), longitude=slice(prima_colonna, ultima_colonna)
        )
        clima = climatologia_di_addestramento(
            riquadrato, usable_mask(config), inizio, fine, soglia_tp
        )
    cartella.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        percorso,
        chiave=np.array(chiave),
        slot=np.array(clima.slot),
        giorni=np.array(clima.giorni),
        **{nome: getattr(clima, nome) for nome in TABELLE_CLIMA},
    )
    print(f"climatologia salvata in {percorso} ({time.perf_counter() - avvio:.0f} s)")
    return clima, (inizio, fine)


class Somme(NamedTuple):
    """Somme per emissione delle previsioni di `nomi`, nello stesso ordine sull'asse 0."""

    nomi: tuple[str, ...]
    emissioni: list[datetime]
    somme: np.ndarray
    brier: np.ndarray


def calcola_somme(
    emissioni: Sequence[Emissione],
    verita: Verita,
    clima: Climatologia,
    gruppi: Gruppi,
    config: Config,
    stats: NormStats,
    layout: OutputLayout,
    archivio_step: Path,
    cartella_ifs: Path,
) -> tuple[Somme, list[str]]:
    """Somme per gruppo e scadenza e somme del Brier delle teste, per emissione e previsione."""
    soglia_tp = next(float(b.threshold) for b in config.targets if b.name == "tp")
    uscite = layout.output_slots
    specifiche = target_specs(config)
    nomi = (*(NOMI[modello] for modello in MODELLI), IFS, PERSISTENZA, CLIMATOLOGIA)
    raccolte: dict[str, list[list[np.ndarray]]] = {nome: [[], []] for nome in nomi}
    usate: list[datetime] = []
    escluse: list[str] = []
    for emissione in emissioni:
        prima = emissione.istante - timedelta(hours=6 * (SLOT_PER_GIORNO - 1))
        finestra = verita.finestra(prima, SLOT_PER_GIORNO + uscite)
        if finestra is None:
            escluse.append(f"{emissione.istante:%Y-%m-%d}: ERA5 incompleto")
            continue
        campi = {modello: dict(np.load(percorso)) for modello, percorso in emissione.file.items()}
        istanti = [emissione.istante + timedelta(hours=6 * (passo + 1)) for passo in range(uscite)]
        attesi = [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in istanti]
        if any(campi[modello]["istanti_utc"].tolist() != attesi for modello in MODELLI):
            escluse.append(f"{emissione.istante:%Y-%m-%d}: scadenze diverse da quelle attese")
            continue
        riferimento = campi[MODELLI[0]]
        corsa_ifs = campi_ifs(
            emissione.istante, uscite, riferimento["latitudini"], riferimento["longitudini"],
            soglia_tp, archivio_step, cartella_ifs,
        )
        if corsa_ifs is None:
            escluse.append(f"{emissione.istante:%Y-%m-%d}: step IFS mancanti")
            continue
        bersagli = {nome: valori[SLOT_PER_GIORNO:] for nome, valori in finestra.items()}
        campione = build_targets(specifiche, bersagli, stats)
        giorni = [
            emissione.istante.date() + timedelta(days=giorno)
            for giorno in range(uscite // SLOT_PER_GIORNO)
        ]
        previsioni = {
            **{
                NOMI[modello]: previsione_dai_campi(campi[modello], stats, layout)
                for modello in MODELLI
            },
            IFS: previsione_dai_campi(corsa_ifs, stats, layout),
            PERSISTENZA: previsione_di_persistenza(
                finestra, SLOT_PER_GIORNO, uscite, stats, layout, soglia_tp
            ),
            CLIMATOLOGIA: previsione_climatologica(clima, istanti, giorni, stats, layout),
        }
        neve_passata = finestra["sf"][:SLOT_PER_GIORNO]
        for nome, previsione in previsioni.items():
            errori = campi_della_finestra(previsione, campione, layout, stats)
            _, brier = neve_della_finestra(
                previsione, campione, layout, stats, neve_passata, gruppi.maschere
            )
            raccolte[nome][0].append(somme_per_gruppo(errori, gruppi.maschere))
            raccolte[nome][1].append(brier)
        usate.append(emissione.istante)
    if not usate:
        return Somme(nomi, [], np.empty(0), np.empty(0)), escluse
    somme, brier = (
        np.stack([np.stack(raccolte[nome][indice]) for nome in nomi]) for indice in range(2)
    )
    return Somme(nomi, usate, somme, brier), escluse


def stampa_per_giorno(somme: Somme, gruppi: Gruppi, args) -> None:
    """Metriche per giorno di scadenza di ogni previsione e variazione di H [IC 95%]."""
    giorni = somme.somme.shape[2] // SLOT_PER_GIORNO
    per_giorno = [
        valori.reshape(valori.shape[0], giorni, SLOT_PER_GIORNO, *valori.shape[2:]).sum(axis=2)
        for valori in somme.somme
    ]
    blocchi = blocchi_di_giorni(somme.emissioni, args.giorni_per_blocco)
    puntuali = [metriche_da_somme(valori.sum(axis=0)) for valori in per_giorno]
    altri = list(range(1, len(somme.nomi)))
    print(
        f"\nper giorno di scadenza g: {' | '.join(somme.nomi)}; poi H contro "
        f"{', '.join(somme.nomi[indice] for indice in altri)}, variazione % [IC 95% jackknife-t, "
        f"blocchi di {args.giorni_per_blocco} giorni di emissione] (negativa = H meglio)"
    )
    for colonna, gruppo in enumerate(gruppi.nomi):
        for metrica in METRICHE:
            if gruppo != "dolomiti/tutte" and not metrica.startswith("t2m"):
                continue
            for giorno in range(giorni):
                valori = [risultato[metrica][giorno, colonna] for risultato in puntuali]
                if metrica.endswith("bias_c") or metrica.endswith("_bias"):
                    variazioni = ["-"] * len(altri)
                else:
                    variazioni = []
                    for indice in altri:
                        colonne = [QUANTITA.index(nome) for nome in METRICHE[metrica]]
                        basso, alto = intervallo_variazione_relativa(
                            per_giorno[0][:, giorno, colonna, colonne],
                            per_giorno[indice][:, giorno, colonna, colonne],
                            blocchi,
                        )
                        variazioni.append(
                            f"{100 * (valori[0] / valori[indice] - 1):+.1f}% "
                            f"[{100 * basso:+.1f}, {100 * alto:+.1f}]"
                        )
                print(
                    f"{gruppo:<20} {metrica:<17} g{giorno + 1} "
                    + " ".join(f"{valore:>9.4f}" for valore in valori)
                    + "  " + " | ".join(variazioni)
                )


def _skill_con_intervallo(modello: np.ndarray, riferimento: np.ndarray, blocchi: np.ndarray) -> str:
    """BSS = 1 - BS_modello / BS_rif [IC 95%] da somme (emissione, [somma (p - o)^2, celle]): e'
    la variazione relativa del Brier cambiata di segno, `intervallo_variazione_relativa`."""
    totale_m, totale_r = modello.sum(axis=0), riferimento.sum(axis=0)
    brier_m = _rapporto(totale_m[0], totale_m[1])
    brier_r = _rapporto(totale_r[0], totale_r[1])
    valore = 1.0 - float(_rapporto(brier_m, brier_r))
    basso, alto = intervallo_variazione_relativa(modello, riferimento, blocchi)
    return f"{_numero(valore)} [{_numero(-float(alto))}, {_numero(-float(basso))}]"


def stampa_neve(somme: Somme, gruppi: Gruppi, args) -> None:
    """BSS delle teste dei due modelli rispetto a climatologia e persistenza, date con evento."""
    blocchi = blocchi_di_giorni(somme.emissioni, args.giorni_per_blocco)
    brier = [con_totale(valori[..., :2]) for valori in somme.brier]
    giorni_evento = date_con_evento(somme.brier[0][..., 2] > 0, somme.emissioni)
    totali = con_totale(somme.brier[0][..., :3]).sum(axis=0)
    frequenza = _rapporto(totali[..., 2], totali[..., 1])
    modelli = [somme.nomi.index(nome) for nome in (*(NOMI[m] for m in MODELLI), IFS)]
    riferimenti = [somme.nomi.index(CLIMATOLOGIA), somme.nomi.index(PERSISTENZA)]
    colonne_giorni = brier[0].shape[2]
    print(
        f"\n== neve fresca 24 h contro ERA5, teste per soglia: BSS = 1 - BS / BS_rif, rif = "
        f"{CLIMATOLOGIA} dell'addestramento o {PERSISTENZA} delle ultime 24 h; [IC 95% "
        f"jackknife-t, blocchi di {args.giorni_per_blocco} giorni di emissione]; g_ev = date con "
        f"evento nel gruppo (sotto {GIORNI_EVENTO_MINIMI} descrittiva)"
    )
    print(
        f"{'gruppo':<20} {'soglia':>6} {'giorno':>6} {'g_ev':>5} {'eventi':>7} {'freq':>9}  "
        + " | ".join(
            f"{somme.nomi[modello]} contro {somme.nomi[riferimento]}"
            for modello in modelli
            for riferimento in riferimenti
        )
    )
    for colonna, gruppo in enumerate(gruppi.nomi):
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(colonne_giorni):
                cella = (posizione, giorno, colonna)
                parti = [
                    _skill_con_intervallo(
                        brier[modello][(slice(None), *cella)],
                        brier[riferimento][(slice(None), *cella)],
                        blocchi,
                    )
                    for modello in modelli
                    for riferimento in riferimenti
                ]
                eventi_giorni = int(giorni_evento[cella])
                nota = "  descrittiva" if eventi_giorni < GIORNI_EVENTO_MINIMI else ""
                print(
                    f"{gruppo:<20} {soglia:>6.0f} {_etichetta_giorno(giorno, colonne_giorni):>6} "
                    f"{eventi_giorni:>5} {int(totali[..., 2][cella]):>7} "
                    f"{_numero(frequenza[cella], 6):>9}  " + " | ".join(parti) + nota
                )
    classi = " ".join(
        f"[{basso:g},{alto:g}{']' if alto == 1.0 else ')'}"
        for basso, alto in itertools.pairwise((0.0, *LIMITI_AFFIDABILITA, 1.0))
    )
    print(
        f"\n== affidabilita' delle teste, giorni insieme; per classe di p {classi}: p media/"
        "frequenza osservata (celle-giorno); BS ~ REL - RES + UNC (classi)"
    )
    for modello in modelli:
        scomposizione = scomposizione_brier(somme.brier[modello].sum(axis=(0, 2)))
        for colonna, gruppo in enumerate(gruppi.nomi):
            for posizione, soglia in enumerate(SOGLIE_MM):
                cella = (posizione, colonna)
                voci = " ".join(
                    f"{_numero(media, 4)}/{_numero(osservata, 4)} ({int(celle)})"
                    for media, osservata, celle in zip(
                        scomposizione["classi_p"][cella],
                        scomposizione["classi_frequenza"][cella],
                        scomposizione["classi_celle"][cella],
                        strict=True,
                    )
                )
                print(
                    f"{somme.nomi[modello]:<10} {gruppo:<20} {soglia:>4.0f} mm "
                    f"BS {_numero(scomposizione['brier'][cella], 5)} "
                    f"REL {_numero(scomposizione['affidabilita'][cella], 5)} "
                    f"RES {_numero(scomposizione['risoluzione'][cella], 5)} | {voci}"
                )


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
    parser.add_argument("--giorni-per-blocco", type=int, default=GIORNI_PER_BLOCCO)
    args = parser.parse_args()
    if args.giorni_per_blocco < 1:
        parser.error("--giorni-per-blocco deve essere positivo")
    if args.da is None:
        args.da, origine = inizio_di_p()
        print(f"inizio della verifica di P: {args.da} ({origine})")
    if args.a < args.da:
        parser.error("--a viene prima di --da")

    config = Config.load(CONFIG_P, project_root=RADICE)
    config_verifica = Config.load(CONFIG_VERIFICA, project_root=RADICE)
    stats = NormStats.from_table(read_table(NORM_STATS, fold_dir(config, FOLD_P)))
    layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    soglia_tp = next(float(b.threshold) for b in config.targets if b.name == "tp")

    try:
        emissioni, escluse = emissioni_disponibili(args.previsioni, MODELLI, args.da, args.a)
    except PrevisioneIlleggibile as errore:
        raise SystemExit(str(errore)) from None
    if not emissioni:
        raise SystemExit(f"Nessuna emissione con i campi delle Dolomiti di {', '.join(MODELLI)}")
    with np.load(emissioni[0].file[MODELLI[0]]) as primo:
        riquadro = primo["riquadro"].tolist()
        cerchio = primo["cerchio"]
        latitudini, longitudini = primo["latitudini"], primo["longitudini"]
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statici:
        fetta = {
            "latitude": slice(riquadro[0], riquadro[1]),
            "longitude": slice(riquadro[2], riquadro[3]),
        }
        quota = quota_in_metri(np.asarray(statici["z"].isel(**fetta).values))
        terra = np.asarray(statici["lsm"].isel(**fetta).values)
    pesi = config.training.spatial_weighting
    tutti = gruppi_di_valutazione(
        quota, terra, latitudini, longitudini,
        center_lat=pesi.focus_lat, center_lon=pesi.focus_lon, radius_deg=pesi.focus_radius_deg,
    )
    scelti = [indice for indice, nome in enumerate(tutti.nomi) if nome.startswith("dolomiti/")]
    gruppi = Gruppi(tuple(tutti.nomi[i] for i in scelti), tutti.maschere[scelti])
    if not np.array_equal(gruppi.maschere[0], cerchio):
        raise SystemExit("Il cerchio dei file di P non coincide con quello della valutazione")

    verita = leggi_verita(config_verifica, latitudini, longitudini)
    clima, confini = climatologia_del_riquadro(
        config, FOLD_P, riquadro, soglia_tp, config_verifica.tables_dir
    )
    somme, scartate = calcola_somme(
        emissioni, verita, clima, gruppi, config, stats, layout,
        ARCHIVIO_STEP, config_verifica.tables_dir / "ifs",
    )
    escluse += scartate
    print(
        f"\nverifica di P contro ERA5 sul cerchio delle Dolomiti: {len(somme.emissioni)} emissioni "
        f"delle 00 UTC dal {args.da} al {args.a}; modelli {', '.join(MODELLI)}; ERA5 dello store "
        f"{config_verifica.zarr_path.name} fino al {verita.istanti[-1]:%Y-%m-%d %H} UTC"
    )
    print(
        f"climatologia del fold {FOLD_P}: slot {confini[0]}-{confini[1]}, {clima.slot} slot, "
        f"{clima.giorni} giorni per la neve a 24 h"
    )
    numerosita = gruppi.numerosita()
    print("celle per gruppo: " + ", ".join(f"{nome} {numerosita[nome]}" for nome in gruppi.nomi))
    for motivo in escluse:
        print(f"esclusa {motivo}")
    if not somme.emissioni:
        raise SystemExit("Nessuna emissione con ERA5 completo")
    print(
        f"intervalli a blocchi di {args.giorni_per_blocco} giorni di emissione, il primo dal "
        f"{somme.emissioni[0]:%Y-%m-%d}"
    )

    for indice, nome in enumerate(somme.nomi):
        stampa_tabella(nome, gruppi, somme.somme[indice], np.zeros(somme.somme.shape[1:4]))
    principale = somme.nomi[0]
    for riferimento in somme.nomi[1:]:
        stampa_confronto(
            [riferimento, principale],
            gruppi,
            [somme.somme[somme.nomi.index(riferimento)], somme.somme[0]],
            somme.emissioni,
            args,
        )
    stampa_per_giorno(somme, gruppi, args)
    stampa_neve(somme, gruppi, args)


if __name__ == "__main__":
    with registra_esecuzione("verifica_p"):
        main()
