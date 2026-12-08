"""Valutazione unica del periodo R: il modello di verifica contro persistenza e climatologia.

Contratto (`agent/research/2026-10-06_contratto_prodotto.md`, sezioni 4 e 6 e annotazioni): R va
dal 01/10/2023 al 30/09/2025 e si apre una sola volta, con la ricetta congelata addestrata sul
fold 82 (`configs/h_6h_5g_finale.yaml`, checkpoint migliore sulla validazione) e ingressi ERA5.

Griglia, verita' ERA5. Una finestra al giorno, con l'ultimo ingresso alle 00 UTC (l'emissione di
P) e tutte le scadenze nei giorni da `--da` ad `--a`. Per ogni finestra si sommano, per gruppo e
scadenza, gli errori di `scripts/valuta_per_quota.py` di tre previsioni: H; la persistenza diurna
(per ogni scadenza l'ultima osservazione ERA5 alla stessa ora; frazione di neve e neve a 24 h
dalle ultime 24 h osservate); la climatologia del periodo di addestramento del fold (medie e
frequenze per cella, mese e ora; neve a 24 h: frequenza di ogni soglia per cella e mese).
Persistenza e climatologia si scrivono nel layout delle uscite di H, cosi' le metriche escono
dallo stesso codice. Confronti appaiati con bootstrap a blocchi di 5 giorni, sull'anno intero e
sugli inverni (emissione da novembre ad aprile); per la neve a 24 h, sugli inverni, il BSS delle
teste per soglia rispetto a climatologia e persistenza, con le date con evento (sotto 15 la soglia
e' descrittiva), l'affidabilita' e la scomposizione del Brier.

Campi neve Meteotrentino. Le finestre degli inverni con l'ultimo ingresso alle 06 UTC (il giorno
g sono le 24 h del rilievo del mattino), alla cella piu' vicina a ogni campo, con le funzioni di
`scripts/verifica_neve_campi.py`: BSS delle teste rispetto alla climatologia per campo e mese dei
rilievi prima del periodo, ERA5 sulle stesse coppie (contato si/no), errori della SWE. MAE e
bias della SWE restano con la regola con cui R e' stato aperto (23/11/2026): la SWE di H e quella
di ERA5 ciascuna nei propri giorni nevosi (osservata o quella SWE >= 1 mm), passati espliciti a
`valuta`; non i giorni comuni a tutte le varianti, default di `valuta` dal 05/12/2026, che
cambierebbero i numeri di R gia' aperto.

Senza `--apri-r` lo script rifiuta finestre che toccano R: le prove si fanno fuori (per esempio
sulla validazione del fold 82). `--apri-r` vuole periodo, config e fold del contratto e l'albero
git pulito; scrive il registro dell'apertura prima di calcolare, rilegge le somme gia' salvate
invece di ricalcolarle e rifiuta impostazioni diverse da quelle registrate.

Uso:
    python -u scripts/valuta_periodo_r.py --da 2023-02-17 --a 2023-04-18     # prova fuori da R
    python -u scripts/valuta_periodo_r.py --apri-r                           # una volta sola
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
import xarray as xr

from dwf.config import Config
from dwf.data.dataset import (
    KEY_SLOT,
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    split_baselines,
    split_bounds,
    usable_mask,
)
from dwf.data.features import NormStats, to_working_units
from dwf.data.meteotrentino import leggi_campi, leggi_rilievi
from dwf.data.topography import quota_in_metri
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM
from dwf.neve_osservata import CorrezioneNeve, carica_correzione, indici_fascia
from dwf.persistence import WEIGHTS_NAME
from dwf.provenienza import impronta_configurazione, provenienza
from dwf.registro import registra_esecuzione
from dwf.slots import diurnal_reference_index
from dwf.train import fold_dir, load_checkpoint
from dwf.valutazione_quota import (
    METRICHE,
    Gruppi,
    blocchi_di_giorni,
    bootstrap_a_blocchi,
    gruppi_di_valutazione,
    intervallo_differenza_relativa,
    metriche_da_somme,
    somme_per_gruppo,
)

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.valuta_per_quota import (  # noqa: E402
    GRUPPI_NEVE,
    LIMITI_AFFIDABILITA,
    _rapporto,
    campi_della_finestra,
    metriche_brier,
    neve_della_finestra,
    ricampiona_a_blocchi,
    somma_per_gruppo,
    stampa_confronto,
    stampa_neve,
    stampa_tabella,
)
from scripts.verifica_neve_campi import (  # noqa: E402
    CARTELLA,
    CLIMA,
    TUTTI,
    Estratti,
    Valutazione,
    _metrica,
    _numero,
    celle_piu_vicine,
    clima_alle_date,
    climatologia,
    con_totale,
    date_dei_giorni,
    giorni_nevosi_comuni,
    intervallo,
    osservati_allineati,
    uscite_ai_campi,
    valuta,
)

INIZIO_R = date(2023, 10, 1)
FINE_R = date(2025, 9, 30)
FOLD_R = 82
CONFIG_R = RADICE / "configs" / "h_6h_5g_finale.yaml"
ORA_EMISSIONE_UTC = 0
ORA_RILIEVO_UTC = 6
MESI_INVERNO = frozenset({11, 12, 1, 2, 3, 4})
GIORNI_EVENTO_MINIMI = 15
H = "H"
PERSISTENZA = "persistenza"
CLIMATOLOGIA = "climatologia"
PREVISIONI = (H, PERSISTENZA, CLIMATOLOGIA)
# Per giorno di scadenza: t2m su tutti i gruppi (fasce di quota), il resto su questi.
GRUPPI_PER_GIORNO = ("dominio/tutte", "dolomiti/tutte")
VARIABILI_CLIMA = ("t2m", "tcc", "u10", "v10", "tp", "sf")
# Probabilita' 0/1 della persistenza: in float32 la sigmoide di +-200 vale esattamente 1 e 0, cosi'
# un Brier di riferimento nullo resta nullo (skill indefinita) invece di valere ~1e-26.
LOGIT_CERTO = 200.0
# Le probabilita' e le frazioni dei riferimenti restano dentro (0, 1), dove il logit e' finito.
MARGINE_PROBABILITA = 1e-6
# Frazione di neve dove il riferimento non ha precipitazione: nessuna informazione sul tipo.
FRAZIONE_IGNOTA = 0.5
VERSIONE_CLIMA = 1
VERSIONE_RIFERIMENTI = 2
SLOT_PER_BLOCCO_CLIMA = 32
REGISTRO = "apertura_r.json"
SOMME_GRIGLIA = "somme_griglia.npz"
ESTRATTI_CAMPI = "estratti_campi_neve.npz"
FILE_CLIMA = "climatologia_addestramento.npz"


# --------------------------------------------------------------------------- #
# Finestre e guardia di R
# --------------------------------------------------------------------------- #


def inizi_del_periodo(
    valid_time: Callable[[int], datetime],
    utilizzabili: np.ndarray,
    da: date,
    a: date,
    ingressi: int,
    uscite: int,
    ora: int = ORA_EMISSIONE_UTC,
) -> list[int]:
    """Inizi con l'ultimo ingresso alle `ora` UTC, slot tutti utilizzabili e scadenze dal `da`
    all'`a` compresi."""
    totale = ingressi + uscite
    inizi = []
    for inizio in range(utilizzabili.size - totale + 1):
        if valid_time(inizio + ingressi - 1).hour != ora:
            continue
        if valid_time(inizio + ingressi).date() < da or valid_time(inizio + totale - 1).date() > a:
            continue
        if bool(utilizzabili[inizio : inizio + totale].all()):
            inizi.append(inizio)
    return inizi


def tocca_r(valid_time: Callable[[int], datetime], inizi: Sequence[int], totale: int) -> bool:
    """Vero se uno slot di una finestra, ingresso o scadenza, cade in R."""
    return any(
        valid_time(inizio).date() <= FINE_R and valid_time(inizio + totale - 1).date() >= INIZIO_R
        for inizio in inizi
    )


def registra_apertura(cartella: Path, identita: dict[str, Any], origine: dict[str, Any]) -> bool:
    """Scrive il registro dell'apertura di R; False se c'era gia' con le stesse impostazioni.

    Un registro con impostazioni diverse ferma tutto: R si apre una volta sola.
    """
    identita = json.loads(json.dumps(identita))
    percorso = cartella / REGISTRO
    if percorso.exists():
        registrato = json.loads(percorso.read_text(encoding="utf-8"))
        if registrato["identita"] != identita:
            diverse = sorted(
                chiave
                for chiave in set(registrato["identita"]) | set(identita)
                if registrato["identita"].get(chiave) != identita.get(chiave)
            )
            raise SystemExit(
                f"R e' gia' stata aperta il {registrato['aperta_il']} con impostazioni diverse "
                f"({', '.join(diverse)}): non si riapre ({percorso})"
            )
        print(f"R aperta il {registrato['aperta_il']} con le stesse impostazioni ({percorso})")
        return False
    cartella.mkdir(parents=True, exist_ok=True)
    voce = {
        "aperta_il": datetime.now(UTC).isoformat(timespec="seconds"),
        "identita": identita,
        "provenienza": origine,
    }
    percorso.write_text(json.dumps(voce, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"apertura di R registrata in {percorso}")
    return True


# --------------------------------------------------------------------------- #
# Climatologia del periodo di addestramento
# --------------------------------------------------------------------------- #


class Climatologia(NamedTuple):
    """Tabelle del periodo di addestramento.

    Per (mese, ora, lat, lon): medie di t2m, tcc e velocita' del vento a 10 m, frequenza di `tp`
    sopra la soglia di occorrenza, `tp` e frazione di neve medi dove la supera. Per (mese,
    soglia, lat, lon): frequenza della neve a 24 h (06-00 UTC) oltre ogni soglia di `SOGLIE_MM`.
    """

    t2m: np.ndarray
    tcc: np.ndarray
    vento: np.ndarray
    occorrenza: np.ndarray
    quantita: np.ndarray
    frazione: np.ndarray
    neve24: np.ndarray
    slot: int
    giorni: int


TABELLE_CLIMA = Climatologia._fields[:7]


def climatologia_di_addestramento(
    store: xr.Dataset,
    utilizzabili: np.ndarray,
    inizio: int,
    fine: int,
    soglia_tp: float,
    *,
    slot_per_blocco: int = SLOT_PER_BLOCCO_CLIMA,
) -> Climatologia:
    """Climatologia degli slot utilizzabili in `[inizio, fine)` di uno store ERA5 a 6 ore.

    `store` ha le variabili di `VARIABILI_CLIMA` sull'asse `slot`, nelle unita' dello store
    (convertite con `to_working_units`, come fa il lettore). La neve di uno slot e' la verita' di
    `neve_della_finestra`: `tp` x frazione di neve dove `tp` supera la soglia, 0 altrove. Le 24 h
    della neve sono gli slot delle 06, 12 e 18 UTC e delle 00 UTC del giorno dopo, tutti
    utilizzabili e dentro l'intervallo, come i giorni delle finestre emesse alle 00 UTC; il mese
    e' quello delle 06 UTC.
    """
    if slot_per_blocco % SLOT_PER_GIORNO:
        raise ValueError(f"slot_per_blocco deve essere un multiplo di {SLOT_PER_GIORNO}")
    tempi = pd.DatetimeIndex(pd.to_datetime(store["valid_time"].values))
    passi = np.diff(tempi[inizio:fine].to_numpy())
    if passi.size and not (passi == np.timedelta64(6, "h")).all():
        raise ValueError("Lo store non ha slot consecutivi a 6 ore")
    mesi = tempi.month.to_numpy() - 1
    ore = tempi.hour.to_numpy() // 6
    righe, colonne = int(store.sizes["latitude"]), int(store.sizes["longitude"])
    forma = (12, SLOT_PER_GIORNO, righe, colonne)
    conteggi = np.zeros(forma[:2])
    somme = {
        nome: np.zeros(forma)
        for nome in ("t2m", "tcc", "vento", "bagnati", "quantita", "frazione")
    }
    giorni_per_mese = np.zeros(12)
    eventi = np.zeros((12, len(SOGLIE_MM), righe, colonne))
    primo_giorno = next((slot for slot in range(inizio, fine) if tempi[slot].hour == 6), fine)
    confini = [inizio, *range(primo_giorno, fine, slot_per_blocco), fine]
    avvio = time.perf_counter()
    for numero_blocco, (blocco_inizio, blocco_fine) in enumerate(itertools.pairwise(confini)):
        if blocco_fine <= blocco_inizio:
            continue
        if numero_blocco % 100 == 1:
            print(
                f"  climatologia: slot {blocco_inizio - inizio}/{fine - inizio}, "
                f"{time.perf_counter() - avvio:.0f} s",
                flush=True,
            )
        fetta = slice(blocco_inizio, blocco_fine)
        valori = {
            nome: to_working_units(
                nome, np.asarray(store[nome].isel(slot=fetta).values, dtype=np.float32)
            )
            for nome in VARIABILI_CLIMA
        }
        validi = np.asarray(utilizzabili[fetta], dtype=bool)
        for nome, campo in valori.items():
            if not np.isfinite(campo[validi]).all():
                raise ValueError(
                    f"{nome}: valori non finiti negli slot utilizzabili "
                    f"{blocco_inizio}-{blocco_fine}"
                )
        tp = valori["tp"]
        bagnato = tp > soglia_tp
        frazione = np.zeros_like(tp)
        np.divide(valori["sf"], tp, out=frazione, where=bagnato)
        np.clip(frazione, 0.0, 1.0, out=frazione)
        campi = {
            "t2m": valori["t2m"],
            "tcc": valori["tcc"],
            "vento": np.hypot(valori["u10"], valori["v10"]),
            "bagnati": bagnato,
            "quantita": np.where(bagnato, tp, 0.0),
            "frazione": frazione,
        }
        mesi_blocco, ore_blocco = mesi[fetta], ore[fetta]
        for mese, ora in sorted(set(zip(mesi_blocco[validi], ore_blocco[validi], strict=True))):
            scelti = validi & (mesi_blocco == mese) & (ore_blocco == ora)
            conteggi[mese, ora] += scelti.sum()
            for nome, campo in campi.items():
                somme[nome][mese, ora] += campo[scelti].sum(axis=0, dtype=np.float64)
        if blocco_inizio < primo_giorno:
            continue
        interi = (blocco_fine - blocco_inizio) // SLOT_PER_GIORNO
        if interi == 0:
            continue
        coda = interi * SLOT_PER_GIORNO
        neve24 = (1000.0 * tp[:coda] * frazione[:coda]).reshape(
            interi, SLOT_PER_GIORNO, righe, colonne
        ).sum(axis=1, dtype=np.float64)
        completi = validi[:coda].reshape(interi, SLOT_PER_GIORNO).all(axis=1)
        mesi_giorni = mesi_blocco[:coda:SLOT_PER_GIORNO]
        for mese in np.unique(mesi_giorni[completi]):
            scelti = completi & (mesi_giorni == mese)
            giorni_per_mese[mese] += scelti.sum()
            for posizione, soglia in enumerate(SOGLIE_MM):
                eventi[mese, posizione] += (neve24[scelti] >= soglia).sum(axis=0)

    numero = np.broadcast_to(conteggi[:, :, None, None], forma)
    bagnati = somme["bagnati"]
    return Climatologia(
        t2m=_rapporto(somme["t2m"], numero).astype(np.float32),
        tcc=_rapporto(somme["tcc"], numero).astype(np.float32),
        vento=_rapporto(somme["vento"], numero).astype(np.float32),
        occorrenza=_rapporto(bagnati, numero).astype(np.float32),
        # Dove nel periodo non supera mai la soglia: la soglia, e nessuna informazione sul tipo.
        quantita=np.where(bagnati > 0, _rapporto(somme["quantita"], bagnati), soglia_tp).astype(
            np.float32
        ),
        frazione=np.where(
            bagnati > 0, _rapporto(somme["frazione"], bagnati), FRAZIONE_IGNOTA
        ).astype(np.float32),
        neve24=_rapporto(
            eventi, np.broadcast_to(giorni_per_mese[:, None, None, None], eventi.shape)
        ).astype(np.float32),
        slot=int(conteggi.sum()),
        giorni=int(giorni_per_mese.sum()),
    )


def impronta_tabelle(clima: Climatologia) -> str:
    """SHA-256 del contenuto delle tabelle, per riconoscerle nel registro di R."""
    impronta = hashlib.sha256()
    for nome in TABELLE_CLIMA:
        impronta.update(nome.encode("utf-8"))
        impronta.update(np.ascontiguousarray(getattr(clima, nome)).tobytes())
    impronta.update(f"{clima.slot}/{clima.giorni}".encode())
    return impronta.hexdigest()


def climatologia_del_fold(
    config: Config, fold: int, soglia_tp: float, cartella: Path
) -> tuple[Climatologia, tuple[int, int]]:
    """Climatologia dell'addestramento del fold, salvata in `cartella` e riusata finche' non
    cambiano store, confini e soglia."""
    confini = split_bounds(config, fold, "train")
    if confini is None:
        raise SystemExit(f"Il fold {fold} non ha un periodo di addestramento")
    inizio, fine = confini
    metadati = config.zarr_path / ".zmetadata"
    chiave = hashlib.sha256(
        json.dumps(
            {
                "versione": VERSIONE_CLIMA,
                "store": [config.zarr_path.name, hashlib.sha256(metadati.read_bytes()).hexdigest()],
                "confini": [inizio, fine],
                "soglia_tp": soglia_tp,
                "soglie_mm": list(SOGLIE_MM),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    percorso = cartella / FILE_CLIMA
    if percorso.exists():
        with np.load(percorso, allow_pickle=False) as salvato:
            if str(salvato["chiave"]) == chiave:
                print(f"climatologia riusata da {percorso}")
                return Climatologia(
                    **{nome: salvato[nome] for nome in TABELLE_CLIMA},
                    slot=int(salvato["slot"]),
                    giorni=int(salvato["giorni"]),
                ), confini
    print(f"climatologia dell'addestramento, slot {inizio}-{fine}: calcolo", flush=True)
    avvio = time.perf_counter()
    with xr.open_zarr(config.zarr_path, consolidated=True, chunks=None) as store:
        clima = climatologia_di_addestramento(
            store, usable_mask(config), inizio, fine, soglia_tp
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
    return clima, confini


# --------------------------------------------------------------------------- #
# Riferimenti scritti nel layout delle uscite di H
# --------------------------------------------------------------------------- #


def logit(probabilita: np.ndarray) -> np.ndarray:
    limitate = np.clip(probabilita, MARGINE_PROBABILITA, 1.0 - MARGINE_PROBABILITA)
    return np.log(limitate) - np.log1p(-limitate)


def media_normalizzata(stats: NormStats, variabile: str, valori: np.ndarray) -> np.ndarray:
    """Inversa della decodifica lineare delle medie in `campi_della_finestra`."""
    return (np.asarray(valori, dtype=np.float64) - float(stats.mean[variabile])) / float(
        stats.std[variabile]
    )


def previsione_nel_layout(
    layout: OutputLayout,
    forma: tuple[int, int],
    valori: dict[tuple[str, str], np.ndarray],
) -> torch.Tensor:
    """Tensore (1, canali, lat, lon) di H con i valori dati per (variabile, componente).

    Ogni valore e' (scadenza, lat, lon) nello spazio delle uscite (medie normalizzate, logit,
    quantita' normalizzata); le componenti non date restano a zero.
    """
    previsione = torch.zeros((1, layout.total_channels, *forma), dtype=torch.float32)
    for (variabile, componente), campo in valori.items():
        blocco = layout.block(variabile, componente)
        previsione[0, blocco.start : blocco.stop] = torch.from_numpy(
            np.ascontiguousarray(np.broadcast_to(campo, (blocco.n_channels, *forma)), np.float32)
        )
    return previsione


def previsione_di_persistenza(
    finestra: dict[str, np.ndarray],
    ingressi: int,
    uscite: int,
    stats: NormStats,
    layout: OutputLayout,
    soglia_tp: float,
) -> torch.Tensor:
    """Persistenza diurna di una finestra grezza (slot, lat, lon) nelle unita' di lavoro.

    Per ogni scadenza t2m, tcc, vento (u e v) e `tp` sono l'ultima osservazione alla stessa ora
    (`diurnal_reference_index`; l'occorrenza e' 0/1, la quantita' quella osservata). Frazione di
    neve e teste per soglia vengono dalle ultime 24 h osservate, come la "persistenza" di
    `neve_della_finestra`: frazione `FRAZIONE_IGNOTA` dove non ha precipitato.
    """
    indici = [
        diurnal_reference_index(scadenza, ingressi, SLOT_PER_GIORNO) for scadenza in range(uscite)
    ]

    def ripetuta(nome: str) -> np.ndarray:
        return np.asarray(finestra[nome][indici], dtype=np.float64)

    tp = ripetuta("tp")
    ultime = slice(ingressi - SLOT_PER_GIORNO, ingressi)
    tp_24h = np.asarray(finestra["tp"][ultime], dtype=np.float64).sum(axis=0)
    sf_24h = np.asarray(finestra["sf"][ultime], dtype=np.float64).sum(axis=0)
    frazione = np.full_like(tp_24h, FRAZIONE_IGNOTA)
    np.divide(sf_24h, tp_24h, out=frazione, where=tp_24h > soglia_tp)
    np.clip(frazione, 0.0, 1.0, out=frazione)
    valori = {
        (nome, "mean"): media_normalizzata(stats, nome, ripetuta(nome))
        for nome in ("t2m", "tcc", "u10", "v10")
    }
    valori[("tp", "occurrence_logit")] = np.where(tp > soglia_tp, LOGIT_CERTO, -LOGIT_CERTO)
    valori[("tp", "amount")] = stats.normalize("tp", tp)
    valori[("sf", "fraction_logit")] = logit(frazione)
    neve_mm = 1000.0 * sf_24h
    for posizione, componente in enumerate(layout.threshold_components("sf")):
        valori[("sf", componente)] = np.where(
            neve_mm >= SOGLIE_MM[posizione], LOGIT_CERTO, -LOGIT_CERTO
        )
    return previsione_nel_layout(layout, tp_24h.shape, valori)


def previsione_climatologica(
    clima: Climatologia,
    istanti: Sequence[datetime],
    giorni: Sequence[date],
    stats: NormStats,
    layout: OutputLayout,
) -> torch.Tensor:
    """Climatologia per gli `istanti` delle scadenze e i `giorni` (primo giorno di ogni 24 h).

    Il vento entra come velocita' media lungo x (v nullo): `campi_della_finestra` ne prende il
    modulo. Le teste per soglia valgono la frequenza della soglia nel mese del giorno.
    """
    mesi = np.array([istante.month - 1 for istante in istanti])
    ore = np.array([istante.hour // 6 for istante in istanti])

    def tabella(campo: np.ndarray) -> np.ndarray:
        return np.asarray(campo[mesi, ore], dtype=np.float64)

    vento = tabella(clima.vento)
    valori = {
        ("t2m", "mean"): media_normalizzata(stats, "t2m", tabella(clima.t2m)),
        ("tcc", "mean"): media_normalizzata(stats, "tcc", tabella(clima.tcc)),
        ("u10", "mean"): media_normalizzata(stats, "u10", vento),
        ("v10", "mean"): media_normalizzata(stats, "v10", np.zeros_like(vento)),
        ("tp", "occurrence_logit"): logit(tabella(clima.occorrenza)),
        ("tp", "amount"): stats.normalize("tp", tabella(clima.quantita)),
        ("sf", "fraction_logit"): logit(tabella(clima.frazione)),
    }
    mesi_giorni = np.array([giorno.month - 1 for giorno in giorni])
    giorno_della_scadenza = np.minimum(np.arange(len(istanti)) // SLOT_PER_GIORNO, len(giorni) - 1)
    for posizione, componente in enumerate(layout.threshold_components("sf")):
        per_giorno = np.asarray(clima.neve24[mesi_giorni, posizione], dtype=np.float64)
        valori[("sf", componente)] = logit(per_giorno[giorno_della_scadenza])
    return previsione_nel_layout(layout, vento.shape[1:], valori)


# --------------------------------------------------------------------------- #
# Somme per finestra sulla griglia
# --------------------------------------------------------------------------- #


class Modello(NamedTuple):
    config: Config
    fold: int
    network: torch.nn.Module
    stats: NormStats
    input_layout: Any
    output_layout: OutputLayout
    reader: Any
    soglia_tp: float


class SommeGriglia(NamedTuple):
    """Somme per finestra delle previsioni di `PREVISIONI`, nello stesso ordine sull'asse 0."""

    starts: list[int]
    # Istante dell'ultimo ingresso, alle 00 UTC.
    emissioni: list[datetime]
    # (previsione, finestra, scadenza, gruppo, quantita') di `somme_per_gruppo`.
    somme: np.ndarray
    # (previsione, finestra, scadenza, gruppo): tcc grezza fuori da [0, 1].
    fuori: np.ndarray
    # (previsione, finestra, decodifica, soglia, gruppo, 4) di `neve_della_finestra`.
    neve: np.ndarray
    # (previsione, finestra, soglia, giorno, gruppo, quantita') di `somme_brier_soglie`.
    brier: np.ndarray


def _dataset(modello: Modello, starts: Sequence[int]) -> WeatherWindowDataset:
    config = modello.config
    return WeatherWindowDataset(
        config,
        modello.input_layout,
        modello.stats,
        list(starts),
        modello.reader,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
    )


def _previsione_di_h(modello: Modello, campione: dict[str, torch.Tensor]) -> torch.Tensor:
    """Come `valuta_per_quota.valuta_config`: la rete piu' l'ancoraggio diurno."""
    _, riferimenti = split_baselines(campione)
    return modello.output_layout.apply_anchor(
        uscita_grossa(chiama_rete(modello.network, campione, aggiungi_lotto=True)),
        {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
    )


@torch.no_grad()
def calcola_somme_griglia(
    modello: Modello, starts: Sequence[int], clima: Climatologia, gruppi: Gruppi
) -> SommeGriglia:
    config, reader, layout, stats = (
        modello.config, modello.reader, modello.output_layout, modello.stats
    )
    ingressi, uscite = config.windows.input_slots, config.windows.output_slots
    dataset = _dataset(modello, starts)
    modello.network.eval()
    raccolte: dict[str, list[list[np.ndarray]]] = {nome: [[], [], [], []] for nome in PREVISIONI}
    emissioni = [reader.valid_time(inizio + ingressi - 1) for inizio in starts]
    avvio = time.perf_counter()
    for posizione, inizio in enumerate(starts):
        campione = dataset[posizione]
        assert int(campione[KEY_SLOT]) == inizio
        finestra = reader.read_window(inizio, ingressi + uscite)
        istanti = [reader.valid_time(inizio + ingressi + scadenza) for scadenza in range(uscite)]
        giorni = [
            emissioni[posizione].date() + timedelta(days=giorno)
            for giorno in range(uscite // SLOT_PER_GIORNO)
        ]
        previsioni = {
            H: _previsione_di_h(modello, campione),
            PERSISTENZA: previsione_di_persistenza(
                finestra, ingressi, uscite, stats, layout, modello.soglia_tp
            ),
            CLIMATOLOGIA: previsione_climatologica(clima, istanti, giorni, stats, layout),
        }
        neve_passata = finestra["sf"][ingressi - SLOT_PER_GIORNO : ingressi]
        for nome, previsione in previsioni.items():
            campi = campi_della_finestra(previsione, campione, layout, stats)
            contingenze, brier = neve_della_finestra(
                previsione, campione, layout, stats, neve_passata, gruppi.maschere
            )
            if brier is None:
                raise SystemExit(f"{config.paths.models_subdir}: servono le teste per soglia")
            for raccolta, valore in zip(
                raccolte[nome],
                (
                    somme_per_gruppo(campi, gruppi.maschere),
                    somma_per_gruppo(campi["tcc_fuori"], gruppi.maschere),
                    contingenze,
                    brier,
                ),
                strict=True,
            ):
                raccolta.append(valore)
        if posizione == 0 or (posizione + 1) % 20 == 0:
            print(
                f"  griglia: {posizione + 1}/{len(starts)} finestre, "
                f"{time.perf_counter() - avvio:.0f} s",
                flush=True,
            )
    somme, fuori, neve, brier = (
        np.stack([np.stack(raccolte[nome][indice]) for nome in PREVISIONI]) for indice in range(4)
    )
    return SommeGriglia(list(starts), emissioni, somme, fuori, neve, brier)


def somme_griglia(
    modello: Modello,
    starts: Sequence[int],
    clima: Climatologia,
    gruppi: Gruppi,
    percorso: Path,
    chiave: str,
    ricalcola: bool,
) -> SommeGriglia:
    """Somme salvate in `percorso` se hanno la stessa `chiave`, altrimenti calcolate e salvate."""
    if percorso.exists() and not ricalcola:
        with np.load(percorso, allow_pickle=False) as salvato:
            if str(salvato["chiave"]) == chiave and salvato["starts"].tolist() == list(starts):
                print(f"griglia: somme riusate da {percorso}")
                return SommeGriglia(
                    list(starts),
                    [datetime.fromisoformat(testo) for testo in salvato["emissioni"].tolist()],
                    salvato["somme"],
                    salvato["fuori"],
                    salvato["neve"],
                    salvato["brier"],
                )
    risultato = calcola_somme_griglia(modello, starts, clima, gruppi)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        percorso,
        chiave=np.array(chiave),
        starts=np.array(risultato.starts),
        emissioni=np.array([istante.isoformat() for istante in risultato.emissioni]),
        nomi=np.array(PREVISIONI),
        gruppi=np.array(gruppi.nomi),
        somme=risultato.somme,
        fuori=risultato.fuori,
        neve=risultato.neve,
        brier=risultato.brier,
    )
    print(f"griglia: somme salvate in {percorso}")
    return risultato


# --------------------------------------------------------------------------- #
# Stampe della griglia
# --------------------------------------------------------------------------- #


def _variazione(
    candidata: float, riferimento: float, ricampionate: np.ndarray, base: np.ndarray
) -> str:
    basso, alto = intervallo_differenza_relativa(ricampionate, base)
    return f"{100 * (candidata / riferimento - 1):+.1f}% [{100 * basso:+.1f}, {100 * alto:+.1f}]"


def stampa_per_giorno(
    gruppi: Gruppi, somme: Sequence[np.ndarray], istanti: Sequence[datetime], args
) -> None:
    """Metriche per giorno di scadenza delle tre previsioni e variazione di H [IC 95%]."""
    giorni = somme[0].shape[1] // SLOT_PER_GIORNO
    per_giorno = [
        valori[:, : giorni * SLOT_PER_GIORNO]
        .reshape(valori.shape[0], giorni, SLOT_PER_GIORNO, *valori.shape[2:])
        .sum(axis=2)
        for valori in somme
    ]
    blocchi = blocchi_di_giorni(list(istanti), args.giorni_per_blocco)
    ricampionate = bootstrap_a_blocchi(
        per_giorno, blocchi, ripetizioni=args.ripetizioni, seme=args.seme
    )
    puntuali = [metriche_da_somme(valori.sum(axis=0)) for valori in per_giorno]
    print(
        f"\nper giorno di scadenza g (le 24 h fino a +24g h): {' | '.join(PREVISIONI)}; H contro "
        f"{PERSISTENZA} e {CLIMATOLOGIA}, variazione % [IC 95%] (negativa = H meglio); t2m su "
        "tutti i gruppi, il resto su " + ", ".join(GRUPPI_PER_GIORNO)
    )
    for colonna, gruppo in enumerate(gruppi.nomi):
        for metrica in METRICHE:
            if gruppo not in GRUPPI_PER_GIORNO and not metrica.startswith("t2m"):
                continue
            for giorno in range(giorni):
                valori = [risultato[metrica][giorno, colonna] for risultato in puntuali]
                if metrica.endswith("bias_c") or metrica.endswith("_bias"):
                    variazioni = ["-", "-"]
                else:
                    variazioni = [
                        _variazione(
                            valori[0],
                            valori[indice],
                            ricampionate[0][metrica][:, giorno, colonna],
                            ricampionate[indice][metrica][:, giorno, colonna],
                        )
                        for indice in (1, 2)
                    ]
                print(
                    f"{gruppo:<20} {metrica:<17} g{giorno + 1} "
                    + " ".join(f"{valore:>9.4f}" for valore in valori)
                    + "  " + " | ".join(variazioni)
                )


def date_con_evento(eventi: np.ndarray, emissioni: Sequence[datetime]) -> np.ndarray:
    """Date distinte con almeno una cella oltre soglia: (soglia, 1 + giorno, gruppo).

    `eventi` (finestra, soglia, giorno, gruppo) booleano; il giorno g (da 0) di una finestra
    emessa alle 00 UTC e' la data dell'emissione + g. L'indice 0 conta tutti i giorni insieme;
    la stessa data in finestre diverse conta una volta.
    """
    base = np.array([np.datetime64(istante.date(), "D") for istante in emissioni])
    date = base[:, None] + np.arange(eventi.shape[2])
    risultato = np.zeros((eventi.shape[1], 1 + eventi.shape[2], eventi.shape[3]), dtype=np.int64)
    for soglia, gruppo in itertools.product(range(eventi.shape[1]), range(eventi.shape[3])):
        risultato[soglia, 0, gruppo] = np.unique(date[eventi[:, soglia, :, gruppo]]).size
        for giorno in range(eventi.shape[2]):
            scelte = date[eventi[:, soglia, giorno, gruppo], giorno]
            risultato[soglia, 1 + giorno, gruppo] = np.unique(scelte).size
    return risultato


def skill_di_brier(
    brier: Sequence[np.ndarray], blocchi: np.ndarray, *, ripetizioni: int, seme: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Brier puntuale e ricampionato di ogni previsione, (soglia, 1 + giorno, gruppo).

    `brier` (finestra, soglia, giorno, gruppo, quantita') di `somme_brier_soglie`; l'indice 0
    dei giorni li somma tutti. Stessi blocchi ed estrazioni per tutte (confronto appaiato).
    """
    somme = [con_totale(valori[..., :2]) for valori in brier]
    ricampionate = ricampiona_a_blocchi(somme, blocchi, ripetizioni=ripetizioni, seme=seme)
    totali = [valori.sum(axis=0) for valori in somme]
    puntuali = [_rapporto(valori[..., 0], valori[..., 1]) for valori in totali]
    return puntuali, [_rapporto(valori[..., 0], valori[..., 1]) for valori in ricampionate]


def stampa_bss(
    gruppi: Gruppi, brier: Sequence[np.ndarray], emissioni: Sequence[datetime], args
) -> None:
    """BSS delle teste di H rispetto a climatologia e persistenza, per gruppo, soglia e giorno."""
    blocchi = blocchi_di_giorni(list(emissioni), args.giorni_per_blocco)
    puntuali, ricampionate = skill_di_brier(
        brier, blocchi, ripetizioni=args.ripetizioni, seme=args.seme
    )
    giorni_evento = date_con_evento(brier[0][..., 2] > 0, emissioni)
    totali = con_totale(brier[0][..., :3]).sum(axis=0)
    frequenza = _rapporto(totali[..., 2], totali[..., 1])
    indice_clima, indice_persistenza = PREVISIONI.index(CLIMATOLOGIA), PREVISIONI.index(PERSISTENZA)
    colonne_giorni = puntuali[0].shape[1]
    print(
        f"\n== {H}: teste per soglia contro ERA5, P(neve fresca 24 h >= soglia), {len(emissioni)} "
        f"finestre; BSS = 1 - BS_H / BS_rif con rif = {CLIMATOLOGIA} dell'addestramento (per "
        f"cella e mese) o {PERSISTENZA} delle ultime 24 h; [IC 95%] bootstrap a blocchi; "
        f"g_ev = date con evento nel gruppo (sotto {GIORNI_EVENTO_MINIMI} descrittiva)"
    )
    print(
        f"{'gruppo':<20} {'soglia':>6} {'giorno':>6} {'g_ev':>5} {'eventi':>8} {'freq':>9} "
        f"{'BS_H':>9} {'BS_clima':>9} {'BS_pers':>9}  BSS contro {CLIMATOLOGIA} | contro "
        f"{PERSISTENZA}"
    )
    for gruppo in GRUPPI_NEVE:
        colonna = gruppi.nomi.index(gruppo)
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(colonne_giorni):
                cella = (posizione, giorno, colonna)
                parti = [
                    _con_skill(puntuali, ricampionate, cella, indice)
                    for indice in (indice_clima, indice_persistenza)
                ]
                eventi_giorni = int(giorni_evento[cella])
                nota = "  descrittiva" if eventi_giorni < GIORNI_EVENTO_MINIMI else ""
                print(
                    f"{gruppo:<20} {soglia:>6.0f} {_etichetta_giorno(giorno, colonne_giorni):>6} "
                    f"{eventi_giorni:>5} {int(totali[..., 2][cella]):>8} "
                    f"{_numero(frequenza[cella], 6):>9} "
                    + " ".join(f"{_numero(valori[cella], 6):>9}" for valori in puntuali)
                    + "  " + " | ".join(parti) + nota
                )


def _etichetta_giorno(indice: int, totale: int) -> str:
    return f"1-{totale - 1}" if indice == 0 else str(indice)


def _con_skill(
    puntuali: Sequence[np.ndarray],
    ricampionate: Sequence[np.ndarray],
    cella: tuple[int, ...],
    indice: int,
) -> str:
    """BSS di H rispetto alla previsione `indice`, con intervallo dal bootstrap."""
    valore = 1.0 - _rapporto(np.asarray(puntuali[0][cella]), np.asarray(puntuali[indice][cella]))
    ripetute = (slice(None), *cella)
    serie = 1.0 - _rapporto(ricampionate[0][ripetute], ricampionate[indice][ripetute])
    basso, alto = intervallo(serie)
    return f"{_numero(float(valore))} [{_numero(float(basso))}, {_numero(float(alto))}]"


def scomposizione_brier(somme: np.ndarray) -> dict[str, np.ndarray]:
    """Affidabilita', risoluzione e incertezza (Murphy) dalle classi di `somme_brier_soglie`.

    Con le probabilita' raggruppate in classi la scomposizione e' approssimata: BS ~ REL - RES +
    UNC, a meno della varianza dentro le classi.
    """
    metriche = metriche_brier(somme)
    celle = metriche["classi_celle"]
    totale = celle.sum(axis=-1)
    media = metriche["frequenza"]
    scarti_rel = np.nansum(
        celle * (metriche["classi_p"] - metriche["classi_frequenza"]) ** 2, axis=-1
    )
    scarti_res = np.nansum(celle * (metriche["classi_frequenza"] - media[..., None]) ** 2, axis=-1)
    return {
        "brier": metriche["brier"],
        "affidabilita": _rapporto(scarti_rel, totale),
        "risoluzione": _rapporto(scarti_res, totale),
        "incertezza": media * (1.0 - media),
        "classi_celle": celle,
        "classi_p": metriche["classi_p"],
        "classi_frequenza": metriche["classi_frequenza"],
    }


def stampa_affidabilita(gruppi: Gruppi, brier: np.ndarray) -> None:
    """Affidabilita' delle teste di H sui giorni insieme e scomposizione del Brier."""
    scomposizione = scomposizione_brier(brier.sum(axis=(0, 2)))
    classi = " ".join(
        f"[{basso:g},{alto:g}{']' if alto == 1.0 else ')'}"
        for basso, alto in itertools.pairwise((0.0, *LIMITI_AFFIDABILITA, 1.0))
    )
    print(
        f"\n== {H}: affidabilita' delle teste, giorni insieme; per classe di p {classi}: p media/"
        "frequenza osservata (celle-giorno); scomposizione BS ~ REL - RES + UNC (classi)"
    )
    for gruppo in GRUPPI_NEVE:
        colonna = gruppi.nomi.index(gruppo)
        for posizione, soglia in enumerate(SOGLIE_MM):
            cella = (posizione, colonna)
            voci = " ".join(
                f"{_numero(media, 5)}/{_numero(frequenza, 5)} ({int(celle)})"
                for media, frequenza, celle in zip(
                    scomposizione["classi_p"][cella],
                    scomposizione["classi_frequenza"][cella],
                    scomposizione["classi_celle"][cella],
                    strict=True,
                )
            )
            print(
                f"{gruppo:<20} {soglia:>4.0f} mm BS {_numero(scomposizione['brier'][cella], 6)} "
                f"REL {_numero(scomposizione['affidabilita'][cella], 6)} "
                f"RES {_numero(scomposizione['risoluzione'][cella], 6)} "
                f"UNC {_numero(scomposizione['incertezza'][cella], 6)} | {voci}"
            )


def _scelte(valori: Sequence[Any], scelte: np.ndarray) -> list[Any]:
    return [valore for valore, scelta in zip(valori, scelte, strict=True) if scelta]


def stampa_griglia(somme: SommeGriglia, gruppi: Gruppi, giorni: int, args) -> None:
    inverno = np.array([istante.month in MESI_INVERNO for istante in somme.emissioni])
    for titolo, scelte in (
        ("anno intero", np.ones(len(somme.starts), dtype=bool)),
        ("inverni (emissione da novembre ad aprile)", inverno),
    ):
        emissioni = _scelte(somme.emissioni, scelte)
        print(
            f"\n######## griglia, {titolo}: {len(emissioni)} finestre emesse alle "
            f"{ORA_EMISSIONE_UTC:02d} UTC"
            + (f", {emissioni[0]:%Y-%m-%d} - {emissioni[-1]:%Y-%m-%d}" if emissioni else "")
        )
        if not emissioni:
            continue
        for indice, nome in enumerate(PREVISIONI):
            stampa_tabella(nome, gruppi, somme.somme[indice, scelte], somme.fuori[indice, scelte])
        for riferimento in (PERSISTENZA, CLIMATOLOGIA):
            stampa_confronto(
                [riferimento, H],
                gruppi,
                [somme.somme[PREVISIONI.index(riferimento), scelte], somme.somme[0, scelte]],
                emissioni,
                args,
            )
        stampa_per_giorno(
            gruppi, [somme.somme[indice, scelte] for indice in range(len(PREVISIONI))], emissioni,
            args,
        )
    if not inverno.any():
        return
    emissioni = _scelte(somme.emissioni, inverno)
    starts = _scelte(somme.starts, inverno)
    print("\n######## neve a 24 h sulla griglia, inverni")
    stampa_neve(H, gruppi, somme.neve[0, inverno], starts, giorni)
    stampa_bss(
        gruppi, [somme.brier[indice, inverno] for indice in range(len(PREVISIONI))], emissioni, args
    )
    stampa_affidabilita(gruppi, somme.brier[0, inverno])


# --------------------------------------------------------------------------- #
# Campi neve Meteotrentino
# --------------------------------------------------------------------------- #


@torch.no_grad()
def estrai_campi_neve(
    modello: Modello,
    starts: Sequence[int],
    righe: np.ndarray,
    colonne: np.ndarray,
    percorso: Path,
    chiave: str,
    ricalcola: bool,
) -> Estratti:
    """Teste e SWE di H e di ERA5 alle celle dei campi (`verifica_neve_campi.uscite_ai_campi`)."""
    config, reader = modello.config, modello.reader
    ingressi = config.windows.input_slots
    t0 = [reader.valid_time(inizio + ingressi - 1) for inizio in starts]
    if percorso.exists() and not ricalcola:
        with np.load(percorso, allow_pickle=False) as salvato:
            if str(salvato["chiave"]) == chiave and salvato["starts"].tolist() == list(starts):
                print(f"campi neve: estrazioni riusate da {percorso}")
                return Estratti(
                    H, list(starts), t0, salvato["teste"], salvato["swe_h"], salvato["swe_era5"]
                )
    dataset = _dataset(modello, starts)
    modello.network.eval()
    uscite = []
    avvio = time.perf_counter()
    for posizione, inizio in enumerate(starts):
        campione = dataset[posizione]
        assert int(campione[KEY_SLOT]) == inizio
        previsione = _previsione_di_h(modello, campione)
        uscite.append(
            uscite_ai_campi(
                previsione, campione, modello.output_layout, modello.stats, righe, colonne
            )
        )
        if posizione == 0 or (posizione + 1) % 20 == 0:
            print(
                f"  campi neve: {posizione + 1}/{len(starts)} finestre, "
                f"{time.perf_counter() - avvio:.0f} s",
                flush=True,
            )
    teste, swe_h, swe_era5 = (np.stack(parte) for parte in zip(*uscite, strict=True))
    percorso.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        percorso,
        chiave=np.array(chiave),
        starts=np.array(list(starts)),
        teste=teste,
        swe_h=swe_h,
        swe_era5=swe_era5,
    )
    print(f"campi neve: estrazioni salvate in {percorso}")
    return Estratti(H, list(starts), t0, teste, swe_h, swe_era5)


def valuta_con_la_regola_di_r(
    estratti: Estratti,
    osservati: np.ndarray,
    date_giorni: np.ndarray,
    quote: np.ndarray,
    maschere: np.ndarray,
    correzione: CorrezioneNeve,
    clima: np.ndarray,
    args,
) -> dict[str, Valutazione]:
    """`valuta` per la SWE di H e per quella di ERA5, ognuna coi propri giorni nevosi (osservata
    o quella SWE >= 1 mm, coppie finite) passati espliciti: la regola con cui R e' stato aperto
    il 23/11/2026. Il default di `valuta` dal 05/12 (giorni comuni a tutte le varianti)
    cambierebbe MAE, bias e coppie della SWE di R; BSS e SEDI non dipendono dai giorni nevosi."""
    return {
        nome: valuta(
            estratti,
            osservati,
            date_giorni,
            quote,
            maschere,
            correzione,
            clima,
            giorni_per_blocco=args.giorni_per_blocco,
            ripetizioni=args.ripetizioni,
            seme=args.seme,
            nevosi=giorni_nevosi_comuni([swe], osservati),
        )
        for nome, swe in ((H, estratti.swe_h), ("ERA5", estratti.swe_era5))
    }


def stampa_campi_neve(
    valutazioni: Mapping[str, Valutazione], gruppi: Sequence[str], fine_clima: date, giorni: int
) -> None:
    """BSS delle teste di H e di ERA5 contro i campi, poi errori della SWE di ciascuna nei propri
    giorni nevosi (`valuta_con_la_regola_di_r`)."""
    valutazione = valutazioni[H]
    indice_clima = valutazione.varianti_p.index(CLIMA)
    metriche = valutazione.brier
    print(
        "\n== H contro i campi neve Meteotrentino: P(SWE osservata 24 h >= soglia), giorno g = le "
        "24 h fino alle 06 UTC del giorno T0 + g; BSS rispetto alla climatologia per campo e mese "
        f"dei rilievi fino al {fine_clima:%d/%m/%Y}; ERA5 0/1 sulle stesse coppie (contato "
        f"si/no); [IC 95%] bootstrap a blocchi; g_ev = date con evento (sotto "
        f"{GIORNI_EVENTO_MINIMI} descrittiva)"
    )
    print(
        f"{'gruppo':<10} {'soglia':>6} {'giorno':>6} {'g_ev':>5} {'coppie':>6} {'eventi':>6} "
        f"{'freq':>7} {'BS_clima':>9}  BSS H | BSS ERA5"
    )
    vuoti = [gruppo for colonna, gruppo in enumerate(gruppi) if not valutazione.coppie[0, colonna]]
    if vuoti:
        print(f"gruppi senza coppie: {', '.join(vuoti)}")
    for colonna, gruppo in enumerate(gruppi):
        if gruppo in vuoti:
            continue
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(1 + giorni):
                cella = (posizione, giorno, colonna)
                clima = (indice_clima, *cella)
                eventi_giorni = int(valutazione.giorni_evento[cella])
                nota = "  descrittiva" if eventi_giorni < GIORNI_EVENTO_MINIMI else ""
                print(
                    f"{gruppo:<10} {soglia:>6.0f} {_etichetta_giorno(giorno, 1 + giorni):>6} "
                    f"{eventi_giorni:>5} {int(valutazione.coppie[giorno, colonna]):>6} "
                    f"{int(metriche['eventi'][clima]):>6} "
                    f"{_numero(metriche['frequenza'][clima], 4):>7} "
                    f"{_numero(valutazione.puntuali['brier'][clima], 5):>9}  "
                    f"{_metrica(valutazione, 'bss', 'H', cella)} | "
                    f"{_metrica(valutazione, 'bss', 'ERA5', cella)}{nota}"
                )
    print(
        "\n== SWE nei giorni con neve osservata o prevista da quella SWE (>= 1 mm, regola "
        "dell'apertura di R), giorni insieme: MAE e bias in mm [IC 95%]; SEDI della SWE attesa "
        "a ogni soglia"
    )
    for colonna, gruppo in enumerate(gruppi):
        if gruppo in vuoti:
            continue
        for nome in ("H", "ERA5"):
            # Coppie, MAE e bias dalla valutazione coi giorni nevosi di questa SWE.
            valutazione = valutazioni[nome]
            coppie = valutazione.puntuali["n_swe"][valutazione.varianti_s.index(nome), 0, colonna]
            sedi = " ".join(
                f"{soglia:g} mm {_metrica(valutazione, 'sedi', nome, (posizione, 0, colonna))}"
                for posizione, soglia in enumerate(SOGLIE_MM)
            )
            print(
                f"{gruppo:<10} {nome:<5} n {int(coppie):>5} "
                f"MAE {_metrica(valutazione, 'mae', nome, (0, colonna), 2)} "
                f"bias {_metrica(valutazione, 'bias_swe', nome, (0, colonna), 2)} | SEDI {sedi}"
            )


def valuta_campi_neve(
    modello: Modello, da: date, a: date, cartella: Path, chiave: str, args
) -> None:
    config, reader = modello.config, modello.reader
    ingressi, uscite = config.windows.input_slots, config.windows.output_slots
    giorni = uscite // SLOT_PER_GIORNO
    starts = [
        inizio
        for inizio in inizi_del_periodo(
            reader.valid_time, usable_mask(config), da, a, ingressi, uscite, ora=ORA_RILIEVO_UTC
        )
        if reader.valid_time(inizio + ingressi - 1).month in MESI_INVERNO
    ][: args.max_windows]
    if not starts:
        print("\ncampi neve: nessuna finestra d'inverno con l'ultimo ingresso alle 06 UTC")
        return
    if tocca_r(reader.valid_time, starts, ingressi + uscite) and not args.apri_r:
        raise SystemExit(f"Finestre dei campi neve dentro R ({INIZIO_R}..{FINE_R}): serve --apri-r")
    correzione = carica_correzione(CARTELLA / "correzione_neve.json")
    campi = list(leggi_campi(CARTELLA).values())
    codici = [campo.codice for campo in campi]
    rilievi = leggi_rilievi(CARTELLA)
    rilievi = rilievi[rilievi["campo"].isin(codici) & rilievi["swe_mm"].notna()]
    quote = np.array([campo.quota_m for campo in campi], dtype=np.float64)
    fasce_campi = indici_fascia(quote, correzione.confini_m)
    gruppi = (TUTTI, *(fascia.nome for fascia in correzione.fasce))
    maschere = np.stack([
        np.ones(len(campi), dtype=bool),
        *(fasce_campi == indice for indice in range(len(correzione.fasce))),
    ])
    righe, colonne = celle_piu_vicine(campi, reader.latitudes, reader.longitudes)
    chiave_campi = hashlib.sha256(
        json.dumps(
            {"griglia": chiave, "codici": codici, "celle": [righe.tolist(), colonne.tolist()]},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    estratti = estrai_campi_neve(
        modello, starts, righe, colonne, cartella / ESTRATTI_CAMPI, chiave_campi, args.ricalcola
    )
    date_giorni = date_dei_giorni(estratti.t0, giorni)
    osservati = osservati_allineati(rilievi, date_giorni, codici)
    fine_clima = da - timedelta(days=1)
    clima = clima_alle_date(
        climatologia(rilievi, codici, fasce_campi, (("1900-01-01", fine_clima.isoformat()),)),
        date_giorni,
    )
    validi = np.isfinite(osservati)
    print(
        f"\n######## campi neve Meteotrentino, inverni: {len(starts)} finestre con l'ultimo "
        f"ingresso alle {ORA_RILIEVO_UTC:02d} UTC, T0 {estratti.t0[0]:%Y-%m-%d} - "
        f"{estratti.t0[-1]:%Y-%m-%d}; rilievi dal {date_giorni.min()} al {date_giorni.max()}, "
        f"coppie finestra-giorno-campo {int(validi.sum())}, campi con rilievi "
        f"{int(validi.any(axis=(0, 1)).sum())} su {len(campi)}"
    )
    valutazioni = valuta_con_la_regola_di_r(
        estratti, osservati, date_giorni, quote, maschere, correzione, clima, args
    )
    stampa_campi_neve(valutazioni, gruppi, fine_clima, giorni)


# --------------------------------------------------------------------------- #
# Ingresso
# --------------------------------------------------------------------------- #


def _sha256_file(percorso: Path) -> str:
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=CONFIG_R)
    parser.add_argument("--fold", type=int, default=FOLD_R)
    parser.add_argument("--da", type=date.fromisoformat, default=INIZIO_R)
    parser.add_argument("--a", type=date.fromisoformat, default=FINE_R)
    parser.add_argument(
        "--apri-r", action="store_true",
        help="la valutazione unica di R (contratto, sezione 6), solo dopo il via dell'autore",
    )
    parser.add_argument(
        "--cartella", type=Path, default=None,
        help="dove salvare somme, estrazioni e registro (default: accanto al checkpoint)",
    )
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ripetizioni", type=int, default=1000)
    parser.add_argument("--giorni-per-blocco", type=int, default=5)
    parser.add_argument("--seme", type=int, default=0)
    parser.add_argument("--ricalcola", action="store_true", help="solo fuori da R")
    args = parser.parse_args()
    if min(args.threads, args.ripetizioni, args.giorni_per_blocco) < 1:
        parser.error("--threads, --ripetizioni e --giorni-per-blocco devono essere positivi")
    if args.a < args.da:
        parser.error("--a viene prima di --da")
    if args.apri_r:
        if args.ricalcola or args.max_windows is not None or args.cartella is not None:
            parser.error("--apri-r non ammette --ricalcola, --max-windows ne' --cartella")
        if (args.da, args.a, args.fold, args.config.resolve()) != (
            INIZIO_R, FINE_R, FOLD_R, CONFIG_R.resolve()
        ):
            parser.error(
                f"--apri-r vuole il periodo {INIZIO_R}..{FINE_R}, il fold {FOLD_R} e "
                f"{CONFIG_R.relative_to(RADICE).as_posix()}"
            )
    torch.set_num_threads(args.threads)

    config = Config.load(args.config, project_root=RADICE)
    soglia_tp = next(
        float(bersaglio.threshold) for bersaglio in config.targets if bersaglio.name == "tp"
    )
    ingressi, uscite = config.windows.input_slots, config.windows.output_slots
    cartella_fold = fold_dir(config, args.fold)
    metadati = json.loads((cartella_fold / "metadata.json").read_text(encoding="utf-8"))
    origine = provenienza(config)
    if args.apri_r:
        if metadati.get("checkpoint_kind") != "best":
            raise SystemExit(f"{cartella_fold}: il checkpoint non e' il migliore sulla validazione")
        if origine["codice"].get("albero_sporco", True):
            raise SystemExit("--apri-r vuole l'albero git pulito: prima un commit")

    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    reader = build_reader(config, input_layout)
    modello = Modello(
        config, args.fold, network, stats, input_layout, output_layout, reader, soglia_tp
    )
    starts = inizi_del_periodo(
        reader.valid_time, usable_mask(config), args.da, args.a, ingressi, uscite
    )[: args.max_windows]
    if not starts:
        raise SystemExit(f"Nessuna finestra emessa alle 00 UTC con le scadenze {args.da}..{args.a}")
    if tocca_r(reader.valid_time, starts, ingressi + uscite) and not args.apri_r:
        raise SystemExit(
            f"Finestre dentro R ({INIZIO_R}..{FINE_R}): R si apre solo con --apri-r, una volta, "
            "dopo il via dell'autore"
        )
    cartella = args.cartella or (
        cartella_fold / ("periodo_r" if args.apri_r else f"prova_{args.da:%Y%m%d}_{args.a:%Y%m%d}")
    )
    clima, confini_clima = climatologia_del_fold(config, args.fold, soglia_tp, cartella_fold)
    identita = {
        "periodo": [args.da.isoformat(), args.a.isoformat()],
        "config": args.config.resolve().relative_to(RADICE).as_posix(),
        "impronta_configurazione": impronta_configurazione(config),
        "fold": args.fold,
        "checkpoint": {
            "epoca": metadati.get("epoch"),
            "val_loss": metadati.get("val_loss"),
            "pesi_sha256": _sha256_file(cartella_fold / WEIGHTS_NAME),
        },
        "finestre": {
            "ora_utc": ORA_EMISSIONE_UTC,
            "numero": len(starts),
            "prima": starts[0],
            "ultima": starts[-1],
        },
        "riferimenti": {
            "versione": VERSIONE_RIFERIMENTI,
            "climatologia_slot": list(confini_clima),
            "climatologia_sha256": impronta_tabelle(clima),
        },
        "bootstrap": {
            "ripetizioni": args.ripetizioni,
            "giorni_per_blocco": args.giorni_per_blocco,
            "seme": args.seme,
        },
    }
    if args.apri_r:
        registra_apertura(cartella, identita, origine)
    chiave = hashlib.sha256(
        json.dumps({k: v for k, v in identita.items() if k != "bootstrap"}, sort_keys=True).encode()
    ).hexdigest()

    statici = reader.static
    gruppi = gruppi_di_valutazione(
        quota_in_metri(statici["z"]),
        statici["lsm"],
        reader.latitudes,
        reader.longitudes,
        center_lat=config.training.spatial_weighting.focus_lat,
        center_lon=config.training.spatial_weighting.focus_lon,
        radius_deg=config.training.spatial_weighting.focus_radius_deg,
    )
    print(
        f"\n{config.paths.models_subdir}, fold {args.fold}: checkpoint dell'epoca "
        f"{metadati.get('epoch')} (validazione {metadati.get('val_loss')}), ingressi ERA5; periodo "
        f"{args.da}..{args.a}{' (R)' if args.apri_r else ' (prova fuori da R)'}"
    )
    print(
        f"climatologia: slot {confini_clima[0]}-{confini_clima[1]} "
        f"({reader.valid_time(confini_clima[0]):%Y-%m-%d} - "
        f"{reader.valid_time(confini_clima[1] - 1):%Y-%m-%d}), {clima.slot} slot, {clima.giorni} "
        "giorni per la neve a 24 h"
    )
    numerosita = gruppi.numerosita()
    print("celle per gruppo: " + ", ".join(f"{nome} {numerosita[nome]}" for nome in gruppi.nomi))

    somme = somme_griglia(
        modello, starts, clima, gruppi, cartella / SOMME_GRIGLIA, chiave, args.ricalcola
    )
    stampa_griglia(somme, gruppi, uscite // SLOT_PER_GIORNO, args)
    valuta_campi_neve(modello, args.da, args.a, cartella, chiave, args)


if __name__ == "__main__":
    with registra_esecuzione("valuta_periodo_r"):
        main()
