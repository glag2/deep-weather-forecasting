"""Valuta uno o piu' checkpoint per fascia di quota e nel dominio delle Dolomiti.

Esegue la rete su ogni finestra dello split sul dominio intero (non sottocampiona come
`evaluate_model.py`) e accumula errori per regione, fascia e scadenza. Con piu' config
la prima e' il riferimento: le altre si confrontano in modo appaiato, con intervalli al
95% jackknife-t a blocchi di giorni sulle stesse finestre
(`dwf.valutazione_quota.intervallo_variazione_relativa`). Le somme per finestra si
salvano accanto al checkpoint e si riusano finche' non cambiano finestre, gruppi, pesi,
config, statistiche, raccordo INCA, store letti, versione delle metriche e, con
`--ingressi-ifs`, correzione e store IFS. Con `--ingressi-ifs` ogni modello riceve le analisi IFS
come in esercizio (`dwf.data.ingressi_ifs.ingressi_ifs_del_modello`): corrette con lo scarto
medio, o grezze con la correzione mensile accanto e la provenienza 1 se la sua config ha
`features.correzione_ifs_canali`; con ERA5 questi ultimi hanno provenienza 0 e correzioni nulle,
come in addestramento. La griglia globale, nei modelli che la hanno, riceve con `--ingressi-ifs` le
analisi IFS a 2 gradi (`Config.ifs_globale_path`, nell'identita' della cache) e l'ERA5 globale
senza. Con meno di due blocchi di giorni distinti gli intervalli non sono
stimabili (NaN); con meno di `BLOCCHI_DECISIVI` si stampano ma sono solo indicativi. Una soglia
delle teste con meno di `GIORNI_EVENTO_MINIMI` date con evento e' descrittiva.

Uso:
    python scripts/valuta_per_quota.py --config configs/h_9_gated_attention.yaml \
        --config configs/h_feat_1_sole.yaml --fold 94 --split val
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from dwf.config import Config
from dwf.data.dataset import (
    KEY_SLOT,
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    sample_starts,
    split_baselines,
)
from dwf.data.ingressi_ifs import (
    campi_quota_della_config,
    correzione_ifs_per_variabili,
    ingressi_ifs_del_modello,
    store_ifs_per_variabili,
)
from dwf.data.topography import quota_in_metri
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.neve24 import (
    SLOT_PER_GIORNO,
    SOGLIE_MM,
    conteggi_da_eventi,
    conteggi_per_gruppo,
    metriche_da_conteggi,
    somme_24h,
)
from dwf.persistence import WEIGHTS_NAME, PersistenceError
from dwf.provenienza import impronta_configurazione
from dwf.registro import registra_esecuzione
from dwf.tables import NORM_STATS
from dwf.train import TrainingError, _store_identity, fold_dir, load_checkpoint
from dwf.valutazione_quota import (
    BLOCCHI_MINIMI,
    METRICHE,
    QUANTITA,
    Gruppi,
    blocchi_di_giorni,
    bootstrap_a_blocchi,
    gruppi_di_valutazione,
    intervallo_variazione_relativa,
    metriche_da_somme,
    somme_per_gruppo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRUPPI_PER_SCADENZA = ("dolomiti/tutte", "dolomiti/>1700")
METRICHE_PER_SCADENZA = ("t2m_mae_c", "sf_fraction_mae")
DECODIFICHE_NEVE = ("attesa", "p>=0.5", "persistenza", "teste")
# Con ingressi IFS la neve caduta resta quella di ERA5, che in esercizio non c'e'.
PERSISTENZA_ERA5 = "persistenza ERA5 (riferimento, non disponibile in esercizio)"
GRUPPI_NEVE = (
    "dominio/tutte",
    "dominio/>1700",
    "dolomiti/tutte",
    "dolomiti/700-1200",
    "dolomiti/1200-1700",
    "dolomiti/>1700",
)
# Classi di p per l'affidabilita' delle teste per soglia, fitte in basso dove cadono quasi
# tutte le previsioni di eventi rari (frequenza ~0,003 a 10 mm, ~0,0002 a 20 mm).
LIMITI_AFFIDABILITA = (0.05, 0.2, 0.5, 0.8)
# Versione del calcolo delle somme in cache: da aumentare quando cambia, le cache vecchie si
# ricalcolano.
VERSIONE_METRICHE = 1
# Sotto questi gli intervalli si stampano ma sono indicativi, non decisivi (R14): con pochi blocchi
# il jackknife-t delle variazioni regge solo se gli scarti di blocco sono quasi normali.
BLOCCHI_DECISIVI = 10
# Sotto tante date con evento una soglia delle teste e' descrittiva (contratto di prodotto).
GIORNI_EVENTO_MINIMI = 15
# Un checkpoint che un addestramento in corso sta pubblicando puo' non leggersi per un istante:
# si rilegge dopo 1, 2 e 4 s.
TENTATIVI_CHECKPOINT = 4
PAUSA_CHECKPOINT_S = 1.0


class Risultato(NamedTuple):
    """Somme per finestra di un modello, nell'ordine di `starts`."""

    nome: str
    starts: list[int]
    istanti: list
    gruppi: Gruppi
    somme: np.ndarray
    neve: np.ndarray
    # Celle con tcc grezza fuori da [0, 1]: (finestra, scadenza, gruppo).
    tcc_fuori: np.ndarray
    # `somme_brier_soglie` per finestra; None senza teste per soglia.
    brier: np.ndarray | None
    giorni: int


def somma_per_gruppo(campo: np.ndarray, maschere: np.ndarray) -> np.ndarray:
    """Somma di un campo (n, lat, lon) su ogni maschera (gruppo, lat, lon): (n, gruppo)."""
    piatte = maschere.reshape(maschere.shape[0], -1).astype(np.float64).T
    return np.asarray(campo, dtype=np.float64).reshape(len(campo), -1) @ piatte


def neve_della_finestra(
    previsione: torch.Tensor,
    campione: dict[str, torch.Tensor],
    layout: OutputLayout,
    stats,
    neve_passata_m: np.ndarray,
    maschere: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Contingenze della neve fresca a 24 h (decodifica, soglia, gruppo, 4) di una finestra.

    Verita': `tp` x frazione di neve ERA5 (cioe' `sf`). Previsione "attesa": probabilita' x
    quantita' condizionata x frazione, come `dwf.predict`; "p>=0.5": quantita' x frazione dove
    la probabilita' di precipitazione e' almeno 0,5; "persistenza": la neve delle ultime 24 h
    dell'ingresso ripetuta per ogni giorno; "teste": probabilita' della testa per soglia
    >= 0,5. Con le teste restituisce anche le somme di `somme_brier_soglie`, altrimenti None.
    """
    quantita_vera = np.maximum(stats.denormalize("tp", campione["target_tp_amount"].numpy()), 0.0)
    vera_mm = 1000.0 * quantita_vera * campione["target_sf_fraction"].numpy()
    probabilita = torch.sigmoid(layout.select(previsione, "tp", "occurrence_logit"))[0].numpy()
    quantita = np.maximum(
        stats.denormalize("tp", layout.select(previsione, "tp", "amount")[0].numpy()), 0.0
    )
    frazione = torch.sigmoid(layout.select(previsione, "sf", "fraction_logit"))[0].numpy()
    condizionata_mm = 1000.0 * quantita * frazione
    osservati = somme_24h(vera_mm)
    persistenza = np.broadcast_to(1000.0 * neve_passata_m.sum(axis=0), osservati.shape)
    previsti = (
        somme_24h(condizionata_mm * probabilita),
        somme_24h(np.where(probabilita >= 0.5, condizionata_mm, 0.0)),
        persistenza,
    )
    conteggi = [conteggi_per_gruppo(p, osservati, maschere) for p in previsti]
    teste = _probabilita_teste(previsione, layout, osservati.shape[0])
    if teste is None:
        return np.stack(conteggi), None
    conteggi.append(conteggi_da_eventi(teste >= 0.5, osservati, maschere))
    return np.stack(conteggi), somme_brier_soglie(teste, osservati, maschere)


def _probabilita_teste(
    previsione: torch.Tensor, layout: OutputLayout, giorni: int
) -> np.ndarray | None:
    """Probabilita' delle teste per soglia (soglia, giorno, lat, lon); None senza teste.

    Le teste valgono alla scadenza che chiude le 24 h (slot 3, 7, ...), cioe' gli stessi
    giorni di `somme_24h`.
    """
    componenti = layout.threshold_components("sf") if "sf" in layout.variables else ()
    if len(componenti) != len(SOGLIE_MM):
        return None
    fine_giorno = [SLOT_PER_GIORNO * (giorno + 1) - 1 for giorno in range(giorni)]
    return np.stack([
        torch.sigmoid(layout.select(previsione, "sf", componente))[0].numpy()[fine_giorno]
        for componente in componenti
    ])


def somme_brier_soglie(
    probabilita: np.ndarray, osservati_mm: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """Somme per Brier e affidabilita' delle teste: (soglia, giorno, gruppo, quantita').

    `probabilita` (soglia, giorno, lat, lon) viene dalle teste, `osservati_mm` (giorno, lat,
    lon) da `somme_24h`; le celle senza osservazione finita restano fuori. Quantita': somma di
    (p - o)^2, celle, eventi osservati, poi per ogni classe di `LIMITI_AFFIDABILITA` celle,
    somma di p ed eventi.
    """
    validi = np.isfinite(osservati_mm)
    tabelle = []
    for posizione, soglia in enumerate(SOGLIE_MM):
        previste = np.where(validi, probabilita[posizione], 0.0)
        eventi = (osservati_mm >= soglia) & validi
        classi = np.digitize(previste, LIMITI_AFFIDABILITA)
        campi = [(previste - eventi) ** 2, validi, eventi]
        for classe in range(len(LIMITI_AFFIDABILITA) + 1):
            dentro = validi & (classi == classe)
            campi.extend([dentro, previste * dentro, eventi & dentro])
        tabelle.append(np.stack([somma_per_gruppo(campo, maschere) for campo in campi], axis=-1))
    return np.stack(tabelle)


def _rapporto(numeratore: np.ndarray, denominatore: np.ndarray) -> np.ndarray:
    """Rapporto elemento per elemento, NaN dove il denominatore non e' positivo."""
    return np.divide(
        numeratore,
        denominatore,
        out=np.full(np.shape(denominatore), np.nan),
        where=np.asarray(denominatore) > 0,
    )


def metriche_brier(somme: np.ndarray) -> dict[str, np.ndarray]:
    """Brier, skill e affidabilita' da `somme_brier_soglie` gia' sommate sulle finestre.

    La skill e' rispetto alla frequenza osservata f della soglia nelle stesse celle e giorni
    (climatologia campionaria), il cui Brier vale f (1 - f): BSS = 1 - BS / (f (1 - f)).
    """
    celle = somme[..., 1]
    brier = _rapporto(somme[..., 0], celle)
    frequenza = _rapporto(somme[..., 2], celle)
    brier_clima = frequenza * (1.0 - frequenza)
    classi = somme[..., 3:].reshape(*somme.shape[:-1], -1, 3)
    return {
        "brier": brier,
        "eventi": somme[..., 2],
        "frequenza": frequenza,
        "brier_clima": brier_clima,
        "skill": 1.0 - _rapporto(brier, brier_clima),
        "classi_celle": classi[..., 0],
        "classi_p": _rapporto(classi[..., 1], classi[..., 0]),
        "classi_frequenza": _rapporto(classi[..., 2], classi[..., 0]),
    }


def campi_della_finestra(
    previsione: torch.Tensor,
    campione: dict[str, torch.Tensor],
    layout: OutputLayout,
    stats,
) -> dict[str, np.ndarray]:
    """Errori fisici e conteggi (scadenza, lat, lon) di una finestra, come in validazione."""

    def fisico(variabile: str) -> tuple[np.ndarray, np.ndarray]:
        media, scala = float(stats.mean[variabile]), float(stats.std[variabile])
        previsto = layout.select(previsione, variabile, "mean")[0].numpy() * scala + media
        vero = campione[f"target_{variabile}"].numpy() * scala + media
        return previsto, vero

    t2m_previsto, t2m_vero = fisico("t2m")
    forma = t2m_previsto.shape
    uno = np.ones(forma)
    campi: dict[str, np.ndarray] = {
        "t2m_abs": np.abs(t2m_previsto - t2m_vero),
        "t2m_err": t2m_previsto - t2m_vero,
        "t2m_n": uno,
        "campo_n": uno,
    }

    tcc_previsto, tcc_vero = fisico("tcc")
    # Limitata a [0, 1] come in esercizio (`dwf.predict`); la quota fuori dai limiti si conta
    # sui valori grezzi e si somma a parte, perche' non e' fra le `QUANTITA`.
    campi["tcc_abs_pp"] = 100.0 * np.abs(np.clip(tcc_previsto, 0.0, 1.0) - tcc_vero)
    campi["tcc_fuori"] = ((tcc_previsto < 0.0) | (tcc_previsto > 1.0)).astype(np.float64)
    u_previsto, u_vero = fisico("u10")
    v_previsto, v_vero = fisico("v10")
    campi["wind_abs"] = np.abs(np.hypot(u_previsto, v_previsto) - np.hypot(u_vero, v_vero))

    occorrenza = campione["target_tp_occurrence"].numpy()
    # Come in `precipitation_validation_totals`: l'occorrenza ha una maschera solo se presente.
    maschera_tp = campione.get("mask_tp_occurrence")
    valido_tp = (
        np.ones(forma, dtype=bool)
        if maschera_tp is None
        else np.broadcast_to(maschera_tp.numpy() > 0, forma)
    )
    probabilita = torch.sigmoid(layout.select(previsione, "tp", "occurrence_logit"))[0].numpy()
    campi["tp_brier"] = np.where(valido_tp, (probabilita - occorrenza) ** 2, 0.0)
    campi["tp_n"] = valido_tp.astype(np.float64)

    bagnato = (
        valido_tp
        & (occorrenza > 0.5)
        & np.broadcast_to(campione["mask_tp_amount"].numpy() > 0, forma)
    )
    quantita = layout.select(previsione, "tp", "amount")[0].numpy()
    previsti_mm = 1000.0 * np.maximum(stats.denormalize("tp", quantita), 0.0)
    osservati_mm = 1000.0 * np.maximum(
        stats.denormalize("tp", campione["target_tp_amount"].numpy()), 0.0
    )
    campi["tp_wet_abs_mm"] = np.where(bagnato, np.abs(previsti_mm - osservati_mm), 0.0)
    campi["tp_wet_n"] = bagnato.astype(np.float64)

    valido_sf = np.broadcast_to(campione["mask_sf_fraction"].numpy() > 0, forma)
    frazione = torch.sigmoid(layout.select(previsione, "sf", "fraction_logit"))[0].numpy()
    errore_sf = frazione - campione["target_sf_fraction"].numpy()
    campi["sf_abs"] = np.where(valido_sf, np.abs(errore_sf), 0.0)
    campi["sf_err"] = np.where(valido_sf, errore_sf, 0.0)
    campi["sf_n"] = valido_sf.astype(np.float64)
    return campi


def _impronta_file(percorso: Path) -> str:
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def _impronta_se_esiste(percorso: Path | None) -> str | None:
    return _impronta_file(percorso) if percorso is not None and percorso.is_file() else None


def dipendenze_numeriche(config: Config, fold: int) -> dict[str, object]:
    """Cio' che entra nei numeri oltre a pesi e config: statistiche di normalizzazione del fold,
    raccordo INCA v2 -> v1 se usato e identita' di ogni store che `build_reader` apre con la
    config (`dwf.train._store_identity`: nomi, dimensioni e metadati dei file, non i dati)."""
    funzioni = config.features
    store = {"dinamico": config.zarr_path, "statico": config.static_path}
    for attivo, nome, percorso in (
        (funzioni.include_imerg, "imerg", config.imerg_path),
        (funzioni.include_nuvole_satellite, "nuvole", config.nuvole_path),
        (funzioni.include_neve_satellite, "neve", config.neve_path),
        (funzioni.include_stazioni, "stazioni", config.stazioni_path),
        (funzioni.include_stazioni_puntuali, "stazioni_punti", config.stazioni_punti_path),
        (funzioni.include_inca, "inca", config.inca_path),
        (funzioni.include_inca, "inca_v2", config.inca_v2_path),
        (funzioni.include_era5_globale, "era5_globale", config.era5_globale_path),
    ):
        if attivo and percorso is not None:
            store[nome] = percorso
    raccordo = config.inca_raccordo_path if funzioni.include_inca else None
    return {
        "statistiche": _impronta_se_esiste(NORM_STATS.path(fold_dir(config, fold))),
        "raccordo_inca": _impronta_se_esiste(raccordo),
        "store": {nome: _store_identity(percorso) for nome, percorso in store.items()},
    }


def chiave_cache(config: Config, fold: int, ingressi_ifs: bool) -> str:
    """Impronta di cio' che decide le somme salvate, oltre a finestre e gruppi.

    Versione delle metriche, pesi, config e `dipendenze_numeriche`; con ingressi IFS anche il
    file di correzione e un'identita' economica dello store IFS: byte e mtime dei metadati
    consolidati e del manifest accanto, che cambiano quando lo store si ricostruisce, si allunga
    o riceve nuovi istanti. Il file di correzione e' quello che il modello riceve: lo scarto medio
    o, con `features.correzione_ifs_canali`, la correzione mensile accanto agli ingressi grezzi.
    """
    parti: dict[str, object] = {
        "versione_metriche": VERSIONE_METRICHE,
        "pesi": _impronta_file(fold_dir(config, fold) / WEIGHTS_NAME),
        "config": impronta_configurazione(config),
        **dipendenze_numeriche(config, fold),
    }
    if ingressi_ifs:
        # Quelli che `LettoreIngressiIfs` legge: i `_quota` accanto con campi in quota in ingresso.
        campi_quota = campi_quota_della_config(config)
        if config.features.correzione_ifs_canali:
            parti["correzione_ifs_mensile"] = _impronta_file(config.correzione_ifs_mensile_path)
        else:
            correzione = correzione_ifs_per_variabili(config.ifs_correction_path, campi_quota)
            parti["correzione_ifs"] = None if correzione is None else _impronta_file(correzione)
        store = store_ifs_per_variabili(config.ifs_store_path, campi_quota)
        parti["store_ifs"] = [
            [percorso.name, _impronta_file(percorso), percorso.stat().st_mtime_ns]
            for percorso in (store / ".zmetadata", store.with_name(f"{store.stem}_manifest.json"))
            if percorso.exists()
        ]
        if config.features.include_era5_globale:
            # Le scritture per slot non toccano i metadati: l'identita' guarda i blocchi.
            parti["store_ifs_globale"] = _store_identity(config.ifs_globale_path)
    return hashlib.sha256(json.dumps(parti, sort_keys=True).encode("utf-8")).hexdigest()


def ritenta_se_in_scrittura[**P, R](leggi: Callable[P, R]) -> Callable[P, R]:
    """`leggi` ripetuta se il checkpoint non si legge (`PersistenceError`, anche come causa del
    `TrainingError` di `load_checkpoint`): un addestramento potrebbe starlo salvando. Gli altri
    errori passano subito, quello dell'ultimo tentativo com'e'."""

    @functools.wraps(leggi)
    def con_ritentativi(*args: P.args, **kwargs: P.kwargs) -> R:
        for tentativo in range(TENTATIVI_CHECKPOINT - 1):
            try:
                return leggi(*args, **kwargs)
            except (PersistenceError, TrainingError) as errore:
                catena = (errore, errore.__cause__)
                if not any(isinstance(anello, PersistenceError) for anello in catena):
                    raise
                pausa = PAUSA_CHECKPOINT_S * 2**tentativo
                print(f"checkpoint non leggibile ({errore}): riprovo fra {pausa:g} s", flush=True)
                time.sleep(pausa)
        return leggi(*args, **kwargs)

    return con_ritentativi


@torch.no_grad()
def valuta_config(
    percorso: Path,
    fold: int,
    split: str,
    max_windows: int | None,
    ricalcola: bool,
    ingressi_ifs: bool = False,
) -> Risultato:
    config = Config.load(percorso, project_root=PROJECT_ROOT)
    nome = config.paths.models_subdir
    network, stats, input_layout, output_layout = ritenta_se_in_scrittura(load_checkpoint)(
        config, fold
    )
    reader = build_reader(config, input_layout)
    starts = sample_starts(config, fold, split)[:max_windows]
    correzione_mensile = None
    if ingressi_ifs:
        escluse = set(config.features.exclude_input_variables)
        reader, correzione_mensile = ingressi_ifs_del_modello(
            config,
            reader,
            [nome_var for nome_var in input_layout.dynamic_variables if nome_var not in escluse],
            correzione=config.ifs_correction_path,
        )
        starts = reader.inizi_coperti(starts)
        nome = f"{nome}[ifs]"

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
    istanti = [reader.valid_time(inizio + config.windows.input_slots) for inizio in starts]
    giorni = config.windows.output_slots // SLOT_PER_GIORNO

    archivio = fold_dir(config, fold) / (
        f"valutazione_quota_{split}{'_ifs' if ingressi_ifs else ''}.npz"
    )
    # La cache vale solo per cio' con cui e' stata calcolata: una nuova corsa nella stessa
    # cartella sovrascrive i pesi, una nuova correzione IFS cambia gli ingressi.
    impronta = chiave_cache(config, fold, ingressi_ifs)
    if archivio.exists() and not ricalcola:
        salvato = np.load(archivio, allow_pickle=False)
        if (
            "impronta" in salvato.files
            and str(salvato["impronta"]) == impronta
            and salvato["starts"].tolist() == starts
            and tuple(salvato["gruppi"].tolist()) == gruppi.nomi
        ):
            print(f"{nome}: somme riusate da {archivio}")
            brier = salvato["brier_soglie"] if "brier_soglie" in salvato.files else None
            return Risultato(
                nome, starts, istanti, gruppi, salvato["somme"], salvato["neve24"],
                salvato["tcc_fuori"], brier, giorni,
            )

    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        starts,
        reader,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
        correzione_ifs=correzione_mensile,
        ingressi_ifs=ingressi_ifs,
    )
    network.eval()
    somme = []
    fuori = []
    neve = []
    brier = []
    inizio_tempo = time.perf_counter()
    for posizione in range(len(starts)):
        campione = dataset[posizione]
        assert int(campione[KEY_SLOT]) == starts[posizione]
        _, riferimenti = split_baselines(campione)
        previsione = output_layout.apply_anchor(
            uscita_grossa(chiama_rete(network, campione, aggiungi_lotto=True)),
            {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
        )
        campi = campi_della_finestra(previsione, campione, output_layout, stats)
        somme.append(somme_per_gruppo(campi, gruppi.maschere))
        fuori.append(somma_per_gruppo(campi["tcc_fuori"], gruppi.maschere))
        ultimo_ingresso = starts[posizione] + config.windows.input_slots
        neve_passata = reader.read_window(ultimo_ingresso - SLOT_PER_GIORNO, SLOT_PER_GIORNO)
        contingenze, somme_brier = neve_della_finestra(
            previsione, campione, output_layout, stats, neve_passata["sf"], gruppi.maschere
        )
        neve.append(contingenze)
        brier.append(somme_brier)
        if posizione == 0 or (posizione + 1) % 20 == 0:
            trascorso = time.perf_counter() - inizio_tempo
            print(
                f"  {nome}: {posizione + 1}/{len(starts)} finestre, {trascorso:.0f} s",
                flush=True,
            )
    somme_array = np.stack(somme)
    fuori_array = np.stack(fuori)
    neve_array = np.stack(neve)
    brier_array = None if brier[0] is None else np.stack(brier)
    np.savez_compressed(
        archivio,
        starts=np.array(starts),
        gruppi=np.array(gruppi.nomi),
        somme=somme_array,
        neve24=neve_array,
        tcc_fuori=fuori_array,
        impronta=np.array(impronta),
        **({} if brier_array is None else {"brier_soglie": brier_array}),
    )
    print(f"{nome}: somme salvate in {archivio}")
    return Risultato(
        nome, starts, istanti, gruppi, somme_array, neve_array, fuori_array, brier_array, giorni
    )


def stampa_tabella(nome: str, gruppi: Gruppi, somme: np.ndarray, tcc_fuori: np.ndarray) -> None:
    metriche = metriche_da_somme(somme.sum(axis=(0, 1)))
    # Il MAE di tcc usa la copertura limitata a [0, 1]; la quota fuori e' sui valori grezzi.
    fuori = 100.0 * _rapporto(
        tcc_fuori.sum(axis=(0, 1)), somme[..., QUANTITA.index("campo_n")].sum(axis=(0, 1))
    )
    numerosita = gruppi.numerosita()
    print(f"\n== {nome}: tutte le scadenze")
    intestazione = f"{'gruppo':<20} {'celle':>6} " + " ".join(f"{m:>17}" for m in METRICHE)
    print(f"{intestazione} {'tcc_fuori_grezza_%':>18}")
    for posizione, gruppo in enumerate(gruppi.nomi):
        valori = " ".join(f"{metriche[m][posizione]:>17.4f}" for m in METRICHE)
        print(f"{gruppo:<20} {numerosita[gruppo]:>6} {valori} {fuori[posizione]:>18.2f}")

    per_scadenza = metriche_da_somme(somme.sum(axis=0))
    for gruppo in GRUPPI_PER_SCADENZA:
        colonna = gruppi.nomi.index(gruppo)
        for metrica in METRICHE_PER_SCADENZA:
            serie = " ".join(f"{v:.4f}" for v in per_scadenza[metrica][:, colonna])
            print(f"  {gruppo} {metrica} per scadenza: {serie}")


def stampa_neve(
    nome: str,
    gruppi: Gruppi,
    neve: np.ndarray,
    starts: list[int],
    giorni: int,
    ingressi_ifs: bool = False,
) -> None:
    """Neve fresca a 24 h su ogni giorno intero delle finestre, ERA5 come verita'."""
    totali = neve.sum(axis=0)
    decodifiche = list(DECODIFICHE_NEVE[: totali.shape[0]])
    if ingressi_ifs:
        decodifiche[DECODIFICHE_NEVE.index("persistenza")] = PERSISTENZA_ERA5
    larghezza = max(12, *(len(decodifica) for decodifica in decodifiche))
    print(
        f"\n== {nome}: neve fresca 24 h (SWE, {len(starts)} finestre x {giorni} giorni, "
        "celle-giorno)"
    )
    print(
        f"{'gruppo':<20} {'soglia':>6} {'decodifica':>{larghezza}} {'eventi':>8} {'POD':>6} "
        f"{'FAR':>6} {'bias':>6} {'SEDI':>6}"
    )
    for gruppo in GRUPPI_NEVE:
        colonna = gruppi.nomi.index(gruppo)
        for posizione, soglia in enumerate(SOGLIE_MM):
            for indice, decodifica in enumerate(decodifiche):
                tabella = totali[indice, posizione, colonna]
                metriche = metriche_da_conteggi(tabella)
                # Senza eventi previsti il FAR non e' definito.
                falsi = float(_rapporto(tabella[1], tabella[0] + tabella[1]))
                testo_falsi = f"{falsi:.3f}" if np.isfinite(falsi) else "-"
                print(
                    f"{gruppo:<20} {soglia:>6.0f} {decodifica:>{larghezza}} "
                    f"{int(tabella[0] + tabella[2]):>8} {metriche['tasso_successi']:>6.3f} "
                    f"{testo_falsi:>6} {metriche['bias_frequenza']:>6.2f} {metriche['sedi']:>6.3f}"
                )


def date_di_evento(eventi: np.ndarray, istanti: Sequence[datetime]) -> np.ndarray:
    """Date distinte con almeno una cella oltre soglia: (soglia, giorno, gruppo).

    `eventi` (finestra, soglia, giorno, gruppo); `istanti` la prima scadenza di ogni finestra. Il
    giorno g sono le 24 h fino a +24 g h dall'ultimo ingresso e conta la data della loro fine:
    finestre a 6 ore l'una dall'altra hanno giorni sovrapposti, una data vale una volta.
    """
    passo = timedelta(hours=24 // SLOT_PER_GIORNO)
    fine = np.array(
        [
            [
                np.datetime64((istante + passo * (SLOT_PER_GIORNO * giorno - 1)).date(), "D")
                for giorno in range(1, eventi.shape[2] + 1)
            ]
            for istante in istanti
        ],
        dtype="datetime64[D]",
    ).reshape(len(istanti), eventi.shape[2])
    risultato = np.zeros(eventi.shape[1:], dtype=np.int64)
    for soglia, giorno, gruppo in np.ndindex(*eventi.shape[1:]):
        risultato[soglia, giorno, gruppo] = np.unique(
            fine[eventi[:, soglia, giorno, gruppo], giorno]
        ).size
    return risultato


def stampa_brier_soglie(
    nome: str, gruppi: Gruppi, brier: np.ndarray, istanti: Sequence[datetime]
) -> None:
    """Teste per soglia: Brier, skill e affidabilita' per gruppo, soglia e giorno di scadenza, con
    le date con evento (`date_di_evento`)."""
    metriche = metriche_brier(brier.sum(axis=0))
    giorni_evento = date_di_evento(brier[..., 2] > 0, istanti)
    classi = " ".join(
        f"[{basso:g},{alto:g}{']' if alto == 1.0 else ')'}"
        for basso, alto in itertools.pairwise((0.0, *LIMITI_AFFIDABILITA, 1.0))
    )
    print(
        f"\n== {nome}: teste per soglia, P(neve fresca 24 h >= soglia), {brier.shape[0]} "
        "finestre; giorno g = le 24 h fino a +24g h"
    )
    print(
        "   BSS = 1 - BS/BS_clima; climatologia = frequenza osservata della soglia nello stesso "
        "gruppo e giorno sulle finestre valutate (campionaria, non quella di addestramento)"
    )
    print(
        f"   g_ev = date con evento (fine delle 24 h): sotto {GIORNI_EVENTO_MINIMI} la soglia e' "
        "descrittiva"
    )
    print(f"   affidabilita' per classe di p {classi}: p media/frequenza osservata (celle-giorno)")
    print(
        f"{'gruppo':<20} {'soglia':>6} {'giorno':>6} {'g_ev':>5} {'eventi':>8} {'freq_oss':>9} "
        f"{'BS':>9} {'BS_clima':>9} {'BSS':>7}  affidabilita'"
    )
    for gruppo in GRUPPI_NEVE:
        colonna = gruppi.nomi.index(gruppo)
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(brier.shape[2]):
                cella = (posizione, giorno, colonna)
                affidabilita = " ".join(
                    f"{media:.5f}/{frequenza:.5f} ({int(celle)})"
                    for media, frequenza, celle in zip(
                        metriche["classi_p"][cella],
                        metriche["classi_frequenza"][cella],
                        metriche["classi_celle"][cella],
                        strict=True,
                    )
                )
                eventi_giorni = int(giorni_evento[cella])
                nota = "  descrittiva" if eventi_giorni < GIORNI_EVENTO_MINIMI else ""
                print(
                    f"{gruppo:<20} {soglia:>6.0f} {giorno + 1:>6} {eventi_giorni:>5} "
                    f"{int(metriche['eventi'][cella]):>8} {metriche['frequenza'][cella]:>9.6f} "
                    f"{metriche['brier'][cella]:>9.6f} {metriche['brier_clima'][cella]:>9.6f} "
                    f"{metriche['skill'][cella]:>7.3f}  {affidabilita}{nota}"
                )


def stampa_confronto(
    nomi: list[str], gruppi: Gruppi, somme: list[np.ndarray], istanti: list, args
) -> None:
    blocchi = blocchi_di_giorni(istanti, args.giorni_per_blocco)
    aggregate = [s.sum(axis=1) for s in somme]
    puntuali = [metriche_da_somme(s.sum(axis=(0, 1))) for s in somme]
    print(
        f"\nconfronto appaiato contro {nomi[0]}: {len(istanti)} finestre in "
        f"{np.unique(blocchi).size} blocchi da {args.giorni_per_blocco} giorni"
        f"{nota_sui_blocchi(np.unique(blocchi).size)}; variazione % [IC 95% jackknife-t a "
        "blocchi] (bias: differenza assoluta)"
    )
    for indice in range(1, len(nomi)):
        print(f"\n-- {nomi[indice]} contro {nomi[0]}")
        for posizione, gruppo in enumerate(gruppi.nomi):
            parti = []
            for metrica, quantita in METRICHE.items():
                candidata = puntuali[indice][metrica][posizione]
                riferimento = puntuali[0][metrica][posizione]
                if metrica.endswith("bias_c") or metrica.endswith("_bias"):
                    parti.append(f"{metrica} {candidata - riferimento:+.4f}")
                    continue
                colonne = [QUANTITA.index(nome) for nome in quantita]
                basso, alto = intervallo_variazione_relativa(
                    aggregate[indice][:, posizione, colonne],
                    aggregate[0][:, posizione, colonne],
                    blocchi,
                )
                parti.append(
                    f"{metrica} {100 * (candidata / riferimento - 1):+.2f}% "
                    f"[{100 * basso:+.2f}, {100 * alto:+.2f}]"
                )
            print(f"{gruppo:<20} " + " | ".join(parti))


def ricampiona_a_blocchi(
    somme_per_finestra: list[np.ndarray], blocchi: np.ndarray, *, ripetizioni: int, seme: int
) -> list[np.ndarray]:
    """Somme ricampionate (ripetizione, ...) con le stesse estrazioni di `bootstrap_a_blocchi`.

    Quel bootstrap restituisce solo le metriche di `METRICHE`: qui servono le somme delle
    teste per soglia, con gli stessi blocchi, ripetizioni e seme. Con meno di `BLOCCHI_MINIMI`
    blocchi distinti le somme ricampionate sono NaN: l'intervallo non e' stimabile.
    """
    etichette, inverso = np.unique(blocchi, return_inverse=True)
    if etichette.size < BLOCCHI_MINIMI:
        return [np.full((ripetizioni, *somme.shape[1:]), np.nan) for somme in somme_per_finestra]
    generatore = np.random.default_rng(seme)
    estratti = generatore.integers(0, etichette.size, size=(ripetizioni, etichette.size))
    pesi = np.stack([np.bincount(riga, minlength=etichette.size) for riga in estratti])
    ricampionate = []
    for somme in somme_per_finestra:
        per_blocco = np.zeros((etichette.size, *somme.shape[1:]))
        np.add.at(per_blocco, inverso, somme)
        ricampionate.append(np.einsum("rb,b...->r...", pesi.astype(np.float64), per_blocco))
    return ricampionate


def bootstrap_stimabile(
    somme_per_finestra: list[np.ndarray], blocchi: np.ndarray, *, ripetizioni: int, seme: int
) -> list[dict[str, np.ndarray]]:
    """`bootstrap_a_blocchi` con le metriche ricampionate NaN, cioe' intervallo non stimabile,
    quando i blocchi distinti sono meno di `BLOCCHI_MINIMI`."""
    ricampionate = bootstrap_a_blocchi(
        somme_per_finestra, blocchi, ripetizioni=ripetizioni, seme=seme
    )
    if np.unique(blocchi).size >= BLOCCHI_MINIMI:
        return ricampionate
    return [
        {nome: np.full_like(valori, np.nan) for nome, valori in metriche.items()}
        for metriche in ricampionate
    ]


def nota_sui_blocchi(numero_blocchi: int) -> str:
    """Avviso accanto al numero dei blocchi: intervalli non stimabili sotto `BLOCCHI_MINIMI`,
    indicativi e non decisivi sotto `BLOCCHI_DECISIVI`, nessuno da li' in su."""
    if numero_blocchi < BLOCCHI_MINIMI:
        return " (intervalli non stimabili)"
    if numero_blocchi < BLOCCHI_DECISIVI:
        return f" (meno di {BLOCCHI_DECISIVI} blocchi: intervalli indicativi, non decisivi)"
    return ""


def stampa_confronto_brier(
    nomi: list[str], gruppi: Gruppi, brier: list[np.ndarray], istanti: list, args
) -> None:
    """Variazione % appaiata del Brier delle teste per soglia, per gruppo, soglia e giorno, con le
    date con evento della verita', la stessa per tutti."""
    blocchi = blocchi_di_giorni(istanti, args.giorni_per_blocco)
    puntuali = [metriche_brier(somme.sum(axis=0))["brier"] for somme in brier]
    giorni_evento = date_di_evento(brier[0][..., 2] > 0, istanti)
    print(
        f"\nconfronto appaiato del Brier delle teste per soglia contro {nomi[0]}, stessi "
        f"blocchi{nota_sui_blocchi(np.unique(blocchi).size)}: variazione % [IC 95% jackknife-t] "
        f"per giorno di scadenza g (negativa = meglio); g_ev = date con evento, sotto "
        f"{GIORNI_EVENTO_MINIMI} descrittiva"
    )
    for indice in range(1, len(nomi)):
        print(f"\n-- {nomi[indice]} contro {nomi[0]}")
        for gruppo in GRUPPI_NEVE:
            colonna = gruppi.nomi.index(gruppo)
            for posizione, soglia in enumerate(SOGLIE_MM):
                candidata = puntuali[indice][posizione, :, colonna]
                riferimento = puntuali[0][posizione, :, colonna]
                basso, alto = intervallo_variazione_relativa(
                    brier[indice][:, posizione, :, colonna, :2],
                    brier[0][:, posizione, :, colonna, :2],
                    blocchi,
                )
                parti = []
                for giorno in range(candidata.size):
                    variazione = 100 * (candidata[giorno] / riferimento[giorno] - 1)
                    eventi = int(giorni_evento[posizione, giorno, colonna])
                    parti.append(
                        f"g{giorno + 1} {variazione:+.1f}% [{100 * basso[giorno]:+.1f}, "
                        f"{100 * alto[giorno]:+.1f}] g_ev {eventi}"
                        + (" descrittiva" if eventi < GIORNI_EVENTO_MINIMI else "")
                    )
                print(f"{gruppo:<20} {soglia:>4.0f} mm " + " | ".join(parti))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--giorni-per-blocco", type=int, default=5)
    parser.add_argument("--ricalcola", action="store_true")
    parser.add_argument(
        "--ingressi-ifs", action="store_true",
        help="ingressi dalle analisi IFS come in esercizio (corrette, o grezze con la correzione "
        "accanto), invece che da ERA5",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    risultati = [
        valuta_config(
            percorso, args.fold, args.split, args.max_windows, args.ricalcola, args.ingressi_ifs
        )
        for percorso in args.config
    ]
    nomi = [r[0] for r in risultati]
    starts, istanti, gruppi = risultati[0][1], risultati[0][2], risultati[0][3]
    for nome, altri_starts, _, altri_gruppi, *_ in risultati[1:]:
        if altri_starts != starts or altri_gruppi.nomi != gruppi.nomi:
            raise SystemExit(
                f"{nome}: finestre o gruppi diversi da {nomi[0]}, confronto non appaiato"
            )
    for nome, _, _, _, somme, neve, tcc_fuori, brier, giorni in risultati:
        stampa_tabella(nome, gruppi, somme, tcc_fuori)
        stampa_neve(nome, gruppi, neve, starts, giorni, args.ingressi_ifs)
        if brier is not None:
            stampa_brier_soglie(nome, gruppi, brier, istanti)
    if len(risultati) > 1:
        stampa_confronto(nomi, gruppi, [r[4] for r in risultati], istanti, args)
        teste = [r.brier for r in risultati]
        if all(modello is not None and modello.shape == teste[0].shape for modello in teste):
            stampa_confronto_brier(nomi, gruppi, teste, istanti, args)
        else:
            print("\nconfronto del Brier saltato: teste per soglia assenti o con giorni diversi")


if __name__ == "__main__":
    with registra_esecuzione("valuta_per_quota"):
        main()
