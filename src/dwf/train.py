"""Addestramento di un fold della validazione a finestra mobile.

Ogni fold e' un esperimento indipendente: le statistiche di normalizzazione si
calcolano **solo** sui suoi slot di train, il modello riparte da zero e il checkpoint
migliore e' scelto sulla sua validazione. Riusare statistiche o pesi fra fold farebbe
filtrare informazione dal futuro e le metriche non misurerebbero piu' la capacita' di
prevedere, ma la memoria dei dati gia' visti.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import torch
import xarray as xr
from torch.utils.data import DataLoader

from dwf.checkpoint import (
    STATE_METADATA_NAME,
    CheckpointError,
    contenuti_dello_stato,
    load_training_state,
    restore_training_state,
    ripristina_generatori,
)
from dwf.config import nome_architettura
from dwf.data.dataset import (
    KEY_FEATURES,
    KEY_SLOT,
    WeatherWindowDataset,
    WindowBatchSampler,
    build_reader,
    chiama_rete,
    data_fingerprint,
    sample_starts,
    split_baselines,
)
from dwf.data.era5_globale import (
    LettoreEra5Globale,
    geometria_era5_globale,
    n_canali_era5_globale,
    statistiche_era5_globale,
    unisci_statistiche,
)
from dwf.data.features import (
    GROUP_STATE,
    GROUP_TENDENCY,
    GROUP_WIND,
    IMERG_VARIABLE,
    LAND_SEA_VARIABLE,
    InputLayout,
    NormStats,
    SlotReader,
    compute_norm_stats,
    n_caratteristiche_stazione,
    transform_of,
)
from dwf.data.inca import LettoreInca, chiave_inca, geometria_innesto, n_canali_inca
from dwf.data.ingressi_ifs import (
    CorrezioneMensileIfs,
    LettoreDifferenzeIfs,
    LettoreIngressiIfs,
)
from dwf.evaluate import Z_NOVANTA
from dwf.models.global_network import GlobalContextNet, GlobalNetworkSpec
from dwf.models.heads import OutputLayout
from dwf.models.losses import (
    KEY_ELEVATION,
    KEY_START_SLOT,
    KEY_TERRA,
    CompositeLoss,
    LossBreakdown,
    PerditaInnesto,
    gaussian_crps,
    soft_clamp,
)
from dwf.models.network import DeepWeatherNet, NetworkSpec
from dwf.models.window_gist.griglia_globale import GlobaleSpec
from dwf.models.window_gist.innesto import (
    COMPONENTI_INNESTO,
    InnestoSpec,
    UsciteInnesto,
    blocco_innesto,
    uscita_grossa,
)
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec
from dwf.optim import MediaEsponenziale, build_optimizer
from dwf.persistence import (
    METADATA_NAME,
    WEIGHTS_NAME,
    PersistenceError,
    leggi_file,
    load_metadata,
    load_model,
    metadati_in_byte,
    pesi_in_byte,
    rimuovi_cartella,
    salva_generazione,
    save_model,
)
from dwf.provenienza import CHIAVE_PROVENIENZA, impronta_configurazione, provenienza
from dwf.ripiego_xpu import xpu_senza_fp64
from dwf.tables import NORM_STATS, read_table, write_table

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from collections.abc import Callable, Iterable, Iterator

    from dwf.config import Config

HISTORY_NAME = "history.json"
LATEST_NAME = "latest"
# Batch fatti nell'epoca in corso, letti dal quadro di scripts\supervisore.ps1.
AVANZAMENTO_NAME = "avanzamento.json"
AVANZAMENTO_OGNI_SECONDI = 20.0
# Pesi delle ultime epoche, per mediarli a fine corsa ("model soup").
EPOCHE_NAME = "epoche"
EPOCHE_TENUTE = 5
# Limiti fisici usati dalle metriche di validazione, uguali per ogni forma della perdita.
LIMITI_METRICHE = {"tcc": (0.0, 1.0)}
# Snapshot a meta' epoca (nucleo-02): ogni `PASSI_PARZIALE` passi di addestramento, in una
# cartella a parte; una ripresa che lo trova per l'epoca in corso salta i lotti gia' fatti.
PARZIALE_NAME = "latest_parziale"
PASSI_PARZIALE = 256
CHIAVE_PARZIALE = "parziale"
NORM_STATS_CACHE_VERSION = 2
NORM_STATS_CACHE_DIR = "norm_stats_cache"
NORM_STATS_METADATA_NAME = "metadata.json"
STORE_METADATA_NAMES = frozenset({".zattrs", ".zarray", ".zgroup", ".zmetadata", "zarr.json"})
# Record nei metadati del migliore che un'estensione eredita dalla sorgente (`migliore_ereditato`).
CHIAVE_ESTENSIONE = "estensione"


class TrainingError(RuntimeError):
    """Errore nella preparazione o nell'esecuzione dell'addestramento."""


@dataclass
class EpochRecord:
    """Esito di un'epoca, per la cronologia salvata accanto al modello."""

    epoch: int
    train_loss: float
    val_loss: float
    seconds: float
    components: dict[str, float] = field(default_factory=dict)
    # Gli stessi termini misurati sulla validazione. Senza di questi la cronologia dice
    # *che* il modello sovradatta ma non *dove*: nella corsa del 18-19 agosto la perdita
    # di validazione peggiorava di 0,44 dopo l'epoca 11 mentre tutti i termini di
    # addestramento continuavano a scendere, e non era possibile sapere quale bersaglio
    # se ne andasse. La passata di validazione li calcola comunque, quindi registrarli
    # non costa tempo di calcolo.
    val_components: dict[str, float] = field(default_factory=dict)


@dataclass
class FoldResult:
    fold: int
    best_epoch: int
    best_val_loss: float
    checkpoint: Path
    history: list[EpochRecord]
    # Vero se la corsa si e' fermata prima di `epochs` perche' la validazione non
    # migliorava piu'. Serve a chi legge il risultato: un addestramento di 12 epoche su 20
    # richieste non e' un errore da indagare se e' stato l'arresto anticipato a decidere.
    stopped_early: bool = False


def deve_fermarsi(epoca: int, epoca_migliore: int, pazienza: int) -> bool:
    """La corsa puo' fermarsi perche' la validazione non migliora piu'?

    La regola sta in una funzione a se' perche' e' l'unica parte dell'arresto anticipato
    che si puo' sbagliare in silenzio: con `>` invece di `>=` la pazienza vale una epoca in
    piu' del dichiarato, e nessun addestramento fallirebbe per farlo notare.

    Con `pazienza` a zero l'arresto e' disattivato e la corsa arriva sempre in fondo.
    """
    if pazienza <= 0:
        return False
    return epoca - epoca_migliore >= pazienza


def fold_dir(config: Config, fold: int) -> Path:
    return config.fold_dir(fold)


def migliore_ereditato(metadati: dict[str, Any], impronta: str) -> bool:
    """Il checkpoint e' il migliore della sorgente copiato da `--estendi-da` per la corsa con
    impronta `impronta`? Lo dice solo il record dell'estensione (`CHIAVE_ESTENSIONE`), e solo se
    descrive proprio questo checkpoint: epoca e impronta della sua provenienza."""
    record = metadati.get(CHIAVE_ESTENSIONE)
    blocco = metadati.get(CHIAVE_PROVENIENZA)
    return (
        isinstance(record, dict)
        and isinstance(blocco, dict)
        and record.get("impronta_destinazione") == impronta
        and record.get("migliore")
        == {"epoca": metadati.get("epoch"), "impronta": blocco.get("impronta_configurazione")}
    )


def _impronta_di(metadati: dict[str, Any]) -> str | None:
    blocco = metadati.get(CHIAVE_PROVENIENZA)
    return blocco.get("impronta_configurazione") if isinstance(blocco, dict) else None


def ricostruisci_record_estensione(
    config: Config, destinazione: Path, impronta: str
) -> dict[str, Any] | None:
    """Scrive una volta il record (`CHIAVE_ESTENSIONE`) di un'estensione avviata prima che si
    scrivesse: il migliore copiato dalla sorgente ne ha la provenienza e la ripresa lo rifiutava.

    Solo se latest e' della corsa con impronta `impronta`, il suo stato ha come migliore proprio
    quell'epoca con quella perdita e la sorgente nominata dalla provenienza ha ancora quel migliore
    coi pesi identici; se latest e' di questa corsa ma qualcosa non torna, ci si ferma dicendo
    come procedere. None quando non c'e' nulla da ricostruire.
    """
    latest = destinazione / LATEST_NAME
    try:
        metadati, ultimi = load_metadata(destinazione), load_metadata(latest)
        stato = json.loads(leggi_file(latest, STATE_METADATA_NAME))
    except (OSError, ValueError, PersistenceError):
        return None
    di_sorgente = _impronta_di(metadati)
    if (
        not isinstance(stato, dict)
        or CHIAVE_ESTENSIONE in metadati
        or di_sorgente in (None, impronta)
        or _impronta_di(ultimi) != impronta
    ):
        return None
    epoca, perdita = metadati.get("epoch"), metadati.get("val_loss")
    cartella, fold = metadati[CHIAVE_PROVENIENZA].get("cartella_dei_modelli"), metadati.get("fold")
    sorgente = None
    if isinstance(cartella, str) and isinstance(fold, int):
        sorgente = (config.models_dir / cartella / f"fold_{fold:02d}").resolve()
    motivo = None
    if (stato.get("best_epoch"), stato.get("best_val_loss")) != (epoca, perdita) or not (
        isinstance(epoca, int) and isinstance(stato.get("epoch"), int) and epoca < stato["epoch"]
    ):
        motivo = f"lo stato di latest non ha come migliore l'epoca {epoca} con perdita {perdita}"
    elif (
        sorgente is None
        or config.models_dir not in sorgente.parents
        or sorgente == destinazione.resolve()
    ):
        motivo = "la provenienza del migliore non indica una cartella di sorgente valida"
    else:
        try:
            pesi_sorgente, migliore = load_model(sorgente)
            pesi, _ = load_model(destinazione)
        except (OSError, PersistenceError) as errore:
            motivo = f"il migliore della sorgente {sorgente} non si legge ({errore})"
        else:
            stessi_pesi = pesi.keys() == pesi_sorgente.keys() and all(
                valori.dtype == pesi[nome].dtype and np.array_equal(valori, pesi[nome])
                for nome, valori in pesi_sorgente.items()
            )
            descrizione = (_impronta_di(migliore), migliore.get("epoch"), migliore.get("val_loss"))
            if not stessi_pesi or descrizione != (di_sorgente, epoca, perdita):
                motivo = f"il migliore della sorgente {sorgente} non e' piu' questo"
    if motivo is not None:
        raise TrainingError(
            f"In {destinazione} il migliore e' di una configurazione diversa (impronta "
            f"{str(di_sorgente)[:12]}) e non ha il record dell'estensione, mentre latest e' di "
            f"questa corsa ({impronta[:12]}): un'estensione avviata prima del record? Non si puo' "
            f"stabilire, perche' {motivo}. Se il migliore e' quello ereditato dalla sorgente, "
            "rimettere la sorgente com'era all'avvio dell'estensione e riprendere; se no spostare "
            "la cartella o dare a questa corsa una `paths.models_subdir` propria."
        )
    record = {
        "sorgente": str(sorgente),
        "impronta_sorgente": di_sorgente,
        "impronta_destinazione": impronta,
        "migliore": {"epoca": epoca, "impronta": di_sorgente},
        "ricostruito_il": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    salva_generazione(
        destinazione, {METADATA_NAME: metadati_in_byte(metadati | {CHIAVE_ESTENSIONE: record})}
    )
    return record


def check_destination_free(
    destinazione: Path, architettura: str, impronta: str | None = None
) -> None:
    """Impedisce che un addestramento cancelli il checkpoint di un'architettura diversa.

    La cartella di destinazione non dipende dall'architettura, quindi due corse
    concorrenti finiscono nello stesso posto e la seconda sovrascrive la prima appena
    migliora. E' costato due checkpoint da ore di calcolo, senza un solo messaggio:
    riaddestrare la stessa architettura resta lecito, cambiarla sopra pesi altrui no.

    Il confronto sulla sola architettura non bastava piu': i bracci sperimentali condividono
    `global` e differiscono per i pesi della perdita, quindi fra loro la guardia non proteggeva
    nulla. Con `impronta` la verifica diventa precisa: stessa configurazione, la corsa e' una
    ripetizione e puo' sovrascrivere; configurazione diversa, sotto quella cartella ci sono i
    risultati di un altro esperimento e la corsa si ferma prima di cancellarli.
    """
    percorso = destinazione / METADATA_NAME
    if not percorso.exists():
        return
    try:
        metadati = json.loads(percorso.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as errore:
        # Prima qui c'era un `return`, cioe' la guardia lasciava passare. E' il caso peggiore
        # in cui cedere: un `metadata.json` troncato e' proprio quello che produce un arresto
        # durante la scrittura, quindi accanto potrebbero esserci pesi costati ore. Non
        # potendo dimostrare che siano sostituibili, si rifiuta.
        raise TrainingError(
            f"In {destinazione} c'e' un {METADATA_NAME} illeggibile ({type(errore).__name__}): "
            f"non e' possibile stabilire che cosa contenga quella cartella, e accanto "
            f"potrebbero esserci pesi da recuperare. Spostare la cartella o cambiare "
            f"`paths.models_subdir`."
        ) from errore
    precedente = nome_architettura(metadati.get("architecture", "unet"))
    if precedente != architettura:
        raise TrainingError(
            f"In {destinazione} c'e' un checkpoint dell'architettura {precedente!r} e "
            f"questa corsa userebbe {architettura!r}: sarebbe cancellato. Cambiare "
            f"`paths.models_subdir` nella configurazione per dare a questa corsa una "
            f"cartella propria."
        )

    if impronta is None:
        return
    blocco = metadati.get(CHIAVE_PROVENIENZA)
    if not isinstance(blocco, dict):
        # Checkpoint anteriore alla tracciatura: non si puo' sapere che cosa lo ha prodotto,
        # quindi non si puo' escludere che sia un esperimento diverso. Fermarsi e' l'unica
        # scelta conservativa, e il messaggio dice come procedere di proposito.
        raise TrainingError(
            f"In {destinazione} c'e' un checkpoint senza provenienza registrata: non e' "
            f"possibile stabilire se sia stato prodotto da questa configurazione. Se e' da "
            f"sostituire, spostarlo o cambiare `paths.models_subdir`."
        )
    precedente_impronta = blocco.get("impronta_configurazione")
    # Il migliore che un'estensione eredita ha la provenienza della sorgente, ma il suo record
    # lo assegna alla corsa estesa: non e' di un altro esperimento.
    if precedente_impronta != impronta and not migliore_ereditato(metadati, impronta):
        raise TrainingError(
            f"In {destinazione} ci sono i risultati di una configurazione diversa "
            f"(impronta {str(precedente_impronta)[:12]}, questa corsa {impronta[:12]}): "
            f"sarebbero cancellati. Dare a questa corsa una `paths.models_subdir` propria."
        )


def geometria_innesto_config(config: Config) -> tuple[np.ndarray, np.ndarray, float]:
    """Righe e colonne dei pixel INCA sulla griglia della regione e coseno della latitudine."""
    lettore = LettoreInca(config.inca_path)
    geometria = geometria_innesto(
        lettore.lat,
        lettore.lon,
        north=config.region.north,
        west=config.region.west,
        grid=config.region.grid,
    )
    return geometria.righe, geometria.colonne, float(np.cos(np.radians(lettore.lat.mean())))


def build_network(
    config: Config,
    layout: OutputLayout,
    in_channels: int,
    input_layout: InputLayout | None = None,
) -> DeepWeatherNet | GlobalContextNet | WindowGistNet:
    """Costruisce l'architettura scelta in configurazione.

    Le architetture ricevono gli stessi canali, producono lo stesso layout di uscita e
    si addestrano con la stessa perdita, quindi sono confrontabili. La scelta sta in
    `model.architecture`.
    """
    puntuali = input_layout is not None and input_layout.include_stazioni_puntuali
    if puntuali and config.model.architecture != "window_gist":
        raise TrainingError("Le stazioni puntuali esistono solo per l'architettura window_gist")
    innesto, geometria = None, None
    if config.features.include_inca:
        innesto = InnestoSpec(
            in_channels=n_canali_inca(config.features.inca_variabili, config.windows.input_slots),
            out_channels=(
                len(config.features.inca_bersagli)
                * len(COMPONENTI_INNESTO)
                * config.windows.output_slots
            ),
            channels=(
                config.model.embed_channels
                if config.model.innesto_integrato
                else config.model.innesto_canali
            ),
            patch=config.model.innesto_patch,
            heads=(
                config.model.heads
                if config.model.innesto_integrato
                else config.model.innesto_teste
            ),
            integrato=config.model.innesto_integrato,
            raggruppamento_chiavi=config.model.innesto_raggruppamento_chiavi,
        )
        geometria = geometria_innesto_config(config)
    globale, geometria_globale = None, None
    if config.features.include_era5_globale:
        globale = GlobaleSpec(
            in_channels=n_canali_era5_globale(config.windows.input_slots),
            patch=config.model.globale_patch,
            compressione=config.model.globale_compressione,
            interrogazioni_per_pezzo=config.model.globale_interrogazioni_per_pezzo,
        )
        geometria_globale = geometria_era5_globale(
            north=config.region.north, west=config.region.west, grid=config.region.grid_step
        )
    if config.model.architecture == "global":
        return GlobalContextNet(
            GlobalNetworkSpec(
                in_channels=in_channels,
                base_channels=config.model.base_channels,
                patch=config.model.patch,
                embed_channels=config.model.embed_channels,
                blocks=config.model.global_blocks,
                heads=config.model.heads,
                dropout=config.model.dropout,
                attention_sink=config.model.attention_sink,
                hca_pool=config.model.hca_pool,
                hca_blocks=config.model.hca_blocks,
                drop_path=config.model.drop_path,
                layer_scale_init=config.model.layer_scale_init,
            ),
            layout,
        )
    if config.model.architecture == "window_gist":
        return WindowGistNet(
            WindowGistSpec(
                in_channels=in_channels,
                token_channels=config.model.embed_channels,
                patch=config.model.patch,
                blocks=config.model.global_blocks,
                heads=config.model.heads,
                dropout=config.model.dropout,
                drop_path=config.model.drop_path,
                temporal_mixer=config.model.temporal_mixer,
                post_refinement=config.model.post_refinement,
                variable_embedding=config.model.variable_embedding,
                attention_sink=config.model.attention_sink,
                layer_scale_init=config.model.layer_scale_init,
                gated_attention=config.model.gated_attention,
                exclusive_attention=config.model.exclusive_attention,
                dense_mixing=config.model.dense_mixing,
                stazioni_caratteristiche=(
                    n_caratteristiche_stazione(input_layout.input_slots) if puntuali else 0
                ),
            ),
            layout,
            input_layout=input_layout,
            innesto=innesto,
            geometria_innesto=geometria,
            globale=globale,
            geometria_globale=geometria_globale,
        )
    return DeepWeatherNet(
        NetworkSpec(
            in_channels=in_channels,
            base_channels=config.model.base_channels,
            depth=config.model.depth,
            blocks_per_level=config.model.blocks_per_level,
            dropout=config.model.dropout,
            variant=config.model.variant,
        ),
        layout,
    )


def training_slots(starts: list[int], total_slots: int) -> list[int]:
    """Slot effettivamente toccati dalle finestre di train, senza duplicati.

    Le statistiche vanno calcolate su questi e non su tutto il blocco di train: gli
    slot esclusi dalle finestre ammesse non entrano mai nel modello.
    """
    tocchi = {inizio + passo for inizio in starts for passo in range(total_slots)}
    return sorted(tocchi)


def compute_fold_stats(
    config: Config,
    layout: InputLayout,
    starts: list[int],
    *,
    fold: int | None = None,
    recalculate: bool = False,
    verbose: bool = True,
) -> NormStats:
    """Statistiche di normalizzazione sugli slot di train del fold."""
    totale = config.windows.input_slots + config.windows.output_slots
    slot = training_slots(starts, totale)
    key = _stats_cache_key(config, layout, slot, fold=fold)
    digest = hashlib.sha256(_json_bytes(key)).hexdigest()
    # Sotto le tabelle e non sotto gli artefatti: gli artefatti sono per corsa, e due
    # architetture sugli stessi slot ricalcolerebbero le stesse statistiche per 25 minuti.
    cache_dir = config.tables_dir / NORM_STATS_CACHE_DIR / digest
    if not recalculate:
        cached = _load_cached_norm_stats(cache_dir, key, layout, verbose=verbose)
        if cached is not None:
            if verbose:
                print(f"statistiche: cache hit {digest[:12]}")
            return cached

    if verbose:
        print(f"statistiche: calcolo su {len(slot)} slot ({digest[:12]})")
    store = xr.open_zarr(config.zarr_path, consolidated=True)
    arrays: dict[str, np.ndarray] = {
        nome: store[nome] for nome in layout.dynamic_variables
    }
    if layout.static_variables:
        statico = xr.open_zarr(config.static_path, consolidated=True)
        for nome in layout.static_variables:
            arrays[nome] = np.asarray(statico[nome].values, dtype=np.float32)
    if layout.include_imerg:
        imerg = xr.open_zarr(config.imerg_path, consolidated=True)
        if imerg.time.values[0] != store.valid_time.values[0]:
            raise ValueError("Lo store IMERG non parte dallo stesso slot dello store ERA5")
        arrays[IMERG_VARIABLE] = imerg[IMERG_VARIABLE]

    stats = compute_norm_stats(
        SlotReader(arrays), layout.normalized_variables, slot, split_name="train"
    )
    _write_cached_norm_stats(cache_dir, key, stats, layout)
    if verbose:
        print(f"statistiche: cache salvata {cache_dir}")
    return stats


def _statistiche_della_sorgente(extend_from: Path, layout: InputLayout) -> NormStats:
    """Normalization statistics stored by the run being extended.

    They are the ones its weights learned with. Recomputing them costs tens of minutes and a lot
    of RAM, and the cache key changes every time the IMERG store is lengthened.
    """
    try:
        stats = NormStats.from_table(read_table(NORM_STATS, extend_from))
    except (OSError, ValueError, PersistenceError, pl.exceptions.PolarsError) as errore:
        raise TrainingError(
            f"Statistiche della corsa da estendere non leggibili in {extend_from}: {errore}"
        ) from errore
    variables = tuple(layout.normalized_variables)
    expected = {
        "split": "train",
        "variables": variables,
        "transforms": {
            variable: {"transform": transform, "scale": scale}
            for variable in variables
            for transform, scale in [transform_of(variable)]
        },
    }
    if not _cache_stats_match(stats, expected, layout):
        raise TrainingError(
            f"Le statistiche in {extend_from} non corrispondono ai canali di questa configurazione"
        )
    return stats


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _store_identity(path: Path) -> dict[str, object]:
    """Identita' stabile di un data store senza leggere i blocchi numerici."""
    if not path.exists():
        return {"path": str(path.resolve()), "exists": False}
    digest = hashlib.sha256()
    file_count = 0
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        stat = file_path.stat()
        relative_name = file_path.relative_to(path).as_posix()
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        if file_path.name in STORE_METADATA_NAMES:
            digest.update(file_path.read_bytes())
            digest.update(b"\0")
        file_count += 1
    return {
        "path": str(path.resolve()),
        "digest": digest.hexdigest(),
        "file_count": file_count,
    }


def _cache_miss(cache_dir: Path, reason: str, *, verbose: bool) -> None:
    if verbose:
        print(f"statistiche: cache miss {cache_dir}: {reason}")


def _load_cached_norm_stats(
    cache_dir: Path,
    key: dict[str, object],
    layout: InputLayout,
    *,
    verbose: bool = False,
) -> NormStats | None:
    try:
        metadata = json.loads(
            (cache_dir / NORM_STATS_METADATA_NAME).read_text(encoding="utf-8")
        )
        if not isinstance(metadata, dict):
            raise ValueError("il sidecar non contiene un oggetto JSON")
        if metadata.get("version") != NORM_STATS_CACHE_VERSION:
            _cache_miss(cache_dir, "versione incompatibile", verbose=verbose)
            return None
        if metadata.get("key") != key:
            _cache_miss(cache_dir, "chiave incompatibile", verbose=verbose)
            return None
        stats = NormStats.from_table(read_table(NORM_STATS, cache_dir))
        if not _cache_stats_match(stats, key, layout):
            _cache_miss(cache_dir, "contenuto incompatibile", verbose=verbose)
            return None
        return stats
    except (
        OSError,
        json.JSONDecodeError,
        ValueError,
        PersistenceError,
        pl.exceptions.PolarsError,
    ) as errore:
        _cache_miss(cache_dir, f"{type(errore).__name__}: {errore}", verbose=verbose)
        return None


def _stats_cache_key(
    config: Config, layout: InputLayout, slot: list[int], *, fold: int | None
) -> dict[str, object]:
    transforms = {
        variable: {"transform": transform, "scale": scale}
        for variable in layout.normalized_variables
        for transform, scale in [transform_of(variable)]
    }
    chiave: dict[str, object] = {
        "version": NORM_STATS_CACHE_VERSION,
        "split": "train",
        "variables": list(layout.normalized_variables),
        "transforms": transforms,
        "layout": {
            "channels": [asdict(channel) for channel in layout.channels],
            "dynamic_variables": list(layout.dynamic_variables),
            "static_variables": list(layout.static_variables),
            "input_slots": layout.input_slots,
            "tendency_lags": list(layout.tendency_lags),
            "include_wind_speed": layout.include_wind_speed,
            "topographic_radii": list(layout.topographic_radii),
        },
        "training_slots": slot,
        "data_fingerprint": data_fingerprint(config, fold) if fold is not None else None,
        "dynamic_store": _store_identity(config.zarr_path),
        "static_store": _store_identity(config.static_path)
        if layout.static_variables
        else None,
    }
    # Solo se attivo: le chiavi delle corse senza IMERG restano quelle gia' in cache.
    if layout.include_imerg:
        chiave["imerg_store"] = _store_identity(config.imerg_path)
        chiave["layout"]["include_imerg"] = True  # type: ignore[index]
    return chiave


def _cache_stats_match(stats: NormStats, key: dict[str, object], layout: InputLayout) -> bool:
    variables = tuple(key["variables"])
    if stats.computed_on_split != key["split"] or set(stats.mean) != set(variables):
        return False
    transforms = key["transforms"]
    return all(
        stats.transform[variable] == transforms[variable]["transform"]
        and stats.scale[variable] == transforms[variable]["scale"]
        and math.isfinite(stats.mean[variable])
        and math.isfinite(stats.std[variable])
        and stats.std[variable] > 0.0
        for variable in variables
    ) and tuple(layout.normalized_variables) == variables


def _write_cached_norm_stats(
    cache_dir: Path, key: dict[str, object], stats: NormStats, layout: InputLayout
) -> None:
    if not _cache_stats_match(stats, key, layout):
        raise TrainingError("Le statistiche calcolate non corrispondono alla chiave cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix="norm_stats_", dir=cache_dir.parent))
    try:
        write_table(stats.to_table(), NORM_STATS, temporary_dir)
        os.replace(temporary_dir / NORM_STATS.filename, cache_dir / NORM_STATS.filename)
        temporary_metadata = cache_dir / f".{NORM_STATS_METADATA_NAME}.tmp"
        temporary_metadata.write_bytes(
            _json_bytes({"version": NORM_STATS_CACHE_VERSION, "key": key})
        )
        os.replace(temporary_metadata, cache_dir / NORM_STATS_METADATA_NAME)
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)


def make_loader(
    dataset: WeatherWindowDataset,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
    max_batches: int | None,
    num_workers: int,
    windows_per_batch: int = 1,
) -> DataLoader:
    sampler = WindowBatchSampler(
        n_windows=len(dataset.starts),
        crops_per_window=dataset.crops_per_window,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        max_batches=max_batches,
        windows_per_batch=windows_per_batch,
        # Preso dal dataset e non da un argomento: se i due valori divergessero, il
        # campionatore ordinerebbe blocchi che il dataset non legge come campate.
        window_block=dataset.window_block,
        # Aumenti dell'addestramento fissati da epoca e campione, non dall'operaio o dalla ripresa.
        chiavi=isinstance(dataset, WeatherWindowDataset) and not dataset.deterministic_crops,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=torch.utils.data.default_collate,
        # Su Windows i processi nascono per `spawn`: reimportano il modulo, riaprono lo
        # store e ricevono il dataset per pickle, e la misura dice che il primo batch
        # costa 22 s contro 1,7. Ricrearli a ogni epoca pagherebbe quel prezzo venti volte
        # in una corsa da venti epoche; tenerli vivi lo paga una volta sola.
        persistent_workers=num_workers > 0,
        # Un batch pronto per operaio: piu' di uno moltiplicherebbe la memoria, e un
        # campione a 357 canali su tutto il dominio pesa circa 143 MB.
        prefetch_factor=1 if num_workers > 0 else None,
    )


def resolve_device(requested: str = "auto") -> torch.device:
    """`auto` usa l'XPU Intel se disponibile, altrimenti la CPU; `xpu` esplicito non ripiega."""
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if requested == "auto":
        return torch.device("xpu" if xpu_available else "cpu")
    if requested == "xpu" and not xpu_available:
        raise TrainingError("XPU richiesta ma non disponibile con il torch installato")
    if requested not in ("cpu", "xpu"):
        raise TrainingError(f"device non riconosciuto: {requested!r}")
    return torch.device(requested)


class FattorePlateau:
    """Fattore del passo per `LambdaLR`: riscaldamento lineare, poi un livello che scende di
    `riduzione` dopo `pazienza` epoche senza un nuovo minimo della validazione, fino a `minimo`.

    E' un oggetto e non una funzione perche' `LambdaLR.state_dict` salva il `__dict__` degli
    oggetti chiamabili: livello e contatori tornano con `--resume`. Il minimo parte da None e
    non da infinito: lo snapshot e' JSON senza valori non finiti.
    """

    def __init__(self, riscaldamento: int, pazienza: int, riduzione: float, minimo: float):
        self.riscaldamento = riscaldamento
        self.pazienza = pazienza
        self.riduzione = riduzione
        self.minimo = minimo
        self.livello = 1.0
        self.migliore: float | None = None
        self.epoche_ferme = 0

    def __call__(self, passo: int) -> float:
        if passo < self.riscaldamento:
            return self.livello * (passo + 1) / self.riscaldamento
        return self.livello

    def fine_epoca(self, perdita_val: float) -> bool:
        """Registra la validazione dell'epoca; vero se il livello e' appena sceso."""
        if self.migliore is None or perdita_val < self.migliore:
            self.migliore = perdita_val
            self.epoche_ferme = 0
            return False
        self.epoche_ferme += 1
        if self.epoche_ferme < self.pazienza or self.livello <= self.minimo:
            return False
        self.livello = max(self.minimo, self.livello * self.riduzione)
        self.epoche_ferme = 0
        return True


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule: str,
    warmup_fraction: float,
    total_steps: int,
    *,
    pazienza: int = 4,
    riduzione: float = 0.5,
    minimo: float = 0.05,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Andamento del passo di apprendimento lungo l'intero addestramento.

    Un passo costante spreca le prime iterazioni, quando i pesi sono casuali e un passo
    grande manda la perdita dove non serve, e le ultime, quando servirebbe rifinire e
    invece il modello continua a rimbalzare attorno al minimo. Conta in proporzione al
    numero di passi, quindi era trascurabile con 2560 e non lo e' piu' con dieci volte
    tanto. Con `plateau` il passo scende quando la validazione si ferma (`FattorePlateau`,
    da avanzare a fine epoca con `riduci_su_plateau`), non a una data fissata in anticipo.
    """
    if schedule == "constant":
        return None
    if schedule not in ("cosine", "plateau"):
        raise TrainingError(f"andamento del passo non riconosciuto: {schedule!r}")

    riscaldamento = max(1, round(warmup_fraction * total_steps))
    if schedule == "plateau":
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, FattorePlateau(riscaldamento, pazienza, riduzione, minimo)
        )

    def fattore(passo: int) -> float:
        if passo < riscaldamento:
            return (passo + 1) / riscaldamento
        avanzamento = (passo - riscaldamento) / max(1, total_steps - riscaldamento)
        # Non scende a zero: gli ultimi passi servono ancora a qualcosa.
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, avanzamento)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fattore)


def riduci_su_plateau(
    scheduler: torch.optim.lr_scheduler.LRScheduler | None, perdita_val: float
) -> float | None:
    """A fine epoca, con lo schedule `plateau`: il nuovo fattore del passo se e' sceso."""
    if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
        return None
    fattore = scheduler.lr_lambdas[0]
    if not isinstance(fattore, FattorePlateau) or not fattore.fine_epoca(perdita_val):
        return None
    # Subito, non al prossimo `step`: il primo lotto dell'epoca dopo usa gia' il passo nuovo.
    for gruppo, base in zip(scheduler.optimizer.param_groups, scheduler.base_lrs, strict=True):
        gruppo["lr"] = base * fattore(scheduler.last_epoch)
    return fattore.livello


def memoria_condivisa(device: torch.device) -> bool:
    """Vero per la iGPU senza FP64: la sua memoria e' la RAM e le serve `dwf.ripiego_xpu`."""
    return device.type == "xpu" and xpu_senza_fp64()


def _sul_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    condivisa = memoria_condivisa(device)

    def sposta(valore: Any) -> Any:
        if not isinstance(valore, torch.Tensor):
            return valore
        # Sulla iGPU la memoria bloccata non accorcia nulla e l'allocatore che la gestisce
        # trattiene i blocchi: RAM in piu' a ogni forma di batch.
        if device.type == "cpu" or condivisa:
            return valore.to(device)
        # Prima in memoria bloccata: rilettura dallo swap e copia restano a questo thread,
        # mentre la GPU calcola; il trasferimento che segue e' breve.
        return valore.pin_memory().to(device)

    return {chiave: sposta(valore) for chiave, valore in batch.items()}


def batch_anticipati(
    loader: Iterable[dict[str, Any]], device: torch.device
) -> Iterator[dict[str, Any]]:
    """Porta sul device il batch successivo in un thread mentre si calcola il corrente.

    Copiato nel ciclo, il batch (~0,3 GB) teneva ferma la GPU per il 40% del tempo (py-spy,
    18/10). L'ordine dei batch resta quello del loader; sul device ce n'e' al piu' uno in
    anticipo.

    Sulla iGPU senza FP64 il thread legge soltanto e la copia sul device si fa nel thread che
    addestra: il modo di `dwf.ripiego_xpu` vale per thread, e operazioni sulla XPU da due thread
    insieme sono un rischio in piu' su un device che PyTorch non supporta.
    """
    pronti: queue.Queue[Any] = queue.Queue()
    posto = threading.Semaphore(1)
    fine = object()
    copia_nel_thread = not memoria_condivisa(device)

    def prepara() -> None:
        try:
            for batch in loader:
                posto.acquire()
                pronti.put(_sul_device(batch, device) if copia_nel_thread else batch)
        except Exception as errore:
            pronti.put(errore)
        finally:
            pronti.put(fine)

    threading.Thread(target=prepara, name="batch_anticipati", daemon=True).start()
    while True:
        elemento = pronti.get()
        if elemento is fine:
            return
        if isinstance(elemento, Exception):
            raise elemento
        posto.release()
        yield elemento if copia_nel_thread else _sul_device(elemento, device)


# Canali perturbati con `input_noise_canali: dinamici`: stato ERA5 di ogni slot, sue tendenze
# e velocita' del vento.
GRUPPI_RUMORE_DINAMICI = (GROUP_STATE, GROUP_TENDENCY, GROUP_WIND)


def maschera_rumore_ingresso(
    config: Config, layout: InputLayout, device: torch.device | None = None
) -> torch.Tensor | None:
    """Maschera (1, C, 1, 1) dei canali che ricevono il rumore; None se lo ricevono tutti."""
    if config.training.input_noise_canali == "tutti":
        return None
    indici = [
        indice for gruppo in GRUPPI_RUMORE_DINAMICI for indice in layout.indices_of_group(gruppo)
    ]
    maschera = torch.zeros(1, layout.n_channels, 1, 1, device=device)
    maschera[0, indici] = 1.0
    return maschera


def frequenze_soglie(config: Config) -> dict[str, list[float]]:
    """Frequenze climatologiche delle teste per soglia, per i bersagli che le dichiarano."""
    return {
        bersaglio.name: bersaglio.soglie_24h_frequenze
        for bersaglio in config.targets
        if bersaglio.soglie_24h_frequenze is not None
    }


def terra_per_soglie(
    config: Config, layout: InputLayout, stats: NormStats
) -> tuple[int, float] | None:
    """Canale `lsm` in `features` e valore normalizzato di una frazione di terra di 0,5.

    None se le teste per soglia della neve non sono limitate alla terra.
    """
    if not config.training.soglie_neve_solo_terra:
        return None
    # Stessa normalizzazione e stesso float32 del canale: il confronto e' esatto anche a 0,5.
    soglia = stats.normalize(LAND_SEA_VARIABLE, np.full(1, 0.5, dtype=np.float32))
    return layout.index_of(LAND_SEA_VARIABLE), float(soglia[0])


def run_epoch(
    network: DeepWeatherNet,
    loader: DataLoader,
    criterion: CompositeLoss,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float | None,
    layout: OutputLayout,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    channels_last: bool = False,
    media: MediaEsponenziale | None = None,
    rumore_ingresso: float = 0.0,
    canale_quota: int | None = None,
    readable_stats: NormStats | None = None,
    device: torch.device | None = None,
    maschera_rumore: torch.Tensor | None = None,
    terra: tuple[int, float] | None = None,
    avanzamento: Callable[[int], None] | None = None,
    innesto: PerditaInnesto | None = None,
    parziale: Callable[[int, list[list[float]], list[str]], None] | None = None,
    ripresa: tuple[int, list[list[float]], list[str]] | None = None,
) -> tuple[float, dict[str, float]]:
    """Una passata completa; se `optimizer` e' None esegue solo la valutazione.

    Con `channels_last` gli ingressi vengono riordinati come i pesi: se la rete e' in
    quel formato e il lotto no, PyTorch converte a ogni convoluzione e il vantaggio
    misurato si perde.

    `rumore_ingresso` agisce soltanto quando si allena: in validazione falserebbe la misura
    che decide quale checkpoint conservare, e la renderebbe diversa a ogni esecuzione.
    `maschera_rumore`, (1, C, 1, 1), lo limita ai canali a 1 (`maschera_rumore_ingresso`).

    `canale_quota` e' l'indice del canale statico dell'orografia dentro `features`. Serve al
    termine di bias per fasce di quota, che altrimenti resta inerte: `split_baselines`
    scarta `features`, quindi la quota non raggiunge la perdita da sola.

    `terra` e' il canale `lsm` dentro `features` con la sua soglia normalizzata
    (`terra_per_soglie`): porta alla perdita la terra del lotto (`KEY_TERRA`), che le teste
    per soglia solo su terra richiedono.

    `avanzamento` riceve, dopo ogni batch, quanti batch sono stati fatti.

    `innesto` e' la perdita delle uscite a 1 km di una rete con innesto INCA: si somma al totale
    e le sue componenti (`innesto_<variabile>`) vanno nella scomposizione; in validazione si
    aggiunge l'errore assoluto medio della temperatura fine in gradi (`innesto_t2m_mae`).

    `parziale` riceve ogni `PASSI_PARZIALE` passi di addestramento, non all'ultimo, i passi
    fatti, le perdite di ogni passo (totale e componenti) e i nomi delle componenti; `ripresa`
    sono gli stessi tre valori dello snapshot da cui si riparte, col campionatore che salta
    quei lotti: medie e conteggi tornano quelli dell'epoca senza interruzioni.
    """
    allena = optimizer is not None
    network.train(allena)

    somma = 0.0
    conteggio = 0
    componenti: dict[str, float] = {}
    # Perdite di ogni passo tenute sul device e lette a fine epoca: un `float` per passo
    # obbligava la CPU ad aspettare la GPU prima di preparare il passo successivo.
    perdite_passo: list[torch.Tensor] = []
    nomi_componenti: list[str] | None = None
    righe_precedenti: list[list[float]] = []
    if ripresa is not None:
        conteggio, righe_precedenti, nomi_componenti = ripresa[0], list(ripresa[1]), ripresa[2]
    metriche_leggibili: dict[str, float] = {}
    totali_precipitazione: dict[str, tuple[float, int]] = {}
    totali_fini: dict[str, tuple[float, int]] = {}

    condivisa = device is not None and memoria_condivisa(device)
    sorgente = (
        loader
        if device is None or condivisa
        else batch_anticipati(loader, device)
    )
    with torch.set_grad_enabled(allena):
        for batch in sorgente:
            if condivisa:
                assert device is not None
                batch = _sul_device(batch, device)
            caratteristiche = batch[KEY_FEATURES]
            if channels_last:
                caratteristiche = caratteristiche.contiguous(
                    memory_format=torch.channels_last
                )
            if allena and rumore_ingresso > 0.0:
                # Solo le caratteristiche: i bersagli e i riferimenti restano esatti, perche'
                # sono cio' contro cui si misura l'errore. Il rumore va sull'ingresso, non
                # sulla verita'.
                rumore = torch.randn_like(caratteristiche) * rumore_ingresso
                if maschera_rumore is not None:
                    rumore = rumore * maschera_rumore
                caratteristiche = caratteristiche + rumore
            bersagli, riferimenti = split_baselines(batch)
            # I due termini dinamici che hanno bisogno di informazioni scartate da
            # `split_baselines`. Aggiunte solo quando il peso e' acceso: con i pesi
            # predefiniti a zero il lotto consegnato alla perdita resta identico a prima.
            if canale_quota is not None and criterion.weight_elevation_bias > 0.0:
                bersagli[KEY_ELEVATION] = batch[KEY_FEATURES][:, canale_quota].detach()
            if terra is not None:
                bersagli[KEY_TERRA] = (batch[KEY_FEATURES][:, terra[0]] >= terra[1]).to(
                    batch[KEY_FEATURES].dtype
                )
            if criterion.weight_tendency > 0.0 and KEY_SLOT in batch:
                # Senza questo la tendenza normalizzerebbe con fase 0 per tutti i campioni,
                # attribuendo le durate 6/6/12 alle scadenze sbagliate.
                bersagli[KEY_START_SLOT] = batch[KEY_SLOT]
            uscita = chiama_rete(network, batch, caratteristiche=caratteristiche)
            previsione = layout.apply_anchor(uscita_grossa(uscita), riferimenti)
            perdita = criterion(previsione, bersagli)
            if innesto is not None:
                if not isinstance(uscita, UsciteInnesto):
                    raise TrainingError("Perdita dell'innesto senza uscite a 1 km dalla rete")
                fine, termini_fini = innesto(uscita.fine, batch)
                perdita = LossBreakdown(
                    total=perdita.total + fine,
                    components={**perdita.components, **termini_fini},
                )
                if not allena and readable_stats is not None and "t2m" in innesto.variabili:
                    errore, punti = _errore_t2m_fine(uscita.fine, batch, innesto, readable_stats)
                    precedente, numero = totali_fini.get("innesto_t2m_mae", (0.0, 0))
                    totali_fini["innesto_t2m_mae"] = (precedente + errore, numero + punti)

            if allena:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                perdita.total.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                # Dopo il passo, non prima: la media deve inseguire le posizioni
                # effettivamente raggiunte.
                if media is not None:
                    media.update(network)

            if nomi_componenti is None:
                nomi_componenti = list(perdita.components)
            elif not perdite_passo and nomi_componenti != list(perdita.components):
                raise TrainingError("Componenti della perdita diverse da quelle dello snapshot")
            perdite_passo.append(torch.stack([
                perdita.total.detach(),
                *(perdita.components[nome].detach() for nome in nomi_componenti),
            ]))
            conteggio += 1
            if avanzamento is not None:
                avanzamento(conteggio)
            if (
                parziale is not None
                and allena
                and conteggio % PASSI_PARZIALE == 0
                and conteggio < len(loader)
            ):
                parziale(
                    conteggio,
                    righe_precedenti + torch.stack(perdite_passo).cpu().tolist(),
                    list(nomi_componenti),
                )
            if not allena and readable_stats is not None:
                if "t2m" in layout.variables:
                    for nome, valore in readable_validation_metrics(
                        previsione,
                        bersagli,
                        layout,
                        readable_stats,
                    ).items():
                        metriche_leggibili[nome] = metriche_leggibili.get(nome, 0.0) + valore
                for nome, (somma_errori, punti) in precipitation_validation_totals(
                    previsione, bersagli, layout, readable_stats
                ).items():
                    precedente, numero = totali_precipitazione.get(nome, (0.0, 0))
                    totali_precipitazione[nome] = (precedente + somma_errori, numero + punti)
            if condivisa:
                # Libera i tensori del passo prima che il giro successivo copi il nuovo lotto
                # sulla memoria condivisa della iGPU.
                del batch, caratteristiche, bersagli, riferimenti, uscita, previsione, perdita

    if conteggio == 0:
        raise TrainingError("Nessun batch prodotto: controllare le finestre ammesse")
    # Somme in ordine, in doppia precisione come prima: stessi numeri della lettura per passo.
    if perdite_passo:
        righe_precedenti += torch.stack(perdite_passo).cpu().tolist()
    for riga in righe_precedenti:
        somma += riga[0]
        for nome, valore in zip(nomi_componenti or [], riga[1:], strict=True):
            componenti[nome] = componenti.get(nome, 0.0) + valore
    medie = {nome: valore / conteggio for nome, valore in componenti.items()}
    medie.update({nome: valore / conteggio for nome, valore in metriche_leggibili.items()})
    for nome, (somma_errori, punti) in totali_precipitazione.items():
        medie[f"{nome}_count"] = float(punti)
        if punti:
            medie[nome] = somma_errori / punti
    for nome, (somma_errori, punti) in totali_fini.items():
        if punti:
            medie[nome] = somma_errori / punti
    return somma / conteggio, medie


@torch.no_grad()
def _errore_t2m_fine(
    uscita_fine: torch.Tensor,
    batch: dict[str, torch.Tensor],
    innesto: PerditaInnesto,
    stats: NormStats,
) -> tuple[float, int]:
    """Somma degli errori assoluti della temperatura a 1 km, in gradi, e numero di punti."""
    media = blocco_innesto(
        uscita_fine.detach(), innesto.variabili, innesto.output_slots, "t2m", "mean"
    ) + batch[chiave_inca("ancora", "t2m")]
    presenti = batch[chiave_inca("maschera", "t2m")] > 0
    errori = (media - batch[chiave_inca("bersaglio", "t2m")]).abs()[presenti] * stats.std["t2m"]
    return float(errori.sum(dtype=torch.float64)), int(errori.numel())


@torch.no_grad()
def precipitation_validation_totals(
    prediction: torch.Tensor,
    targets: dict[str, torch.Tensor],
    layout: OutputLayout,
    stats: NormStats,
) -> dict[str, tuple[float, int]]:
    """Somme e conteggi non pesati: quantita' condizionale in mm, frazione neve in [0,1]."""
    totals: dict[str, tuple[float, int]] = {}
    if "tp" in layout.variables and layout.head_of("tp") == "hurdle":
        occurrence = targets["target_tp_occurrence"].detach()
        valid = torch.ones_like(occurrence, dtype=torch.bool)
        if "mask_tp_occurrence" in targets:
            valid = valid & (targets["mask_tp_occurrence"] > 0)
        probability = torch.sigmoid(layout.select(prediction.detach(), "tp", "occurrence_logit"))
        errors = (probability[valid] - occurrence[valid]).square()
        totals["tp_brier"] = (float(errors.sum(dtype=torch.float64)), errors.numel())
        wet = valid & (occurrence > 0.5) & (targets["mask_tp_amount"] > 0)
        count = int(wet.sum())
        totals["tp_amount_mae_mm"] = (0.0, count)
        if count:
            predicted = layout.select(prediction.detach(), "tp", "amount")[wet].cpu().numpy()
            observed = targets["target_tp_amount"].detach()[wet].cpu().numpy()
            predicted_mm = 1000.0 * np.maximum(stats.denormalize("tp", predicted), 0.0)
            observed_mm = 1000.0 * np.maximum(stats.denormalize("tp", observed), 0.0)
            totals["tp_amount_mae_mm"] = (
                float(np.abs(predicted_mm - observed_mm).sum(dtype=np.float64)), count
            )
    if "sf" in layout.variables and layout.head_of("sf") == "fraction_of":
        observed = targets["target_sf_fraction"].detach()
        valid = torch.ones_like(observed, dtype=torch.bool) & (targets["mask_sf_fraction"] > 0)
        predicted = torch.sigmoid(layout.select(prediction.detach(), "sf", "fraction_logit"))
        errors = (predicted[valid] - observed[valid]).abs()
        totals["sf_fraction_mae"] = (float(errors.sum(dtype=torch.float64)), errors.numel())
    return totals


def t2m_readable_metrics(
    prediction_normalized: torch.Tensor,
    target_normalized: torch.Tensor,
    stats: NormStats,
) -> dict[str, float]:
    """MAE in gradi e sMAPE percentuale per il log di validazione, senza gradiente."""
    mean = float(stats.mean["t2m"])
    std = float(stats.std["t2m"])
    prediction_celsius = prediction_normalized.detach() * std + mean
    target_celsius = target_normalized.detach() * std + mean
    mae = (prediction_celsius - target_celsius).abs().mean()
    prediction_kelvin = prediction_celsius + 273.15
    target_kelvin = target_celsius + 273.15
    smape = 200.0 * (prediction_kelvin - target_kelvin).abs().mean() / (
        prediction_kelvin.abs() + target_kelvin.abs()
    ).mean().clamp_min(1e-6)
    return {
        "t2m_mae_celsius": float(mae),
        "t2m_smape_percent": float(smape),
    }


def readable_validation_metrics(
    prediction: torch.Tensor,
    targets: dict[str, torch.Tensor],
    layout: OutputLayout,
    stats: NormStats,
) -> dict[str, float]:
    """Metriche fisiche di validazione, fuori da loss e grafo di addestramento."""
    def physical_mean(variable: str) -> tuple[torch.Tensor, torch.Tensor]:
        mean = float(stats.mean[variable])
        std = float(stats.std[variable])
        predicted = layout.media_prevista(prediction, variable, stats).detach() * std + mean
        target = targets[f"target_{variable}"].detach() * std + mean
        return predicted, target

    metrics = t2m_readable_metrics(
        layout.select(prediction, "t2m", "mean"), targets["target_t2m"], stats
    )
    if "tcc" in layout.variables:
        predicted, target = physical_mean("tcc")
        metrics["tcc_mae_percentage_points"] = float(100.0 * (predicted - target).abs().mean())
        # Tolleranza: una media riportata al limite puo' valere 1,0000001 in float32.
        metrics["tcc_out_of_bounds_percent"] = float(
            100.0 * ((predicted < -1e-6) | (predicted > 1.0 + 1e-6)).float().mean()
        )
        # Come in esercizio (`dwf.predict`), dove la nuvolosita' si riporta fra 0 e 1.
        metrics["tcc_mae_limitata_pp"] = float(
            100.0 * (predicted.clamp(0.0, 1.0) - target).abs().mean()
        )
    if "u10" in layout.variables and "v10" in layout.variables:
        predicted_u, target_u = physical_mean("u10")
        predicted_v, target_v = physical_mean("v10")
        metrics["u10_mae_m_s"] = float((predicted_u - target_u).abs().mean())
        metrics["v10_mae_m_s"] = float((predicted_v - target_v).abs().mean())
        metrics["wind_speed_mae_m_s"] = float(
            (torch.hypot(predicted_u, predicted_v) - torch.hypot(target_u, target_v))
            .abs()
            .mean()
        )
    # Uguali per ogni `loss_weights.gaussian_form`: confrontano corse con perdite diverse.
    for variable in layout.variables:
        if layout.head_of(variable) != "gaussian":
            continue
        mean, std = float(stats.mean[variable]), float(stats.std[variable])
        bounds = LIMITI_METRICHE.get(variable)
        metrics |= gaussian_readable_metrics(
            layout.select(prediction, variable, "mean").detach(),
            layout.select(prediction, variable, "log_var").detach(),
            targets[f"target_{variable}"].detach(),
            variable,
            std,
            None if bounds is None else ((bounds[0] - mean) / std, (bounds[1] - mean) / std),
        )
    return metrics


def gaussian_readable_metrics(
    mean: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    name: str,
    scale: float,
    limiti: tuple[float, float] | None = None,
) -> dict[str, float]:
    """CRPS in unita' fisiche, scarto quadratico in unita' di sigma e copertura al 90%.

    `z2` vale 1 se la dispersione e' giusta e supera 1 se e' troppo stretta; con `limiti`
    (distribuzione censurata) non ha senso e manca, e l'intervallo al 90% si ferma ai limiti.
    """
    crps = gaussian_crps(mean, log_var, target, limiti=limiti)
    metrics = {f"{name}_crps_fisica": scale * float(crps)}
    half_width = Z_NOVANTA * torch.exp(0.5 * soft_clamp(log_var))
    low, high = mean - half_width, mean + half_width
    if limiti is None:
        metrics[f"{name}_z2"] = float(
            ((target - mean).square() * torch.exp(-soft_clamp(log_var))).mean()
        )
    else:
        # Tolleranza: 0 e 1 normalizzati in float32 non coincidono al bit con i limiti.
        low, high = low.clamp(*limiti) - 1e-5, high.clamp(*limiti) + 1e-5
    metrics[f"{name}_copertura_90"] = float(((target >= low) & (target <= high)).float().mean())
    return metrics


def _network_weights(network: torch.nn.Module) -> dict[str, np.ndarray]:
    """Copia i pesi correnti in un formato indipendente dal device."""
    return {
        nome: valori.detach().clone().cpu().numpy()
        for nome, valori in network.state_dict().items()
    }


def _pesi_scelti(
    network: torch.nn.Module, media: MediaEsponenziale | None, pesi_scelti: str
) -> dict[str, np.ndarray]:
    """Copia dei pesi giudicati in validazione: medi o grezzi."""
    # `_network_weights` clona: senza copia le matrici puntano ai buffer della rete e il
    # ripristino dei pesi grezzi all'uscita dal contesto le sovrascriverebbe.
    with (
        media.applicata(network)
        if media is not None and pesi_scelti == "media_esponenziale"
        else contextlib.nullcontext()
    ):
        return _network_weights(network)


def avanza_campionatore(campionatore: Iterable[Any], epoche: int) -> None:
    """Porta il campionatore di train dove sarebbe dopo `epoche` epoche senza interruzioni."""
    # Ha un generatore suo, fuori dallo snapshot: senza avanzarlo una ripresa rivede le
    # finestre delle prime epoche (e con le chiavi ne ripete gli aumenti).
    for _ in range(epoche):
        for _ in campionatore:
            pass


def _salva_pesi_epoca(
    destinazione: Path, epoca: int, pesi: dict[str, np.ndarray], metadata: dict[str, Any]
) -> None:
    """Tiene i pesi delle ultime epoche per la media a fine corsa; le piu' vecchie si tolgono.

    Non ferma mai la corsa (si chiama dopo latest): un errore di disco si scrive e basta, una
    cartella vecchia che non si toglie (un file aperto: WinError 32) si ritenta la volta dopo.
    """
    cartella = destinazione / EPOCHE_NAME
    try:
        save_model(cartella / f"epoca_{epoca:03d}", pesi, metadata)
    except (OSError, PersistenceError) as errore:
        print(f"  pesi dell'epoca {epoca} non salvati in {cartella}: {errore}")
    salvate = sorted(item for item in cartella.glob("epoca_*") if item.is_dir())
    for vecchia in salvate[:-EPOCHE_TENUTE]:
        try:
            rimuovi_cartella(vecchia)
        except OSError as errore:
            print(f"  {vecchia} non tolta, si ritenta all'epoca dopo: {errore}")


def stato_del_migliore(
    cartella: Path,
    epoca: int,
    epoca_migliore: int,
    perdita: float,
    chiave: str = "val_loss",
    ammessi: tuple[str, ...] = (),
) -> str:
    """Il migliore in `cartella` contro lo stato di una ripresa salvato all'epoca `epoca`, che
    dichiara la migliore `epoca_migliore` con `perdita` alla voce `chiave` dei metadati.

    "coerente" se e' quello. Le cadute fra il salvataggio del migliore e quello dello stato, se in
    `ammessi`: "indietro", manca o e' precedente e la migliore dichiarata e' `epoca` (migliore
    salvato dopo lo stato); "avanti", e' dell'epoca dopo con una perdita minore (salvato prima).
    Errore negli altri casi: la ripresa sovrascriverebbe un migliore che lo stato non conosce.
    """
    try:
        metadati: dict[str, Any] | None = load_metadata(cartella)
    except (OSError, PersistenceError):
        metadati = None
    salvata = None if metadati is None else metadati.get("epoch")
    valore = None if metadati is None else metadati.get(chiave)
    if metadati is not None and (salvata, valore) == (epoca_migliore, perdita):
        return "coerente"
    stato = None
    if epoca_migliore == epoca and (
        salvata is None or (isinstance(salvata, int) and salvata < epoca)
    ):
        stato = "indietro"
    elif salvata == epoca + 1 and isinstance(valore, float) and valore < perdita:
        stato = "avanti"
    if stato in ammessi:
        return stato
    trovato = "assente" if metadati is None else f"l'epoca {salvata} ({chiave} {valore})"
    raise TrainingError(
        f"In {cartella} il migliore e' {trovato}, lo stato di latest all'epoca {epoca} dichiara "
        f"l'epoca {epoca_migliore} ({chiave} {perdita}): la ripresa non sceglie da sola. "
        "Rimettere il migliore dichiarato o spostare la cartella."
    )


def _save_latest_checkpoint(
    latest: Path,
    network: torch.nn.Module,
    metadata: dict[str, Any],
    *,
    epoch: int,
    best_epoch: int,
    best_val_loss: float,
    history: list[EpochRecord],
    completed: bool,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    media: MediaEsponenziale | None,
    dispositivo: torch.device | None = None,
) -> None:
    """Salva i pesi correnti e lo stato necessario a riprendere la corsa, in una generazione
    sola: una ripresa li trova tutti nuovi o tutti vecchi, mai pesi e stato di epoche diverse."""
    stato = contenuti_dello_stato(
        epoch=epoch,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        history=[asdict(record) for record in history],
        completed=completed,
        optimizer=optimizer,
        scheduler=scheduler,
        media=media,
        dispositivo=dispositivo,
    )
    salva_generazione(
        latest,
        {
            WEIGHTS_NAME: pesi_in_byte(_network_weights(network)),
            METADATA_NAME: metadati_in_byte(metadata),
            **stato,
        },
    )


def _salva_parziale(
    cartella: Path,
    network: torch.nn.Module,
    metadata: dict[str, Any],
    *,
    passi_fatti: int,
    perdite_passo: list[list[float]],
    nomi_componenti: list[str],
    epoch: int,
    best_epoch: int,
    best_val_loss: float | None,
    history: list[EpochRecord],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    media: MediaEsponenziale | None,
    dispositivo: torch.device | None = None,
) -> None:
    """Snapshot dell'epoca `epoch` in corso dopo `passi_fatti` passi: latest piu' le perdite
    dei passi. Non ferma mai la corsa: senza snapshot una caduta riparte da latest."""
    try:
        stato = contenuti_dello_stato(
            epoch=epoch,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            history=[asdict(record) for record in history],
            completed=False,
            optimizer=optimizer,
            scheduler=scheduler,
            media=media,
            dispositivo=dispositivo,
            aggiunte={
                CHIAVE_PARZIALE: {
                    "passi_fatti": passi_fatti,
                    "perdite_passo": perdite_passo,
                    "nomi_componenti": nomi_componenti,
                }
            },
        )
        salva_generazione(
            cartella,
            {
                WEIGHTS_NAME: pesi_in_byte(_network_weights(network)),
                METADATA_NAME: metadati_in_byte(metadata),
                **stato,
            },
        )
    except (OSError, ValueError, PersistenceError) as errore:
        print(
            f"  snapshot a meta' dell'epoca {epoch} non salvato "
            f"({type(errore).__name__}: {errore}): si continua",
            flush=True,
        )


def _ripresa_parziale(
    cartella: Path,
    epoca: int,
    architettura: str,
    impronta: str,
    in_channels: int,
    passi_epoca: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any], tuple[int, list[list[float]], list[str]]] | None:
    """Pesi, stato e (passi, perdite, nomi) dello snapshot a meta' dell'epoca `epoca`, se e' di
    questa corsa; quello di un'epoca gia' chiusa o illeggibile si ignora e si riparte da latest.
    """
    if not cartella.exists():
        return None
    check_destination_free(cartella, architettura, impronta)
    try:
        pesi, metadati = load_model(cartella)
        stato = load_training_state(cartella)
    except (CheckpointError, PersistenceError) as errore:
        print(f"  snapshot a meta' epoca illeggibile ({errore}): si riparte da latest", flush=True)
        return None
    parziale = stato.get(CHIAVE_PARZIALE) or {}
    passi = parziale.get("passi_fatti")
    perdite = parziale.get("perdite_passo")
    if (
        stato.get("epoch") != epoca
        or metadati.get("epoch") != epoca
        or metadati.get("in_channels") != in_channels
        or not isinstance(passi, int)
        or not 0 < passi < passi_epoca
        or not isinstance(perdite, list)
        or len(perdite) != passi
    ):
        return None
    return pesi, stato, (passi, perdite, list(parziale.get("nomi_componenti", [])))


def _scrivi_avanzamento(percorso: Path, dati: dict[str, Any]) -> None:
    """Riscrive lo stato per il quadro; se OneDrive tiene bloccato il file salta un giro."""
    temporaneo = percorso.with_name(percorso.name + ".tmp")
    with contextlib.suppress(OSError):
        temporaneo.write_text(json.dumps(dati), encoding="utf-8")
        os.replace(temporaneo, percorso)


def train_fold(
    config: Config,
    fold: int,
    *,
    epochs: int | None = None,
    verbose: bool = True,
    resume: bool = False,
    recalculate_stats: bool = False,
    device: str = "auto",
    extend_from: Path | None = None,
    num_workers: int | None = None,
    solo_pesi_medi: bool = False,
) -> FoldResult:
    """Addestra un fold e salva il checkpoint migliore secondo la validazione.

    `extend_from` e' la cartella fold di un'altra corsa: pesi, ottimizzatore e cronologia
    ripartono dal suo `latest`, con passo costante, in una destinazione nuova, e le
    statistiche di normalizzazione sono le sue (non si ricalcolano).
    `num_workers` sostituisce quello in configurazione senza cambiarne l'impronta.
    `solo_pesi_medi` valida la media esponenziale dei pesi e non anche quelli grezzi: meta'
    del tempo di validazione, stesso addestramento, e anche qui l'impronta non cambia.
    """
    if solo_pesi_medi and config.training.ema_decay <= 0.0:
        raise TrainingError("Per validare i soli pesi medi serve ema_decay > 0")
    if resume and extend_from is not None:
        raise TrainingError("--resume e l'estensione da un'altra corsa si escludono")
    if recalculate_stats and extend_from is not None:
        raise TrainingError(
            "--ricalcola-statistiche e l'estensione si escludono: l'estensione usa le "
            "statistiche della corsa sorgente"
        )
    if extend_from is not None and extend_from.resolve() == fold_dir(config, fold).resolve():
        raise TrainingError("L'estensione deve scrivere in output diversi dalla corsa sorgente")
    if extend_from is not None and config.features.include_era5_globale:
        raise TrainingError(
            "L'estensione di una corsa con la griglia ERA5 globale non e' ancora implementata"
        )
    dispositivo = resolve_device(device)
    torch.manual_seed(config.training.seed + fold)
    np.random.seed(config.training.seed + fold)

    input_layout = InputLayout.from_config(config)
    output_layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)

    starts_train = sample_starts(config, fold, "train")
    starts_val = sample_starts(config, fold, "val")
    if not starts_train:
        raise TrainingError(
            f"Fold {fold}: nessuna finestra di train ammessa. Ingerire piu' mesi."
        )
    if not starts_val:
        raise TrainingError(
            f"Fold {fold}: nessuna finestra di validazione ammessa. Ingerire piu' mesi."
        )

    if extend_from is not None:
        stats = _statistiche_della_sorgente(extend_from, input_layout)
        if verbose:
            print(f"statistiche: della corsa da estendere ({extend_from})")
    else:
        stats = compute_fold_stats(
            config,
            input_layout,
            starts_train,
            fold=fold,
            recalculate=recalculate_stats,
            verbose=verbose,
        )
    crop = config.training.crop_size
    # Piu' ritagli per finestra ammortizzano la lettura, che e' il costo dominante
    # dell'accesso ai dati; il batch li consuma tutti insieme.
    crops = max(config.training.batch_size, 1)
    # Senza ritagli ne' gruppi ogni finestra si legge una volta: una seconda in cache (~0,3 GB
    # per processo con 567 canali) non verrebbe mai riletta.
    nessun_riuso = crop is None and crops == 1 and config.training.windows_per_batch == 1
    reader = build_reader(config, input_layout, cache_size=1 if nessun_riuso else None)
    if config.features.include_era5_globale:
        # Nessuna finestra si esclude: con lo store globale incompleto la corsa non parte, cosi'
        # addestramento e validazione restano quelli della corsa senza griglia globale.
        lettore_globale = reader.lettore_globale
        ingressi = config.windows.input_slots
        scoperte = lettore_globale.inizi_non_scritti([*starts_train, *starts_val], ingressi)
        if scoperte:
            raise TrainingError(
                f"Fold {fold}: {len(scoperte)} finestre su {len(starts_train) + len(starts_val)} "
                "hanno slot d'ingresso non ancora scritti nello store ERA5 globale (la prima "
                f"inizia il {reader.valid_time(scoperte[0]):%Y-%m-%d %H} UTC): aspettare la fine "
                "di scripts/scarica_era5_globale.py"
            )
        stats = unisci_statistiche(
            stats, statistiche_era5_globale(lettore_globale, training_slots(starts_train, ingressi))
        )

    differenze_ifs = None
    if config.training.aumento_differenze_ifs:
        differenze_ifs = LettoreDifferenzeIfs(
            config.differenze_ifs_path,
            lunghezza=config.windows.input_slots,
            forma=reader.shape,
            ore=config.time.slot_hours,
            variabili=config.training.differenze_ifs_variabili,
        )
    stato = tuple(
        dict.fromkeys(
            canale.source_variable
            for canale in input_layout.channels
            if canale.group == GROUP_STATE
        )
    )
    correzione_ifs = None
    if config.features.correzione_ifs_canali:
        correzione_ifs = CorrezioneMensileIfs(
            config.correzione_ifs_mensile_path, stato, reader.shape
        )
    lettore_val = reader
    if config.training.validazione_ingressi_ifs:
        globale_ifs = None
        if config.features.include_era5_globale:
            # Decisione dell'autore: con ingressi IFS anche la griglia globale riceve
            # analisi IFS, a 2 gradi come l'ERA5 globale; addestramento e controllo ERA5 no.
            globale_ifs = LettoreEra5Globale(
                config.ifs_globale_path, tempi_regionali=reader.lettore_globale.tempi
            )
            scoperte = globale_ifs.inizi_non_scritti(starts_val, config.windows.input_slots)
            if scoperte:
                raise TrainingError(
                    f"Fold {fold}: {len(scoperte)} finestre di validazione su {len(starts_val)} "
                    f"senza analisi IFS globali in tutti gli slot d'ingresso in "
                    f"{config.ifs_globale_path.name} (la prima inizia il "
                    f"{reader.valid_time(scoperte[0]):%Y-%m-%d %H} UTC)"
                )
        # Grezze con la correzione accanto, altrimenti corrette come in esercizio (A1).
        lettore_val = LettoreIngressiIfs(
            reader,
            config.ifs_store_path,
            stato,
            ingressi=config.windows.input_slots,
            correzione=None if correzione_ifs is not None else config.ifs_correction_path,
            globale=globale_ifs,
        )
        coperti = lettore_val.inizi_coperti(starts_val)
        if len(coperti) != len(starts_val):
            raise TrainingError(
                f"Fold {fold}: {len(starts_val) - len(coperti)} finestre di validazione su "
                f"{len(starts_val)} senza analisi IFS in tutti gli slot d'ingresso"
            )
    dataset_train = WeatherWindowDataset(
        config, input_layout, stats, starts_train, reader,
        crop_size=crop, crops_per_window=crops, seed=config.training.seed + fold,
        differenze_ifs=differenze_ifs, correzione_ifs=correzione_ifs,
    )
    dataset_val = WeatherWindowDataset(
        config, input_layout, stats, starts_val, lettore_val,
        crop_size=crop, crops_per_window=crops, seed=config.training.seed + 1000 + fold,
        # La validazione decide quale epoca conservare: se cambia il ritaglio a ogni
        # epoca, parte della decisione la prende il caso. Un salto osservato da 2,299 a
        # 0,976 fra due epoche consecutive era di questa natura, non apprendimento.
        deterministic_crops=True,
        correzione_ifs=correzione_ifs,
        ingressi_ifs=config.training.validazione_ingressi_ifs,
    )

    batch_per_epoca = max(1, config.training.samples_per_epoch // config.training.batch_size)
    operai = config.training.num_workers if num_workers is None else num_workers
    if num_workers and crop is not None:
        # Ogni operaio copia il generatore dei ritagli: cambierebbe i campioni visti.
        raise TrainingError("L'override dei worker richiede crop_size nullo")
    loader_train = make_loader(
        dataset_train, config.training.batch_size, shuffle=True,
        seed=config.training.seed + fold, max_batches=batch_per_epoca,
        num_workers=operai,
        windows_per_batch=config.training.windows_per_batch,
    )
    loader_val = make_loader(
        dataset_val, config.training.batch_size, shuffle=False,
        seed=config.training.seed, max_batches=max(1, batch_per_epoca // 4),
        # Nel processo principale la XPU restava ferma ~70% della validazione (05/11). I ritagli
        # deterministici rendono i batch indipendenti dal numero di operai; con un batch pronto
        # e una finestra in cache due operai costano ~1,5 GB (i 4 del 16/10 ne costavano ~9).
        num_workers=operai,
        windows_per_batch=config.training.windows_per_batch,
    )

    network = build_network(
        config, output_layout, input_layout.n_channels, input_layout=input_layout
    ).to(dispositivo)
    if config.training.channels_last:
        network = network.to(memory_format=torch.channels_last)
    criterion = CompositeLoss(
        output_layout,
        config.training.loss_weights,
        # Le durate reali degli slot: con 06/12/18 gli intervalli sono 6, 6 e 12 ore, e il
        # termine di tendenza senza questi rifiuta di costruirsi invece di dividere per un
        # intervallo sbagliato.
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    perdita_innesto = (
        PerditaInnesto(
            tuple(config.features.inca_bersagli),
            config.windows.output_slots,
            config.training.loss_weights.innesto,
            forma=config.training.loss_weights.gaussian_form,
            pesi=config.training.loss_weights.innesto_per_target,
        )
        if config.features.include_inca and config.features.inca_bersagli
        else None
    )
    # Risolto una volta qui: cercarlo a ogni lotto sarebbe una scansione del layout dentro
    # il ciclo di addestramento.
    canale_quota = input_layout.index_of("z") if "z" in input_layout.static_variables else None
    terra = terra_per_soglie(config, input_layout, stats)
    rumore_canali = maschera_rumore_ingresso(config, input_layout, dispositivo)
    optimizer = build_optimizer(
        network,
        kind=config.training.optimizer,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        heads=config.model.heads if config.training.muon_per_testa else None,
    )

    destinazione = fold_dir(config, fold)
    # Calcolata una volta: entra nella guardia e poi nei metadati, e le due devono essere lo
    # stesso numero, altrimenti la guardia proteggerebbe da qualcosa di diverso da cio' che
    # viene registrato.
    impronta = impronta_configurazione(config)
    tracciatura = provenienza(config)
    if resume:
        ricostruito = ricostruisci_record_estensione(config, destinazione, impronta)
        if ricostruito is not None and verbose:
            print(
                f"record dell'estensione ricostruito: migliore {ricostruito['migliore']['epoca']} "
                f"ereditato da {ricostruito['sorgente']}"
            )
    check_destination_free(destinazione, config.model.architecture, impronta)
    destinazione.mkdir(parents=True, exist_ok=True)
    write_table(stats.to_table(), NORM_STATS, destinazione)

    n_epoche = epochs if epochs is not None else config.training.epochs
    scheduler = build_scheduler(
        optimizer,
        config.training.lr_schedule,
        config.training.warmup_fraction,
        n_epoche * batch_per_epoca,
        pazienza=config.training.plateau_pazienza,
        riduzione=config.training.plateau_riduzione,
        minimo=config.training.plateau_minimo,
    )
    cronologia: list[EpochRecord] = []
    migliore = float("inf")
    epoca_migliore = -1
    pazienza = config.training.early_stopping_patience
    fermata_anticipata = False
    checkpoint = destinazione
    latest = destinazione / LATEST_NAME
    # Calcolata una volta sola: descrive i dati di questa corsa, che non cambiano
    # mentre la corsa e' in atto.
    impronta_dati = data_fingerprint(config, fold)

    if verbose:
        print(
            f"fold {fold}: {len(starts_train)} finestre di train, "
            f"{len(starts_val)} di validazione, {input_layout.n_channels} canali, "
            f"{network.n_parameters:,} parametri, device {dispositivo}, worker {operai}"
        )
        if solo_pesi_medi:
            print("validazione dei soli pesi medi")
        if differenze_ifs is not None:
            stagione = config.training.differenze_ifs_stagione_giorni
            probabilita = config.training.differenze_ifs_probabilita
            print(
                "aumento con le differenze IFS-ERA5: sequenze per ora UTC "
                f"{differenze_ifs.sequenze_per_ora}"
                + (f", della stessa stagione (sigma {stagione:g} giorni)" if stagione > 0 else "")
                + (f", nel {probabilita:.0%} delle finestre" if probabilita < 1.0 else "")
                + f", su {len(differenze_ifs.variabili)} variabili"
            )
        if correzione_ifs is not None:
            nome = config.correzione_ifs_mensile_path.name
            print(f"ingressi grezzi con la correzione accanto ({nome})")
        if config.features.include_era5_globale:
            pezzo = config.model.globale_interrogazioni_per_pezzo
            print(
                f"griglia ERA5 globale da {config.era5_globale_path.name}: token di "
                f"{config.model.globale_patch} celle da 2 gradi, chiavi raggruppate di "
                f"{config.model.globale_compressione}"
                + (f", ramo globale a pezzi di {pezzo} interrogazioni" if pezzo else "")
            )
        if config.training.validazione_ingressi_ifs:
            print(
                "validazione con le analisi IFS "
                + ("grezze" if correzione_ifs is not None else "corrette")
                + f" di {lettore_val.percorso_store.name}"
                + (
                    f" e la griglia globale da {config.ifs_globale_path.name}"
                    if config.features.include_era5_globale
                    else ""
                )
            )

    media = (
        MediaEsponenziale(network, config.training.ema_decay)
        if config.training.ema_decay > 0.0
        else None
    )

    start_epoch = 0
    ripresa_parziale: tuple[int, list[list[float]], list[str]] | None = None
    if resume:
        if latest.exists():
            try:
                check_destination_free(latest, config.model.architecture, impronta)
                latest_weights, latest_metadata = load_model(latest)
                snapshot = load_training_state(latest)
            except (CheckpointError, PersistenceError) as errore:
                raise TrainingError(f"Snapshot latest non utilizzabile: {errore}") from errore
            if latest_metadata.get("in_channels") != input_layout.n_channels:
                raise TrainingError(
                    f"Lo snapshot latest attende {latest_metadata.get('in_channels')} canali, "
                    f"la configurazione ne produce {input_layout.n_channels}"
                )
            verifica_piano_dei_canali(latest_metadata, input_layout)
            if snapshot.get("epoch") != latest_metadata.get("epoch"):
                raise TrainingError(
                    "Snapshot latest incoerente: l'epoca dei pesi non coincide "
                    "con quella dello stato runtime."
                )
            if snapshot.get("completed"):
                raise TrainingError(
                    "Lo snapshot latest appartiene a una corsa gia' completata; "
                    "rimuovere --resume per avviare una nuova corsa."
                )
            network.load_state_dict(
                {nome: torch.from_numpy(valori) for nome, valori in latest_weights.items()}
            )
            try:
                restore_training_state(
                    snapshot,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    media=media,
                    dispositivo=dispositivo,
                )
            except (CheckpointError, KeyError, ValueError, RuntimeError) as errore:
                raise TrainingError(
                    f"Stato runtime latest non ripristinabile: {errore}"
                ) from errore
            if media is not None:
                media.ombra = {nome: valore.to(dispositivo) for nome, valore in media.ombra.items()}
            cronologia = [EpochRecord(**record) for record in snapshot["history"]]
            # None dopo un cambio di perdita (scripts/cambia_perdita.py): il migliore arriva con
            # la prima validazione.
            senza_migliore = snapshot["best_val_loss"] is None
            migliore = math.inf if senza_migliore else float(snapshot["best_val_loss"])
            epoca_migliore = int(snapshot["best_epoch"])
            start_epoch = int(snapshot["epoch"]) + 1
            if start_epoch >= n_epoche:
                raise TrainingError(
                    f"Lo snapshot latest si ferma all'epoca {start_epoch - 1}, "
                    f"oltre il limite corrente di {n_epoche} epoche."
                )
            # Il migliore si salva prima di latest: una caduta fra i due lascia quello dell'epoca
            # dopo, con una perdita minore. Resta il riferimento, se no un'epoca peggiore lo
            # sovrascriverebbe.
            su_disco = None
            if not senza_migliore or (checkpoint / METADATA_NAME).exists():
                su_disco = stato_del_migliore(
                    checkpoint, start_epoch - 1, epoca_migliore, migliore, ammessi=("avanti",)
                )
            if su_disco == "avanti":
                epoca_migliore, migliore = start_epoch, float(load_metadata(checkpoint)["val_loss"])
                if verbose:
                    print(
                        f"  migliore {epoca_migliore} ({migliore:.4f}) salvato prima della caduta, "
                        "non in latest: resta il riferimento"
                    )
            if verbose:
                print(
                    f"  ripresa da epoca {start_epoch} con migliore {epoca_migliore} "
                    f"({migliore:.4f})"
                )
        trovato = _ripresa_parziale(
            destinazione / PARZIALE_NAME,
            start_epoch,
            config.model.architecture,
            impronta,
            input_layout.n_channels,
            len(loader_train),
        )
        if not latest.exists() and trovato is None:
            raise TrainingError(
                f"Nessuno snapshot latest da riprendere in {latest}. "
                "Avvia prima la corsa senza --resume."
            )
        if trovato is not None:
            pesi_parziali, stato_parziale, ripresa_parziale = trovato
            network.load_state_dict(
                {nome: torch.from_numpy(valori) for nome, valori in pesi_parziali.items()}
            )
            try:
                restore_training_state(
                    stato_parziale,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    media=media,
                    dispositivo=dispositivo,
                )
            except (CheckpointError, KeyError, ValueError, RuntimeError) as errore:
                raise TrainingError(
                    f"Stato dello snapshot a meta' epoca non ripristinabile: {errore}"
                ) from errore
            if media is not None:
                media.ombra = {
                    nome: valore.to(dispositivo) for nome, valore in media.ombra.items()
                }
            if verbose:
                print(
                    f"  ripresa a meta' dell'epoca {start_epoch}: {ripresa_parziale[0]} lotti "
                    "gia' fatti"
                )

    if extend_from is not None:
        if config.training.lr_schedule != "constant":
            raise TrainingError(
                "L'estensione richiede lr_schedule constant: un nuovo coseno ripartirebbe "
                "da un passo diverso da quello raggiunto dalla corsa sorgente."
            )
        try:
            pesi_sorgente, metadati_sorgente = load_model(extend_from / LATEST_NAME)
            stato_sorgente = load_training_state(extend_from / LATEST_NAME)
            pesi_migliori, metadati_migliori = load_model(extend_from)
        except (CheckpointError, PersistenceError, OSError) as errore:
            raise TrainingError(f"Corsa da estendere non utilizzabile: {errore}") from errore
        for metadati in (metadati_sorgente, metadati_migliori):
            if metadati.get("in_channels") != input_layout.n_channels:
                raise TrainingError(
                    f"La corsa da estendere attende {metadati.get('in_channels')} canali, "
                    f"la configurazione ne produce {input_layout.n_channels}"
                )
            verifica_piano_dei_canali(metadati, input_layout)
            if nome_architettura(metadati.get("architecture", "unet")) != (
                config.model.architecture
            ):
                raise TrainingError("La corsa da estendere usa un'altra architettura")
        network.load_state_dict(
            {nome: torch.from_numpy(valori) for nome, valori in pesi_sorgente.items()}
        )
        runtime = stato_sorgente["runtime"]
        optimizer.load_state_dict(runtime["optimizer"])
        for gruppo in optimizer.param_groups:
            gruppo["lr"] = config.training.learning_rate
        ripristina_generatori(runtime, dispositivo)
        if media is not None:
            media = MediaEsponenziale(network, config.training.ema_decay)
        cronologia = [EpochRecord(**record) for record in stato_sorgente["history"]]
        migliore = float(stato_sorgente["best_val_loss"])
        epoca_migliore = int(stato_sorgente["best_epoch"])
        start_epoch = int(stato_sorgente["epoch"]) + 1
        if start_epoch >= n_epoche:
            raise TrainingError(
                f"La corsa da estendere arriva all'epoca {start_epoch - 1}: "
                f"servono piu' di {n_epoche} epoche in configurazione."
            )
        # Il migliore della sorgente resta il riferimento finche' l'estensione non lo batte, con
        # la sua provenienza e il record che lo lega a questa corsa: la ripresa lo accetta anche
        # prima di un minimo nuovo (`migliore_ereditato`).
        record = {
            "sorgente": str(extend_from),
            "impronta_sorgente": (metadati_sorgente.get(CHIAVE_PROVENIENZA) or {}).get(
                "impronta_configurazione"
            ),
            "impronta_destinazione": impronta,
            "migliore": {
                "epoca": metadati_migliori.get("epoch"),
                "impronta": (metadati_migliori.get(CHIAVE_PROVENIENZA) or {}).get(
                    "impronta_configurazione"
                ),
            },
        }
        save_model(checkpoint, pesi_migliori, metadati_migliori | {CHIAVE_ESTENSIONE: record})
        if verbose:
            print(
                f"  estensione di {extend_from} da epoca {start_epoch}, "
                f"lr costante {config.training.learning_rate:g}, migliore {epoca_migliore} "
                f"({migliore:.4f})"
            )

    avanza_campionatore(loader_train.batch_sampler, start_epoch)
    if ripresa_parziale is not None:
        campionatore = loader_train.batch_sampler
        if not isinstance(campionatore, WindowBatchSampler):
            raise TrainingError("La ripresa a meta' epoca richiede WindowBatchSampler")
        campionatore.salta_lotti(ripresa_parziale[0])
    fasi = [("addestramento", len(loader_train))]
    if not solo_pesi_medi:
        fasi.append(("validazione", len(loader_val)))
    if media is not None:
        fasi.append(("validazione media", len(loader_val)))

    def avanzamento(epoca: int, fase: int) -> Callable[[int], None]:
        nome_fase, totale = fasi[fase]
        ultima = 0.0

        def segna(fatti: int) -> None:
            nonlocal ultima
            adesso = time.monotonic()
            if 1 < fatti < totale and adesso - ultima < AVANZAMENTO_OGNI_SECONDI:
                return
            ultima = adesso
            _scrivi_avanzamento(destinazione / AVANZAMENTO_NAME, {
                "epoca": epoca, "fase": nome_fase, "indice_fase": fase, "fatti": fatti,
                "totale": totale, "fasi": [{"nome": nome, "totale": n} for nome, n in fasi],
            })

        return segna

    def salva_parziale(epoca: int) -> Callable[[int, list[list[float]], list[str]], None]:
        def salva(passi: int, perdite: list[list[float]], nomi: list[str]) -> None:
            _salva_parziale(
                destinazione / PARZIALE_NAME,
                network,
                {
                    "in_channels": input_layout.n_channels,
                    "architecture": config.model.architecture,
                    "fold": fold,
                    "epoch": epoca,
                    "weights": "grezzi",
                    "channels": input_layout.describe(),
                    "outputs": output_layout.describe(),
                    "data": impronta_dati,
                    "checkpoint_kind": "parziale",
                    "completed": False,
                    CHIAVE_PROVENIENZA: tracciatura,
                },
                passi_fatti=passi,
                perdite_passo=perdite,
                nomi_componenti=nomi,
                epoch=epoca,
                best_epoch=epoca_migliore,
                # Nell'epoca 0 non c'e' ancora un migliore (inf) e il JSON non ammette valori
                # non finiti: senza questo lo snapshot fallirebbe in silenzio.
                best_val_loss=migliore if math.isfinite(migliore) else None,
                history=cronologia,
                optimizer=optimizer,
                scheduler=scheduler,
                media=media,
                dispositivo=dispositivo,
            )

        return salva

    for epoca in range(start_epoch, n_epoche):
        avvio = time.perf_counter()
        perdita_train, componenti = run_epoch(
            network, loader_train, criterion, optimizer,
            config.training.grad_clip_norm, output_layout, scheduler,
            channels_last=config.training.channels_last,
            media=media,
            rumore_ingresso=config.training.input_noise_std,
            canale_quota=canale_quota,
            device=dispositivo,
            maschera_rumore=rumore_canali,
            terra=terra,
            avanzamento=avanzamento(epoca, 0),
            innesto=perdita_innesto,
            parziale=salva_parziale(epoca),
            ripresa=ripresa_parziale if epoca == start_epoch else None,
        )
        if not solo_pesi_medi:
            perdita_val, componenti_val = run_epoch(
                network, loader_val, criterion, None, None, output_layout,
                channels_last=config.training.channels_last,
                canale_quota=canale_quota,
                readable_stats=stats,
                device=dispositivo,
                terra=terra,
                avanzamento=avanzamento(epoca, 1),
                innesto=perdita_innesto,
            )
        # I pesi medi vengono giudicati sulla stessa validazione dei pesi veri, e vince
        # chi ha il numero piu' basso. Cosi' la media non puo' peggiorare il risultato:
        # nel caso peggiore non viene scelta mai. `solo_pesi_medi` rinuncia a questo confronto.
        pesi_scelti = "grezzi"
        if media is not None:
            with media.applicata(network):
                perdita_media, componenti_media = run_epoch(
                    network, loader_val, criterion, None, None, output_layout,
                    channels_last=config.training.channels_last,
                    canale_quota=canale_quota,
                    readable_stats=stats,
                    device=dispositivo,
                    terra=terra,
                    avanzamento=avanzamento(epoca, len(fasi) - 1),
                    innesto=perdita_innesto,
                )
            if solo_pesi_medi or perdita_media < perdita_val:
                perdita_val = perdita_media
                # Anche la scomposizione deve venire dai pesi che hanno vinto, altrimenti
                # la somma dei termini registrati non tornerebbe con la perdita registrata.
                componenti_val = componenti_media
                pesi_scelti = "media_esponenziale"
        durata = time.perf_counter() - avvio

        cronologia.append(
            EpochRecord(
                epoch=epoca,
                train_loss=perdita_train,
                val_loss=perdita_val,
                seconds=durata,
                components=componenti,
                val_components=componenti_val,
            )
        )

        # Una perdita non finita non migliora mai il minimo corrente, quindi senza
        # questo controllo l'addestramento arriverebbe in fondo, non salverebbe alcun
        # checkpoint e non direbbe perche': il difetto si manifesterebbe molto piu'
        # tardi, come un file mancante durante la valutazione.
        if not math.isfinite(perdita_val) or not math.isfinite(perdita_train):
            raise TrainingError(
                f"Perdita non finita all'epoca {epoca} "
                f"(train {perdita_train}, validazione {perdita_val}): "
                "l'addestramento non puo' proseguire. Cause tipiche sono slot mancanti "
                "dentro la finestra, statistiche di normalizzazione degeneri o un passo "
                "di apprendimento troppo grande."
            )

        if perdita_val < migliore:
            migliore = perdita_val
            epoca_migliore = epoca
            # Si salvano i pesi che hanno prodotto `perdita_val`, non quelli correnti:
            # salvare gli altri renderebbe il checkpoint diverso dal numero con cui e'
            # stato scelto, che e' il modo piu' silenzioso di mentire a se stessi.
            pesi = _pesi_scelti(network, media, pesi_scelti)
            save_model(
                checkpoint,
                pesi,
                {
                    "in_channels": input_layout.n_channels,
                    "architecture": config.model.architecture,
                    "fold": fold,
                    "epoch": epoca,
                    "val_loss": perdita_val,
                    "weights": pesi_scelti,
                    "channels": input_layout.describe(),
                    "outputs": output_layout.describe(),
                    "data": impronta_dati,
                    "checkpoint_kind": "best",
                    CHIAVE_PROVENIENZA: tracciatura,
                },
            )

        if verbose:
            marcatore = " *" if epoca == epoca_migliore else ""
            origine = " (media)" if pesi_scelti == "media_esponenziale" else ""
            metriche_leggibili = []
            if "t2m_mae_celsius" in componenti_val:
                metriche_leggibili.append(
                    f"mae {componenti_val['t2m_mae_celsius']:.3f} C"
                )
                metriche_leggibili.append(
                    f"smape {componenti_val['t2m_smape_percent']:.2f}%"
                )
            if "tcc_mae_percentage_points" in componenti_val:
                metriche_leggibili.append(
                    f"tcc-mae {componenti_val['tcc_mae_percentage_points']:.2f} pp"
                )
                metriche_leggibili.append(
                    f"tcc-oob {componenti_val['tcc_out_of_bounds_percent']:.2f}%"
                )
            if "wind_speed_mae_m_s" in componenti_val:
                metriche_leggibili.append(
                    f"wind-mae {componenti_val['wind_speed_mae_m_s']:.2f} m/s"
                )
            for nome, etichetta, unita in (
                ("tp_brier", "tp-brier", ""),
                ("tp_amount_mae_mm", "tp-mae-wet", " mm"),
                ("sf_fraction_mae", "sf-fraction-mae", ""),
            ):
                if f"{nome}_count" in componenti_val:
                    punti = int(componenti_val[f"{nome}_count"])
                    valore = f"{componenti_val[nome]:.4f}{unita}" if punti else "n/a"
                    metriche_leggibili.append(f"{etichetta} {valore} (n={punti})")
            metriche = "" if not metriche_leggibili else "  " + "  ".join(metriche_leggibili)
            print(
                f"  epoca {epoca:3d}  train_loss {perdita_train:8.4f}  "
                f"val_loss {perdita_val:8.4f}{origine}{metriche}  {durata:6.1f} s{marcatore}"
            )

        # Prima dello snapshot latest: livello e contatori del plateau ripartono con --resume.
        livello = riduci_su_plateau(scheduler, perdita_val)
        if livello is not None and verbose:
            print(
                f"  passo ridotto a {livello:g} volte il pieno "
                f"({livello * config.training.learning_rate:.3g}) dopo "
                f"{config.training.plateau_pazienza} epoche senza miglioramento"
            )

        # Dopo il minimo della validazione le epoche non possono piu' produrre un
        # checkpoint, perche' si salva solo quando la validazione migliora: continuare
        # spende tempo su pesi che verranno scartati. La pazienza serve a distinguere il
        # rumore di un'epoca dal peggioramento sistematico del sovradattamento.
        epoche_senza_miglioramento = epoca - epoca_migliore
        deve_fermarsi_ora = deve_fermarsi(epoca, epoca_migliore, pazienza)
        _save_latest_checkpoint(
            latest,
            network,
            {
                "in_channels": input_layout.n_channels,
                "architecture": config.model.architecture,
                "fold": fold,
                "epoch": epoca,
                "val_loss": perdita_val,
                "weights": "grezzi",
                "channels": input_layout.describe(),
                "outputs": output_layout.describe(),
                "data": impronta_dati,
                "checkpoint_kind": "latest",
                "completed": deve_fermarsi_ora or epoca == n_epoche - 1,
                CHIAVE_PROVENIENZA: tracciatura,
            },
            epoch=epoca,
            best_epoch=epoca_migliore,
            best_val_loss=migliore,
            history=cronologia,
            completed=deve_fermarsi_ora or epoca == n_epoche - 1,
            optimizer=optimizer,
            scheduler=scheduler,
            media=media,
            dispositivo=dispositivo,
        )
        # Dopo latest: i pesi per la media di fine corsa non possono far perdere l'epoca.
        _salva_pesi_epoca(
            destinazione,
            epoca,
            _pesi_scelti(network, media, pesi_scelti),
            {
                "in_channels": input_layout.n_channels,
                "architecture": config.model.architecture,
                "fold": fold,
                "epoch": epoca,
                "val_loss": perdita_val,
                "weights": pesi_scelti,
                "channels": input_layout.describe(),
                "outputs": output_layout.describe(),
                "data": impronta_dati,
                "checkpoint_kind": "epoch",
                CHIAVE_PROVENIENZA: tracciatura,
            },
        )
        if deve_fermarsi_ora:
            fermata_anticipata = True
            if verbose:
                print(
                    f"  arresto anticipato: {epoche_senza_miglioramento} epoche senza "
                    f"miglioramento (pazienza {pazienza}); il migliore resta l'epoca "
                    f"{epoca_migliore} con {migliore:.4f}"
                )
            break

    (destinazione / HISTORY_NAME).write_text(
        json.dumps([asdict(record) for record in cronologia], indent=2),
        encoding="utf-8",
    )

    return FoldResult(
        fold=fold,
        best_epoch=epoca_migliore,
        best_val_loss=migliore,
        checkpoint=checkpoint,
        history=cronologia,
        stopped_early=fermata_anticipata,
    )


def verifica_piano_dei_canali(
    metadati: dict[str, Any], input_layout: InputLayout
) -> None:
    """Confronta i nomi dei canali salvati con quelli che la configurazione produce.

    I checkpoint piu' vecchi non registrano il piano: in quel caso non si puo' verificare
    nulla e non si finge il contrario, si passa oltre. Con il piano presente, la prima
    differenza ferma il caricamento e viene detta per nome, perche' "canale 137 diverso"
    non aiuta nessuno.
    """
    salvati = metadati.get("channels")
    if not salvati:
        return

    attesi = [canale.name for canale in input_layout.channels]
    trovati = [str(voce["name"]) for voce in salvati]
    if trovati == attesi:
        return

    differenze = [
        f"posizione {indice}: il checkpoint ha {trovato!r}, la configurazione {atteso!r}"
        for indice, (trovato, atteso) in enumerate(zip(trovati, attesi, strict=False))
        if trovato != atteso
    ]
    if not differenze:
        differenze = [
            f"il checkpoint elenca {len(trovati)} canali, la configurazione {len(attesi)}"
        ]
    raise TrainingError(
        "Il piano dei canali del checkpoint non corrisponde alla configurazione. "
        + differenze[0]
        + (f" (e altre {len(differenze) - 1} differenze)" if len(differenze) > 1 else "")
    )


def load_checkpoint(
    config: Config, fold: int
) -> tuple[DeepWeatherNet, NormStats, InputLayout, OutputLayout]:
    """Ricostruisce rete e normalizzazione salvate per un fold.

    Il controllo sul solo *numero* di canali non basta: due configurazioni diverse possono
    produrne quanti ne produce il checkpoint mettendoci dentro grandezze diverse, e in quel
    caso la rete gira e restituisce numeri plausibili e sbagliati, che e' il guasto peggiore
    perche' non si annuncia. Per questo si confrontano anche i nomi, uno per uno.
    """
    from dwf.tables import read_table

    destinazione = fold_dir(config, fold)
    input_layout = InputLayout.from_config(config)
    output_layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    try:
        pesi, metadati = load_model(destinazione)
    except PersistenceError as errore:
        raise TrainingError(str(errore)) from errore

    if metadati["in_channels"] != input_layout.n_channels:
        raise TrainingError(
            f"Il checkpoint attende {metadati['in_channels']} canali, la configurazione "
            f"ne produce {input_layout.n_channels}: configurazione e modello non "
            f"corrispondono"
        )
    verifica_piano_dei_canali(metadati, input_layout)

    # I checkpoint scritti prima che esistesse la scelta dell'architettura non hanno la
    # chiave: allora ne esisteva una sola, quindi l'assenza identifica `unet`.
    architettura_salvata = nome_architettura(metadati.get("architecture", "unet"))
    if architettura_salvata != config.model.architecture:
        raise TrainingError(
            f"Il checkpoint e' stato addestrato con l'architettura "
            f"{architettura_salvata!r}, la configurazione chiede "
            f"{config.model.architecture!r}: i pesi non sono compatibili"
        )

    network = build_network(
        config, output_layout, input_layout.n_channels, input_layout=input_layout
    )
    network.load_state_dict(
        {nome: torch.from_numpy(valori) for nome, valori in pesi.items()}
    )
    network.eval()

    stats = NormStats.from_table(read_table(NORM_STATS, destinazione))
    return network, stats, input_layout, output_layout


__all__ = [

    "EpochRecord",
    "FoldResult",
    "TrainingError",
    "build_network",
    "compute_fold_stats",
    "fold_dir",
    "load_checkpoint",
    "resolve_device",
    "run_epoch",
    "t2m_readable_metrics",
    "train_fold",
    "training_slots",
]
