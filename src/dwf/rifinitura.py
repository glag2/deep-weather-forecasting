"""Rifinitura di un modello addestrato su ERA5 con gli ingressi che vedra' in esercizio.

Pesi e statistiche di normalizzazione vengono dalla corsa sorgente; i campioni sono un misto
di finestre con ingressi IFS corretti (A1) e finestre ERA5 da tutto il train del fold, cosi'
la rete impara gli ingressi veri senza dimenticare gli inverni che solo ERA5 copre. La
validazione usa le finestre di validazione del fold con ingressi IFS, e il punto di partenza
e' la sorgente stessa: se la rifinitura non la batte, il modello salvato resta la sorgente.

Uso:
    python scripts/rifinisci_modello.py --config configs/h_6h_rif_f0.yaml --fold 94
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from dwf.config import Config
from dwf.data.dataset import (
    WeatherWindowDataset,
    build_reader,
    data_fingerprint,
    sample_starts,
    split_bounds,
    usable_mask,
)
from dwf.data.features import InputLayout
from dwf.data.ingressi_ifs import LettoreIngressiIfs
from dwf.models.losses import CompositeLoss
from dwf.optim import MediaEsponenziale, build_optimizer
from dwf.persistence import rimuovi_cartella, save_model
from dwf.provenienza import CHIAVE_PROVENIENZA, provenienza
from dwf.tables import NORM_STATS, write_table
from dwf.train import (
    HISTORY_NAME,
    LATEST_NAME,
    EpochRecord,
    TrainingError,
    _pesi_scelti,
    _save_latest_checkpoint,
    build_scheduler,
    deve_fermarsi,
    fold_dir,
    frequenze_soglie,
    load_checkpoint,
    make_loader,
    maschera_rumore_ingresso,
    resolve_device,
    riduci_su_plateau,
    run_epoch,
    terra_per_soglie,
)

# Presente finche' la rifinitura non finisce: una cartella con questo segno e' un tentativo
# interrotto e si puo' ricominciare da capo.
SEGNO_IN_CORSO = ".rifinitura_in_corso"
MESI_INVERNALI = frozenset({11, 12, 1, 2, 3, 4})


class CampioniMisti(Dataset):
    """Indici bassi: finestre IFS; indici alti: finestre ERA5 estratte a caso dal train.

    Espone `starts`, `crops_per_window` e `window_block` come `WeatherWindowDataset`, cosi'
    lo stesso campionatore a finestre lo percorre; la quota IFS decide quanti indici ERA5.
    """

    def __init__(
        self, ifs: WeatherWindowDataset, era5: WeatherWindowDataset, quota_ifs: float, seed: int
    ) -> None:
        if not 0.0 < quota_ifs <= 1.0:
            raise TrainingError(f"quota_ifs deve stare in (0, 1]: {quota_ifs}")
        self.ifs = ifs
        self.era5 = era5
        totale = math.ceil(len(ifs) / quota_ifs)
        self.starts = list(range(totale))
        self.crops_per_window = 1
        self.window_block = 1
        self._seme = seed
        self._chiamate = 0

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, indice: int) -> dict[str, torch.Tensor]:
        if indice < len(self.ifs):
            return self.ifs[indice]
        # Seme per indice e chiamata: ogni epoca pesca finestre ERA5 diverse.
        self._chiamate += 1
        generatore = np.random.default_rng((self._seme, indice, self._chiamate))
        return self.era5[int(generatore.integers(0, len(self.era5)))]


def inizi_rifinitura(
    config: Config, fold: int, lettore: LettoreIngressiIfs, peso_inverno: int
) -> tuple[list[int], list[int]]:
    """Inizi IFS di addestramento (inverni ripetuti `peso_inverno` volte) e di validazione.

    Addestramento: ogni finestra con ingressi IFS e bersagli ERA5 completi che resti a
    `gap_slots` dal blocco di validazione del fold; validazione: le finestre del fold coperte.
    """
    ingressi = config.windows.input_slots
    totale = ingressi + config.windows.output_slots
    utilizzabili = usable_mask(config)
    confini = split_bounds(config, fold, "val")
    if confini is None:
        raise TrainingError(f"Fold {fold}: nessun blocco di validazione")
    escluso_da = confini[0] - config.split.gap_slots
    escluso_a = confini[1] + config.split.gap_slots
    candidati = [
        inizio
        for inizio in range(0, utilizzabili.size - totale + 1)
        if (inizio + totale <= escluso_da or inizio >= escluso_a)
        and bool(utilizzabili[inizio : inizio + totale].all())
    ]
    coperti = lettore.inizi_coperti(candidati)
    pesati: list[int] = []
    for inizio in coperti:
        mese = lettore.valid_time(inizio + ingressi - 1).month
        pesati.extend([inizio] * (peso_inverno if mese in MESI_INVERNALI else 1))
    validazione = lettore.inizi_coperti(sample_starts(config, fold, "val"))
    return pesati, validazione


def _variabili_ifs(config: Config, layout: InputLayout) -> list[str]:
    escluse = set(config.features.exclude_input_variables)
    return [nome for nome in layout.dynamic_variables if nome not in escluse]


def _completata(destinazione: Path) -> bool:
    metadati = destinazione / LATEST_NAME / "metadata.json"
    if not metadati.exists():
        return False
    return bool(json.loads(metadati.read_text(encoding="utf-8")).get("completed"))


def rifinisci_fold(
    config: Config,
    fold: int,
    *,
    device: str = "auto",
    num_workers: int | None = None,
    verbose: bool = True,
) -> Path:
    """Rifinisce la corsa sorgente dichiarata in `config.rifinitura` e salva in `fold_dir`."""
    parametri = config.rifinitura
    if parametri is None:
        raise TrainingError("La configurazione non ha la sezione `rifinitura`")
    destinazione = fold_dir(config, fold)
    if _completata(destinazione):
        if verbose:
            print(f"rifinitura gia' completata in {destinazione}")
        return destinazione
    if (destinazione / SEGNO_IN_CORSO).exists():
        rimuovi_cartella(destinazione)
    elif destinazione.exists() and any(destinazione.iterdir()):
        raise TrainingError(f"{destinazione} contiene gia' altro: non la sovrascrivo")
    destinazione.mkdir(parents=True, exist_ok=True)
    (destinazione / SEGNO_IN_CORSO).write_text("", encoding="utf-8")

    sorgente_config = Config.load(
        config.project_root / parametri.sorgente, project_root=config.project_root
    )
    network, stats, layout_sorgente, output_layout = load_checkpoint(sorgente_config, fold)
    input_layout = InputLayout.from_config(config)
    if input_layout.describe() != layout_sorgente.describe():
        raise TrainingError("La rifinitura deve avere gli stessi canali d'ingresso della sorgente")
    dispositivo = resolve_device(device)
    torch.manual_seed(config.training.seed + fold)
    network = network.to(dispositivo)
    network.train()
    if config.training.channels_last:
        network = network.to(memory_format=torch.channels_last)

    lettore_ifs = LettoreIngressiIfs(
        build_reader(config, input_layout),
        config.ifs_store_path,
        _variabili_ifs(config, input_layout),
        ingressi=config.windows.input_slots,
        correzione=config.ifs_correction_path,
    )
    inizi_ifs, inizi_val = inizi_rifinitura(config, fold, lettore_ifs, parametri.peso_inverno)
    if not inizi_ifs or not inizi_val:
        raise TrainingError(
            f"Finestre IFS insufficienti: {len(inizi_ifs)} di train, {len(inizi_val)} di val"
        )
    seme = config.training.seed + fold
    dataset_ifs = WeatherWindowDataset(
        config, input_layout, stats, inizi_ifs, lettore_ifs, seed=seme
    )
    dataset_era5 = WeatherWindowDataset(
        config, input_layout, stats, sample_starts(config, fold, "train"),
        build_reader(config, input_layout), seed=seme + 1,
    )
    dataset_train = CampioniMisti(dataset_ifs, dataset_era5, parametri.quota_ifs, seme)
    dataset_val = WeatherWindowDataset(
        config, input_layout, stats, inizi_val, lettore_ifs,
        seed=seme + 1000, deterministic_crops=True,
    )
    operai = config.training.num_workers if num_workers is None else num_workers
    batch_per_epoca = max(1, config.training.samples_per_epoch // config.training.batch_size)
    loader_train = make_loader(
        dataset_train, config.training.batch_size, shuffle=True, seed=seme,
        max_batches=batch_per_epoca, num_workers=operai,
    )
    loader_val = make_loader(
        dataset_val, config.training.batch_size, shuffle=False, seed=config.training.seed,
        max_batches=max(1, batch_per_epoca // 4), num_workers=0,
    )

    criterion = CompositeLoss(
        output_layout,
        config.training.loss_weights,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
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
    n_epoche = config.training.epochs
    scheduler = build_scheduler(
        optimizer, config.training.lr_schedule, config.training.warmup_fraction,
        n_epoche * batch_per_epoca,
        pazienza=config.training.plateau_pazienza,
        riduzione=config.training.plateau_riduzione,
        minimo=config.training.plateau_minimo,
    )
    media = (
        MediaEsponenziale(network, config.training.ema_decay)
        if config.training.ema_decay > 0.0
        else None
    )
    write_table(stats.to_table(), NORM_STATS, destinazione)
    impronta_dati = data_fingerprint(config, fold)
    tracciatura = provenienza(config)

    def metadati(epoca: int, perdita: float, pesi: str, tipo: str) -> dict[str, Any]:
        return {
            "in_channels": input_layout.n_channels,
            "architecture": config.model.architecture,
            "fold": fold,
            "epoch": epoca,
            "val_loss": perdita,
            "weights": pesi,
            "channels": input_layout.describe(),
            "outputs": output_layout.describe(),
            "data": impronta_dati,
            "checkpoint_kind": tipo,
            "rifinitura_di": str(fold_dir(sorgente_config, fold)),
            CHIAVE_PROVENIENZA: tracciatura,
        }

    def valida() -> tuple[float, dict[str, float]]:
        return run_epoch(
            network, loader_val, criterion, None, None, output_layout,
            channels_last=config.training.channels_last, canale_quota=canale_quota,
            readable_stats=stats, device=dispositivo, terra=terra,
        )

    # Il riferimento da battere e' la sorgente stessa sugli ingressi IFS: epoca -1.
    migliore, _ = valida()
    epoca_migliore = -1
    save_model(destinazione, _pesi_scelti(network, None, "grezzi"),
               metadati(-1, migliore, "sorgente", "best"))
    if verbose:
        print(
            f"rifinitura fold {fold}: {len(inizi_ifs)} finestre IFS (inverni x"
            f"{parametri.peso_inverno}), quota IFS {parametri.quota_ifs:g}, "
            f"{len(inizi_val)} di validazione IFS; sorgente sugli ingressi IFS: {migliore:.4f}"
        )

    cronologia: list[EpochRecord] = []
    pazienza = config.training.early_stopping_patience
    for epoca in range(n_epoche):
        avvio = time.perf_counter()
        perdita_train, componenti = run_epoch(
            network, loader_train, criterion, optimizer,
            config.training.grad_clip_norm, output_layout, scheduler,
            channels_last=config.training.channels_last, media=media,
            rumore_ingresso=config.training.input_noise_std, canale_quota=canale_quota,
            readable_stats=stats, device=dispositivo, maschera_rumore=rumore_canali,
            terra=terra,
        )
        perdita_val, componenti_val = valida()
        pesi_scelti = "grezzi"
        if media is not None:
            with media.applicata(network):
                perdita_media, componenti_media = valida()
            if perdita_media < perdita_val:
                perdita_val, componenti_val = perdita_media, componenti_media
                pesi_scelti = "media_esponenziale"
        if not math.isfinite(perdita_val) or not math.isfinite(perdita_train):
            raise TrainingError(f"Perdita non finita all'epoca {epoca} della rifinitura")
        cronologia.append(
            EpochRecord(epoca, perdita_train, perdita_val, time.perf_counter() - avvio,
                        componenti, componenti_val)
        )
        if perdita_val < migliore:
            migliore, epoca_migliore = perdita_val, epoca
            save_model(destinazione, _pesi_scelti(network, media, pesi_scelti),
                       metadati(epoca, perdita_val, pesi_scelti, "best"))
        riduci_su_plateau(scheduler, perdita_val)
        fine = deve_fermarsi(epoca, epoca_migliore, pazienza) or epoca == n_epoche - 1
        _save_latest_checkpoint(
            destinazione / LATEST_NAME, network,
            {**metadati(epoca, perdita_val, "grezzi", "latest"), "completed": fine},
            epoch=epoca, best_epoch=epoca_migliore, best_val_loss=migliore,
            history=cronologia, completed=fine, optimizer=optimizer, scheduler=scheduler,
            media=media,
        )
        if verbose:
            marcatore = " *" if epoca == epoca_migliore else ""
            origine = " (media)" if pesi_scelti == "media_esponenziale" else ""
            print(
                f"  epoca {epoca:3d}  train_loss {perdita_train:8.4f}  "
                f"val_loss {perdita_val:8.4f}{origine}  {cronologia[-1].seconds:6.1f} s{marcatore}"
            )
        if fine:
            break

    (destinazione / HISTORY_NAME).write_text(
        json.dumps([asdict(record) for record in cronologia], indent=2), encoding="utf-8"
    )
    (destinazione / SEGNO_IN_CORSO).unlink()
    if verbose:
        esito = (
            "sorgente (nessun miglioramento)" if epoca_migliore < 0 else f"epoca {epoca_migliore}"
        )
        print(
            f"rifinitura finita: migliore {esito}, validazione IFS {migliore:.4f} "
            f"-> {destinazione}"
        )
    return destinazione


__all__ = ["SEGNO_IN_CORSO", "CampioniMisti", "inizi_rifinitura", "rifinisci_fold"]
