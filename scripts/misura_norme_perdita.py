"""Misura come evolvono le norme dei gradienti dei termini della perdita durante l'addestramento.

Il problema che risolve. Per scegliere il peso di un termine ausiliario serve sapere quanto
gradiente produce rispetto al termine principale. Misurandolo in un solo istante si ottiene un
numero che non regge: fra l'inizializzazione e un checkpoint addestrato la somma di riferimento
e' passata da 5,66 a 74,39, un fattore 13, perche' la testa della deviazione standard si
affila e la verosimiglianza gaussiana produce gradienti sempre piu' grandi. Un peso scelto
all'inizio rende il termine invisibile dopo poche epoche; uno scelto alla fine lo rende
dominante all'inizio, quando il modello e' ancora instabile.

Questo strumento misura la traiettoria: allena davvero, e a intervalli regolari calcola la
norma L2 del gradiente di ogni componente preso da solo. I termini in misura hanno tutti peso
1, cosi' le norme sono confrontabili; l'addestramento invece e' guidato dai pesi della
configurazione, quindi i termini in prova non influenzano la traiettoria che si sta misurando.

Non salva checkpoint e non tocca `models/`: scrive un solo file di misure.

Uso:
    python scripts/misura_norme_perdita.py --config configs/esteso.yaml --passi 120 --ogni 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dwf.config import Config
from dwf.data.dataset import (
    WeatherWindowDataset,
    build_reader,
    sample_starts,
    split_baselines,
)
from dwf.data.features import InputLayout
from dwf.models.heads import OutputLayout
from dwf.models.losses import KEY_ELEVATION, KEY_START_SLOT, CompositeLoss
from dwf.train import (
    KEY_FEATURES,
    KEY_SLOT,
    build_network,
    build_optimizer,
    compute_fold_stats,
    make_loader,
)

RADICE = Path(__file__).resolve().parents[1]

# I termini per cui serve il peso. Vengono misurati a peso 1 indipendentemente da come sono
# configurati, perche' a peso 0 la perdita non li calcola affatto.
TERMINI_IN_PROVA = ("gradient", "tendency", "water_budget", "elevation_bias")


def norma_del_gradiente(perdita: torch.Tensor, parametri: list[torch.nn.Parameter]) -> float:
    """Norma L2 del gradiente di `perdita` su tutti i parametri, senza accumularlo.

    `retain_graph` serve perche' lo stesso grafo viene percorso una volta per componente.
    """
    gradienti = torch.autograd.grad(
        perdita, parametri, retain_graph=True, allow_unused=True
    )
    quadrato = 0.0
    for g in gradienti:
        if g is not None:
            quadrato += float(g.detach().pow(2).sum())
    return quadrato**0.5


def accumula(deposito: dict[str, list[float]], nome: str, valore: float) -> None:
    """Aggiunge una misura alla lista del suo nome, creandola se serve."""
    deposito.setdefault(nome, []).append(valore)


def main() -> int:
    analizzatore = argparse.ArgumentParser(description=__doc__)
    analizzatore.add_argument("--config", type=Path, default=RADICE / "configs/esteso.yaml")
    analizzatore.add_argument("--fold", type=int, default=0)
    analizzatore.add_argument("--passi", type=int, default=120, help="passi di ottimizzazione")
    analizzatore.add_argument("--ogni", type=int, default=20, help="intervallo fra le misure")
    analizzatore.add_argument(
        "--lotti-per-misura",
        type=int,
        default=6,
        help=(
            "quanti lotti mediare a ogni punto di misura. Con uno solo la misura e' inutile: "
            "fra due lotti consecutivi la quota di tp_water_budget e' passata da 6,96%% a "
            "2,72%%, quindi il rumore di campionamento supera la deriva che si vuole misurare"
        ),
    )
    analizzatore.add_argument(
        "--uscita", type=Path, default=RADICE / "logs/norme_perdita.json"
    )
    argomenti = analizzatore.parse_args()

    config = Config.load(argomenti.config, project_root=RADICE)
    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)

    input_layout = InputLayout.from_config(config)
    output_layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    starts = sample_starts(config, argomenti.fold, "train")
    stats = compute_fold_stats(config, input_layout, starts)
    reader = build_reader(config, input_layout)

    dataset = WeatherWindowDataset(
        config, input_layout, stats, starts, reader,
        crop_size=config.training.crop_size,
        crops_per_window=max(config.training.batch_size, 1),
        seed=config.training.seed + argomenti.fold,
    )
    loader = make_loader(
        dataset, config.training.batch_size, shuffle=True,
        seed=config.training.seed + argomenti.fold, max_batches=argomenti.passi,
        num_workers=config.training.num_workers,
        windows_per_batch=config.training.windows_per_batch,
    )

    rete = build_network(config, output_layout, input_layout.n_channels)
    if config.training.channels_last:
        rete = rete.to(memory_format=torch.channels_last)
    parametri = [p for p in rete.parameters() if p.requires_grad]

    # Guida: i pesi della configurazione. I termini in prova restano come sono configurati
    # (di norma 0), quindi non influenzano la traiettoria che stiamo misurando.
    perdita_guida = CompositeLoss(
        output_layout, config.training.loss_weights,
        slot_hours=config.time.slot_hours, input_slots=config.windows.input_slots,
    )
    # Misura: tutti i termini a 1, cosi' le norme sono confrontabili fra loro.
    pesi_unitari = config.training.loss_weights.model_copy(
        update={nome: 1.0 for nome in TERMINI_IN_PROVA}
    )
    perdita_misura = CompositeLoss(
        output_layout, pesi_unitari,
        slot_hours=config.time.slot_hours, input_slots=config.windows.input_slots,
    )

    ottimizzatore = build_optimizer(
        rete,
        kind=config.training.optimizer,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    canale_quota = (
        input_layout.index_of("z") if "z" in input_layout.static_variables else None
    )

    print(f"configurazione {argomenti.config.name}, fold {argomenti.fold}")
    print(f"{len(parametri)} tensori di parametri, {sum(p.numel() for p in parametri):,} pesi")
    print(f"misuro ogni {argomenti.ogni} passi su {argomenti.passi}")
    print()

    misure: list[dict[str, object]] = []
    accumulo: dict[str, list[float]] = {}
    rimanenti = 0
    passo_iniziale = 0
    rete.train()
    inizio = time.time()

    for passo, batch in enumerate(loader):
        caratteristiche = batch[KEY_FEATURES]
        if config.training.channels_last:
            caratteristiche = caratteristiche.contiguous(memory_format=torch.channels_last)
        bersagli, riferimenti = split_baselines(batch)
        # Sempre presenti in misura: i termini di quota e tendenza sono fra quelli in prova,
        # e senza queste chiavi si costruirebbero inerti o solleverebbero.
        if canale_quota is not None:
            bersagli[KEY_ELEVATION] = batch[KEY_FEATURES][:, canale_quota].detach()
        if KEY_SLOT in batch:
            bersagli[KEY_START_SLOT] = batch[KEY_SLOT]

        if passo % argomenti.ogni == 0 and rimanenti == 0:
            rimanenti = argomenti.lotti_per_misura
            accumulo = {}
            passo_iniziale = passo

        if rimanenti > 0:
            previsione = output_layout.apply_anchor(rete(caratteristiche), riferimenti)
            # Riferimento: la norma del gradiente che l'addestramento usa davvero. Ricostruirla
            # sommando i componenti darebbe un numero diverso, perche' i gradienti dei termini
            # si sommano come vettori e non come norme.
            risultato_guida = perdita_guida(previsione, bersagli)
            accumula(
                accumulo,
                "TOTALE_GUIDA",
                norma_del_gradiente(risultato_guida.total, parametri),
            )

            risultato_misura = perdita_misura(previsione, bersagli)
            for nome in TERMINI_IN_PROVA:
                chiave = next(
                    (k for k in risultato_misura.components if k.endswith(nome)), None
                )
                if chiave is None:
                    raise RuntimeError(
                        f"il termine {nome!r} non compare fra i componenti: "
                        f"{sorted(risultato_misura.components)}"
                    )
                componente = risultato_misura.components[chiave]
                accumula(accumulo, chiave, norma_del_gradiente(componente, parametri))
                accumula(accumulo, f"valore::{chiave}", float(componente.detach()))

            rimanenti -= 1
            if rimanenti == 0:
                medie = {nome: sum(v) / len(v) for nome, v in accumulo.items()}
                riferimento = medie["TOTALE_GUIDA"]
                misure.append(
                    {
                        "passo": passo_iniziale,
                        "secondi": round(time.time() - inizio, 1),
                        "lotti_mediati": argomenti.lotti_per_misura,
                        "medie": medie,
                        "riferimento": riferimento,
                    }
                )
                print(
                    f"passo {passo_iniziale:4d}  norma del gradiente di addestramento "
                    f"{riferimento:10.4f}  (media su {argomenti.lotti_per_misura} lotti)",
                    flush=True,
                )
                for nome in sorted(medie):
                    if nome == "TOTALE_GUIDA" or nome.startswith("valore::"):
                        continue
                    quota = medie[nome] / riferimento if riferimento else float("nan")
                    print(
                        f"           {nome:22s} {medie[nome]:10.5f}  ({quota:8.3%} del totale)"
                    )
                print(flush=True)

        # Il passo di ottimizzazione, sempre guidato dai pesi della configurazione.
        previsione = output_layout.apply_anchor(rete(caratteristiche), riferimenti)
        perdita = perdita_guida(previsione, bersagli)
        ottimizzatore.zero_grad(set_to_none=True)
        perdita.total.backward()
        if config.training.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(rete.parameters(), config.training.grad_clip_norm)
        ottimizzatore.step()

        if rimanenti == 0 and passo % 10 == 0:
            print(f"passo {passo:4d}  guida {float(perdita.total.detach()):.4f}", flush=True)

    argomenti.uscita.parent.mkdir(parents=True, exist_ok=True)
    argomenti.uscita.write_text(
        json.dumps(
            {
                "config": str(argomenti.config.name),
                "fold": argomenti.fold,
                "passi": argomenti.passi,
                "ogni": argomenti.ogni,
                "misure": misure,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"scritto {argomenti.uscita}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
