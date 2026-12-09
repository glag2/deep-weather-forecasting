"""Tempo per passo, memoria ed equivalenza con la CPU di un passo di addestramento su CPU o iGPU.

La rete e l'ottimizzatore si costruiscono dalla config vera; solo la geometria INCA (che si
leggerebbe dallo store) e gli ingressi sono sintetici, con le forme reali. Caricamento dei dati,
loss vere, validazione ed EMA non sono misurati. Con `--ripiego` la XPU passa da
`dwf.ripiego_xpu` (iGPU senza FP64); con `--confronta` un solo passo in modalita' eval, con pesi
perturbati, si confronta con lo stesso passo su CPU: uscite, gradienti, norma e aggiornamento.

Uso (le cache dei kernel compilati vanno in una cartella persistente, la prima compilazione
richiede minuti):
    python scripts/misura_passo_igpu.py --device cpu
    python scripts/misura_passo_igpu.py --device xpu --ripiego
    python scripts/misura_passo_igpu.py --device xpu --ripiego --confronta
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import torch

import dwf.train as addestramento
from dwf.config import Config
from dwf.data.era5_globale import (
    LATITUDINI_ERA5_GLOBALE,
    LONGITUDINI_ERA5_GLOBALE,
    n_canali_era5_globale,
)
from dwf.data.features import InputLayout, n_caratteristiche_stazione
from dwf.data.inca import n_canali_inca
from dwf.models.heads import OutputLayout
from dwf.optim import build_optimizer
from dwf.ripiego_xpu import RipiegoConversioni, disattiva_foreach_xpu

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Riquadro INCA di 172 x 203 pixel a 1 km attorno a Vigo di Cadore (46,5 N 12,5 E).
PIXEL_INCA = (172, 203)
VIGO = (46.5, 12.5)


def picco_gib() -> float:
    informazioni = psutil.Process().memory_info()
    return getattr(informazioni, "peak_wset", informazioni.rss) / 2**30


def crea_ingressi(config, layout_in, righe, colonne, coseno, n_stazioni):
    caratteristiche = torch.randn(1, layout_in.n_channels, righe, colonne)
    if config.training.channels_last:
        caratteristiche = caratteristiche.contiguous(memory_format=torch.channels_last)
    stazioni = torch.rand(1, n_stazioni, n_caratteristiche_stazione(config.windows.input_slots))
    stazioni[..., 0] *= righe - 1
    stazioni[..., 1] *= colonne - 1
    stazioni[..., 2] = coseno
    nominali = {
        "inca": torch.randn(
            1,
            n_canali_inca(config.features.inca_variabili, config.windows.input_slots),
            *PIXEL_INCA,
        ),
        "globale": torch.randn(
            1,
            n_canali_era5_globale(config.windows.input_slots),
            len(LATITUDINI_ERA5_GLOBALE),
            len(LONGITUDINI_ERA5_GLOBALE),
        ),
    }
    return caratteristiche, stazioni, nominali


def errore_relativo(valore: torch.Tensor, riferimento: torch.Tensor) -> float:
    valore, riferimento = valore.float(), riferimento.float()
    return ((valore - riferimento).norm() / riferimento.norm().clamp_min(1e-12)).item()


def stampa_confronto_gradienti(
    gradienti_cpu: dict[str, torch.Tensor], rete: torch.nn.Module
) -> None:
    errori = sorted(
        (
            (errore_relativo(parametro.grad.detach().cpu(), gradienti_cpu[nome]), nome)
            for nome, parametro in rete.named_parameters()
            if parametro.grad is not None and nome in gradienti_cpu
        ),
        reverse=True,
    )
    mediano = errori[len(errori) // 2][0]
    print(
        f"gradienti: {len(errori)} tensori, errore relativo mediano {mediano:.2e}, "
        f"massimo {errori[0][0]:.2e}"
    )
    for errore, nome in errori[:8]:
        print(f"  {errore:.2e} {nome}")


def costruisci_ottimizzatore(rete: torch.nn.Module, config: Config):
    return build_optimizer(
        rete,
        kind=config.training.optimizer,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        heads=config.model.heads if config.training.muon_per_testa else None,
    )


def perdita_sintetica(uscita: object) -> tuple[list[torch.Tensor], torch.Tensor]:
    tensori = [
        tensore
        for tensore in (uscita if isinstance(uscita, tuple) else (uscita,))
        if tensore is not None
    ]
    return tensori, sum(tensore.float().pow(2).mean() for tensore in tensori)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "h_6h_5g_grezzi_globale.yaml"
    )
    parser.add_argument("--passi", type=int, default=3)
    parser.add_argument("--riscaldamento", type=int, default=1)
    parser.add_argument("--thread", type=int, default=8)
    parser.add_argument("--stazioni", type=int, default=1470)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument(
        "--ripiego", action="store_true", help="operazioni rifiutate dalla iGPU su CPU"
    )
    parser.add_argument("--confronta", action="store_true", help="un passo confrontato con la CPU")
    args = parser.parse_args()
    # Un kernel bloccato sulla iGPU non da' errore: dopo mezz'ora si vede almeno dove.
    faulthandler.dump_traceback_later(1800, repeat=True)
    if args.ripiego:
        disattiva_foreach_xpu()
    torch.set_num_threads(args.thread)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    regione = config.region
    passo_griglia = regione.grid_step
    righe = round((regione.north - regione.south) / passo_griglia) + 1
    colonne = round((regione.east - regione.west) / passo_griglia) + 1
    coseno = float(np.cos(np.radians(VIGO[0])))
    gradi_per_km = 1 / 111.2
    righe_inca, colonne_inca = np.meshgrid(
        (regione.north - VIGO[0]) / passo_griglia
        + (np.arange(PIXEL_INCA[0]) - PIXEL_INCA[0] / 2) * gradi_per_km / passo_griglia,
        (VIGO[1] - regione.west) / passo_griglia
        + (np.arange(PIXEL_INCA[1]) - PIXEL_INCA[1] / 2) * gradi_per_km / coseno / passo_griglia,
        indexing="ij",
    )
    addestramento.geometria_innesto_config = lambda _config: (righe_inca, colonne_inca, coseno)

    layout_in = InputLayout.from_config(config)
    layout_out = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    torch.manual_seed(0)
    rete = addestramento.build_network(config, layout_out, layout_in.n_channels, layout_in)
    if config.training.channels_last:
        rete = rete.to(memory_format=torch.channels_last)
    ingressi = crea_ingressi(config, layout_in, righe, colonne, coseno, args.stazioni)

    riferimento = None
    if args.confronta:
        rete.eval()  # niente dropout: CPU e XPU devono fare lo stesso calcolo
        torch.manual_seed(1)
        with torch.no_grad():  # con le teste inizializzate a zero il confronto sarebbe banale
            for parametro in rete.parameters():
                parametro.add_(torch.randn_like(parametro) * 0.02)
        pesi_iniziali = {
            nome: parametro.detach().clone() for nome, parametro in rete.named_parameters()
        }
        tensori_cpu, perdita = perdita_sintetica(rete(ingressi[0], ingressi[1], **ingressi[2]))
        perdita.backward()
        gradienti_cpu = {
            nome: parametro.grad.detach().clone()
            for nome, parametro in rete.named_parameters()
            if parametro.grad is not None
        }
        norma_cpu = float(
            torch.nn.utils.clip_grad_norm_(rete.parameters(), config.training.grad_clip_norm)
        )
        costruisci_ottimizzatore(rete, config).step()
        aggiornamenti_cpu = {
            nome: parametro.detach() - pesi_iniziali[nome]
            for nome, parametro in rete.named_parameters()
        }
        with torch.no_grad():
            for nome, parametro in rete.named_parameters():
                parametro.copy_(pesi_iniziali[nome])
        rete.zero_grad(set_to_none=True)
        riferimento = (
            [tensore.detach().clone() for tensore in tensori_cpu],
            gradienti_cpu,
            norma_cpu,
        )
        print("riferimento CPU calcolato", flush=True)

    dispositivo = torch.device(args.device)
    rete = rete.to(dispositivo)
    rete.train(not args.confronta)
    ottimizzatore = costruisci_ottimizzatore(rete, config)
    parametri = sum(parametro.numel() for parametro in rete.parameters())
    print(
        f"{args.config.stem}: {parametri:,} parametri, {layout_in.n_channels} canali, "
        f"griglia {righe} x "
        f"{colonne}, ottimizzatore {config.training.optimizer}, {torch.get_num_threads()} thread, "
        f"device {dispositivo}; memoria dopo la costruzione {picco_gib():.2f} GiB",
        flush=True,
    )
    caratteristiche, stazioni, nominali = ingressi
    caratteristiche, stazioni = caratteristiche.to(dispositivo), stazioni.to(dispositivo)
    nominali = {nome: tensore.to(dispositivo) for nome, tensore in nominali.items()}
    sincronizza = torch.xpu.synchronize if dispositivo.type == "xpu" else (lambda: None)
    modo = RipiegoConversioni() if args.ripiego else None

    tempi = []
    for numero in range(1 if args.confronta else args.riscaldamento + args.passi):
        inizio = time.perf_counter()
        with modo if modo is not None else contextlib.nullcontext():
            ottimizzatore.zero_grad(set_to_none=True)
            tensori, perdita = perdita_sintetica(rete(caratteristiche, stazioni, **nominali))
            perdita.backward()
            if riferimento is not None:
                sincronizza()
                for indice, (valore, atteso) in enumerate(
                    zip(tensori, riferimento[0], strict=True)
                ):
                    print(
                        f"uscita {indice} {tuple(atteso.shape)}: errore relativo "
                        f"{errore_relativo(valore.detach().cpu(), atteso):.2e}"
                    )
                stampa_confronto_gradienti(riferimento[1], rete)
            norma = torch.nn.utils.clip_grad_norm_(
                rete.parameters(), config.training.grad_clip_norm
            )
            ottimizzatore.step()
            sincronizza()
        durata = time.perf_counter() - inizio
        if riferimento is not None:
            print(f"norma gradienti: {dispositivo} {float(norma):.6e}, cpu {riferimento[2]:.6e}")
            errori = sorted(
                (
                    errore_relativo(
                        parametro.detach().cpu() - pesi_iniziali[nome], aggiornamenti_cpu[nome]
                    ),
                    nome,
                )
                for nome, parametro in rete.named_parameters()
            )
            print(
                f"aggiornamento pesi: errore relativo massimo {errori[-1][0]:.2e} "
                f"({errori[-1][1]}), mediano {errori[len(errori) // 2][0]:.2e}"
            )
        else:
            etichetta = "riscaldamento" if numero < args.riscaldamento else "misura"
            print(
                f"passo {numero} ({etichetta}): {durata:.1f} s, picco {picco_gib():.2f} GiB",
                flush=True,
            )
            if numero >= args.riscaldamento:
                tempi.append(durata)
    if modo is not None:
        print(
            f"ripieghi su CPU: {sum(modo.ripieghi.values())} chiamate, "
            f"{dict(modo.ripieghi.most_common(10))}"
        )
    if dispositivo.type == "xpu":
        print(f"picco memoria XPU {torch.xpu.max_memory_allocated() / 2**30:.2f} GiB")
    if tempi:
        print(
            f"mediana {statistics.median(tempi):.1f} s/passo, picco processo {picco_gib():.2f} GiB"
        )
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
