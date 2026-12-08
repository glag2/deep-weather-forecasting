"""Misura il costo di un passo di training per una o piu' config, con dati sintetici.

Uso:
    python scripts/misura_passo.py h_4_loss_corretta h_5_embedding_ema --device xpu
    python scripts/misura_passo.py h_4_loss_corretta --senza-cache-geometria
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from dwf.config import Config
from dwf.data.features import InputLayout
from dwf.models.heads import OutputLayout
from dwf.train import build_network, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sincronizza(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize()


def misura(nome: str, device: torch.device, passi: int, riscaldamento: int, cache: bool) -> None:
    config = Config.load(PROJECT_ROOT / "configs" / f"{nome}.yaml", project_root=PROJECT_ROOT)
    layout_in = InputLayout.from_config(config)
    layout_out = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    torch.manual_seed(0)
    rete = build_network(config, layout_out, layout_in.n_channels, layout_in).to(device)
    rete = rete.to(memory_format=torch.channels_last)
    for modulo in rete.modules():
        if hasattr(modulo, "cache_geometry"):
            modulo.cache_geometry = cache
    ottimizzatore = torch.optim.AdamW(rete.parameters(), lr=3e-4)
    ingressi = torch.randn(1, layout_in.n_channels, 261, 401, device=device).contiguous(
        memory_format=torch.channels_last
    )
    bersagli = torch.randn(1, layout_out.total_channels, 261, 401, device=device)
    tempi = []
    for passo in range(riscaldamento + passi):
        _sincronizza(device)
        inizio = time.perf_counter()
        ottimizzatore.zero_grad(set_to_none=True)
        F.mse_loss(rete(ingressi), bersagli).backward()
        ottimizzatore.step()
        _sincronizza(device)
        if passo >= riscaldamento:
            tempi.append(time.perf_counter() - inizio)
    print(
        f"{nome} cache={cache} device={device}: mediana {statistics.median(tempi):.3f} s "
        f"({', '.join(f'{tempo:.2f}' for tempo in tempi)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="+")
    parser.add_argument("--device", choices=["auto", "cpu", "xpu"], default="auto")
    parser.add_argument("--passi", type=int, default=8)
    parser.add_argument("--riscaldamento", type=int, default=2)
    parser.add_argument("--senza-cache-geometria", action="store_true")
    args = parser.parse_args()
    device = resolve_device(args.device)
    for nome in args.config:
        misura(nome, device, args.passi, args.riscaldamento, not args.senza_cache_geometria)


if __name__ == "__main__":
    main()
