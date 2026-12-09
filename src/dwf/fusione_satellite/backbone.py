"""Processore gerarchico del prototipo satellite: piramide a U su griglia rettangolare.

Livelli ad alta risoluzione: attenzione a finestre spostate, costo lineare nell'area.
Livello piu' compresso: attenzione densa, cosi' il raggio d'azione e' l'intero dominio
in un solo blocco senza pagare la quadratica sulla griglia nativa.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from dwf.fusione_satellite.config import SatelliteFusionConfig
from dwf.models.window_gist.layers import Downsample, GlobalBlock, Upsample, WindowBlock


def _make_blocks(
    config: SatelliteFusionConfig,
    level: int,
    depth: int,
    cond_dim: int,
    start_index: int = 0,
) -> nn.ModuleList:
    dim = config.level_dim(level)
    heads = config.heads[level]
    if level == config.n_levels - 1:
        return nn.ModuleList(
            GlobalBlock(dim, heads, cond_dim, config.mlp_ratio, config.swiglu_clamp)
            for _ in range(depth)
        )
    return nn.ModuleList(
        WindowBlock(
            dim,
            heads,
            config.window,
            0 if (start_index + index) % 2 == 0 else config.window // 2,
            cond_dim,
            config.mlp_ratio,
            config.swiglu_clamp,
        )
        for index in range(depth)
    )


class SatelliteFusionProcessor(nn.Module):
    def __init__(self, config: SatelliteFusionConfig, cond_dim: int = 0) -> None:
        super().__init__()
        self.config = config
        self.cond_dim = cond_dim

        self.encoder_stages = nn.ModuleList(
            _make_blocks(config, level, depth, cond_dim)
            for level, depth in enumerate(config.depths)
        )
        self.downsamples = nn.ModuleList(
            Downsample(config.level_dim(level), config.level_dim(level + 1))
            for level in range(config.n_levels - 1)
        )
        self.upsamples = nn.ModuleList(
            Upsample(config.level_dim(level + 1), config.level_dim(level))
            for level in range(config.n_levels - 1)
        )
        self.fusions = nn.ModuleList(
            nn.Linear(2 * config.level_dim(level), config.level_dim(level))
            for level in range(config.n_levels - 1)
        )
        self.decoder_stages = nn.ModuleList(
            _make_blocks(config, level, max(1, config.depths[level] // 2), cond_dim, start_index=1)
            for level in range(config.n_levels - 1)
        )

        self.dropout_rate = config.epistemic_dropout

    def _run(self, block: nn.Module, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        if self.config.use_checkpoint and self.training:
            return checkpoint(block, x, cond, use_reentrant=False)
        return block(x, cond)

    def _epistemic_dropout(self, x: torch.Tensor, seed: int | None) -> torch.Tensor:
        """Dropout con maschera condivisa fra i membri di uno stesso passo.

        Con ``seed`` esplicito la maschera e' riproducibile: in addestramento si condivide
        fra i campioni dell'ensemble, in inferenza si varia per membro per generare
        incertezza epistemica.
        """
        if self.dropout_rate <= 0.0:
            return x
        if seed is None and not self.training:
            return x
        if seed is None:
            return nn.functional.dropout(x, self.dropout_rate, training=True)
        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(seed))
        keep = 1.0 - self.dropout_rate
        mask = (
            torch.rand(
                (1, 1, 1, x.shape[-1]), generator=generator, device=x.device, dtype=torch.float32
            )
            < keep
        ).to(x.dtype)
        return x * mask / keep

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        dropout_seed: int | None = None,
    ) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        sizes: list[tuple[int, int]] = []

        for level, stage in enumerate(self.encoder_stages):
            if level == self.config.n_levels - 1:
                x = self._epistemic_dropout(x, dropout_seed)
            for block in stage:
                x = self._run(block, x, cond)
            if level < self.config.n_levels - 1:
                skips.append(x)
                sizes.append((x.shape[1], x.shape[2]))
                x = self.downsamples[level](x)

        for level in reversed(range(self.config.n_levels - 1)):
            x = self.upsamples[level](x, sizes[level])
            x = self.fusions[level](torch.cat([x, skips[level]], dim=-1))
            for block in self.decoder_stages[level]:
                x = self._run(block, x, cond)

        return x
