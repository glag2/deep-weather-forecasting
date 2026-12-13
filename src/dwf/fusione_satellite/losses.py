"""Funzioni obiettivo del prototipo satellite: CRPS quasi esatto su due membri,
piu' componente su campi mediati."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dwf.fusione_satellite.config import POOLED_VARIABLES, SatelliteFusionConfig


def fair_crps(first: torch.Tensor, second: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Stimatore non distorto del CRPS con due membri.

    Con ``M = 2`` la formula fair si riduce a ``mean(|x_i - y|) - 0.5 * |x_1 - x_2|``.
    Il secondo termine e' quello che impedisce al modello di collassare sulla media.
    """
    accuracy = 0.5 * ((first - target).abs() + (second - target).abs())
    spread = 0.5 * (first - second).abs()
    return accuracy - spread


def _pool_fields(x: torch.Tensor, pool: int) -> torch.Tensor:
    batch, slots, variables, height, width = x.shape
    flat = x.reshape(batch * slots * variables, 1, height, width)
    pooled = F.avg_pool2d(flat, kernel_size=pool, stride=pool, ceil_mode=True)
    return pooled.reshape(batch, slots, variables, pooled.shape[-2], pooled.shape[-1])


class SatelliteFusionLoss(nn.Module):
    """Perdita normalizzata per variabile e pesata per scadenza.

    La normalizzazione per variabile evita che i campi con varianza maggiore dominino il
    gradiente; i pesi per scadenza permettono di privilegiare le prime ore, che sono il
    punto in cui l'osservazione satellitare fresca dovrebbe fare la differenza.
    """

    def __init__(
        self,
        config: SatelliteFusionConfig,
        variable_weights: torch.Tensor | None = None,
        lead_weights: torch.Tensor | None = None,
        pooled_weight: float = 0.3,
        pool: int = 8,
    ) -> None:
        super().__init__()
        self.config = config
        self.pooled_weight = pooled_weight
        self.pool = pool

        if variable_weights is None:
            variable_weights = torch.ones(config.n_variables)
        if variable_weights.shape != (config.n_variables,):
            raise ValueError("variable_weights deve avere una voce per variabile")
        if lead_weights is None:
            lead_weights = torch.ones(config.output_slots)
        if lead_weights.shape != (config.output_slots,):
            raise ValueError("lead_weights deve avere una voce per slot previsto")

        pooled_mask = torch.tensor(
            [1.0 if name in POOLED_VARIABLES else 0.0 for name in config.variables]
        )
        self.register_buffer("variable_weights", variable_weights, persistent=False)
        self.register_buffer("lead_weights", lead_weights, persistent=False)
        self.register_buffer("pooled_mask", pooled_mask, persistent=False)

    def _reduce(self, per_point: torch.Tensor, variable_scale: torch.Tensor) -> torch.Tensor:
        weights = self.lead_weights.view(1, -1, 1, 1, 1) * variable_scale.view(1, 1, -1, 1, 1)
        return (per_point * weights).sum() / (
            weights.sum() * per_point.shape[0] * per_point.shape[-1] * per_point.shape[-2]
        )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        second: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if second is None:
            per_point = (prediction - target).abs()
        else:
            per_point = fair_crps(prediction, second, target)
        marginal = self._reduce(per_point, self.variable_weights)
        losses = {"marginal": marginal}

        pooled_scale = self.variable_weights * self.pooled_mask
        if self.pooled_weight > 0.0 and bool((pooled_scale > 0).any()):
            pooled_target = _pool_fields(target, self.pool)
            pooled_first = _pool_fields(prediction, self.pool)
            if second is None:
                pooled_point = (pooled_first - pooled_target).abs()
            else:
                pooled_point = fair_crps(
                    pooled_first, _pool_fields(second, self.pool), pooled_target
                )
            losses["pooled"] = self._reduce(pooled_point, pooled_scale)
        else:
            losses["pooled"] = marginal.new_zeros(())

        losses["total"] = losses["marginal"] + self.pooled_weight * losses["pooled"]
        return losses
