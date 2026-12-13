"""Prototipo regionale su griglia rettangolare con fusione ERA5 piu' maschere nuvole."""

from __future__ import annotations

import torch
import torch.nn as nn

from dwf.fusione_satellite.backbone import SatelliteFusionProcessor
from dwf.fusione_satellite.config import SatelliteFusionConfig
from dwf.fusione_satellite.fusion import MultiModalFusion
from dwf.models.window_gist.layers import ConditionedRMSNorm


class SatelliteFusionModel(nn.Module):
    """Encode - process - decode su una piramide di token rettangolari.

    Ingressi attesi (tutti gia' normalizzati, tranne le classi satellitari):

    ``state``                ``(B, input_slots, n_variables, H, W)``
    ``static``               ``(B, static_channels, H, W)``
    ``satellite``            ``(B, satellite_slots, H, W)`` indici di classe interi
    ``satellite_available``  ``(B, satellite_slots)`` oppure ``(B, satellite_slots, H, W)``
    ``satellite_age``        ``(B, satellite_slots)`` in minuti

    Uscita ``(B, output_slots, n_variables, H, W)``.
    """

    def __init__(self, config: SatelliteFusionConfig) -> None:
        super().__init__()
        self.config = config

        cond_dim = config.dim if config.noise_dim > 0 else 0
        self.cond_dim = cond_dim
        if config.noise_dim > 0:
            self.noise_mlp = nn.Sequential(
                nn.Linear(config.noise_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )

        self.fusion = MultiModalFusion(config)
        self.processor = SatelliteFusionProcessor(config, cond_dim)
        self.head_norm = ConditionedRMSNorm(config.dim, cond_dim)

        patch = config.patch_size
        out_channels = config.output_slots * config.n_variables
        self.head = nn.Linear(config.dim, out_channels * patch * patch)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        lower = torch.full((config.n_variables,), float("-inf"))
        upper = torch.full((config.n_variables,), float("inf"))
        for index, (low, high) in enumerate(config.bounds_tensor_spec()):
            if low is not None:
                lower[index] = low
            if high is not None:
                upper[index] = high
        self.register_buffer("bound_low", lower, persistent=False)
        self.register_buffer("bound_high", upper, persistent=False)
        self.register_buffer("variable_mean", torch.zeros(config.n_variables), persistent=True)
        self.register_buffer("variable_std", torch.ones(config.n_variables), persistent=True)
        self.register_buffer(
            "has_normalization", torch.zeros((), dtype=torch.bool), persistent=True
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Registra media e deviazione standard per variabile, in unita' fisiche.

        Senza queste statistiche i limiti fisici non sono applicabili, perche' il modello
        lavora in spazio normalizzato.
        """
        if mean.shape != (self.config.n_variables,) or std.shape != (self.config.n_variables,):
            raise ValueError("mean e std devono avere una voce per variabile")
        if bool((std <= 0).any()):
            raise ValueError("std deve essere positiva")
        self.variable_mean.copy_(mean.to(self.variable_mean.dtype))
        self.variable_std.copy_(std.to(self.variable_std.dtype))
        self.has_normalization.fill_(True)

    def _condition(
        self, batch: int, device: torch.device, noise: torch.Tensor | None
    ) -> torch.Tensor | None:
        if self.cond_dim == 0:
            return None
        if noise is None:
            noise = torch.randn(batch, self.config.noise_dim, device=device)
        return self.noise_mlp(noise)

    def _decode(self, tokens: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        config = self.config
        patch = config.patch_size
        batch, token_h, token_w, _ = tokens.shape
        fields = self.head(self.head_norm(tokens, cond))
        channels = config.output_slots * config.n_variables
        fields = fields.view(batch, token_h, token_w, channels, patch, patch)
        fields = fields.permute(0, 3, 4, 5, 1, 2).reshape(
            batch, channels * patch * patch, token_h, token_w
        )
        fields = nn.functional.pixel_shuffle(fields, patch)
        fields = fields[:, :, : config.grid_height, : config.grid_width]
        return fields.view(
            batch, config.output_slots, config.n_variables, config.grid_height, config.grid_width
        )

    def _apply_bounds(self, prediction: torch.Tensor) -> torch.Tensor:
        if not self.config.apply_bounds or not bool(self.has_normalization):
            return prediction
        mean = self.variable_mean.view(1, 1, -1, 1, 1)
        std = self.variable_std.view(1, 1, -1, 1, 1)
        low = self.bound_low.view(1, 1, -1, 1, 1)
        high = self.bound_high.view(1, 1, -1, 1, 1)
        physical = prediction * std + mean
        physical = torch.maximum(physical, low)
        physical = torch.minimum(physical, high)
        return (physical - mean) / std

    def forward(
        self,
        state: torch.Tensor,
        static: torch.Tensor | None = None,
        satellite: torch.Tensor | None = None,
        satellite_available: torch.Tensor | None = None,
        satellite_age: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        dropout_seed: int | None = None,
    ) -> torch.Tensor:
        config = self.config
        expected = (config.input_slots, config.n_variables, config.grid_height, config.grid_width)
        if tuple(state.shape[1:]) != expected:
            raise ValueError(f"state atteso {expected}, ricevuto {tuple(state.shape[1:])}")

        cond = self._condition(state.shape[0], state.device, noise)
        latent = self.fusion(state, static, satellite, satellite_available, satellite_age)
        latent = self.processor(latent, cond, dropout_seed)
        delta = self._decode(latent, cond)

        prediction = state[:, -1].unsqueeze(1) + delta if config.residual_target else delta

        if not self.training:
            prediction = self._apply_bounds(prediction)
        return prediction

    def sample_pair(self, **inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Due traiettorie con rumore indipendente e stessa maschera epistemica.

        E' la coppia minima che rende non distorta la stima del CRPS in addestramento.
        """
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        first = self.forward(**inputs, dropout_seed=seed)
        second = self.forward(**inputs, dropout_seed=seed)
        return first, second

    def ensemble(self, members: int, **inputs: torch.Tensor) -> torch.Tensor:
        """Ensemble in inferenza: rumore e maschera epistemica indipendenti per membro."""
        outputs = [
            self.forward(**inputs, dropout_seed=int(torch.randint(0, 2**31 - 1, (1,)).item()))
            for _ in range(members)
        ]
        return torch.stack(outputs, dim=1)
