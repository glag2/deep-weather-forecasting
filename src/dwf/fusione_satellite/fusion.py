"""Fusione multi-modale del prototipo satellite: encoder separati a risoluzione nativa,
somma nel latente condiviso."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dwf.fusione_satellite.config import SatelliteFusionConfig
from dwf.models.window_gist.layers import ConditionedRMSNorm

AGE_SCALE_MINUTES = 360.0


class _GridEncoder(nn.Module):
    """Proiezione lineare a patch non sovrapposte, seguita da normalizzazione."""

    def __init__(self, in_channels: int, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
        self.norm = ConditionedRMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(x).permute(0, 2, 3, 1)
        return self.norm(tokens)


def _pad_grid(x: torch.Tensor, patch: int) -> torch.Tensor:
    height, width = x.shape[-2], x.shape[-1]
    pad_h = (patch - height % patch) % patch
    pad_w = (patch - width % patch) % patch
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x


def satellite_channels(
    config: SatelliteFusionConfig,
    satellite: torch.Tensor,
    available: torch.Tensor | None,
    age_minutes: torch.Tensor | None,
) -> torch.Tensor:
    """Canali satellitari da frazioni di classe, piu' disponibilita' ed eta' della sorgente.

    ``satellite`` accetta due forme:

    ``(B, T, C, H, W)`` frazione di ciascuna classe dentro la cella ERA5;
    ``(B, T, H, W)``    indici di classe interi, convertiti in one-hot.

    Le frazioni sono la forma naturale del dato: una cella a 0.25 gradi contiene decine di
    pixel SEVIRI, e la quota nuvolosa e' proprio la grandezza confrontabile con ``tcc``.
    Il one-hot resta il caso degenere di una sola classe per cella.

    ``available`` vale ``(B, T)`` oppure ``(B, T, H, W)`` e distingue l'assenza di
    osservazione dalla presenza di una osservazione che dice "nessun dato".
    ``age_minutes`` e' l'eta' della sorgente usata per riempire lo slot: e' informazione,
    non rumore, perche' parte degli istanti sono riempiti in avanti da scene precedenti.
    """
    classes = config.satellite_classes
    if satellite.dim() == 5:
        fractions = satellite.to(torch.get_default_dtype())
        if fractions.shape[2] != classes:
            raise ValueError(f"attesi {classes} canali di classe, ricevuti {fractions.shape[2]}")
    elif satellite.dim() == 4:
        indices = satellite.long().clamp(0, classes - 1)
        fractions = F.one_hot(indices, classes).permute(0, 1, 4, 2, 3)
        fractions = fractions.to(torch.get_default_dtype())
    else:
        raise ValueError(f"satellite deve avere 4 o 5 dimensioni, ricevute {satellite.dim()}")

    batch, slots, _, height, width = fractions.shape

    if available is None:
        mask = fractions.new_ones(batch, slots, height, width)
    elif available.dim() == 2:
        mask = available.to(fractions.dtype)[:, :, None, None].expand(batch, slots, height, width)
    else:
        mask = available.to(fractions.dtype)

    fractions = fractions * mask.unsqueeze(2)

    if age_minutes is None:
        age = fractions.new_zeros(batch, slots)
    else:
        age = age_minutes.to(fractions.dtype) / AGE_SCALE_MINUTES
    age_map = age[:, :, None, None].expand(batch, slots, height, width) * mask

    stacked = torch.cat([fractions, mask.unsqueeze(2), age_map.unsqueeze(2)], dim=2)
    return stacked.reshape(batch, slots * (classes + 2), height, width)


class MultiModalFusion(nn.Module):
    """Somma di latenti per modalita', con embedding appreso per la modalita' assente.

    La somma - invece della concatenazione - rende l'assenza di una modalita' un caso
    limite naturale e non cambia la forma del latente: e' il presupposto per allenare con
    modality dropout e per servire il modello quando il satellite non e' ancora arrivato.
    """

    def __init__(self, config: SatelliteFusionConfig) -> None:
        super().__init__()
        self.config = config
        patch = config.patch_size
        dim = config.dim

        self.state_encoder = _GridEncoder(config.input_slots * config.n_variables, dim, patch)
        self.state_scale = nn.Parameter(torch.ones(()))

        if config.static_channels > 0:
            self.static_encoder = _GridEncoder(config.static_channels, dim, patch)
            self.static_scale = nn.Parameter(torch.ones(()))
        else:
            self.static_encoder = None

        if config.satellite_slots > 0:
            sat_channels = config.satellite_slots * (config.satellite_classes + 2)
            self.satellite_encoder = _GridEncoder(sat_channels, dim, patch)
            # Parte da zero: all'inizio il modello e' il solo ramo ERA5, e l'apporto
            # satellitare cresce solo se riduce la perdita.
            self.satellite_scale = nn.Parameter(torch.zeros(()))
            self.satellite_missing = nn.Parameter(torch.zeros(dim))
        else:
            self.satellite_encoder = None

    def token_grid(self) -> tuple[int, int]:
        patch = self.config.patch_size
        height = -(-self.config.grid_height // patch)
        width = -(-self.config.grid_width // patch)
        return height, width

    def forward(
        self,
        state: torch.Tensor,
        static: torch.Tensor | None = None,
        satellite: torch.Tensor | None = None,
        satellite_available: torch.Tensor | None = None,
        satellite_age: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = state.shape[0]
        flat_state = state.reshape(batch, -1, state.shape[-2], state.shape[-1])
        latent = self.state_scale * self.state_encoder(
            _pad_grid(flat_state, self.config.patch_size)
        )

        if self.static_encoder is not None and static is not None:
            latent = latent + self.static_scale * self.static_encoder(
                _pad_grid(static, self.config.patch_size)
            )

        if self.satellite_encoder is not None:
            if satellite is None:
                latent = latent + self.satellite_missing
            else:
                channels = satellite_channels(
                    self.config, satellite, satellite_available, satellite_age
                )
                encoded = self.satellite_scale * self.satellite_encoder(
                    _pad_grid(channels, self.config.patch_size)
                )
                if satellite_available is None:
                    any_available = latent.new_ones(batch)
                else:
                    reduce_dims = tuple(range(1, satellite_available.dim()))
                    any_available = (satellite_available.sum(dim=reduce_dims) > 0).to(latent.dtype)
                gate = any_available.view(batch, 1, 1, 1)
                latent = latent + gate * encoded + (1.0 - gate) * self.satellite_missing

        return latent
