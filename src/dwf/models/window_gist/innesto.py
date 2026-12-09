"""Innesto a 1 km: una seconda griglia di token sul riquadro INCA dentro WindowGist.

I pixel INCA a 1 km entrano con un patch embedding proprio (token di `patch` km), passano per
blocchi di attenzione propri e a ogni blocco si scambiano informazione con i token della griglia
grossa vicini al riquadro: i fini guardano i grossi, i grossi guardano i fini con una chiave
nulla e un'uscita che parte da zero, quindi all'inizio la griglia grossa e' quella senza innesto.
La testa fine (anch'essa da zero) prevede media e log-varianza delle variabili a 1 km per
scadenza, in blocchi di `output_slots` canali come `OutputLayout`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dwf.models.window_gist.attenzione import HybridAttentionBlock
from dwf.models.window_gist.layers import ConditionedRMSNorm

COMPONENTI_INNESTO = ("mean", "log_var")


class UsciteInnesto(NamedTuple):
    """Uscita di una rete con innesto: la griglia grossa e quella fine `(B, C, y, x)`."""

    grossa: torch.Tensor
    fine: torch.Tensor


def uscita_grossa(uscita: torch.Tensor | UsciteInnesto) -> torch.Tensor:
    return uscita.grossa if isinstance(uscita, UsciteInnesto) else uscita


def blocco_innesto(
    uscita_fine: torch.Tensor,
    variabili: Sequence[str],
    output_slots: int,
    nome: str,
    componente: str,
) -> torch.Tensor:
    """`(B, output_slots, y, x)` di una variabile e componente dell'uscita fine."""
    posizione = list(variabili).index(nome) * len(COMPONENTI_INNESTO)
    inizio = (posizione + COMPONENTI_INNESTO.index(componente)) * output_slots
    return uscita_fine[:, inizio : inizio + output_slots]


@dataclass(frozen=True, slots=True)
class InnestoSpec:
    in_channels: int
    # Media e log-varianza per variabile e scadenza; 0 = innesto solo d'ingresso.
    out_channels: int
    channels: int = 128
    patch: int = 4
    heads: int = 4
    window: int = 8
    # Token fini negli stessi blocchi della rete (`inca_integrata`): channels = quelli grossi.
    integrato: bool = False
    # Solo integrato: raggruppamento dei token fini fra le chiavi del ramo globale; None = la
    # compressione dei blocchi (4), 1 = ogni token fine e' una chiave.
    raggruppamento_chiavi: int | None = None

    def __post_init__(self) -> None:
        if self.in_channels < 1 or self.out_channels < 0:
            raise ValueError("canali dell'innesto non validi")
        if self.channels % self.heads:
            raise ValueError("channels deve essere divisibile per heads")
        if self.patch < 1 or self.window < 2 or self.window % 2:
            raise ValueError("patch positiva e window pari")
        if self.raggruppamento_chiavi is not None and (
            self.raggruppamento_chiavi < 1 or not self.integrato
        ):
            raise ValueError("raggruppamento_chiavi positivo e solo con l'innesto integrato")


class _Scambio(nn.Module):
    """Attenzione incrociata con decadimento gaussiano della distanza (in celle) e chiave nulla."""

    def __init__(self, dim_query: int, dim_chiavi: int, heads: int, interno: int, *, da_zero: bool):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim_query, interno, bias=False)
        self.key_value = nn.Linear(dim_chiavi, 2 * interno, bias=False)
        # Scale per testa da 2 a ~6 celle (da ~55 a ~170 km a 0,25 gradi).
        self.log_scala = nn.Parameter(
            math.log(2.0) + torch.arange(heads, dtype=torch.float32) * 0.5 * math.log(2.0)
        )
        self.logit_nullo = nn.Parameter(torch.zeros(heads))
        self.output = nn.Linear(interno, dim_query)
        if da_zero:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(
        self, query: torch.Tensor, chiavi: torch.Tensor, distanza2: torch.Tensor
    ) -> torch.Tensor:
        batch, n_query, _ = query.shape
        n_chiavi = chiavi.shape[1]
        interno = self.query.out_features
        dimensione = interno // self.heads
        q = self.query(F.rms_norm(query, (query.shape[-1],))).view(
            batch, n_query, self.heads, dimensione
        )
        k, v = self.key_value(F.rms_norm(chiavi, (chiavi.shape[-1],))).chunk(2, -1)
        k = k.reshape(batch, n_chiavi, self.heads, dimensione)
        v = v.reshape(batch, n_chiavi, self.heads, dimensione)
        logits = torch.einsum("bqhd,bkhd->bhqk", q, k) / dimensione**0.5
        scala2 = torch.exp(2.0 * self.log_scala).view(1, self.heads, 1, 1)
        logits = logits - distanza2.to(logits.dtype)[None, None] / (2.0 * scala2)
        nullo = self.logit_nullo.view(1, self.heads, 1, 1).expand(batch, self.heads, n_query, 1)
        pesi = torch.cat([logits, nullo.to(logits.dtype)], dim=-1).softmax(dim=-1)[..., :-1]
        uscita = torch.einsum("bhqk,bkhd->bqhd", pesi, v).reshape(batch, n_query, interno)
        return self.output(uscita)


def centri_token_fini(righe: np.ndarray, colonne: np.ndarray, patch: int) -> np.ndarray:
    """`(n_token, 2)`: riga e colonna medie (in celle grosse) dei pixel di ogni token fine."""
    altezza, larghezza = righe.shape
    token_y, token_x = -(-altezza // patch), -(-larghezza // patch)
    centri = np.zeros((token_y, token_x, 2), dtype=np.float64)
    for ty in range(token_y):
        for tx in range(token_x):
            blocco = (slice(ty * patch, (ty + 1) * patch), slice(tx * patch, (tx + 1) * patch))
            centri[ty, tx] = righe[blocco].mean(), colonne[blocco].mean()
    return centri.reshape(-1, 2)


class Innesto(nn.Module):
    """Griglia fine sul riquadro INCA, accoppiata ai token grossi vicini a ogni blocco.

    `righe` e `colonne` `(y, x)` sono le posizioni dei pixel INCA sulla griglia grossa, in celle
    (`dwf.data.inca.geometria_innesto`); `patch_grosso` e' il patch della rete grossa e `coseno`
    quello della latitudine media del riquadro, che accorcia le colonne nelle distanze.
    """

    def __init__(
        self,
        spec: InnestoSpec,
        *,
        canali_grossi: int,
        patch_grosso: int,
        blocchi: int,
        righe: np.ndarray,
        colonne: np.ndarray,
        coseno: float,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.forma = tuple(int(n) for n in righe.shape)
        dim = spec.channels
        self.embed = nn.Conv2d(spec.in_channels, dim, kernel_size=spec.patch, stride=spec.patch)
        self.blocchi = nn.ModuleList(
            HybridAttentionBlock(
                dim,
                spec.heads,
                shift=0 if indice % 2 == 0 else spec.window // 2,
                window=spec.window,
                compression=4,
            )
            for indice in range(blocchi)
        )
        self.dal_grosso = nn.ModuleList(
            _Scambio(dim, canali_grossi, spec.heads, dim, da_zero=False) for _ in range(blocchi)
        )
        self.al_grosso = nn.ModuleList(
            _Scambio(canali_grossi, dim, spec.heads, dim, da_zero=True) for _ in range(blocchi)
        )
        self.norma = ConditionedRMSNorm(dim)
        self.testa = None
        if spec.out_channels:
            self.testa = nn.Conv2d(dim, spec.out_channels * spec.patch * spec.patch, 1)
            nn.init.zeros_(self.testa.weight)
            nn.init.zeros_(self.testa.bias)

        centri_fini = centri_token_fini(righe, colonne, spec.patch)
        # Token grossi attorno al riquadro, con un token di margine per lato.
        prima_riga = max(0, math.floor(float(righe.min()) / patch_grosso) - 1)
        ultima_riga = math.floor(float(righe.max()) / patch_grosso) + 2
        prima_colonna = max(0, math.floor(float(colonne.min()) / patch_grosso) - 1)
        ultima_colonna = math.floor(float(colonne.max()) / patch_grosso) + 2
        self.vicini = (prima_riga, ultima_riga, prima_colonna, ultima_colonna)
        centro = (patch_grosso - 1) / 2
        griglia = np.stack(
            np.meshgrid(
                np.arange(prima_riga, ultima_riga) * patch_grosso + centro,
                np.arange(prima_colonna, ultima_colonna) * patch_grosso + centro,
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 2)
        scarto = centri_fini[:, None, :] - griglia[None, :, :]
        distanza2 = scarto[..., 0] ** 2 + (scarto[..., 1] * coseno) ** 2
        self.register_buffer(
            "distanza2_fini", torch.tensor(distanza2, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "distanza2_grossi",
            torch.tensor(distanza2.T.copy(), dtype=torch.float32),
            persistent=False,
        )

    @property
    def griglia_token(self) -> tuple[int, int]:
        return -(-self.forma[0] // self.spec.patch), -(-self.forma[1] // self.spec.patch)

    def incorpora(self, inca: torch.Tensor) -> torch.Tensor:
        """`(B, C, y, x)` a 1 km -> token fini `(B, ty, tx, D)`."""
        if tuple(inca.shape[-2:]) != self.forma or inca.shape[1] != self.spec.in_channels:
            raise ValueError(
                f"Ingresso INCA {tuple(inca.shape[1:])}, attesi "
                f"({self.spec.in_channels}, {self.forma[0]}, {self.forma[1]})"
            )
        sotto = (-self.forma[0]) % self.spec.patch
        destra = (-self.forma[1]) % self.spec.patch
        if sotto or destra:
            inca = F.pad(inca, (0, destra, 0, sotto))
        return self.embed(inca).permute(0, 2, 3, 1)

    def scambia(
        self, indice: int, grossi: torch.Tensor, fini: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Un blocco fine e lo scambio con i token grossi vicini, dopo il blocco grosso `indice`."""
        prima_riga, ultima_riga, prima_colonna, ultima_colonna = self.vicini
        if ultima_riga > grossi.shape[1] or ultima_colonna > grossi.shape[2]:
            raise ValueError("Il riquadro INCA esce dalla griglia della rete")
        batch, token_y, token_x, dim = fini.shape
        fini = self.blocchi[indice](fini).reshape(batch, token_y * token_x, dim)
        vicini = grossi[:, prima_riga:ultima_riga, prima_colonna:ultima_colonna]
        forma_vicini = vicini.shape
        vicini = vicini.reshape(batch, -1, grossi.shape[-1])
        fini = fini + self.dal_grosso[indice](fini, vicini, self.distanza2_fini)
        aggiunta = self.al_grosso[indice](vicini, fini, self.distanza2_grossi)
        cornice = (
            0,
            0,
            prima_colonna,
            grossi.shape[2] - ultima_colonna,
            prima_riga,
            grossi.shape[1] - ultima_riga,
        )
        grossi = grossi + F.pad(aggiunta.reshape(forma_vicini), cornice)
        return grossi, fini.reshape(batch, token_y, token_x, dim)

    def uscita(self, fini: torch.Tensor) -> torch.Tensor:
        """`(B, out_channels, y, x)` dalla testa fine."""
        if self.testa is None:
            raise ValueError("Innesto solo d'ingresso: nessuna uscita fine")
        grezza = self.testa(self.norma(fini).permute(0, 3, 1, 2))
        return F.pixel_shuffle(grezza, self.spec.patch)[..., : self.forma[0], : self.forma[1]]


__all__ = [
    "COMPONENTI_INNESTO",
    "Innesto",
    "InnestoSpec",
    "UsciteInnesto",
    "blocco_innesto",
    "centri_token_fini",
    "uscita_grossa",
]
