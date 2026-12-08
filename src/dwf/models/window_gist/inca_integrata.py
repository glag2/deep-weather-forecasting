"""INCA a 1 km dentro gli stessi blocchi di WindowGist: una rete, due griglie di token.

I pixel INCA entrano con un patch embedding proprio, in token di `patch` km larghi quanto quelli
grossi e marcati da un vettore appreso di risoluzione, e attraversano gli stessi
`HybridAttentionBlock` della griglia grossa, con gli stessi pesi: attenzione locale a finestre
sulla propria griglia, attenzione globale su un solo insieme di chiavi (blocchi compressi grossi,
token grossi attorno al riquadro, blocchi compressi fini) con posizioni RoPE in token grossi, e
stessa FFN. La griglia grossa legge INCA e quella fine legge la grossa nella stessa attenzione,
dal primo passo. Dopo la norma d'uscita della rete, una testa fine da zero prevede media e
log-varianza a 1 km nei blocchi di `blocco_innesto`.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dwf.models.window_gist.attenzione import (
    HybridAttentionBlock,
    _CompressedGlobalAttention,
    _with_sink,
)
from dwf.models.window_gist.innesto import InnestoSpec, centri_token_fini
from dwf.models.window_gist.layers import apply_rope, build_rope2d


def rope_punti(
    posizioni: torch.Tensor, head_dim: int, dtype: torch.dtype, base: float = 100.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coseni e seni RoPE `(n, head_dim // 2)` per posizioni `(n, 2)` (riga, colonna) qualsiasi.

    Stessa disposizione e stessa base di `build_rope2d`: prima meta' dalla riga, poi la colonna.
    """
    if head_dim % 4:
        raise ValueError(f"head_dim deve essere multiplo di 4, ricevuto {head_dim}")
    coppie = head_dim // 4
    inverse = base ** (-torch.arange(coppie, device=posizioni.device, dtype=torch.float32) / coppie)
    posizioni = posizioni.to(torch.float32)
    angolo = torch.cat([posizioni[:, :1] * inverse, posizioni[:, 1:2] * inverse], dim=-1)
    return angolo.cos().to(dtype), angolo.sin().to(dtype)


def _tenuti(blocco: HybridAttentionBlock, riferimento: torch.Tensor) -> torch.Tensor | None:
    """Maschera di drop path del blocco, una per campione e uguale per le due griglie."""
    if not blocco.training or blocco.drop_path == 0.0:
        return None
    tenuta = 1.0 - blocco.drop_path
    forma = (riferimento.shape[0],) + (1,) * (riferimento.ndim - 1)
    estratti = torch.rand(forma, device=riferimento.device) < tenuta
    return estratti.to(riferimento.dtype) / tenuta


def _residuo(ramo: torch.Tensor, tenuti: torch.Tensor | None) -> torch.Tensor:
    return ramo if tenuti is None else ramo * tenuti


class IncaIntegrata(nn.Module):
    """Ingresso, passaggio nei blocchi condivisi e uscita della griglia fine INCA.

    `righe` e `colonne` `(y, x)` sono le posizioni dei pixel INCA sulla griglia grossa, in celle
    (`dwf.data.inca.geometria_innesto`); `patch_grosso` e' il patch della rete e `compressione`
    quella del ramo globale dei suoi blocchi. I token fini entrano fra le chiavi raggruppati di
    `spec.raggruppamento_chiavi`, se dato, altrimenti di `compressione`.
    """

    def __init__(
        self,
        spec: InnestoSpec,
        *,
        canali: int,
        patch_grosso: int,
        compressione: int,
        righe: np.ndarray,
        colonne: np.ndarray,
    ) -> None:
        super().__init__()
        if spec.channels != canali:
            raise ValueError("Con INCA integrata i token fini sono larghi quanto quelli grossi")
        self.spec = spec
        self.forma = tuple(int(n) for n in righe.shape)
        self.compressione = compressione
        # Raggruppamento dei token fini fra le chiavi del ramo globale; i blocchi grossi restano
        # compressi di `compressione`.
        self.raggruppamento = spec.raggruppamento_chiavi or compressione
        self.embed = nn.Conv2d(spec.in_channels, canali, kernel_size=spec.patch, stride=spec.patch)
        # Dice ai pesi condivisi quale delle due griglie stanno guardando.
        self.risoluzione = nn.Parameter(0.02 * torch.randn(canali))
        self.testa = None
        if spec.out_channels:
            self.testa = nn.Conv2d(canali, spec.out_channels * spec.patch * spec.patch, 1)
            nn.init.zeros_(self.testa.weight)
            nn.init.zeros_(self.testa.bias)

        token_y, token_x = self.griglia_token
        # In token grossi, come gli indici della griglia: la cella c sta in (c - (p - 1) / 2) / p.
        centri = centri_token_fini(righe, colonne, spec.patch)
        posizioni = torch.tensor(
            (centri - (patch_grosso - 1) / 2) / patch_grosso, dtype=torch.float32
        )
        # Stesso pooling dei token: i blocchi di bordo fanno la media dei soli token esistenti.
        compressi = F.avg_pool2d(
            posizioni.T.reshape(1, 2, token_y, token_x),
            kernel_size=self.raggruppamento,
            stride=self.raggruppamento,
            ceil_mode=True,
        ).reshape(2, -1).T
        # Token grossi attorno al riquadro, con un token di margine per lato, come `Innesto`.
        prima_riga = max(0, math.floor(float(righe.min()) / patch_grosso) - 1)
        ultima_riga = math.floor(float(righe.max()) / patch_grosso) + 2
        prima_colonna = max(0, math.floor(float(colonne.min()) / patch_grosso) - 1)
        ultima_colonna = math.floor(float(colonne.max()) / patch_grosso) + 2
        self.vicini = (prima_riga, ultima_riga, prima_colonna, ultima_colonna)
        vicini = torch.stack(
            torch.meshgrid(
                torch.arange(prima_riga, ultima_riga, dtype=torch.float32),
                torch.arange(prima_colonna, ultima_colonna, dtype=torch.float32),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)
        self.register_buffer("posizioni_fini", posizioni, persistent=False)
        self.register_buffer(
            "posizioni_chiavi_aggiunte", torch.cat([vicini, compressi]), persistent=False
        )
        self._cache_geometria: dict[tuple, tuple[torch.Tensor, ...]] = {}

    @property
    def griglia_token(self) -> tuple[int, int]:
        return -(-self.forma[0] // self.spec.patch), -(-self.forma[1] // self.spec.patch)

    def incorpora(self, inca: torch.Tensor) -> torch.Tensor:
        """`(B, C, y, x)` a 1 km -> token fini `(B, ty, tx, D)` col vettore di risoluzione."""
        if tuple(inca.shape[-2:]) != self.forma or inca.shape[1] != self.spec.in_channels:
            raise ValueError(
                f"Ingresso INCA {tuple(inca.shape[1:])}, attesi "
                f"({self.spec.in_channels}, {self.forma[0]}, {self.forma[1]})"
            )
        sotto = (-self.forma[0]) % self.spec.patch
        destra = (-self.forma[1]) % self.spec.patch
        if sotto or destra:
            inca = F.pad(inca, (0, destra, 0, sotto))
        token = self.embed(inca).permute(0, 2, 3, 1)
        return token + self.risoluzione.to(token.dtype)

    def _geometria(
        self, altezza: int, larghezza: int, head_dim: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        """RoPE delle interrogazioni (grosse, fini) e delle chiavi (compresse grosse, aggiunte)."""
        chiave = (altezza, larghezza, head_dim, device, dtype)
        trovata = self._cache_geometria.get(chiave)
        if trovata is not None:
            return trovata
        coseno_grossi, seno_grossi = build_rope2d(altezza, larghezza, head_dim, device, dtype)
        coseno_fini, seno_fini = rope_punti(self.posizioni_fini.to(device), head_dim, dtype)
        coseno_compressi, seno_compressi = build_rope2d(
            -(-altezza // self.compressione),
            -(-larghezza // self.compressione),
            head_dim,
            device,
            dtype,
            row_coordinates=_CompressedGlobalAttention._centers(altezza, self.compressione, device),
            column_coordinates=_CompressedGlobalAttention._centers(
                larghezza, self.compressione, device
            ),
        )
        coseno_aggiunte, seno_aggiunte = rope_punti(
            self.posizioni_chiavi_aggiunte.to(device), head_dim, dtype
        )
        geometria = (
            torch.cat([coseno_grossi, coseno_fini]),
            torch.cat([seno_grossi, seno_fini]),
            torch.cat([coseno_compressi, coseno_aggiunte]),
            torch.cat([seno_compressi, seno_aggiunte]),
        )
        # In inference_mode i tensori creati non sarebbero riusabili in addestramento.
        if not torch.is_inference_mode_enabled():
            self._cache_geometria[chiave] = geometria
        return geometria

    def _globale(
        self, ramo: _CompressedGlobalAttention, grossi: torch.Tensor, fini: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Il ramo globale del blocco con interrogazioni e chiavi delle due griglie insieme."""
        if ramo.compression != self.compressione:
            raise ValueError("Compressione del ramo globale diversa da quella della geometria")
        batch, altezza, larghezza, dim = grossi.shape
        _, altezza_fine, larghezza_fine, _ = fini.shape
        prima_riga, ultima_riga, prima_colonna, ultima_colonna = self.vicini
        if ultima_riga > altezza or ultima_colonna > larghezza:
            raise ValueError("Il riquadro INCA esce dalla griglia della rete")

        def compressi(token: torch.Tensor, raggruppamento: int) -> torch.Tensor:
            return (
                F.avg_pool2d(
                    token.permute(0, 3, 1, 2),
                    kernel_size=raggruppamento,
                    stride=raggruppamento,
                    ceil_mode=True,
                )
                .flatten(2)
                .transpose(1, 2)
            )

        sorgenti = torch.cat(
            [
                compressi(grossi, ramo.compression),
                grossi[:, prima_riga:ultima_riga, prima_colonna:ultima_colonna].reshape(
                    batch, -1, dim
                ),
                compressi(fini, self.raggruppamento),
            ],
            dim=1,
        )
        interrogazioni = torch.cat(
            [grossi.reshape(batch, -1, dim), fini.reshape(batch, -1, dim)], dim=1
        )
        n_interrogazioni, n_chiavi = interrogazioni.shape[1], sorgenti.shape[1]
        query = (
            ramo.query(interrogazioni)
            .view(batch, n_interrogazioni, ramo.heads, ramo.head_dim)
            .permute(0, 2, 1, 3)
        )
        key, value = (
            ramo.key_value(sorgenti)
            .view(batch, n_chiavi, 2, ramo.heads, ramo.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        coseno_q, seno_q, coseno_k, seno_k = self._geometria(
            altezza, larghezza, ramo.head_dim, grossi.device, grossi.dtype
        )
        query = apply_rope(ramo.query_norm(query), coseno_q[None, None], seno_q[None, None])
        key = apply_rope(ramo.key_norm(key), coseno_k[None, None], seno_k[None, None])
        key, value, maschera = _with_sink(key, value, None, ramo.sink, n_interrogazioni)
        attesa = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=maschera,
            dropout_p=ramo.dropout if ramo.training else 0.0,
        )
        attesa = attesa.transpose(1, 2).reshape(batch, n_interrogazioni, dim)
        if ramo.gate is not None:
            attesa = attesa * torch.sigmoid(ramo.gate(interrogazioni))
        uscita = ramo.output(attesa)
        n_grossi = altezza * larghezza
        return (
            uscita[:, :n_grossi].reshape(batch, altezza, larghezza, dim),
            uscita[:, n_grossi:].reshape(batch, altezza_fine, larghezza_fine, dim),
        )

    def blocco(
        self, blocco: HybridAttentionBlock, grossi: torch.Tensor, fini: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Un blocco della rete sulle due griglie: stessi pesi, un solo ramo globale comune."""
        norma_grossi = blocco.attention_norm(grossi)
        norma_fini = blocco.attention_norm(fini)
        globale_grossi, globale_fini = self._globale(blocco.global_branch, norma_grossi, norma_fini)
        attenzione_grossi = blocco.local_branch(norma_grossi) + globale_grossi
        attenzione_fini = blocco.local_branch(norma_fini) + globale_fini
        if blocco.attention_scale is not None:
            attenzione_grossi = attenzione_grossi * blocco.attention_scale
            attenzione_fini = attenzione_fini * blocco.attention_scale
        tenuti = _tenuti(blocco, grossi)
        grossi = grossi + _residuo(attenzione_grossi, tenuti)
        fini = fini + _residuo(attenzione_fini, tenuti)
        diretta_grossi = blocco.ffn_dropout(blocco.ffn(blocco.ffn_norm(grossi)))
        diretta_fini = blocco.ffn_dropout(blocco.ffn(blocco.ffn_norm(fini)))
        if blocco.ffn_scale is not None:
            diretta_grossi = diretta_grossi * blocco.ffn_scale
            diretta_fini = diretta_fini * blocco.ffn_scale
        tenuti = _tenuti(blocco, grossi)
        return grossi + _residuo(diretta_grossi, tenuti), fini + _residuo(diretta_fini, tenuti)

    def uscita(self, fini: torch.Tensor, norma: nn.Module) -> torch.Tensor:
        """`(B, out_channels, y, x)` dalla testa fine, dopo la norma d'uscita della rete."""
        if self.testa is None:
            raise ValueError("INCA solo d'ingresso: nessuna uscita fine")
        grezza = self.testa(norma(fini).permute(0, 3, 1, 2))
        return F.pixel_shuffle(grezza, self.spec.patch)[..., : self.forma[0], : self.forma[1]]


__all__ = ["IncaIntegrata", "rope_punti"]
