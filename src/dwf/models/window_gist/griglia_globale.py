"""ERA5 globale a 2 gradi come terza griglia di token negli stessi blocchi di WindowGist (todo A27).

I campi globali (`dwf.data.era5_globale`) entrano con un patch embedding proprio, in token di
`patch` celle da 2 gradi larghi quanto quelli grossi e marcati da un vettore appreso di
risoluzione, e attraversano gli stessi `HybridAttentionBlock` della griglia grossa con gli stessi
pesi, come INCA integrata (`inca_integrata`): attenzione locale a finestre sulla propria griglia,
un solo ramo globale per tutte le griglie e stessa FFN. Le chiavi del ramo globale sono i blocchi
compressi grossi, quelle di INCA se c'e' (token grossi attorno al riquadro e token fini raggruppati
di `InnestoSpec.raggruppamento_chiavi`) e i token globali raggruppati di `compressione`, con
posizioni RoPE in token grossi: la griglia regionale legge le correnti oltre il suo bordo
occidentale dal primo passo. La griglia globale non ha uscite. Le longitudini restano quelle dello
store, da -180 a 178: la cucitura cade agli antipodi del dominio. Con
`GlobaleSpec.interrogazioni_per_pezzo` l'attenzione del ramo globale va a pezzi di interrogazioni
con checkpoint, per la memoria dell'addestramento; il risultato non cambia.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dwf.models.window_gist.attenzione import (
    HybridAttentionBlock,
    _CompressedGlobalAttention,
    _with_sink,
)
from dwf.models.window_gist.inca_integrata import IncaIntegrata, _residuo, _tenuti, rope_punti
from dwf.models.window_gist.innesto import centri_token_fini
from dwf.models.window_gist.layers import apply_rope, build_rope2d


@dataclass(frozen=True, slots=True)
class GlobaleSpec:
    """Canali d'ingresso, lato del token in celle da 2 gradi, raggruppamento dei token fra le
    chiavi del ramo globale dei blocchi (1 = ogni token e' una chiave) e interrogazioni per pezzo
    dell'attenzione di quel ramo (None = tutte insieme; con un numero l'attenzione va a pezzi e,
    in addestramento, ogni pezzo si ricalcola nel backward invece di tenerne i punteggi)."""

    in_channels: int
    patch: int = 4
    compressione: int = 1
    interrogazioni_per_pezzo: int | None = None

    def __post_init__(self) -> None:
        if self.in_channels < 1 or self.patch < 1 or self.compressione < 1:
            raise ValueError("canali, patch e compressione della griglia globale vanno positivi")
        if self.interrogazioni_per_pezzo is not None and self.interrogazioni_per_pezzo < 1:
            raise ValueError("interrogazioni_per_pezzo della griglia globale va positivo")


def _compressi(token: torch.Tensor, compressione: int) -> torch.Tensor:
    """`(B, h, w, D)` -> `(B, n, D)`: medie su blocchi `compressione` x `compressione`; quelli di
    bordo fanno la media dei soli token esistenti, come il ramo globale dei blocchi."""
    if compressione == 1:
        return token.reshape(token.shape[0], -1, token.shape[-1])
    return (
        F.avg_pool2d(
            token.permute(0, 3, 1, 2),
            kernel_size=compressione,
            stride=compressione,
            ceil_mode=True,
        )
        .flatten(2)
        .transpose(1, 2)
    )


class GrigliaGlobale(nn.Module):
    """Ingresso e posizioni della griglia globale.

    `righe` e `colonne` `(lat, lon)` sono le posizioni delle celle globali sulla griglia grossa,
    in celle (`dwf.data.era5_globale.geometria_era5_globale`); `patch_grosso` e' il patch della
    rete.
    """

    def __init__(
        self,
        spec: GlobaleSpec,
        *,
        canali: int,
        patch_grosso: int,
        righe: np.ndarray,
        colonne: np.ndarray,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.forma = tuple(int(n) for n in righe.shape)
        self.embed = nn.Conv2d(spec.in_channels, canali, kernel_size=spec.patch, stride=spec.patch)
        # Dice ai pesi condivisi quale delle griglie stanno guardando.
        self.risoluzione = nn.Parameter(0.02 * torch.randn(canali))
        token_y, token_x = self.griglia_token
        # In token grossi, come gli indici della griglia: la cella c sta in (c - (p - 1) / 2) / p.
        centri = centri_token_fini(np.asarray(righe), np.asarray(colonne), spec.patch)
        posizioni = torch.tensor(
            (centri - (patch_grosso - 1) / 2) / patch_grosso, dtype=torch.float32
        )
        chiavi = _compressi(posizioni.reshape(1, token_y, token_x, 2), spec.compressione)[0]
        self.register_buffer("posizioni_token", posizioni, persistent=False)
        self.register_buffer("posizioni_chiavi", chiavi.contiguous(), persistent=False)
        self._cache_geometria: dict[tuple, tuple[torch.Tensor, ...]] = {}

    @property
    def griglia_token(self) -> tuple[int, int]:
        return -(-self.forma[0] // self.spec.patch), -(-self.forma[1] // self.spec.patch)

    def incorpora(self, globale: torch.Tensor) -> torch.Tensor:
        """`(B, C, lat, lon)` -> token globali `(B, ty, tx, D)` col vettore di risoluzione."""
        if tuple(globale.shape[-2:]) != self.forma or globale.shape[1] != self.spec.in_channels:
            raise ValueError(
                f"Ingresso globale {tuple(globale.shape[1:])}, attesi "
                f"({self.spec.in_channels}, {self.forma[0]}, {self.forma[1]})"
            )
        sotto = (-self.forma[0]) % self.spec.patch
        destra = (-self.forma[1]) % self.spec.patch
        if sotto or destra:
            globale = F.pad(globale, (0, destra, 0, sotto))
        token = self.embed(globale).permute(0, 2, 3, 1)
        return token + self.risoluzione.to(token.dtype)


def _geometria(
    altezza: int,
    larghezza: int,
    head_dim: int,
    compressione: int,
    device: torch.device,
    dtype: torch.dtype,
    inca: IncaIntegrata | None,
    globale: GrigliaGlobale | None,
) -> tuple[torch.Tensor, ...]:
    """RoPE delle interrogazioni (grosse, fini, globali) e delle chiavi (compresse grosse,
    aggiunte da INCA, globali), nell'ordine in cui `_attenzione_globale` le concatena."""
    cache = None if globale is None else globale._cache_geometria
    chiave = (altezza, larghezza, head_dim, compressione, device, dtype, inca is not None)
    if cache is not None and chiave in cache:
        return cache[chiave]
    interrogazioni = [build_rope2d(altezza, larghezza, head_dim, device, dtype)]
    chiavi = [
        build_rope2d(
            -(-altezza // compressione),
            -(-larghezza // compressione),
            head_dim,
            device,
            dtype,
            row_coordinates=_CompressedGlobalAttention._centers(altezza, compressione, device),
            column_coordinates=_CompressedGlobalAttention._centers(larghezza, compressione, device),
        )
    ]
    if inca is not None:
        interrogazioni.append(rope_punti(inca.posizioni_fini.to(device), head_dim, dtype))
        chiavi.append(rope_punti(inca.posizioni_chiavi_aggiunte.to(device), head_dim, dtype))
    if globale is not None:
        interrogazioni.append(rope_punti(globale.posizioni_token.to(device), head_dim, dtype))
        chiavi.append(rope_punti(globale.posizioni_chiavi.to(device), head_dim, dtype))
    geometria = (
        torch.cat([coseno for coseno, _ in interrogazioni]),
        torch.cat([seno for _, seno in interrogazioni]),
        torch.cat([coseno for coseno, _ in chiavi]),
        torch.cat([seno for _, seno in chiavi]),
    )
    # In inference_mode i tensori creati non sarebbero riusabili in addestramento.
    if cache is not None and not torch.is_inference_mode_enabled():
        cache[chiave] = geometria
    return geometria


def _attenzione_del_pezzo(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sink: torch.Tensor | None,
    dropout: float,
) -> torch.Tensor:
    key, value, maschera = _with_sink(key, value, None, sink, query.shape[2])
    return F.scaled_dot_product_attention(query, key, value, attn_mask=maschera, dropout_p=dropout)


def _attenzione_a_pezzi(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sink: torch.Tensor | None,
    dropout: float,
    pezzo: int,
) -> torch.Tensor:
    """L'attenzione a pezzi di `pezzo` interrogazioni contro tutte le chiavi: il softmax e' per
    riga, il risultato non cambia. Con il gradiente attivo ogni pezzo e' un checkpoint: punteggi,
    maschera del sink e probabilita' non restano per il backward, che li ricalcola un pezzo alla
    volta (stato del generatore conservato: stesso dropout)."""
    uscite = []
    for inizio in range(0, query.shape[2], pezzo):
        parte = query[:, :, inizio : inizio + pezzo]
        if torch.is_grad_enabled():
            uscite.append(
                checkpoint(
                    _attenzione_del_pezzo, parte, key, value, sink, dropout, use_reentrant=False
                )
            )
        else:
            uscite.append(_attenzione_del_pezzo(parte, key, value, sink, dropout))
    return torch.cat(uscite, dim=2)


def _attenzione_globale(
    ramo: _CompressedGlobalAttention,
    norme: list[torch.Tensor],
    *,
    inca: IncaIntegrata | None,
    globale: GrigliaGlobale | None,
) -> list[torch.Tensor]:
    """Il ramo globale del blocco con interrogazioni e chiavi di tutte le griglie insieme.

    `norme` sono le griglie normalizzate nell'ordine grossa, fine (con `inca`), globale (con
    `globale`); le uscite seguono lo stesso ordine.
    """
    grossi = norme[0]
    batch, altezza, larghezza, dim = grossi.shape
    sorgenti = [_compressi(grossi, ramo.compression)]
    posizione = 1
    if inca is not None:
        if ramo.compression != inca.compressione:
            raise ValueError("Compressione del ramo globale diversa da quella della geometria")
        prima_riga, ultima_riga, prima_colonna, ultima_colonna = inca.vicini
        if ultima_riga > altezza or ultima_colonna > larghezza:
            raise ValueError("Il riquadro INCA esce dalla griglia della rete")
        sorgenti.append(
            grossi[:, prima_riga:ultima_riga, prima_colonna:ultima_colonna].reshape(batch, -1, dim)
        )
        sorgenti.append(_compressi(norme[posizione], inca.raggruppamento))
        posizione += 1
    if globale is not None:
        sorgenti.append(_compressi(norme[posizione], globale.spec.compressione))
    chiavi_valori = torch.cat(sorgenti, dim=1)
    interrogazioni = torch.cat([norma.reshape(batch, -1, dim) for norma in norme], dim=1)
    n_interrogazioni, n_chiavi = interrogazioni.shape[1], chiavi_valori.shape[1]
    query = (
        ramo.query(interrogazioni)
        .view(batch, n_interrogazioni, ramo.heads, ramo.head_dim)
        .permute(0, 2, 1, 3)
    )
    key, value = (
        ramo.key_value(chiavi_valori)
        .view(batch, n_chiavi, 2, ramo.heads, ramo.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    coseno_q, seno_q, coseno_k, seno_k = _geometria(
        altezza,
        larghezza,
        ramo.head_dim,
        ramo.compression,
        grossi.device,
        grossi.dtype,
        inca,
        globale,
    )
    query = apply_rope(ramo.query_norm(query), coseno_q[None, None], seno_q[None, None])
    key = apply_rope(ramo.key_norm(key), coseno_k[None, None], seno_k[None, None])
    dropout = ramo.dropout if ramo.training else 0.0
    pezzo = None if globale is None else globale.spec.interrogazioni_per_pezzo
    if pezzo is None:
        key, value, maschera = _with_sink(key, value, None, ramo.sink, n_interrogazioni)
        attesa = F.scaled_dot_product_attention(
            query, key, value, attn_mask=maschera, dropout_p=dropout
        )
    else:
        attesa = _attenzione_a_pezzi(query, key, value, ramo.sink, dropout, pezzo)
    attesa = attesa.transpose(1, 2).reshape(batch, n_interrogazioni, dim)
    if ramo.gate is not None:
        attesa = attesa * torch.sigmoid(ramo.gate(interrogazioni))
    uscita = ramo.output(attesa)
    parti = []
    inizio = 0
    for norma in norme:
        _, righe, colonne, _ = norma.shape
        parti.append(
            uscita[:, inizio : inizio + righe * colonne].reshape(batch, righe, colonne, dim)
        )
        inizio += righe * colonne
    return parti


def blocco_condiviso(
    blocco: HybridAttentionBlock,
    grossi: torch.Tensor,
    *,
    inca: IncaIntegrata | None = None,
    fini: torch.Tensor | None = None,
    globale: GrigliaGlobale | None = None,
    lontani: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Un blocco della rete sulla griglia grossa e su quelle aggiunte (INCA `fini`, globale
    `lontani`): stessi pesi, un solo ramo globale comune. Con la sola INCA fa esattamente
    `IncaIntegrata.blocco`."""
    if (inca is None) != (fini is None) or (globale is None) != (lontani is None):
        raise ValueError("Ogni griglia aggiunta va data insieme al suo modulo")
    griglie = [griglia for griglia in (grossi, fini, lontani) if griglia is not None]
    norme = [blocco.attention_norm(griglia) for griglia in griglie]
    parti_globali = _attenzione_globale(blocco.global_branch, norme, inca=inca, globale=globale)
    attenzioni = [
        blocco.local_branch(norma) + parte
        for norma, parte in zip(norme, parti_globali, strict=True)
    ]
    if blocco.attention_scale is not None:
        attenzioni = [attenzione * blocco.attention_scale for attenzione in attenzioni]
    tenuti = _tenuti(blocco, grossi)
    griglie = [
        griglia + _residuo(attenzione, tenuti)
        for griglia, attenzione in zip(griglie, attenzioni, strict=True)
    ]
    dirette = [blocco.ffn_dropout(blocco.ffn(blocco.ffn_norm(griglia))) for griglia in griglie]
    if blocco.ffn_scale is not None:
        dirette = [diretta * blocco.ffn_scale for diretta in dirette]
    tenuti = _tenuti(blocco, griglie[0])
    uscite = [
        griglia + _residuo(diretta, tenuti)
        for griglia, diretta in zip(griglie, dirette, strict=True)
    ]
    return (
        uscite[0],
        uscite[1] if fini is not None else None,
        uscite[-1] if lontani is not None else None,
    )


__all__ = ["GlobaleSpec", "GrigliaGlobale", "blocco_condiviso"]
