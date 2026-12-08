"""Hybrid local-window and compressed-global attention for WindowGistNet."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dwf.models.window_gist.layers import (
    ConditionedRMSNorm,
    SwiGLU,
    apply_rope,
    build_rope2d,
    build_window_mask,
    pad_to_window,
    window_partition,
    window_reverse,
)


def _with_sink(
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    sink: torch.Tensor | None,
    queries: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Aggiunge una chiave fittizia con logit appreso per testa e valore nullo.

    La chiave nulla e il valore nullo fanno si' che il sink sposti solo il denominatore del
    softmax: una testa puo' cosi' attendere quasi nulla invece di distribuire tutto il peso.
    """
    if sink is None:
        return key, value, mask
    zeros = key.new_zeros(*key.shape[:-2], 1, key.shape[-1])
    key = torch.cat([key, zeros], dim=-2)
    value = torch.cat([value, torch.zeros_like(zeros)], dim=-2)
    batch, heads, keys = key.shape[0], key.shape[1], key.shape[2] - 1
    base = (
        mask.expand(batch, heads, queries, keys)
        if mask is not None
        else key.new_zeros(1, 1, 1, keys).expand(batch, heads, queries, keys)
    )
    logit = sink.to(key.dtype).view(1, heads, 1, 1).expand(batch, heads, queries, 1)
    return key, value, torch.cat([base, logit], dim=-1)


class _LocalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        window: int,
        shift: int,
        dropout: float,
        attention_sink: bool = False,
        gated: bool = False,
        exclusive: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.window = window
        self.shift = shift
        self.heads = heads
        self.head_dim = dim // heads
        if self.head_dim % 4 != 0:
            raise ValueError("head dimension must be divisible by four for 2D RoPE")
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.query_norm = ConditionedRMSNorm(self.head_dim)
        self.key_norm = ConditionedRMSNorm(self.head_dim)
        self.output = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.sink = nn.Parameter(torch.zeros(heads)) if attention_sink else None
        self.gate = nn.Linear(dim, dim, bias=False) if gated else None
        # XSA (come in Limite 1B): toglie per testa la componente lungo il proprio valore;
        # coefficiente tanh(alpha) con alpha=0 all'inizio, cioe' attenzione invariata.
        self.exclusive_alpha = nn.Parameter(torch.zeros(heads)) if exclusive else None
        # Geometria costante per forma della griglia; False ricalcola ogni volta (riferimento).
        self.cache_geometry = True
        self._geometry_cache: dict[tuple, tuple] = {}

    def _geometry(
        self,
        padded_height: int,
        padded_width: int,
        pad_height: int,
        pad_width: int,
        shift: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        key = (padded_height, padded_width, pad_height, pad_width, shift, device, dtype)
        cached = self._geometry_cache.get(key)
        if cached is not None:
            return cached
        valid = torch.ones(padded_height, padded_width, device=device, dtype=dtype)
        if pad_height:
            valid[padded_height - pad_height :, :] = 0.0
        if pad_width:
            valid[:, padded_width - pad_width :] = 0.0
        if shift:
            valid = torch.roll(valid, shifts=(-shift, -shift), dims=(0, 1))
        cosine, sine = build_rope2d(padded_height, padded_width, self.head_dim, device, dtype)
        positions = torch.arange(
            padded_height * padded_width, device=device, dtype=torch.float32
        ).view(1, padded_height, padded_width, 1)
        position_windows = window_partition(positions, self.window).squeeze(-1).long()
        mask = build_window_mask(padded_height, padded_width, self.window, shift, valid, dtype)
        geometry = (cosine[position_windows], sine[position_windows], mask)
        # In inference_mode i tensori creati non sarebbero riusabili in addestramento.
        if self.cache_geometry and not torch.is_inference_mode_enabled():
            self._geometry_cache[key] = geometry
        return geometry

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, height, width, _ = features.shape
        padded, pad_height, pad_width = pad_to_window(features, self.window)
        padded_height, padded_width = padded.shape[1:3]
        shift = self.shift if padded_height > self.window and padded_width > self.window else 0
        if shift:
            padded = torch.roll(padded, shifts=(-shift, -shift), dims=(1, 2))

        windows = window_partition(padded, self.window)
        window_count = windows.shape[0] // batch
        token_count = self.window * self.window
        query_key_value = self.qkv(windows).view(
            batch * window_count, token_count, 3, self.heads, self.head_dim
        )
        query, key, value = query_key_value.permute(2, 0, 3, 1, 4)

        cosine, sine, mask = self._geometry(
            padded_height, padded_width, pad_height, pad_width, shift,
            features.device, features.dtype,
        )
        cosine = cosine.repeat(batch, 1, 1).unsqueeze(1)
        sine = sine.repeat(batch, 1, 1).unsqueeze(1)
        query = apply_rope(self.query_norm(query), cosine, sine)
        key = apply_rope(self.key_norm(key), cosine, sine)

        if mask is not None:
            mask = mask.repeat(batch, 1, 1, 1)
        own_value = value
        key, value, mask = _with_sink(key, value, mask, self.sink, token_count)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        if self.exclusive_alpha is not None:
            direction = F.normalize(own_value.float(), dim=-1, eps=1e-4)
            projection = (attended.float() * direction).sum(-1, keepdim=True)
            alpha = torch.tanh(self.exclusive_alpha.float()).view(1, -1, 1, 1)
            attended = attended - (alpha * projection * direction).to(attended.dtype)
        attended = attended.transpose(1, 2).reshape(
            batch * window_count, token_count, self.heads * self.head_dim
        )
        if self.gate is not None:
            attended = attended * torch.sigmoid(self.gate(windows))
        merged = window_reverse(self.output(attended), self.window, padded_height, padded_width)
        if shift:
            merged = torch.roll(merged, shifts=(shift, shift), dims=(1, 2))
        return merged[:, :height, :width, :]


class _CompressedGlobalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        compression: int,
        dropout: float,
        attention_sink: bool = False,
        gated: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.compression = compression
        self.heads = heads
        self.head_dim = dim // heads
        if self.head_dim % 4 != 0:
            raise ValueError("head dimension must be divisible by four for 2D RoPE")
        self.query = nn.Linear(dim, dim, bias=False)
        self.key_value = nn.Linear(dim, dim * 2, bias=False)
        self.query_norm = ConditionedRMSNorm(self.head_dim)
        self.key_norm = ConditionedRMSNorm(self.head_dim)
        self.output = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.sink = nn.Parameter(torch.zeros(heads)) if attention_sink else None
        self.gate = nn.Linear(dim, dim, bias=False) if gated else None
        self.cache_geometry = True
        self._geometry_cache: dict[tuple, tuple] = {}

    @staticmethod
    def _centers(size: int, compression: int, device: torch.device) -> torch.Tensor:
        """Restituisce i centri nella griglia fine, anche per l'ultimo blocco parziale."""
        starts = torch.arange(0, size, compression, device=device, dtype=torch.float32)
        ends = torch.minimum(starts + compression, torch.tensor(float(size), device=device))
        return (starts + ends - 1.0) / 2.0

    def _geometry(
        self, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (height, width, device, dtype)
        cached = self._geometry_cache.get(key)
        if cached is not None:
            return cached
        compressed_height = -(-height // self.compression)
        compressed_width = -(-width // self.compression)
        query_cosine, query_sine = build_rope2d(height, width, self.head_dim, device, dtype)
        key_cosine, key_sine = build_rope2d(
            compressed_height,
            compressed_width,
            self.head_dim,
            device,
            dtype,
            row_coordinates=self._centers(height, self.compression, device),
            column_coordinates=self._centers(width, self.compression, device),
        )
        geometry = (query_cosine, query_sine, key_cosine, key_sine)
        if self.cache_geometry and not torch.is_inference_mode_enabled():
            self._geometry_cache[key] = geometry
        return geometry

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, height, width, dim = features.shape
        query_input = features.reshape(batch, height * width, dim)
        compressed_input = F.avg_pool2d(
            features.permute(0, 3, 1, 2),
            kernel_size=self.compression,
            stride=self.compression,
            ceil_mode=True,
        ).permute(0, 2, 3, 1)
        compressed_height, compressed_width = compressed_input.shape[1:3]
        compressed_tokens = compressed_input.reshape(
            batch, compressed_height * compressed_width, dim
        )

        query = self.query(query_input).view(batch, height * width, self.heads, self.head_dim)
        key_value = self.key_value(compressed_tokens).view(
            batch,
            compressed_tokens.shape[1],
            2,
            self.heads,
            self.head_dim,
        )
        key, value = key_value.permute(2, 0, 3, 1, 4)
        query = query.permute(0, 2, 1, 3)

        query_cosine, query_sine, key_cosine, key_sine = self._geometry(
            height, width, features.device, features.dtype
        )
        query = apply_rope(
            self.query_norm(query), query_cosine[None, None], query_sine[None, None]
        )
        key = apply_rope(
            self.key_norm(key), key_cosine[None, None], key_sine[None, None]
        )
        key, value, mask = _with_sink(key, value, None, self.sink, height * width)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, height, width, dim)
        if self.gate is not None:
            attended = attended * torch.sigmoid(self.gate(features))
        return self.output(attended)


class HybridAttentionBlock(nn.Module):
    """Sum local 8x8 attention with global attention over 4x4-averaged keys and values.

    With patch 4, the 261x401 grid becomes 66x101, or 6,666 tokens. Dense attention
    would expose every query to 6,666 keys. This block exposes it to 64 local keys and
    442 compressed keys, thirteen times fewer, while retaining global reach. It is the
    two-dimensional form of compressed KV attention combined with a local branch.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        shift: int,
        window: int = 8,
        compression: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        attention_sink: bool = False,
        layer_scale_init: float = 0.0,
        gated_attention: bool = False,
        exclusive_attention: bool = False,
    ) -> None:
        super().__init__()
        if window < 1 or compression < 1:
            raise ValueError("window and compression must be positive")
        if layer_scale_init < 0.0:
            raise ValueError("layer_scale_init must not be negative")
        self.drop_path = drop_path
        self.attention_norm = ConditionedRMSNorm(dim)
        # Gated attention (Qiu et al., arXiv:2505.06708): sigmoide per elemento dopo SDPA.
        self.local_branch = _LocalAttention(
            dim, heads, window, shift, dropout, attention_sink, gated_attention,
            exclusive_attention,
        )
        self.global_branch = _CompressedGlobalAttention(
            dim, heads, compression, dropout, attention_sink, gated_attention
        )
        self.ffn_norm = ConditionedRMSNorm(dim)
        self.ffn = SwiGLU(dim, int(dim * mlp_ratio))
        self.ffn_dropout = nn.Dropout(dropout)
        # LayerScale (CaiT, arXiv:2103.17239): 0 non crea parametri, i pesi salvati restano validi.
        self.attention_scale = (
            nn.Parameter(torch.full((dim,), layer_scale_init)) if layer_scale_init else None
        )
        self.ffn_scale = (
            nn.Parameter(torch.full((dim,), layer_scale_init)) if layer_scale_init else None
        )

    def _residual(self, branch: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path == 0.0:
            return branch
        keep_probability = 1.0 - self.drop_path
        mask_shape = (branch.shape[0],) + (1,) * (branch.ndim - 1)
        mask = (torch.rand(mask_shape, device=branch.device) < keep_probability).to(branch.dtype)
        return branch * mask / keep_probability

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = self.attention_norm(features)
        attention = self.local_branch(normalized) + self.global_branch(normalized)
        if self.attention_scale is not None:
            attention = attention * self.attention_scale
        features = features + self._residual(attention)
        feed_forward = self.ffn_dropout(self.ffn(self.ffn_norm(features)))
        if self.ffn_scale is not None:
            feed_forward = feed_forward * self.ffn_scale
        return features + self._residual(feed_forward)


__all__ = ["HybridAttentionBlock"]
