"""Blocchi base a token: RMSNorm condizionata, SwiGLU, RoPE 2D, attenzione a finestre e globale."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_NEG = -1.0e4


class ConditionedRMSNorm(nn.Module):
    """RMSNorm con modulazione opzionale da un vettore di condizionamento.

    Con ``cond_dim > 0`` scala e traslazione dipendono dal rumore campionato: e' il
    meccanismo di noise-conditioned normalization usato per rendere generativo il modello
    senza introdurre un decoder stocastico separato.
    """

    def __init__(self, dim: int, cond_dim: int = 0, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.cond_dim = cond_dim
        self.weight = nn.Parameter(torch.ones(dim))
        if cond_dim > 0:
            self.to_scale = nn.Linear(cond_dim, dim)
            self.to_shift = nn.Linear(cond_dim, dim)
            nn.init.zeros_(self.to_scale.weight)
            nn.init.zeros_(self.to_scale.bias)
            nn.init.zeros_(self.to_shift.weight)
            nn.init.zeros_(self.to_shift.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        normalized = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        out = normalized * self.weight
        if self.cond_dim > 0 and cond is not None:
            shape = (cond.shape[0],) + (1,) * (x.dim() - 2) + (-1,)
            out = out * (1.0 + self.to_scale(cond).view(shape)) + self.to_shift(cond).view(shape)
        return out


class SwiGLU(nn.Module):
    """FFN SwiGLU con clipping sui due rami, per contenere le attivazioni estreme."""

    def __init__(self, dim: int, hidden: int, clamp: float = 10.0) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)
        self.clamp = clamp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate(x).clamp(max=self.clamp)
        value = self.value(x).clamp(-self.clamp, self.clamp)
        return self.out(F.silu(gate) * value)


def build_rope2d(
    height: int,
    width: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 100.0,
    *,
    row_coordinates: torch.Tensor | None = None,
    column_coordinates: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coseni e seni RoPE per una griglia rettangolare, meta' dimensioni per asse.

    Le coordinate opzionali permettono posizioni continue, per esempio i centri dei
    blocchi ottenuti da un pooling con bordo parziale. Restituisce due tensori
    ``(height * width, head_dim // 2)``.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim deve essere multiplo di 4, ricevuto {head_dim}")
    pairs = head_dim // 4
    inv = base ** (-torch.arange(pairs, device=device, dtype=torch.float32) / pairs)
    rows = (
        torch.arange(height, device=device, dtype=torch.float32)
        if row_coordinates is None
        else row_coordinates.to(device=device, dtype=torch.float32)
    )
    cols = (
        torch.arange(width, device=device, dtype=torch.float32)
        if column_coordinates is None
        else column_coordinates.to(device=device, dtype=torch.float32)
    )
    if rows.ndim != 1 or rows.numel() != height:
        raise ValueError(f"row_coordinates deve avere {height} elementi")
    if cols.ndim != 1 or cols.numel() != width:
        raise ValueError(f"column_coordinates deve avere {width} elementi")
    angle_y = rows[:, None] * inv[None, :]
    angle_x = cols[:, None] * inv[None, :]
    angle = torch.cat(
        [
            angle_y[:, None, :].expand(height, width, pairs),
            angle_x[None, :, :].expand(height, width, pairs),
        ],
        dim=-1,
    ).reshape(height * width, 2 * pairs)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def apply_rope(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applica RoPE a ``(..., tokens, head_dim)`` con ``cos``/``sin``
    ``(..., tokens, head_dim // 2)``."""
    half = tensor.shape[-1] // 2
    first, second = tensor[..., :half], tensor[..., half:]
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


def pad_to_window(x: torch.Tensor, window: int) -> tuple[torch.Tensor, int, int]:
    """Pad di ``(B, H, W, C)`` fino a multipli della finestra. Ritorna anche il pad applicato."""
    height, width = x.shape[1], x.shape[2]
    pad_h = (window - height % window) % window
    pad_w = (window - width % window) % window
    if pad_h or pad_w:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    return x, pad_h, pad_w


def window_partition(x: torch.Tensor, window: int) -> torch.Tensor:
    """``(B, H, W, C)`` -> ``(B * n_windows, window * window, C)``."""
    batch, height, width, channels = x.shape
    x = x.view(batch, height // window, window, width // window, window, channels)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, window * window, channels)


def window_reverse(windows: torch.Tensor, window: int, height: int, width: int) -> torch.Tensor:
    """Inverso di :func:`window_partition`."""
    channels = windows.shape[-1]
    batch = windows.shape[0] // ((height // window) * (width // window))
    x = windows.view(batch, height // window, width // window, window, window, channels)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch, height, width, channels)


def _region_labels(
    height: int, width: int, window: int, shift: int, device: torch.device
) -> torch.Tensor:
    labels = torch.zeros(height, width, device=device)
    if shift <= 0:
        return labels
    spans = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    counter = 0
    for row_span in spans:
        for col_span in spans:
            labels[row_span, col_span] = counter
            counter += 1
    return labels


def build_window_mask(
    height: int,
    width: int,
    window: int,
    shift: int,
    valid: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Maschera additiva ``(n_windows, 1, w2, w2)`` che combina lo shift ciclico e il padding.

    ``valid`` e' la mappa ``(H, W)`` gia' ruotata che vale 1 sui token reali e 0 sul padding.
    La diagonale resta sempre ammessa, cosi' nessuna riga risulta interamente mascherata.
    """
    device = valid.device
    has_padding = bool((valid < 0.5).any())
    if shift <= 0 and not has_padding:
        return None

    labels = _region_labels(height, width, window, shift, device)
    label_windows = window_partition(labels.view(1, height, width, 1), window).squeeze(-1)
    mask = (label_windows.unsqueeze(2) != label_windows.unsqueeze(1)).to(dtype) * MASK_NEG

    valid_windows = window_partition(valid.view(1, height, width, 1), window).squeeze(-1)
    key_invalid = (valid_windows < 0.5).unsqueeze(1).expand_as(mask)
    mask = mask.masked_fill(key_invalid, MASK_NEG)

    eye = torch.eye(window * window, device=device, dtype=torch.bool)
    mask = mask.masked_fill(eye.unsqueeze(0), 0.0)
    return mask.unsqueeze(1)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} non divisibile per heads {heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = ConditionedRMSNorm(self.head_dim)
        self.k_norm = ConditionedRMSNorm(self.head_dim)

    def attend(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, tokens, _ = x.shape
        qkv = self.qkv(x).view(batch, tokens, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        query = self.q_norm(query)
        key = self.k_norm(key)
        query = apply_rope(query, cos, sin)
        key = apply_rope(key, cos, sin)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        out = out.transpose(1, 2).reshape(batch, tokens, self.heads * self.head_dim)
        return self.proj(out)


class WindowBlock(nn.Module):
    """Blocco pre-norm con attenzione a finestre (eventualmente spostate) e FFN SwiGLU."""

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int,
        shift: int,
        cond_dim: int = 0,
        mlp_ratio: float = 4.0,
        swiglu_clamp: float = 10.0,
    ) -> None:
        super().__init__()
        self.window = window
        self.shift = shift
        self.norm1 = ConditionedRMSNorm(dim, cond_dim)
        self.norm2 = ConditionedRMSNorm(dim, cond_dim)
        self.attn = _Attention(dim, heads)
        self.ffn = SwiGLU(dim, int(dim * mlp_ratio), swiglu_clamp)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        batch, height, width, _ = x.shape
        shortcut = x
        hidden = self.norm1(x, cond)

        padded, pad_h, pad_w = pad_to_window(hidden, self.window)
        padded_h, padded_w = padded.shape[1], padded.shape[2]
        window = self.window
        shift = self.shift if (padded_h > window and padded_w > window) else 0

        valid = torch.ones(padded_h, padded_w, device=x.device, dtype=x.dtype)
        if pad_h:
            valid[padded_h - pad_h :, :] = 0.0
        if pad_w:
            valid[:, padded_w - pad_w :] = 0.0

        if shift:
            padded = torch.roll(padded, shifts=(-shift, -shift), dims=(1, 2))
            valid = torch.roll(valid, shifts=(-shift, -shift), dims=(0, 1))

        cos, sin = build_rope2d(padded_h, padded_w, self.attn.head_dim, x.device, x.dtype)
        # L'indice resta in float32: in float16 gli interi oltre 2048 non sono esatti.
        index = torch.arange(padded_h * padded_w, device=x.device, dtype=torch.float32)
        index_windows = (
            window_partition(index.view(1, padded_h, padded_w, 1), window).squeeze(-1).long()
        )
        cos_win = cos[index_windows]
        sin_win = sin[index_windows]

        mask = build_window_mask(padded_h, padded_w, window, shift, valid, x.dtype)
        windows = window_partition(padded, window)
        cos_win = cos_win.repeat(batch, 1, 1).unsqueeze(1)
        sin_win = sin_win.repeat(batch, 1, 1).unsqueeze(1)
        if mask is not None:
            mask = mask.repeat(batch, 1, 1, 1)

        attended = self.attn.attend(windows, cos_win, sin_win, mask)

        merged = window_reverse(attended, window, padded_h, padded_w)
        if shift:
            merged = torch.roll(merged, shifts=(shift, shift), dims=(1, 2))
        merged = merged[:, :height, :width, :]

        x = shortcut + merged
        return x + self.ffn(self.norm2(x, cond))


class GlobalBlock(nn.Module):
    """Attenzione densa su tutti i token: usata solo al livello piu' compresso della piramide."""

    def __init__(
        self,
        dim: int,
        heads: int,
        cond_dim: int = 0,
        mlp_ratio: float = 4.0,
        swiglu_clamp: float = 10.0,
    ) -> None:
        super().__init__()
        self.norm1 = ConditionedRMSNorm(dim, cond_dim)
        self.norm2 = ConditionedRMSNorm(dim, cond_dim)
        self.attn = _Attention(dim, heads)
        self.ffn = SwiGLU(dim, int(dim * mlp_ratio), swiglu_clamp)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        batch, height, width, channels = x.shape
        hidden = self.norm1(x, cond).view(batch, height * width, channels)
        cos, sin = build_rope2d(height, width, self.attn.head_dim, x.device, x.dtype)
        attended = self.attn.attend(
            hidden, cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0), None
        )
        x = x + attended.view(batch, height, width, channels)
        return x + self.ffn(self.norm2(x, cond))


class Downsample(nn.Module):
    """Riduzione 2x con convoluzione: gestisce dimensioni dispari senza vincoli sulla griglia."""

    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim_in, dim_out, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class Upsample(nn.Module):
    """Risalita a dimensioni esatte del livello superiore, seguita da convoluzione 3x3."""

    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim_in, dim_out, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        hidden = x.permute(0, 3, 1, 2)
        hidden = F.interpolate(hidden, size=size, mode="bilinear", align_corners=False)
        return self.conv(hidden).permute(0, 2, 3, 1)


def sinusoidal_embedding(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Embedding sinusoidale di uno scalare per campione, usato per il rumore FGN."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=values.device, dtype=torch.float32) / half
    )
    angles = values.float().unsqueeze(-1) * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1).to(values.dtype)
