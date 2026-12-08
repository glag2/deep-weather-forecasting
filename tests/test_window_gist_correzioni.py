"""Test di regressione per le coordinate RoPE e lo shift delle finestre di H."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from dwf.models.heads import OutputLayout
from dwf.models.window_gist.attenzione import _CompressedGlobalAttention
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec


class _Target:
    name = "t2m"
    head = "gaussian"


def _rope_of_ones(row: float, column: float, head_dim: int) -> torch.Tensor:
    pairs = head_dim // 4
    inverse = 100.0 ** (-torch.arange(pairs, dtype=torch.float32) / pairs)
    angles = torch.cat(
        [torch.tensor(row) * inverse, torch.tensor(column) * inverse]
    )
    cosine, sine = angles.cos(), angles.sin()
    return torch.cat([cosine - sine, cosine + sine])


def _expected_centers(size: int, compression: int) -> list[float]:
    return [
        (start + min(start + compression, size) - 1) / 2.0
        for start in range(0, size, compression)
    ]


def _identity_global_attention() -> _CompressedGlobalAttention:
    attention = _CompressedGlobalAttention(dim=8, heads=1, compression=4, dropout=0.0).eval()
    with torch.no_grad():
        attention.query.weight.copy_(torch.eye(8))
        attention.key_value.weight.zero_()
        attention.key_value.weight[:8].copy_(torch.eye(8))
        attention.key_value.weight[8:].copy_(torch.eye(8))
        attention.output.weight.copy_(torch.eye(8))
    return attention


def test_global_branch_uses_fine_grid_centers_for_scores() -> None:
    attention = _identity_global_attention()
    captured: dict[str, torch.Tensor] = {}

    def capture_scores(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **_: object,
    ) -> torch.Tensor:
        captured["query"] = query
        captured["key"] = key
        return torch.zeros_like(query)

    with patch(
        "dwf.models.window_gist.attenzione.F.scaled_dot_product_attention", capture_scores
    ):
        attention(torch.ones(1, 10, 10, 8))

    fine_row, fine_column = 4, 4
    query = captured["query"][0, 0, fine_row * 10 + fine_column]
    keys = captured["key"][0, 0]
    scores = keys @ query
    expected = torch.stack(
        [
            _rope_of_ones(row, column, 8)
            for row in _expected_centers(10, 4)
            for column in _expected_centers(10, 4)
        ]
    )
    expected_scores = expected @ _rope_of_ones(fine_row, fine_column, 8)
    assert int(scores.argmax()) == int(expected_scores.argmax())


def test_global_branch_uses_partial_border_centers() -> None:
    attention = _identity_global_attention()
    captured: dict[str, torch.Tensor] = {}

    def capture_keys(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **_: object,
    ) -> torch.Tensor:
        captured["key"] = key
        return torch.zeros_like(query)

    with patch(
        "dwf.models.window_gist.attenzione.F.scaled_dot_product_attention", capture_keys
    ):
        attention(torch.ones(1, 10, 10, 8))

    last_key = captured["key"][0, 0, -1]
    expected = _rope_of_ones(8.5, 8.5, 8)
    torch.testing.assert_close(last_key, expected)


@pytest.mark.parametrize("patch_size", [2, 4, 8])
def test_shift_crosses_window_boundary_for_each_patch(patch_size: int) -> None:
    layout = OutputLayout.from_targets([_Target()], output_slots=1)
    model = WindowGistNet(
        WindowGistSpec(
            in_channels=4,
            token_channels=32,
            patch=patch_size,
            blocks=2,
            heads=4,
        ),
        layout,
    )
    local = model.blocks[1].local_branch
    assert local.shift == local.window // 2

    # Il valore dell'attributo non basta: con shift pari alla finestra la ripartizione
    # tornerebbe quella non spostata e nessun gradiente attraverserebbe il confine.
    tokens = torch.randn(1, 24, 24, 32, requires_grad=True)
    local(tokens)[0, local.window - 1, local.window - 1].sum().backward()
    assert tokens.grad is not None
    crossing = float(tokens.grad[0, local.window, local.window - 1].abs().sum())
    assert crossing > 0.0
