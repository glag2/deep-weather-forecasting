"""Scelta del device di training con ripiego su CPU."""

from __future__ import annotations

import pytest
import torch

from dwf.train import TrainingError, resolve_device


def test_auto_ripiega_su_cpu_senza_xpu(monkeypatch: pytest.MonkeyPatch) -> None:
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)

    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")


def test_xpu_esplicita_non_ripiega(monkeypatch: pytest.MonkeyPatch) -> None:
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)

    with pytest.raises(TrainingError, match="XPU"):
        resolve_device("xpu")


def test_auto_sceglie_xpu_se_disponibile(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(torch, "xpu"):
        pytest.skip("torch senza modulo xpu")
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)

    assert resolve_device("auto") == torch.device("xpu")


def test_device_sconosciuto_rifiutato() -> None:
    with pytest.raises(TrainingError, match="non riconosciuto"):
        resolve_device("cuda")
