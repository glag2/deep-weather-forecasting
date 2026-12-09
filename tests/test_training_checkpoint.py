from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from dwf.checkpoint import load_training_state, restore_training_state, save_training_state


def test_training_state_round_trip_restores_runtime(tmp_path) -> None:
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)

    network = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    loss = network(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    save_training_state(
        tmp_path,
        epoch=3,
        best_epoch=2,
        best_val_loss=0.25,
        history=[{"epoch": 3, "val_loss": 0.25}],
        completed=False,
        optimizer=optimizer,
        scheduler=scheduler,
        media=None,
    )
    expected = (torch.rand(3), np.random.rand(), random.random())

    restored_network = nn.Linear(2, 1)
    restored_optimizer = torch.optim.AdamW(restored_network.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restored_optimizer, lambda step: 1.0
    )
    payload = load_training_state(tmp_path)
    restore_training_state(
        payload,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        media=None,
    )
    actual = (torch.rand(3), np.random.rand(), random.random())

    assert payload["epoch"] == 3
    assert payload["best_epoch"] == 2
    assert torch.equal(expected[0], actual[0])
    assert expected[1] == actual[1]
    assert expected[2] == actual[2]
    assert restored_optimizer.state_dict()["state"]


def test_il_generatore_della_xpu_si_salva_e_si_ripristina_solo_sulla_xpu(
    tmp_path, monkeypatch
) -> None:
    """Sulla XPU lo stato porta anche il suo generatore; uno stato salvato prima, senza, si
    riprende lasciandolo com'e'; sulla CPU non si tocca."""
    stato_xpu = torch.arange(8, dtype=torch.uint8)
    impostati = []
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "get_rng_state", lambda dispositivo="xpu": stato_xpu.clone())
    monkeypatch.setattr(
        torch.xpu,
        "set_rng_state",
        lambda stato, dispositivo="xpu": impostati.append((stato.clone(), dispositivo)),
    )
    xpu = torch.device("xpu")
    network = nn.Linear(2, 1)

    def salva(cartella, dispositivo) -> dict:
        save_training_state(
            cartella,
            epoch=0,
            best_epoch=0,
            best_val_loss=1.0,
            history=[],
            completed=False,
            optimizer=torch.optim.AdamW(network.parameters(), lr=0.01),
            scheduler=None,
            media=None,
            dispositivo=dispositivo,
        )
        return load_training_state(cartella)

    def ripristina(payload, dispositivo) -> None:
        restore_training_state(
            payload,
            optimizer=torch.optim.AdamW(network.parameters(), lr=0.01),
            scheduler=None,
            media=None,
            dispositivo=dispositivo,
        )

    con_xpu = salva(tmp_path / "xpu", xpu)
    assert torch.equal(con_xpu["runtime"]["xpu_rng"], stato_xpu)
    ripristina(con_xpu, torch.device("cpu"))
    assert impostati == []
    ripristina(con_xpu, xpu)
    assert len(impostati) == 1
    assert torch.equal(impostati[0][0], stato_xpu) and impostati[0][1] == xpu
    di_prima = salva(tmp_path / "cpu", None)
    assert "xpu_rng" not in di_prima["runtime"]
    ripristina(di_prima, xpu)
    assert len(impostati) == 1
