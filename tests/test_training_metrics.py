"""Metriche leggibili di validazione senza effetti sulla loss."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dwf.config import LossWeights
from dwf.data.features import NormStats
from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss
from dwf.train import (
    batch_anticipati,
    precipitation_validation_totals,
    run_epoch,
    t2m_readable_metrics,
)


def test_t2m_readable_metrics_usa_unita_fisiche_e_non_crea_gradiente() -> None:
    stats = NormStats(
        mean={"t2m": 10.0},
        std={"t2m": 2.0},
        transform={"t2m": "identity"},
        scale={"t2m": 1.0},
        computed_on_split="train",
    )
    prediction = torch.tensor([[[[1.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0]]]], requires_grad=True)

    metrics = t2m_readable_metrics(prediction, target, stats)

    assert metrics["t2m_mae_celsius"] == pytest.approx(2.0)
    assert metrics["t2m_smape_percent"] == pytest.approx(200.0 * 2.0 / (285.15 + 283.15))
    assert prediction.grad is None
    assert target.grad is None


def precipitation_case(wet_points: int, error_mm: float) -> tuple:
    layout = OutputLayout.from_targets([
        SimpleNamespace(name="tp", head="hurdle"),
        SimpleNamespace(name="sf", head="fraction_of"),
    ], output_slots=1)
    stats = NormStats(
        mean={"tp": 0.0}, std={"tp": 1.0}, transform={"tp": "log1p"},
        scale={"tp": 1000.0}, computed_on_split="train",
    )
    prediction = torch.zeros(1, layout.total_channels, 1, 4)
    layout.select(prediction, "tp", "amount").fill_(torch.log1p(torch.tensor(1.0)))
    occurrence = torch.zeros(1, 1, 1, 4)
    occurrence[..., :wet_points] = 1.0
    targets = {
        "target_tp_occurrence": occurrence,
        "target_tp_amount": torch.full_like(occurrence, torch.log1p(torch.tensor(1 + error_mm))),
        "mask_tp_amount": occurrence.clone(),
        "target_sf_fraction": torch.ones_like(occurrence),
        "mask_sf_fraction": occurrence.clone(),
    }
    return layout, stats, prediction, targets


def test_precipitation_metrics_units_masks_and_no_grad() -> None:
    layout, stats, prediction, targets = precipitation_case(1, 2.0)
    prediction.requires_grad_()
    targets["target_tp_amount"][..., 1:] = float("nan")
    targets["target_sf_fraction"][..., 1:] = float("nan")
    totals = precipitation_validation_totals(prediction, targets, layout, stats)
    assert totals["tp_brier"] == pytest.approx((1.0, 4))
    assert totals["tp_amount_mae_mm"] == pytest.approx((2.0, 1))
    assert totals["sf_fraction_mae"] == pytest.approx((0.5, 1))
    assert prediction.grad is None


def test_run_epoch_weights_metrics_by_valid_points_without_changing_loss() -> None:
    layout, stats, prediction, targets = precipitation_case(1, 2.0)
    _, _, other_prediction, other_targets = precipitation_case(3, 6.0)
    batches = [
        dict(features=prediction, **targets),
        dict(features=other_prediction, **other_targets),
    ]
    criterion = CompositeLoss(layout, LossWeights())
    network = torch.nn.Identity()
    plain_loss, plain_components = run_epoch(network, batches, criterion, None, None, layout)
    loss, components = run_epoch(
        network, batches, criterion, None, None, layout, readable_stats=stats
    )
    assert loss == plain_loss
    assert all(components[name] == value for name, value in plain_components.items())
    assert components["tp_brier"] == pytest.approx(0.25)
    assert components["tp_brier_count"] == 8
    assert components["tp_amount_mae_mm"] == pytest.approx(5.0)
    assert components["tp_amount_mae_mm_count"] == 4
    assert components["sf_fraction_mae"] == pytest.approx(0.5)
    assert components["sf_fraction_mae_count"] == 4


def test_no_events_records_zero_counts_without_fake_zero_mae() -> None:
    layout, stats, prediction, targets = precipitation_case(0, 2.0)
    _, metrics = run_epoch(
        torch.nn.Identity(), [dict(features=prediction, **targets)],
        CompositeLoss(layout, LossWeights()), None, None, layout, readable_stats=stats,
    )
    assert metrics["tp_brier"] == pytest.approx(0.25)
    for name in ("tp_amount_mae_mm", "sf_fraction_mae"):
        assert metrics[f"{name}_count"] == 0
        assert name not in metrics


def test_run_epoch_passa_i_token_delle_stazioni_alla_rete_e_non_alla_perdita() -> None:
    from dwf.data.dataset import KEY_STAZIONI

    layout, _, prediction, targets = precipitation_case(1, 2.0)
    stazioni = torch.randn(1, 3, 96)
    ricevute = []

    class Rete(torch.nn.Module):
        def forward(self, caratteristiche: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
            ricevute.append(token)
            return caratteristiche

    criterion = CompositeLoss(layout, LossWeights())
    con = run_epoch(
        Rete(), [{"features": prediction, KEY_STAZIONI: stazioni, **targets}],
        criterion, None, None, layout,
    )
    senza = run_epoch(
        torch.nn.Identity(), [dict(features=prediction, **targets)], criterion, None, None, layout
    )
    assert ricevute == [stazioni]
    assert con == senza


def test_batch_anticipati_tiene_ordine_e_risultato_della_copia_nel_ciclo() -> None:
    layout, stats, prediction, targets = precipitation_case(1, 2.0)
    _, _, other_prediction, other_targets = precipitation_case(3, 6.0)
    batches = [
        dict(features=prediction, **targets),
        dict(features=other_prediction, **other_targets),
    ]
    letti = [b["features"] for b in batch_anticipati(batches, torch.device("cpu"))]
    assert len(letti) == 2
    assert letti[0] is prediction and letti[1] is other_prediction
    criterion = CompositeLoss(layout, LossWeights())
    attesi = run_epoch(torch.nn.Identity(), batches, criterion, None, None, layout,
                       readable_stats=stats)
    anticipati = run_epoch(torch.nn.Identity(), batches, criterion, None, None, layout,
                           readable_stats=stats, device=torch.device("cpu"))
    assert anticipati == attesi


def test_sulla_igpu_la_copia_sul_device_si_fa_nel_thread_che_addestra(monkeypatch) -> None:
    import threading

    import dwf.train as addestramento

    thread_delle_copie = []
    copia_originale = addestramento._sul_device

    def copia(batch, device):
        thread_delle_copie.append(threading.get_ident())
        return copia_originale(batch, device)

    monkeypatch.setattr(addestramento, "memoria_condivisa", lambda device: True)
    monkeypatch.setattr(addestramento, "_sul_device", copia)
    batches = [{"features": torch.full((1,), float(valore))} for valore in range(3)]
    letti = [b["features"].item() for b in batch_anticipati(batches, torch.device("cpu"))]
    assert letti == [0.0, 1.0, 2.0]
    assert thread_delle_copie == [threading.get_ident()] * 3


def test_batch_anticipati_rilancia_gli_errori_del_loader() -> None:
    def loader():
        yield {"features": torch.zeros(1)}
        raise ValueError("finestra rotta")

    letti = []
    with pytest.raises(ValueError, match="finestra rotta"):
        for batch in batch_anticipati(loader(), torch.device("cpu")):
            letti.append(batch)
    assert len(letti) == 1
