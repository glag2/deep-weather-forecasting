"""Test di contratto sul prototipo di fusione con il satellite: forme, dimensioni
dispari, modalita' assente, gradienti, limiti fisici."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dwf.fusione_satellite.config import SatelliteFusionConfig  # noqa: E402
from dwf.fusione_satellite.losses import SatelliteFusionLoss, fair_crps  # noqa: E402
from dwf.fusione_satellite.model import SatelliteFusionModel  # noqa: E402
from dwf.fusione_satellite.optim import build_optimizers, newton_schulz  # noqa: E402

VARIABLES = ("t2m", "tp", "tcc")


def small_config(**overrides) -> SatelliteFusionConfig:
    base = dict(
        grid_height=37,
        grid_width=53,
        variables=VARIABLES,
        input_slots=2,
        output_slots=2,
        static_channels=2,
        satellite_slots=3,
        satellite_classes=4,
        patch_size=4,
        dim=32,
        depths=(2, 2),
        heads=(2, 4),
        window=4,
    )
    base.update(overrides)
    return SatelliteFusionConfig(**base)


def make_batch(config: SatelliteFusionConfig, batch: int = 2) -> dict:
    height, width = config.grid_height, config.grid_width
    return {
        "state": torch.randn(batch, config.input_slots, config.n_variables, height, width),
        "static": torch.randn(batch, config.static_channels, height, width),
        "satellite": torch.randint(
            0, config.satellite_classes, (batch, config.satellite_slots, height, width)
        ),
        "satellite_available": torch.ones(batch, config.satellite_slots),
        "satellite_age": torch.full((batch, config.satellite_slots), 30.0),
    }


def test_forward_shape_on_odd_grid():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    batch = make_batch(config)
    with torch.no_grad():
        out = model(**batch)
    assert out.shape == (
        2,
        config.output_slots,
        config.n_variables,
        config.grid_height,
        config.grid_width,
    )
    assert torch.isfinite(out).all()


def test_three_levels_with_global_bottleneck():
    config = small_config(dim=32, depths=(2, 2, 2), heads=(2, 4, 8))
    model = SatelliteFusionModel(config).eval()
    with torch.no_grad():
        out = model(**make_batch(config, batch=1))
    assert torch.isfinite(out).all()


def test_missing_satellite_paths_agree_in_shape():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    batch = make_batch(config)
    without = dict(batch)
    without["satellite"] = None
    without["satellite_available"] = None
    without["satellite_age"] = None

    zeroed = dict(batch)
    zeroed["satellite_available"] = torch.zeros_like(batch["satellite_available"])

    with torch.no_grad():
        a = model(**without)
        b = model(**zeroed)
        c = model(**batch)
    assert a.shape == b.shape == c.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    # Satellite assente e satellite interamente non disponibile devono coincidere.
    assert torch.allclose(a, b, atol=1e-5)


def test_partial_satellite_availability_is_accepted():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    batch = make_batch(config)
    batch["satellite_available"] = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    with torch.no_grad():
        out = model(**batch)
    assert torch.isfinite(out).all()


def test_state_shape_is_validated():
    config = small_config()
    model = SatelliteFusionModel(config)
    wrong = torch.randn(
        1, config.input_slots + 1, config.n_variables, config.grid_height, config.grid_width
    )
    with pytest.raises(ValueError):
        model(wrong)


def test_gradients_are_finite_and_nonzero():
    config = small_config()
    model = SatelliteFusionModel(config)
    torch.nn.init.normal_(model.head.weight, std=0.02)
    batch = make_batch(config)
    target = torch.randn_like(model(**batch))
    loss = SatelliteFusionLoss(config)(model(**batch), target)["total"]
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_physical_bounds_applied_in_eval_only():
    config = small_config()
    model = SatelliteFusionModel(config)
    model.set_normalization(torch.zeros(config.n_variables), torch.ones(config.n_variables))
    batch = make_batch(config)
    batch["state"][:, -1, VARIABLES.index("tp")] = -5.0
    batch["state"][:, -1, VARIABLES.index("tcc")] = 3.0

    model.eval()
    with torch.no_grad():
        out = model(**batch)
    assert float(out[:, :, VARIABLES.index("tp")].min()) >= -1e-6
    assert float(out[:, :, VARIABLES.index("tcc")].max()) <= 1.0 + 1e-6

    model.train()
    with torch.no_grad():
        raw = model(**batch)
    assert float(raw[:, :, VARIABLES.index("tp")].min()) < -1.0


def test_deterministic_without_noise():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    batch = make_batch(config)
    with torch.no_grad():
        first = model(**batch)
        second = model(**batch)
    assert torch.allclose(first, second)


def test_noise_conditioning_produces_spread():
    config = small_config(noise_dim=8)
    model = SatelliteFusionModel(config).eval()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    for module in model.modules():
        if hasattr(module, "to_scale"):
            torch.nn.init.normal_(module.to_scale.weight, std=0.1)
    batch = make_batch(config)
    with torch.no_grad():
        members = model.ensemble(4, **batch)
    assert members.shape[1] == 4
    assert float(members.std(dim=1).mean()) > 0.0


def test_epistemic_dropout_mask_is_shared_by_seed():
    config = small_config(epistemic_dropout=0.2)
    model = SatelliteFusionModel(config).eval()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    batch = make_batch(config)
    with torch.no_grad():
        a = model(**batch, dropout_seed=7)
        b = model(**batch, dropout_seed=7)
        c = model(**batch, dropout_seed=8)
    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)


def test_fair_crps_reduces_to_absolute_error_when_members_coincide():
    prediction = torch.randn(3, 2, 3, 5, 5)
    target = torch.randn_like(prediction)
    assert torch.allclose(fair_crps(prediction, prediction, target), (prediction - target).abs())


def test_fair_crps_rewards_spread():
    target = torch.zeros(1, 1, 1, 2, 2)
    collapsed = fair_crps(torch.ones_like(target), torch.ones_like(target), target).mean()
    spread = fair_crps(torch.ones_like(target), -torch.ones_like(target), target).mean()
    assert float(spread) < float(collapsed)


def test_loss_reports_pooled_component():
    config = small_config()
    loss_fn = SatelliteFusionLoss(config, pool=4)
    shape = (2, config.output_slots, config.n_variables, config.grid_height, config.grid_width)
    first, second, target = torch.randn(shape), torch.randn(shape), torch.randn(shape)
    losses = loss_fn(first, target, second)
    assert set(losses) == {"marginal", "pooled", "total"}
    assert all(torch.isfinite(value) for value in losses.values())


def test_newton_schulz_approximates_orthogonal_rows():
    matrix = torch.randn(8, 16)
    orthogonal = newton_schulz(matrix)
    gram = orthogonal @ orthogonal.T
    assert torch.allclose(gram, torch.eye(8), atol=0.2)


def test_optimizer_step_changes_parameters():
    config = small_config()
    model = SatelliteFusionModel(config)
    torch.nn.init.normal_(model.head.weight, std=0.02)
    optimizers = build_optimizers(model, lr_matrix=1e-3, lr_other=1e-3)
    assert len(optimizers) == 2

    batch = make_batch(config)
    reference = model.fusion.state_encoder.proj.weight.clone()
    attention = next(
        module.qkv.weight
        for module in model.modules()
        if hasattr(module, "qkv") and hasattr(module, "heads")
    ).clone()

    target = torch.randn(
        2, config.output_slots, config.n_variables, config.grid_height, config.grid_width
    )
    loss = SatelliteFusionLoss(config)(model(**batch), target)["total"]
    loss.backward()
    for optimizer in optimizers:
        optimizer.step()

    assert not torch.allclose(reference, model.fusion.state_encoder.proj.weight)
    updated = next(
        module.qkv.weight
        for module in model.modules()
        if hasattr(module, "qkv") and hasattr(module, "heads")
    )
    assert not torch.allclose(attention, updated)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_state_dict_roundtrip():
    config = small_config()
    model = SatelliteFusionModel(config)
    clone = SatelliteFusionModel(config)
    clone.load_state_dict(model.state_dict())
    batch = make_batch(config)
    model.eval()
    clone.eval()
    with torch.no_grad():
        assert torch.allclose(model(**batch), clone(**batch))
