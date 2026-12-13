"""Test dell'ingresso satellitare del prototipo di fusione: frazioni di classe,
one-hot, provenienza."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dwf.fusione_satellite.config import SatelliteFusionConfig  # noqa: E402
from dwf.fusione_satellite.fusion import satellite_channels  # noqa: E402
from dwf.fusione_satellite.model import SatelliteFusionModel  # noqa: E402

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


def frazioni_casuali(config: SatelliteFusionConfig, batch: int = 2) -> torch.Tensor:
    grezze = torch.rand(
        batch,
        config.satellite_slots,
        config.satellite_classes,
        config.grid_height,
        config.grid_width,
    )
    return grezze / grezze.sum(dim=2, keepdim=True)


def test_one_hot_e_frazioni_producono_gli_stessi_canali():
    config = small_config()
    classi = torch.randint(
        0,
        config.satellite_classes,
        (2, config.satellite_slots, config.grid_height, config.grid_width),
    )
    equivalenti = (
        torch.nn.functional.one_hot(classi, config.satellite_classes).permute(0, 1, 4, 2, 3).float()
    )
    disponibili = torch.ones(2, config.satellite_slots)
    eta = torch.zeros(2, config.satellite_slots)

    da_classi = satellite_channels(config, classi, disponibili, eta)
    da_frazioni = satellite_channels(config, equivalenti, disponibili, eta)
    assert torch.allclose(da_classi, da_frazioni)


def test_numero_di_canali_errato_viene_rifiutato():
    config = small_config()
    sbagliate = torch.rand(1, config.satellite_slots, 3, config.grid_height, config.grid_width)
    with pytest.raises(ValueError):
        satellite_channels(config, sbagliate, None, None)


def test_dimensionalita_non_prevista_viene_rifiutata():
    config = small_config()
    with pytest.raises(ValueError):
        satellite_channels(config, torch.rand(1, config.grid_height, config.grid_width), None, None)


def test_slot_non_disponibile_azzera_le_frazioni_e_la_sua_eta():
    config = small_config()
    frazioni = frazioni_casuali(config, batch=1)
    disponibili = torch.tensor([[1.0, 0.0, 1.0]])
    eta = torch.tensor([[0.0, 120.0, 60.0]])
    canali = satellite_channels(config, frazioni, disponibili, eta)

    per_slot = config.satellite_classes + 2
    assenti = canali[:, per_slot : 2 * per_slot]
    assert float(assenti.abs().max()) == 0.0

    presenti = canali[:, 2 * per_slot : 3 * per_slot]
    assert float(presenti[:, config.satellite_classes].min()) == 1.0
    assert float(presenti[:, config.satellite_classes + 1].max()) > 0.0


def test_il_modello_accetta_le_frazioni():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    ingressi = {
        "state": torch.randn(
            2, config.input_slots, config.n_variables, config.grid_height, config.grid_width
        ),
        "static": torch.randn(2, config.static_channels, config.grid_height, config.grid_width),
        "satellite": frazioni_casuali(config),
        "satellite_available": torch.ones(2, config.satellite_slots),
        "satellite_age": torch.zeros(2, config.satellite_slots),
    }
    with torch.no_grad():
        uscita = model(**ingressi)
    assert uscita.shape == (
        2,
        config.output_slots,
        config.n_variables,
        config.grid_height,
        config.grid_width,
    )
    assert torch.isfinite(uscita).all()


def test_disponibilita_per_pixel_e_accettata():
    config = small_config()
    model = SatelliteFusionModel(config).eval()
    disponibili = torch.ones(2, config.satellite_slots, config.grid_height, config.grid_width)
    disponibili[:, :, :, : config.grid_width // 2] = 0.0
    ingressi = {
        "state": torch.randn(
            2, config.input_slots, config.n_variables, config.grid_height, config.grid_width
        ),
        "satellite": frazioni_casuali(config),
        "satellite_available": disponibili,
        "satellite_age": torch.zeros(2, config.satellite_slots),
    }
    with torch.no_grad():
        uscita = model(**ingressi)
    assert torch.isfinite(uscita).all()


def test_il_ramo_satellitare_parte_disattivato():
    config = small_config()
    model = SatelliteFusionModel(config)
    assert float(model.fusion.satellite_scale.detach()) == 0.0
