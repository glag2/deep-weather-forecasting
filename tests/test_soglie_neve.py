"""Teste per soglia della neve fresca a 24 h (todo 7.1): configurazione, bersagli, perdita."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from dwf.config import Config
from dwf.data.dataset import TargetSpec, build_targets
from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss
from dwf.neve24 import SOGLIE_MM, conteggi_da_eventi, conteggi_per_gruppo

RADICE = Path(__file__).resolve().parents[1]


def _config(soglie: list[float] | None, peso: float = 1.0) -> Config:
    dati = Config.load(RADICE / "configs/h_6h_base.yaml", project_root=RADICE).model_dump()
    for bersaglio in dati["targets"]:
        if bersaglio["name"] == "sf":
            bersaglio["soglie_24h_mm"] = soglie
    dati["training"]["loss_weights"]["snow_thresholds"] = peso
    return Config.model_validate(dati)


def test_le_soglie_aggiungono_un_canale_per_soglia_a_sf() -> None:
    config = _config([1.0, 10.0, 20.0])
    layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)

    assert layout.threshold_components("sf") == ("soglia_0", "soglia_1", "soglia_2")
    assert layout.total_channels == config.n_output_channels


def test_soglie_ammesse_solo_crescenti_e_su_fraction_of() -> None:
    with pytest.raises(ValueError, match="crescente"):
        _config([10.0, 1.0])
    dati = _config(None).model_dump()
    dati["targets"][0]["soglie_24h_mm"] = [1.0]
    with pytest.raises(ValueError, match="fraction_of"):
        Config.model_validate(dati)


def test_il_bersaglio_somma_le_ultime_quattro_scadenze() -> None:
    spec = TargetSpec("sf", "fraction_of", None, "tp", soglie_24h_mm=(1.0, 10.0))
    specs = (TargetSpec("tp", "hurdle", 0.0001, None), spec)
    tp = np.full((9, 1, 2), 0.003, dtype=np.float32)
    sf = tp.copy()
    sf[:, 0, 1] = 0.0

    class Statistiche:
        def normalize(self, nome: str, valori: np.ndarray) -> np.ndarray:
            return valori

    bersagli = build_targets(specs, {"tp": tp, "sf": sf}, Statistiche())

    maschera = bersagli["mask_sf_soglie"].numpy()
    assert maschera[:3].sum() == 0 and maschera[3:].all()
    # 4 x 3 mm = 12 mm: supera 1 e 10 mm dove nevica, nessuna dove piove soltanto.
    assert bersagli["target_sf_soglia_0"].numpy()[3:, 0, 0].all()
    assert bersagli["target_sf_soglia_1"].numpy()[3:, 0, 0].all()
    assert not bersagli["target_sf_soglia_1"].numpy()[:, 0, 1].any()


def test_teste_presenti_con_peso_nullo_fermano_la_perdita() -> None:
    config = _config([1.0, 10.0, 20.0], peso=0.0)
    layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    with pytest.raises(ValueError, match="snow_thresholds"):
        CompositeLoss(layout, config.training.loss_weights)


def test_la_perdita_delle_teste_arriva_ai_loro_canali() -> None:
    config = _config([1.0, 10.0, 20.0])
    layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    slot, forma = config.windows.output_slots, (4, 4)
    lotto: dict[str, torch.Tensor] = {}
    for nome in ("t2m", "tcc", "u10", "v10"):
        lotto[f"target_{nome}"] = torch.zeros(1, slot, *forma)
    lotto["target_tp_occurrence"] = torch.ones(1, slot, *forma)
    lotto["target_tp_amount"] = torch.zeros(1, slot, *forma)
    lotto["mask_tp_amount"] = torch.ones(1, slot, *forma)
    lotto["target_sf_fraction"] = torch.ones(1, slot, *forma)
    lotto["mask_sf_fraction"] = torch.ones(1, slot, *forma)
    lotto["mask_sf_soglie"] = torch.ones(1, slot, *forma)
    for indice in range(3):
        lotto[f"target_sf_soglia_{indice}"] = torch.ones(1, slot, *forma)
    previsione = torch.zeros(1, layout.total_channels, *forma, requires_grad=True)

    esito = CompositeLoss(layout, config.training.loss_weights)(previsione, lotto)
    esito.total.backward()

    assert "sf_soglia_2" in esito.components
    blocco = layout.block("sf", "soglia_2")
    assert previsione.grad[:, blocco.start : blocco.stop].abs().sum() > 0


def test_eventi_decisi_equivalgono_alle_soglie_sui_mm() -> None:
    generatore = np.random.default_rng(0)
    previsti = generatore.gamma(0.5, 8.0, size=(2, 5, 5))
    osservati = generatore.gamma(0.5, 8.0, size=(2, 5, 5))
    maschere = np.ones((1, 5, 5), dtype=bool)
    eventi = np.stack([previsti >= soglia for soglia in SOGLIE_MM])

    np.testing.assert_array_equal(
        conteggi_da_eventi(eventi, osservati, maschere),
        conteggi_per_gruppo(previsti, osservati, maschere),
    )
