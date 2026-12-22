"""Prove D ed E: rumore sui soli canali dinamici, teste per soglia della neve pesate per
rarita' e calcolate solo su terra. Tutte spente per default, con impronte invariate."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from dwf.config import Config, TrainingConfig
from dwf.data.dataset import KEY_FEATURES
from dwf.data.features import (
    GROUP_IMERG,
    GROUP_IMERG_DISPONIBILE,
    GROUP_STATE,
    GROUP_STATIC,
    GROUP_TENDENCY,
    GROUP_TIME,
    GROUP_WIND,
    InputLayout,
    NormStats,
)
from dwf.models.heads import OutputLayout
from dwf.models.losses import KEY_TERRA, CompositeLoss, pesi_soglie
from dwf.provenienza import _configurazione_canonica, impronta_configurazione
from dwf.train import (
    frequenze_soglie,
    maschera_rumore_ingresso,
    run_epoch,
    terra_per_soglie,
)

RADICE = Path(__file__).resolve().parents[1]
T0 = RADICE / "configs" / "h_6h_prova_base40.yaml"


def _t0(**modifiche: dict[str, object]) -> Config:
    """T0 con le sezioni aggiornate; `targets_sf` aggiorna il bersaglio `sf`."""
    dati = Config.load(T0, project_root=RADICE).model_dump()
    for sezione, campi in modifiche.items():
        if sezione == "targets_sf":
            next(b for b in dati["targets"] if b["name"] == "sf").update(campi)
        else:
            dati[sezione].update(campi)
    return Config.model_validate(dati)


def _entropia(p: float) -> float:
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


class RegistraIngressi(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.peso = torch.nn.Parameter(torch.ones(1))
        self.ricevuti: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.ricevuti.append(x.detach().clone())
        return x * self.peso


class PerditaFinta:
    def __init__(self, previsione: torch.Tensor) -> None:
        self.total = previsione.sum()
        self.components = {"finta": self.total.detach()}


class CriterioCheRegistra:
    """Il contratto di `run_epoch` sul criterio, piu' i bersagli ricevuti."""

    weight_tendency = 0.0
    weight_elevation_bias = 0.0

    def __init__(self) -> None:
        self.bersagli: list[dict[str, torch.Tensor]] = []

    def __call__(
        self, previsione: torch.Tensor, bersagli: dict[str, torch.Tensor]
    ) -> PerditaFinta:
        self.bersagli.append(dict(bersagli))
        return PerditaFinta(previsione)


class LayoutFinto:
    def apply_anchor(
        self, previsione: torch.Tensor, riferimenti: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return previsione


# --------------------------------------------------------------------------- #
# Impronte
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("nome", "attesa"),
    [
        ("h_6h_prova_base40", "7241af5f3755"),
        ("h_6h_finale", "844c0805f6f3"),
        ("h_6h_prova_sat40", "9e75e9c6dae7"),
        ("h_6h_prova_sat_aum40", "1207e1ab1cc0"),
    ],
)
def test_le_impronte_delle_corse_esistenti_non_cambiano(nome: str, attesa: str) -> None:
    config = Config.load(RADICE / "configs" / f"{nome}.yaml", project_root=RADICE)
    assert impronta_configurazione(config)[:12] == attesa


def test_i_campi_nuovi_spenti_restano_fuori_dall_impronta() -> None:
    canonica = _configurazione_canonica(_t0())
    assert "input_noise_canali" not in canonica["training"]
    assert "soglie_neve_solo_terra" not in canonica["training"]
    assert all("soglie_24h_frequenze" not in bersaglio for bersaglio in canonica["targets"])


def test_i_campi_nuovi_accesi_cambiano_l_impronta() -> None:
    rumore = _t0(training={"input_noise_std": 0.03})
    dinamici = _t0(training={"input_noise_std": 0.03, "input_noise_canali": "dinamici"})
    assert impronta_configurazione(dinamici) != impronta_configurazione(rumore)
    base = impronta_configurazione(_t0())
    frequenze = _t0(targets_sf={"soglie_24h_frequenze": [0.05, 0.005, 0.001]})
    assert impronta_configurazione(frequenze) != base
    assert impronta_configurazione(_t0(training={"soglie_neve_solo_terra": True})) != base


# --------------------------------------------------------------------------- #
# D: rumore sui soli canali dinamici
# --------------------------------------------------------------------------- #


def test_canali_dinamici_senza_rumore_e_un_errore_di_configurazione() -> None:
    with pytest.raises(ValidationError, match="input_noise_std"):
        TrainingConfig(input_noise_canali="dinamici")
    with pytest.raises(ValidationError):
        TrainingConfig(input_noise_std=0.03, input_noise_canali="statici")
    assert TrainingConfig(input_noise_std=0.03, input_noise_canali="dinamici")


def test_la_maschera_prende_stato_tendenze_e_vento_e_nient_altro() -> None:
    config = _t0(
        windows={"input_slots": 4, "output_slots": 4},
        features={"tendency_lags": [1, 3]},
        training={"input_noise_std": 0.03, "input_noise_canali": "dinamici"},
    )
    layout = InputLayout.from_config(config)
    maschera = maschera_rumore_ingresso(config, layout)

    assert maschera is not None and maschera.shape == (1, layout.n_channels, 1, 1)
    accesi = {indice for indice in range(layout.n_channels) if maschera[0, indice, 0, 0] == 1.0}
    dinamici = set(
        layout.indices_of_group(GROUP_STATE)
        + layout.indices_of_group(GROUP_TENDENCY)
        + layout.indices_of_group(GROUP_WIND)
    )
    assert accesi == dinamici
    # 13 variabili ERA5 in ingresso (tp e sf escluse) x 4 slot, x 2 tendenze, vento x 4.
    assert len(accesi) == 13 * 4 + 13 * 2 + 4
    ingressi_era5 = set(layout.dynamic_variables) - {"tp", "sf"}
    assert {layout.channels[indice].source_variable for indice in accesi} == ingressi_era5 | {
        "wspd"
    }
    for gruppo in (GROUP_STATIC, GROUP_TIME, GROUP_IMERG, GROUP_IMERG_DISPONIBILE):
        indici = layout.indices_of_group(gruppo)
        assert indici and not maschera[0, indici].any(), gruppo
    assert set(torch.unique(maschera).tolist()) == {0.0, 1.0}
    assert maschera_rumore_ingresso(_t0(), layout) is None


@pytest.mark.parametrize("channels_last", [False, True])
def test_il_rumore_tocca_solo_i_canali_della_maschera(channels_last: bool) -> None:
    torch.manual_seed(0)
    caratteristiche = torch.randn(2, 6, 5, 5)
    maschera = torch.zeros(1, 6, 1, 1)
    maschera[0, [0, 2, 3]] = 1.0
    rete = RegistraIngressi()
    run_epoch(
        rete, [{KEY_FEATURES: caratteristiche}], CriterioCheRegistra(),
        torch.optim.SGD(rete.parameters(), lr=0.0), None, LayoutFinto(),
        channels_last=channels_last, rumore_ingresso=0.5, maschera_rumore=maschera,
    )
    ricevuto = rete.ricevuti[0]

    assert torch.equal(ricevuto[:, [1, 4, 5]], caratteristiche[:, [1, 4, 5]])
    assert (ricevuto[:, [0, 2, 3]] != caratteristiche[:, [0, 2, 3]]).all()
    if channels_last:
        assert ricevuto.is_contiguous(memory_format=torch.channels_last)


def test_senza_ottimizzatore_niente_rumore_anche_con_la_maschera() -> None:
    caratteristiche = torch.randn(1, 6, 5, 5)
    rete = RegistraIngressi()
    run_epoch(
        rete, [{KEY_FEATURES: caratteristiche}], CriterioCheRegistra(), None, None,
        LayoutFinto(), rumore_ingresso=0.5, maschera_rumore=torch.ones(1, 6, 1, 1),
    )
    assert torch.equal(rete.ricevuti[0], caratteristiche)


# --------------------------------------------------------------------------- #
# E: configurazione
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("frequenze", "messaggio"),
    [
        ([0.05, 0.005], "una frequenza per soglia"),
        ([0.05, 0.005, 0.0], "greater than 0"),
        ([0.5, 0.005, 0.001], "less than 0.5"),
        ([0.05, 0.001, 0.005], "crescere"),
    ],
)
def test_frequenze_delle_soglie_non_valide(frequenze: list[float], messaggio: str) -> None:
    with pytest.raises(ValidationError, match=messaggio):
        _t0(targets_sf={"soglie_24h_frequenze": frequenze})


def test_frequenze_senza_soglie_rifiutate() -> None:
    with pytest.raises(ValidationError, match="richiede 'soglie_24h_mm'"):
        _t0(targets_sf={"soglie_24h_mm": None, "soglie_24h_frequenze": [0.05]})


def test_frequenze_uguali_ammesse() -> None:
    config = _t0(targets_sf={"soglie_24h_frequenze": [0.01, 0.01, 0.005]})
    assert frequenze_soglie(config) == {"sf": [0.01, 0.01, 0.005]}
    assert frequenze_soglie(_t0()) == {}


def test_solo_terra_richiede_teste_per_soglia_e_maschera_terra_mare() -> None:
    assert _t0(training={"soglie_neve_solo_terra": True}).training.soglie_neve_solo_terra
    with pytest.raises(ValidationError, match="soglie_24h_mm"):
        _t0(training={"soglie_neve_solo_terra": True}, targets_sf={"soglie_24h_mm": None})
    statici = [n for n in _t0().variables.static if n != "land_sea_mask"]
    with pytest.raises(ValidationError, match="'lsm'"):
        _t0(training={"soglie_neve_solo_terra": True}, variables={"static": statici})
    with pytest.raises(ValidationError, match="include_static"):
        _t0(
            training={"soglie_neve_solo_terra": True},
            features={"include_static": False, "topographic_radii": []},
        )


# --------------------------------------------------------------------------- #
# E: perdita
# --------------------------------------------------------------------------- #


def _layout_neve(slot: int = 2) -> OutputLayout:
    return OutputLayout.from_targets(
        [
            SimpleNamespace(name="t2m", head="gaussian"),
            SimpleNamespace(name="tp", head="hurdle"),
            SimpleNamespace(name="sf", head="fraction_of", soglie_24h_mm=[1.0, 10.0, 20.0]),
        ],
        output_slots=slot,
    )


def _lotto_neve(layout: OutputLayout) -> dict[str, torch.Tensor]:
    """Due righe x quattro colonne: terra le due colonne a sinistra, mare le altre."""
    forma = (1, layout.output_slots, 2, 4)
    terra = torch.zeros(1, 2, 4)
    terra[..., :2] = 1.0
    lotto = {
        "target_t2m": torch.zeros(forma),
        "target_tp_occurrence": torch.ones(forma),
        "target_tp_amount": torch.zeros(forma),
        "mask_tp_amount": torch.ones(forma),
        "target_sf_fraction": torch.full(forma, 0.5),
        "mask_sf_fraction": torch.ones(forma),
        "mask_sf_soglie": torch.ones(forma),
        "spatial_weight": torch.ones(1, 2, 4),
        KEY_TERRA: terra,
    }
    for indice in range(3):
        bersaglio = torch.zeros(forma)
        bersaglio[..., 2:] = 1.0
        lotto[f"target_sf_soglia_{indice}"] = bersaglio
    return lotto


def _previsione(layout: OutputLayout) -> torch.Tensor:
    previsione = torch.zeros(1, layout.total_channels, 2, 4)
    for componente in layout.threshold_components("sf"):
        blocco = layout.block("sf", componente)
        previsione[:, blocco.start : blocco.stop] = -4.0
    return previsione


def test_pesi_per_rarita_dalle_frequenze() -> None:
    frequenze = [0.05, 0.005, 0.001]
    attesi = [_entropia(0.05) / _entropia(p) for p in frequenze]
    assert list(pesi_soglie(frequenze)) == pytest.approx(attesi, rel=1e-12)
    assert pesi_soglie(frequenze)[0] == 1.0
    assert pesi_soglie([0.1, 0.01]) == pytest.approx((1.0, 0.3250829733914482 / 0.056001534354847))
    criterio = CompositeLoss(
        _layout_neve(), SimpleNamespace(**_pesi()), frequenze_soglie={"sf": frequenze}
    )
    assert criterio.pesi_soglie == {"sf": pytest.approx(tuple(attesi))}


def _pesi(**campi: float) -> dict[str, object]:
    pesi: dict[str, object] = dict(
        gaussian=1.0, precip_occurrence=0.5, precip_amount=1.0, snow_fraction=0.5,
        snow_thresholds=1.0, spectral=0.0, gradient=0.0, tendency=0.0, water_budget=0.0,
        elevation_bias=0.0, gaussian_per_target={}, gaussian_form="nll",
    )
    pesi.update(campi)
    return pesi


def test_i_pesi_moltiplicano_le_soglie_e_le_componenti_restano_grezze() -> None:
    layout = _layout_neve()
    lotto, previsione = _lotto_neve(layout), _previsione(layout)
    frequenze = [0.05, 0.005, 0.001]
    pesi = SimpleNamespace(**_pesi(snow_thresholds=0.7))
    semplice = CompositeLoss(layout, pesi)(previsione, lotto)
    pesata = CompositeLoss(layout, pesi, frequenze_soglie={"sf": frequenze})(previsione, lotto)

    assert pesata.components.keys() == semplice.components.keys()
    for nome, valore in semplice.components.items():
        assert torch.equal(pesata.components[nome], valore), nome
    extra = sum(
        0.7 * (peso - 1.0) * float(semplice.components[f"sf_soglia_{indice}"])
        for indice, peso in enumerate(pesi_soglie(frequenze))
    )
    assert float(pesata.total) == pytest.approx(float(semplice.total) + extra, rel=1e-6)


def test_frequenze_di_lunghezza_sbagliata_fermano_la_perdita() -> None:
    with pytest.raises(ValueError, match="2 valori per 3 teste"):
        CompositeLoss(
            _layout_neve(), SimpleNamespace(**_pesi()), frequenze_soglie={"sf": [0.05, 0.005]}
        )
    with pytest.raises(ValueError, match="per 0 teste"):
        CompositeLoss(
            _layout_neve(), SimpleNamespace(**_pesi()), frequenze_soglie={"tp": [0.05]}
        )


def test_solo_terra_il_mare_non_conta_per_le_soglie_ma_per_il_resto_si() -> None:
    layout = _layout_neve()
    pesi = SimpleNamespace(**_pesi())
    lotto, previsione = _lotto_neve(layout), _previsione(layout)
    ovunque = CompositeLoss(layout, pesi)(previsione, lotto)
    terra = CompositeLoss(layout, pesi, soglie_solo_terra=True)(previsione, lotto)

    # Terra: bersaglio 0 con logit -4; mare: bersaglio 1 con logit -4.
    solo_terra = math.log1p(math.exp(-4.0))
    for indice in range(3):
        nome = f"sf_soglia_{indice}"
        assert float(terra.components[nome]) == pytest.approx(solo_terra, rel=1e-5)
        assert float(ovunque.components[nome]) == pytest.approx(
            (solo_terra + math.log1p(math.exp(4.0))) / 2, rel=1e-5
        )
    for nome in ("t2m_nll", "tp_occurrence", "tp_amount", "sf_fraction"):
        assert torch.equal(terra.components[nome], ovunque.components[nome]), nome

    # Il mare cambiato: le soglie non se ne accorgono, la temperatura si'.
    mare = dict(lotto)
    for indice in range(3):
        mare[f"target_sf_soglia_{indice}"] = torch.zeros_like(lotto["target_sf_soglia_0"])
    mare["target_t2m"] = lotto["target_t2m"].clone()
    mare["target_t2m"][..., 2:] = 3.0
    cambiato = CompositeLoss(layout, pesi, soglie_solo_terra=True)(previsione, mare)
    for indice in range(3):
        nome = f"sf_soglia_{indice}"
        assert torch.equal(cambiato.components[nome], terra.components[nome])
    assert float(cambiato.components["t2m_nll"]) > float(terra.components["t2m_nll"])


def test_solo_terra_senza_la_chiave_della_terra_si_ferma() -> None:
    layout = _layout_neve()
    lotto = _lotto_neve(layout)
    del lotto[KEY_TERRA]
    criterio = CompositeLoss(layout, SimpleNamespace(**_pesi()), soglie_solo_terra=True)
    with pytest.raises(KeyError, match="'terra'"):
        criterio(_previsione(layout), lotto)


# --------------------------------------------------------------------------- #
# E: la terra nel lotto
# --------------------------------------------------------------------------- #


def _stats_lsm() -> NormStats:
    return NormStats(
        mean={"lsm": 0.3}, std={"lsm": 0.45}, transform={"lsm": "identity"},
        scale={"lsm": 1.0}, computed_on_split="train",
    )


def test_la_soglia_della_terra_e_mezza_frazione_normalizzata() -> None:
    config = _t0(training={"soglie_neve_solo_terra": True})
    layout = InputLayout.from_config(config)
    canale, soglia = terra_per_soglie(config, layout, _stats_lsm())
    assert layout.channels[canale].name == "lsm"
    assert layout.channels[canale].group == GROUP_STATIC
    assert soglia == pytest.approx((0.5 - 0.3) / 0.45)
    assert terra_per_soglie(_t0(), layout, _stats_lsm()) is None


def test_run_epoch_aggiunge_la_terra_solo_se_richiesta() -> None:
    config = _t0(training={"soglie_neve_solo_terra": True})
    layout = InputLayout.from_config(config)
    stats = _stats_lsm()
    terra = terra_per_soglie(config, layout, stats)
    assert terra is not None
    frazioni = np.array([[0.0, 0.49, 0.5, 0.51, 1.0]], dtype=np.float32)
    caratteristiche = torch.zeros(1, layout.n_channels, 1, 5)
    # Come `build_input_tensor` normalizza i canali statici.
    caratteristiche[0, terra[0]] = torch.from_numpy(stats.normalize("lsm", frazioni))
    lotto = {KEY_FEATURES: caratteristiche}

    spenta = CriterioCheRegistra()
    run_epoch(torch.nn.Identity(), [lotto], spenta, None, None, LayoutFinto())
    assert KEY_TERRA not in spenta.bersagli[0]

    accesa = CriterioCheRegistra()
    run_epoch(torch.nn.Identity(), [lotto], accesa, None, None, LayoutFinto(), terra=terra)
    assert accesa.bersagli[0][KEY_TERRA].tolist() == [[[0.0, 0.0, 1.0, 1.0, 1.0]]]
