"""Test dei termini della perdita che guardano la dinamica invece dell'esito puntuale.

Questi termini non si giudicano dal fatto che restituiscano un numero, ma dal fatto che
siano ciechi a cio' che devono ignorare e sensibili a cio' che devono punire: il termine
sui gradienti non deve vedere una traslazione costante e deve punire un campo sfocato, la
tendenza non deve vedere un errore costante nel tempo e deve punire un'evoluzione col
segno sbagliato, il bilancio d'acqua non deve vedere dove piove ma quanto.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
import torch

from dwf.config import Config
from dwf.models.heads import OutputLayout
from dwf.models.losses import (
    KEY_ELEVATION,
    KEY_SPATIAL_WEIGHT,
    KEY_START_SLOT,
    CompositeLoss,
    elevation_bias_loss,
    slot_interval_hours,
    spatial_gradient_loss,
    temporal_tendency_loss,
    water_budget_loss,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config.load(CONFIG_PATH, project_root=tmp_path)


@pytest.fixture
def layout(config: Config) -> OutputLayout:
    return OutputLayout.from_targets(config.targets, config.windows.output_slots)


class Pesi:
    """Pesi espliciti, per accendere un solo termine alla volta."""

    gaussian = 0.0
    gaussian_form = "nll"
    precip_occurrence = 0.0
    precip_amount = 0.0
    snow_fraction = 0.0
    snow_thresholds = 0.0
    spectral = 0.0
    gradient = 0.0
    tendency = 0.0
    water_budget = 0.0
    elevation_bias = 0.0

    def __init__(self, **acceso: float) -> None:
        # Per istanza e non di classe: un dizionario condiviso fra istanze si porterebbe
        # dietro gli scostamenti di un test dentro il successivo.
        self.gaussian_per_target: dict[str, float] = {}
        for nome, valore in acceso.items():
            if not hasattr(Pesi, nome):
                raise AssertionError(f"Peso inesistente nel test: {nome}")
            setattr(self, nome, valore)


def batch_finto(config: Config, altezza: int = 8, larghezza: int = 8) -> dict:
    slot = config.windows.output_slots
    generatore = torch.Generator().manual_seed(0)
    occorrenza = (
        torch.rand(1, slot, altezza, larghezza, generator=generatore) > 0.6
    ).float()
    return {
        "target_t2m": torch.randn(1, slot, altezza, larghezza, generator=generatore),
        "target_tp_occurrence": occorrenza,
        "target_tp_amount": torch.randn(1, slot, altezza, larghezza, generator=generatore),
        "mask_tp_amount": occorrenza,
        "target_sf_fraction": torch.rand(1, slot, altezza, larghezza, generator=generatore),
        "mask_sf_fraction": occorrenza,
        KEY_SPATIAL_WEIGHT: torch.rand(1, altezza, larghezza, generator=generatore) + 0.5,
        KEY_START_SLOT: torch.tensor([7], dtype=torch.int32),
    }


def campo_bersaglio(slot: int = 3, lato: int = 8) -> torch.Tensor:
    """Campo con struttura spaziale e un'evoluzione temporale, non rumore puro."""
    riga = torch.arange(lato, dtype=torch.float32).reshape(1, 1, lato, 1)
    colonna = torch.arange(lato, dtype=torch.float32).reshape(1, 1, 1, lato)
    tempo = torch.arange(slot, dtype=torch.float32).reshape(1, slot, 1, 1)
    return torch.sin(riga * 0.7) + torch.cos(colonna * 0.4) + tempo


# --------------------------------------------------------------------------- #
# Compatibilita': con i pesi nuovi a zero nulla cambia
# --------------------------------------------------------------------------- #


def test_con_i_pesi_nuovi_a_zero_la_perdita_non_cambia(
    config: Config, layout: OutputLayout
) -> None:
    """Il riferimento e' la somma pesata dei soli termini preesistenti, bit per bit."""

    class SoloVecchi:
        gaussian = 1.0
        gaussian_per_target: ClassVar[dict[str, float]] = {}
        gaussian_form = "nll"
        precip_occurrence = 0.5
        precip_amount = 1.0
        snow_fraction = 0.5
        snow_thresholds = 0.0
        spectral = 0.0
        gradient = 0.0
        tendency = 0.0
        water_budget = 0.0
        elevation_bias = 0.0

    torch.manual_seed(3)
    previsione = torch.randn(1, layout.total_channels, 8, 8)
    lotto = batch_finto(config)
    lotto[KEY_ELEVATION] = torch.rand(8, 8) * 2000.0
    esito = CompositeLoss(layout, SoloVecchi())(previsione, lotto)

    assert set(esito.components) == {
        "t2m_nll", "tp_occurrence", "tp_amount", "sf_fraction"
    }
    atteso = (
        1.0 * esito.components["t2m_nll"]
        + 0.5 * esito.components["tp_occurrence"]
        + 1.0 * esito.components["tp_amount"]
        + 0.5 * esito.components["sf_fraction"]
    )
    assert float(esito.total) == float(atteso)


def test_un_termine_spento_non_viene_registrato(
    config: Config, layout: OutputLayout
) -> None:
    """Scelta documentata: peso zero significa non calcolato e assente dalle componenti."""
    previsione = torch.zeros(1, layout.total_channels, 8, 8)
    esito = CompositeLoss(layout, Pesi(gradient=1.0))(previsione, batch_finto(config))
    assert "t2m_gradient" in esito.components
    assert "t2m_tendency" not in esito.components
    assert "tp_water_budget" not in esito.components
    assert "t2m_elevation_bias" not in esito.components


def test_i_componenti_sono_registrati_non_pesati(
    config: Config, layout: OutputLayout
) -> None:
    torch.manual_seed(5)
    previsione = torch.randn(1, layout.total_channels, 8, 8)
    lotto = batch_finto(config)
    grezzo = CompositeLoss(layout, Pesi(gradient=1.0))(previsione, lotto)
    pesato = CompositeLoss(layout, Pesi(gradient=3.0))(previsione, lotto)
    assert float(pesato.components["t2m_gradient"]) == pytest.approx(
        float(grezzo.components["t2m_gradient"])
    )
    assert float(pesato.total) == pytest.approx(3.0 * float(grezzo.total))


# --------------------------------------------------------------------------- #
# Gradienti spaziali
# --------------------------------------------------------------------------- #


def test_il_gradiente_ignora_una_traslazione_costante() -> None:
    bersaglio = campo_bersaglio()
    assert float(spatial_gradient_loss(bersaglio + 5.0, bersaglio)) == pytest.approx(
        0.0, abs=1e-10
    )


def test_il_gradiente_punisce_il_campo_sfocato() -> None:
    """Il caso che il termine esiste per punire: errore quadratico minimo, nessun fronte."""
    bersaglio = campo_bersaglio()
    piatto = bersaglio.mean(dim=(-2, -1), keepdim=True).expand_as(bersaglio)
    assert float(spatial_gradient_loss(piatto, bersaglio)) > 0.0


def test_il_gradiente_riduce_la_maschera_al_bordo() -> None:
    """Una differenza finita consuma un punto: il peso deve seguire la forma ridotta."""
    bersaglio = campo_bersaglio()
    peso = torch.ones_like(bersaglio)
    valore = spatial_gradient_loss(bersaglio * 0.5, bersaglio, peso)
    assert torch.isfinite(valore)
    assert float(valore) == pytest.approx(
        float(spatial_gradient_loss(bersaglio * 0.5, bersaglio)), rel=1e-6
    )


def test_il_gradiente_annulla_i_punti_non_validi() -> None:
    """Con la maschera tutta a zero non resta nessuna differenza ammessa."""
    bersaglio = campo_bersaglio()
    assert float(
        spatial_gradient_loss(bersaglio * 0.0, bersaglio, torch.zeros_like(bersaglio))
    ) == 0.0


# --------------------------------------------------------------------------- #
# Tendenza temporale
# --------------------------------------------------------------------------- #


def test_la_tendenza_ignora_un_errore_costante_nel_tempo() -> None:
    bersaglio = campo_bersaglio(slot=4)
    assert float(temporal_tendency_loss(bersaglio + 2.0, bersaglio)) == pytest.approx(
        0.0, abs=1e-10
    )


def test_la_tendenza_punisce_l_evoluzione_col_segno_sbagliato() -> None:
    bersaglio = campo_bersaglio(slot=4)
    rovesciata = bersaglio.flip(dims=(1,))
    assert float(temporal_tendency_loss(rovesciata, bersaglio)) > 0.0


def test_la_tendenza_normalizza_per_l_intervallo_in_ore() -> None:
    """Un intervallo di 12 ore non deve contare come una tendenza doppia di uno di 6."""
    bersaglio = torch.zeros(1, 3, 2, 2)
    previsione = torch.zeros(1, 3, 2, 2)
    # Stessa tendenza per ora: 6 unita' in 6 ore, poi 12 unita' in 12 ore.
    previsione[:, 1] = 6.0
    previsione[:, 2] = 18.0
    durate = torch.tensor([[6.0, 12.0]])
    senza = temporal_tendency_loss(previsione, bersaglio)
    con = temporal_tendency_loss(previsione, bersaglio, None, durate)
    # Senza normalizzazione i due intervalli danno contributi diversi (36 e 144),
    # con la normalizzazione entrambi valgono 1.
    assert float(senza) == pytest.approx((36.0 + 144.0) / 2.0)
    assert float(con) == pytest.approx(1.0)


def test_gli_intervalli_seguono_gli_orari_degli_slot() -> None:
    """Con slot alle 06, 12 e 18 UTC le scadenze distano 6, 6 e 12 ore, ciclicamente."""
    assert slot_interval_hours([6, 12, 18], 5, 0) == [6.0, 6.0, 12.0, 6.0]
    assert slot_interval_hours([6, 12, 18], 4, 2) == [12.0, 6.0, 6.0]


def test_la_tendenza_richiede_gli_orari_degli_slot(layout: OutputLayout) -> None:
    with pytest.raises(ValueError, match="slot_hours"):
        CompositeLoss(layout, Pesi(tendency=1.0))


def test_la_tendenza_usa_le_durate_della_configurazione(
    config: Config, layout: OutputLayout
) -> None:
    criterio = CompositeLoss(
        layout,
        Pesi(tendency=1.0),
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
    )
    previsione = torch.randn(1, layout.total_channels, 8, 8)
    esito = criterio(previsione, batch_finto(config))
    assert "t2m_tendency" in esito.components
    assert torch.isfinite(esito.components["t2m_tendency"])


def test_la_previsione_ha_gli_slot_sull_asse_uno(
    config: Config, layout: OutputLayout
) -> None:
    """La tendenza presume questo layout: se cambiasse, il termine sarebbe muto."""
    previsione = torch.zeros(2, layout.total_channels, 8, 8)
    media = layout.select(previsione, "t2m", "mean")
    assert media.shape == (2, config.windows.output_slots, 8, 8)


# --------------------------------------------------------------------------- #
# Bilancio d'acqua sul dominio
# --------------------------------------------------------------------------- #


def test_il_bilancio_e_cieco_alla_distribuzione_spaziale() -> None:
    """Documenta anche il limite del termine: non vede dove piove, solo quanto."""
    bersaglio = torch.zeros(1, 2, 4, 4)
    bersaglio[:, :, 0, 0] = 16.0
    previsione = torch.ones(1, 2, 4, 4)
    assert float(bersaglio.sum()) == float(previsione.sum())
    assert float(water_budget_loss(previsione, bersaglio)) == pytest.approx(0.0, abs=1e-10)


def test_il_bilancio_punisce_un_totale_diverso() -> None:
    bersaglio = torch.zeros(1, 2, 4, 4)
    bersaglio[:, :, 0, 0] = 16.0
    diffusa = torch.full((1, 2, 4, 4), 2.0)
    assert float(water_budget_loss(diffusa, bersaglio)) > 0.0


def test_il_bilancio_rispetta_il_peso_di_area() -> None:
    """Con peso non uniforme il totale e' quello ponderato, non quello aritmetico."""
    bersaglio = torch.zeros(1, 1, 1, 2)
    previsione = torch.tensor([[[[0.0, 2.0]]]])
    peso = torch.tensor([[[[3.0, 1.0]]]])
    atteso = ((0.0 * 3.0 + 2.0 * 1.0) / 4.0) ** 2
    assert float(water_budget_loss(previsione, bersaglio, peso)) == pytest.approx(atteso)


def test_il_bilancio_non_produce_non_numeri_senza_punti_validi() -> None:
    bersaglio = torch.zeros(1, 2, 4, 4)
    valore = water_budget_loss(bersaglio + 1.0, bersaglio, torch.zeros(1, 2, 4, 4))
    assert float(valore) == 0.0


# --------------------------------------------------------------------------- #
# Bias sistematico per fasce di quota
# --------------------------------------------------------------------------- #


def test_il_bias_di_quota_distingue_il_segno_dal_rumore() -> None:
    quota = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 100.0
    bersaglio = torch.zeros(1, 1, 4, 4)
    sistematico = torch.ones(1, 1, 4, 4)
    rumore = torch.ones(1, 1, 4, 4)
    rumore[:, :, :, ::2] = -1.0
    con_bias = float(elevation_bias_loss(sistematico, bersaglio, quota))
    con_rumore = float(elevation_bias_loss(rumore, bersaglio, quota))
    assert con_bias == pytest.approx(1.0)
    assert con_rumore < con_bias


def test_il_bias_di_quota_vede_un_bias_di_segno_opposto_per_fascia() -> None:
    """Un modello troppo caldo in basso e troppo freddo in alto non ha bias medio nullo."""
    quota = torch.zeros(1, 1, 2, 4)
    quota[:, :, :, 2:] = 2000.0
    bersaglio = torch.zeros(1, 1, 2, 4)
    previsione = torch.zeros(1, 1, 2, 4)
    previsione[:, :, :, :2] = 1.0
    previsione[:, :, :, 2:] = -1.0
    assert float(previsione.mean()) == 0.0
    assert float(elevation_bias_loss(previsione, bersaglio, quota, bands=2)) > 0.0


def test_senza_la_quota_il_termine_non_esiste(
    config: Config, layout: OutputLayout
) -> None:
    """Il dataset attuale non fornisce la quota: il termine deve tacere, non indovinare."""
    criterio = CompositeLoss(layout, Pesi(gaussian=1.0, elevation_bias=1.0))
    previsione = torch.randn(1, layout.total_channels, 8, 8)
    lotto = batch_finto(config)
    esito = criterio(previsione, lotto)
    assert "t2m_elevation_bias" not in esito.components

    lotto[KEY_ELEVATION] = torch.rand(8, 8) * 2000.0
    con_quota = criterio(previsione, lotto)
    assert "t2m_elevation_bias" in con_quota.components
    assert float(con_quota.total) != float(esito.total)


# --------------------------------------------------------------------------- #
# Derivabilita'
# --------------------------------------------------------------------------- #


def test_tutti_i_termini_nuovi_sono_derivabili(
    config: Config, layout: OutputLayout
) -> None:
    criterio = CompositeLoss(
        layout,
        Pesi(gradient=1.0, tendency=1.0, water_budget=1.0, elevation_bias=1.0),
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
    )
    previsione = torch.randn(1, layout.total_channels, 8, 8, requires_grad=True)
    lotto = batch_finto(config)
    lotto[KEY_ELEVATION] = torch.rand(8, 8) * 2000.0
    esito = criterio(previsione, lotto)
    esito.total.backward()
    assert previsione.grad is not None
    assert torch.isfinite(previsione.grad).all()
    assert float(previsione.grad.abs().sum()) > 0.0
