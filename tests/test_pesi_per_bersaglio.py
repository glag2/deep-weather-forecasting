"""Pesi gaussiani per singolo bersaglio.

Il difetto che questi test proteggono: `gaussian` moltiplica tutte le teste gaussiane, quindi
aggiungere il vento e la pressione fra i bersagli declassava la temperatura a un quarto della
massa gaussiana senza che nulla lo segnalasse.
"""

from dataclasses import dataclass, field

import pytest
import torch

from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss


@dataclass
class Pesi:
    """Sostituto di `LossWeights` con tutti i nomi dichiarati, come esige la costruzione."""

    gaussian: float = 1.0
    gaussian_per_target: dict[str, float] = field(default_factory=dict)
    gaussian_form: str = "nll"
    precip_occurrence: float = 0.0
    precip_amount: float = 0.0
    snow_fraction: float = 0.0
    snow_thresholds: float = 0.0
    spectral: float = 0.0
    gradient: float = 0.0
    tendency: float = 0.0
    water_budget: float = 0.0
    elevation_bias: float = 0.0


@dataclass
class Bersaglio:
    name: str
    head: str
    threshold: float | None = None
    reference: str | None = None


SLOT = 2
FORMA = (1, SLOT, 4, 4)


def layout_di(*nomi: str) -> OutputLayout:
    return OutputLayout.from_targets(
        [Bersaglio(name=n, head="gaussian") for n in nomi], SLOT
    )


def lotto_di(*nomi: str) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {f"target_{n}": torch.randn(FORMA) for n in nomi}


def previsione_di(layout: OutputLayout) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(1, layout.total_channels, 4, 4)


class TestCompatibilita:
    def test_senza_scostamenti_il_totale_non_cambia(self) -> None:
        """Il caso che deve restare intatto: nessuna chiave, comportamento di prima."""
        layout = layout_di("t2m")
        previsione, lotto = previsione_di(layout), lotto_di("t2m")
        senza = CompositeLoss(layout, Pesi(gaussian=1.0))(previsione, lotto)
        # Riferimento indipendente: il peso applicato a mano alla sola componente.
        atteso = 1.0 * senza.components["t2m_nll"]
        assert torch.allclose(senza.total, atteso)

    def test_una_chiave_vuota_equivale_ad_assente(self) -> None:
        layout = layout_di("t2m")
        previsione, lotto = previsione_di(layout), lotto_di("t2m")
        a = CompositeLoss(layout, Pesi(gaussian=0.7, gaussian_per_target={}))(previsione, lotto)
        b = CompositeLoss(layout, Pesi(gaussian=0.7))(previsione, lotto)
        assert torch.allclose(a.total, b.total)


class TestApplicazione:
    def test_lo_scostamento_pesa_solo_il_bersaglio_indicato(self) -> None:
        layout = layout_di("t2m", "u10")
        previsione, lotto = previsione_di(layout), lotto_di("t2m", "u10")
        pesi = Pesi(gaussian=0.25, gaussian_per_target={"t2m": 3.0})
        esito = CompositeLoss(layout, pesi)(previsione, lotto)
        atteso = 3.0 * esito.components["t2m_nll"] + 0.25 * esito.components["u10_nll"]
        assert torch.allclose(esito.total, atteso)

    def test_le_componenti_restano_non_pesate(self) -> None:
        """Convenzione del modulo: in `components` va la perdita nuda, non il prodotto."""
        layout = layout_di("t2m")
        previsione, lotto = previsione_di(layout), lotto_di("t2m")
        uno = CompositeLoss(layout, Pesi(gaussian=1.0))(previsione, lotto)
        dieci = CompositeLoss(layout, Pesi(gaussian_per_target={"t2m": 10.0}))(previsione, lotto)
        assert torch.allclose(uno.components["t2m_nll"], dieci.components["t2m_nll"])
        assert torch.allclose(dieci.total, 10.0 * uno.components["t2m_nll"])

    def test_peso_nullo_per_un_bersaglio_lo_esclude_dal_totale(self) -> None:
        layout = layout_di("t2m", "msl")
        previsione, lotto = previsione_di(layout), lotto_di("t2m", "msl")
        pesi = Pesi(gaussian=1.0, gaussian_per_target={"msl": 0.0})
        esito = CompositeLoss(layout, pesi)(previsione, lotto)
        # La componente resta osservabile, cosi' si puo' misurare senza farla influire.
        assert "msl_nll" in esito.components
        assert torch.allclose(esito.total, esito.components["t2m_nll"])

    def test_il_gradiente_non_raggiunge_un_bersaglio_a_peso_nullo(self) -> None:
        """Prova di sostanza: che sia escluso dal totale, non solo dalla somma stampata."""
        layout = layout_di("t2m", "msl")
        previsione = previsione_di(layout).requires_grad_(True)
        pesi = Pesi(gaussian=1.0, gaussian_per_target={"msl": 0.0})
        CompositeLoss(layout, pesi)(previsione, lotto_di("t2m", "msl")).total.backward()
        assert previsione.grad is not None
        # Estratto con `select`, non con indici a mano: cosi' la prova resta valida anche se
        # cambia la disposizione dei canali.
        for componente in ("mean", "log_var"):
            assert torch.count_nonzero(
                layout.select(previsione.grad, "msl", componente)
            ) == 0
        assert torch.count_nonzero(layout.select(previsione.grad, "t2m", "mean")) > 0


class TestFailClosed:
    def test_un_bersaglio_inesistente_ferma_la_costruzione(self) -> None:
        layout = layout_di("t2m")
        with pytest.raises(ValueError, match="non sono teste"):
            CompositeLoss(layout, Pesi(gaussian_per_target={"t2m_typo": 2.0}))

    def test_una_testa_non_gaussiana_non_e_ammessa(self) -> None:
        layout = OutputLayout.from_targets(
            [Bersaglio("t2m", "gaussian"), Bersaglio("tp", "hurdle", threshold=0.1)], SLOT
        )
        with pytest.raises(ValueError, match="non sono teste"):
            CompositeLoss(layout, Pesi(gaussian_per_target={"tp": 2.0}))

    def test_il_campo_assente_ferma_la_costruzione(self) -> None:
        @dataclass
        class SenzaLaMappa:
            gaussian: float = 1.0
            precip_occurrence: float = 0.0
            precip_amount: float = 0.0
            snow_fraction: float = 0.0
            snow_thresholds: float = 0.0
            spectral: float = 0.0
            gradient: float = 0.0
            tendency: float = 0.0
            water_budget: float = 0.0
            elevation_bias: float = 0.0

        with pytest.raises(ValueError, match="gaussian_per_target"):
            CompositeLoss(layout_di("t2m"), SenzaLaMappa())


class TestConfigurazione:
    def test_la_configurazione_rifiuta_un_peso_negativo(self) -> None:
        from pydantic import ValidationError

        from dwf.config import LossWeights

        with pytest.raises(ValidationError):
            LossWeights(gaussian_per_target={"t2m": -1.0})

    def test_la_configurazione_accetta_la_mappa(self) -> None:
        from dwf.config import LossWeights

        pesi = LossWeights(gaussian_per_target={"t2m": 1.0, "u10": 0.2})
        assert pesi.gaussian_per_target == {"t2m": 1.0, "u10": 0.2}

    def test_il_valore_predefinito_e_vuoto_e_non_condiviso(self) -> None:
        """Un default mutabile condiviso fra istanze e' un difetto classico."""
        from dwf.config import LossWeights

        a, b = LossWeights(), LossWeights()
        assert a.gaussian_per_target == {}
        a.gaussian_per_target["t2m"] = 5.0
        assert b.gaussian_per_target == {}
