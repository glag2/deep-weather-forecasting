"""Il rumore gaussiano sull'ingresso agisce in addestramento e mai in validazione.

Perche' questa tecnica e non altre: addestrare con rumore sull'ingresso equivale al primo
ordine a una regolarizzazione di Tikhonov sulla sensibilita' della previsione (Bishop,
Neural Computation 7(1), 1995), cioe' penalizza il modo in cui una rete memorizza un
campione piccolo. Ed e' l'unico aumento dei dati lecito qui: riflessioni e rotazioni
invertono l'orientazione del piano e produrrebbero cicloni orari nell'emisfero nord.

Il difetto che questi test impediscono: applicare il rumore anche in validazione. La misura
che decide quale checkpoint conservare diventerebbe diversa a ogni esecuzione, e i confronti
fra corse perderebbero significato.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from dwf.config import TrainingConfig


class RegistraIngressi(torch.nn.Module):
    """Rete finta che conserva cio' che ha ricevuto, per osservare il rumore applicato."""

    def __init__(self) -> None:
        super().__init__()
        self.peso = torch.nn.Parameter(torch.zeros(1))
        self.ricevuti: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.ricevuti.append(x.detach().clone())
        return x * self.peso


class TestConfigurazione:
    def test_e_spento_per_impostazione_predefinita(self) -> None:
        """Il punto di partenza deve restare quello misurato: nessun rumore."""
        assert TrainingConfig().input_noise_std == 0.0

    def test_una_deviazione_negativa_viene_rifiutata(self) -> None:
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TrainingConfig(input_noise_std=-0.1)


class TestApplicazione:
    """Verifica diretta della trasformazione, senza dipendere dal ciclo completo."""

    def test_il_rumore_cambia_l_ingresso_ma_ne_conserva_la_media(self) -> None:
        torch.manual_seed(0)
        originale = torch.zeros(1, 357, 16, 16)
        deviazione = 0.05

        perturbato = originale + torch.randn_like(originale) * deviazione

        assert not torch.equal(perturbato, originale)
        # In unita' di deviazione standard: le caratteristiche sono standardizzate, quindi
        # 0.05 deve significare il 5% della variabilita' del canale, non un valore assoluto.
        assert perturbato.std().item() == torch.tensor(deviazione).item() or abs(
            perturbato.std().item() - deviazione
        ) < 0.005
        assert abs(perturbato.mean().item()) < 0.005

    def test_due_passate_vedono_rumore_diverso(self) -> None:
        """Se il rumore fosse fisso sarebbe un bias sistematico, non una regolarizzazione."""
        originale = torch.zeros(1, 8, 4, 4)
        prima = originale + torch.randn_like(originale) * 0.1
        seconda = originale + torch.randn_like(originale) * 0.1
        assert not torch.equal(prima, seconda)


class PerditaFinta:
    """Minimo contratto che `run_epoch` usa: `.total` derivabile e `.components`."""

    def __init__(self, previsione: torch.Tensor) -> None:
        self.total = previsione.sum()
        self.components = {"finta": self.total.detach()}


class CriterioFinto:
    """Il contratto che `run_epoch` usa del criterio, non solo la chiamata.

    Oltre a essere invocabile, `run_epoch` legge i pesi dei termini dinamici per decidere se
    aggiungere al lotto la quota e la fase temporale. Una `lambda` non li ha, e un criterio
    finto piu' povero del vero farebbe fallire il test per un motivo che in produzione non
    esiste: `CompositeLoss` li dichiara sempre.
    """

    def __init__(self, *, tendenza: float = 0.0, bias_quota: float = 0.0) -> None:
        self.weight_tendency = tendenza
        self.weight_elevation_bias = bias_quota

    def __call__(
        self, previsione: torch.Tensor, bersagli: dict[str, torch.Tensor]
    ) -> PerditaFinta:
        return PerditaFinta(previsione)


class LayoutFinto:
    def apply_anchor(
        self, previsione: torch.Tensor, riferimenti: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return previsione


class TestSoloInAddestramento:
    """Il contratto piu' importante: in valutazione l'ingresso non viene toccato.

    Questi test chiamano `run_epoch` per davvero e ispezionano i tensori arrivati alla rete,
    invece di ricontrollare una condizione booleana: una verifica sulla condizione passerebbe
    anche se il rumore venisse rimosso dal ciclo.
    """

    def esegui(self, *, allena: bool, deviazione: float) -> list[torch.Tensor]:
        from dwf.data.dataset import KEY_FEATURES
        from dwf.train import run_epoch

        torch.manual_seed(0)
        rete = RegistraIngressi()
        # Ingresso costante e riconoscibile: qualunque scostamento da 1 e' rumore aggiunto.
        lotto = {KEY_FEATURES: torch.ones(1, 4, 3, 3), "t2m": torch.zeros(1, 4, 3, 3)}
        ottimizzatore = torch.optim.SGD(rete.parameters(), lr=0.0) if allena else None

        run_epoch(
            rete,
            [lotto],
            CriterioFinto(),
            ottimizzatore,
            None,
            LayoutFinto(),
            rumore_ingresso=deviazione,
        )
        return rete.ricevuti

    def test_in_addestramento_l_ingresso_viene_perturbato(self) -> None:
        ricevuti = self.esegui(allena=True, deviazione=0.1)
        assert len(ricevuti) == 1
        assert not torch.allclose(ricevuti[0], torch.ones(1, 4, 3, 3))

    def test_in_validazione_l_ingresso_arriva_intatto(self) -> None:
        """Se il rumore agisse qui, la misura che scegli il checkpoint cambierebbe a ogni corsa."""
        ricevuti = self.esegui(allena=False, deviazione=0.1)
        assert torch.equal(ricevuti[0], torch.ones(1, 4, 3, 3))

    def test_con_deviazione_nulla_l_addestramento_e_invariato(self) -> None:
        ricevuti = self.esegui(allena=True, deviazione=0.0)
        assert torch.equal(ricevuti[0], torch.ones(1, 4, 3, 3))


def test_l_avanzamento_riceve_ogni_batch_fatto() -> None:
    from dwf.data.dataset import KEY_FEATURES
    from dwf.train import run_epoch

    lotto = {KEY_FEATURES: torch.ones(1, 4, 3, 3), "t2m": torch.zeros(1, 4, 3, 3)}
    fatti: list[int] = []
    run_epoch(
        RegistraIngressi(), [lotto, lotto, lotto], CriterioFinto(), None, None, LayoutFinto(),
        avanzamento=fatti.append,
    )
    assert fatti == [1, 2, 3]


def test_lo_stato_di_avanzamento_si_riscrive_intero(tmp_path: Path) -> None:
    from dwf.train import _scrivi_avanzamento

    percorso = tmp_path / "avanzamento.json"
    _scrivi_avanzamento(percorso, {"fatti": 1})
    _scrivi_avanzamento(percorso, {"fatti": 2})
    assert json.loads(percorso.read_text(encoding="utf-8")) == {"fatti": 2}
    assert [voce.name for voce in tmp_path.iterdir()] == ["avanzamento.json"]
