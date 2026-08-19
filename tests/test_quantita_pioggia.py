"""Verifiche sull'errore della quantita' di pioggia prevista.

La testa `hurdle` prevede l'intensita' con peso pieno nella funzione di perdita, ma la
valutazione la scartava: nessuna metrica diceva quanti millimetri sbaglia il modello.
Questi test fissano la conversione in millimetri, il condizionamento alla pioggia
osservata e il segno del bias.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dwf.calibration import fit_calibrator
from dwf.data.features import NormStats, apply_transform
from dwf.evaluate import (
    MILLIMETRI_PER_METRO,
    MIN_PUNTI_PIOVOSI,
    Prediction,
    metrics_table,
    millimetri_di_pioggia,
)

# Statistiche coerenti con la configurazione reale della precipitazione: `log1p` su valori
# in metri riscalati di 1000, quindi la variabile trasformata e' in "log(1 + millimetri)".
MEDIA_TP = 0.4
DEVIAZIONE_TP = 0.9


def _statistiche() -> NormStats:
    return NormStats(
        mean={"t2m": 280.0, "tp": MEDIA_TP},
        std={"t2m": 8.0, "tp": DEVIAZIONE_TP},
        transform={"t2m": "identity", "tp": "log1p"},
        scale={"t2m": 1.0, "tp": 1000.0},
        computed_on_split="train",
    )


def _normalizza_mm(millimetri: np.ndarray) -> np.ndarray:
    """Percorso diretto: da millimetri alle unita' normalizzate della testa."""
    metri = np.asarray(millimetri, dtype=np.float64) / MILLIMETRI_PER_METRO
    trasformati = apply_transform(metri, "log1p", 1000.0)
    return (trasformati - MEDIA_TP) / DEVIAZIONE_TP


def _valore(tabella: pl.DataFrame, metrica: str) -> float:
    righe = tabella.filter(
        (pl.col("variable") == "tp")
        & (pl.col("metric") == metrica)
        & (pl.col("lead_slot") == -1)
        & (pl.col("month") == -1)
    )
    assert righe.height == 1, f"attesa una riga per {metrica!r}, trovate {righe.height}"
    return float(righe["value"][0])


def _conteggio(tabella: pl.DataFrame, metrica: str) -> int:
    righe = tabella.filter(
        (pl.col("variable") == "tp")
        & (pl.col("metric") == metrica)
        & (pl.col("lead_slot") == -1)
        & (pl.col("month") == -1)
    )
    return int(righe["n_values"][0])


def _previsione(
    previsti_mm: np.ndarray, osservati_mm: np.ndarray, occorrenza: np.ndarray
) -> Prediction:
    quanti = occorrenza.size
    return Prediction(
        t2m_mean=np.zeros(quanti, dtype=np.float32),
        t2m_target=np.zeros(quanti, dtype=np.float32),
        tp_probability=occorrenza.astype(np.float32),
        tp_occurrence=occorrenza.astype(np.float32),
        month=np.full(quanti, 6, dtype=np.int16),
        lead=np.zeros(quanti, dtype=np.int16),
        tp_amount=_normalizza_mm(previsti_mm).astype(np.float32),
        tp_amount_target=_normalizza_mm(osservati_mm).astype(np.float32),
    )


class TestConversioneInMillimetri:
    def test_andata_e_ritorno_restituisce_i_millimetri_di_partenza(self) -> None:
        attesi = np.array([0.0, 0.1, 1.0, 5.0, 42.0, 130.0])
        ricostruiti = millimetri_di_pioggia(_normalizza_mm(attesi), _statistiche())
        assert ricostruiti == pytest.approx(attesi, abs=1e-6)

    def test_la_pioggia_negativa_diventa_zero(self) -> None:
        # Un valore destandardizzato molto negativo darebbe, dopo `expm1`, una pioggia
        # negativa: non esiste, e la previsione sensata in quel punto e' zero.
        molto_negativo = np.array([-10.0], dtype=np.float32)
        assert millimetri_di_pioggia(molto_negativo, _statistiche())[0] == 0.0

    def test_non_divide_per_la_scala_una_seconda_volta(self) -> None:
        """Un millimetro deve restare un millimetro, non un millesimo."""
        uno = millimetri_di_pioggia(_normalizza_mm(np.array([1.0])), _statistiche())[0]
        assert uno == pytest.approx(1.0, abs=1e-6)


class TestMetricheCondizionate:
    def test_l_errore_condizionato_ignora_i_punti_asciutti(self) -> None:
        quanti = 4 * MIN_PUNTI_PIOVOSI
        occorrenza = np.zeros(quanti, dtype=np.float32)
        occorrenza[: MIN_PUNTI_PIOVOSI] = 1.0
        osservati = np.where(occorrenza > 0.5, 10.0, 0.0)
        # Errore di 2 mm dove piove, nessun errore dove e' asciutto.
        previsti = np.where(occorrenza > 0.5, 12.0, 0.0)

        tabella = metrics_table(
            _previsione(previsti, osservati, occorrenza),
            _statistiche(),
            model="dwf",
            split="test",
            fold=0,
        )

        assert _valore(tabella, "mae_mm") == pytest.approx(2.0, abs=1e-4)
        assert _valore(tabella, "rmse_mm") == pytest.approx(2.0, abs=1e-4)
        # Sui punti asciutti l'errore e' zero, quindi la media su tutti e' un quarto.
        assert _valore(tabella, "mae_mm_tutti") == pytest.approx(0.5, abs=1e-4)

    def test_il_conteggio_registrato_e_quello_dei_punti_piovosi(self) -> None:
        quanti = 3 * MIN_PUNTI_PIOVOSI
        occorrenza = np.zeros(quanti, dtype=np.float32)
        occorrenza[: MIN_PUNTI_PIOVOSI] = 1.0
        osservati = np.where(occorrenza > 0.5, 4.0, 0.0)

        tabella = metrics_table(
            _previsione(osservati, osservati, occorrenza),
            _statistiche(),
            model="dwf",
            split="test",
            fold=0,
        )

        assert _conteggio(tabella, "mae_mm") == MIN_PUNTI_PIOVOSI
        assert _conteggio(tabella, "mae_mm_tutti") == quanti

    def test_il_bias_e_negativo_quando_il_modello_sottostima(self) -> None:
        occorrenza = np.ones(2 * MIN_PUNTI_PIOVOSI, dtype=np.float32)
        osservati = np.full(occorrenza.size, 10.0)
        previsti = np.full(occorrenza.size, 6.0)

        tabella = metrics_table(
            _previsione(previsti, osservati, occorrenza),
            _statistiche(),
            model="dwf",
            split="test",
            fold=0,
        )

        assert _valore(tabella, "bias_mm") == pytest.approx(-4.0, abs=1e-4)

    def test_il_bias_e_positivo_quando_il_modello_sovrastima(self) -> None:
        occorrenza = np.ones(2 * MIN_PUNTI_PIOVOSI, dtype=np.float32)
        osservati = np.full(occorrenza.size, 3.0)
        previsti = np.full(occorrenza.size, 7.5)

        tabella = metrics_table(
            _previsione(previsti, osservati, occorrenza),
            _statistiche(),
            model="dwf",
            split="test",
            fold=0,
        )

        assert _valore(tabella, "bias_mm") == pytest.approx(4.5, abs=1e-4)

    def test_con_pochi_punti_piovosi_la_riga_non_viene_emessa(self) -> None:
        quanti = 4 * MIN_PUNTI_PIOVOSI
        occorrenza = np.zeros(quanti, dtype=np.float32)
        occorrenza[: MIN_PUNTI_PIOVOSI - 1] = 1.0
        osservati = np.where(occorrenza > 0.5, 10.0, 0.0)

        tabella = metrics_table(
            _previsione(osservati, osservati, occorrenza),
            _statistiche(),
            model="dwf",
            split="test",
            fold=0,
        )

        condizionate = tabella.filter(pl.col("metric").is_in(["mae_mm", "rmse_mm", "bias_mm"]))
        assert condizionate.height == 0
        # La versione non condizionata resta, perche' non dipende dai punti piovosi.
        assert _valore(tabella, "mae_mm_tutti") == pytest.approx(0.0, abs=1e-6)


class TestCompatibilita:
    def _previsione_senza_quantita(self) -> Prediction:
        generatore = np.random.default_rng(3)
        quanti = 400
        vero = generatore.normal(0.0, 1.0, quanti).astype(np.float32)
        return Prediction(
            t2m_mean=(vero + generatore.normal(0.0, 0.3, quanti)).astype(np.float32),
            t2m_target=vero,
            tp_probability=generatore.uniform(0.0, 1.0, quanti).astype(np.float32),
            tp_occurrence=(generatore.uniform(0.0, 1.0, quanti) < 0.3).astype(np.float32),
            month=np.full(quanti, 6, dtype=np.int16),
            lead=np.zeros(quanti, dtype=np.int16),
        )

    def test_senza_i_campi_nuovi_la_tabella_non_cambia(self) -> None:
        senza = self._previsione_senza_quantita()
        tabella = metrics_table(
            senza, _statistiche(), model="dwf", split="test", fold=0
        )

        nuove = tabella.filter(
            pl.col("metric").is_in(["mae_mm", "rmse_mm", "bias_mm", "mae_mm_tutti"])
        )
        assert nuove.height == 0

    def test_le_metriche_preesistenti_conservano_il_loro_valore(self) -> None:
        """Aggiungere righe non deve spostare i numeri che qualcuno ha gia' pubblicato."""
        senza = self._previsione_senza_quantita()
        mm = np.where(senza.tp_occurrence > 0.5, 5.0, 0.0)
        con = Prediction(
            t2m_mean=senza.t2m_mean,
            t2m_target=senza.t2m_target,
            tp_probability=senza.tp_probability,
            tp_occurrence=senza.tp_occurrence,
            month=senza.month,
            lead=senza.lead,
            tp_amount=_normalizza_mm(mm).astype(np.float32),
            tp_amount_target=_normalizza_mm(mm).astype(np.float32),
        )

        prima = metrics_table(senza, _statistiche(), model="dwf", split="test", fold=0)
        dopo = metrics_table(con, _statistiche(), model="dwf", split="test", fold=0)

        chiavi = ["variable", "lead_slot", "month", "metric"]
        confronto = prima.join(dopo, on=chiavi, how="inner", suffix="_dopo")
        assert confronto.height == prima.height
        assert confronto["value"].to_list() == pytest.approx(
            confronto["value_dopo"].to_list(), nan_ok=True
        )


class TestCalibrazione:
    def test_with_calibrated_tp_conserva_i_campi_di_quantita(self) -> None:
        generatore = np.random.default_rng(7)
        quanti = 500
        occorrenza = (generatore.uniform(0.0, 1.0, quanti) < 0.3).astype(np.float32)
        mm = np.where(occorrenza > 0.5, 5.0, 0.0)
        previsione = _previsione(mm, mm, occorrenza)
        previsione = Prediction(
            t2m_mean=previsione.t2m_mean,
            t2m_target=previsione.t2m_target,
            tp_probability=generatore.uniform(0.0, 1.0, quanti).astype(np.float32),
            tp_occurrence=previsione.tp_occurrence,
            month=previsione.month,
            lead=previsione.lead,
            tp_amount=previsione.tp_amount,
            tp_amount_target=previsione.tp_amount_target,
        )
        calibratore = fit_calibrator(previsione.tp_probability, previsione.tp_occurrence)

        calibrata = previsione.with_calibrated_tp(calibratore)

        assert calibrata.tp_amount is not None
        assert calibrata.tp_amount_target is not None
        assert np.array_equal(calibrata.tp_amount, previsione.tp_amount)
        assert np.array_equal(calibrata.tp_amount_target, previsione.tp_amount_target)
