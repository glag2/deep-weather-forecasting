"""Test di `dwf.neve24`: somme a 24 ore, contingenza, SEDI ed errori nei giorni nevosi."""

from __future__ import annotations

import numpy as np
import pytest

from dwf.neve24 import Contingenza, errore_giorni_nevosi, sedi, somme_24h


def test_somme_24h_non_sovrapposte_e_scarta_giorni_incompleti() -> None:
    serie = np.arange(9, dtype=float).reshape(9, 1)
    assert somme_24h(serie)[:, 0].tolist() == [0 + 1 + 2 + 3, 4 + 5 + 6 + 7]
    with pytest.raises(ValueError, match="almeno"):
        somme_24h(np.zeros((3, 2)))


def test_contingenza_conta_e_ricava_i_tassi() -> None:
    previsti = np.array([12.0, 12.0, 0.0, 0.0, np.nan])
    osservati = np.array([15.0, 0.0, 11.0, 0.0, 30.0])
    tabella = Contingenza()
    tabella.aggiorna(previsti, osservati, soglia_mm=10.0, giorno="2026-02-01")
    metriche = tabella.metriche()
    assert (
        metriche["successi"],
        metriche["falsi_allarmi"],
        metriche["mancati"],
        metriche["negativi_corretti"],
    ) == (1, 1, 1, 1)
    assert metriche["tasso_successi"] == 0.5
    assert metriche["tasso_falsi_allarmi"] == 0.5
    assert metriche["bias_frequenza"] == 1.0
    assert metriche["giorni_con_evento"] == 1


def test_contingenza_rispetta_la_maschera() -> None:
    tabella = Contingenza()
    tabella.aggiorna(
        np.array([20.0, 20.0]), np.array([20.0, 0.0]), 10.0, maschera=np.array([True, False])
    )
    assert tabella.metriche()["falsi_allarmi"] == 0


def test_sedi_perfetto_casuale_e_indefinito() -> None:
    assert sedi(0.5, 0.5) == pytest.approx(0.0)
    assert sedi(0.99, 0.01) > 0.9
    assert sedi(0.01, 0.99) < -0.9
    assert np.isnan(sedi(1.0, 0.1))
    assert np.isnan(sedi(0.5, 0.0))


def test_errore_solo_dove_nevica_osservato_o_previsto() -> None:
    assoluto, con_segno, n = errore_giorni_nevosi(
        np.array([0.0, 5.0, 0.0, 0.5]), np.array([0.0, 2.0, 3.0, 0.2]), soglia_mm=1.0
    )
    assert n == 2
    assert assoluto == pytest.approx(3.0 + 3.0)
    assert con_segno == pytest.approx(3.0 - 3.0)


def test_conteggi_per_gruppo_e_metriche() -> None:
    from dwf.neve24 import conteggi_per_gruppo, metriche_da_conteggi

    previsti = np.array([[[12.0, 0.0], [12.0, 0.0]]])
    osservati = np.array([[[15.0, 11.0], [0.0, 0.0]]])
    maschere = np.array([[[True, True], [True, True]], [[True, False], [False, False]]])
    tabelle = conteggi_per_gruppo(previsti, osservati, maschere)
    assert tabelle.shape == (3, 2, 4)
    np.testing.assert_array_equal(tabelle[1, 0], [1, 1, 1, 1])
    np.testing.assert_array_equal(tabelle[1, 1], [1, 0, 0, 0])
    metriche = metriche_da_conteggi(tabelle[1, 0])
    assert metriche["tasso_successi"] == 0.5 and metriche["bias_frequenza"] == 1.0
