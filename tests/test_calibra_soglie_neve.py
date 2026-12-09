"""Taratura a frequenza uguale delle soglie di neve (S0)."""

from __future__ import annotations

import numpy as np

from dwf.neve24 import somme_24h
from scripts import calibra_soglie_neve


def test_i_giorni_seguono_gli_slot_previsti_anche_a_sette_giorni() -> None:
    # 28 slot su una griglia 3 x 5: con 15 celle per giorno reshape(2, -1) falliva.
    generatore = np.random.default_rng(1)
    vera, attesa = generatore.random((2, 28, 3, 5))
    testa = generatore.random((28, 3, 5)).astype(np.float32)
    celle = np.array([0, 7, 14])
    osservati, attesi, teste = calibra_soglie_neve.giorni_per_cella(
        vera, attesa, [testa, 2 * testa], celle
    )
    assert teste is not None
    assert osservati.shape == attesi.shape == (7, 3)
    assert teste.shape == (2, 7, 3)
    np.testing.assert_allclose(osservati[5], vera[20:24].sum(axis=0).reshape(-1)[celle])
    np.testing.assert_allclose(attesi[6], attesa[24:28].sum(axis=0).reshape(-1)[celle])
    # La testa si legge alla scadenza che chiude il giorno: +144 h per il sesto.
    np.testing.assert_array_equal(teste[1, 5], 2 * testa[23].reshape(-1)[celle])


def test_a_due_giorni_i_campi_restano_quelli_di_prima() -> None:
    generatore = np.random.default_rng(2)
    vera, attesa = generatore.random((2, 8, 4, 6))
    testa = generatore.random((8, 4, 6)).astype(np.float32)
    celle = np.array([1, 5, 23])
    osservati, attesi, teste = calibra_soglie_neve.giorni_per_cella(vera, attesa, [testa], celle)
    assert teste is not None
    np.testing.assert_array_equal(osservati, somme_24h(vera).reshape(2, -1)[:, celle])
    np.testing.assert_array_equal(attesi, somme_24h(attesa).reshape(2, -1)[:, celle])
    np.testing.assert_array_equal(teste[0], testa[[3, 7]].reshape(2, -1)[:, celle])
    assert calibra_soglie_neve.giorni_per_cella(vera, attesa, [], celle)[2] is None


def test_la_separazione_fra_le_meta_copre_i_giorni_della_finestra() -> None:
    # Eventi ovunque: gli eventi di prova contano le finestre dopo il taglio e la separazione.
    for giorni, separazione in ((2, 8), (7, 28)):
        osservati = np.full((80, giorni, 1), 12.0, dtype=np.float32)
        campi = {
            "gruppi": np.array(["prova"]),
            "maschere": np.ones((1, 1), dtype=bool),
            "osservati": osservati,
            "attesi": osservati,
        }
        riga = calibra_soglie_neve.calibra(campi)[0]
        assert riga["eventi_prova"] == (80 - 40 - separazione // 2) * giorni


def test_calibra_porta_il_bias_vicino_a_uno_su_una_previsione_sottostimata() -> None:
    generatore = np.random.default_rng(0)
    osservati = generatore.gamma(0.3, 8.0, size=(60, 2, 50)).astype(np.float32)
    # Previsione perfettamente ordinata ma dimezzata: con la soglia grezza manca eventi.
    campi = {
        "gruppi": np.array(["prova"]),
        "maschere": np.ones((1, 50), dtype=bool),
        "osservati": osservati,
        "attesi": 0.5 * osservati,
    }
    righe = {
        (riga["soglia_mm"], riga["decisione"]): riga
        for riga in calibra_soglie_neve.calibra(campi)
    }
    for soglia in (1.0, 10.0):
        grezza, tarata = righe[(soglia, "grezza")], righe[(soglia, "tarata")]
        assert grezza["bias_frequenza"] < 0.8
        assert abs(tarata["bias_frequenza"] - 1.0) < 0.1
        assert tarata["valore"] < soglia


def test_calibra_valuta_le_teste_solo_sulla_propria_soglia() -> None:
    osservati = np.zeros((40, 2, 4), dtype=np.float32)
    osservati[::3] = 12.0
    teste = np.zeros((40, 3, 2, 4), dtype=np.float32)
    teste[::3, :2] = 0.4
    campi = {
        "gruppi": np.array(["prova"]),
        "maschere": np.ones((1, 4), dtype=bool),
        "osservati": osservati,
        "attesi": osservati,
        "teste": teste,
    }
    righe = calibra_soglie_neve.calibra(campi)
    nomi = {(riga["soglia_mm"], riga["previsione"]) for riga in righe}
    assert (10.0, "testa 10 mm") in nomi
    assert (10.0, "testa 1 mm") not in nomi
    testa_10 = {
        riga["decisione"]: riga for riga in righe if riga["previsione"] == "testa 10 mm"
    }
    assert testa_10["grezza"]["tasso_successi"] == 0.0
    assert testa_10["tarata"]["tasso_successi"] == 1.0
