"""Raccordo INCA v2 -> v1: applicazione, salvataggio e stima a settimane alterne (senza rete)."""

import numpy as np
import pytest

from dwf.data.inca import (
    ORE_RACCORDO,
    VARIABILI_INCA,
    RaccordoInca,
    RaccordoIncaError,
    carica_raccordo,
    salva_raccordo,
)
from scripts.stima_raccordo_inca import scegli, settimane_alterne, stima_fattore, valida

Y = np.arange(220_000, 225_000, 1000)
X = np.arange(232_000, 238_000, 1000)


def _raccordo(**metodi: str) -> RaccordoInca:
    scelti = {nome: metodi.get(nome, "nessuno") for nome in VARIABILI_INCA}
    parametri = {
        nome: np.full((len(ORE_RACCORDO), len(Y), len(X)), 2.0, np.float32)
        * np.arange(1, len(ORE_RACCORDO) + 1, dtype=np.float32)[:, None, None]
        for nome, metodo in scelti.items()
        if metodo != "nessuno"
    }
    return RaccordoInca(metodi=scelti, parametri=parametri, y=Y, x=X, descrizione={"prova": 1})


def test_scarto_e_fattore_seguono_l_ora_di_ogni_slot():
    raccordo = _raccordo(t2m="scarto", tp6="fattore")
    valori = np.ones((3, len(Y), len(X)), np.float32)
    ore = [18, 0, 6]
    np.testing.assert_allclose(raccordo.applica("t2m", valori, ore)[:, 0, 0], [9.0, 3.0, 5.0])
    np.testing.assert_allclose(raccordo.applica("tp6", valori, ore)[:, 0, 0], [8.0, 2.0, 4.0])
    assert raccordo.applica("gl", valori, ore) is valori
    with pytest.raises(RaccordoIncaError):
        raccordo.applica("t2m", valori, [0, 3, 6])


def test_raccordo_incompleto_o_incoerente_rifiutato():
    with pytest.raises(RaccordoIncaError):
        RaccordoInca(metodi={"t2m": "scarto"}, parametri={}, y=Y, x=X)
    with pytest.raises(RaccordoIncaError):
        _raccordo(t2m="media")
    buono = _raccordo(tp6="fattore")
    negativi = dict(buono.parametri)
    negativi["tp6"] = -buono.parametri["tp6"]
    with pytest.raises(RaccordoIncaError):
        RaccordoInca(metodi=buono.metodi, parametri=negativi, y=Y, x=X)
    with pytest.raises(RaccordoIncaError):
        buono.controlla_griglia(Y, X + 1000)


def test_salvato_e_ricaricato_identico(tmp_path):
    raccordo = _raccordo(t2m="scarto", gl="fattore")
    percorso = tmp_path / "raccordo.npz"
    impronta = salva_raccordo(raccordo, percorso)
    letto = carica_raccordo(percorso)
    assert len(impronta) == 64
    assert letto.metodi == raccordo.metodi
    assert letto.descrizione == {"prova": 1}
    np.testing.assert_array_equal(letto.parametri["gl"], raccordo.parametri["gl"])
    letto.controlla_griglia(Y, X)
    with pytest.raises(RaccordoIncaError):
        carica_raccordo(tmp_path / "assente.npz")


def _serie(giorni: int) -> tuple[np.ndarray, np.ndarray]:
    tempi = np.datetime64("2026-10-01T00", "h") + np.arange(giorni * 4) * np.timedelta64(6, "h")
    return tempi, tempi.astype(np.int64) % 24


def test_validazione_sceglie_lo_scarto_vero_e_scarta_il_rumore():
    generatore = np.random.default_rng(0)
    tempi, ore = _serie(56)
    pieghe = settimane_alterne(tempi)
    assert np.bincount(pieghe).tolist() == [112, 112]
    v2 = generatore.normal(5.0, 3.0, (len(tempi), len(Y), len(X)))
    scarto_vero = np.where(ore == 12, 1.5, -0.5)[:, None, None]
    v1 = v2 + scarto_vero + generatore.normal(0.0, 0.3, v2.shape)
    risultati = valida("t2m", v1, v2, ore, pieghe, (0, 0))
    assert scegli(risultati) == "scarto"
    assert risultati["scarto"]["mae"] < 0.5 * risultati["nessuno"]["mae"]
    solo_rumore = v2 + generatore.normal(0.0, 0.3, v2.shape)
    assert scegli(valida("t2m", solo_rumore, v2, ore, pieghe, (0, 0))) == "nessuno"


def test_fattore_della_pioggia_ritrova_il_rapporto_delle_somme():
    generatore = np.random.default_rng(1)
    tempi, ore = _serie(56)
    v2 = generatore.gamma(0.3, 4.0, (len(tempi), len(Y), len(X)))
    fattori = stima_fattore(0.8 * v2, v2, ore, ore_insieme=True)
    assert fattori.shape == (len(ORE_RACCORDO), len(Y), len(X))
    # Il peso a priori tira il fattore verso 1 di circa un decimo dello scarto.
    np.testing.assert_allclose(fattori, (0.8 + 0.1) / 1.1, rtol=0.02)
