"""Test di `dwf.valutazione_quota`: maschere, somme per gruppo, bootstrap e intervalli a blocchi."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest
from scipy import stats

from dwf.valutazione_quota import (
    BLOCCHI_MINIMI,
    QUANTITA,
    blocchi_di_giorni,
    bootstrap_a_blocchi,
    cerchio_di_focus,
    gruppi_di_valutazione,
    intervallo_differenza_relativa,
    intervallo_jackknife_t,
    intervallo_percentile_storico,
    intervallo_variazione_relativa,
    metriche_da_somme,
    somme_per_gruppo,
)


def _griglia():
    latitudini = np.array([47.0, 46.5, 46.0, 30.0])
    longitudini = np.array([12.0, 12.5, 13.0, 0.0])
    quota = np.array(
        [
            [500.0, 900.0, 1300.0, 0.0],
            [1800.0, 2100.0, 650.0, 0.0],
            [100.0, 1199.0, 1700.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    terra = np.ones_like(quota)
    terra[3, :] = 0.0
    terra[0, 3] = 0.0
    return quota, terra, latitudini, longitudini


def test_fasce_coprono_la_terra_una_volta_e_escludono_il_mare() -> None:
    quota, terra, latitudini, longitudini = _griglia()
    gruppi = gruppi_di_valutazione(quota, terra, latitudini, longitudini)
    fasce = [
        i for i, nome in enumerate(gruppi.nomi)
        if nome.startswith("dominio/") and "tutte" not in nome
    ]
    somma = gruppi.maschere[fasce].sum(axis=0)
    assert np.array_equal(somma, (terra >= 0.5).astype(int))
    numerosita = gruppi.numerosita()
    assert numerosita["dominio/tutte"] == 16
    # 1700 m esatti cadono nella fascia alta: i limiti inferiori sono inclusi.
    assert numerosita["dominio/>1700"] == 3
    assert numerosita["dominio/1200-1700"] == 1
    assert numerosita["dominio/700-1200"] == 2


def test_cerchio_usa_la_longitudine_ridotta_come_il_peso_di_focus() -> None:
    latitudini = np.array([46.5])
    longitudini = np.array([12.53 + 2.1, 12.53 + 2.2])
    dentro = cerchio_di_focus(latitudini, longitudini, center_lat=46.5, center_lon=12.53)
    # 2,1 gradi di longitudine a 46,5 N valgono ~1,45 gradi di latitudine.
    assert dentro.tolist() == [[True, False]]


def test_somme_per_gruppo_e_metriche() -> None:
    quota, terra, latitudini, longitudini = _griglia()
    gruppi = gruppi_di_valutazione(quota, terra, latitudini, longitudini)
    forma = (2, 4, 4)
    campi = {nome: np.zeros(forma) for nome in QUANTITA}
    campi["t2m_abs"] = np.full(forma, 2.0)
    campi["t2m_err"] = np.full(forma, -1.0)
    campi["t2m_n"] = np.ones(forma)
    somme = somme_per_gruppo(campi, gruppi.maschere)
    assert somme.shape == (2, len(gruppi.nomi), len(QUANTITA))
    metriche = metriche_da_somme(somme.sum(axis=0))
    assert np.allclose(metriche["t2m_mae_c"], 2.0)
    assert np.allclose(metriche["t2m_bias_c"], -1.0)
    assert np.isnan(metriche["sf_fraction_mae"]).all()


def test_campi_mancanti_rifiutati() -> None:
    quota, terra, latitudini, longitudini = _griglia()
    gruppi = gruppi_di_valutazione(quota, terra, latitudini, longitudini)
    with pytest.raises(ValueError, match="mancanti"):
        somme_per_gruppo({"t2m_abs": np.zeros((1, 4, 4))}, gruppi.maschere)


def test_blocchi_di_giorni() -> None:
    inizio = datetime(2026, 2, 1)
    istanti = [inizio + timedelta(hours=6 * k) for k in range(0, 60, 3)]
    blocchi = blocchi_di_giorni(istanti, 5)
    assert blocchi[0] == 0 and blocchi[-1] == (istanti[-1] - inizio).days // 5
    assert np.all(np.diff(blocchi) >= 0)


def test_bootstrap_appaiato_su_modelli_identici_da_differenza_nulla() -> None:
    generatore = np.random.default_rng(1)
    somme = generatore.uniform(1.0, 2.0, size=(30, 1, 3, len(QUANTITA)))
    blocchi = np.repeat(np.arange(6), 5)
    riferimento, candidata = bootstrap_a_blocchi([somme, somme], blocchi, ripetizioni=200)
    basso, alto = intervallo_differenza_relativa(
        candidata["t2m_mae_c"], riferimento["t2m_mae_c"]
    )
    assert np.allclose(basso, 0.0) and np.allclose(alto, 0.0)


def test_bootstrap_rileva_un_miglioramento_uniforme() -> None:
    generatore = np.random.default_rng(2)
    somme = generatore.uniform(1.0, 2.0, size=(40, 1, 2, len(QUANTITA)))
    migliore = somme.copy()
    migliore[..., QUANTITA.index("t2m_abs")] *= 0.9
    blocchi = np.repeat(np.arange(8), 5)
    riferimento, candidata = bootstrap_a_blocchi([somme, migliore], blocchi, ripetizioni=300)
    basso, alto = intervallo_differenza_relativa(
        candidata["t2m_mae_c"], riferimento["t2m_mae_c"]
    )
    assert np.allclose(basso, -0.1) and np.allclose(alto, -0.1)


def test_il_nome_vecchio_resta_il_percentile_per_i_numeri_passati() -> None:
    assert intervallo_differenza_relativa is intervallo_percentile_storico


def test_variazione_relativa_jackknife_su_casi_noti() -> None:
    # Tre blocchi, riferimento costante: calcolato a mano (log del rapporto, t con 2 gradi).
    candidata = np.array([[1.1, 1.0], [0.9, 1.0], [1.0, 1.0]])
    estremi = intervallo_variazione_relativa(candidata, np.ones((3, 2)), np.arange(3))
    np.testing.assert_allclose(estremi, [-0.22014479567747983, 0.2822893204498458], rtol=1e-9)
    # Blocchi di 2, 1, 3 e 2 finestre, riferimento variabile.
    blocchi = np.array([0, 0, 1, 2, 2, 2, 3, 3])
    conteggi = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 3.0, 1.0]
    candidata = np.stack([[2.0, 3.0, 1.5, 4.0, 3.5, 2.5, 5.0, 1.0], conteggi], axis=-1)
    riferimento = np.stack([[2.5, 2.0, 2.0, 3.0, 4.0, 3.0, 4.5, 2.0], conteggi], axis=-1)
    estremi = intervallo_variazione_relativa(candidata, riferimento, blocchi)
    np.testing.assert_allclose(estremi, [-0.144811851279479, 0.11904535902922711], rtol=1e-9)
    # Stesse somme: intervallo nullo; candidata scalata di 0,9 in ogni finestra: -10% esatto.
    somme = np.random.default_rng(5).uniform(0.5, 2.0, size=(40, 3, 4, 2))
    blocchi = np.repeat(np.arange(8), 5)
    basso, alto = intervallo_variazione_relativa(somme, somme, blocchi)
    assert basso.shape == alto.shape == (3, 4)
    assert np.allclose(basso, 0.0) and np.allclose(alto, 0.0)
    scalata = somme.copy()
    scalata[..., 0] *= 0.9
    np.testing.assert_allclose(intervallo_variazione_relativa(scalata, somme, blocchi), -0.1)


def test_variazione_relativa_non_stimabile_come_dopo_r14() -> None:
    """Meno di `BLOCCHI_MINIMI` blocchi distinti, anche nessuna finestra, o un blocco tolto che
    lascia una metrica senza valore: NaN, come il bootstrap dopo la correzione R14."""
    assert BLOCCHI_MINIMI == 2
    somme = np.ones((10, 3, 2))
    for blocchi in (np.zeros(10, dtype=np.int64), np.array([], dtype=np.int64)):
        basso, alto = intervallo_variazione_relativa(
            somme[: blocchi.size], somme[: blocchi.size], blocchi
        )
        assert basso.shape == (3,) and np.isnan(basso).all() and np.isnan(alto).all()
    due = np.repeat(np.arange(2), 5)
    assert np.isfinite(intervallo_variazione_relativa(somme, somme, due)).all()
    # Coppie della candidata in un solo blocco: senza quel blocco non ha metrica.
    sola = somme.copy()
    sola[5:] = 0.0
    assert np.isnan(intervallo_variazione_relativa(sola, somme, due)).all()
    # Riferimento con metrica nulla: variazione non definita.
    nullo = somme.copy()
    nullo[..., 0] = 0.0
    assert np.isnan(intervallo_variazione_relativa(somme, nullo, due)).all()


def _prove(generatore, blocchi_n: int, prove: int, vera: float):
    """Somme (finestra, prova, 2) di due modelli con variazione vera `vera`: 20 finestre per
    blocco, livello del blocco U(1,5; 2,5), scarto relativo del blocco N(0; 0,01), rumore di
    finestra 0,002 (sezione A di val-01 dell'ispezione avversaria del 05/12/2026)."""
    blocchi = np.repeat(np.arange(blocchi_n), 20)
    livello = generatore.uniform(1.5, 2.5, (blocchi_n, prove))
    riferimento = livello[blocchi] * (1.0 + generatore.normal(0.0, 0.002, (blocchi.size, prove)))
    scarto = generatore.normal(0.0, 0.01, (blocchi_n, prove))[blocchi]
    candidata = riferimento * (1.0 + vera) * (1.0 + scarto)
    uno = np.ones_like(riferimento)
    return np.stack([candidata, uno], axis=-1), np.stack([riferimento, uno], axis=-1), blocchi


def test_copertura_al_95_per_cento_coi_blocchi_reali() -> None:
    """L'intervallo contiene il valore vero ~95% delle volte con 10 blocchi (validazione del fold
    94), 16 e 30; il percentile del bootstrap a 10 blocchi solo ~89%."""
    generatore = np.random.default_rng(20261205)
    for blocchi_n in (10, 16, 30):
        for vera in (0.0, -0.03):
            candidata, riferimento, blocchi = _prove(generatore, blocchi_n, 2000, vera)
            basso, alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
            copertura = np.mean((basso <= vera) & (vera <= alto))
            assert 0.93 <= copertura <= 0.97, (blocchi_n, vera, copertura)
    # Il percentile di prima, con le estrazioni di `bootstrap_a_blocchi` (seme 0).
    candidata, riferimento, blocchi = _prove(generatore, 10, 1000, 0.0)
    estratti = np.random.default_rng(0).integers(0, 10, size=(1000, 10))
    pesi = np.stack([np.bincount(riga, minlength=10) for riga in estratti]).astype(np.float64)
    metriche = []
    for somme in (candidata, riferimento):
        ricampionate = np.einsum("rb,bpk->rpk", pesi, somme.reshape(10, 20, -1, 2).sum(axis=1))
        metriche.append(ricampionate[..., 0] / ricampionate[..., 1])
    basso, alto = intervallo_percentile_storico(*metriche)
    assert np.mean((basso <= 0.0) & (alto >= 0.0)) < 0.92


def _jackknife_coi_pseudo_valori(statistica, somme, blocchi, livello=0.95):
    """Jackknife-t scritto a parte: repliche sommando le sole finestre degli altri blocchi,
    pseudo-valori B * stima - (B - 1) * replica, errore = deviazione standard dei pseudo-valori
    / sqrt(B), quantile di scipy.stats.t."""
    etichette = np.unique(blocchi)
    stima = statistica(*(valori.sum(axis=0) for valori in somme))
    repliche = np.stack(
        [
            statistica(*(valori[blocchi != etichetta].sum(axis=0) for valori in somme))
            for etichetta in etichette
        ]
    )
    pseudo = etichette.size * stima - (etichette.size - 1) * repliche
    errore = pseudo.std(axis=0, ddof=1) / np.sqrt(etichette.size)
    quantile = stats.t.ppf(0.5 + livello / 2.0, etichette.size - 1)
    return stima - quantile * errore, stima + quantile * errore


def _rapporto_delle_somme(totali: np.ndarray) -> np.ndarray:
    return totali[..., 0] / totali[..., 1]


def _differenza_dei_rapporti(prima: np.ndarray, seconda: np.ndarray) -> np.ndarray:
    return _rapporto_delle_somme(prima) - _rapporto_delle_somme(seconda)


def test_jackknife_t_a_mano_e_coi_pseudo_valori() -> None:
    """r2-val-03: l'intervallo condiviso delle statistiche di somme a blocchi."""
    # Tre blocchi di una finestra: 3 +- t(0,975; 2) * sqrt(7/3), t a 2 gradi in forma chiusa.
    somme = np.array([[1.0, 1.0], [2.0, 1.0], [6.0, 1.0]])
    basso, alto = intervallo_jackknife_t(_rapporto_delle_somme, (somme,), np.arange(3))
    semiampiezza = 0.95 * np.sqrt(2.0 / 0.0975) * np.sqrt(7.0 / 3.0)
    atteso = 3.0 + np.array([-semiampiezza, semiampiezza])
    np.testing.assert_allclose([basso, alto], atteso, rtol=1e-12)
    # Blocchi non contigui e diseguali, finestre mescolate, differenza di rapporti su (2, 3) celle.
    generatore = np.random.default_rng(7)
    blocchi = np.array([7, 3, 7, 1, 9, 3, 1, 7, 9, 1, 3])
    prima, seconda = generatore.uniform(0.5, 2.0, size=(2, blocchi.size, 2, 3, 2))
    estremi = intervallo_jackknife_t(_differenza_dei_rapporti, (prima, seconda), blocchi)
    assert estremi[0].shape == estremi[1].shape == (2, 3)
    attesi = _jackknife_coi_pseudo_valori(_differenza_dei_rapporti, (prima, seconda), blocchi)
    np.testing.assert_allclose(estremi, attesi, rtol=1e-12, atol=1e-15)
    # Le etichette contano solo come gruppi; somme identiche: differenza e ampiezza nulle.
    rinumerati = np.unique(blocchi, return_inverse=True)[1]
    np.testing.assert_array_equal(
        intervallo_jackknife_t(_differenza_dei_rapporti, (prima, seconda), rinumerati), estremi
    )
    basso, alto = intervallo_jackknife_t(_differenza_dei_rapporti, (prima, prima), blocchi)
    assert np.all(basso == 0.0) and np.all(alto == 0.0)


def test_jackknife_t_non_stimabile() -> None:
    """NaN con meno di `BLOCCHI_MINIMI` blocchi, anche senza finestre, e solo nelle celle dove la
    statistica non ha valore con tutti i blocchi o senza uno; con due blocchi, t a un grado."""
    for blocchi in (np.zeros(6, dtype=np.int64), np.array([], dtype=np.int64)):
        somme = np.ones((blocchi.size, 2, 2))
        basso, alto = intervallo_jackknife_t(_rapporto_delle_somme, (somme,), blocchi)
        assert basso.shape == alto.shape == (2,)
        assert np.isnan(basso).all() and np.isnan(alto).all()
    # Cella 0 stimabile; la 1 ha il denominatore solo nel primo blocco, la 2 non lo ha mai.
    somme = np.ones((6, 3, 2))
    somme[:, 0, 0] = [1.0, 2.0, 3.0, 2.0, 4.0, 6.0]
    somme[3:, 1, 1] = 0.0
    somme[:, 2, 1] = 0.0
    basso, alto = intervallo_jackknife_t(_rapporto_delle_somme, (somme,), np.repeat([0, 1], 3))
    # Stima 18/6 = 3, repliche 12/3 e 6/3, errore 1; t(0,975; 1) = tan(0,475 pi) (Cauchy).
    quantile = np.tan(0.475 * np.pi)
    np.testing.assert_allclose([basso[0], alto[0]], [3.0 - quantile, 3.0 + quantile], rtol=1e-12)
    assert np.isnan(basso[1:]).all() and np.isnan(alto[1:]).all()
