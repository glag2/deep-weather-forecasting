"""Test della verifica di P alle stazioni del cerchio delle Dolomiti e ai campi neve."""

import argparse
import ast
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwf.neve24 import SOGLIE_MM, metriche_da_conteggi
from dwf.osservazioni import FONTI_CON_MEDIE_ORARIE, Stazione
from dwf.punto import interpola_al_punto, previsione_al_punto
from dwf.valutazione_quota import intervallo_variazione_relativa
from scripts import verifica_p_stazioni as stazioni_p
from scripts.valuta_per_quota import ricampiona_a_blocchi
from scripts.verifica_p import MODELLI, Emissione

LATITUDINI = np.array([46.75, 46.5, 46.25, 46.0])
LONGITUDINI = np.array([12.0, 12.25, 12.5, 12.75, 13.0])
USCITE = 20
SOGLIA_TP = 1e-4


def _stazione(nome, lat, lon, quota):
    return {"fonte": "arpav", "id": nome, "nome": nome, "lat": lat, "lon": lon, "quota_m": quota}


def test_stazioni_nel_cerchio_e_nel_riquadro():
    anagrafica = [
        _stazione("vicina", 46.5, 12.47, 951.0),
        _stazione("senza quota", 46.4, 12.4, None),
        _stazione("lontana", 50.0, 12.47, 300.0),
        _stazione("nel cerchio fuori dal riquadro", 46.5, 13.5, 600.0),
        _stazione("bordo", 46.0, 12.0, 1800.0),
    ]

    scelte, fuori = stazioni_p.stazioni_del_cerchio(
        anagrafica, LATITUDINI, LONGITUDINI, centro_lat=46.5004, centro_lon=12.4726,
        raggio_gradi=1.5,
    )

    assert scelte.nomi == ("vicina", "bordo")
    assert scelte.indici.tolist() == [0, 4]
    assert fuori == 1
    maschere = stazioni_p.maschere_per_fascia(scelte.quota_m)
    assert maschere.tolist() == [[True, True], [False, False], [True, False], [False, False],
                                 [False, True]]


def test_interpolazione_come_il_prodotto_al_punto():
    generatore = np.random.default_rng(0)
    campo = generatore.normal(size=(3, LATITUDINI.size, LONGITUDINI.size))
    quota = 500.0 + 1500.0 * generatore.random((LATITUDINI.size, LONGITUDINI.size))
    lat, lon, quota_reale = np.array([46.31, 46.5004]), np.array([12.07, 12.4726]), np.array(
        [700.0, 951.0]
    )

    interpolazione = stazioni_p.interpolazione_bilineare(LATITUDINI, LONGITUDINI, lat, lon)
    quota_griglia = stazioni_p.interpola(quota, interpolazione)
    prodotto = stazioni_p.prodotto_alle_stazioni(
        {"t2m": campo, "prob_precipitazione": campo, "precipitazione_mm": campo},
        interpolazione, quota_griglia, quota_reale,
    )

    for stazione in range(2):
        atteso = previsione_al_punto(
            {"t2m": campo}, LATITUDINI, LONGITUDINI, quota, lat[stazione], lon[stazione],
            quota_reale[stazione],
        )
        np.testing.assert_allclose(prodotto["t2m"][:, stazione], atteso["t2m"])
        np.testing.assert_allclose(
            prodotto["prob"][:, stazione],
            interpola_al_punto(campo, LATITUDINI, LONGITUDINI, lat[stazione], lon[stazione]),
        )


def test_persistenza_diurna_della_stazione():
    t2m = np.array([[1.0], [2.0], [3.0], [4.0]])
    pioggia = np.array([[0.0], [0.5], [np.nan], [2.0]])

    persistenza = stazioni_p.persistenza_alle_stazioni(t2m, pioggia, 8, soglia_mm=0.1)

    assert persistenza["t2m"][:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    np.testing.assert_array_equal(
        persistenza["prob"][:4, 0], [0.0, 1.0, np.nan, 1.0]
    )
    assert np.isnan(persistenza["somma24_mm"]).all()
    pioggia[2] = 0.0
    persistenza = stazioni_p.persistenza_alle_stazioni(t2m, pioggia, 8, soglia_mm=0.1)
    assert persistenza["somma24_mm"][:, 0].tolist() == [2.5, 2.5]


def test_climatologia_della_stazione_per_mese_e_ora_con_minimo():
    istanti = pd.date_range("2020-01-01", "2021-12-31 18:00", freq="6h")
    generatore = np.random.default_rng(1)
    t2m = generatore.normal(size=(len(istanti), 2))
    pioggia = generatore.choice([0.0, 0.05, 0.4, 3.0], size=(len(istanti), 2))
    t2m[:, 1] = np.where(istanti.month == 3, np.nan, t2m[:, 1])

    clima = stazioni_p.climatologia_stazioni(t2m, pioggia, istanti, soglia_mm=0.1)

    scelti = (istanti.month == 2) & (istanti.hour == 12)
    np.testing.assert_allclose(clima.t2m[1, 2], t2m[scelti].mean(axis=0))
    np.testing.assert_allclose(clima.occorrenza[1, 2], (pioggia[scelti] > 0.1).mean(axis=0))
    assert np.isnan(clima.t2m[2, :, 1]).all() and np.isfinite(clima.t2m[2, :, 0]).all()
    # 24 h di gennaio: dalle 06 del giorno alle 00 del giorno dopo (l'ultimo slot e' 31/12 18:00).
    giorni = pd.date_range("2020-01-01", "2021-12-30")
    somme = np.array([
        pioggia[istanti.get_indexer(pd.date_range(giorno + pd.Timedelta(hours=6), periods=4,
                                                  freq="6h"))].sum(axis=0)
        for giorno in giorni
    ])
    np.testing.assert_allclose(clima.somma24_mm[0], somme[giorni.month == 1].mean(axis=0))
    poche = stazioni_p.climatologia_stazioni(t2m[:40], pioggia[:40], istanti[:40], 0.1)
    assert np.isnan(poche.t2m).all()


def test_swe_attesa_e_giorni_del_rilievo():
    probabilita = np.array([0.0, 0.5, 1.0])[:, None]
    campi = {
        "prob_precipitazione": probabilita,
        "precipitazione_mm": np.array([0.0, 2.0, 4.0])[:, None],
        "prob_neve": np.array([0.0, 0.25, 1.0])[:, None],
    }
    np.testing.assert_allclose(stazioni_p.swe_attesa_6h(campi)[:, 0], [0.0, 1.0, 4.0])

    serie = np.arange(USCITE, dtype=float)
    giorni = stazioni_p.swe_06_06(serie)
    assert giorni.tolist() == [1 + 2 + 3 + 4, 5 + 6 + 7 + 8, 9 + 10 + 11 + 12, 13 + 14 + 15 + 16]
    np.testing.assert_allclose(
        stazioni_p.swe_era5_6h(
            np.array([5e-5, 2e-3, 2e-3]), np.array([5e-5, 1e-3, 3e-3]), SOGLIA_TP
        ),
        [0.0, 1.0, 2.0],
    )


def test_pesi_bootstrap_come_ricampiona_a_blocchi():
    blocchi = np.array([0, 0, 1, 1, 2, 3, 3])
    somme = np.random.default_rng(2).random((7, 3, 2))

    pesi = stazioni_p.pesi_bootstrap(blocchi, ripetizioni=40, seme=5)

    attese = ricampiona_a_blocchi([somme], blocchi, ripetizioni=40, seme=5)[0]
    np.testing.assert_allclose(np.tensordot(pesi, somme, axes=(1, 0)), attese)


def test_percentili_puntuali_e_ricampionati():
    generatore = np.random.default_rng(3)
    valori = np.abs(generatore.normal(scale=2.0, size=(10, 200)))
    valori[0, :5] = np.nan
    pesi = np.ones((4, 10))

    puntuali, ricampionati = stazioni_p.percentili_ricampionati(valori, pesi)

    finiti = valori[np.isfinite(valori)]
    np.testing.assert_allclose(
        puntuali, np.percentile(finiti, stazioni_p.LIVELLI_PERCENTILI),
        atol=stazioni_p.PASSO_ISTOGRAMMA,
    )
    np.testing.assert_allclose(ricampionati, np.broadcast_to(puntuali, ricampionati.shape))


def test_coppie_appaiate_e_somme_per_giorno():
    osservati = np.array([[[1.0, np.nan], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]])
    prevista = np.array([[[1.5, 1.0], [np.nan, 3.0], [4.0, 5.0], [6.0, 8.0]]])

    osservati, prevista = stazioni_p.appaia(osservati, prevista)
    somme = stazioni_p.somme_per_giorno(
        np.abs(prevista - osservati), np.array([[True, True], [False, True]]), 2
    )

    assert np.isnan(prevista[0, 0, 1]) and np.isnan(osservati[0, 1, 0])
    # Giorni insieme, poi i due giorni: [somma, conteggio] per gruppo (tutte, solo la seconda).
    np.testing.assert_allclose(somme[0, :, 0], [[1.5, 6.0], [0.5, 2.0], [1.0, 4.0]])
    np.testing.assert_allclose(somme[0, :, 1], [[1.0, 3.0], [0.0, 1.0], [1.0, 2.0]])


def test_metriche_di_contingenza_come_neve24():
    tabella = np.array([7.0, 3.0, 2.0, 88.0])

    metriche = stazioni_p.metriche_contingenza(tabella)
    attese = metriche_da_conteggi(tabella)

    assert metriche["pod"] == pytest.approx(attese["tasso_successi"])
    assert metriche["bias"] == pytest.approx(attese["bias_frequenza"])
    assert metriche["sedi"] == pytest.approx(attese["sedi"])
    assert metriche["far"] == pytest.approx(3 / 10)


def _emissioni_sintetiche(cartella: Path, numero: int, quota: np.ndarray):
    """Una serie osservata a 6 ore e le emissioni giornaliere che la prevedono senza errore, con
    campi uniformi nello spazio (alla quota della griglia il prodotto e' esatto); IFS ha t2m
    piu' calda di 1 grado."""
    generatore = np.random.default_rng(4)
    istanti = pd.date_range(
        datetime(2026, 11, 30, 6), periods=3 + 4 * numero + USCITE, freq="6h"
    )
    t2m = generatore.normal(size=len(istanti))
    pioggia = generatore.choice([0.0, 0.5, 3.0], size=len(istanti))
    emissioni, corse = [], {}
    forma = (USCITE, *quota.shape)
    for indice in range(numero):
        istante = datetime(2026, 12, 1) + timedelta(days=indice)
        dopo = istanti.get_indexer(
            [istante + timedelta(hours=6 * (passo + 1)) for passo in range(USCITE)]
        )
        campi = {
            "t2m": np.broadcast_to(t2m[dopo][:, None, None], forma).copy(),
            "prob_precipitazione": np.broadcast_to(
                (pioggia[dopo] > 0.1)[:, None, None], forma
            ).astype(float),
            "precipitazione_mm": np.broadcast_to(pioggia[dopo][:, None, None], forma).copy(),
            "prob_neve": np.zeros(forma),
        }
        file = {}
        for modello in MODELLI:
            file[modello] = cartella / f"{istante:%Y%m%d%H}_{modello}_dolomiti.npz"
            np.savez(file[modello], **campi)
        emissioni.append(Emissione(istante, file))
        corse[istante] = {**campi, "t2m": campi["t2m"] + 1.0}
    serie = stazioni_p.Serie(
        istanti, np.repeat(t2m[:, None], 2, axis=1), np.repeat(pioggia[:, None], 2, axis=1)
    )
    return emissioni, corse, serie


def test_previsione_perfetta_alle_stazioni_e_riferimenti(tmp_path, capsys):
    quota = np.full((LATITUDINI.size, LONGITUDINI.size), 900.0)
    emissioni, corse, osservate = _emissioni_sintetiche(tmp_path, 6, quota)
    lat, lon = np.array([46.4, 46.6]), np.array([12.3, 12.6])
    scelte = stazioni_p.Stazioni(
        np.array([0, 1]), ("a", "b"), ("arpav", "bolzano"), lat, lon, np.array([900.0, 900.0])
    )
    interpolazione = stazioni_p.interpolazione_bilineare(LATITUDINI, LONGITUDINI, lat, lon)
    clima = stazioni_p.ClimaStazioni(
        np.zeros((12, 4, 2)), np.full((12, 4, 2), 0.3), np.full((12, 2), 1.0)
    )

    coppie = stazioni_p.raccogli_stazioni(
        emissioni, scelte, interpolazione, stazioni_p.interpola(quota, interpolazione), osservate,
        clima, corse, None, USCITE, SOGLIA_TP,
    )

    errori = np.abs(coppie.t2m - coppie.t2m_oss[None])
    principale, ifs = coppie.nomi.index("H"), coppie.nomi.index("IFS")
    assert np.isfinite(coppie.t2m_oss).all()
    assert np.max(errori[principale]) == pytest.approx(0.0, abs=1e-9)
    assert np.mean(errori[ifs]) == pytest.approx(1.0)
    assert np.max(np.abs(coppie.somma24[principale] - coppie.somma24_oss)) == pytest.approx(0.0)
    assert np.max(np.abs(coppie.prob[principale] - coppie.occorrenza)) == 0.0
    persistenza = coppie.nomi.index("persistenza")
    np.testing.assert_allclose(
        coppie.t2m[persistenza, 0, :4, 0], osservate.t2m[:4, 0]
    )
    blocchi = stazioni_p.blocchi_di_giorni(coppie.emissioni, 5)
    pesi = stazioni_p.pesi_bootstrap(blocchi, ripetizioni=20, seme=0)
    stazioni_p.stampa_stazioni(
        coppie, stazioni_p.maschere_per_fascia(scelte.quota_m), ("tutte", *stazioni_p.NOMI_FASCE),
        pesi,
        blocchi,
        5,
    )
    uscita = capsys.readouterr().out
    assert "t2m alle stazioni" in uscita and "pioggia a 24 h" in uscita
    assert "jackknife-t" in uscita
    assert uscita.count("intervalli a blocchi di 5 giorni di emissione") == 3


def test_campi_neve_con_rilievi_e_persistenza(tmp_path, capsys):
    quota = np.full((LATITUDINI.size, LONGITUDINI.size), 900.0)
    emissioni, corse, _ = _emissioni_sintetiche(tmp_path, 6, quota)
    for emissione in emissioni:
        for modello in MODELLI:
            with np.load(emissione.file[modello]) as salvati:
                campi = dict(salvati)
            campi["prob_neve"] = campi["prob_precipitazione"]
            np.savez(emissione.file[modello], **campi)
    righe, colonne = np.array([1, 2]), np.array([1, 3])
    date_rilievi = pd.date_range("2026-11-30", "2026-12-12")
    rilievi = pd.DataFrame(
        [
            {"campo": codice, "data": giorno, "swe_mm": float(numero % 7)}
            for numero, giorno in enumerate(date_rilievi)
            for codice in ("C1", "C2")
        ]
    )

    coppie = stazioni_p.raccogli_campi(
        emissioni, righe, colonne, rilievi, ["C1", "C2"], corse, None, USCITE, SOGLIA_TP
    )

    assert coppie.swe.shape == (len(coppie.nomi), 6, 4, 2)
    persistenza = coppie.swe[coppie.nomi.index("persistenza")]
    # La persistenza ripete il rilievo del giorno dell'emissione (01/12 -> il secondo rilievo).
    np.testing.assert_allclose(persistenza[0, :, 0], 1.0)
    np.testing.assert_allclose(coppie.osservata[0, :, 0], [2.0, 3.0, 4.0, 5.0])
    assert coppie.date[0].tolist() == [date(2026, 12, d) for d in (2, 3, 4, 5)]
    blocchi = stazioni_p.blocchi_di_giorni(coppie.emissioni, 5)
    pesi = stazioni_p.pesi_bootstrap(blocchi, ripetizioni=20, seme=0)
    stazioni_p.stampa_campi(
        coppie, stazioni_p.maschere_per_fascia(np.array([500.0, 1500.0])),
        ("tutte", *stazioni_p.NOMI_FASCE), pesi,
        blocchi,
        5,
    )
    uscita = capsys.readouterr().out
    assert f"{SOGLIE_MM[1]:g} mm" in uscita and "giorni con neve" in uscita
    assert uscita.count("intervalli a blocchi di 5 giorni di emissione") == 2


def test_la_soglia_osservata_lascia_fuori_0_1_mm_anche_da_float32():
    soglia = stazioni_p.soglia_osservata_mm(SOGLIA_TP)
    assert not np.float64(np.float32(0.1)) > soglia
    assert np.float64(np.float32(0.2)) > soglia


def test_mae_nei_giorni_nevosi_sugli_stessi_casi_per_ogni_previsione():
    # Il caso R03 della revisione: osservata [2, 0], A [0, 0], B [1, 2] su due campi.
    osservata = np.array([[[2.0, 0.0]]])
    previsioni = {"A": np.array([[[0.0, 0.0]]]), "B": np.array([[[1.0, 2.0]]])}
    maschere = np.ones((1, 2), dtype=bool)

    def mae(ordine):
        swe = np.stack([previsioni[nome] for nome in ordine])
        nevosi = stazioni_p.giorni_nevosi_comuni(swe, osservata)
        risultato = {}
        for nome, valori in zip(ordine, swe, strict=True):
            errori = stazioni_p.somme_campi(valori, osservata, maschere, nevosi)[1][0, 0, 0]
            risultato[nome] = (errori[0] / errori[2], errori[2])
        return risultato

    assert mae(("A", "B")) == {"A": (1.0, 2.0), "B": (1.5, 2.0)}
    assert mae(("B", "A")) == mae(("A", "B"))
    # Una previsione identica in piu' non cambia i casi; una NaN toglie la coppia a tutte.
    doppia = np.stack([previsioni["A"], previsioni["B"], previsioni["B"]])
    assert stazioni_p.giorni_nevosi_comuni(doppia, osservata).tolist() == [[[True, True]]]
    con_nan = np.stack([previsioni["A"], np.array([[[np.nan, 2.0]]])])
    assert stazioni_p.giorni_nevosi_comuni(con_nan, osservata).tolist() == [[[False, True]]]


def test_bootstrap_con_zero_uno_e_due_blocchi():
    # Tre emissioni nello stesso blocco con MAE 1, 2 e 3: la media resta, l'intervallo no.
    somme = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    for blocchi in (np.array([], dtype=np.int64), np.zeros(3, dtype=np.int64)):
        pesi = stazioni_p.pesi_bootstrap(blocchi, ripetizioni=7, seme=0)
        assert pesi.shape == (7, blocchi.size) and np.isnan(pesi).all()
    puntuale, ricampionate = stazioni_p.media_ricampionata(somme, pesi)
    assert stazioni_p._con_ic(puntuale, ricampionate) == "2.000 [-, -]"
    # La variazione appaiata (MAE 2 contro 1) col jackknife-t: con un blocco non stimabile, con due
    # blocchi dello stesso rapporto un intervallo di larghezza zero.
    riferimento = somme * [0.5, 1.0]
    assert stazioni_p._variazione(somme, riferimento, np.zeros(3)) == "+100.0% [-, -]"
    assert stazioni_p._variazione(somme, riferimento, np.array([0, 0, 1])) == (
        "+100.0% [100.0, 100.0]"
    )
    due = stazioni_p.pesi_bootstrap(np.array([0, 0, 1]), ripetizioni=200, seme=0)
    np.testing.assert_allclose(
        np.tensordot(due, somme, axes=(1, 0)),
        ricampiona_a_blocchi([somme], np.array([0, 0, 1]), ripetizioni=200, seme=0)[0],
    )
    basso, alto = stazioni_p.intervallo(stazioni_p.media_ricampionata(somme, due)[1])
    assert 1.5 <= basso < alto <= 3.0


def test_variazione_di_h_con_l_intervallo_jackknife_condiviso():
    candidata, riferimento = np.random.default_rng(8).uniform(0.5, 2.0, size=(2, 20, 2))
    blocchi = np.repeat(np.arange(4), 5)
    basso, alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
    testo = stazioni_p._variazione(candidata, riferimento, blocchi)
    assert testo.endswith(f"[{100 * basso:.1f}, {100 * alto:.1f}]")
    rapporto = (candidata[:, 0].sum() / candidata[:, 1].sum()) / (
        riferimento[:, 0].sum() / riferimento[:, 1].sum()
    )
    assert testo.startswith(f"{100 * (rapporto - 1):+.1f}% ")


def test_intervalli_indicativi_con_pochi_blocchi_di_emissioni():
    """L'intestazione usa la regola comune di `valuta_per_quota.nota_sui_blocchi`."""
    note = {}
    for giorni in (3, 12, 50):
        istanti = [datetime(2026, 12, 1) + timedelta(days=giorno) for giorno in range(giorni)]
        note[giorni] = stazioni_p.nota_sui_blocchi(
            np.unique(stazioni_p.blocchi_di_giorni(istanti, 5)).size
        )
    assert note[3] == " (intervalli non stimabili)"
    assert "intervalli indicativi, non decisivi" in note[12]
    assert note[50] == ""


def _jackknife_a_mano(statistica, somme, blocchi):
    """Stima e IC jackknife-t al 95% scritto a parte: repliche dalle finestre degli altri blocchi,
    pseudo-valori, quantile di scipy.stats.t."""
    etichette = np.unique(blocchi)
    numero = etichette.size
    stima = statistica(*(valori.sum(axis=0) for valori in somme))
    repliche = np.array(
        [
            statistica(*(valori[blocchi != etichetta].sum(axis=0) for valori in somme))
            for etichetta in etichette
        ]
    )
    pseudo = numero * stima - (numero - 1) * repliche
    semiampiezza = stats.t.ppf(0.975, numero - 1) * pseudo.std(ddof=1) / np.sqrt(numero)
    return stima, stima - semiampiezza, stima + semiampiezza


def _sedi_a_mano(tabella):
    """SEDI (Ferro e Stephenson) da [successi, falsi allarmi, mancati, negativi]."""
    successi, falsi, mancati, negativi = tabella
    h, f = successi / (successi + mancati), falsi / (falsi + negativi)
    numeratore = np.log(f) - np.log(h) - np.log1p(-f) + np.log1p(-h)
    denominatore = np.log(f) + np.log(h) + np.log1p(-f) + np.log1p(-h)
    return numeratore / denominatore


def test_differenza_di_sedi_col_jackknife_t_a_blocchi(capsys):
    """r2-val-03: la differenza di SEDI di H contro le altre previsioni ha l'IC jackknife-t sugli
    stessi blocchi di emissioni delle variazioni del MAE, non il percentile del bootstrap; senza
    eventi fuori da un blocco l'intervallo non e' stimabile."""
    generatore = np.random.default_rng(11)
    emissioni, giorni, campi = 20, 2, 40
    osservata = np.minimum(generatore.gamma(0.5, 4.0, size=(emissioni, giorni, campi)), 19.0)
    rumore = generatore.lognormal(0.0, 0.7, size=(2, emissioni, giorni, campi))
    swe = np.minimum(osservata * rumore * np.array([1.0, 1.4])[:, None, None, None], 19.0)
    # Eventi da 20 mm solo nella prima emissione: successi, mancati e falsi allarmi di entrambe.
    osservata[0, 0, :8] = 25.0
    osservata[0, 0, 8:12] = 5.0
    swe[:, 0, 0, :5] = 25.0
    swe[0, 0, 0, 5:8] = 5.0
    swe[0, 0, 0, 8:10] = 25.0
    swe[1, 0, 0, 5:7] = 30.0
    swe[1, 0, 0, 7] = 5.0
    swe[1, 0, 0, 10:12] = 25.0
    base = np.datetime64("2026-12-01") + np.arange(emissioni)
    coppie = stazioni_p.CoppieCampi(
        ("H", "IFS"),
        [datetime(2026, 12, 1) + timedelta(days=giorno) for giorno in range(emissioni)],
        base[:, None] + np.arange(1, giorni + 1),
        swe,
        osservata,
    )
    blocchi = stazioni_p.blocchi_di_giorni(coppie.emissioni, 5)
    assert np.unique(blocchi).size == 4
    stazioni_p.stampa_campi(
        coppie,
        np.ones((1, campi), dtype=bool),
        ("tutte",),
        stazioni_p.pesi_bootstrap(blocchi, ripetizioni=200, seme=0),
        blocchi,
        5,
    )
    uscita = capsys.readouterr().out
    righe = uscita.splitlines()

    def riga_di_ifs(soglia):
        intestazione = f"tutte {soglia:g} mm g1-2 "
        cella = next(numero for numero, riga in enumerate(righe) if riga.startswith(intestazione))
        return righe[cella + 2]

    def tabelle(previsti, soglia):
        """[successi, falsi, mancati, negativi] per emissione, giorni e campi insieme."""
        previsto, osservato = previsti >= soglia, osservata >= soglia
        casi = (
            previsto & osservato,
            previsto & ~osservato,
            ~previsto & osservato,
            ~previsto & ~osservato,
        )
        return np.stack([caso.sum(axis=(1, 2)) for caso in casi], axis=-1).astype(float)

    def differenza(prima, seconda):
        return _sedi_a_mano(prima) - _sedi_a_mano(seconda)

    stima, basso, alto = _jackknife_a_mano(
        differenza, (tabelle(swe[0], 1.0), tabelle(swe[1], 1.0)), blocchi
    )
    assert np.isfinite([stima, basso, alto]).all() and basso < stima < alto
    assert riga_di_ifs(1.0).endswith(f"H: {stima:.3f} [{basso:.3f}, {alto:.3f}]")
    # 20 mm: SEDI definito per entrambe, ma senza la prima emissione non ci sono eventi.
    stima = differenza(tabelle(swe[0], 20.0).sum(axis=0), tabelle(swe[1], 20.0).sum(axis=0))
    assert np.isfinite(stima)
    assert riga_di_ifs(20.0).endswith(f"H: {stima:.3f} [-, -]")
    assert "differenza di SEDI di H contro di loro [IC 95% jackknife-t]" in uscita


class _ArgomentiLetti(Exception):
    """Fermata di `main` subito dopo la lettura degli argomenti, che porta in `args[0]`."""


_LEGGI_ARGOMENTI = argparse.ArgumentParser.parse_args


def _argomenti_di_main(monkeypatch, *valori: str) -> argparse.Namespace:
    """Gli argomenti letti dal parser vero di `verifica_p_stazioni.main`, fermato subito dopo."""

    def leggi_e_ferma(parser, *args, **kwargs):
        raise _ArgomentiLetti(_LEGGI_ARGOMENTI(parser, *args, **kwargs))

    monkeypatch.setattr(sys, "argv", ["verifica_p_stazioni.py", *valori])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", leggi_e_ferma)
    with pytest.raises(_ArgomentiLetti) as letti:
        stazioni_p.main()
    return letti.value.args[0]


def test_la_verifica_alle_stazioni_a_blocchi_di_dieci_giorni_di_emissione(monkeypatch):
    """D44: senza --giorni-per-blocco gli intervalli (jackknife-t delle variazioni, bootstrap delle
    metriche di una previsione) sono a blocchi di 10 giorni di emissione, come in `verifica_p`;
    un'altra lunghezza solo se chiesta."""
    assert _argomenti_di_main(monkeypatch).giorni_per_blocco == 10
    assert stazioni_p.GIORNI_PER_BLOCCO == 10
    assert _argomenti_di_main(monkeypatch, "--giorni-per-blocco", "5").giorni_per_blocco == 5


def test_t2m_vera_all_istante_solo_per_le_fonti_con_medie_orarie():
    """Decisione dell'autore del 06/12/2026: per ARPAV la t2m vera allo slot e' (m(t) + m(t+1 h))
    / 2 dalla serie oraria, mancante senza l'ora dopo o senza la serie; per le reti che danno il
    valore all'ora piena resta quello dello store, che non si tocca."""
    istanti = pd.date_range("2026-12-03 00:00", periods=3, freq="6h")
    store = np.array([[1.0, 5.0, 7.0], [2.0, 6.0, 8.0], [3.0, 7.0, 9.0]])
    ore = pd.date_range("2026-12-02 23:00", "2026-12-03 13:00", freq="h")
    medie = pd.Series(np.arange(len(ore), dtype=np.float64), index=ore)
    medie[pd.Timestamp("2026-12-03 13:00")] = np.nan
    tabella = pd.DataFrame({"t2m_c": medie, "tp_mm": 0.0})

    vera = stazioni_p.t2m_vera(
        store, istanti, ("arpav", "bolzano", "arpav"), ("59", "83200MS", "60"),
        {("arpav", "59"): tabella},
    )

    assert vera[:2, 0].tolist() == [(1.0 + 2.0) / 2, (7.0 + 8.0) / 2]
    assert np.isnan(vera[2, 0])
    assert vera[:, 1].tolist() == [5.0, 6.0, 7.0]
    assert np.isnan(vera[:, 2]).all()
    assert store[:, 0].tolist() == [1.0, 2.0, 3.0] and store[:, 2].tolist() == [7.0, 8.0, 9.0]


def test_serie_orarie_della_verita_solo_dalle_fonti_con_medie_orarie(tmp_path, monkeypatch):
    letti = []

    def lettore(fonte):
        def leggi(cartella):
            letti.append(cartella)
            return {Stazione(fonte, "59", "Domegge", 46.46, 12.41, 822.0): f"serie {fonte}"}

        return leggi

    assert set(stazioni_p.LETTORI_ORARI) == FONTI_CON_MEDIE_ORARIE
    monkeypatch.setattr(stazioni_p, "CARTELLA_STAZIONI", tmp_path)
    monkeypatch.setattr(
        stazioni_p,
        "LETTORI_ORARI",
        {fonte: (lettore(fonte), Path(fonte)) for fonte in FONTI_CON_MEDIE_ORARIE},
    )

    serie = stazioni_p.serie_orarie_della_verita(("arpav", "bolzano", "geosphere", "arpav", "dwd"))

    assert serie == {("arpav", "59"): "serie arpav"}
    assert letti == [tmp_path / "arpav"]
    assert stazioni_p.serie_orarie_della_verita(("bolzano", "dwd")) == {}
    assert letti == [tmp_path / "arpav"]


def test_main_usa_la_t2m_vera_per_osservazioni_e_climatologia():
    """Verita' dopo l'emissione, persistenza negli slot prima dell'emissione e climatologia della
    stazione passano da `t2m_vera`; allo slot dell'emissione la persistenza ha la t2m dello store
    (`t2m_dello_store`, D43). Gli store d'ingresso si leggono soltanto."""
    albero = ast.parse(Path(stazioni_p.__file__).read_text(encoding="utf-8"))
    main = next(
        nodo for nodo in albero.body if isinstance(nodo, ast.FunctionDef) and nodo.name == "main"
    )
    chiamate = {
        nodo.func.id: nodo
        for nodo in ast.walk(main)
        if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
    }
    for nome, posizione in (("climatologia_stazioni", 0), ("Serie", 1)):
        argomento = chiamate[nome].args[posizione]
        assert isinstance(argomento, ast.Call) and isinstance(argomento.func, ast.Name), nome
        assert argomento.func.id == "t2m_vera", nome
    dello_store = next(
        parola.value for parola in chiamate["Serie"].keywords if parola.arg == "t2m_dello_store"
    )
    assert "t2m_vera" not in ast.unparse(dello_store)
    assert "recenti['t2m']" in ast.unparse(dello_store)


def test_la_persistenza_usa_solo_osservazioni_disponibili_all_emissione(tmp_path):
    """D43, decisione dell'autore del 06/12: allo slot dell'emissione t0 la t2m vera di ARPAV
    vorrebbe m(t0 + 1 h), un'ora dopo, e la persistenza vi usa la t2m dello store (media dell'ora
    che finisce a t0); negli slot prima la stessa stima all'istante della verita'. Un m(t0 + 1 h)
    diverso cambia la verita' allo slot t0 (scadenza +24 h dell'emissione prima), non la
    persistenza."""
    quota = np.full((LATITUDINI.size, LONGITUDINI.size), 900.0)
    emissioni, corse, sintetica = _emissioni_sintetiche(tmp_path, 2, quota)
    lat, lon = np.array([46.4, 46.6]), np.array([12.3, 12.6])
    scelte = stazioni_p.Stazioni(
        np.array([0, 1]), ("a", "b"), ("arpav", "bolzano"), lat, lon, np.array([900.0, 900.0])
    )
    interpolazione = stazioni_p.interpolazione_bilineare(LATITUDINI, LONGITUDINI, lat, lon)
    clima = stazioni_p.ClimaStazioni(
        np.zeros((12, 4, 2)), np.full((12, 4, 2), 0.3), np.full((12, 2), 1.0)
    )
    ora = pd.Timedelta(hours=1)
    orari = pd.date_range(sintetica.istanti[0], sintetica.istanti[-1] + ora, freq="h")
    medie = pd.Series(np.random.default_rng(6).normal(size=len(orari)), index=orari)
    t0 = pd.Timestamp(emissioni[1].istante)

    def raccogli(medie_orarie):
        store = np.stack(
            [medie_orarie.reindex(sintetica.istanti).to_numpy(), sintetica.t2m[:, 1]], axis=1
        )
        vera = stazioni_p.t2m_vera(
            store,
            sintetica.istanti,
            scelte.fonti,
            ("59", "83200MS"),
            {("arpav", "59"): pd.DataFrame({"t2m_c": medie_orarie, "tp_mm": 0.0})},
        )
        osservate = stazioni_p.Serie(
            sintetica.istanti, vera, sintetica.pioggia, t2m_dello_store=store
        )
        return stazioni_p.raccogli_stazioni(
            emissioni,
            scelte,
            interpolazione,
            stazioni_p.interpola(quota, interpolazione),
            osservate,
            clima,
            corse,
            None,
            USCITE,
            SOGLIA_TP,
        )

    prima = raccogli(medie)
    cambiate = medie.copy()
    cambiate[t0 + ora] += 4.0
    dopo = raccogli(cambiate)

    persistenza = prima.nomi.index("persistenza")
    # Seconda emissione, ARPAV: le scadenze +6...+24 h ripetono gli slot t0 - 18, 12, 6 h e t0.
    prima_di_t0 = [t0 - passo * ora for passo in (18, 12, 6)]
    attese = [(medie[t] + medie[t + ora]) / 2 for t in prima_di_t0]
    np.testing.assert_allclose(prima.t2m[persistenza, 1, :4, 0], [*attese, medie[t0]])
    np.testing.assert_array_equal(dopo.t2m[persistenza], prima.t2m[persistenza])
    assert dopo.t2m_oss[0, 3, 0] - prima.t2m_oss[0, 3, 0] == pytest.approx(2.0)
