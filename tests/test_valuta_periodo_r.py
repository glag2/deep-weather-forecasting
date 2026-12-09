"""Test della valutazione unica di R: finestre, guardia, registro, climatologia e riferimenti."""

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwf.data.dataset import TargetSpec, build_targets
from dwf.data.features import NormStats, to_working_units
from dwf.models.heads import OutputLayout
from dwf.neve24 import SOGLIE_MM, errore_giorni_nevosi
from dwf.neve_osservata import CorrezioneNeve, FasciaNeve, SogliaEquivalente
from scripts import valuta_periodo_r as periodo_r
from scripts.valuta_per_quota import _probabilita_teste, campi_della_finestra

SOGLIA_TP = 1e-4
SPECIFICHE = (
    TargetSpec("t2m", "gaussian", None, None),
    TargetSpec("tp", "hurdle", SOGLIA_TP, None),
    TargetSpec("sf", "fraction_of", None, "tp", SOGLIE_MM),
    TargetSpec("tcc", "gaussian", None, None),
    TargetSpec("u10", "gaussian", None, None),
    TargetSpec("v10", "gaussian", None, None),
)
INGRESSI, USCITE = 8, 8
STATS = NormStats(
    mean={"t2m": 280.0, "tp": 0.3, "tcc": 0.6, "u10": 0.5, "v10": -0.2},
    std={"t2m": 8.0, "tp": 0.9, "tcc": 0.35, "u10": 4.0, "v10": 3.5},
    transform={
        "t2m": "identity", "tp": "log1p", "tcc": "identity", "u10": "identity", "v10": "identity"
    },
    scale={"t2m": 1.0, "tp": 1000.0, "tcc": 1.0, "u10": 1.0, "v10": 1.0},
    computed_on_split="train",
)


def _tempi(inizio: datetime):
    return lambda slot: inizio + timedelta(hours=6 * slot)


def _campi_grezzi(slot: int, forma: tuple[int, int], seme: int = 0) -> dict[str, np.ndarray]:
    generatore = np.random.default_rng(seme)
    tp = generatore.choice([0.0, 5e-5, 2e-4, 3e-3, 1.5e-2], size=(slot, *forma))
    sf = tp * generatore.random((slot, *forma))
    # Quantizzazioni diverse di tp e sf nei GRIB: la frazione puo' superare 1 e si limita.
    sf[:, 0, 0] = 1.2 * tp[:, 0, 0]
    return {
        "t2m": (270.0 + 15.0 * generatore.random((slot, *forma))).astype(np.float32),
        "tcc": generatore.random((slot, *forma)).astype(np.float32),
        "u10": (5.0 * generatore.normal(size=(slot, *forma))).astype(np.float32),
        "v10": (5.0 * generatore.normal(size=(slot, *forma))).astype(np.float32),
        "tp": tp.astype(np.float32),
        "sf": sf.astype(np.float32),
    }


def _campione(finestra: dict[str, np.ndarray]) -> dict:
    return build_targets(
        SPECIFICHE, {nome: valori[INGRESSI:] for nome, valori in finestra.items()}, STATS
    )


def _frazione_vera(finestra: dict[str, np.ndarray]) -> np.ndarray:
    tp, sf = finestra["tp"][INGRESSI:], finestra["sf"][INGRESSI:]
    frazione = np.zeros_like(tp)
    np.divide(sf, tp, out=frazione, where=tp > SOGLIA_TP)
    return np.clip(frazione, 0.0, 1.0)


def test_inizi_con_emissione_alle_00_scadenze_nel_periodo_e_slot_utilizzabili():
    valid_time = _tempi(datetime(2023, 9, 1))
    utilizzabili = np.ones(200, dtype=bool)
    utilizzabili[60] = False

    inizi = periodo_r.inizi_del_periodo(
        valid_time, utilizzabili, date(2023, 9, 10), date(2023, 9, 25), ingressi=5, uscite=8
    )

    # Emissione (inizio + 4) alle 00 UTC dal 10/09; ultima scadenza (inizio + 12) entro il 25/09;
    # le finestre che contengono lo slot 60 restano fuori.
    assert inizi == [32, 36, 40, 44, 64, 68, 72, 76, 80, 84]
    assert periodo_r.inizi_del_periodo(
        valid_time, utilizzabili, date(2023, 9, 10), date(2023, 9, 25), 5, 8, ora=6
    )[0] == 33


def test_tocca_r_guarda_ingressi_e_scadenze():
    # 24 slot dal 25/09/2023 00 UTC finiscono il 30/09 alle 18: fuori da R; 25 toccano il 01/10.
    assert not periodo_r.tocca_r(_tempi(datetime(2023, 9, 25)), [0], 24)
    assert periodo_r.tocca_r(_tempi(datetime(2023, 9, 25)), [0], 25)
    # Gli ingressi del 30/09/2025 sono dentro R anche se le scadenze sono dopo.
    assert periodo_r.tocca_r(_tempi(datetime(2025, 9, 30, 18)), [0], 41)
    assert not periodo_r.tocca_r(_tempi(datetime(2025, 10, 1)), [0], 41)
    # Basta una finestra: 2800 slot dopo il 01/01/2022 e' il 02/12/2023.
    assert not periodo_r.tocca_r(_tempi(datetime(2022, 1, 1)), [0], 41)
    assert periodo_r.tocca_r(_tempi(datetime(2022, 1, 1)), [0, 2800], 41)


def test_registro_dell_apertura_una_volta_sola(tmp_path):
    identita = {"periodo": ["2023-10-01", "2025-09-30"], "bootstrap": {"seme": 0}}

    assert periodo_r.registra_apertura(tmp_path, identita, {"codice": {"commit": "abc"}}) is True
    voce = json.loads((tmp_path / periodo_r.REGISTRO).read_text(encoding="utf-8"))
    assert voce["identita"] == identita and voce["provenienza"]["codice"]["commit"] == "abc"
    assert periodo_r.registra_apertura(tmp_path, identita, {}) is False

    with pytest.raises(SystemExit, match="impostazioni diverse \\(bootstrap\\)"):
        periodo_r.registra_apertura(tmp_path, {**identita, "bootstrap": {"seme": 1}}, {})
    assert json.loads((tmp_path / periodo_r.REGISTRO).read_text(encoding="utf-8")) == voce


def _climatologia_attesa(valori, utilizzabili, tempi, inizio, fine):
    """Implementazione diretta, slot per slot, della climatologia di addestramento."""
    forma = valori["t2m"].shape[1:]
    lavoro = {nome: to_working_units(nome, campo) for nome, campo in valori.items()}
    medie = {nome: np.zeros((12, 4, *forma)) for nome in ("t2m", "tcc", "vento")}
    conteggi = np.zeros((12, 4))
    bagnati = np.zeros((12, 4, *forma))
    quantita = np.zeros((12, 4, *forma))
    frazione = np.zeros((12, 4, *forma))
    for slot in range(inizio, fine):
        if not utilizzabili[slot]:
            continue
        mese, ora = tempi[slot].month - 1, tempi[slot].hour // 6
        conteggi[mese, ora] += 1
        medie["t2m"][mese, ora] += lavoro["t2m"][slot]
        medie["tcc"][mese, ora] += lavoro["tcc"][slot]
        medie["vento"][mese, ora] += np.hypot(lavoro["u10"][slot], lavoro["v10"][slot])
        tp, sf = lavoro["tp"][slot], lavoro["sf"][slot]
        bagnato = tp > SOGLIA_TP
        bagnati[mese, ora] += bagnato
        quantita[mese, ora] += np.where(bagnato, tp, 0.0)
        frazione[mese, ora] += np.where(bagnato, np.clip(sf / np.where(bagnato, tp, 1.0), 0, 1), 0)
    giorni = np.zeros(12)
    eventi = np.zeros((12, len(SOGLIE_MM), *forma))
    for slot in range(inizio, fine - 3):
        if tempi[slot].hour != 6 or not utilizzabili[slot : slot + 4].all():
            continue
        tp, sf = lavoro["tp"][slot : slot + 4], lavoro["sf"][slot : slot + 4]
        neve = 1000.0 * np.where(tp > SOGLIA_TP, np.minimum(sf, tp), 0.0).sum(axis=0)
        mese = tempi[slot].month - 1
        giorni[mese] += 1
        for posizione, soglia in enumerate(SOGLIE_MM):
            eventi[mese, posizione] += neve >= soglia
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "t2m": medie["t2m"] / conteggi[..., None, None],
            "tcc": medie["tcc"] / conteggi[..., None, None],
            "vento": medie["vento"] / conteggi[..., None, None],
            "occorrenza": bagnati / conteggi[..., None, None],
            "quantita": np.where(bagnati > 0, quantita / bagnati, SOGLIA_TP),
            "frazione": np.where(bagnati > 0, frazione / bagnati, periodo_r.FRAZIONE_IGNOTA),
            "neve24": eventi / giorni[:, None, None, None],
            "giorni": int(giorni.sum()),
            "slot": int(conteggi.sum()),
        }


def test_climatologia_di_addestramento_come_slot_per_slot():
    # Dal 31/01/2002 00 UTC: lo slot 0 e' fuori dai giorni, poi 4 giorni dalle 06 UTC (31/01,
    # 01/02, 02/02, 03/02); lo slot 6 inutilizzabile toglie il giorno del 01/02.
    valori = _campi_grezzi(17, (2, 3))
    tempi = pd.date_range("2002-01-31", periods=17, freq="6h")
    store = xr.Dataset(
        {nome: (("slot", "latitude", "longitude"), campo) for nome, campo in valori.items()},
        coords={"valid_time": ("slot", tempi), "latitude": [46.0, 45.75],
                "longitude": [11.0, 11.25, 11.5]},
    )
    utilizzabili = np.ones(17, dtype=bool)
    utilizzabili[6] = False

    clima = periodo_r.climatologia_di_addestramento(
        store, utilizzabili, 0, 17, SOGLIA_TP, slot_per_blocco=4
    )
    attesa = _climatologia_attesa(valori, utilizzabili, tempi, 0, 17)

    for nome in periodo_r.TABELLE_CLIMA:
        np.testing.assert_allclose(getattr(clima, nome), attesa[nome], rtol=1e-5, err_msg=nome)
    assert (clima.slot, clima.giorni) == (16, 3)
    assert np.isnan(clima.t2m[2]).all()
    with pytest.raises(ValueError, match="multiplo"):
        periodo_r.climatologia_di_addestramento(store, utilizzabili, 0, 17, SOGLIA_TP,
                                                slot_per_blocco=6)


def test_persistenza_nel_layout_decodificata_come_le_uscite_di_h():
    layout = OutputLayout.from_targets(SPECIFICHE, output_slots=USCITE)
    finestra = _campi_grezzi(INGRESSI + USCITE, (3, 4), seme=1)
    campione = _campione(finestra)

    previsione = periodo_r.previsione_di_persistenza(
        finestra, INGRESSI, USCITE, STATS, layout, SOGLIA_TP
    )
    campi = campi_della_finestra(previsione, campione, layout, STATS)

    indici = [4, 5, 6, 7, 4, 5, 6, 7]
    vere = {nome: valori[INGRESSI:].astype(np.float64) for nome, valori in finestra.items()}
    ripetute = {nome: valori[indici].astype(np.float64) for nome, valori in finestra.items()}
    np.testing.assert_allclose(campi["t2m_abs"], np.abs(ripetute["t2m"] - vere["t2m"]), atol=1e-4)
    np.testing.assert_allclose(
        campi["wind_abs"],
        np.abs(np.hypot(ripetute["u10"], ripetute["v10"]) - np.hypot(vere["u10"], vere["v10"])),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        campi["tcc_abs_pp"], 100 * np.abs(ripetute["tcc"] - vere["tcc"]), atol=1e-3
    )
    occorrenza = (ripetute["tp"] > SOGLIA_TP).astype(float) - (vere["tp"] > SOGLIA_TP)
    np.testing.assert_allclose(campi["tp_brier"], occorrenza**2, atol=1e-9)
    bagnato = vere["tp"] > SOGLIA_TP
    np.testing.assert_allclose(
        campi["tp_wet_abs_mm"],
        np.where(bagnato, 1000 * np.abs(ripetute["tp"] - vere["tp"]), 0.0),
        atol=1e-3,
    )
    tp_24h, sf_24h = finestra["tp"][4:8].sum(axis=0), finestra["sf"][4:8].sum(axis=0)
    frazione_24h = np.where(
        tp_24h > SOGLIA_TP, np.clip(sf_24h / np.maximum(tp_24h, 1e-12), 0, 1),
        periodo_r.FRAZIONE_IGNOTA,
    )
    np.testing.assert_allclose(
        campi["sf_abs"],
        np.where(bagnato, np.abs(frazione_24h - _frazione_vera(finestra)), 0.0),
        atol=1e-5,
    )
    teste = _probabilita_teste(previsione, layout, USCITE // 4)
    attese = np.stack([1000 * sf_24h >= soglia for soglia in SOGLIE_MM])
    np.testing.assert_allclose(teste, np.broadcast_to(attese[:, None], teste.shape), atol=1e-6)


def test_climatologia_nel_layout_per_mese_e_ora_delle_scadenze():
    layout = OutputLayout.from_targets(SPECIFICHE, output_slots=USCITE)
    finestra = _campi_grezzi(INGRESSI + USCITE, (3, 4), seme=2)
    campione = _campione(finestra)
    generatore = np.random.default_rng(3)

    def tabella(minimo, massimo, forma=(12, 4, 3, 4)):
        return (minimo + (massimo - minimo) * generatore.random(forma)).astype(np.float32)

    clima = periodo_r.Climatologia(
        t2m=tabella(260, 290), tcc=tabella(0, 1), vento=tabella(0.5, 9),
        occorrenza=tabella(0.05, 0.6), quantita=tabella(2e-4, 5e-3), frazione=tabella(0, 1),
        neve24=tabella(0, 0.3, (12, 3, 3, 4)), slot=1, giorni=1,
    )
    # Emissione il 31/01/2024 00 UTC: scadenze dal 31/01 06 UTC al 02/02 00 UTC.
    emissione = datetime(2024, 1, 31)
    istanti = [emissione + timedelta(hours=6 * (scadenza + 1)) for scadenza in range(USCITE)]
    giorni = [date(2024, 1, 31), date(2024, 2, 1)]

    previsione = periodo_r.previsione_climatologica(clima, istanti, giorni, STATS, layout)
    campi = campi_della_finestra(previsione, campione, layout, STATS)

    mesi = np.array([istante.month - 1 for istante in istanti])
    ore = np.array([istante.hour // 6 for istante in istanti])
    vere = {nome: valori[INGRESSI:].astype(np.float64) for nome, valori in finestra.items()}
    np.testing.assert_allclose(
        campi["t2m_abs"], np.abs(clima.t2m[mesi, ore] - vere["t2m"]), atol=1e-4
    )
    np.testing.assert_allclose(
        campi["wind_abs"],
        np.abs(clima.vento[mesi, ore] - np.hypot(vere["u10"], vere["v10"])),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        campi["tp_brier"],
        (clima.occorrenza[mesi, ore] - (vere["tp"] > SOGLIA_TP)) ** 2,
        atol=1e-5,
    )
    bagnato = vere["tp"] > SOGLIA_TP
    np.testing.assert_allclose(
        campi["tp_wet_abs_mm"],
        np.where(bagnato, 1000 * np.abs(clima.quantita[mesi, ore] - vere["tp"]), 0.0),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        campi["sf_abs"],
        np.where(bagnato, np.abs(clima.frazione[mesi, ore] - _frazione_vera(finestra)), 0.0),
        atol=1e-5,
    )
    teste = _probabilita_teste(previsione, layout, 2)
    np.testing.assert_allclose(teste[:, 0], clima.neve24[0], atol=1e-5)
    np.testing.assert_allclose(teste[:, 1], clima.neve24[1], atol=1e-5)


def test_date_con_evento_una_volta_per_data():
    eventi = np.zeros((3, 1, 2, 1), dtype=bool)
    emissioni = [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)]
    eventi[0, 0, 1, 0] = True  # 02/01, secondo giorno della prima finestra
    eventi[1, 0, 0, 0] = True  # 02/01, primo giorno della seconda
    eventi[2, 0, 1, 0] = True  # 04/01

    conteggi = periodo_r.date_con_evento(eventi, emissioni)

    assert conteggi[0, :, 0].tolist() == [2, 1, 2]


def test_skill_di_brier_rispetto_al_riferimento():
    finestre = 4
    brier_h = np.zeros((finestre, 1, 1, 1, 18))
    brier_h[..., 0], brier_h[..., 1] = 1.0, 10.0
    brier_clima = brier_h.copy()
    brier_clima[..., 0] = 2.0
    blocchi = np.arange(finestre)

    puntuali, ricampionate = periodo_r.skill_di_brier(
        [brier_h, brier_clima], blocchi, ripetizioni=50, seme=0
    )

    np.testing.assert_allclose(puntuali[0], 0.1)
    np.testing.assert_allclose(puntuali[1], 0.2)
    assert ricampionate[0].shape == (50, 1, 2, 1)
    assert periodo_r._con_skill(puntuali, ricampionate, (0, 0, 0), 1) == "0.500 [0.500, 0.500]"


def test_scomposizione_brier_di_una_previsione_affidabile():
    somme = np.zeros((1, 1, 18))
    # Classe [0, 0,05): 100 celle, p 0,01, 1 evento; classe [0,2, 0,5): 10 celle, p 0,3, 3 eventi.
    somme[0, 0, 1:3] = (110, 4)
    somme[0, 0, 3:6] = (100, 1.0, 1)
    somme[0, 0, 9:12] = (10, 3.0, 3)

    scomposizione = periodo_r.scomposizione_brier(somme)

    frequenza = 4 / 110
    assert scomposizione["affidabilita"][0, 0] == pytest.approx(0.0, abs=1e-15)
    assert scomposizione["risoluzione"][0, 0] == pytest.approx(
        (100 * (0.01 - frequenza) ** 2 + 10 * (0.3 - frequenza) ** 2) / 110
    )
    assert scomposizione["incertezza"][0, 0] == pytest.approx(frequenza * (1 - frequenza))


def _correzione_neutra() -> CorrezioneNeve:
    """Una fascia sola che non cambia nulla: quantili identici, soglie equivalenti = soglie."""
    return CorrezioneNeve(
        confini_m=(),
        confini_richiesti_m=(),
        periodi=(("2003-01-01", "2023-09-22"),),
        soglie_mm=SOGLIE_MM,
        giorni_nevosi_minimi=15,
        sha256_coppie="prova",
        fasce=(
            FasciaNeve(
                quota_min_m=None,
                quota_max_m=None,
                campi=("A", "B", "C"),
                coppie=100,
                giorni_nevosi=20,
                coppie_bagnate=50,
                media_osservata_mm=5.0,
                media_era5_mm=5.0,
                rapporto=1.0,
                livelli=(0.25, 0.5, 0.75),
                quantili_era5_mm=(1.0, 2.0, 30.0),
                quantili_osservati_mm=(1.0, 2.0, 30.0),
                soglie=tuple(SogliaEquivalente(soglia, soglia, 10, 10, 20) for soglia in SOGLIE_MM),
            ),
        ),
    )


def _valuta_swe(osservati, swe_h, swe_era5, maschere):
    """`valuta_con_la_regola_di_r` su SWE sintetiche (finestra, giorno, campo)."""
    finestre, giorni, campi = osservati.shape
    t0 = [datetime(2024, 1, 7, 6) + timedelta(days=giorno) for giorno in range(finestre)]
    teste = np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.3)
    estratti = periodo_r.Estratti(periodo_r.H, list(range(finestre)), t0, teste, swe_h, swe_era5)
    valutazioni = periodo_r.valuta_con_la_regola_di_r(
        estratti,
        osservati,
        periodo_r.date_dei_giorni(t0, giorni),
        np.linspace(900.0, 2100.0, campi),
        maschere,
        _correzione_neutra(),
        np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.1),
        SimpleNamespace(giorni_per_blocco=5, ripetizioni=50, seme=0),
    )
    return valutazioni, t0


def _somme_all_apertura(swe, osservati, maschere) -> np.ndarray:
    """[somma |e|, somma e, n] (finestra, gruppo, 3) con `errore_giorni_nevosi`, la funzione con
    cui `verifica_neve_campi` sommava la SWE quando R e' stato aperto: giorno per giorno."""
    somme = np.zeros((osservati.shape[0], len(maschere), 3))
    for finestra, giorno in np.ndindex(osservati.shape[:2]):
        for gruppo, maschera in enumerate(maschere):
            somme[finestra, gruppo] += errore_giorni_nevosi(
                swe[finestra, giorno], osservati[finestra, giorno], maschera=maschera
            )
    return somme


def test_swe_dei_campi_neve_con_la_regola_dell_apertura_di_r():
    # Il caso R03 della revisione: osservata [2, 0], H [0, 0], ERA5 [1, 2]. All'apertura di R ogni
    # SWE contava i propri giorni nevosi: H 2 mm su una coppia, ERA5 1,5 su due. Coi giorni comuni
    # a tutte le varianti (default di `valuta` dal 05/12) H varrebbe 1 su due: R cambierebbe.
    valutazioni, _ = _valuta_swe(
        np.array([[[2.0, 0.0]]]),
        np.array([[[0.0, 0.0]]]),
        np.array([[[1.0, 2.0]]]),
        np.ones((1, 2), dtype=bool),
    )
    for nome, coppie, mae, bias in ((periodo_r.H, 1, 2.0, -2.0), ("ERA5", 2, 1.5, 0.5)):
        variante = valutazioni[nome].varianti_s.index(nome)
        puntuali = valutazioni[nome].puntuali
        assert puntuali["n_swe"][variante, 0, 0] == coppie
        assert puntuali["mae"][variante, 0, 0] == pytest.approx(mae)
        assert puntuali["bias_swe"][variante, 0, 0] == pytest.approx(bias)
    # Dati casuali con NaN e due gruppi: le somme di allora, anche nelle repliche del bootstrap
    # (stesse estrazioni).
    generatore = np.random.default_rng(5)
    osservati, swe_h, swe_era5 = (generatore.gamma(0.5, 4.0, size=(12, 2, 3)) for _ in range(3))
    osservati[2, 0, 1] = np.nan
    swe_h[1, 1, 0] = np.nan
    maschere = np.array([[True, True, True], [True, False, True]])
    valutazioni, t0 = _valuta_swe(osservati, swe_h, swe_era5, maschere)
    blocchi = periodo_r.blocchi_di_giorni(t0, 5)
    for nome, swe in ((periodo_r.H, swe_h), ("ERA5", swe_era5)):
        valutazione = valutazioni[nome]
        variante = valutazione.varianti_s.index(nome)
        allora = _somme_all_apertura(swe, osservati, maschere)
        totale = allora.sum(axis=0)
        assert totale[:, 2].min() > 0
        np.testing.assert_allclose(valutazione.puntuali["n_swe"][variante, 0], totale[:, 2])
        np.testing.assert_allclose(
            valutazione.puntuali["mae"][variante, 0], totale[:, 0] / totale[:, 2]
        )
        np.testing.assert_allclose(
            valutazione.puntuali["bias_swe"][variante, 0], totale[:, 1] / totale[:, 2]
        )
        (ricampionate,) = periodo_r.ricampiona_a_blocchi([allora], blocchi, ripetizioni=50, seme=0)
        np.testing.assert_allclose(
            valutazione.ricampionate["mae"][:, variante, 0],
            ricampionate[..., 0] / ricampionate[..., 2],
        )
