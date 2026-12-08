"""Test di `scripts/verifica_neve_campi.py` su dati sintetici: allineamento, metriche, bootstrap."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from dwf.data.features import NormStats
from dwf.data.meteotrentino import CampoNeve
from dwf.models.heads import OutputLayout
from dwf.neve24 import SOGLIE_MM
from dwf.neve_osservata import CorrezioneNeve, FasciaNeve, SogliaEquivalente
from scripts import verifica_neve_campi as verifica

PERIODI = (("2003-01-01", "2023-09-22"), ("2025-10-01", "2026-01-24"))


def _layout(slot: int) -> OutputLayout:
    bersagli = [
        SimpleNamespace(name="t2m", head="gaussian"),
        SimpleNamespace(name="tp", head="hurdle"),
        SimpleNamespace(name="sf", head="fraction_of", soglie_24h_mm=list(SOGLIE_MM)),
        SimpleNamespace(name="tcc", head="gaussian"),
        SimpleNamespace(name="u10", head="gaussian"),
        SimpleNamespace(name="v10", head="gaussian"),
    ]
    return OutputLayout.from_targets(bersagli, slot)


def _stats() -> NormStats:
    nomi = ("t2m", "tp", "tcc", "u10", "v10")
    return NormStats(
        mean=dict.fromkeys(nomi, 0.0),
        std=dict.fromkeys(nomi, 1.0),
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


def _imposta(
    previsione: torch.Tensor, layout: OutputLayout, variabile: str, componente: str, valori
) -> None:
    blocco = layout.block(variabile, componente)
    previsione[0, blocco.start : blocco.stop] = torch.as_tensor(valori, dtype=torch.float32)


def _correzione_neutra() -> CorrezioneNeve:
    """Una fascia sola che non cambia nulla: quantili identici, soglie equivalenti = soglie."""
    return CorrezioneNeve(
        confini_m=(),
        confini_richiesti_m=(),
        periodi=PERIODI,
        soglie_mm=SOGLIE_MM,
        giorni_nevosi_minimi=15,
        sha256_coppie="prova",
        fasce=(
            FasciaNeve(
                quota_min_m=None,
                quota_max_m=None,
                campi=("A", "B", "C", "D"),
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


def test_inizi_con_ultimo_ingresso_alle_06() -> None:
    primo = datetime(2026, 2, 1, 12)

    def valid_time(slot: int) -> datetime:
        return primo + timedelta(hours=6 * (slot - 35190))

    assert verifica.inizi_alle_06(range(35190, 35200), valid_time, 21) == [35193, 35197]


def test_il_giorno_g_finisce_alle_06_del_giorno_del_rilievo() -> None:
    date = verifica.date_dei_giorni([datetime(2026, 2, 7, 6), datetime(2026, 2, 8, 6)], 7)
    assert date.shape == (2, 7)
    assert [str(data) for data in date[0, [0, 6]]] == ["2026-02-08", "2026-02-14"]
    assert str(date[1, 0]) == "2026-02-09"
    with pytest.raises(ValueError, match="06 UTC"):
        verifica.date_dei_giorni([datetime(2026, 2, 7, 12)], 7)


def test_cella_piu_vicina_e_campo_fuori_griglia() -> None:
    latitudini = np.array([47.0, 46.75, 46.5])
    longitudini = np.array([11.0, 11.25, 11.5])
    campi = [CampoNeve("A", "a", 46.7, 11.3, 1500.0), CampoNeve("B", "b", 46.98, 11.02, 900.0)]
    righe, colonne = verifica.celle_piu_vicine(campi, latitudini, longitudini)
    assert righe.tolist() == [1, 0]
    assert colonne.tolist() == [1, 0]
    with pytest.raises(ValueError, match="fuori"):
        verifica.celle_piu_vicine([CampoNeve("C", "c", 45.0, 11.0, 90.0)], latitudini, longitudini)


def test_teste_e_swe_lette_alla_cella_e_alla_fine_del_giorno() -> None:
    layout = _layout(8)
    forma = (8, 2, 3)
    previsione = torch.zeros(1, layout.total_channels, 2, 3)
    for indice in range(len(SOGLIE_MM)):
        logit = np.full(forma, -4.0)
        logit[3, 1, 2] = 4.0  # fine del primo giorno alla cella del campo: conta
        logit[1, 1, 2] = 8.0  # a meta' giornata: non conta
        logit[3, 0, 0] = 8.0  # un'altra cella: non conta
        _imposta(previsione, layout, "sf", f"soglia_{indice}", logit)
    _imposta(previsione, layout, "tp", "occurrence_logit", np.full(forma, 30.0))
    quantita = np.zeros(forma)
    quantita[:4, 1, 2] = 0.001
    quantita[4:, 1, 2] = 0.003
    _imposta(previsione, layout, "tp", "amount", quantita)
    _imposta(previsione, layout, "sf", "fraction_logit", np.zeros(forma))
    vera = torch.zeros(forma)
    vera[:4, 1, 2] = 0.002
    campione = {"target_tp_amount": vera, "target_sf_fraction": torch.ones(forma)}

    teste, swe_h, swe_era5 = verifica.uscite_ai_campi(
        previsione, campione, layout, _stats(), np.array([1]), np.array([2])
    )
    assert teste.shape == (len(SOGLIE_MM), 2, 1)
    np.testing.assert_allclose(teste[:, 0, 0], 1.0 / (1.0 + np.exp(-4.0)), rtol=1e-5)
    np.testing.assert_allclose(teste[:, 1, 0], 1.0 / (1.0 + np.exp(4.0)), rtol=1e-5)
    # Probabilita' ~1 x quantita' 1 e 3 mm per slot x frazione 0,5, per 4 slot.
    np.testing.assert_allclose(swe_h[:, 0], [2.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(swe_era5[:, 0], [8.0, 0.0], rtol=1e-6)


def test_osservati_allineati_per_data_e_campo() -> None:
    rilievi = pd.DataFrame({
        "campo": ["A", "A", "B"],
        "data": pd.to_datetime(["2026-02-08", "2026-02-09", "2026-02-08"]),
        "swe_mm": [3.0, 0.0, 12.0],
    })
    date = verifica.date_dei_giorni([datetime(2026, 2, 7, 6)], 3)
    osservati = verifica.osservati_allineati(rilievi, date, ["A", "B", "C"])
    nan = np.nan
    np.testing.assert_array_equal(
        osservati[0], [[3.0, 12.0, nan], [0.0, nan, nan], [nan, nan, nan]]
    )


def test_climatologia_del_periodo_di_adattamento_con_ripiego_sulla_fascia() -> None:
    date_a = [
        pd.Timestamp(anno, 2, giorno) for anno in range(2004, 2009) for giorno in range(1, 29)
    ]
    date_b = [pd.Timestamp(2004, 2, giorno) for giorno in range(1, 11)]
    rilievi = pd.DataFrame({
        "campo": ["A"] * len(date_a) + ["B"] * len(date_b) + ["A", "A"],
        # Gli ultimi due cadono in R e nella validazione: fuori dalla climatologia.
        "data": [*date_a, *date_b, pd.Timestamp("2024-02-01"), pd.Timestamp("2026-02-15")],
        "swe_mm": [
            *(5.0 if data.day <= 14 else 0.0 for data in date_a),
            *(15.0 if data.day <= 5 else 0.0 for data in date_b),
            50.0,
            50.0,
        ],
    })
    tabella = verifica.climatologia(rilievi, ["A", "B"], np.array([0, 0]), PERIODI)
    assert tabella.shape == (12, len(SOGLIE_MM), 2)
    np.testing.assert_allclose(tabella[1, :, 0], [0.5, 0.0, 0.0])  # A, 140 rilievi propri
    np.testing.assert_allclose(tabella[1, :, 1], [0.5, 5 / 150, 0.0])  # B, 10: la fascia
    assert np.isnan(tabella[6]).all()
    date = verifica.date_dei_giorni([datetime(2026, 2, 27, 6)], 2)
    clima = verifica.clima_alle_date(tabella, date)
    assert clima.shape == (1, len(SOGLIE_MM), 2, 2)
    np.testing.assert_allclose(clima[0, 0, 0], [0.5, 0.5])  # 28/02
    assert np.isnan(clima[0, 0, 1]).all()  # 01/03, marzo senza rilievi


def test_somme_e_metriche_su_un_caso_a_mano() -> None:
    osservati = np.array([[0.0, 2.0, 12.0, 25.0]])
    probabilita = {
        "H": np.array([[[0.1, 0.9, 0.8, 1.0]], [[0.0, 0.2, 0.6, 0.9]], [[0.0, 0.0, 0.1, 0.7]]]),
        verifica.CLIMA: np.broadcast_to(np.array([0.25, 0.1, 0.05])[:, None, None], (3, 1, 4)),
    }
    swe = {"H": np.array([[0.5, 3.0, 8.0, 30.0]])}
    brier, contingenze, errori = verifica.somme_della_finestra(
        probabilita, swe, osservati, np.ones((1, 4), dtype=bool)
    )
    assert brier.shape[:4] == (2, 3, 1, 1)
    assert contingenze.shape == (1, 3, 1, 1, 4)
    assert errori.shape == (1, 1, 1, 3)
    assert contingenze[0, :, 0, 0].tolist() == [[3, 0, 0, 1], [1, 0, 1, 2], [1, 0, 0, 3]]

    metriche = verifica.metriche_neve(brier, contingenze, errori, indice_clima=1)
    # L'indice 0 dei giorni e' la somma di tutti: con un giorno solo coincide col giorno 1.
    assert metriche["brier"][0, 0, :, 0] == pytest.approx([0.06 / 4] * 2)
    assert metriche["brier"][1, 0, 0, 0] == pytest.approx(1.75 / 4)
    assert metriche["bss"][0, :, 0, 0] == pytest.approx(
        [1 - 0.06 / 1.75, 1 - 0.21 / 1.64, 1 - 0.1 / 0.91]
    )
    assert metriche["bss"][1, :, 0, 0] == pytest.approx([0.0] * 3)
    assert (metriche["pod"][0, 1, 0, 0], metriche["far"][0, 1, 0, 0]) == (0.5, 0.0)
    assert metriche["bias"][0, 1, 0, 0] == pytest.approx(0.5)
    assert np.isnan(metriche["sedi"][0, 1, 0, 0])  # nessun falso allarme: SEDI indefinito
    # Giorni nevosi: tutti i campi tranne il primo (0 osservati, 0,5 previsti).
    assert metriche["n_swe"][0, 0, 0] == 3
    assert metriche["mae"][0, 0, 0] == pytest.approx(10 / 3)
    assert metriche["bias_swe"][0, 0, 0] == pytest.approx(2 / 3)


def test_giorni_con_evento_contano_ogni_data_una_volta() -> None:
    date = verifica.date_dei_giorni([datetime(2026, 2, 7, 6), datetime(2026, 2, 8, 6)], 2)
    osservati = np.zeros((2, 2, 2))
    osservati[0, 1, 0] = 12.0  # 09/02, giorno 2 della prima finestra, campo 0
    osservati[1, 0, 1] = 12.0  # 09/02, giorno 1 della seconda finestra, campo 1
    osservati[1, 1, 1] = np.nan
    maschere = np.array([[True, True], [True, False]])
    giorni = verifica.giorni_con_evento(date, osservati, maschere)
    assert giorni.shape == (len(SOGLIE_MM), 3, 2)
    assert giorni[1, :, 0].tolist() == [1, 1, 1]
    assert giorni[1, :, 1].tolist() == [1, 0, 1]
    assert giorni[2].sum() == 0


def test_valutazione_con_bootstrap_e_stampe(capsys: pytest.CaptureFixture[str]) -> None:
    finestre, giorni, campi = 20, 7, 4
    generatore = np.random.default_rng(0)
    osservati = generatore.gamma(0.4, 8.0, size=(finestre, giorni, campi))
    eventi = np.stack([osservati >= soglia for soglia in SOGLIE_MM], axis=1)
    teste = np.clip(0.7 * eventi + generatore.uniform(0.0, 0.3, size=eventi.shape), 0.0, 1.0)
    t0 = [datetime(2026, 2, 7, 6) + timedelta(days=giorno) for giorno in range(finestre)]
    # ERA5 uguale all'osservato: il riferimento deve risultare perfetto.
    estratti = verifica.Estratti("T0", list(range(finestre)), t0, teste, 0.8 * osservati, osservati)
    gruppi = (verifica.TUTTI, "tutte")
    argomenti = {
        "osservati": osservati,
        "date": verifica.date_dei_giorni(t0, giorni),
        "quote": np.array([900.0, 1300.0, 1800.0, 2100.0]),
        "maschere": np.ones((2, campi), dtype=bool),
        "correzione": _correzione_neutra(),
        "clima": np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.1),
        "giorni_per_blocco": 5,
        "ripetizioni": 50,
        "seme": 0,
    }
    valutazioni = [
        verifica.valuta(modello, **argomenti)
        for modello in (estratti, estratti._replace(nome="copia"))
    ]
    prima = valutazioni[0]
    assert prima.varianti_p == ("H", "H corretta", "ERA5", "ERA5 corretta", verifica.CLIMA)
    assert prima.varianti_s == (
        "H", "H quantili", "H rapporto", "ERA5", "ERA5 quantili", "ERA5 rapporto",
    )
    era5 = prima.varianti_p.index("ERA5")
    assert np.allclose(prima.puntuali["brier"][era5], 0.0)
    basso, alto = verifica.intervallo(prima.ricampionate["bss"][:, era5])
    assert np.allclose(basso, 1.0) and np.allclose(alto, 1.0)
    # Correzione neutra: H corretta coincide con H (teste gia' decrescenti o quasi).
    assert prima.puntuali["mae"][prima.varianti_s.index("ERA5 quantili")] == pytest.approx(0.0)
    assert prima.puntuali["mae"][prima.varianti_s.index("H rapporto")] == pytest.approx(
        prima.puntuali["mae"][prima.varianti_s.index("H")]
    )
    assert prima.coppie[0, 0] == finestre * giorni * campi

    verifica.stampa_teste(prima, gruppi)
    righe = capsys.readouterr().out.splitlines()
    assert sum(riga.startswith(f"{verifica.TUTTI} ") for riga in righe) == len(SOGLIE_MM) * 8
    # ERA5 entra come si'/no, non come riferimento alto del Brier (val-02).
    assert any(riga.endswith("ERA5 si/no | ERA5 corretta si/no") for riga in righe)
    # Gli IC dei giorni insieme coprono meno del 95%: le intestazioni lo dicono (r3-val-02).
    assert sum(verifica.NOTA_GIORNI_INSIEME in riga for riga in righe) == 1
    verifica.stampa_swe(prima, gruppi)
    righe = capsys.readouterr().out.splitlines()
    assert sum(verifica.NOTA_GIORNI_INSIEME in riga for riga in righe) == 2
    assert sum(riga.startswith(f"{verifica.TUTTI} ") for riga in righe) == (
        len(SOGLIE_MM) * 6 + 6
    )
    verifica.stampa_affidabilita(prima, gruppi)
    verifica.stampa_confronto(valutazioni, gruppi)
    confronto = [
        riga for riga in capsys.readouterr().out.splitlines() if riga.startswith("tutte ")
    ][-1]
    # Copia identica, stesse estrazioni del bootstrap: differenze nulle.
    assert confronto.count("0.000 [0.000, 0.000]") == len(SOGLIE_MM) + 1


def test_giorni_nevosi_gli_stessi_per_ogni_variante() -> None:
    # Il caso R03 della revisione: con una selezione per variante A sembrerebbe peggio di B.
    osservati = np.array([[2.0, 0.0]])
    swe = {"A": np.array([[0.0, 0.0]]), "B": np.array([[1.0, 2.0]])}
    probabilita = {verifica.CLIMA: np.full((len(SOGLIE_MM), 1, 2), 0.1)}
    maschere = np.ones((1, 2), dtype=bool)
    for ordine in (("A", "B"), ("B", "A")):
        _, _, errori = verifica.somme_della_finestra(
            probabilita, {nome: swe[nome] for nome in ordine}, osservati, maschere
        )
        mae = dict(zip(ordine, (errori[:, 0, 0, 0] / errori[:, 0, 0, 2]).tolist(), strict=True))
        assert mae == {"A": 1.0, "B": 1.5}
        assert errori[:, 0, 0, 2].tolist() == [2.0, 2.0]
    # Una coppia con una previsione NaN esce per tutte; senza neve nessuna coppia.
    con_nan = [swe["A"], np.array([[np.nan, 2.0]])]
    assert verifica.giorni_nevosi_comuni(con_nan, osservati).tolist() == [[False, True]]
    assert not verifica.giorni_nevosi_comuni([np.zeros((1, 2))], np.zeros((1, 2))).any()


def test_un_blocco_solo_non_da_intervalli_e_i_giorni_nevosi_dati_valgono_per_tutte() -> None:
    finestre, giorni, campi = 3, 2, 2
    osservati = np.full((finestre, giorni, campi), 5.0)
    t0 = [datetime(2026, 2, 7, 6) + timedelta(days=giorno) for giorno in range(finestre)]
    teste = np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.5)
    estratti = verifica.Estratti("T0", list(range(finestre)), t0, teste, osservati + 1, osservati)
    argomenti = {
        "osservati": osservati,
        "date": verifica.date_dei_giorni(t0, giorni),
        "quote": np.array([900.0, 2000.0]),
        "maschere": np.ones((1, campi), dtype=bool),
        "correzione": _correzione_neutra(),
        "clima": np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.1),
        "giorni_per_blocco": 5,
        "ripetizioni": 20,
        "seme": 0,
    }
    valutazione = verifica.valuta(estratti, **argomenti)
    assert valutazione.puntuali["mae"][valutazione.varianti_s.index("H"), 0, 0] == 1.0
    assert np.isnan(valutazione.ricampionate["mae"]).all()
    assert verifica._metrica(valutazione, "mae", "H", (0, 0), 2) == "1.00 [-, -]"
    # Un blocco solo: nemmeno la differenza appaiata (jackknife-t) ha intervallo.
    assert verifica._differenza_bss(valutazione, (0, 0, 0)).endswith(" [-, -]")
    # Giorni nevosi dati da fuori (comuni a piu' modelli): li usano tutte le varianti.
    nevosi = np.zeros(osservati.shape, dtype=bool)
    nevosi[0, 0, 0] = True
    sola = verifica.valuta(estratti, **argomenti, nevosi=nevosi)
    assert sola.puntuali["n_swe"][:, 0, 0].tolist() == [1.0] * len(sola.varianti_s)


def _correzione_spostata() -> CorrezioneNeve:
    """La correzione neutra con soglie ERA5 equivalenti diverse: H corretta diversa da H."""
    neutra = _correzione_neutra()
    soglie = tuple(
        SogliaEquivalente(soglia, equivalente, 10, 10, 20)
        for soglia, equivalente in zip(SOGLIE_MM, (2.0, 6.0, 15.0), strict=True)
    )
    return replace(neutra, fasce=(replace(neutra.fasce[0], soglie=soglie),))


def _jackknife_a_mano(statistica, somme, blocchi) -> str:
    """Stima [IC jackknife-t al 95%] scritto a parte, col formato delle stampe: repliche dalle
    finestre degli altri blocchi, pseudo-valori, quantile di scipy.stats.t."""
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
    assert np.isfinite([stima, semiampiezza]).all() and semiampiezza > 0.0
    return f"{stima:.3f} [{stima - semiampiezza:.3f}, {stima + semiampiezza:.3f}]"


def _differenza_su_base(totali: np.ndarray) -> np.ndarray:
    """(prima colonna - seconda) / terza: differenza di BSS con base il Brier della climatologia,
    di MAE con base le coppie."""
    return (totali[..., 0] - totali[..., 1]) / totali[..., 2]


def test_differenze_appaiate_col_jackknife_t_a_blocchi(capsys: pytest.CaptureFixture[str]) -> None:
    """r2-val-03: BSS corretta meno grezza e differenze fra modelli hanno l'IC jackknife-t sui
    blocchi di 5 giorni delle finestre, non il percentile del bootstrap."""
    finestre, giorni, campi = 20, 7, 4
    generatore = np.random.default_rng(3)
    osservati = generatore.gamma(0.4, 8.0, size=(finestre, giorni, campi))
    eventi = np.stack([osservati >= soglia for soglia in SOGLIE_MM], axis=1)
    teste = np.clip(0.6 * eventi + generatore.uniform(0.0, 0.4, size=eventi.shape), 0.0, 1.0)
    t0 = [datetime(2026, 2, 7, 6) + timedelta(days=giorno) for giorno in range(finestre)]
    primo = verifica.Estratti("primo", list(range(finestre)), t0, teste, 0.8 * osservati, osservati)
    secondo = primo._replace(
        nome="secondo",
        teste=np.clip(teste + generatore.normal(0.0, 0.15, size=teste.shape), 0.0, 1.0),
        swe_h=osservati * generatore.lognormal(0.0, 0.5, size=osservati.shape),
    )
    quote = np.array([900.0, 1300.0, 1800.0, 2100.0])
    correzione = _correzione_spostata()
    clima = np.full((finestre, len(SOGLIE_MM), giorni, campi), 0.1)
    varianti = {
        modello.nome: verifica.varianti(modello, quote, correzione, clima)
        for modello in (primo, secondo)
    }
    nevosi = verifica.giorni_nevosi_comuni(
        [valori for _, swe in varianti.values() for valori in swe.values()], osservati
    )
    valutazioni = [
        verifica.valuta(
            modello,
            osservati,
            verifica.date_dei_giorni(t0, giorni),
            quote,
            np.ones((1, campi), dtype=bool),
            correzione,
            clima,
            giorni_per_blocco=5,
            ripetizioni=200,
            seme=0,
            nevosi=nevosi,
        )
        for modello in (primo, secondo)
    ]
    blocchi = np.array([(istante - t0[0]).days // 5 for istante in t0])

    def quadrati(modello: str, variante: str) -> np.ndarray:
        """Somma per finestra di (p - evento)^2 a 1 mm, giorni e campi insieme."""
        probabilita = varianti[modello][0][variante][:, 0]
        return ((probabilita - eventi[:, 0]) ** 2).sum(axis=(1, 2))

    # BSS = 1 - Brier / Brier della climatologia, sulle stesse coppie per tutte le varianti.
    grezza_e_corretta = np.stack(
        [quadrati("primo", variante) for variante in ("H", "H corretta", verifica.CLIMA)], axis=-1
    )
    atteso = _jackknife_a_mano(_differenza_su_base, (grezza_e_corretta,), blocchi)
    assert verifica._differenza_bss(valutazioni[0], (0, 0, 0)) == atteso
    verifica.stampa_confronto(valutazioni, (verifica.TUTTI,))
    uscita = capsys.readouterr().out
    assert "differenza [IC 95% jackknife-t]" in uscita
    assert verifica.NOTA_GIORNI_INSIEME in uscita
    riga = [riga for riga in uscita.splitlines() if riga.startswith(f"{verifica.TUTTI} ")][-1]
    corrette = np.stack(
        [
            quadrati("primo", "H corretta"),
            quadrati("secondo", "H corretta"),
            quadrati("primo", verifica.CLIMA),
        ],
        axis=-1,
    )
    assert f"BSS 1 mm {_jackknife_a_mano(_differenza_su_base, (corrette,), blocchi)} |" in riga

    def assoluti(modello: str) -> np.ndarray:
        swe = varianti[modello][1]["H quantili"]
        return np.where(nevosi, np.abs(swe - osservati), 0.0).sum(axis=(1, 2))

    errori = np.stack([assoluti("secondo"), assoluti("primo"), nevosi.sum(axis=(1, 2))], axis=-1)
    assert riga.endswith(f"MAE {_jackknife_a_mano(_differenza_su_base, (errori,), blocchi)}")
