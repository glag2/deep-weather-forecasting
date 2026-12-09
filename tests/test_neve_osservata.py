"""Test di `dwf.neve_osservata`: periodi, fasce, stime per fascia e loro applicazione."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dwf.neve_osservata import (
    CorrezioneNeve,
    FasciaNeve,
    SogliaEquivalente,
    carica_correzione,
    confini_uniti,
    coppie_di_adattamento,
    indici_fascia,
    mappa_quantili,
    nel_periodo,
    probabilita_corrette,
    riepilogo_fasce,
    salva_correzione,
    soglie_equivalenti,
    stima_correzione,
    swe_corretta,
)

SOGLIE = (1.0, 10.0, 20.0)


def _coppie(
    campo: str, quota: float, osservati, era5, inizio: str = "2010-01-01"
) -> pd.DataFrame:
    """Coppie di un campo in giorni consecutivi da `inizio`."""
    osservati = np.asarray(osservati, dtype=float)
    return pd.DataFrame({
        "campo": campo,
        "data": pd.date_range(inizio, periods=osservati.size, freq="D"),
        "swe_mm": osservati,
        "era5_mm": np.asarray(era5, dtype=float),
        "quota_campo": quota,
    })


def _fascia(
    minimo: float | None, massimo: float | None, rapporto: float, equivalenti
) -> FasciaNeve:
    """Fascia a mano: nodi dei quantili (0,0) (0.5,0) (1,2) (10,30)."""
    return FasciaNeve(
        quota_min_m=minimo,
        quota_max_m=massimo,
        campi=("X",),
        coppie=100,
        giorni_nevosi=20,
        coppie_bagnate=50,
        media_osservata_mm=rapporto,
        media_era5_mm=1.0,
        rapporto=rapporto,
        livelli=(0.25, 0.5, 0.75),
        quantili_era5_mm=(0.5, 1.0, 10.0),
        quantili_osservati_mm=(0.0, 2.0, 30.0),
        soglie=tuple(
            SogliaEquivalente(soglia, equivalente, 10, 10, 20)
            for soglia, equivalente in zip(SOGLIE, equivalenti, strict=True)
        ),
    )


def _correzione(*fasce: FasciaNeve, confini: tuple[float, ...] = ()) -> CorrezioneNeve:
    return CorrezioneNeve(
        confini_m=confini,
        confini_richiesti_m=confini,
        periodi=(("2003-01-01", "2023-09-22"),),
        soglie_mm=SOGLIE,
        giorni_nevosi_minimi=15,
        sha256_coppie="prova",
        fasce=fasce,
    )


def test_periodi_di_adattamento_fuori_da_r_e_dalla_validazione() -> None:
    date = [
        "2003-01-01", "2023-09-22", "2023-09-23", "2024-02-01", "2025-09-30", "2025-10-01",
        "2026-01-24", "2026-01-25", "2026-02-15",
    ]
    assert nel_periodo(date).tolist() == [
        True, True, False, False, False, True, True, False, False,
    ]
    with pytest.raises(ValueError, match="rovesciato"):
        nel_periodo(date, (("2020-01-02", "2020-01-01"),))


def test_fascia_per_quota_del_campo_con_il_confine_nella_fascia_sopra() -> None:
    quote = np.array([0.0, 699.9, 700.0, 1199.0, 1200.0, 1700.0, 3000.0])
    assert indici_fascia(quote, (700.0, 1200.0, 1700.0)).tolist() == [0, 0, 1, 1, 2, 3, 3]
    assert int(indici_fascia(1500.0, ())) == 0
    with pytest.raises(ValueError, match="non finite"):
        indici_fascia(np.array([np.nan]), (700.0,))


def test_le_fasce_scarse_si_uniscono_alla_vicina() -> None:
    neve = np.zeros(60)
    neve[:30] = 5.0
    poca = np.zeros(60)
    poca[:5] = 5.0
    coppie = pd.concat([
        _coppie("BASSO", 500.0, poca, poca),
        _coppie("MEDIO", 900.0, neve, neve),
        _coppie("ALTO", 1500.0, neve, neve),
        _coppie("CIMA", 2000.0, poca, poca),
    ])
    riepilogo = riepilogo_fasce(coppie)
    assert riepilogo["fascia"].tolist() == ["<700", "700-1200", "1200-1700", ">1700"]
    assert riepilogo["campi"].tolist() == [1, 1, 1, 1]
    assert riepilogo["coppie"].tolist() == [60, 60, 60, 60]
    assert riepilogo["giorni_1mm"].tolist() == [5, 30, 30, 5]
    # La piu' bassa sale, l'ultima scende; i giorni uguali di campi diversi contano una volta.
    assert confini_uniti(coppie) == (1200.0,)
    with pytest.raises(ValueError, match="giorni nevosi in tutto"):
        confini_uniti(_coppie("BASSO", 500.0, poca, poca))


def test_coppie_controllate_e_residui_negativi_azzerati() -> None:
    coppie = _coppie("A", 1500.0, [1.0, 0.0], [-1e-12, 2.0])
    assert coppie_di_adattamento(coppie)["era5_mm"].tolist() == [0.0, 2.0]
    with pytest.raises(ValueError, match="negativa"):
        coppie_di_adattamento(_coppie("A", 1500.0, [1.0], [-0.5]))
    with pytest.raises(ValueError, match="mancanti"):
        coppie_di_adattamento(coppie.drop(columns="quota_campo"))
    with pytest.raises(ValueError, match="stesso campo"):
        coppie_di_adattamento(pd.concat([coppie, coppie]))


def test_stime_su_osservato_doppio_di_era5() -> None:
    era5 = np.arange(300) / 10.0
    correzione = stima_correzione(_coppie("A", 1500.0, 2.0 * era5, era5), confini_m=())
    (fascia,) = correzione.fasce
    assert fascia.nome == "tutte"
    assert (fascia.coppie, fascia.giorni_nevosi, fascia.coppie_bagnate) == (300, 295, 295)
    assert fascia.rapporto == pytest.approx(2.0)
    valori = np.array([0.0, 0.3, 3.0, 10.0, 100.0])
    np.testing.assert_allclose(mappa_quantili(valori, fascia), 2.0 * valori, atol=1e-9)
    # Osservato >= X se e solo se ERA5 >= X/2: la soglia sta fra X/2 e il valore appena sotto.
    assert [voce.soglia_era5_mm for voce in fascia.soglie] == pytest.approx([0.45, 4.95, 9.95])
    assert [voce.eventi_osservati for voce in fascia.soglie] == [295, 250, 200]
    assert [voce.eventi_era5 for voce in fascia.soglie] == [290, 200, 100]
    assert [voce.giorni_evento for voce in fascia.soglie] == [295, 250, 200]


def test_la_stima_ignora_r_e_validazione() -> None:
    era5 = np.arange(300) / 10.0
    dentro = _coppie("A", 1500.0, 2.0 * era5, era5)
    fuori = pd.concat([
        _coppie("A", 1500.0, 50.0 + era5, era5, inizio="2024-01-01"),
        _coppie("A", 1500.0, 50.0 + era5[:60], era5[:60], inizio="2026-01-25"),
    ])
    sola = stima_correzione(dentro, confini_m=())
    assert stima_correzione(pd.concat([dentro, fuori]), confini_m=()).fasce == sola.fasce


def test_swe_corretta_con_la_fascia_della_quota() -> None:
    correzione = _correzione(
        _fascia(None, 1500.0, 1.5, SOGLIE), _fascia(1500.0, None, 2.0, SOGLIE), confini=(1500.0,)
    )
    swe = np.array([[10.0, 10.0], [np.nan, 0.0]])
    quote = np.array([1000.0, 2000.0])
    np.testing.assert_allclose(
        swe_corretta(swe, quote, correzione, metodo="rapporto"), [[15.0, 20.0], [np.nan, 0.0]]
    )
    # Fra i nodi lineare; oltre l'ultimo (10 mm) il suo rapporto 30/10.
    np.testing.assert_allclose(
        swe_corretta(np.array([0.25, 0.75, 5.5, 20.0]), 1000.0, correzione), [0.0, 1.0, 16.0, 60.0]
    )
    assert float(swe_corretta(10.0, 2000.0, correzione, metodo="rapporto")) == pytest.approx(20.0)
    with pytest.raises(ValueError, match="negativa"):
        swe_corretta(np.array([-1.0]), 1000.0, correzione)
    with pytest.raises(ValueError, match="Metodo"):
        swe_corretta(np.array([1.0]), 1000.0, correzione, metodo="mediana")


def test_probabilita_lette_in_log_soglia_alle_soglie_equivalenti() -> None:
    teste = {1.0: np.array([0.8]), 10.0: np.array([0.4]), 20.0: np.array([0.2])}

    def lette(equivalenti) -> list[float]:
        correzione = _correzione(_fascia(None, None, 1.5, equivalenti))
        uscita = probabilita_corrette(teste, 1500.0, correzione)
        return [float(uscita[soglia][0]) for soglia in SOGLIE]

    assert lette(SOGLIE) == pytest.approx([0.8, 0.4, 0.2])
    # sqrt(10) a meta' fra 1 e 10 in log; 20 sqrt(2) oltre 20, pendenza del tratto 10-20.
    assert lette((math.sqrt(10.0), 10.0, 20.0 * math.sqrt(2.0))) == pytest.approx([0.6, 0.4, 0.1])
    # Sotto 1 mm: pendenza del tratto 1-10, limitata a 1.
    assert lette((0.1, 0.5, 1.0)) == pytest.approx([1.0, 0.8 + 0.4 * math.log10(2.0), 0.8])
    # Oltre: limitata a 0.
    assert lette((1.0, 10.0, 80.0)) == pytest.approx([0.8, 0.4, 0.0])


def test_probabilita_monotone_anche_con_teste_incrociate() -> None:
    correzione = _correzione(
        _fascia(None, 1500.0, 1.5, SOGLIE),
        _fascia(1500.0, None, 2.0, (0.7, 4.0, 9.0)),
        confini=(1500.0,),
    )
    quote = np.array([1000.0, 2500.0])
    assert soglie_equivalenti(quote, correzione)[10.0].tolist() == [10.0, 4.0]
    generatore = np.random.default_rng(0)
    teste = {soglia: generatore.uniform(size=(50, 2)) for soglia in SOGLIE}
    uscita = probabilita_corrette(teste, quote, correzione)
    valori = np.stack([uscita[soglia] for soglia in SOGLIE])
    assert valori.shape == (3, 50, 2)
    assert ((valori >= 0.0) & (valori <= 1.0)).all()
    assert (np.diff(valori, axis=0) <= 1e-12).all()
    # Teste incrociate: riordinate in modo decrescente prima di leggere la curva.
    incrociate = {1.0: np.array(0.3), 10.0: np.array(0.5), 20.0: np.array(0.1)}
    assert float(probabilita_corrette(incrociate, 1000.0, correzione)[1.0]) == pytest.approx(0.5)
    con_nan = {1.0: np.array([np.nan, 0.5]), 10.0: np.array([0.2, 0.2]), 20.0: np.array([0.1] * 2)}
    corrette = probabilita_corrette(con_nan, 1000.0, correzione)[10.0]
    assert np.isnan(corrette[0]) and corrette[1] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="fuori"):
        probabilita_corrette({1.0: np.array([1.2]), 10.0: np.array([0.1])}, 1000.0, correzione)
    with pytest.raises(ValueError, match="due soglie"):
        probabilita_corrette({1.0: np.array([0.5])}, 1000.0, correzione)


def test_json_andata_e_ritorno_e_file_rovinati(tmp_path: Path) -> None:
    era5 = np.arange(300) / 10.0
    coppie = pd.concat([
        _coppie("A", 1000.0, 2.0 * era5, era5),
        _coppie("B", 2000.0, 1.5 * era5, era5),
    ])
    correzione = stima_correzione(coppie, confini_m=(1500.0,), sha256_coppie="abc")
    percorso = tmp_path / "correzione.json"
    salva_correzione(correzione, percorso)
    assert carica_correzione(percorso) == correzione
    dati = json.loads(percorso.read_text(encoding="utf-8"))
    assert [voce["nome"] for voce in dati["fasce"]] == ["<1500", ">1500"]
    assert dati["fasce"][0]["quota_min_m"] is None
    assert dati["fasce"][1]["rapporto"] == pytest.approx(1.5)

    # Soglia non stimabile: null nel file, NaN in memoria e nelle probabilita'.
    senza_eventi = _correzione(_fascia(None, None, 1.5, (1.0, 10.0, math.nan)))
    salva_correzione(senza_eventi, percorso)
    caricata = carica_correzione(percorso)
    assert math.isnan(caricata.fasce[0].soglie[2].soglia_era5_mm)
    teste = {soglia: np.array([0.5]) for soglia in SOGLIE}
    assert np.isnan(probabilita_corrette(teste, 1000.0, caricata)[20.0][0])

    dati["fasce"][1]["quantili_osservati_mm"][3] = -1.0
    percorso.write_text(json.dumps(dati), encoding="utf-8")
    with pytest.raises(ValueError, match="quantili"):
        carica_correzione(percorso)
    dati["versione"] = 99
    percorso.write_text(json.dumps(dati), encoding="utf-8")
    with pytest.raises(ValueError, match="Versione"):
        carica_correzione(percorso)
