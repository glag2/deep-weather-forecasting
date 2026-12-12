"""Proprieta' dell'ingestione (Hypothesis): accumuli ERA5 del training, corse IFS del tempo reale,
stazioni portate sulle celle."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dwf import slots
from dwf.data import corse_ifs, ingest

FINITI = st.floats(-1e3, 1e3, allow_nan=False, width=32)
PIOGGIA = st.floats(0.0, 0.5, allow_nan=False, width=32)


# --------------------------------------------------------------------------- training: ERA5


@given(
    st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2030, 1, 1)), st.integers(1, 24)
)
def test_gli_istanti_precedenti_sono_quelli_di_slots(momento, finestra):
    momento = momento.replace(minute=0, second=0, microsecond=0)
    istanti = ingest.accumulation_instants(momento.replace(tzinfo=UTC), finestra, "precedente")
    attesi = slots.trailing_accumulation_times(momento, finestra)
    assert istanti == [pd.Timestamp(t) for t in attesi]
    assert all(t.tzinfo is None for t in istanti)


@st.composite
def serie_orarie(draw):
    """Due file mensili con ore orarie in comune (NaN nel file che non le possiede)."""
    ore = draw(st.integers(8, 30))
    taglio = draw(st.integers(1, ore - 1))
    finestra = draw(st.integers(1, min(6, ore)))
    inizio = pd.Timestamp("2020-01-31 12:00")
    tempi = [inizio + pd.Timedelta(hours=k) for k in range(ore)]
    valori = draw(arrays(np.float32, (ore, 2, 3), elements=PIOGGIA))
    primo = valori.copy()
    primo[taglio:] = np.nan
    secondo = valori.copy()
    secondo[:taglio] = np.nan
    indice = {t: k for k, t in enumerate(tempi)}
    fini = draw(st.lists(st.integers(finestra - 1, ore - 1), min_size=1, max_size=5))
    finestre = [tempi[fine - finestra + 1 : fine + 1] for fine in fini]
    return valori, [(indice, {"tp": primo}), (indice, {"tp": secondo})], finestre, fini, finestra


@given(serie_orarie(), st.booleans())
def test_la_somma_della_finestra_e_la_somma_delle_ore_anche_a_cavallo_dei_file(caso, inverti):
    valori, serie, finestre, fini, finestra = caso
    if inverti:
        serie = serie[::-1]
    somme = ingest.sum_accumulation_windows(serie, finestre, "prova")["tp"]
    for posizione, fine in enumerate(fini):
        attesa = valori[fine - finestra + 1 : fine + 1].sum(axis=0)
        np.testing.assert_allclose(somme[posizione], attesa, rtol=1e-5, atol=1e-6)
    assert (somme >= 0).all()


def test_un_ora_mancante_ferma_l_ingestione():
    tempi = [pd.Timestamp("2020-01-01") + pd.Timedelta(hours=k) for k in range(3)]
    serie = [({t: k for k, t in enumerate(tempi)}, {"tp": np.ones((3, 1, 1), np.float32)})]
    with pytest.raises(ingest.IngestError):
        ingest.sum_accumulation_windows(serie, [[*tempi, tempi[-1] + pd.Timedelta(hours=1)]], "p")


@given(
    st.lists(
        st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2030, 1, 1)), max_size=20
    )
)
def test_i_tempi_utc_diventano_ingenui_senza_spostarsi(tempi):
    consapevoli = [t.replace(tzinfo=UTC) for t in tempi]
    convertiti = ingest.as_naive_utc(consapevoli)
    assert convertiti.dtype == np.dtype("datetime64[ns]")
    assert [pd.Timestamp(v).to_pydatetime() for v in convertiti] == tempi


# --------------------------------------------------------------------------- tempo reale: IFS


@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 20), st.integers(1, 4)),
        elements=st.floats(0, 0.2, allow_nan=False),
    )
)
def test_la_cumulata_resa_monotona_non_scende_e_conserva_il_totale(cumulata):
    monotona = corse_ifs.cumulata_monotona(cumulata)
    assert (np.diff(monotona, axis=0) >= 0).all()
    assert (monotona <= cumulata).all()
    np.testing.assert_array_equal(monotona[-1], cumulata[-1])


@given(arrays(np.float64, st.integers(1, 20), elements=st.floats(0, 0.2, allow_nan=False)))
def test_una_cumulata_gia_monotona_non_cambia(incrementi):
    cumulata = np.cumsum(incrementi)
    np.testing.assert_array_equal(corse_ifs.cumulata_monotona(cumulata), cumulata)


@given(
    arrays(np.float64, st.integers(2, 20), elements=st.floats(0, 0.2, allow_nan=False)), st.data()
)
def test_i_valori_mancanti_restano_mancanti(cumulata, dati):
    buchi = dati.draw(arrays(bool, cumulata.shape))
    con_buchi = np.where(buchi, np.nan, cumulata)
    monotona = corse_ifs.cumulata_monotona(con_buchi)
    np.testing.assert_array_equal(np.isnan(monotona), buchi)
    presenti = monotona[~buchi]
    assert (np.diff(presenti) >= 0).all()


@given(
    arrays(
        np.float32,
        st.tuples(st.integers(1, 20), st.integers(1, 3), st.integers(1, 3)),
        elements=st.floats(0, 0.25, allow_nan=False, width=32),
    )
)
def test_la_pioggia_a_6_ore_non_e_negativa_e_somma_alla_cumulata_finale(cumulata):
    pioggia = corse_ifs.pioggia_6h_mm(cumulata)
    assert pioggia.dtype == np.float32 and pioggia.shape == cumulata.shape
    assert (pioggia >= 0).all()
    np.testing.assert_allclose(
        pioggia.sum(axis=0), 1000.0 * cumulata[-1].astype(np.float64), rtol=1e-4, atol=1e-3
    )


@st.composite
def griglia_e_punti(draw):
    n_lat, n_lon = draw(st.integers(2, 8)), draw(st.integers(2, 8))
    passo_lat, passo_lon = draw(st.floats(0.05, 1.0)), draw(st.floats(0.05, 1.0))
    lat = 45.0 + passo_lat * np.arange(n_lat)
    if draw(st.booleans()):
        lat = lat[::-1]  # i GRIB IFS vanno da nord a sud
    lon = 10.0 + passo_lon * np.arange(n_lon)
    punti = draw(st.integers(1, 12))
    frazioni = draw(arrays(np.float64, (punti, 2), elements=st.floats(0, 1)))
    plat = lat.min() + frazioni[:, 0] * (lat.max() - lat.min())
    plon = lon.min() + frazioni[:, 1] * (lon.max() - lon.min())
    return lat, lon, plat, plon


@given(griglia_e_punti(), st.floats(-50, 50), st.floats(-5, 5), st.floats(-5, 5))
def test_l_interpolazione_bilineare_riproduce_un_campo_lineare(caso, a, b, c):
    lat, lon, plat, plon = caso
    campo = a + b * lat[:, None] + c * lon[None, :]
    valori = corse_ifs.interpola_bilineare(campo, corse_ifs.pesi_bilineari(lat, lon, plat, plon))
    np.testing.assert_allclose(valori, a + b * plat + c * plon, rtol=1e-5, atol=1e-3)


@given(griglia_e_punti(), st.data())
def test_l_interpolazione_resta_fra_minimo_e_massimo_e_ridà_i_nodi(caso, dati):
    lat, lon, plat, plon = caso
    campo = dati.draw(arrays(np.float64, (len(lat), len(lon)), elements=st.floats(-100, 100)))
    valori = corse_ifs.interpola_bilineare(campo, corse_ifs.pesi_bilineari(lat, lon, plat, plon))
    assert (valori >= campo.min() - 1e-3).all() and (valori <= campo.max() + 1e-3).all()
    i, j = dati.draw(st.integers(0, len(lat) - 1)), dati.draw(st.integers(0, len(lon) - 1))
    nodo = corse_ifs.interpola_bilineare(
        campo, corse_ifs.pesi_bilineari(lat, lon, np.array([lat[i]]), np.array([lon[j]]))
    )
    np.testing.assert_allclose(nodo, [campo[i, j]], rtol=1e-6, atol=1e-4)


@given(griglia_e_punti(), st.floats(0.01, 5.0))
def test_un_punto_fuori_dalla_griglia_si_rifiuta(caso, fuori):
    lat, lon, _, _ = caso
    with pytest.raises(corse_ifs.CorseIfsError):
        corse_ifs.pesi_bilineari(lat, lon, np.array([lat.max() + fuori]), np.array([lon[0]]))


@given(st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2030, 1, 1)))
def test_la_corsa_si_cerca_solo_con_riferimento_alle_00(momento):
    assume(momento.hour or momento.minute or momento.second)
    lettore = object.__new__(corse_ifs.LettoreCorseIfs)
    lettore.cartella = None  # non deve servire: si esce prima di guardare il disco
    assert lettore.percorso(momento) is None
    assert corse_ifs.nome_corsa(momento.date()).startswith(f"{momento:%Y%m%d}00")
    assert (momento + timedelta(0)).date() == momento.date()


# --------------------------------------------------------------------------- stazioni -> celle

from dwf.data import stazioni_ingresso as si  # noqa: E402
from dwf.osservazioni import Stazione  # noqa: E402

LAT_H = 45.0 + 0.25 * np.arange(8)
LON_H = 10.0 + 0.25 * np.arange(10)
QUOTA_H = np.linspace(200, 2500, LAT_H.size * LON_H.size).reshape(LAT_H.size, LON_H.size)


@st.composite
def stazioni_vicine(draw):
    n = draw(st.integers(1, 25))
    return [
        Stazione(
            draw(st.sampled_from(["arpav", "dwd", "geosphere"])),
            str(k),
            f"s{k}",
            draw(st.floats(44.5, 47.2)),
            draw(st.floats(9.6, 12.6)),
            draw(st.floats(0, 3500)),
        )
        for k in range(n)
    ]


@given(stazioni_vicine())
def test_ogni_stazione_cade_nella_sua_cella_e_le_celle_sono_consecutive(stazioni):
    celle = si.assegna_celle(stazioni, LAT_H, LON_H, QUOTA_H)
    for voce in celle:
        assert abs(LAT_H[voce.riga] - voce.lat) <= 0.125 + 1e-9
        assert abs(LON_H[voce.colonna] - voce.lon) <= 0.125 + 1e-9
        assert voce.quota_cella_m == QUOTA_H[voce.riga, voce.colonna]
    dentro = {
        s.id
        for s in stazioni
        if LAT_H[0] - 0.125 <= s.lat <= LAT_H[-1] + 0.125
        and LON_H[0] - 0.125 <= s.lon <= LON_H[-1] + 0.125
    }
    assert {v.id for v in celle} <= dentro
    ordine = sorted({(v.riga, v.colonna) for v in celle})
    assert all(v.cella == ordine.index((v.riga, v.colonna)) for v in celle)


@given(stazioni_vicine(), st.data())
def test_per_ogni_cella_e_variabile_resta_la_stazione_piu_vicina_alla_quota(stazioni, dati):
    celle = si.assegna_celle(stazioni, LAT_H, LON_H, QUOTA_H)
    attive = {
        (v.fonte, v.id): tuple(dati.draw(st.lists(st.sampled_from(["t2m", "tp6"]), unique=True)))
        for v in celle
    }
    scelte = si.una_per_cella(celle, attive)
    righe, colonne, _ = si.celle_uniche(scelte)
    assert len(set(zip(righe, colonne, strict=True))) == len(righe)
    for nome in ("t2m", "tp6"):
        per_cella: dict[tuple[int, int], list] = {}
        for v in scelte:
            if nome in v.variabili:
                per_cella.setdefault((v.riga, v.colonna), []).append(v)
        for (riga, colonna), vincitrici in per_cella.items():
            assert len(vincitrici) == 1
            candidate = [
                v
                for v in celle
                if (v.riga, v.colonna) == (riga, colonna) and nome in attive[(v.fonte, v.id)]
            ]
            migliore = min(abs(v.quota_m - v.quota_cella_m) for v in candidate)
            assert abs(vincitrici[0].quota_m - vincitrici[0].quota_cella_m) == migliore
        coperte = {(v.riga, v.colonna) for v in celle if nome in attive[(v.fonte, v.id)]}
        assert set(per_cella) == coperte


@given(st.floats(-40, 40), st.floats(0, 3500), st.floats(0, 3500))
def test_la_temperatura_scende_di_6_5_gradi_per_chilometro(t2m, quota_stazione, quota_cella):
    ridotta = si.riduci_alla_quota(np.array([t2m]), quota_stazione, quota_cella)[0]
    assert np.isclose(ridotta - t2m, -0.0065 * (quota_cella - quota_stazione), atol=1e-9)
    assert np.isclose(
        si.riduci_alla_quota(np.array([ridotta]), quota_cella, quota_stazione)[0], t2m
    )


@given(st.integers(1, 5), st.data())
def test_i_campi_densi_hanno_i_valori_solo_nelle_celle(istanti, dati):
    posti = dati.draw(st.sets(st.tuples(st.integers(0, 7), st.integers(0, 9)), min_size=1))
    righe, colonne = (np.array(x) for x in zip(*sorted(posti), strict=True))
    valori = np.arange(istanti * len(righe), dtype=np.float32).reshape(istanti, len(righe))
    campi = si.campi_densi(valori, righe, colonne, (8, 10))
    np.testing.assert_array_equal(campi[:, righe, colonne], valori)
    assert np.isnan(campi).sum() == istanti * (80 - len(righe))
