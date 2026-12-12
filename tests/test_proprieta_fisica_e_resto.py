"""Proprieta' di fisica, sole, pesi spaziali, interpolazione al punto, neve a 24 h e salvataggio
dei pesi (Hypothesis)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dwf import neve24, persistence, punto, solar, thermo, weighting

TEMPERATURE = arrays(
    np.float32, st.integers(1, 20), elements=st.floats(-60, 50, allow_nan=False, width=32)
)


@given(TEMPERATURE, st.data())
def test_l_umidita_relativa_sta_in_0_1_e_vale_1_con_aria_satura(t, dati):
    deficit = dati.draw(arrays(np.float32, t.shape, elements=st.floats(0, 40, width=32)))
    ur = thermo.relative_humidity(t, t - deficit)
    assert ((ur >= 0) & (ur <= 1)).all()
    np.testing.assert_allclose(thermo.relative_humidity(t, t), 1.0, rtol=1e-6)


@given(st.floats(-60, 49), st.floats(0.01, 10))
def test_la_tensione_di_vapore_cresce_con_la_temperatura(t, salto):
    piu_fredda, piu_calda = thermo.saturation_vapour_pressure(np.array([t, t + salto]))
    assert 0 < piu_fredda < piu_calda


@given(TEMPERATURE, st.floats(50_000, 105_000))
def test_umidita_specifica_e_rapporto_di_mescolanza_sono_fisici(rugiada, pressione):
    q = thermo.specific_humidity(rugiada, np.full(rugiada.shape, pressione, np.float32))
    w = thermo.mixing_ratio(rugiada, np.full(rugiada.shape, pressione, np.float32))
    assert ((q > 0) & (q < 1)).all()
    assert (w >= q * (1 - 1e-6)).all()


@given(st.floats(95_000, 105_000), st.floats(-500, 40_000), st.floats(-40, 40))
def test_la_pressione_al_suolo_non_supera_quella_al_mare(msl, geopotenziale, t):
    suolo = thermo.surface_pressure_from_msl(
        np.array([msl]), np.array([geopotenziale]), np.array([t])
    )[0]
    assert 0 < suolo <= np.float32(msl) * (1 + 1e-6)
    if geopotenziale <= 0:
        assert np.isclose(suolo, msl, rtol=1e-6)


LATITUDINI = arrays(np.float64, st.integers(1, 12), elements=st.floats(-89.9, 89.9))
ISTANTI = st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2040, 1, 1)).map(
    lambda t: t.replace(tzinfo=UTC)
)


@given(LATITUDINI, arrays(np.float64, st.integers(1, 12), elements=st.floats(-180, 180)), ISTANTI)
def test_coseno_zenitale_e_insolazione_restano_fisici(lat, lon, istante):
    coseno = solar.cos_solar_zenith(lat, lon, istante)
    assert coseno.shape == (lat.size, lon.size)
    assert ((coseno >= 0) & (coseno <= 1)).all()
    toa = solar.toa_insolation(lat, lon, istante)
    assert (toa >= 0).all() and (toa <= solar.SOLAR_CONSTANT * 1.035).all()


@given(LATITUDINI, st.integers(1, 366))
def test_le_ore_di_luce_di_latitudini_opposte_sommano_a_24(lat, giorno):
    nord = solar.day_length_hours(lat, giorno)
    sud = solar.day_length_hours(-lat, giorno)
    assert ((nord >= 0) & (nord <= 24)).all()
    np.testing.assert_allclose(nord + sud, 24.0, atol=1e-4)


@given(st.integers(1, 366))
def test_la_declinazione_resta_entro_i_tropici(giorno):
    assert abs(np.rad2deg(solar.solar_declination(giorno))) <= 23.5


GRIGLIA_LAT = st.integers(2, 20).map(lambda n: 44.0 + 0.25 * np.arange(n))
GRIGLIA_LON = st.integers(2, 20).map(lambda n: 9.0 + 0.25 * np.arange(n))


@given(GRIGLIA_LAT, GRIGLIA_LON, st.booleans(), st.floats(0, 2), st.floats(0.2, 5))
def test_il_peso_spaziale_e_positivo_con_media_uno(lat, lon, area, guadagno, raggio):
    peso = weighting.spatial_weight(
        lat, lon, use_area=area, focus_gain=guadagno, focus_radius_deg=raggio
    )
    assert peso.shape == (lat.size, lon.size)
    assert (peso > 0).all()
    assert np.isclose(peso.mean(), 1.0, rtol=1e-5)


@given(GRIGLIA_LAT, GRIGLIA_LON, st.booleans(), st.data())
def test_l_interpolazione_al_punto_riproduce_un_campo_lineare(lat, lon, decrescenti, dati):
    if decrescenti:
        lat = lat[::-1]
    plat = dati.draw(st.floats(float(lat.min()), float(lat.max())))
    plon = dati.draw(st.floats(float(lon.min()), float(lon.max())))
    _righe, _colonne, pesi = punto.pesi_bilineari(lat, lon, plat, plon)
    assert np.isclose(pesi.sum(), 1.0) and (pesi >= -1e-12).all()
    campo = 3.0 + 2.0 * lat[:, None] - 0.5 * lon[None, :]
    valore = punto.interpola_al_punto(campo, lat, lon, plat, plon)
    assert np.isclose(valore, 3.0 + 2.0 * plat - 0.5 * plon, atol=1e-9)
    with pytest.raises(ValueError):
        punto.pesi_bilineari(lat, lon, float(lat.max()) + 0.01, plon)


@given(
    arrays(np.float64, st.tuples(st.integers(4, 40), st.integers(1, 3)), elements=st.floats(0, 50))
)
def test_le_somme_a_24_ore_conservano_i_giorni_interi(serie):
    giorni = neve24.somme_24h(serie)
    interi = serie.shape[0] // 4 * 4
    assert giorni.shape == (serie.shape[0] // 4, serie.shape[1])
    np.testing.assert_allclose(
        giorni.sum(axis=0), serie[:interi].sum(axis=0), rtol=1e-12, atol=1e-9
    )


PESI = st.dictionaries(
    st.from_regex(r"[a-z][a-z0-9_.]{0,15}", fullmatch=True),
    st.one_of(
        arrays(np.float32, st.tuples(st.integers(0, 4), st.integers(1, 4))),
        arrays(np.int64, st.integers(0, 6)),
        arrays(np.bool_, st.integers(1, 6)),
        arrays(np.complex64, st.integers(1, 4)),
    ),
    min_size=1,
    max_size=5,
)


@settings(max_examples=40, deadline=None)
@given(PESI)
def test_i_pesi_salvati_si_rileggono_identici(tmp_path_factory, pesi):
    cartella = tmp_path_factory.mktemp("pesi")
    persistence.save_weights(cartella, pesi)
    letti = persistence.load_weights(cartella)
    assert set(letti) == set(pesi)
    for nome, valori in pesi.items():
        assert letti[nome].dtype == valori.dtype
        np.testing.assert_array_equal(letti[nome], valori)


@settings(max_examples=20, deadline=None)
@given(PESI, st.data())
def test_un_file_dei_pesi_alterato_non_si_carica(tmp_path_factory, pesi, dati):
    cartella = tmp_path_factory.mktemp("pesi")
    persistence.save_weights(cartella, pesi)
    file = cartella / persistence.WEIGHTS_NAME
    contenuto = bytearray(file.read_bytes())
    posizione = dati.draw(st.integers(0, len(contenuto) - 1))
    contenuto[posizione] ^= 0xFF
    file.write_bytes(bytes(contenuto))
    with pytest.raises(Exception):  # noqa: B017 - qualunque rifiuto va bene, purche' non carichi
        persistence.load_weights(cartella)


def test_i_pesi_di_tipo_object_si_rifiutano(tmp_path):
    with pytest.raises(Exception):  # noqa: B017
        persistence.save_weights(tmp_path, {"x": np.array([object()], dtype=object)})
