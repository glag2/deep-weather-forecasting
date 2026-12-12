"""Medie conservative dell'ERA5 globale a 2 gradi (todo A27)."""

from __future__ import annotations

import numpy as np

from scripts.scarica_era5_globale import (
    LATITUDINI,
    LONGITUDINI,
    maschera_riquadro,
    pesi_latitudine,
    pesi_longitudine,
    ricampiona,
)

LAT_WB2 = np.linspace(-90.0, 90.0, 121)
LON_WB2 = np.arange(240) * 1.5


def area_per_riga(centri: np.ndarray) -> np.ndarray:
    passo = abs(float(centri[1] - centri[0]))
    basso = np.clip(centri - passo / 2, -90.0, 90.0)
    alto = np.clip(centri + passo / 2, -90.0, 90.0)
    return np.sin(np.radians(alto)) - np.sin(np.radians(basso))


def test_le_righe_sommano_a_uno_e_una_costante_resta_costante() -> None:
    peso_lat = pesi_latitudine(LAT_WB2, LATITUDINI)
    peso_lon = pesi_longitudine(LON_WB2, LONGITUDINI)
    assert peso_lat.shape == (91, 121) and peso_lon.shape == (180, 240)
    assert np.allclose(peso_lat.sum(axis=1), 1.0) and np.allclose(peso_lon.sum(axis=1), 1.0)
    assert np.allclose(ricampiona(np.full((2, 121, 240), 7.5), peso_lat, peso_lon), 7.5)


def test_la_media_globale_pesata_per_area_si_conserva() -> None:
    campo = np.random.default_rng(0).normal(size=(1, 121, 240))
    ricampionato = ricampiona(
        campo, pesi_latitudine(LAT_WB2, LATITUDINI), pesi_longitudine(LON_WB2, LONGITUDINI)
    )
    sorgente = (campo[0] * area_per_riga(LAT_WB2)[:, None]).sum() / (
        area_per_riga(LAT_WB2).sum() * 240
    )
    destinazione = (ricampionato[0] * area_per_riga(LATITUDINI)[:, None]).sum() / (
        area_per_riga(LATITUDINI).sum() * 180
    )
    assert np.isclose(sorgente, destinazione, atol=1e-6)


def test_la_longitudine_e_periodica_attorno_a_180() -> None:
    sorgente = np.arange(0.0, 360.0, 1.0)
    peso = pesi_longitudine(sorgente, LONGITUDINI)
    # La cella centrata in -180 copre 179-181 gradi: mezzo 179, intero 180, mezzo 181.
    riga = peso[0]
    assert (
        np.isclose(riga[180], 0.5) and np.isclose(riga[179], 0.25) and np.isclose(riga[181], 0.25)
    )


def test_il_riquadro_di_h_copre_33_per_51_celle() -> None:
    dentro = maschera_riquadro()
    assert dentro.shape == (91, 180) and int(dentro.sum()) == 33 * 51


def test_l_asse_si_legge_dallo_store_base_finche_manca_quello_in_quota(tmp_path) -> None:
    import pytest

    from scripts.scarica_era5_globale import store_dell_asse

    quota = tmp_path / "era5_slots_g_6h_quota.zarr"
    base = tmp_path / "era5_slots_g_6h.zarr"
    with pytest.raises(SystemExit):
        store_dell_asse(quota, base)
    base.mkdir()
    assert store_dell_asse(quota, base) == base
    quota.mkdir()
    assert store_dell_asse(quota, base) == quota
