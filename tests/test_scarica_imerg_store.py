"""Lo store IMERG si allunga nel tempo senza toccare gli slot gia' scritti."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from scripts.scarica_imerg import inizializza_store, scrivi_slot


def _config() -> SimpleNamespace:
    latitudini = np.array([46.0, 45.75], dtype=np.float32)
    longitudini = np.array([12.0, 12.25, 12.5], dtype=np.float32)
    return SimpleNamespace(
        region=SimpleNamespace(latitudes=latitudini, longitudes=longitudini, n_lat=2, n_lon=3)
    )


def _slot(quanti: int, inizio: datetime = datetime(2026, 10, 1)) -> list[datetime]:
    return [inizio + timedelta(hours=6 * passo) for passo in range(quanti)]


def test_l_asse_si_allunga_e_i_dati_restano(tmp_path) -> None:
    store = tmp_path / "imerg.zarr"
    inizializza_store(store, _config(), _slot(4), overwrite=False)
    scrivi_slot(store, 1, np.full((2, 3), 0.002, dtype=np.float32))
    inizializza_store(store, _config(), _slot(8), overwrite=False)
    with xr.open_zarr(store, consolidated=True) as letto:
        assert letto.sizes["time"] == 8
        valori = letto.tp_imerg.values
    assert np.allclose(valori[1], 0.002)
    assert np.isnan(valori[0]).all() and np.isnan(valori[4:]).all()


def test_un_asse_che_non_continua_quello_esistente_e_rifiutato(tmp_path) -> None:
    store = tmp_path / "imerg.zarr"
    inizializza_store(store, _config(), _slot(4), overwrite=False)
    with pytest.raises(SystemExit):
        inizializza_store(store, _config(), _slot(8, datetime(2026, 10, 2)), overwrite=False)
    with pytest.raises(SystemExit):
        inizializza_store(store, _config(), _slot(2), overwrite=False)


def test_l_allungamento_conserva_gli_attributi_dello_store(tmp_path) -> None:
    store = tmp_path / "imerg.zarr"
    inizializza_store(store, _config(), _slot(4), overwrite=False)
    with xr.open_zarr(store, consolidated=True) as letto:
        creati = dict(letto.attrs)
    assert (creati["units"], creati["accum_alignment"]) == ("m", "precedente")
    # Con `append_dim` gli attributi globali diventerebbero quelli, vuoti, degli slot aggiunti.
    inizializza_store(store, _config(), _slot(8), overwrite=False)
    for consolidato in (True, False):
        with xr.open_zarr(store, consolidated=consolidato) as letto:
            assert letto.sizes["time"] == 8
            assert dict(letto.attrs) == creati
