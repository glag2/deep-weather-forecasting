"""Lo store delle analisi IFS si allunga nel tempo senza perdere gli attributi globali."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from scripts.converti_archivio_ifs import inizializza_store


def _config() -> SimpleNamespace:
    latitudini = np.array([46.0, 45.75], dtype=np.float32)
    longitudini = np.array([12.0, 12.25, 12.5], dtype=np.float32)
    return SimpleNamespace(
        region=SimpleNamespace(latitudes=latitudini, longitudes=longitudini, n_lat=2, n_lon=3)
    )


def _slot(quanti: int) -> list[datetime]:
    return [datetime(2026, 12, 1) + timedelta(hours=6 * passo) for passo in range(quanti)]


def test_l_allungamento_conserva_gli_attributi_dello_store(tmp_path: Path) -> None:
    store = tmp_path / "ifs.zarr"
    campi = ("t2m", "msl")
    assert inizializza_store(store, _config(), _slot(4), overwrite=False, campi=campi) == _slot(4)
    with xr.open_zarr(store, consolidated=True) as letto:
        creati = dict(letto.attrs)
    assert creati["unavailable_observation_inputs"] == "tp,sf"
    # Con `append_dim` gli attributi globali diventerebbero quelli, vuoti, degli slot aggiunti.
    assert inizializza_store(store, _config(), _slot(8), overwrite=False, campi=campi) == _slot(8)
    for consolidato in (True, False):
        with xr.open_zarr(store, consolidated=consolidato) as letto:
            assert letto["slot"].values.tolist() == list(range(8))
            assert dict(letto.attrs) == creati
