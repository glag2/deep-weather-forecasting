"""IMERG nella finestra operativa: valori agli istanti, NaN dove non ancora pubblicato."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import xarray as xr

from dwf.data.finestra_ifs import imerg_per_istanti


def test_imerg_agli_istanti_e_nan_oltre_lo_store(tmp_path) -> None:
    inizio = datetime(2026, 10, 14)
    tempi = [inizio + timedelta(hours=6 * passo) for passo in range(4)]
    valori = np.arange(4, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)
    valori[2] = np.nan
    store = tmp_path / "imerg.zarr"
    xr.Dataset(
        {"tp_imerg": (("time", "latitude", "longitude"), valori)},
        coords={"time": np.array(tempi, dtype="datetime64[ns]"),
                "latitude": [46.0, 45.75], "longitude": [12.0, 12.25, 12.5]},
    ).to_zarr(store, consolidated=True)
    richiesti = [tempi[1], tempi[2], tempi[3], tempi[3] + timedelta(hours=6)]
    letti = imerg_per_istanti(store, richiesti)
    assert letti.shape == (4, 2, 3)
    assert np.allclose(letti[0], 1.0) and np.allclose(letti[2], 3.0)
    assert np.isnan(letti[1]).all() and np.isnan(letti[3]).all()
