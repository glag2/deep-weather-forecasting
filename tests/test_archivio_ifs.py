"""Test offline della mappatura IFS -> canali sul reticolo regionale H."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from dwf.data.archivio_ifs import (
    CAMPI_DIRETTI,
    CAMPI_NON_OSSEVAZIONALI,
    ConversioneIFSException,
    estrai_campi_gruppi,
)
from dwf.data.operational import GRAVITY_M_S2

LAT_GRIB = np.array([1.0, 0.0, -1.0])
LON_GRIB = np.array([359.0, 0.0, 1.0, 2.0])
LAT_H = np.array([1.0, 0.0])
LON_H = np.array([-1.0, 0.0])
VALID_TIME = np.datetime64("2025-11-21T00:00:00", "ns")
STEP_ZERO = np.timedelta64(0, "ns")


def _data(values: np.ndarray, **coords) -> xr.Dataset:
    return xr.Dataset(
        {"field": (("latitude", "longitude"), values)},
        coords={
            "latitude": LAT_GRIB,
            "longitude": LON_GRIB,
            "valid_time": VALID_TIME,
            "step": STEP_ZERO,
            **coords,
        },
    )


def _gruppi() -> list[xr.Dataset]:
    base = np.tile(np.array([10.0, 20.0, 30.0, 40.0]), (3, 1)).astype(np.float32)
    surface = xr.Dataset(
        {nome: (("latitude", "longitude"), base + numero)
         for numero, nome in enumerate(sorted(CAMPI_DIRETTI))},
        coords={
            "latitude": LAT_GRIB,
            "longitude": LON_GRIB,
            "valid_time": VALID_TIME,
            "step": STEP_ZERO,
        },
    )
    temperature = xr.Dataset(
        {"t": (("isobaricInhPa", "latitude", "longitude"), np.stack([base + 500, base + 850]))},
        coords={
            "isobaricInhPa": [500.0, 850.0],
            "latitude": LAT_GRIB,
            "longitude": LON_GRIB,
            "valid_time": VALID_TIME,
            "step": STEP_ZERO,
        },
    )
    humidity = xr.Dataset(
        {"q": (("latitude", "longitude"), base + 700)},
        coords={
            "isobaricInhPa": 700.0,
            "latitude": LAT_GRIB,
            "longitude": LON_GRIB,
            "valid_time": VALID_TIME,
            "step": STEP_ZERO,
        },
    )
    geopotential_height = xr.Dataset(
        {"gh": (("latitude", "longitude"), base + 5000)},
        coords={
            "isobaricInhPa": 500.0,
            "latitude": LAT_GRIB,
            "longitude": LON_GRIB,
            "valid_time": VALID_TIME,
            "step": STEP_ZERO,
        },
    )
    return [surface, temperature, humidity, geopotential_height]


def test_estrae_tutti_i_campi_ritaglia_e_riordina_longitudine() -> None:
    campi = estrai_campi_gruppi(_gruppi(), LAT_H, LON_H, VALID_TIME)
    assert set(campi) == set(CAMPI_DIRETTI) | {"t500", "t850", "q700", "z500"}
    assert all(campo.shape == (2, 2) for campo in campi.values())
    # Longitudine GRIB 359 gradi diventa -1; la successiva e' zero.
    assert campi["d2m"][0].tolist() == [10.0, 20.0]
    assert campi["t500"][0].tolist() == [510.0, 520.0]
    assert campi["t850"][0].tolist() == [860.0, 870.0]
    assert campi["q700"][0].tolist() == [710.0, 720.0]
    assert campi["z500"][0].tolist() == pytest.approx(
        [(5010.0 * GRAVITY_M_S2), (5020.0 * GRAVITY_M_S2)]
    )
    assert not (set(campi) & set(CAMPI_NON_OSSEVAZIONALI))


def test_rifiuta_valid_time_e_step_errati() -> None:
    gruppi = _gruppi()
    gruppi[0] = gruppi[0].assign_coords(valid_time=np.datetime64("2025-11-21T06:00:00"))
    with pytest.raises(ConversioneIFSException, match="valid_time"):
        estrai_campi_gruppi(gruppi, LAT_H, LON_H, VALID_TIME)
    gruppi = _gruppi()
    gruppi[0] = gruppi[0].assign_coords(step=np.timedelta64(6, "h"))
    with pytest.raises(ConversioneIFSException, match="step 0"):
        estrai_campi_gruppi(gruppi, LAT_H, LON_H, VALID_TIME)


def test_rifiuta_griglia_non_allineata() -> None:
    gruppi = _gruppi()
    gruppi[0] = gruppi[0].assign_coords(longitude=[359.1, 0.1, 1.1, 2.1])
    with pytest.raises(ConversioneIFSException, match="Griglie non allineate"):
        estrai_campi_gruppi(gruppi, LAT_H, LON_H, VALID_TIME)


def test_rifiuta_livello_sbagliato_invece_di_usare_dati_plausibili() -> None:
    gruppi = _gruppi()
    gruppi[2] = gruppi[2].assign_coords(isobaricInhPa=850.0)
    with pytest.raises(ConversioneIFSException, match="q700"):
        estrai_campi_gruppi(gruppi, LAT_H, LON_H, VALID_TIME)
