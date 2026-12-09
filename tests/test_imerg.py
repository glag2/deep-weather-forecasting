"""Test offline di `dwf.data.imerg`: ritaglio, media conservativa, lettura e accumulo."""

from __future__ import annotations

import io
from datetime import datetime

import h5py
import numpy as np
import pytest

from dwf.data.imerg import (
    ClienteEarthdata,
    ImergError,
    Ritaglio,
    accumulo_6h,
    leggi_mezzora,
    mezzore_dello_slot,
)

LAT_H = np.arange(75.0, 9.999, -0.25)
LON_H = np.arange(-40.0, 60.001, 0.25)


def test_ritaglio_copre_il_reticolo_di_h() -> None:
    ritaglio = Ritaglio.per_griglia(LAT_H, LON_H)
    assert (ritaglio.lon_inizio, ritaglio.lon_fine) == (1398, 2401)
    assert (ritaglio.lat_inizio, ritaglio.lat_fine) == (998, 1651)
    assert ritaglio.pesi_lat.shape == (261, 654)
    assert ritaglio.pesi_lon.shape == (401, 1004)
    np.testing.assert_allclose(ritaglio.pesi_lat.sum(axis=1), 1.0)
    np.testing.assert_allclose(ritaglio.pesi_lon.sum(axis=1), 1.0)
    assert "/Grid/precipitation[0:1:0][1398:1:2401][998:1:1651]" in ritaglio.vincolo


def test_media_conservativa_e_orientamento() -> None:
    ritaglio = Ritaglio.per_griglia(LAT_H, LON_H)
    lat_sorgente = -90.0 + 0.1 * (np.arange(ritaglio.lat_inizio, ritaglio.lat_fine + 1) + 0.5)
    campo = np.tile(lat_sorgente, (1004, 1))
    media = ritaglio.aggrega(campo)
    assert media.shape == (261, 401)
    np.testing.assert_allclose(media[:, 0], LAT_H, atol=1e-9)


def test_media_scarta_celle_poco_coperte() -> None:
    ritaglio = Ritaglio.per_griglia(LAT_H, LON_H)
    campo = np.ones((1004, 654))
    campo[:3, :] = np.nan
    media = ritaglio.aggrega(campo)
    assert np.isnan(media[:, 0]).all()
    assert np.isfinite(media[:, 1:]).all()
    with pytest.raises(ImergError):
        ritaglio.aggrega(np.ones((10, 10)))


def _mezzora_sintetica(ritaglio: Ritaglio, unita: bytes = b"mm/hr") -> bytes:
    n_lon = ritaglio.lon_fine - ritaglio.lon_inizio + 1
    n_lat = ritaglio.lat_fine - ritaglio.lat_inizio + 1
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        dati = np.full((1, n_lon, n_lat), 2.0, dtype=np.float32)
        dati[0, 0, 0] = -9999.9
        variabile = file.create_dataset("Grid/precipitation", data=dati)
        variabile.attrs["DimensionNames"] = np.bytes_(b"time,lon,lat")
        variabile.attrs["units"] = np.bytes_(unita)
        variabile.attrs["_FillValue"] = np.array([-9999.9], dtype=np.float32)
        file["Grid/lon"] = (
            -180.0 + 0.1 * (np.arange(ritaglio.lon_inizio, ritaglio.lon_fine + 1) + 0.5)
        ).astype(np.float32)
        file["Grid/lat"] = (
            -90.0 + 0.1 * (np.arange(ritaglio.lat_inizio, ritaglio.lat_fine + 1) + 0.5)
        ).astype(np.float32)
        secondi = int((datetime(2019, 2, 1) - datetime(1980, 1, 6)).total_seconds()) + 18
        file["Grid/time"] = np.array([secondi], dtype=np.int32)
    return buffer.getvalue()


def test_leggi_mezzora_converte_tempo_e_riempimento() -> None:
    ritaglio = Ritaglio.per_griglia(LAT_H, LON_H)
    istante, campo = leggi_mezzora(_mezzora_sintetica(ritaglio), ritaglio)
    assert istante == datetime(2019, 2, 1, 0, 0)
    assert np.isnan(campo[0, 0]) and campo[1, 1] == pytest.approx(2.0)
    with pytest.raises(ImergError, match="Unita"):
        leggi_mezzora(_mezzora_sintetica(ritaglio, b"mm/day"), ritaglio)


def test_slot_e_accumulo_in_metri() -> None:
    mezzore = mezzore_dello_slot(datetime(2019, 2, 1, 6))
    assert mezzore[0] == datetime(2019, 2, 1, 0, 0) and mezzore[-1] == datetime(2019, 2, 1, 5, 30)
    accumulo = accumulo_6h([np.full((2, 2), 2.0)] * 12)
    np.testing.assert_allclose(accumulo, 0.012)
    with pytest.raises(ImergError):
        accumulo_6h([np.zeros((2, 2))] * 11)


def test_cliente_rifiuta_host_non_ammessi() -> None:
    cliente = ClienteEarthdata("utente", "segreto")
    with pytest.raises(ImergError, match="host non ammesso"):
        cliente._segui("https://esempio.invalid/dati")
    with pytest.raises(ImergError, match="host non ammesso"):
        cliente._segui("http://opendap.earthdata.nasa.gov/dati")
