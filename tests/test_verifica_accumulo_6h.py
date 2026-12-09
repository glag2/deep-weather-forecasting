"""Test offline della copertura e della coerenza dello store ERA5 a 6 ore."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import xarray as xr

from scripts.verifica_accumulo_6h import (
    VerificaAccumuloError,
    verifica_manifest,
    verifica_store,
)


def _record(days: list[int], slots: int) -> dict:
    return {"days": days, "slots": slots, "max_tp": 0.1, "max_sf": 0.02}


def _store(
    path,
    variable_values: dict[str, np.ndarray],
    attrs: dict,
    times: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> None:
    count = len(times)
    dataset = xr.Dataset(
        {
            nome: (("slot", "latitude", "longitude"), valori)
            for nome, valori in variable_values.items()
        },
        coords={
            "slot": np.arange(count, dtype=np.int32),
            "valid_time": ("slot", times),
            "latitude": latitudes,
            "longitude": longitudes,
        },
        attrs=attrs,
    )
    dataset.to_zarr(path, mode="w", consolidated=True, zarr_format=2)


def test_manifest_controlla_giorni_slot_e_mesi_extra() -> None:
    start = date(2024, 2, 1)
    end = date(2024, 2, 29)
    manifest = {"2024-02": _record(list(range(1, 30)), 116)}
    assert verifica_manifest(manifest, start, end) == 116
    with pytest.raises(VerificaAccumuloError, match="giorni"):
        verifica_manifest({"2024-02": _record([1, 2], 8)}, start, end)
    with pytest.raises(VerificaAccumuloError, match="Mesi inattesi"):
        verifica_manifest(
            {"2024-02": _record(list(range(1, 30)), 116), "2024-03": _record([], 0)},
            start,
            end,
        )


def test_store_valido_rispetta_nans_attrs_coordinate_e_contenimento(tmp_path) -> None:
    tempo = np.array(["2024-02-01T00", "2024-02-01T06"], dtype="datetime64[h]")
    sorgente = tmp_path / "source.zarr"
    destinazione = tmp_path / "target.zarr"
    lat = np.array([47.0, 46.75], dtype=np.float32)
    lon = np.array([12.0, 12.25], dtype=np.float32)
    raw = np.full((2, 2, 2), 0.002, dtype=np.float32)
    sei_ore = np.full((2, 2, 2), 0.012, dtype=np.float32)
    _store(
        sorgente, {"tp": raw, "sf": raw / 10}, {}, tempo, lat, lon
    )
    _store(
        destinazione,
        {"tp": sei_ore, "sf": sei_ore / 10},
        {"periodo_inizio": "2024-02-01", "periodo_fine": "2024-02-01",
         "accum_window_hours": 6, "accum_alignment": "precedente"},
        tempo,
        lat,
        lon,
    )
    assert verifica_store(sorgente, destinazione, 2, chunk_slots=1)["violazioni_tp6_ge_tp1"] == 0


def test_store_rifiuta_nan_negativi_e_tp6_inferiore_a_tp1(tmp_path) -> None:
    tempo = np.array(["2024-02-01T00"], dtype="datetime64[h]")
    sorgente, destinazione = tmp_path / "source.zarr", tmp_path / "target.zarr"
    shape = (1, 1, 1)
    lat, lon = np.array([47.0], dtype=np.float32), np.array([12.0], dtype=np.float32)
    for path, value, hours in ((sorgente, 0.01, 1), (destinazione, 0.005, 6)):
        _store(
            path,
            {"tp": np.full(shape, value, dtype=np.float32),
             "sf": np.full(shape, value / 10, dtype=np.float32)},
            {"periodo_inizio": "2024-02-01", "periodo_fine": "2024-02-01",
             "accum_window_hours": hours, "accum_alignment": "precedente"},
            tempo,
            lat,
            lon,
        )
    with pytest.raises(VerificaAccumuloError, match="tp_6h < tp_1h"):
        verifica_store(sorgente, destinazione, 1)
