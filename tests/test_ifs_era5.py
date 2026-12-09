"""Test offline delle metriche ERA5-IFS e dell'allineamento degli slot comuni."""

from __future__ import annotations

import numpy as np

from dwf.data.ifs_era5 import AccumulatoreDifferenze
from scripts.confronta_ingressi_ifs_era5 import indici_comuni


def test_statistiche_di_bias_mae_rmse_e_dispersione() -> None:
    era5 = np.array([[1.0, 2.0], [3.0, np.nan]])
    ifs = np.array([[2.0, 1.0], [5.0, 10.0]])
    mask = np.array([[True, True], [True, True]])
    accumulator = AccumulatoreDifferenze()
    accumulator.update(era5, ifs, mask)
    metrics = accumulator.metrics()
    assert metrics["n"] == 3
    assert metrics["mean_era5"] == 2.0
    assert metrics["mean_ifs"] == 8.0 / 3.0
    assert metrics["bias_ifs_minus_era5"] == 2.0 / 3.0
    assert metrics["mae"] == 4.0 / 3.0
    assert metrics["rmse"] == np.sqrt(2.0)


def test_allineamento_comune_rispetta_valid_time_e_manifest() -> None:
    era5 = np.array(["2025-11-21T00", "2025-11-21T06", "2025-11-21T12"], dtype="datetime64[h]")
    ifs = np.array(["2025-11-21T00", "2025-11-21T06", "2025-11-21T12"], dtype="datetime64[h]")
    records = {
        0: {"source_stream": "oper"},
        2: {"source_stream": "oper"},
    }
    assert indici_comuni(era5, ifs, records) == [
        (0, 0, records[0]),
        (2, 2, records[2]),
    ]
