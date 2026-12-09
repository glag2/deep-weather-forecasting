"""Confronta analisi IFS ed ERA5 agli stessi istanti e sulla stessa griglia H.

Confronto di distribuzione, non verifica contro osservazioni indipendenti: ERA5 e IFS sono
fonti di analisi diverse. `tp`/`sf` sono esclusi perche' nello store IFS di step 0 sono
correttamente NaN e la decisione e' di usare solo precipitazione osservata in real-time.

Uso:
    python scripts/confronta_ingressi_ifs_era5.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from dwf.config import Config
from dwf.data.ifs_era5 import AccumulatoreDifferenze
from dwf.data.topography import quota_in_metri
from dwf.valutazione_quota import gruppi_di_valutazione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ERA5_STORE = PROJECT_ROOT / "datasets" / "era5_slots_g_4slot.zarr"
IFS_STORE = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper.zarr"
IFS_MANIFEST = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper_manifest.json"
OUTPUT = PROJECT_ROOT / "datasets" / "tables_ifs_era5" / "confronto_ifs_era5.csv"
VARIABLES = (
    "d2m", "msl", "q700", "sd", "sp", "t2m", "t500", "t850", "tcc", "tcwv",
    "u10", "v10", "z500",
)
CHUNK_SLOTS = 8


def record_di_conversione(path: Path) -> dict[int, dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(record["slot_index"]): record
        for record in records.values()
    }


def indici_comuni(
    tempi_era5: np.ndarray,
    tempi_ifs: np.ndarray,
    records: dict[int, dict[str, Any]],
) -> list[tuple[int, int, dict[str, Any]]]:
    lookup = {int(tempo.astype("datetime64[ns]").astype(np.int64)): i
              for i, tempo in enumerate(tempi_era5)}
    comuni = []
    for indice_ifs, tempo in enumerate(tempi_ifs):
        record = records.get(indice_ifs)
        if record is None:
            continue
        chiave = int(tempo.astype("datetime64[ns]").astype(np.int64))
        if chiave in lookup:
            comuni.append((indice_ifs, lookup[chiave], record))
    return comuni


def accumula_confronto(
    era5: xr.Dataset,
    ifs: xr.Dataset,
    comuni: list[tuple[int, int, dict[str, Any]]],
    gruppi,
    *,
    chunk_slots: int = CHUNK_SLOTS,
) -> list[dict[str, Any]]:
    """Accumula statistiche per mese/stream, regione/fascia e variabile."""
    masks = {
        nome: mask.astype(bool)
        for nome, mask in zip(gruppi.nomi, gruppi.maschere, strict=True)
    }
    tempi_ifs = ifs.valid_time.values
    accumuli: dict[tuple[str, str, str, str], AccumulatoreDifferenze] = defaultdict(
        AccumulatoreDifferenze
    )
    for start in range(0, len(comuni), chunk_slots):
        block = comuni[start : start + chunk_slots]
        pos_ifs = [row[0] for row in block]
        pos_era = [row[1] for row in block]
        fields_ifs = {
            name: np.asarray(ifs[name].isel(slot=pos_ifs).values, dtype=np.float32)
            for name in VARIABLES
        }
        fields_era = {
            name: np.asarray(era5[name].isel(slot=pos_era).values, dtype=np.float32)
            for name in VARIABLES
        }
        for local, (idx_ifs, _, provenance) in enumerate(block):
            tempo = np.datetime_as_string(tempi_ifs[idx_ifs], unit="D")
            month = tempo[:7]
            stream = str(provenance.get("source_stream", "unknown"))
            for variable in VARIABLES:
                a = fields_era[variable][local]
                b = fields_ifs[variable][local]
                for region_band, mask in masks.items():
                    for period in ("all", month):
                        for source_stream in ("all", stream):
                            key = (period, source_stream, region_band, variable)
                            accumuli[key].update(a, b, mask)
    rows = []
    for (period, stream, group, variable), accumulator in sorted(accumuli.items()):
        rows.append({
            "period": period,
            "source_stream": stream,
            "region_band": group,
            "variable": variable,
            **accumulator.metrics(),
        })
    return rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--era5-store", type=Path, default=ERA5_STORE)
    parser.add_argument("--ifs-store", type=Path, default=IFS_STORE)
    parser.add_argument("--ifs-manifest", type=Path, default=IFS_MANIFEST)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs" / "h_feat_1_sole.yaml",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-slots", type=int, default=None)
    args = parser.parse_args()

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    era5 = xr.open_zarr(args.era5_store, consolidated=True, chunks=None)
    ifs = xr.open_zarr(args.ifs_store, consolidated=True, chunks=None)
    static = xr.open_zarr(config.static_path, consolidated=True, chunks=None)
    try:
        groups = gruppi_di_valutazione(
            quota_in_metri(np.asarray(static["z"].values, dtype=np.float32)),
            np.asarray(static["lsm"].values, dtype=np.float32),
            np.asarray(era5.latitude.values, dtype=np.float32),
            np.asarray(era5.longitude.values, dtype=np.float32),
            center_lat=config.training.spatial_weighting.focus_lat,
            center_lon=config.training.spatial_weighting.focus_lon,
            radius_deg=config.training.spatial_weighting.focus_radius_deg,
        )
        records = record_di_conversione(args.ifs_manifest)
        comuni = indici_comuni(era5.valid_time.values, ifs.valid_time.values, records)
        if args.max_slots is not None:
            comuni = comuni[:args.max_slots]
        print(f"slot comuni e convertiti: {len(comuni)}; variabili: {len(VARIABLES)}")
        rows = accumula_confronto(era5, ifs, comuni, groups)
    finally:
        static.close()
        era5.close()
        ifs.close()

    if not rows:
        raise SystemExit("Nessuno slot comune fra ERA5 e lo store IFS convertito")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"scritte {len(rows)} righe in {args.output}")
    print("Confronto descrittivo di due analisi; non e' verifica contro osservazioni indipendenti.")


if __name__ == "__main__":
    main()
