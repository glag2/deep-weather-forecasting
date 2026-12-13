"""Costruisce catalogo, fold e statistiche finali dello store ERA5 a quattro slot.

Le statistiche sono ricalcolate leggendo lo Zarr, non i log di ingestione: lo store e'
l'unica fonte autorevole di cosa e' stato davvero scritto.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from dwf.config import Config
from dwf.data.ingest import (
    build_catalogue,
    build_folds_table,
    write_catalogue,
    write_folds_table,
    write_variables_table,
)
from dwf.tables import SLOT_STATS, cast_to_schema, write_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "g_4slot_ingest.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--block-slots", type=int, default=32)
    parser.add_argument("--stats-only", action="store_true")
    return parser.parse_args()


def slot_statistics(dataset: xr.Dataset, block_slots: int) -> pl.DataFrame:
    """Statistiche per slot e variabile, con una sola lettura dello store."""
    names = sorted(dataset.data_vars)
    n_slots = dataset.sizes["slot"]
    started = time.perf_counter()
    blocks: list[pl.DataFrame] = []

    for start in range(0, n_slots, block_slots):
        stop = min(start + block_slots, n_slots)
        indices = np.arange(start, stop, dtype=np.int32)
        rows: dict[str, list] = {
            "slot_index": [],
            "variable": [],
            "n_nan": [],
            "n_valid": [],
            "minimum": [],
            "maximum": [],
            "mean": [],
        }
        for name in names:
            values = dataset[name].isel(slot=slice(start, stop)).values
            finite = np.isfinite(values)
            n_valid = finite.sum(axis=(1, 2)).astype(np.int64)
            n_cells = values.shape[1] * values.shape[2]
            masked = np.where(finite, values, np.nan)
            # Gli slot non ancora ingeriti sono interamente NaN: l'avviso e' atteso.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                minimum = np.nanmin(masked, axis=(1, 2))
                maximum = np.nanmax(masked, axis=(1, 2))
            total = np.where(finite, values, 0.0).sum(axis=(1, 2), dtype=np.float64)
            mean = np.where(n_valid > 0, total / np.maximum(n_valid, 1), np.nan)
            rows["slot_index"].extend(indices.tolist())
            rows["variable"].extend([name] * len(indices))
            rows["n_nan"].extend((n_cells - n_valid).tolist())
            rows["n_valid"].extend(n_valid.tolist())
            rows["minimum"].extend(np.asarray(minimum, dtype=np.float64).tolist())
            rows["maximum"].extend(np.asarray(maximum, dtype=np.float64).tolist())
            rows["mean"].extend(mean.tolist())
        blocks.append(pl.DataFrame(rows))
        if (start // block_slots) % 40 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"  statistiche {stop}/{n_slots} ({stop / n_slots:.0%}) - {elapsed:.0f} s",
                flush=True,
            )

    frame = pl.concat(blocks).sort("slot_index", "variable")
    return cast_to_schema(frame, SLOT_STATS)


def ingested_months(config: Config, stats: pl.DataFrame) -> set[tuple[int, int]]:
    """Mesi con almeno uno slot scritto, letti dallo store e non dai log."""
    scritti = set(stats.filter(pl.col("n_valid") > 0).get_column("slot_index").unique().to_list())
    tempi = config.time.slot_times()
    return {(tempi[indice].year, tempi[indice].month) for indice in scritti}


def main() -> None:
    args = parse_args()
    if args.block_slots < 1:
        raise SystemExit("--block-slots deve essere positivo.")
    # I riepiloghi finiscono in log reindirizzati con codifica non UTF-8.
    pl.Config.set_ascii_tables(True)
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    if not config.zarr_path.exists():
        raise SystemExit(f"Store assente: {config.zarr_path}")

    print(f"Store: {config.zarr_path}", flush=True)
    dataset = xr.open_zarr(config.zarr_path, consolidated=True)
    print(f"Slot: {dataset.sizes['slot']} | variabili: {len(dataset.data_vars)}", flush=True)

    stats = slot_statistics(dataset, args.block_slots)
    print(f"Controlli qualita: {write_table(stats, SLOT_STATS, config.tables_dir)}", flush=True)

    mesi = ingested_months(config, stats)
    attesi = set(config.time.months())
    mancanti = sorted(attesi - mesi)
    print(f"Mesi scritti: {len(mesi)} su {len(attesi)}", flush=True)
    if mancanti:
        etichette = ", ".join(f"{anno}-{mese:02d}" for anno, mese in mancanti[:12])
        coda = " ..." if len(mancanti) > 12 else ""
        print(f"Mesi mancanti ({len(mancanti)}): {etichette}{coda}", flush=True)
    if args.stats_only:
        return

    catalogo = build_catalogue(config, mesi, stats)
    print(f"Catalogo: {write_catalogue(config, catalogo)}", flush=True)

    utilizzabili = catalogo.get_column("usable").to_numpy()
    folds = build_folds_table(config, utilizzabili)
    print(f"Fold: {write_folds_table(config, folds)}", flush=True)
    print(f"Variabili: {write_variables_table(config)}", flush=True)

    print(f"\nSlot utilizzabili: {int(utilizzabili.sum())} su {len(utilizzabili)}", flush=True)
    riepilogo = (
        folds.filter(pl.col("is_sample_start"))
        .group_by("fold", "split")
        .len()
        .sort("fold", "split")
    )
    print("\nCampioni ammessi per fold:", flush=True)
    print(riepilogo, flush=True)


if __name__ == "__main__":
    main()
