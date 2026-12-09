"""Scarica e sostituisce tp/sf ERA5 con finestre di 6 ore, un mese alla volta.

Il nuovo store parte da una copia con hardlink dello store ERA5 esistente: i dati diversi
restano condivisi sul disco, mentre i chunk tp/sf vengono riscritti. I GRIB temporanei
vengono cancellati dopo la verifica di lettura e scrittura.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import zarr

from dwf.config import Config
from dwf.data.download import DownloadTask, make_client, run_task
from dwf.data.ingest import read_accumulated, slot_positions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACCUMULATED_VARIABLES = ("total_precipitation", "snowfall")
SOURCE_STORE_NAME = "era5_slots_g_4slot.zarr"
TARGET_STORE_NAME = "era5_slots_g_6h.zarr"
RAW_SUBDIR = "raw_accum_6h"
MANIFEST_NAME = "accumulated_6h_manifest.json"


def month_range(start: date, end: date) -> list[tuple[int, int]]:
    return [
        (year, month)
        for year in range(start.year, end.year + 1)
        for month in range(1, 13)
        if (year, month) >= (start.year, start.month)
        and (year, month) <= (end.year, end.month)
    ]


def month_days(year: int, month: int, start: date, end: date) -> tuple[int, ...]:
    first = max(date(year, month, 1), start)
    last = min(date(year, month, calendar.monthrange(year, month)[1]), end)
    if first > last:
        return ()
    return tuple(range(first.day, last.day + 1))


def previous_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def build_config(base: Config, raw_subdir: str) -> Config:
    data = base.model_dump()
    data["time"].update(accum_window_hours=6, accum_alignment="precedente")
    data["variables"]["accumulated"] = list(ACCUMULATED_VARIABLES)
    data["paths"]["raw_subdir"] = raw_subdir
    data["paths"]["zarr_name"] = TARGET_STORE_NAME
    data["paths"]["models_subdir"] = "accumulated_6h"
    return Config.model_validate(data)


def clone_store_with_shared_chunks(source: Path, target: Path) -> None:
    """Completa la copia con hardlink: i file gia' presenti restano, i mancanti si aggiungono.

    Una copia interrotta lasciava cartelle vuote che zarr legge come NaN senza errori; per questo
    non basta che la destinazione esista.
    """
    if not source.exists():
        raise FileNotFoundError(f"Store sorgente assente: {source}")
    target.mkdir(parents=True, exist_ok=True)
    replaced = {"tp", "sf"}
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        metadati = path.name in {".zarray", ".zattrs"}
        if relative.parts and relative.parts[0] in replaced and not metadati:
            continue
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.parts and relative.parts[0] in replaced:
            shutil.copy2(path, destination)
        else:
            os.link(path, destination)


def task_for(
    config: Config, year: int, month: int, days: tuple[int, ...]
) -> DownloadTask:
    return DownloadTask(
        kind="accumulated",
        variables=ACCUMULATED_VARIABLES,
        hours=tuple(config.time.hourly_hours),
        year=year,
        month=month,
        target=config.raw_dir / f"accumulated_{year:04d}-{month:02d}.grib",
        days=days,
    )


def load_manifest(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict[str, dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def process_month(
    config: Config,
    client: object,
    target_store: Path,
    manifest: dict[str, dict[str, object]],
    year: int,
    month: int,
    start: date,
    end: date,
    keep_grib: bool,
) -> None:
    days = month_days(year, month, start, end)
    if not days:
        return
    previous_year, previous = previous_month(year, month)
    boundary_days = (calendar.monthrange(previous_year, previous)[1],)
    tasks = [
        task_for(config, previous_year, previous, boundary_days),
        task_for(config, year, month, days),
    ]
    started = time.perf_counter()
    for task in tasks:
        outcome = run_task(task, config, client)
        if outcome.status == "failed":
            raise RuntimeError(f"{task.label}: {outcome.message}")
        print(f"{task.label}: {outcome.status}, {outcome.size_bytes / 2**20:.1f} MiB", flush=True)

    positions, times = slot_positions(config, year, month)
    fields = read_accumulated(config, year, month, times, "precedente")
    for name in ACCUMULATED_VARIABLES:
        array = zarr.open_array(str(target_store / {"total_precipitation": "tp", "snowfall": "sf"}[name]), mode="r+")
        values = np.asarray(fields["tp" if name == "total_precipitation" else "sf"], dtype=np.float32)
        array[positions, :, :] = values
        assert np.isfinite(array[positions, :, :]).all(), f"NaN dopo scrittura: {name} {year}-{month:02d}"

    manifest[f"{year:04d}-{month:02d}"] = {
        "days": [int(day) for day in days],
        "slots": len(times),
        "max_tp": float(np.max(fields["tp"])),
        "max_sf": float(np.max(fields["sf"])),
        "seconds": time.perf_counter() - started,
    }
    save_manifest(config.tables_dir / MANIFEST_NAME, manifest)
    if not keep_grib:
        for task in tasks:
            for generated_file in task.target.parent.glob(f"{task.target.name}*"):
                if generated_file.is_file():
                    generated_file.unlink()
    print(f"{year:04d}-{month:02d}: verificato e scritto", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "h_feat_1_sole.yaml")
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-grib", action="store_true")
    args = parser.parse_args()

    base = Config.load(args.config, project_root=PROJECT_ROOT)
    start = args.start or base.time.start_date
    end = args.end or base.time.end_date
    config = build_config(base, RAW_SUBDIR)
    source = config.data_root / SOURCE_STORE_NAME
    target = config.data_root / TARGET_STORE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    months = month_range(start, end)
    print(f"mesi: {len(months)} | sorgente: {source} | destinazione: {target}")
    print(f"raw temporanei: {config.raw_dir} | griglia: {config.region.n_lat} x {config.region.n_lon}")
    if args.dry_run:
        for year, month in months[:3]:
            print(task_for(config, *previous_month(year, month), (calendar.monthrange(*previous_month(year, month))[1],)).label)
            print(task_for(config, year, month, month_days(year, month, start, end)).label)
        return

    clone_store_with_shared_chunks(source, target)
    manifest_path = config.tables_dir / MANIFEST_NAME
    manifest = load_manifest(manifest_path)
    client = make_client(args.env_file)
    for year, month in months:
        key = f"{year:04d}-{month:02d}"
        if key in manifest:
            print(f"{key}: gia' verificato", flush=True)
            continue
        process_month(config, client, target, manifest, year, month, start, end, args.keep_grib)


if __name__ == "__main__":
    main()
