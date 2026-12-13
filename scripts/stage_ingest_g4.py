"""Ingerisce ERA5 a quattro slot con staging mensile dei GRIB sorgente."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import polars as pl

from dwf.config import Config
from dwf.data.ingest import IngestError, ingest_month, initialize_store
from dwf.slots import parse_month as parse_slot_month
from dwf.tables import SLOT_STATS, cast_to_schema

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "datasets"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "g_4slot_ingest.yaml"


class StageError(RuntimeError):
    """Il mese non puo essere preparato in modo coerente."""


def parse_month(value: str) -> tuple[int, int]:
    try:
        return parse_slot_month(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def month_range(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = start
    while (year, month) <= end:
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def month_name(kind: str, year: int, month: int) -> str:
    return f"{kind}_{year:04d}-{month:02d}.grib"


def source_paths(year: int, month: int) -> dict[str, list[Path]]:
    primary = DATA_ROOT / "raw"
    midnight = DATA_ROOT / "raw_g_00z"
    supplement = DATA_ROOT / "raw_sp_tcwv"
    return {
        "instantaneous": [
            midnight / month_name("instantaneous", year, month),
            primary / month_name("instantaneous", year, month),
            supplement / month_name("instantaneous", year, month),
        ],
        "accumulated": [
            midnight / month_name("accumulated", year, month),
            primary / month_name("accumulated", year, month),
        ],
        "pressure500": [
            midnight / month_name("pressure500", year, month),
            primary / month_name("pressure500", year, month),
        ],
        "pressure700": [
            midnight / month_name("pressure700", year, month),
            primary / month_name("pressure700", year, month),
        ],
        "pressure850": [
            midnight / month_name("pressure850", year, month),
            primary / month_name("pressure850", year, month),
        ],
    }


def validate_sources(year: int, month: int) -> dict[str, list[Path]]:
    sources = source_paths(year, month)
    missing = [str(path) for paths in sources.values() for path in paths if not path.is_file()]
    if missing:
        raise StageError(f"{year:04d}-{month:02d}: GRIB mancanti: {missing}")
    return sources


def stage_month(stage_dir: Path, year: int, month: int) -> list[Path]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for kind, sources in validate_sources(year, month).items():
        target = stage_dir / month_name(kind, year, month)
        temporary = target.with_suffix(".grib.part")
        try:
            with temporary.open("wb") as output:
                for source in sources:
                    with source.open("rb") as input_stream:
                        shutil.copyfileobj(input_stream, output, length=1024 * 1024)
            temporary.replace(target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        staged.append(target)
    return staged


def cleanup_stage(paths: list[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def write_move_list(path: Path, months: list[tuple[int, int]]) -> None:
    lines: list[str] = []
    for year, month in months:
        for paths in source_paths(year, month).values():
            lines.extend(str(source) for source in paths)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_batch_record(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--start", default="2017-01")
    parser.add_argument("--end", default="2026-08")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-stage", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = parse_month(args.start)
    end = parse_month(args.end)
    months = month_range(start, end)
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    expected = set(config.time.months())
    invalid = [month for month in months if month not in expected]
    if invalid:
        raise SystemExit(f"Mesi fuori dal periodo configurato: {invalid}")

    print(f"Config: {args.config}")
    print(f"Mesi: {args.start} .. {args.end} ({len(months)})")
    for year, month in months:
        validate_sources(year, month)
    print("Preflight GRIB: OK")
    if args.dry_run:
        return

    stage_dir = config.raw_dir
    store = initialize_store(config)
    print(f"Store: {store}")
    batch_stats: list[pl.DataFrame] = []
    batch_manifest = config.tables_dir / "ingest_batches.jsonl"
    batch_manifest.parent.mkdir(parents=True, exist_ok=True)

    for index, (year, month) in enumerate(months, start=1):
        staged = stage_month(stage_dir, year, month)
        try:
            result = ingest_month(config, year, month)
        except IngestError as error:
            raise SystemExit(
                f"[{index}/{len(months)}] {year:04d}-{month:02d} FALLITO: {error}"
            ) from None
        finally:
            if not args.keep_stage:
                cleanup_stage(staged)
        batch_stats.append(result.stats)
        append_batch_record(
            batch_manifest,
            {
                "month": f"{year:04d}-{month:02d}",
                "n_slots": result.n_slots,
                "variables": result.variables,
            },
        )
        print(f"[{index}/{len(months)}] {year:04d}-{month:02d}: {result.n_slots} slot")

    stats_dir = config.tables_dir / "slot_stats_parts"
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_path = stats_dir / f"slot_stats_{args.start}_{args.end}.parquet"
    cast_to_schema(pl.concat(batch_stats), SLOT_STATS).write_parquet(stats_path)
    print(f"Controlli qualita della tranche: {stats_path}")
    move_list = config.tables_dir / f"move_raw_after_{args.start}_{args.end}.txt"
    write_move_list(move_list, months)
    print(f"GRIB trasferibili dopo verifica: {move_list}")
    print("Catalogo e fold finali saranno costruiti dopo l'ultima tranche.")


if __name__ == "__main__":
    main()
