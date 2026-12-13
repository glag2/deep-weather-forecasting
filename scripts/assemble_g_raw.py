"""Assembla i GRIB storici a 15 campi per la run G senza modificare le sorgenti."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

from dwf.config import Config
from dwf.slots import parse_month

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def month_argument(value: str) -> tuple[int, int]:
    try:
        return parse_month(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def month_label(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def source_files(primary_raw: Path, year: int, month: int) -> list[Path]:
    suffix = f"_{month_label(year, month)}.grib"
    return sorted(
        path for path in primary_raw.glob(f"*{suffix}") if path.name != f"instantaneous{suffix}"
    )


def validate_sources(
    primary_raw: Path,
    additional_raw: Path,
    months: list[tuple[int, int]],
) -> list[str]:
    missing: list[str] = []
    static = primary_raw / "static.grib"
    if not static.exists() or static.stat().st_size == 0:
        missing.append(str(static))
    for year, month in months:
        label = month_label(year, month)
        for directory, filename in (
            (primary_raw, f"instantaneous_{label}.grib"),
            (additional_raw, f"instantaneous_{label}.grib"),
        ):
            path = directory / filename
            if not path.exists() or path.stat().st_size == 0:
                missing.append(str(path))
        if not source_files(primary_raw, year, month):
            missing.append(f"{primary_raw}/<famiglie non istantanee>_{label}.grib")
    return missing


def copy_stream(source: Path, destination) -> None:
    with source.open("rb") as handle:
        shutil.copyfileobj(handle, destination, length=1024 * 1024)


def assemble_month(
    primary_raw: Path,
    additional_raw: Path,
    output_raw: Path,
    year: int,
    month: int,
    *,
    overwrite: bool,
) -> list[Path]:
    label = month_label(year, month)
    output_raw.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    instantaneous = output_raw / f"instantaneous_{label}.grib"
    if instantaneous.exists() and not overwrite:
        raise FileExistsError(f"Destinazione gia presente: {instantaneous}")
    with instantaneous.open("wb") as target:
        copy_stream(primary_raw / instantaneous.name, target)
        copy_stream(additional_raw / instantaneous.name, target)
    written.append(instantaneous)

    for source in source_files(primary_raw, year, month):
        destination = output_raw / source.name
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Destinazione gia presente: {destination}")
        shutil.copy2(source, destination)
        written.append(destination)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "exp_g_nuvole_vento.yaml",
    )
    parser.add_argument("--primary-raw", type=Path, default=PROJECT_ROOT / "datasets" / "raw")
    parser.add_argument(
        "--additional-raw",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "raw_sp_tcwv",
    )
    parser.add_argument("--output-raw", type=Path, default=PROJECT_ROOT / "datasets" / "raw_g_full")
    parser.add_argument("--from-month", type=month_argument, default=None, metavar="YYYY-MM")
    parser.add_argument("--to-month", type=month_argument, default=None, metavar="YYYY-MM")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    months = [
        (year, month)
        for year, month in config.time.months()
        if (args.from_month is None or (year, month) >= args.from_month)
        and (args.to_month is None or (year, month) <= args.to_month)
    ]
    missing = validate_sources(args.primary_raw, args.additional_raw, months)
    if missing:
        print(f"Fonti incomplete: {len(missing)} file mancanti.")
        for path in missing[:20]:
            print(f"  {path}")
        raise SystemExit(1)

    print(f"Mesi verificati: {len(months)}")
    print(f"Destinazione: {args.output_raw}")
    if args.dry_run:
        print("--dry-run: nessun file assemblato.")
        return

    args.output_raw.mkdir(parents=True, exist_ok=True)
    static = args.output_raw / "static.grib"
    if static.exists() and not args.overwrite:
        raise FileExistsError(f"Destinazione gia presente: {static}")
    shutil.copy2(args.primary_raw / static.name, static)
    written: list[Path] = [static]
    for year, month in months:
        written.extend(
            assemble_month(
                args.primary_raw,
                args.additional_raw,
                args.output_raw,
                year,
                month,
                overwrite=args.overwrite,
            )
        )
    manifest = args.output_raw / "assembly_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "generated_at": date.today().isoformat(),
                "months": [month_label(year, month) for year, month in months],
                "files": [str(path.name) for path in written],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"File assemblati: {len(written)}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
