"""Misura in modo limitato tre campioni ERA5 attorno a Vigo di Cadore."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATASET = "reanalysis-era5-single-levels"
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MIN_FREE_BYTES = 80 * 1024**3
SAMPLE_DATES = ("2024-01-15", "2025-01-15", "2026-01-15")


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as sample:
        for chunk in iter(lambda: sample.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _request_for(sample_date: str) -> dict[str, object]:
    year, month, day = sample_date.split("-")
    return {
        "product_type": ["reanalysis"],
        "variable": ["total_precipitation", "snowfall"],
        "year": [year],
        "month": [month],
        "day": [day],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "area": [47.0, 12.0, 46.0, 13.0],
        "data_format": "grib",
        "download_format": "unarchived",
    }


def main() -> None:
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.dwf.credentials import require_credentials

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = temp_root / "fonti_dati_campioni"
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(temp_root).free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto il minimo di 80 GiB.")

    require_credentials(PROJECT_ROOT / ".env")
    import cdsapi

    client = cdsapi.Client(quiet=True, debug=False, wait_until_complete=True)
    results: list[dict[str, object]] = []
    owned_samples: list[Path] = []
    try:
        for sample_date in SAMPLE_DATES:
            sample_path = sample_dir / f"era5_{sample_date}_{uuid.uuid4().hex}.grib"
            owned_samples.append(sample_path)
            started_at = datetime.now(UTC)
            started = time.perf_counter()
            try:
                client.retrieve(DATASET, _request_for(sample_date), str(sample_path))
                elapsed = time.perf_counter() - started
                size_bytes = sample_path.stat().st_size
                if size_bytes > MAX_SAMPLE_BYTES:
                    raise RuntimeError("Campione oltre il limite configurato di 50 MiB.")
                results.append(
                    {
                        "date": sample_date,
                        "status": "retrieved",
                        "request_started_utc": started_at.isoformat(),
                        "elapsed_seconds": round(elapsed, 3),
                        "sample_bytes": size_bytes,
                        "sha256": _checksum(sample_path),
                        "sample_deleted": True,
                    }
                )
            except Exception as error:
                results.append(
                    {
                        "date": sample_date,
                        "status": "failed",
                        "request_started_utc": started_at.isoformat(),
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                        "error_type": type(error).__name__,
                        "sample_deleted": True,
                    }
                )
            finally:
                sample_path.unlink(missing_ok=True)
    finally:
        for sample_path in owned_samples:
            sample_path.unlink(missing_ok=True)
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    evidence = {
        "dataset": DATASET,
        "variables": ["total_precipitation", "snowfall"],
        "times_utc": ["00:00", "06:00", "12:00", "18:00"],
        "area_north_west_south_east": [47.0, 12.0, 46.0, 13.0],
        "format": "GRIB",
        "max_sample_bytes": MAX_SAMPLE_BYTES,
        "results": results,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "interpretation": (
            "Historical retrieval duration is not publication latency; sample sizes "
            "apply only to this one-degree area and request."
        ),
    }
    evidence_path = ROOT / "prove" / "cds-era5-sample-metrics.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"sample_statuses={[item['status'] for item in results]}")
    print(f"evidence={evidence_path}")
    if any(item["status"] != "retrieved" for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
