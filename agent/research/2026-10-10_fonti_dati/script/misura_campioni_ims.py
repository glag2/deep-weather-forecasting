"""Misura file e campioni IMS NOAA ospitati da NSIDC."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import median
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://noaadata.apps.nsidc.org/NOAA/G02156"
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
H_CELLS = 261 * 401
FILENAME_PATTERN = re.compile(
    r"ims(?P<year>\d{4})(?P<day>\d{3})_00UTC_(?P<resolution>1km|4km)_v(?P<version>[\d.]+)\.asc\.gz"
)
VARIANTS = {
    "ims-4km": {
        "resolution": "4km",
        "first_listing": "ims-4km-first",
        "latest_listing": "ims-4km-latest",
    },
    "ims-1km": {
        "resolution": "1km",
        "first_listing": "ims-1km-first",
        "latest_listing": "ims-1km-latest",
    },
}


def _valid_time(filename: str) -> datetime:
    match = FILENAME_PATTERN.fullmatch(filename)
    if match is None:
        raise ValueError(f"Nome file IMS non riconosciuto: {filename}")
    date = datetime.strptime(match["year"] + match["day"], "%Y%j")
    return date.replace(tzinfo=UTC)


def _listing_files(listing_id: str, resolution: str) -> list[str]:
    proof_path = ROOT / "prove" / listing_id / "risposta.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    return sorted(
        set(
            re.findall(
                rf"ims\d{{7}}_00UTC_{re.escape(resolution)}_v[\d.]+\.asc\.gz",
                proof.get("estratto", ""),
            )
        ),
        key=_valid_time,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as sample:
        for chunk in iter(lambda: sample.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _head_file(filename: str, ca_bundle: str) -> dict[str, object]:
    valid_time = _valid_time(filename)
    resolution = FILENAME_PATTERN.fullmatch(filename)["resolution"]
    url = f"{BASE_URL}/{resolution}/{valid_time:%Y}/{filename}"
    if urlparse(url).hostname != "noaadata.apps.nsidc.org":
        raise ValueError("Host IMS non consentito.")
    started_at = datetime.now(UTC)
    try:
        with requests.Session() as session:
            _attendi_e_verifica_robots(url, session)
        with requests.head(
            url,
            headers={"User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 45),
            allow_redirects=False,
            verify=ca_bundle,
        ) as response:
            headers = {
                key: response.headers[key]
                for key in ("Content-Length", "Last-Modified", "Date", "ETag", "Content-Type")
                if key in response.headers
            }
            response.raise_for_status()
            last_modified = headers.get("Last-Modified")
            published_at = (
                parsedate_to_datetime(last_modified).astimezone(UTC) if last_modified else None
            )
            return {
                "filename": filename,
                "filename_date_utc": valid_time.isoformat(),
                "status": response.status_code,
                "headers": headers,
                "published_at_utc": published_at.isoformat() if published_at else None,
                "checked_at_utc": started_at.isoformat(),
            }
    except requests.RequestException as error:
        response = getattr(error, "response", None)
        return {
            "filename": filename,
            "filename_date_utc": valid_time.isoformat(),
            "status": response.status_code if response is not None else None,
            "error_type": type(error).__name__,
            "checked_at_utc": started_at.isoformat(),
        }


def _download_sample(
    filename: str,
    sample_path: Path,
    ca_bundle: str,
    downloaded_total: int,
) -> dict[str, object]:
    resolution = FILENAME_PATTERN.fullmatch(filename)["resolution"]
    url = f"{BASE_URL}/{resolution}/{_valid_time(filename):%Y}/{filename}"
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    written = 0
    try:
        with requests.Session() as session:
            _attendi_e_verifica_robots(url, session)
        with requests.get(
            url,
            headers={"User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 90),
            allow_redirects=False,
            stream=True,
            verify=ca_bundle,
        ) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                raise ValueError("Campione oltre 50 MiB: download non avviato.")
            if downloaded_total + int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                raise ValueError("Budget complessivo campioni oltre 3 GiB.")
            with sample_path.open("xb") as sample:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if (
                        written > MAX_SAMPLE_BYTES
                        or downloaded_total + written > MAX_TOTAL_SAMPLE_BYTES
                    ):
                        raise ValueError("Campione oltre il limite durante il download.")
                    sample.write(chunk)
            return {
                "status": response.status_code,
                "download_started_utc": started_at.isoformat(),
                "download_elapsed_seconds": round(time.perf_counter() - started, 3),
                "download_mib_per_second": round(
                    written / (1024**2) / max(time.perf_counter() - started, 0.001), 3
                ),
                "sample_bytes": written,
                "sha256": _sha256(sample_path),
                "headers": {
                    key: response.headers[key]
                    for key in ("Content-Length", "Last-Modified", "Date", "ETag", "Content-Type")
                    if key in response.headers
                },
            }
    except (requests.RequestException, ValueError, OSError) as error:
        return {
            "status": "failed",
            "download_started_utc": started_at.isoformat(),
            "download_elapsed_seconds": round(time.perf_counter() - started, 3),
            "sample_bytes": written,
            "error_type": type(error).__name__,
            "error": str(error),
        }


def _inspect_ascii_grid(sample_path: Path) -> dict[str, object]:
    header: dict[str, str] = {}
    data_day = None
    first_data_row = None
    with gzip.open(sample_path, "rt", encoding="ascii", errors="replace") as grid:
        for line in grid:
            text = line.rstrip("\r\n")
            day_match = re.search(r"Julian day of IMS data log:\s*(\d{7})", text)
            if day_match:
                data_day = datetime.strptime(day_match[1], "%Y%j").replace(tzinfo=UTC)
            if ":" in text and len(text) < 200:
                label, value = text.split(":", 1)
                header[label.strip()] = value.strip()
            if re.fullmatch(r"[0-4]{6144,}", text):
                first_data_row = text
                break
    counts = dict(sorted(Counter(first_data_row).items())) if first_data_row else {}
    return {
        "header": header,
        "data_day_utc": data_day.isoformat() if data_day else None,
        "first_data_row_columns": len(first_data_row) if first_data_row else None,
        "first_data_row_value_counts": counts,
        "format": "gzip-compressed IMS ASCII I1 grid",
        "pdi_cell_value": (
            "n.d.: file identifies Polar Stereographic but does not provide projection parameters; "
            "pyproj/rasterio are not installed and no package was added"
        ),
    }


def _summarize_variant(
    source_id: str,
    configuration: dict[str, str],
    ca_bundle: str,
    sample_dir: Path,
    created_sample_dir: bool,
    downloaded_total: int,
) -> tuple[dict[str, object], int]:
    resolution = configuration["resolution"]
    first_files = _listing_files(configuration["first_listing"], resolution)
    latest_files = _listing_files(configuration["latest_listing"], resolution)
    if not first_files or not latest_files:
        raise RuntimeError(f"Listing iniziale/finale vuoto per {source_id}.")
    recent_files = latest_files[-3:]
    selected_files = sorted(set((first_files[0], *recent_files, latest_files[-1])), key=_valid_time)
    head_results = [_head_file(filename, ca_bundle) for filename in selected_files]
    recent_names = set(recent_files)
    recent_sizes = [
        int(item["headers"]["Content-Length"])
        for item in head_results
        if item["filename"] in recent_names
        and item.get("status") == 200
        and item.get("headers", {}).get("Content-Length", "").isdigit()
    ]
    start_date = _valid_time(first_files[0]).date()
    end_date = _valid_time(latest_files[-1]).date()
    days = (end_date - start_date).days + 1
    mean_size = sum(recent_sizes) / len(recent_sizes) if recent_sizes else None
    head_by_filename = {item["filename"]: item for item in head_results}
    recent_samples = []
    recent_latencies = []
    sample_ascii_metadata = None
    downloaded_sample_bytes = 0
    download_elapsed_seconds = []
    download_rates = []
    sample_files = [first_files[0], *recent_files]
    for sample_filename in sample_files:
        sample_path = sample_dir / f"ims_{resolution}_{uuid.uuid4().hex}.asc.gz"
        sample_result: dict[str, object]
        try:
            if shutil.disk_usage(Path("C:\\")).free < MIN_FREE_BYTES:
                raise RuntimeError("Spazio libero sotto 80 GiB; campione non scaricato.")
            sample_result = _download_sample(
                sample_filename, sample_path, ca_bundle, downloaded_total + downloaded_sample_bytes
            )
            if sample_result.get("status") == 200 and sample_path.is_file():
                sample_ascii_metadata = _inspect_ascii_grid(sample_path)
                sample_result["ascii_metadata"] = sample_ascii_metadata
                downloaded_sample_bytes += int(sample_result.get("sample_bytes", 0))
                if isinstance(sample_result.get("download_elapsed_seconds"), (int, float)):
                    download_elapsed_seconds.append(sample_result["download_elapsed_seconds"])
                    download_rates.append(sample_result["download_mib_per_second"])
                data_day = sample_ascii_metadata.get("data_day_utc")
                published_at = head_by_filename.get(sample_filename, {}).get("published_at_utc")
                if sample_filename in recent_names and data_day and published_at:
                    latency_hours = round(
                        (
                            datetime.fromisoformat(published_at) - datetime.fromisoformat(data_day)
                        ).total_seconds()
                        / 3600,
                        3,
                    )
                    sample_result["valid_time_utc"] = data_day
                    sample_result["latency_hours"] = latency_hours
                    recent_latencies.append(latency_hours)
            sample_result["filename"] = sample_filename
        except Exception as error:
            sample_result = {
                "filename": sample_filename,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        finally:
            sample_path.unlink(missing_ok=True)
            sample_result["sample_deleted"] = not sample_path.exists()
        recent_samples.append(sample_result)
    downloaded_total += downloaded_sample_bytes
    result: dict[str, object] = {
        "source_id": source_id,
        "resolution": resolution,
        "listing_first_filename": first_files[0],
        "listing_last_filename": latest_files[-1],
        "first_last_head_and_three_recent_head": head_results,
        "first_valid_date_from_filename": start_date.isoformat(),
        "last_valid_date_from_filename": end_date.isoformat(),
        "recent_daily_file_count": len(recent_files),
        "recent_file_sizes_bytes": recent_sizes,
        "recent_mean_bytes_per_daily_file": round(mean_size, 2) if mean_size else None,
        "estimated_raw_gb_per_year_decimal": round(mean_size * 365 / 1e9, 6) if mean_size else None,
        "estimated_raw_archive_gb_decimal": round(mean_size * days / 1e9, 6) if mean_size else None,
        "archive_days_inclusive": days,
        "estimated_h_grid_uint8_gb_per_year_decimal": round(365 * H_CELLS / 1e9, 6),
        "estimated_h_grid_uint8_archive_gb_decimal": round(days * H_CELLS / 1e9, 6),
        "h_grid_formula": f"{days} daily instants x {H_CELLS} H cells x 1 byte (uint8 class)",
        "recent_samples": recent_samples,
        "sample_download_elapsed_seconds": download_elapsed_seconds,
        "sample_download_mib_per_second": download_rates,
        "latency_hours": recent_latencies,
        "latency_min_median_max_hours": (
            [
                round(min(recent_latencies), 3),
                round(median(recent_latencies), 3),
                round(max(recent_latencies), 3),
            ]
            if len(recent_latencies) == 3
            else None
        ),
        "latency_interpretation": "Last-Modified minus the data day read from each gzip ASCII "
            "header; archive transfer timing may differ from original publication",
        "sample": recent_samples[-1] if recent_samples else {"status": "not attempted"},
        "sample_ascii_metadata": sample_ascii_metadata,
    }
    result["sample_filename"] = recent_files[-1]
    result["sample_deleted"] = all(item.get("sample_deleted") for item in recent_samples)
    result["measured_at_utc"] = datetime.now(UTC).isoformat()
    return result, downloaded_total


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError(
            "Impostare REQUESTS_CA_BUNDLE su un CA bundle esistente prima dell'accesso HTTPS."
        )
    if shutil.disk_usage(Path("C:\\")).free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto 80 GiB.")
    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    results = []
    downloaded_total = 0
    try:
        for source_id, configuration in VARIANTS.items():
            try:
                result, downloaded_total = _summarize_variant(
                    source_id,
                    configuration,
                    ca_bundle,
                    sample_dir,
                    created_sample_dir,
                    downloaded_total,
                )
            except Exception as error:
                result = {
                    "source_id": source_id,
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "measured_at_utc": datetime.now(UTC).isoformat(),
                }
            evidence_path = ROOT / "prove" / source_id / "sample-metrics.json"
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
            )
            results.append(result)
    finally:
        for sample_path in sample_dir.glob("ims_*.asc.gz"):
            sample_path.unlink(missing_ok=True)
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()
    print(
        json.dumps(
            {
                "sources": [item.get("source_id") for item in results],
                "sample_bytes_total": downloaded_total,
                "sample_directory_exists": sample_dir.exists(),
                "statuses": [item.get("sample", {}).get("status") for item in results],
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
