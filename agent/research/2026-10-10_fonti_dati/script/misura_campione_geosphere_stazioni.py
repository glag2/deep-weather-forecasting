"""Measure a bounded historical precipitation sample from one GeoSphere station."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
HOST = "dataset.api.hub.geosphere.at"
URL = f"https://{HOST}/v1/station/historical/klima-v1-1h"
PARAMETERS = {
    "parameters": "RSX",
    "station_ids": "19505",
    "start": "2024-08-31T00:00",
    "end": "2024-09-01T23:00",
    "output_format": "csv",
}
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as sample:
        for chunk in iter(lambda: sample.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_csv(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8-sig", newline="") as sample:
        reader = csv.DictReader(sample)
        columns = reader.fieldnames or []
        time_column = next(
            (column for column in columns if column.casefold() in {"time", "date", "datetime"}),
            None,
        )
        value_column = next(
            (column for column in columns if column.casefold() == "rsx"),
            None,
        )
        if not time_column or not value_column:
            raise ValueError(f"Unexpected CSV columns: {columns}")

        timestamps = []
        values = []
        row_count = 0
        missing_count = 0
        for row in reader:
            row_count += 1
            timestamp = row.get(time_column, "").strip()
            if timestamp:
                timestamps.append(timestamp)
            raw_value = row.get(value_column, "").strip()
            if not raw_value:
                missing_count += 1
                continue
            try:
                values.append(float(raw_value))
            except ValueError as error:
                raise ValueError("RSX column contains a non-numeric value.") from error

    return {
        "csv_columns": columns,
        "row_count": row_count,
        "timestamp_column": time_column,
        "first_timestamp": min(timestamps) if timestamps else None,
        "last_timestamp": max(timestamps) if timestamps else None,
        "precipitation_column": value_column,
        "precipitation_unit": "mm",
        "non_missing_value_count": len(values),
        "missing_value_count": missing_count,
        "minimum_value": min(values) if values else None,
        "maximum_value": max(values) if values else None,
        "observation_values_retained": False,
    }


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    parsed_url = urlparse(URL)
    if parsed_url.scheme != "https" or parsed_url.hostname != HOST:
        raise ValueError("GeoSphere URL is outside the approved HTTPS host.")
    if shutil.disk_usage(Path("C:\\")).free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"geosphere_stations_{uuid.uuid4().hex}.csv"
    evidence_path = ROOT / "prove" / "geosphere-stations-sample-metrics.json"
    request_started = datetime.now(UTC)
    started = time.perf_counter()
    downloaded = 0
    evidence: dict[str, object] = {
        "dataset": "klima-v1-1h",
        "station_id": "19505",
        "station_name": "SILLIAN",
        "request_url": URL,
        "request_parameters": PARAMETERS,
        "sample_deleted": True,
        "observation_values_retained": False,
    }

    try:
        with requests.Session() as session:
            request_url = requests.Request("GET", URL, params=PARAMETERS).prepare().url
            _attendi_e_verifica_robots(request_url, session)
            with session.get(
                URL,
                params=PARAMETERS,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 90),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as response:
                response_headers = {
                    key: response.headers[key]
                    for key in ("Content-Type", "Content-Length", "Last-Modified", "Date", "ETag")
                    if key in response.headers
                }
                if response.is_redirect or urlparse(response.url).hostname != HOST:
                    raise ValueError("GeoSphere redirect or host change rejected.")
                response.raise_for_status()
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Sample exceeds 50 MiB; download was not started.")
                if int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                    raise ValueError("Total sample budget exceeds 3 GiB.")
                with sample_path.open("xb") as sample:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_SAMPLE_BYTES or downloaded > MAX_TOTAL_SAMPLE_BYTES:
                            raise ValueError("Sample exceeded its transfer limit.")
                        sample.write(chunk)

                evidence.update(
                    {
                        "http_status": response.status_code,
                        "response_headers": response_headers,
                        "request_url_final": response.url,
                    }
                )

        evidence.update(
            {
                "response_bytes": downloaded,
                "sha256": _sha256(sample_path),
                "request_started_utc": request_started.isoformat(),
                "rilevato_utc": datetime.now(UTC).isoformat(),
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                **_summarize_csv(sample_path),
                "latency_note": (
                    "Request duration and historical valid times do not measure publication "
                        "latency."
                ),
            }
        )
    except Exception as error:
        evidence.update(
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "request_started_utc": request_started.isoformat(),
                "rilevato_utc": datetime.now(UTC).isoformat(),
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "response_bytes": downloaded,
            }
        )
    finally:
        sample_path.unlink(missing_ok=True)
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(json.dumps(evidence, ensure_ascii=True))
    if evidence.get("http_status") != 200:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
