"""Measure one historical South Tyrol precipitation day without retaining readings."""

from __future__ import annotations

import argparse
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
HOST = "geoservices.buergernetz.bz.it"
URL = f"https://{HOST}/services/meteo/v1/timeseries"
STATION_CODE = "91510MS"
SENSOR_CODE = "N"
DEFAULT_QUERY_DATE = "20020101"
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
TIME_KEYS = {"date", "time", "datetime", "timestamp"}
VALUE_KEYS = {"value", "val", "measurement", "reading"}


def _collect_records(value: object) -> list[dict[str, object]]:
    if isinstance(value, dict):
        time_key = next((key for key in value if key.casefold() in TIME_KEYS), None)
        if time_key and isinstance(value[time_key], str):
            return [value]
        records = []
        for child in value.values():
            records.extend(_collect_records(child))
        return records
    if isinstance(value, list):
        records = []
        for child in value:
            records.extend(_collect_records(child))
        return records
    return []


def _summarize(payload: object) -> dict[str, object]:
    records = _collect_records(payload)
    timestamps = []
    timestamp_texts = []
    value_field_names = set()
    non_missing_count = 0
    for record in records:
        time_key = next(key for key in record if key.casefold() in TIME_KEYS)
        raw_time = record[time_key]
        timestamp_texts.append(raw_time)
        observation_fields = [key for key in record if key.casefold() in VALUE_KEYS]
        value_field_names.update(observation_fields)
        if any(record[key] not in (None, "") for key in observation_fields):
            non_missing_count += 1
        try:
            timestamps.append(datetime.fromisoformat(raw_time.replace("Z", "+00:00")))
        except ValueError:
            continue

    comparable_timestamps = [value for value in timestamps if isinstance(value, datetime)]
    if len(comparable_timestamps) == len(timestamp_texts):
        first_timestamp = min(comparable_timestamps).isoformat() if comparable_timestamps else None
        last_timestamp = max(comparable_timestamps).isoformat() if comparable_timestamps else None
    else:
        first_timestamp = min(timestamp_texts) if timestamp_texts else None
        last_timestamp = max(timestamp_texts) if timestamp_texts else None
    return {
        "record_count": len(records),
        "timestamp_count": len(timestamp_texts),
        "first_timestamp": first_timestamp,
        "last_timestamp": last_timestamp,
        "value_field_names": sorted(value_field_names),
        "non_missing_record_count": non_missing_count if value_field_names else None,
        "observation_values_retained": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=DEFAULT_QUERY_DATE, help="Local date in YYYYMMDD format.")
    query_date = parser.parse_args().date
    parsed_date = datetime.strptime(query_date, "%Y%m%d")
    if (
        parsed_date.strftime("%Y%m%d") != query_date
        or parsed_date.date() > datetime.now(UTC).date()
    ):
        raise ValueError("Date must be a valid past day in YYYYMMDD format.")

    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")
    if urlparse(URL).scheme != "https" or urlparse(URL).hostname != HOST:
        raise ValueError("Historical API URL is outside the approved HTTPS host.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"bolzano_historical_{uuid.uuid4().hex}.json"
    evidence_path = ROOT / "prove" / f"bolzano-historical-{query_date}-sample-metrics.json"
    query = {
        "station_code": STATION_CODE,
        "output_format": "JSON",
        "sensor_code": SENSOR_CODE,
        "date_from": f"{query_date}0000",
        "date_to": f"{query_date}2359",
    }
    evidence: dict[str, object] = {
        "endpoint": URL,
        "station_code": STATION_CODE,
        "sensor_code": SENSOR_CODE,
        "query_date": query_date,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "observation_values_retained": False,
    }
    downloaded = 0
    started = time.perf_counter()
    try:
        with requests.Session() as session:
            prepared_url = requests.Request("GET", URL, params=query).prepare().url
            _attendi_e_verifica_robots(prepared_url, session)
            with session.get(
                URL,
                params=query,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 90),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as response:
                if response.is_redirect or urlparse(response.url).hostname != HOST:
                    raise ValueError("Historical API redirect or host change rejected.")
                response.raise_for_status()
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Historical sample exceeds 50 MiB.")
                with sample_path.open("xb") as sample_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_SAMPLE_BYTES or downloaded > MAX_TOTAL_SAMPLE_BYTES:
                            raise ValueError("Historical sample exceeded its transfer limit.")
                        sample_file.write(chunk)
                headers = {
                    key: response.headers[key]
                    for key in ("Content-Type", "Content-Length", "Date", "Last-Modified", "ETag")
                    if key in response.headers
                }
                status = response.status_code

        body = sample_path.read_bytes()
        payload = json.loads(body.decode("utf-8-sig"))
        evidence.update(
            {
                "http_status": status,
                "response_headers": headers,
                "response_bytes": downloaded,
                "sha256": hashlib.sha256(body).hexdigest(),
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_summary": _summarize(payload),
            }
        )
    except Exception as error:
        evidence.update(
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "response_bytes": downloaded,
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
    finally:
        sample_path.unlink(missing_ok=True)
        evidence["sample_deleted"] = not sample_path.exists()
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "http_status": evidence.get("http_status"),
                "query_date": query_date,
                "sample_summary": evidence.get("sample_summary"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if "sample_summary" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
