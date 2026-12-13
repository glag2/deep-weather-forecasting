"""Compare one live and historical South Tyrol station value in memory."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import misura_campione_bolzano as live
import misura_storico_bolzano as historical
import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
ROME = ZoneInfo("Europe/Rome")
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
TIME_KEYS = {"date", "time", "datetime", "timestamp"}
VALUE_KEYS = {"value", "val", "measurement", "reading"}


def _parse_timestamp(raw_timestamp: str) -> datetime:
    if raw_timestamp.endswith("CEST"):
        timestamp = datetime.fromisoformat(raw_timestamp[:-4].strip())
        return timestamp.replace(tzinfo=ROME).astimezone(UTC)
    if raw_timestamp.endswith("CET"):
        timestamp = datetime.fromisoformat(raw_timestamp[:-3].strip())
        return timestamp.replace(tzinfo=ROME).astimezone(UTC)
    timestamp = datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00"))
    return (
        timestamp.replace(tzinfo=ROME).astimezone(UTC)
        if timestamp.tzinfo is None
        else timestamp.astimezone(UTC)
    )


def _to_decimal(value: object) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("A station value is not numeric.") from error
    if not result.is_finite():
        raise ValueError("A station value is not finite.")
    return result


def _current_station_value(
    payload: dict[str, object],
) -> tuple[datetime, Decimal | None, list[str]]:
    stations = payload.get("stations")
    if not isinstance(stations, list):
        raise ValueError("Live feed has no station list.")
    station = next(
        (
            item
            for item in stations
            if isinstance(item, dict) and item.get("code") == historical.STATION_CODE
        ),
        None,
    )
    if station is None:
        raise ValueError("Target station is absent from the live feed.")
    statistics = station.get("statistics")
    if not isinstance(statistics, list):
        raise ValueError("Target station has no sensor statistics.")
    measurements = []
    value_field_names = set()
    for statistic in statistics:
        if not isinstance(statistic, dict) or statistic.get("sensorCode") != historical.SENSOR_CODE:
            continue
        raw_timestamp = statistic.get("sensorLastValidDate")
        if not isinstance(raw_timestamp, str):
            continue
        candidates = [
            key
            for key in statistic
            if key.casefold() in VALUE_KEYS or key.casefold().endswith("value")
        ]
        if len(candidates) > 1:
            raise ValueError("Target sensor has ambiguous value fields.")
        if candidates:
            value_field_names.update(candidates)
            value = _to_decimal(statistic[candidates[0]])
        else:
            value = None
        measurements.append((_parse_timestamp(raw_timestamp), value))
    if not measurements:
        raise ValueError("Target station has no valid precipitation timestamp.")
    latest_timestamp = max(timestamp for timestamp, _ in measurements)
    latest_values = {value for timestamp, value in measurements if timestamp == latest_timestamp}
    if len(latest_values) != 1:
        raise ValueError("Target station has conflicting values for its latest timestamp.")
    return latest_timestamp, latest_values.pop(), sorted(value_field_names)


def _historical_values(payload: object) -> tuple[dict[datetime, Decimal | None], list[str]]:
    records = historical._collect_records(payload)
    values_by_timestamp: dict[datetime, Decimal | None] = {}
    value_field_names = set()
    for record in records:
        time_key = next(key for key in record if key.casefold() in TIME_KEYS)
        raw_timestamp = record[time_key]
        if not isinstance(raw_timestamp, str):
            continue
        value_fields = [key for key in record if key.casefold() in VALUE_KEYS]
        if len(value_fields) > 1:
            raise ValueError("Historical record has ambiguous value fields.")
        value_field_names.update(value_fields)
        value = _to_decimal(record[value_fields[0]]) if value_fields else None
        timestamp = _parse_timestamp(raw_timestamp)
        if timestamp in values_by_timestamp and values_by_timestamp[timestamp] != value:
            raise ValueError("Historical API has conflicting values for one timestamp.")
        values_by_timestamp[timestamp] = value
    return values_by_timestamp, sorted(value_field_names)


def _fetch_history(
    session: requests.Session,
    query_date: str,
    sample_path: Path,
    ca_bundle: str,
) -> tuple[object, dict[str, object]]:
    parsed_url = urlparse(historical.URL)
    if parsed_url.scheme != "https" or parsed_url.hostname != historical.HOST:
        raise ValueError("Historical API URL is outside the approved HTTPS host.")
    query = {
        "station_code": historical.STATION_CODE,
        "output_format": "JSON",
        "sensor_code": historical.SENSOR_CODE,
        "date_from": f"{query_date}0000",
        "date_to": f"{query_date}2359",
    }
    request_url = requests.Request("GET", historical.URL, params=query).prepare().url
    _attendi_e_verifica_robots(request_url, session)
    started = time.perf_counter()
    downloaded = 0
    with session.get(
        historical.URL,
        params=query,
        headers={"User-Agent": "dwf-data-source-inventory/1.0"},
        timeout=(15, 90),
        allow_redirects=False,
        stream=True,
        verify=ca_bundle,
    ) as response:
        if response.is_redirect or urlparse(response.url).hostname != historical.HOST:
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
    payload = json.loads(sample_path.read_text(encoding="utf-8-sig"))
    return payload, {
        "http_status": status,
        "headers": headers,
        "response_bytes": downloaded,
        "request_elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    current_path = sample_dir / "valley.json.sample"
    historical_path = sample_dir / f"bolzano_parity_history_{uuid.uuid4().hex}.json"
    evidence_path = ROOT / "prove" / "bolzano-current-history-parity-metrics.json"
    evidence: dict[str, object] = {
        "station_code": historical.STATION_CODE,
        "sensor_code": historical.SENSOR_CODE,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "observation_values_retained": False,
    }
    try:
        with requests.Session() as session:
            current_payload, current_proof = live._fetch_json(
                session,
                live.FEEDS["valley"],
                sample_dir,
                ca_bundle,
            )
            current_timestamp, current_value, current_value_fields = _current_station_value(
                current_payload
            )
            query_date = current_timestamp.astimezone(ROME).strftime("%Y%m%d")
            historical_payload, historical_proof = _fetch_history(
                session,
                query_date,
                historical_path,
                ca_bundle,
            )
            historical_values, historical_value_fields = _historical_values(historical_payload)
            historical_latest_timestamp = max(historical_values) if historical_values else None
            historical_http_date = historical_proof["headers"].get("Date")
            historical_capture_time = (
                parsedate_to_datetime(historical_http_date).astimezone(UTC)
                if isinstance(historical_http_date, str)
                else None
            )
            current_http_date = current_proof["intestazioni"].get("Date")
            current_capture_time = (
                parsedate_to_datetime(current_http_date).astimezone(UTC)
                if isinstance(current_http_date, str)
                else None
            )
        historical_value = historical_values.get(current_timestamp)
        found = current_timestamp in historical_values
        equal = (
            current_value == historical_value
            if found and current_value is not None and historical_value is not None
            else None
        )
        evidence.update(
            {
                "query_date": query_date,
                "current_snapshot_utc": current_payload.get("date"),
                "target_valid_time_utc": current_timestamp.isoformat(),
                "current_valid_time_age_seconds": (
                    round((current_capture_time - current_timestamp).total_seconds())
                    if current_capture_time
                    else None
                ),
                "current_value_field_names": current_value_fields,
                "historical_value_field_names": historical_value_fields,
                "current_request": current_proof,
                "historical_request": historical_proof,
                "historical_timestamp_count": len(historical_values),
                "historical_latest_valid_time_utc": (
                    historical_latest_timestamp.isoformat() if historical_latest_timestamp else None
                ),
                "historical_valid_time_age_seconds": (
                    round((historical_capture_time - historical_latest_timestamp).total_seconds())
                    if historical_capture_time and historical_latest_timestamp
                    else None
                ),
                "current_minus_historical_latest_seconds": (
                    round((current_timestamp - historical_latest_timestamp).total_seconds())
                    if historical_latest_timestamp
                    else None
                ),
                "target_valid_time_found_in_history": found,
                "both_values_non_missing": current_value is not None
                and historical_value is not None,
                "values_equal": equal,
                "interpretation": "One station and valid-time comparison is not proof of complete "
                    "archive/live parity.",
            }
        )
    except Exception as error:
        evidence.update({"error_type": type(error).__name__, "error": str(error)})
    finally:
        current_path.unlink(missing_ok=True)
        historical_path.unlink(missing_ok=True)
        evidence["sample_files_deleted"] = (
            not current_path.exists() and not historical_path.exists()
        )
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "target_valid_time_utc": evidence.get("target_valid_time_utc"),
                "historical_latest_valid_time_utc": evidence.get(
                    "historical_latest_valid_time_utc"
                ),
                "current_minus_historical_latest_seconds": evidence.get(
                    "current_minus_historical_latest_seconds"
                ),
                "target_valid_time_found_in_history": evidence.get(
                    "target_valid_time_found_in_history"
                ),
                "both_values_non_missing": evidence.get("both_values_non_missing"),
                "values_equal": evidence.get("values_equal"),
                "sample_files_deleted": evidence.get("sample_files_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if "values_equal" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
