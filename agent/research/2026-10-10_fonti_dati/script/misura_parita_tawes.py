"""Compare one current and historical TAWES precipitation value in memory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
HOST = "dataset.api.hub.geosphere.at"
CURRENT_URL = f"https://{HOST}/v1/station/current/tawes-v1-10min"
HISTORICAL_URL = f"https://{HOST}/v1/station/historical/tawes-v1-10min"
CURRENT_PROOF = ROOT / "prove" / "geosphere-tawes-sample-metrics.json"
PARAMETERS = ("RR", "TL", "SCHNEE")
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MIN_FREE_BYTES = 80 * 1024**3


def _summarize_parameters(
    payload: object,
    requested_parameters: tuple[str, ...],
) -> tuple[dict[str, object], dict[str, dict[datetime, Decimal | None]]]:
    if not isinstance(payload, dict):
        raise ValueError("TAWES response is not a JSON object.")
    timestamps = payload.get("timestamps", [])
    features = payload.get("features", [])
    if not isinstance(timestamps, list) or not isinstance(features, list):
        raise ValueError("TAWES response has invalid timestamps or features.")

    values_by_parameter: dict[str, dict[datetime, Decimal | None]] = {
        parameter: {} for parameter in requested_parameters
    }
    station_ids = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties", {})
        if not isinstance(properties, dict):
            continue
        station_ids.append(str(properties.get("station", "")))
        parameters = properties.get("parameters", {})
        for parameter_name in requested_parameters:
            parameter = parameters.get(parameter_name, {}) if isinstance(parameters, dict) else {}
            raw_values = parameter.get("data", []) if isinstance(parameter, dict) else []
            if not isinstance(raw_values, list):
                continue
            for timestamp, raw_value in zip(timestamps, raw_values, strict=False):
                if not isinstance(timestamp, str):
                    continue
                parsed_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(
                    UTC
                )
                if raw_value is None:
                    values_by_parameter[parameter_name][parsed_time] = None
                else:
                    try:
                        values_by_parameter[parameter_name][parsed_time] = Decimal(str(raw_value))
                    except InvalidOperation as error:
                        raise ValueError(
                            f"{parameter_name} contains a non-numeric value."
                        ) from error

    summary = {
        "feature_count": len(features),
        "station_ids": sorted(set(station_ids)),
        "parameters": {
            parameter_name: {
                "timestamp_count": len(values),
                "first_valid_time_utc": min(values).isoformat() if values else None,
                "last_valid_time_utc": max(values).isoformat() if values else None,
                "value_count": len(values),
                "non_missing_count": sum(value is not None for value in values.values()),
            }
            for parameter_name, values in values_by_parameter.items()
        },
    }
    return summary, values_by_parameter


def _fetch_json(
    session: requests.Session,
    url: str,
    parameters: list[tuple[str, str]],
    sample_path: Path,
    ca_bundle: str,
) -> tuple[dict[str, object], dict[str, object]]:
    if urlparse(url).hostname != HOST or urlparse(url).scheme != "https":
        raise ValueError("TAWES URL is outside the approved HTTPS host.")
    request_url = requests.Request("GET", url, params=parameters).prepare().url
    _attendi_e_verifica_robots(request_url, session)
    started = time.perf_counter()
    downloaded = 0
    with session.get(
        url,
        params=parameters,
        headers={"User-Agent": "dwf-data-source-inventory/1.0"},
        timeout=(15, 90),
        allow_redirects=False,
        stream=True,
        verify=ca_bundle,
    ) as response:
        headers = {
            key: response.headers[key]
            for key in ("Content-Length", "Date", "ETag", "Content-Type")
            if key in response.headers
        }
        if response.is_redirect or urlparse(response.url).hostname != HOST:
            raise ValueError("TAWES response redirect or host change rejected.")
        response.raise_for_status()
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_SAMPLE_BYTES:
            raise ValueError("TAWES sample exceeds 50 MiB.")
        with sample_path.open("xb") as sample_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > MAX_SAMPLE_BYTES:
                    raise ValueError("TAWES sample exceeded 50 MiB.")
                sample_file.write(chunk)

    body = sample_path.read_bytes()
    payload = json.loads(body)
    return payload, {
        "http_status": response.status_code,
        "headers": headers,
        "response_bytes": downloaded,
        "sha256": hashlib.sha256(body).hexdigest(),
        "request_elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")
    current_proof = json.loads(CURRENT_PROOF.read_text(encoding="utf-8"))
    station_id = str(current_proof["station_id"])

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    current_path = sample_dir / f"tawes_current_{uuid.uuid4().hex}.geojson"
    historical_path = sample_dir / f"tawes_historical_{uuid.uuid4().hex}.geojson"
    evidence_path = ROOT / "prove" / "geosphere-tawes-value-parity-metrics.json"
    evidence: dict[str, object] = {
        "dataset": "tawes-v1-10min",
        "station_id": station_id,
        "parameters": list(PARAMETERS),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "observation_values_retained": False,
    }
    try:
        with requests.Session() as session:
            current_payload, current_request = _fetch_json(
                session,
                CURRENT_URL,
                [
                    *(("parameters", parameter) for parameter in PARAMETERS),
                    ("station_ids", station_id),
                    ("output_format", "geojson"),
                ],
                current_path,
                ca_bundle,
            )
            current_summary, current_values = _summarize_parameters(current_payload, PARAMETERS)
            current_path.unlink(missing_ok=True)
            rr_timestamps = current_values["RR"]
            if not rr_timestamps:
                raise ValueError("Current TAWES response has no RR timestamp.")
            target_time = max(rr_timestamps)
            historical_parameters = [
                *(("parameters", parameter) for parameter in PARAMETERS),
                ("station_ids", station_id),
                ("start", target_time.strftime("%Y-%m-%dT%H:%M")),
                ("end", (target_time + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M")),
                ("output_format", "geojson"),
            ]
            historical_payload, historical_request = _fetch_json(
                session,
                HISTORICAL_URL,
                historical_parameters,
                historical_path,
                ca_bundle,
            )
            historical_summary, historical_values = _summarize_parameters(
                historical_payload, PARAMETERS
            )
            historical_path.unlink(missing_ok=True)

        parameter_comparisons = {}
        for parameter_name in PARAMETERS:
            current_value = current_values[parameter_name].get(target_time)
            historical_value = historical_values[parameter_name].get(target_time)
            parameter_comparisons[parameter_name] = {
                "target_valid_time_found_in_history": target_time
                in historical_values[parameter_name],
                "both_values_non_missing": current_value is not None
                and historical_value is not None,
                "values_equal": (
                    current_value == historical_value
                    if current_value is not None and historical_value is not None
                    else None
                ),
            }
        evidence.update(
            {
                "target_valid_time_utc": target_time.isoformat(),
                "parameters": list(PARAMETERS),
                "current_request": current_request,
                "current_summary": current_summary,
                "historical_request": historical_request,
                "historical_window_utc": [
                    target_time.isoformat(),
                    (target_time + timedelta(minutes=10)).isoformat(),
                ],
                "historical_summary": historical_summary,
                "parameter_comparisons": parameter_comparisons,
                "interpretation": "One matching time per parameter is a point comparison, not "
                    "proof of full product parity.",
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
                "parameter_comparisons": evidence.get("parameter_comparisons"),
                "sample_files_deleted": evidence.get("sample_files_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if "parameter_comparisons" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
