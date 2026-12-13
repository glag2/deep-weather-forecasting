"""Check a bounded timestamp overlap between current and historical TAWES."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
HOST = "dataset.api.hub.geosphere.at"
CURRENT_PROOF = ROOT / "prove" / "geosphere-tawes-sample-metrics.json"
HISTORICAL_URL = f"https://{HOST}/v1/station/historical/tawes-v1-10min"
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MIN_FREE_BYTES = 80 * 1024**3


def _utc_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _summarize_payload(payload: object, target_time: datetime) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("Historical response is not a JSON object.")
    timestamps = payload.get("timestamps", [])
    if not isinstance(timestamps, list):
        raise ValueError("Historical response has no timestamp list.")
    normalized_times = [_utc_timestamp(value) for value in timestamps if isinstance(value, str)]
    matching_times = [value.isoformat() for value in normalized_times if value == target_time]
    features = payload.get("features", [])
    if not isinstance(features, list):
        raise ValueError("Historical response has no feature list.")
    rr_value_count = 0
    rr_non_missing_count = 0
    station_ids = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties", {})
        if not isinstance(properties, dict):
            continue
        station_ids.append(str(properties.get("station", "")))
        parameters = properties.get("parameters", {})
        rr = parameters.get("RR", {}) if isinstance(parameters, dict) else {}
        values = rr.get("data", []) if isinstance(rr, dict) else []
        if isinstance(values, list):
            rr_value_count += len(values)
            rr_non_missing_count += sum(value is not None for value in values)
    return {
        "feature_count": len(features),
        "station_ids": sorted(set(station_ids)),
        "timestamp_count": len(normalized_times),
        "first_valid_time_utc": min(normalized_times).isoformat() if normalized_times else None,
        "last_valid_time_utc": max(normalized_times).isoformat() if normalized_times else None,
        "target_valid_time_found": bool(matching_times),
        "matching_valid_times_utc": matching_times,
        "rr_value_count": rr_value_count,
        "rr_non_missing_count": rr_non_missing_count,
        "observation_values_retained": False,
    }


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if urlparse(HISTORICAL_URL).hostname != HOST:
        raise ValueError("Historical endpoint host is not approved.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    current = json.loads(CURRENT_PROOF.read_text(encoding="utf-8"))
    current_times = current.get("sample_metadata", {}).get("timestamps", [])
    if not current_times:
        raise ValueError("Current TAWES proof has no timestamp to compare.")
    target_time = _utc_timestamp(current_times[-1])
    start_time = target_time - timedelta(minutes=10)
    end_time = target_time + timedelta(minutes=10)
    parameters = [
        ("parameters", "RR"),
        ("station_ids", current["station_id"]),
        ("start", start_time.strftime("%Y-%m-%dT%H:%M")),
        ("end", end_time.strftime("%Y-%m-%dT%H:%M")),
        ("output_format", "geojson"),
    ]

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"geosphere_tawes_history_{uuid.uuid4().hex}.geojson"
    evidence_path = ROOT / "prove" / "geosphere-tawes-history-overlap-metrics.json"
    evidence: dict[str, object] = {
        "dataset": "tawes-v1-10min",
        "historical_endpoint": HISTORICAL_URL,
        "station_id": current["station_id"],
        "parameter": "RR",
        "target_current_valid_time_utc": target_time.isoformat(),
        "requested_window_utc": [start_time.isoformat(), end_time.isoformat()],
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
    }
    downloaded = 0
    started = time.perf_counter()
    try:
        with requests.Session() as session:
            request_url = requests.Request("GET", HISTORICAL_URL, params=parameters).prepare().url
            _attendi_e_verifica_robots(request_url, session)
            with session.get(
                HISTORICAL_URL,
                params=parameters,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 90),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as response:
                evidence["http_status"] = response.status_code
                evidence["response_headers"] = {
                    key: response.headers[key]
                    for key in ("Content-Length", "Date", "ETag", "Content-Type")
                    if key in response.headers
                }
                if response.is_redirect or urlparse(response.url).hostname != HOST:
                    raise ValueError("Historical response redirect or host change rejected.")
                response.raise_for_status()
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Historical sample exceeds 50 MiB.")
                with sample_path.open("xb") as sample_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_SAMPLE_BYTES:
                            raise ValueError("Historical sample exceeded 50 MiB.")
                        sample_file.write(chunk)

        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        evidence.update(
            {
                "response_bytes": downloaded,
                "sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "historical_summary": _summarize_payload(payload, target_time),
                "sample_deleted": True,
                "interpretation": "Timestamp overlap does not prove numeric equality or full "
                    "historical/current product parity.",
            }
        )
    except Exception as error:
        evidence.update(
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "response_bytes": downloaded,
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_deleted": True,
            }
        )
    finally:
        sample_path.unlink(missing_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "http_status": evidence.get("http_status"),
                "target_valid_time_found": evidence.get("historical_summary", {}).get(
                    "target_valid_time_found"
                ),
                "response_bytes": evidence.get("response_bytes"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if evidence.get("http_status") != 200 or "historical_summary" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
