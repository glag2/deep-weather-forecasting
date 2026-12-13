"""Check TAWES availability at the historical metadata start time."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests
from misura_parita_tawes import (
    HISTORICAL_URL,
    PARAMETERS,
    ROOT,
    _fetch_json,
    _summarize_parameters,
)

METADATA_PROOF = ROOT / "prove" / "geosphere-tawes-historical-metadata" / "risposta.json"
STATION_ID = "11201"
MIN_FREE_BYTES = 80 * 1024**3


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    proof = json.loads(METADATA_PROOF.read_text(encoding="utf-8"))
    metadata_path = (METADATA_PROOF.parent / proof["file_corpo_json"]).resolve()
    metadata_path.relative_to(METADATA_PROOF.parent.resolve())
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    start_time = datetime.fromisoformat(metadata["start_time"])
    if start_time.tzinfo is None:
        raise ValueError("Historical metadata start_time has no timezone.")
    if not any(str(station.get("id")) == STATION_ID for station in metadata["stations"]):
        raise ValueError(f"Station {STATION_ID} is absent from historical metadata.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"tawes_archive_start_{uuid.uuid4().hex}.geojson"
    evidence_path = ROOT / "prove" / "geosphere-tawes-archive-start-metrics.json"
    end_time = start_time + timedelta(minutes=10)
    evidence: dict[str, object] = {
        "dataset": "tawes-v1-10min",
        "station_id": STATION_ID,
        "parameters": list(PARAMETERS),
        "metadata_declared_start_time_utc": start_time.isoformat(),
        "metadata_declared_end_time_utc": metadata["end_time"],
        "station_valid_from": next(
            station.get("valid_from")
            for station in metadata["stations"]
            if str(station.get("id")) == STATION_ID
        ),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "observation_values_retained": False,
    }
    try:
        query = [
            *(("parameters", parameter) for parameter in PARAMETERS),
            ("station_ids", STATION_ID),
            ("start", start_time.strftime("%Y-%m-%dT%H:%M")),
            ("end", end_time.strftime("%Y-%m-%dT%H:%M")),
            ("output_format", "geojson"),
        ]
        with requests.Session() as session:
            payload, request_metrics = _fetch_json(
                session,
                HISTORICAL_URL,
                query,
                sample_path,
                ca_bundle,
            )
        summary, values = _summarize_parameters(payload, PARAMETERS)
        exact_start_checks = {
            parameter: {
                "timestamp_present": start_time in values[parameter],
                "non_missing_at_start": values[parameter].get(start_time) is not None,
            }
            for parameter in PARAMETERS
        }
        evidence.update(
            {
                "request": request_metrics,
                "requested_window_utc": [start_time.isoformat(), end_time.isoformat()],
                "sample_summary": summary,
                "exact_start_checks": exact_start_checks,
                "interpretation": "A returned value at the declared lower bound does not establish "
                    "continuous coverage or archive retention.",
            }
        )
    except Exception as error:
        evidence.update({"error_type": type(error).__name__, "error": str(error)})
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
                "metadata_start_time_utc": evidence.get("metadata_declared_start_time_utc"),
                "exact_start_checks": evidence.get("exact_start_checks"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if "exact_start_checks" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
