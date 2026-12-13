"""Misura un campione orario INCA vicino a PDI."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://dataset.api.hub.geosphere.at/v1/grid/historical/inca-v1-1h-1km"
PARAMETERS = [
    ("parameters", "RR"),
    ("start", "2026-10-10T16:00"),
    ("end", "2026-10-10T17:00"),
    ("bbox", "46.495,12.467,46.5,12.5"),
    ("output_format", "geojson"),
]
TARGET_LATITUDE = 46.5
TARGET_LONGITUDE = 12.5
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as sample:
        for chunk in iter(lambda: sample.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distance_km(latitude: float, longitude: float) -> float:
    radius_km = 6371.0088
    latitude_1 = math.radians(TARGET_LATITUDE)
    latitude_2 = math.radians(latitude)
    delta_latitude = latitude_2 - latitude_1
    delta_longitude = math.radians(longitude - TARGET_LONGITUDE)
    haversine = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_1) * math.cos(latitude_2) * math.sin(delta_longitude / 2) ** 2
    )
    return round(2 * radius_km * math.asin(math.sqrt(haversine)), 3)


def _nearest_feature(payload: dict[str, object]) -> dict[str, object]:
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("GeoJSON senza feature griglia.")
    candidates = []
    for feature in features:
        geometry = feature.get("geometry", {})
        coordinates = geometry.get("coordinates")
        properties = feature.get("properties", {})
        if (
            geometry.get("type") != "Point"
            or not isinstance(coordinates, list)
            or len(coordinates) < 2
            or not isinstance(properties.get("parameters"), dict)
        ):
            continue
        longitude, latitude = map(float, coordinates[:2])
        candidates.append(
            {
                "latitude": latitude,
                "longitude": longitude,
                "distance_km": _distance_km(latitude, longitude),
                "parameters": properties["parameters"],
            }
        )
    if not candidates:
        raise ValueError("GeoJSON senza coordinate puntuali e parametri riconosciuti.")
    return min(candidates, key=lambda item: item["distance_km"])


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Impostare REQUESTS_CA_BUNDLE su un CA bundle esistente.")
    if urlparse(URL).scheme != "https" or urlparse(URL).hostname != "dataset.api.hub.geosphere.at":
        raise ValueError("Host INCA non consentito.")
    if shutil.disk_usage(Path("C:\\")).free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto 80 GiB.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"geosphere_inca_{uuid.uuid4().hex}.json"
    retrieved_at = datetime.now(UTC)
    started = time.perf_counter()
    downloaded = 0
    evidence: dict[str, object]
    try:
        with requests.get(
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
                for key in ("Content-Length", "Last-Modified", "Date", "ETag", "Content-Type")
                if key in response.headers
            }
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                raise ValueError("Campione oltre 50 MiB: download non avviato.")
            if int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                raise ValueError("Budget complessivo campioni oltre 3 GiB.")
            with sample_path.open("xb") as sample:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > MAX_SAMPLE_BYTES or downloaded > MAX_TOTAL_SAMPLE_BYTES:
                        raise ValueError("Campione oltre il limite durante il download.")
                    sample.write(chunk)
        elapsed_seconds = round(time.perf_counter() - started, 3)
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        nearest = _nearest_feature(payload)
        parameter = nearest["parameters"].get("RR")
        if not isinstance(parameter, dict):
            raise ValueError("Parametro RR assente nella feature più vicina.")
        observations = parameter.get("data", [])
        if not isinstance(observations, list):
            raise ValueError("Il parametro RR non contiene una serie di valori valida.")
        evidence = {
            "dataset": "inca-v1-1h-1km",
            "request_url": URL,
            "parameters": dict(PARAMETERS),
            "http_status": response.status_code,
            "response_headers": response_headers,
            "response_bytes": downloaded,
            "sha256": _sha256(sample_path),
            "request_started_utc": retrieved_at.isoformat(),
            "request_elapsed_seconds": elapsed_seconds,
            "response_timestamps": payload.get("timestamps"),
            "response_datapoints": payload.get("datapoints"),
            "sample_coordinate_wgs84": {
                "latitude": nearest["latitude"],
                "longitude": nearest["longitude"],
                "distance_from_pdi_km": nearest["distance_km"],
            },
            "parameter": {
                "name": parameter.get("name"),
                "unit": parameter.get("unit"),
                "value_count": len(observations),
                "non_missing_value_count": sum(value is not None for value in observations),
            },
            "sample_deleted": True,
            "observation_values_retained": False,
            "latency_note": (
                "The API response did not include Last-Modified; request duration is not "
                    "publication latency."
            ),
        }
    except Exception as error:
        evidence = {
            "dataset": "inca-v1-1h-1km",
            "request_url": URL,
            "parameters": dict(PARAMETERS),
            "error_type": type(error).__name__,
            "error": str(error),
            "request_started_utc": retrieved_at.isoformat(),
            "request_elapsed_seconds": round(time.perf_counter() - started, 3),
            "response_bytes": downloaded,
            "sample_deleted": True,
        }
    finally:
        sample_path.unlink(missing_ok=True)
        evidence_path = ROOT / "prove" / "geosphere-inca-sample-metrics.json"
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()
    print(
        json.dumps(
            {
                "http_status": evidence.get("http_status"),
                "response_bytes": evidence.get("response_bytes"),
                "distance_km": evidence.get("sample_coordinate_wgs84", {}).get(
                    "distance_from_pdi_km"
                ),
                "values": evidence.get("parameter", {}).get("values"),
                "sample_deleted": evidence.get("sample_deleted"),
                "temp_directory_exists": sample_dir.exists(),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if evidence.get("http_status") != 200:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
