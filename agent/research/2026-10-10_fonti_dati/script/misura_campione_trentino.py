"""Measures Trentino daily-weather and fresh-snow JSON snapshots without retaining readings."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
HOST = "www.meteotrentino.it"
TARGET_LATITUDE = 46.5004
TARGET_LONGITUDE = 12.4726
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
TIMESTAMP_KEY = re.compile(r"date|time|timestamp|dataora|valid", re.IGNORECASE)
FEEDS = {
    "daily_aggregates": (
        "trentino-daily-aggregates",
        "https://www.meteotrentino.it/wp-content/uploads/jsonfiles/valorigiornalieriaggregati.json",
    ),
    "fresh_snow": (
        "trentino-new-snow",
        "https://www.meteotrentino.it/wp-content/uploads/jsonfiles/campineve.json",
    ),
    "station_locations": (
        "trentino-station-locations",
        "https://www.meteotrentino.it/wp-content/uploads/jsonfiles/mappahome.json",
    ),
}


def _distance_km(latitude: float, longitude: float) -> float:
    earth_radius_km = 6371.0088
    latitude_1 = math.radians(TARGET_LATITUDE)
    latitude_2 = math.radians(latitude)
    delta_latitude = latitude_2 - latitude_1
    delta_longitude = math.radians(longitude - TARGET_LONGITUDE)
    haversine = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_1)
        * math.cos(latitude_2)
        * math.sin(delta_longitude / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(math.sqrt(haversine))


def _headers(response: requests.Response) -> dict[str, str]:
    return {
        key: response.headers[key]
        for key in ("Content-Type", "Content-Length", "Last-Modified", "Date", "ETag")
        if key in response.headers
    }


def _find_records(payload: object) -> tuple[str, list[object]]:
    if isinstance(payload, list):
        return "list", payload
    if not isinstance(payload, dict):
        return type(payload).__name__, []
    for key in ("features", "stations", "data", "results", "items"):
        value = payload.get(key)
        if isinstance(value, list):
            return f"object.{key}", value
    value = payload.get("valoriAggregati")
    if isinstance(value, list):
        return "object.valoriAggregati", value
    return "object", []


def _properties(record: object) -> dict[str, object]:
    if not isinstance(record, dict):
        return {}
    properties = record.get("properties")
    return properties if isinstance(properties, dict) else record


def _coordinates(record: object) -> tuple[float, float] | None:
    if not isinstance(record, dict):
        return None
    geometry = record.get("geometry")
    coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
    if isinstance(coordinates, list) and len(coordinates) >= 2:
        longitude, latitude = coordinates[:2]
    else:
        properties = _properties(record)
        latitude = properties.get("lat", properties.get("latitude"))
        longitude = properties.get("lon", properties.get("longitude"))
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        return None
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    return latitude, longitude


def _timestamp_fields(records: list[object]) -> tuple[list[str], list[datetime]]:
    field_names: set[str] = set()
    timestamps: set[datetime] = set()
    for record in records:
        for key, value in _properties(record).items():
            if not TIMESTAMP_KEY.search(key) or not isinstance(value, str):
                continue
            field_names.add(key)
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            timestamps.add(parsed.astimezone(UTC))
    return sorted(field_names), sorted(timestamps)


def _record_label(record: object) -> dict[str, object]:
    properties = _properties(record)
    label: dict[str, object] = {}
    for key in (
        "name", "name_it", "station", "stazione", "staz", "id", "idstaz",
        "code", "elevation", "quota",
    ):
        value = properties.get(key)
        if isinstance(value, (str, int, float)):
            label[key] = value
    return label


def _summarize(
    feed_name: str,
    payload: object,
    proof: dict[str, object],
) -> dict[str, object]:
    root_kind, records = _find_records(payload)
    root_keys = sorted(payload.keys()) if isinstance(payload, dict) else []
    properties_fields = sorted(
        {key for record in records for key in _properties(record)}
    )
    timestamp_fields, timestamps = _timestamp_fields(records)
    spatial_records = []
    for record in records:
        coordinates = _coordinates(record)
        if coordinates is None:
            continue
        latitude, longitude = coordinates
        distance = _distance_km(latitude, longitude)
        spatial_records.append(
            {
                **_record_label(record),
                "latitude": latitude,
                "longitude": longitude,
                "distance_km": round(distance, 2),
            }
        )
    spatial_records.sort(key=lambda item: item["distance_km"])
    station_ids = {
        str(_properties(record)[key]).strip()
        for record in records
        for key in ("idstaz", "code")
        if _properties(record).get(key) is not None
    }
    aggregate_days = sorted(
        {
            value
            for record in records
            if isinstance((value := _properties(record).get("giorno")), str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
        }
    )
    http_date = proof["headers"].get("Date")
    captured_at = (
        parsedate_to_datetime(http_date).astimezone(UTC)
        if isinstance(http_date, str)
        else None
    )
    latest_valid_time = timestamps[-1] if timestamps else None
    return {
        "feed": feed_name,
        "url": proof["url"],
        "http_status": proof["status"],
        "http_headers": proof["headers"],
        "decoded_response_bytes": proof["decoded_bytes"],
        "root_kind": root_kind,
        "root_keys": root_keys,
        "record_count": len(records),
        "record_property_names": properties_fields,
        "timestamp_field_names": timestamp_fields,
        "earliest_valid_time_utc": timestamps[0].isoformat() if timestamps else None,
        "latest_valid_time_utc": latest_valid_time.isoformat() if latest_valid_time else None,
        "latest_valid_time_age_seconds": (
            round((captured_at - latest_valid_time).total_seconds())
            if captured_at and latest_valid_time
            else None
        ),
        "coordinate_record_count": len(spatial_records),
        "coordinate_records_within_30km": sum(
            item["distance_km"] <= 30 for item in spatial_records
        ),
        "nearest_coordinate_records": spatial_records[:5],
        "distinct_station_identifier_count": len(station_ids),
        "aggregate_day_count": len(aggregate_days),
        "earliest_aggregate_day": aggregate_days[0] if aggregate_days else None,
        "latest_aggregate_day": aggregate_days[-1] if aggregate_days else None,
        "sample_file_deleted_after_parsing": True,
        "observation_values_retained": False,
    }


def _latest_aggregate_station_coverage(
    aggregate_payload: object,
    location_payload: object,
) -> dict[str, object]:
    _, aggregate_records = _find_records(aggregate_payload)
    _, location_records = _find_records(location_payload)
    dated_records = [
        record
        for record in aggregate_records
        if isinstance(_properties(record).get("giorno"), str)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", _properties(record)["giorno"])
    ]
    latest_day = max((_properties(record)["giorno"] for record in dated_records), default=None)
    latest_records = [
        record for record in dated_records if _properties(record)["giorno"] == latest_day
    ]
    station_ids = {
        str(_properties(record)["idstaz"]).strip()
        for record in latest_records
        if _properties(record).get("idstaz") is not None
    }
    active_locations = []
    for record in location_records:
        properties = _properties(record)
        code = properties.get("code")
        if code is None or str(code).strip() not in station_ids:
            continue
        coordinates = _coordinates(record)
        if coordinates is None:
            continue
        latitude, longitude = coordinates
        active_locations.append(
            {
                **_record_label(record),
                "latitude": latitude,
                "longitude": longitude,
                "distance_km": round(_distance_km(latitude, longitude), 2),
            }
        )
    active_locations.sort(key=lambda item: item["distance_km"])
    return {
        "latest_aggregate_day": latest_day,
        "station_identifier_count_on_latest_day": len(station_ids),
        "matched_station_location_count": len(active_locations),
        "matched_station_locations_within_30km": sum(
            item["distance_km"] <= 30 for item in active_locations
        ),
        "nearest_matched_station_locations": active_locations[:5],
    }


def _write_safe_proof(proof: dict[str, object], proof_id: str) -> None:
    proof_path = ROOT / "prove" / proof_id / "risposta.json"
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    safe_proof = {
        "url_richiesto": proof["url"],
        "url_finale": proof["url"],
        "host_finale": HOST,
        "codice_http": proof["status"],
        "intestazioni": proof["headers"],
        "byte_testo_salvati": proof["decoded_bytes"],
        "rilevato_utc": proof["retrieved_at_utc"],
        "estratto": "Response body removed after parsing; see trentino-live-sample-metrics.json.",
        "body_redacted": True,
    }
    proof_path.write_text(
        json.dumps(safe_proof, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _fetch_json(
    session: requests.Session,
    url: str,
    sample_dir: Path,
    ca_bundle: str,
) -> tuple[object, dict[str, object]]:
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname != HOST:
        raise ValueError("Trentino feed URL is outside the approved HTTPS host.")
    _attendi_e_verifica_robots(url, session)
    with session.head(
        url,
        headers={"User-Agent": "dwf-data-source-inventory/1.0"},
        timeout=(15, 45),
        allow_redirects=False,
        verify=ca_bundle,
    ) as head_response:
        head_response.raise_for_status()
        if head_response.is_redirect:
            raise ValueError("Trentino HEAD redirect rejected.")
        head_headers = _headers(head_response)
        content_length = head_response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_SAMPLE_BYTES:
            raise ValueError("Trentino sample exceeds 50 MiB; GET was not started.")
        if int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
            raise ValueError("Total sample budget exceeds 3 GiB.")

    _attendi_e_verifica_robots(url, session)
    sample_path = sample_dir / f"{parsed_url.path.rsplit('/', 1)[-1]}.sample"
    decoded_bytes = 0
    started = time.perf_counter()
    try:
        with session.get(
            url,
            headers={"User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 60),
            allow_redirects=False,
            stream=True,
            verify=ca_bundle,
        ) as response:
            response.raise_for_status()
            if response.is_redirect or urlparse(response.url).hostname != HOST:
                raise ValueError("Trentino GET redirect or host change rejected.")
            headers = _headers(response)
            if response.headers.get("Content-Type", "").split(";")[0].lower() != "application/json":
                raise ValueError("Trentino endpoint did not return application/json.")
            with sample_path.open("xb") as sample_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    decoded_bytes += len(chunk)
                    if decoded_bytes > MAX_SAMPLE_BYTES or decoded_bytes > MAX_TOTAL_SAMPLE_BYTES:
                        raise ValueError("Trentino sample exceeded its transfer limit.")
                    sample_file.write(chunk)
            status = response.status_code
            final_url = response.url

        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        proof = {
            "url": final_url,
            "status": status,
            "headers": headers or head_headers,
            "decoded_bytes": decoded_bytes,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "request_elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        return payload, proof
    finally:
        sample_path.unlink(missing_ok=True)


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_root = (temp_root / "fonti_dati_campioni").resolve()
    sample_root.relative_to(temp_root)
    created_sample_root = not sample_root.exists()
    sample_root.mkdir(parents=True, exist_ok=True)
    metrics_path = ROOT / "prove" / "trentino-live-sample-metrics.json"
    feed_metrics = []
    payloads = {}
    started_at = datetime.now(UTC)

    try:
        with tempfile.TemporaryDirectory(prefix="trentino_", dir=sample_root) as sample_dir_name:
            sample_dir = Path(sample_dir_name)
            with requests.Session() as session:
                for feed_name, (proof_id, url) in FEEDS.items():
                    payload, proof = _fetch_json(session, url, sample_dir, ca_bundle)
                    payloads[feed_name] = payload
                    feed_metrics.append(_summarize(feed_name, payload, proof))
                    _write_safe_proof(proof, proof_id)
            evidence = {
                "source": "Meteo Trentino JSON feeds declared by official maps client",
                "target": {
                    "latitude": TARGET_LATITUDE,
                    "longitude": TARGET_LONGITUDE,
                    "elevation_m": 951,
                },
                "retrieved_at_utc": datetime.now(UTC).isoformat(),
                "measurement_started_at_utc": started_at.isoformat(),
                "feeds": feed_metrics,
                "latest_aggregate_station_coverage": _latest_aggregate_station_coverage(
                    payloads["daily_aggregates"], payloads["station_locations"]
                ),
                "license_verified": False,
                "publication_latency_measured": False,
                "sample_deleted": not any(sample_dir.iterdir()),
                "scope_note": (
                    "One live fetch per feed; HTTP Last-Modified is not treated "
                    "as observation publication time."
                ),
            }
            metrics_path.write_text(
                json.dumps(evidence, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
    finally:
        if created_sample_root and not any(sample_root.iterdir()):
            sample_root.rmdir()

    print(json.dumps({
        "sample_deleted": evidence["sample_deleted"],
        "feeds": [
            {
                "feed": item["feed"],
                "bytes": item["decoded_response_bytes"],
                "records": item["record_count"],
                "coordinates": item["coordinate_record_count"],
                "within_30km": item["coordinate_records_within_30km"],
                "latest_valid_time_utc": item["latest_valid_time_utc"],
                "latest_valid_time_age_seconds": item["latest_valid_time_age_seconds"],
            }
            for item in feed_metrics
        ],
        "evidence": str(metrics_path),
    }, ensure_ascii=True))


if __name__ == "__main__":
    main()
