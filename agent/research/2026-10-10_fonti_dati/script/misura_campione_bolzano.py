"""Measures South Tyrol station coverage and snapshot freshness without retaining readings."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
TARGET_LATITUDE = 46.5
TARGET_LONGITUDE = 12.5
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
HOST = "static-meteo.provincia.bz.it"
FEEDS = {
    "valley": "https://static-meteo.provincia.bz.it/stations-data/website/valley.json",
    "mountain": "https://static-meteo.provincia.bz.it/stations-data/website/mountain.json",
    "watercourse": "https://static-meteo.provincia.bz.it/stations-data/website/watercourse.json",
    "sensor_types": "https://static-meteo.provincia.bz.it/stations-data/website/sensor_type.json",
}


def _distance_km(latitude: float, longitude: float) -> float:
    earth_radius_km = 6371.0088
    latitude_1 = math.radians(TARGET_LATITUDE)
    latitude_2 = math.radians(latitude)
    delta_latitude = latitude_2 - latitude_1
    delta_longitude = math.radians(longitude - TARGET_LONGITUDE)
    haversine = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_1) * math.cos(latitude_2) * math.sin(delta_longitude / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(math.sqrt(haversine))


def _response_headers(response: requests.Response) -> dict[str, str]:
    return {
        key: response.headers[key]
        for key in ("Content-Type", "Content-Length", "Last-Modified", "Date", "ETag")
        if key in response.headers
    }


def _fetch_json(
    session: requests.Session,
    url: str,
    sample_dir: Path,
    ca_bundle: str,
) -> tuple[dict[str, object], dict[str, object]]:
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname != HOST:
        raise ValueError("Station feed URL is outside the approved HTTPS host.")

    _attendi_e_verifica_robots(url, session)
    started = time.perf_counter()
    sample_path = sample_dir / f"{parsed_url.path.rsplit('/', 1)[-1]}.sample"
    downloaded_bytes = 0
    try:
        with session.get(
            url,
            headers={"User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 45),
            allow_redirects=False,
            stream=True,
            verify=ca_bundle,
        ) as response:
            headers = _response_headers(response)
            response.raise_for_status()
            if response.is_redirect or urlparse(response.url).hostname != HOST:
                raise ValueError("Station feed redirect or host change rejected.")
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                raise ValueError("Station sample exceeds 50 MiB.")
            if int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                raise ValueError("Total sample budget exceeds 3 GiB.")
            with sample_path.open("xb") as sample_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    downloaded_bytes += len(chunk)
                    if (
                        downloaded_bytes > MAX_SAMPLE_BYTES
                        or downloaded_bytes > MAX_TOTAL_SAMPLE_BYTES
                    ):
                        raise ValueError("Station sample exceeded its transfer limit.")
                    sample_file.write(chunk)

        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Station response is not a JSON object.")
        retrieved_at = datetime.now(UTC)
        proof = {
            "url_richiesto": url,
            "url_finale": url,
            "host_finale": HOST,
            "codice_http": 200,
            "intestazioni": headers,
            "byte_testo_salvati": downloaded_bytes,
            "testo_troncato_a_1mb": False,
            "limite_estratto_caratteri": 0,
            "tempo_totale_s": round(time.perf_counter() - started, 3),
            "rilevato_utc": retrieved_at.isoformat(),
            "estratto": "Response body omitted; see sanitized aggregate metrics.",
            "json_completo_salvato": False,
            "body_redacted": True,
        }
        return payload, proof
    finally:
        sample_path.unlink(missing_ok=True)


def _latest_valid_time(station: dict[str, object], sensor_code: str) -> datetime | None:
    statistics = station.get("statistics", [])
    if not isinstance(statistics, list):
        return None
    valid_times = []
    for statistic in statistics:
        if not isinstance(statistic, dict) or statistic.get("sensorCode") != sensor_code:
            continue
        timestamp = statistic.get("sensorLastValidDate")
        if isinstance(timestamp, str):
            valid_times.append(datetime.fromisoformat(timestamp.replace("Z", "+00:00")))
    return max(valid_times) if valid_times else None


def _summarize(
    feed_payloads: dict[str, dict[str, object]],
    feed_proofs: dict[str, dict[str, object]],
    sensor_payload: dict[str, object],
) -> dict[str, object]:
    sensor_types = sensor_payload.get("sensor_type", [])
    sensor_labels = (
        {
            item.get("code"): {"name_it": item.get("name_it"), "unit": item.get("unit")}
            for item in sensor_types
            if isinstance(item, dict)
        }
        if isinstance(sensor_types, list)
        else {}
    )

    feed_summaries: dict[str, object] = {}
    nearby_precipitation_stations = []
    latest_precipitation_time: datetime | None = None
    latest_precipitation_feed = None
    total_stations = 0
    snapshot_dates = set()

    for feed_name in ("valley", "mountain", "watercourse"):
        payload = feed_payloads[feed_name]
        stations = payload.get("stations", [])
        if not isinstance(stations, list):
            raise ValueError(f"{feed_name} feed has no station list.")
        snapshot_date = payload.get("date")
        if isinstance(snapshot_date, str):
            snapshot_dates.add(snapshot_date)
        station_summaries = []
        precip_count = 0
        for station in stations:
            if not isinstance(station, dict):
                continue
            try:
                distance = _distance_km(float(station["lat"]), float(station["lon"]))
            except (KeyError, TypeError, ValueError):
                continue
            total_stations += 1
            has_precipitation = _latest_valid_time(station, "N") is not None
            if has_precipitation:
                precip_count += 1
                station_time = _latest_valid_time(station, "N")
                if station_time and (
                    latest_precipitation_time is None or station_time > latest_precipitation_time
                ):
                    latest_precipitation_time = station_time
                    latest_precipitation_feed = feed_name
                station_summaries.append(
                    {
                        "code": station.get("code"),
                        "name_it": station.get("name_it"),
                        "elevation_m": station.get("elevation"),
                        "distance_km": round(distance, 2),
                    }
                )
            if has_precipitation and distance <= 30:
                nearby_precipitation_stations.append(
                    {
                        "code": station.get("code"),
                        "name_it": station.get("name_it"),
                        "feed": feed_name,
                        "elevation_m": station.get("elevation"),
                        "distance_km": round(distance, 2),
                    }
                )
        station_summaries.sort(key=lambda item: item["distance_km"])
        total_stations_in_feed = len(stations)
        feed_summaries[feed_name] = {
            "snapshot_utc": snapshot_date,
            "station_count": total_stations_in_feed,
            "stations_with_precipitation_sensor": precip_count,
            "stations_with_precipitation_within_30km": sum(
                item["feed"] == feed_name for item in nearby_precipitation_stations
            ),
            "nearest_precipitation_stations": station_summaries[:3],
            "response_bytes_decoded": feed_proofs[feed_name]["byte_testo_salvati"],
            "http_headers": feed_proofs[feed_name]["intestazioni"],
        }

    nearby_precipitation_stations.sort(key=lambda item: item["distance_km"])
    capture_times = []
    for proof in feed_proofs.values():
        http_date = proof["intestazioni"].get("Date")
        capture_times.append(
            parsedate_to_datetime(http_date).astimezone(UTC)
            if isinstance(http_date, str)
            else datetime.fromisoformat(proof["rilevato_utc"].replace("Z", "+00:00"))
        )
    captured_at = max(capture_times)
    valid_age_seconds = (
        round((captured_at - latest_precipitation_time).total_seconds())
        if latest_precipitation_time
        else None
    )
    return {
        "source": "South Tyrol provincial station JSON feeds",
        "target": {"latitude": TARGET_LATITUDE, "longitude": TARGET_LONGITUDE, "elevation_m": 951},
        "retrieved_at_utc": captured_at.isoformat(),
        "snapshot_dates_utc": sorted(snapshot_dates),
        "feed_summaries": feed_summaries,
        "total_station_count": total_stations,
        "precipitation_sensor": {
            "code": "N",
            **sensor_labels.get("N", {}),
            "stations_with_valid_timestamp": sum(
                feed["stations_with_precipitation_sensor"] for feed in feed_summaries.values()
            ),
            "latest_valid_time_utc": latest_precipitation_time.isoformat()
            if latest_precipitation_time
            else None,
            "latest_valid_feed": latest_precipitation_feed,
            "age_at_retrieval_seconds": valid_age_seconds,
            "publication_latency_measured": False,
        },
        "nearby_precipitation_station_count_30km": len(nearby_precipitation_stations),
        "nearest_precipitation_stations": nearby_precipitation_stations[:5],
        "sensor_type_count": len(sensor_labels),
        "sensor_type_response_bytes_decoded": feed_proofs["sensor_types"]["byte_testo_salvati"],
        "observation_values_retained": False,
        "license_verified": False,
        "sample_files_deleted_after_parsing": True,
        "scope_note": "Live snapshot JSON sizes are not archival file sizes; one sample does not "
            "establish publication latency or an update cadence.",
    }


def _sanitize_collector_proofs(feed_proofs: dict[str, dict[str, object]]) -> None:
    for feed_name in FEEDS:
        proof_path = (
            ROOT
            / "prove"
            / f"bolzano-"
            f"{('station-sensor-types' if feed_name == 'sensor_types' else'stations-' + feed_name)}"
            / "risposta.json"
        )
        if not proof_path.is_file():
            continue
        existing = json.loads(proof_path.read_text(encoding="utf-8"))
        body_name = existing.get("file_corpo_json")
        if isinstance(body_name, str) and Path(body_name).name == body_name:
            (proof_path.parent / body_name).unlink(missing_ok=True)
        current_proof = feed_proofs.get(feed_name, existing)
        safe_proof = {
            key: current_proof[key]
            for key in (
                "url_richiesto",
                "url_finale",
                "host_finale",
                "codice_http",
                "intestazioni",
                "byte_testo_salvati",
                "testo_troncato_a_1mb",
                "tempo_totale_s",
                "rilevato_utc",
            )
            if key in current_proof
        }
        safe_proof["estratto"] = (
            "Response body removed after parsing; see bolzano-live-sample-metrics.json."
        )
        safe_proof["body_redacted"] = True
        proof_path.write_text(
            json.dumps(safe_proof, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_root = (temp_root / "fonti_dati_campioni").resolve()
    sample_root.relative_to(temp_root)
    created_sample_root = not sample_root.exists()
    sample_root.mkdir(parents=True, exist_ok=True)
    evidence_path = ROOT / "prove" / "bolzano-live-sample-metrics.json"
    feed_payloads: dict[str, dict[str, object]] = {}
    feed_proofs: dict[str, dict[str, object]] = {}
    started = datetime.now(UTC)

    try:
        with tempfile.TemporaryDirectory(prefix="bolzano_", dir=sample_root) as sample_dir_name:
            sample_dir = Path(sample_dir_name)
            with requests.Session() as session:
                for feed_name, url in FEEDS.items():
                    payload, proof = _fetch_json(session, url, sample_dir, ca_bundle)
                    if feed_name == "sensor_types":
                        sensor_payload = payload
                    else:
                        feed_payloads[feed_name] = payload
                    feed_proofs[feed_name] = proof
            evidence = _summarize(feed_payloads, feed_proofs, sensor_payload)
            evidence["measurement_started_at_utc"] = started.isoformat()
            evidence["sample_deleted"] = not any(sample_dir.iterdir())
            evidence_path.write_text(
                json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
            )
    finally:
        _sanitize_collector_proofs(feed_proofs)
        if created_sample_root and not any(sample_root.iterdir()):
            sample_root.rmdir()

    print(
        json.dumps(
            {
                "feeds": len(feed_payloads),
                "total_station_count": evidence["total_station_count"],
                "stations_with_precipitation_within_30km": evidence[
                    "nearby_precipitation_station_count_30km"
                ],
                "latest_precipitation_valid_time_utc": evidence["precipitation_sensor"][
                    "latest_valid_time_utc"
                ],
                "latest_precipitation_age_seconds": evidence["precipitation_sensor"][
                    "age_at_retrieval_seconds"
                ],
                "sample_deleted": evidence["sample_deleted"],
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
