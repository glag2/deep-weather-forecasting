"""Measures one public ARPAV hourly precipitation station response."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
STATION_CATALOG = ROOT / "prove" / "arpav-hourly-precip-stations" / "risposta.json"
HOST = "www.ambienteveneto.it"
STATION_ID = "59"
TARGET_LATITUDE = 46.5
TARGET_LONGITUDE = 12.5
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
TIMESTAMP_PATTERN = re.compile(
    r"\b(?:20\d{2}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]20\d{2})"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?\b"
)
TIMESTAMP_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y",
)


class _TitleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.parts: list[str] = []
        self.script_sources: list[str] = []
        self.data_routes: list[str] = []
        self.table_rows = 0
        self.table_cells = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "title":
            self.in_title = True
        if tag.lower() == "script":
            source = dict(attrs).get("src")
            if source:
                self.script_sources.append(source)
        if tag.lower() == "tr":
            self.table_rows += 1
        if tag.lower() in {"td", "th"}:
            self.table_cells += 1
        for name, value in attrs:
            if (
                name.lower() in {"href", "src", "action"}
                and value
                and re.search(r"\.php(?:\?|$)|\.json(?:\?|$)|\.csv(?:\?|$)|/api/", value, re.I)
            ):
                self.data_routes.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.parts.append(data)


def _station_sensor_code() -> str:
    proof = json.loads(STATION_CATALOG.read_text(encoding="utf-8"))
    root = ET.fromstring(proof["estratto"])
    for station in root.findall("STAZIONE"):
        if station.findtext("IDSTAZ") == STATION_ID:
            if station.findtext("NOME") != "Domegge di Cadore":
                raise ValueError("ARPAV station ID no longer matches expected station.")
            sensor = station.find("SENSORE")
            if sensor is None or sensor.findtext("TYPE") != "PREC":
                raise ValueError("ARPAV catalog does not identify a PREC sensor.")
            return sensor.findtext("ID") or ""
    raise ValueError(f"Station {STATION_ID} is missing from the ARPAV catalog.")


def _response_headers(response: requests.Response) -> dict[str, str]:
    return {
        key: response.headers[key]
        for key in (
            "Content-Type",
            "Content-Length",
            "Content-Encoding",
            "Last-Modified",
            "Date",
            "ETag",
        )
        if key in response.headers
    }


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage(Path("C:/")).free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    sensor_code = _station_sensor_code()
    year = datetime.now(UTC).year
    url = (
        "https://www.ambienteveneto.it/datiorari/datiSensOrari.php?"
        + urlencode({"cd": sensor_code, "an": year})
    )
    if urlparse(url).scheme != "https" or urlparse(url).hostname != HOST:
        raise ValueError("ARPAV request URL is outside the allowed HTTPS host.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"arpav_precip_{uuid.uuid4().hex}.html"
    evidence_path = ROOT / "prove" / "arpav-hourly-sample-metrics.json"
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    downloaded = 0
    evidence: dict[str, object] = {
        "station": "Domegge di Cadore",
        "station_id": STATION_ID,
        "sensor": "PREC",
        "sensor_code": sensor_code,
        "year": year,
        "request_url": url,
        "retrieved_at_utc": started_at.isoformat(),
    }

    try:
        with requests.Session() as session:
            _attendi_e_verifica_robots(url, session)
            with session.head(
                url,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 45),
                allow_redirects=False,
                verify=ca_bundle,
            ) as head_response:
                evidence["head_status"] = head_response.status_code
                evidence["head_headers"] = _response_headers(head_response)
                head_response.raise_for_status()
                if head_response.is_redirect:
                    raise ValueError("ARPAV HEAD returned a redirect; not followed.")
                content_length = head_response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Sample exceeds 50 MiB; GET was not started.")

            _attendi_e_verifica_robots(url, session)
            with session.get(
                url,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 90),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as response:
                evidence["http_status"] = response.status_code
                evidence["response_headers"] = _response_headers(response)
                response.raise_for_status()
                if response.is_redirect or urlparse(response.url).hostname != HOST:
                    raise ValueError("ARPAV GET redirect or host change rejected.")
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Sample exceeds 50 MiB; GET body rejected.")
                if int(content_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                    raise ValueError("Total sample budget exceeds 3 GiB.")
                with sample_path.open("xb") as sample:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_SAMPLE_BYTES or downloaded > MAX_TOTAL_SAMPLE_BYTES:
                            raise ValueError("Sample exceeded the size limit during transfer.")
                        sample.write(chunk)

        payload = sample_path.read_bytes()
        text = payload.decode("utf-8", errors="replace")
        title_parser = _TitleParser()
        title_parser.feed(text)
        timestamps = set(TIMESTAMP_PATTERN.findall(text))
        parsed_timestamps = []
        for timestamp in timestamps:
            for timestamp_format in TIMESTAMP_FORMATS:
                try:
                    parsed_timestamps.append(
                        (datetime.strptime(timestamp, timestamp_format), timestamp)
                    )
                    break
                except ValueError:
                    continue
        parsed_timestamps.sort()
        evidence.update(
            {
                "decoded_body_bytes": downloaded,
                "content_length_header_bytes": evidence["response_headers"].get(
                    "Content-Length"
                ),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "page_title": " ".join(title_parser.parts).strip(),
                "script_sources": title_parser.script_sources,
                "data_routes": sorted(set(title_parser.data_routes)),
                "table_rows": title_parser.table_rows,
                "table_cells": title_parser.table_cells,
                "content_classification": "HTML view; table contents not semantically decoded",
                "timestamp_tokens_found": len(parsed_timestamps),
                "first_timestamp_token": parsed_timestamps[0][1] if parsed_timestamps else None,
                "last_timestamp_token": parsed_timestamps[-1][1] if parsed_timestamps else None,
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_deleted": True,
                "latency_note": "Request duration is not publication latency.",
            }
        )
    except Exception as error:
        evidence.update(
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "decoded_body_bytes": downloaded,
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_deleted": True,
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
                "decoded_body_bytes": evidence.get("decoded_body_bytes"),
                "page_title": evidence.get("page_title"),
                "timestamp_tokens_found": evidence.get("timestamp_tokens_found"),
                "table_rows": evidence.get("table_rows"),
                "data_routes": evidence.get("data_routes"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if evidence.get("http_status") != 200:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
