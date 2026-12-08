"""Misura una risposta TAWES corrente per la stazione piu' vicina a Vigo."""

from __future__ import annotations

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
URL = "https://dataset.api.hub.geosphere.at/v1/station/current/tawes-v1-10min"
OPENAPI_PROOF = ROOT / "prove" / "geosphere-api-openapi" / "risposta.json"
PARAMETERS = (
    ("parameters", "RR"),
    ("parameters", "TL"),
    ("parameters", "SCHNEE"),
    ("station_ids", "11201"),
    ("output_format", "geojson"),
)
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MIN_FREE_BYTES = 80 * 1024**3


def _sha256(percorso: Path) -> str:
    digest = hashlib.sha256()
    with percorso.open("rb") as file_campione:
        for blocco in iter(lambda: file_campione.read(1024 * 1024), b""):
            digest.update(blocco)
    return digest.hexdigest()


def _metadati_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("La risposta non e' un oggetto JSON.")
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("La risposta GeoJSON non contiene feature osservate.")
    feature = features[0]
    properties = feature.get("properties", {})
    parameters = properties.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("La feature non contiene parametri osservativi.")
    parameter_summaries = {}
    for code, parameter in parameters.items():
        values = parameter.get("data", []) if isinstance(parameter, dict) else []
        if not isinstance(values, list):
            raise ValueError(f"Parameter {code} has an invalid data array.")
        parameter_summaries[code] = {
            "name": parameter.get("name"),
            "unit": parameter.get("unit"),
            "value_count": len(values),
            "non_missing_value_count": sum(value is not None for value in values),
        }
    return {
        "root_keys": sorted(payload),
        "feature_count": len(features),
        "first_feature_summary": {
            "coordinates": feature.get("geometry", {}).get("coordinates"),
            "station": properties.get("station"),
            "parameters": parameter_summaries,
        },
        "timestamps": payload.get("timestamps"),
        "parameters": payload.get("parameters"),
    }

def _contratto_endpoint_corrente() -> dict[str, object]:
    proof = json.loads(OPENAPI_PROOF.read_text(encoding="utf-8"))
    schema = json.loads(proof["estratto"])
    endpoint = schema["paths"]["/station/current/{resource_id}"]["get"]
    parameters = []
    for parameter in endpoint.get("parameters", []):
        item = {
            "name": parameter["name"],
            "in": parameter["in"],
            "required": parameter.get("required", False),
        }
        parameter_schema = parameter.get("schema", {})
        if "type" in parameter_schema:
            item["type"] = parameter_schema["type"]
        parameters.append(item)
    return {
        "openapi_http_status": proof.get("codice_http"),
        "openapi_bytes": proof.get("byte_testo_salvati"),
        "endpoint_path": "/station/current/{resource_id}",
        "http_method": "GET",
        "query_parameters": parameters,
        "supports_time_range_parameter": any(
            parameter["name"] in {"start", "end", "date", "time", "valid_time"}
            for parameter in parameters
        ),
    }



def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Impostare REQUESTS_CA_BUNDLE su un CA bundle esistente.")
    if urlparse(URL).hostname != "dataset.api.hub.geosphere.at":
        raise ValueError("Host TAWES non consentito.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto 80 GiB.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"geosphere_tawes_{uuid.uuid4().hex}.geojson"
    evidence_path = ROOT / "prove" / "geosphere-tawes-sample-metrics.json"
    evidence: dict[str, object] = {
        "dataset": "tawes-v1-10min",
        "station_id": "11201",
        "station_name": "SILLIAN",
        "request_url": URL,
        "parameters": ["RR", "TL", "SCHNEE"],
        "endpoint_contract": _contratto_endpoint_corrente(),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
    }
    downloaded = 0
    started = time.perf_counter()
    try:
        with requests.Session() as sessione:
            _attendi_e_verifica_robots(URL, sessione)
            with sessione.get(
                URL,
                params=PARAMETERS,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 90),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as risposta:
                evidence["http_status"] = risposta.status_code
                evidence["response_headers"] = {
                    key: risposta.headers[key]
                    for key in ("Content-Length", "Last-Modified", "Date", "ETag", "Content-Type")
                    if key in risposta.headers
                }
                risposta.raise_for_status()
                content_length = risposta.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Risposta oltre 50 MiB: download interrotto.")
                with sample_path.open("xb") as file_campione:
                    for blocco in risposta.iter_content(chunk_size=1024 * 1024):
                        if not blocco:
                            continue
                        downloaded += len(blocco)
                        if downloaded > MAX_SAMPLE_BYTES:
                            raise ValueError("Risposta oltre 50 MiB durante il download.")
                        file_campione.write(blocco)

        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        evidence.update(
            {
                "response_bytes": downloaded,
                "sha256": _sha256(sample_path),
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_metadata": _metadati_payload(payload),
                "sample_deleted": True,
                "latency_note": "La durata della richiesta non e' publication latency.",
            }
        )
    except Exception as errore:
        evidence.update(
            {
                "error_type": type(errore).__name__,
                "error": str(errore),
                "response_bytes": downloaded,
                "request_elapsed_seconds": round(time.perf_counter() - started, 3),
                "sample_deleted": True,
            }
        )
    finally:
        sample_path.unlink(missing_ok=True)
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "http_status": evidence.get("http_status"),
                "response_bytes": evidence.get("response_bytes"),
                "feature_count": evidence.get("sample_metadata", {}).get("feature_count"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": str(evidence_path),
            },
            ensure_ascii=True,
        )
    )
    if evidence.get("http_status") != 200 or "sample_metadata" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()