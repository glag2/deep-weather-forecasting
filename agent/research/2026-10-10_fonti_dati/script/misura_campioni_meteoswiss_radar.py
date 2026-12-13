"""Misura asset STAC MeteoSwiss e prova un solo file HDF5 temporaneo."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from datetime import time as ora
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots, recupera

ROOT = Path(__file__).resolve().parents[1]
STAC_DIR = ROOT / "prove" / "meteoswiss-radar-stac-items"
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
ALLOWED_HOST = "data.geo.admin.ch"


def _sha256(percorso: Path) -> str:
    digest = hashlib.sha256()
    with percorso.open("rb") as file_campione:
        for blocco in iter(lambda: file_campione.read(1024 * 1024), b""):
            digest.update(blocco)
    return digest.hexdigest()


def _asset_valido(item: dict[str, object]) -> tuple[dict[str, object], datetime]:
    assets = item.get("assets", {})
    for nome, asset in assets.items():
        if not nome.startswith("cpc") or "_00060" not in nome:
            continue
        corrispondenza = re.fullmatch(r"cpc\d{5}(\d{2})(\d{2})\d_00060\.001\.h5", nome)
        if not corrispondenza:
            continue
        giorno = datetime.strptime(item["id"][:8], "%Y%m%d").date()
        valid_time = datetime.combine(
            giorno,
            ora(int(corrispondenza.group(1)), int(corrispondenza.group(2))),
            tzinfo=UTC,
        )
        return {"name": nome, **asset}, valid_time
    raise ValueError(f"Asset CPC orario non trovato nell'item {item.get('id')!r}.")


def _riassunto_item(item: dict[str, object]) -> dict[str, object]:
    assets = item.get("assets", {})
    cpc_assets = []
    for name, asset in assets.items():
        if not name.startswith("cpc") or "_00060.001.h5" not in name:
            continue
        try:
            _, valid_time = _asset_valido({"id": item["id"], "assets": {name: asset}})
        except ValueError:
            continue
        cpc_assets.append((valid_time, name, asset))
    cpc_assets.sort(key=lambda row: row[0])
    return {
        "id": item.get("id"),
        "item_datetime": item.get("properties", {}).get("datetime"),
        "asset_count_total": len(assets),
        "cpc_60min_asset_count": len(cpc_assets),
        "first_cpc_asset": (
            {
                "name": cpc_assets[0][1],
                "valid_time_utc": cpc_assets[0][0].isoformat(),
                **cpc_assets[0][2],
            }
            if cpc_assets
            else None
        ),
        "last_cpc_asset": (
            {
                "name": cpc_assets[-1][1],
                "valid_time_utc": cpc_assets[-1][0].isoformat(),
                **cpc_assets[-1][2],
            }
            if cpc_assets
            else None
        ),
    }


def _stac_items() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    metadata_path = STAC_DIR / "risposta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    body_path = STAC_DIR / metadata["file_corpo_json"]
    payload = json.loads(body_path.read_text(encoding="utf-8"))
    features = payload.get("features")
    if not isinstance(features, list) or len(features) < 3:
        raise ValueError("Il listing STAC deve contenere almeno 3 item.")
    all_features = list(features)
    page_summaries = [
        {
            "request_url": metadata.get("url_richiesto"),
            "http_status": metadata.get("codice_http"),
            "headers": metadata.get("intestazioni", {}),
            "body_bytes": body_path.stat().st_size,
            "body_sha256": _sha256(body_path),
            "items": [_riassunto_item(item) for item in features],
        }
    ]
    next_url = next(
        (link["href"] for link in payload.get("links", []) if link.get("rel") == "next"),
        None,
    )
    while next_url:
        parsed = urlparse(next_url)
        if (
            parsed.scheme != "https"
            or parsed.hostname != ALLOWED_HOST
            or not parsed.path.endswith("/items")
        ):
            raise ValueError(f"Link di paginazione STAC non consentito: {next_url}")
        page = recupera(next_url)
        raw_body = page.get("corpo_json_raw")
        if page.get("codice_http") != 200 or not isinstance(raw_body, bytes):
            raise RuntimeError(
                f"Pagina STAC non acquisita come JSON completo: {page.get('errore')}"
            )
        next_payload = json.loads(raw_body)
        next_features = next_payload.get("features")
        if not isinstance(next_features, list) or not next_features:
            raise ValueError("Pagina STAC senza item.")
        all_features.extend(next_features)
        page_summaries.append(
            {
                "request_url": next_url,
                "http_status": page.get("codice_http"),
                "headers": page.get("intestazioni", {}),
                "body_bytes": len(raw_body),
                "body_sha256": hashlib.sha256(raw_body).hexdigest(),
                "items": [_riassunto_item(item) for item in next_features],
            }
        )
        next_url = next(
            (link["href"] for link in next_payload.get("links", []) if link.get("rel") == "next"),
            None,
        )
        if len(page_summaries) >= 16 and next_url:
            raise RuntimeError("Paginazione oltre 16 pagine; limite cautelativo raggiunto.")
    return all_features, page_summaries


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Impostare REQUESTS_CA_BUNDLE su un CA bundle esistente.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto 80 GiB.")

    all_items, page_summaries = _stac_items()
    valid_items = []
    for item in all_items:
        try:
            _asset_valido(item)
        except ValueError:
            continue
        valid_items.append(item)
    items = sorted(valid_items, key=lambda item: item["id"])[-3:]
    if len(items) < 3:
        raise ValueError("Meno di 3 item con asset CPC 60 minuti validi nel listing STAC.")
    assets = [_asset_valido(item) for item in items]
    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / "fonti_dati_campioni").resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    existing_sample_bytes = sum(
        path.stat().st_size for path in sample_dir.rglob("*") if path.is_file()
    )
    sample_path = sample_dir / f"meteoswiss_radar_{uuid.uuid4().hex}.h5"
    metrics_path = ROOT / "prove" / "meteoswiss-radar-sample-metrics.json"
    evidence: dict[str, object] = {
        "collection_id": "ch.meteoschweiz.ogd-radar-precip",
        "collection_bbox_wgs84": [5.96, 45.82, 10.49, 47.81],
        "items_listing": "prove/meteoswiss-radar-stac-items/risposta_body.json",
        "stac_page_count": len(page_summaries),
        "stac_item_count": len(all_items),
        "first_stac_item_id": min(item["id"] for item in all_items),
        "last_stac_item_id": max(item["id"] for item in all_items),
        "stac_pages": page_summaries,
        "measurements": [],
        "sample_deleted": True,
    }
    sample_downloaded = 0
    started_all = time.perf_counter()
    try:
        with requests.Session() as session:
            for item, (asset, valid_time) in zip(items, assets, strict=True):
                url = asset["href"]
                parsed = urlparse(url)
                if parsed.scheme != "https" or parsed.hostname != ALLOWED_HOST:
                    raise ValueError(f"Host asset non consentito: {url}")
                _attendi_e_verifica_robots(url, session)
                start = time.perf_counter()
                with session.head(
                    url,
                    headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                    timeout=(15, 60),
                    allow_redirects=False,
                    verify=ca_bundle,
                ) as risposta:
                    head_record = {
                        "item_id": item["id"],
                        "asset_name": asset["name"],
                        "url": url,
                        "valid_time_utc": valid_time.isoformat(),
                        "stac_created": asset.get("created"),
                        "stac_updated": asset.get("updated"),
                        "product_files_per_day": sum(
                            name.startswith("cpc") and "_00060.001.h5" in name
                            for name in item.get("assets", {})
                        ),
                        "http_status": risposta.status_code,
                        "headers": {
                            key: risposta.headers[key]
                            for key in (
                                "Content-Length",
                                "Last-Modified",
                                "Date",
                                "ETag",
                                "Content-Type",
                            )
                            if key in risposta.headers
                        },
                        "head_elapsed_seconds": round(time.perf_counter() - start, 3),
                    }
                    if risposta.is_redirect or risposta.is_permanent_redirect:
                        head_record["redirect_location"] = risposta.headers.get("Location")
                    evidence["measurements"].append(head_record)

            latest_item = items[-1]
            latest_asset, latest_valid_time = assets[-1]
            latest_url = latest_asset["href"]
            latest_length = evidence["measurements"][-1]["headers"].get("Content-Length")
            if latest_length and int(latest_length) > MAX_SAMPLE_BYTES:
                evidence["sample_skip_reason"] = "Asset oltre 50 MiB; GET non avviato."
            elif existing_sample_bytes + int(latest_length or 0) > MAX_TOTAL_SAMPLE_BYTES:
                evidence["sample_skip_reason"] = (
                    "Budget temporaneo totale oltre 3 GiB; GET non avviato."
                )
            else:
                _attendi_e_verifica_robots(latest_url, session)
                sample_started = time.perf_counter()
                with session.get(
                    latest_url,
                    headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                    timeout=(15, 90),
                    allow_redirects=False,
                    stream=True,
                    verify=ca_bundle,
                ) as risposta:
                    risposta.raise_for_status()
                    sample_length = risposta.headers.get("Content-Length")
                    if sample_length and int(sample_length) > MAX_SAMPLE_BYTES:
                        raise ValueError("Asset oltre 50 MiB: campione interrotto.")
                    with sample_path.open("xb") as file_campione:
                        for blocco in risposta.iter_content(chunk_size=1024 * 1024):
                            if not blocco:
                                continue
                            sample_downloaded += len(blocco)
                            if sample_downloaded > MAX_SAMPLE_BYTES:
                                raise ValueError("Asset oltre 50 MiB durante il download.")
                            file_campione.write(blocco)
                    header = sample_path.read_bytes()[:4096]
                    magic = b"\x89HDF\r\n\x1a\n"
                    evidence["sample"] = {
                        "item_id": latest_item["id"],
                        "asset_name": latest_asset["name"],
                        "valid_time_utc": latest_valid_time.isoformat(),
                        "http_status": risposta.status_code,
                        "response_bytes": sample_downloaded,
                        "download_elapsed_seconds": round(time.perf_counter() - sample_started, 3),
                        "sha256": _sha256(sample_path),
                        "hdf5_magic_offset": header.find(magic),
                        "opened_with_hdf5_parser": False,
                        "parser_note": "h5py/netCDF4 non verificati come disponibili "
                            "nell'ambiente; nessuna dipendenza installata.",
                    }
        evidence["measured_at_utc"] = datetime.now(UTC).isoformat()
        evidence["total_elapsed_seconds"] = round(time.perf_counter() - started_all, 3)
    except Exception as errore:
        evidence["error_type"] = type(errore).__name__
        evidence["error"] = str(errore)
        evidence["total_elapsed_seconds"] = round(time.perf_counter() - started_all, 3)
    finally:
        sample_path.unlink(missing_ok=True)
        metrics_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "statuses": [row.get("http_status") for row in evidence.get("measurements", [])],
                "content_lengths": [
                    row.get("headers", {}).get("Content-Length")
                    for row in evidence.get("measurements", [])
                ],
                "sample_bytes": evidence.get("sample", {}).get("response_bytes"),
                "download_elapsed_seconds": evidence.get("sample", {}).get(
                    "download_elapsed_seconds"
                ),
                "hdf5_magic_offset": evidence.get("sample", {}).get("hdf5_magic_offset"),
                "sample_deleted": not sample_path.exists(),
                "evidence": str(metrics_path),
            },
            ensure_ascii=True,
        )
    )
    if len(evidence.get("measurements", [])) != 3 or any(
        row.get("http_status") != 200 for row in evidence["measurements"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
