"""Misura tre prodotti SRT1 DPC e analizza temporaneamente un GeoTIFF."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from raccogli_prove_pubbliche import _attendi_e_verifica_robots, recupera

ROOT = Path(__file__).resolve().parents[1]
API = "https://radar-api.protezionecivile.it"
ORIGIN = "https://radar.protezionecivile.it"
S3_HOST = "dpc-radar.s3.eu-south-1.amazonaws.com"
DOCS = {
    "pagina_ufficiale":
        "https://mappe.protezionecivile.gov.it/it/mappe-e-dashboard-rischi/piattaforma-radar/",
    "api_rest": "https://dpc-radar.readthedocs.io/it/latest/api.html",
    "download": "https://dpc-radar.readthedocs.io/it/latest/clientwss.html",
    "servizi_ogc": "https://dpc-radar.readthedocs.io/it/latest/services.html",
}
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_SAMPLE_BYTES = 3 * 1024**3
MIN_FREE_BYTES = 80 * 1024**3
PRODUCT = "SRT1"
PERIOD_MS = 5 * 60 * 1000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as sample_file:
        for block in iter(lambda: sample_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _headers(response: requests.Response) -> dict[str, str]:
    return {
        key: response.headers[key]
        for key in ("Content-Type", "Content-Length", "Last-Modified", "Date", "ETag")
        if key in response.headers
    }


def _robots_with_backoff(url: str, session: requests.Session) -> list[dict[str, object]]:
    retries = []
    for attempt in range(7):
        try:
            _attendi_e_verifica_robots(url, session)
            return retries
        except requests.HTTPError as error:
            status = next((code for code in (429, 503) if f"HTTP {code}" in str(error)), None)
            if status is None or attempt == 6:
                raise
            wait_seconds = min(600, 2**attempt)
            retries.append(
                {
                    "url_host": urlparse(url).hostname,
                    "http_status": status,
                    "backoff_seconds": wait_seconds,
                }
            )
            time.sleep(wait_seconds)
    return retries


def _pixel_metadata(path: Path) -> dict[str, object]:
    result: dict[str, object] = {"opened": False}
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            result.update(
                {
                    "opened": True,
                    "format": image.format,
                    "mode": image.mode,
                    "width": image.width,
                    "height": image.height,
                }
            )
            tags = getattr(image, "tag_v2", {})
            for tag, name in (
                (33550, "model_pixel_scale"),
                (33922, "model_tiepoint"),
                (34735, "geo_key_directory"),
                (34737, "geo_ascii_params"),
            ):
                if tag in tags:
                    result[name] = (
                        list(tags[tag])
                        if hasattr(tags[tag], "__iter__") and not isinstance(tags[tag], str)
                        else tags[tag]
                    )
    except (ImportError, OSError, ValueError) as error:
        result["open_error"] = type(error).__name__
    try:
        from osgeo import gdal, osr

        dataset = gdal.Open(str(path))
        if dataset is not None:
            transform = dataset.GetGeoTransform()
            source_crs = osr.SpatialReference()
            source_crs.ImportFromWkt(dataset.GetProjection())
            target_crs = osr.SpatialReference()
            target_crs.SetWellKnownGeogCS("WGS84")
            conversion = osr.CoordinateTransformation(target_crs, source_crs)
            x, y, _ = conversion.TransformPoint(12.5, 46.5)
            column = int((x - transform[0]) / transform[1])
            row = int((y - transform[3]) / transform[5])
            result["gdal_geotransform"] = list(transform)
            result["gdal_projection"] = dataset.GetProjection()
            result["pdi_pixel_index"] = {"column": column, "row": row}
            result["pdi_covered"] = (
                0 <= column < dataset.RasterXSize and 0 <= row < dataset.RasterYSize
            )
            if result["pdi_covered"]:
                band = dataset.GetRasterBand(1)
                result["pdi_value"] = float(band.ReadAsArray(column, row, 1, 1)[0, 0])
                result["nodata"] = band.GetNoDataValue()
    except (ImportError, AttributeError, RuntimeError, ValueError) as error:
        result["geospatial_reader"] = type(error).__name__
    return result


def _wms_fallback(
    session: requests.Session,
    ca_bundle: str,
    proof_dir: Path,
    api_evidence: dict[str, object],
) -> dict[str, object]:
    service = "https://radar-geowebcache.protezionecivile.it/service/wms"
    capabilities_url = f"{service}?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetCapabilities&TILED=true"
    api_evidence["robots_backoff_events"].extend(_robots_with_backoff(capabilities_url, session))
    capabilities = session.get(
        capabilities_url,
        headers={"User-Agent": "dwf-data-source-inventory/1.0"},
        timeout=(15, 60),
        verify=ca_bundle,
        allow_redirects=False,
    )
    capabilities.raise_for_status()
    import xml.etree.ElementTree as ET

    xml_root = ET.fromstring(capabilities.content)
    srt_layer = next(
        (
            layer
            for layer in xml_root.iter()
            if layer.tag.endswith("Layer") and layer.findtext("Name") == "radar:srt1"
        ),
        None,
    )
    if srt_layer is None:
        raise RuntimeError("Il GetCapabilities WMS non espone il layer radar:srt1.")
    api_evidence["wms_capabilities"] = {
        "url": capabilities_url,
        "http_status": capabilities.status_code,
        "headers": _headers(capabilities),
        "body_bytes": len(capabilities.content),
        "retrieved_utc": datetime.now(UTC).isoformat(),
        "srt1_layer_name": srt_layer.findtext("Name"),
        "srt1_title": srt_layer.findtext("Title"),
        "srt1_crs": [item.text for item in srt_layer if item.tag.endswith("SRS")],
        "srt1_bounds_as_advertised": [
            {"tag": item.tag.rsplit("}", 1)[-1], **item.attrib}
            for item in srt_layer
            if item.tag.endswith("BoundingBox")
        ],
        "srt1_time_dimension_advertised": any(
            item.attrib.get("name", "").lower() == "time"
            for item in srt_layer.iter()
            if item.tag.endswith(("Dimension", "Extent"))
        ),
    }

    sample_dir = Path(tempfile.gettempdir()).resolve() / "fonti_dati_campioni"
    sample_dir.resolve().relative_to(Path(tempfile.gettempdir()).resolve())
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"dpc_srt1_wms_{uuid.uuid4().hex}.png"
    sample_metrics: dict[str, object] = {
        "sample_kind": "WMS rendered image, not raw GeoTIFF",
        "layer": "radar:srt1",
        "time_selector": "omitted; WMS documentation says the current layer value is returned",
        "sample_deleted": True,
    }
    try:
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.1.1",
            "REQUEST": "GetMap",
            "LAYERS": "radar:srt1",
            "STYLES": "",
            "FORMAT": "image/png",
            "TRANSPARENT": "true",
            "WIDTH": "256",
            "HEIGHT": "256",
            "SRS": "EPSG:4326",
            "BBOX": "12.35,46.38,12.59,46.62",
        }
        getmap_url = f"{service}?SERVICE=WMS&REQUEST=GetMap"
        api_evidence["robots_backoff_events"].extend(_robots_with_backoff(getmap_url, session))
        start = time.perf_counter()
        with session.get(
            service,
            params=params,
            headers={"User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 90),
            verify=ca_bundle,
            allow_redirects=False,
            stream=True,
        ) as response:
            sample_metrics.update(
                {
                    "http_status": response.status_code,
                    "headers": _headers(response),
                    "response_url_without_query": response.url.split("?", 1)[0],
                }
            )
            sample_metrics["get_elapsed_seconds"] = round(time.perf_counter() - start, 3)
            if response.status_code >= 400:
                sample_metrics["error_body_excerpt"] = response.text[:2000]
            else:
                content_type = response.headers.get("Content-Type", "")
                if not content_type.lower().startswith("image/png"):
                    sample_metrics["error_body_excerpt"] = response.text[:2000]
                else:
                    downloaded = 0
                    digest = hashlib.sha256()
                    with sample_path.open("xb") as sample_file:
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            if block:
                                downloaded += len(block)
                                if downloaded > MAX_SAMPLE_BYTES:
                                    raise RuntimeError("Immagine WMS oltre il limite di 50 MiB.")
                                digest.update(block)
                                sample_file.write(block)
                    sample_metrics.update(
                        {
                            "bytes": downloaded,
                            "sha256": digest.hexdigest(),
                        }
                    )
        if sample_path.exists():
            try:
                from PIL import Image

                with Image.open(sample_path) as image:
                    image.load()
                    sample_metrics["image"] = {
                        "opened": True,
                        "format": image.format,
                        "mode": image.mode,
                        "width": image.width,
                        "height": image.height,
                    }
            except (ImportError, OSError, ValueError) as error:
                sample_metrics["image"] = {"opened": False, "error": type(error).__name__}
    finally:
        if sample_path.exists():
            sample_path.unlink()
        sample_metrics["sample_deleted"] = not sample_path.exists()
        if not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    api_evidence["measurement_limitation"] = (
        "API robots.txt returned HTTP 503; raw product API was not queried. WMS image bytes are "
            "not raw product-file dimensions."
    )
    sample_metrics["valid_time_utc"] = None
    sample_metrics["pdi_pixel_value"] = None
    sample_metrics["sample_deleted"] = not sample_path.exists()
    (proof_dir / "api-probe.json").write_text(
        json.dumps(api_evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (proof_dir / "sample-metrics.json").write_text(
        json.dumps(sample_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sample_metrics


def main() -> None:
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_bundle and not Path(ca_bundle).is_file():
        raise RuntimeError("Bundle CA non presente; richiesta HTTPS non avviata.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Spazio libero sotto 80 GiB; campionamento non avviato.")

    proof_dir = ROOT / "prove" / "dpc-radar"
    proof_dir.mkdir(parents=True, exist_ok=True)
    docs_summary = {}
    for name, url in DOCS.items():
        response = recupera(url)
        docs_summary[name] = {
            key: response.get(key)
            for key in (
                "url_richiesto",
                "url_finale",
                "codice_http",
                "intestazioni",
                "byte_testo_salvati",
                "estratto",
                "rilevato_utc",
                "errore",
            )
            if key in response
        }
        (proof_dir / f"documentazione-{name}.json").write_text(
            json.dumps(docs_summary[name], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    api_evidence: dict[str, object] = {
        "documentazione": DOCS,
        "origin_header": ORIGIN,
        "product_type": PRODUCT,
        "requests": [],
        "measurements": [],
        "robots_backoff_events": [],
    }
    api_base = f"{API}/findLastProductByType"
    latest_time_ms = None
    sample_url = None
    sample_record = None
    records = []
    with requests.Session() as session:
        latest_url = f"{api_base}?type={PRODUCT}"
        try:
            api_evidence["robots_backoff_events"].extend(_robots_with_backoff(latest_url, session))
        except requests.HTTPError as error:
            if "robots.txt non verificabile: HTTP 503" not in str(error):
                raise
            api_evidence["api_robots_error"] = str(error)
            api_evidence["api_measurement_stopped"] = True
            sample_metrics = _wms_fallback(session, ca_bundle, proof_dir, api_evidence)
            print(
                json.dumps(
                    {
                        "api_robots_error": "HTTP 503",
                        "wms_layer": "radar:srt1",
                        "wms_image_bytes": sample_metrics.get("bytes"),
                        "image_opened": sample_metrics.get("image", {}).get("opened"),
                        "valid_time": None,
                        "sample_deleted": sample_metrics.get("sample_deleted"),
                    },
                    ensure_ascii=False,
                )
            )
            return
        latest_start = time.perf_counter()
        response = session.get(
            latest_url,
            headers={"Origin": ORIGIN, "User-Agent": "dwf-data-source-inventory/1.0"},
            timeout=(15, 45),
            verify=ca_bundle,
            allow_redirects=False,
        )
        response.raise_for_status()
        latest_payload = response.json()
        products = latest_payload.get("lastProducts", [])
        if response.status_code != 200 or not products:
            raise RuntimeError("API non ha restituito un ultimo prodotto SRT1.")
        latest_time_ms = int(products[0]["time"])
        api_evidence["latest_response"] = {
            "url": latest_url,
            "http_status": response.status_code,
            "headers": _headers(response),
            "elapsed_seconds": round(time.perf_counter() - latest_start, 3),
            "payload": latest_payload,
            "retrieved_utc": datetime.now(UTC).isoformat(),
        }

        checked = 0
        for offset in range(0, 144 * PERIOD_MS, PERIOD_MS):
            product_time_ms = latest_time_ms - offset
            body = {"productType": PRODUCT, "productDate": product_time_ms}
            post_url = f"{API}/downloadProduct"
            api_evidence["robots_backoff_events"].extend(_robots_with_backoff(post_url, session))
            start = time.perf_counter()
            api_response = session.post(
                post_url,
                json=body,
                headers={"Origin": ORIGIN, "User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 45),
                verify=ca_bundle,
                allow_redirects=False,
            )
            checked += 1
            request_record: dict[str, object] = {
                "product_time_utc": datetime.fromtimestamp(product_time_ms / 1000, UTC).isoformat(),
                "api_status": api_response.status_code,
                "elapsed_seconds": round(time.perf_counter() - start, 3),
            }
            if api_response.status_code == 404:
                api_evidence["requests"].append(request_record)
                continue
            api_response.raise_for_status()
            payload = api_response.json()
            download_url = payload.get("url")
            parsed = urlparse(download_url or "")
            if parsed.scheme != "https" or parsed.hostname != S3_HOST:
                raise ValueError(
                    "URL di download non HTTPS o host S3 non previsto; URL non salvato."
                )
            request_record["s3_host"] = parsed.hostname
            request_record["s3_key"] = payload.get("key")
            request_record["url_expires_seconds"] = payload.get("expiresSeconds")
            api_evidence["requests"].append(request_record)

            api_evidence["robots_backoff_events"].extend(
                _robots_with_backoff(download_url, session)
            )
            head_start = time.perf_counter()
            with session.head(
                download_url, timeout=(15, 60), verify=ca_bundle, allow_redirects=False
            ) as head:
                head_record = {
                    "valid_time_utc": request_record["product_time_utc"],
                    "s3_key": payload.get("key"),
                    "http_status": head.status_code,
                    "headers": _headers(head),
                    "head_elapsed_seconds": round(time.perf_counter() - head_start, 3),
                }
            api_evidence["measurements"].append(head_record)
            records.append((product_time_ms, download_url, head_record))
            if sample_url is None:
                sample_url = download_url
                sample_record = head_record
            if len(records) >= 3:
                break
        if len(records) < 3:
            raise RuntimeError(
                f"Trovati solo {len(records)} SRT1 reali dopo {checked} timestamp controllati."
            )

        latest_ms, sample_url, sample_record = records[0]
        sample_length_text = sample_record["headers"].get("Content-Length", "")
        sample_length = int(sample_length_text) if sample_length_text.isdigit() else None
        temp_root = Path(tempfile.gettempdir()).resolve()
        sample_dir = (temp_root / "fonti_dati_campioni").resolve()
        sample_dir.relative_to(temp_root)
        existing_bytes = (
            sum(path.stat().st_size for path in sample_dir.rglob("*") if path.is_file())
            if sample_dir.exists()
            else 0
        )
        if sample_length is None:
            raise RuntimeError(
                "HEAD non ha riportato Content-Length; GET non avviato per mantenere il limite "
                    "campione."
            )
        if (
            sample_length > MAX_SAMPLE_BYTES
            or existing_bytes + sample_length > MAX_TOTAL_SAMPLE_BYTES
        ):
            raise RuntimeError(
                "Campione oltre il limite di 50 MiB o budget temporaneo totale di 3 GiB."
            )
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_path = sample_dir / f"dpc_srt1_{uuid.uuid4().hex}.tif"
        sample_metrics: dict[str, object] = {"sample_deleted": True}
        downloaded = 0
        try:
            api_evidence["robots_backoff_events"].extend(_robots_with_backoff(sample_url, session))
            get_start = time.perf_counter()
            with session.get(
                sample_url, timeout=(15, 90), verify=ca_bundle, allow_redirects=False, stream=True
            ) as download:
                download.raise_for_status()
                response_length = download.headers.get("Content-Length")
                if response_length and int(response_length) > MAX_SAMPLE_BYTES:
                    raise RuntimeError("La risposta GET supera il limite di 50 MiB.")
                with sample_path.open("xb") as sample_file:
                    for block in download.iter_content(chunk_size=1024 * 1024):
                        if block:
                            downloaded += len(block)
                            if downloaded > MAX_SAMPLE_BYTES:
                                raise RuntimeError("Il download ha superato il limite di 50 MiB.")
                            sample_file.write(block)
                sample_metrics.update(
                    {
                        "valid_time_utc": datetime.fromtimestamp(latest_ms / 1000, UTC).isoformat(),
                        "http_status": download.status_code,
                        "response_headers": _headers(download),
                        "bytes": downloaded,
                        "sha256": _sha256(sample_path),
                        "get_elapsed_seconds": round(time.perf_counter() - get_start, 3),
                        "raster": _pixel_metadata(sample_path),
                    }
                )
        finally:
            if sample_path.exists():
                sample_path.unlink()
            sample_metrics["sample_deleted"] = not sample_path.exists()
            if not any(sample_dir.iterdir()):
                sample_dir.rmdir()

    api_evidence["retrieved_utc"] = datetime.now(UTC).isoformat()
    (proof_dir / "api-probe.json").write_text(
        json.dumps(api_evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    valid_times = [datetime.fromtimestamp(record[0] / 1000, UTC) for record in records]
    latencies = []
    for valid_time, _, head_record in records:
        last_modified = head_record["headers"].get("Last-Modified")
        if last_modified:
            published = parsedate_to_datetime(last_modified).astimezone(UTC)
            latencies.append((published - valid_time).total_seconds())
    sample_metrics.update(
        {
            "product_type": PRODUCT,
            "refresh_period_documented": "PT5M",
            "measurements": [record[2] for record in records],
            "valid_times_utc": [value.isoformat() for value in valid_times],
            "last_modified_minus_valid_time_seconds": latencies,
            "last_modified_minus_valid_time_min_median_max_minutes": (
                {
                    "min": round(min(latencies) / 60, 3),
                    "median": round(__import__("statistics").median(latencies) / 60, 3),
                    "max": round(max(latencies) / 60, 3),
                }
                if len(latencies) == 3
                else None
            ),
            "sample_deleted": sample_metrics["sample_deleted"],
            "retrieved_utc": datetime.now(UTC).isoformat(),
        }
    )
    (proof_dir / "sample-metrics.json").write_text(
        json.dumps(sample_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "proof_dir": str(proof_dir),
                "valid_times": sample_metrics["valid_times_utc"],
                "latency_minutes": sample_metrics[
                    "last_modified_minus_valid_time_min_median_max_minutes"
                ],
                "sample_bytes": sample_metrics.get("bytes"),
                "sample_opened": sample_metrics.get("raster", {}).get("opened"),
                "pdi_covered": sample_metrics.get("raster", {}).get("pdi_covered"),
                "sample_deleted": sample_metrics["sample_deleted"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
