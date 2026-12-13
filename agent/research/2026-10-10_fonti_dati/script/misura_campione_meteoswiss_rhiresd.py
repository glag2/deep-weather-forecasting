"""Misura un asset giornaliero MeteoSwiss senza conservare i valori osservativi."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
import xarray as xr
from raccogli_prove_pubbliche import _attendi_e_verifica_robots

ROOT = Path(__file__).resolve().parents[1]
HOST = "data.geo.admin.ch"
DEFAULT_URL = (
    "https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/"
    "20261010-ch/ogd-surface-derived-grid.rprelimd_ch01h.swiss.lv95_"
    "20261010000000_20261010000000.nc"
)
MAX_SAMPLE_BYTES = 50 * 1024 * 1024
MIN_FREE_BYTES = 80 * 1024**3
SAMPLE_DIRECTORY_NAME = "fonti_dati_campioni"


def _netcdf_metadata(sample_path: Path) -> dict[str, object]:
    with xr.open_dataset(sample_path, engine="scipy", decode_times=False) as dataset:
        variable_keys = (
            "units",
            "standard_name",
            "long_name",
            "_FillValue",
            "missing_value",
            "grid_mapping",
            "grid_mapping_name",
            "epsg_code",
            "spatial_ref",
        )
        variables = {
            name: {
                "dimensions": list(variable.dims),
                "dtype": str(variable.dtype),
                "attributes": {
                    key: str(variable.attrs[key])[:2000]
                    for key in variable_keys
                    if key in variable.attrs
                },
            }
            for name, variable in dataset.variables.items()
        }
        return {
            "dimensions": {name: int(size) for name, size in dataset.sizes.items()},
            "variables": variables,
            "global_attributes": {
                key: str(dataset.attrs[key])[:2000]
                for key in ("title", "institution", "source", "Conventions", "history")
                if key in dataset.attrs
            },
            "observation_values_retained": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url", default=DEFAULT_URL, help="URL for one RprelimD daily NetCDF asset."
    )
    asset_url = parser.parse_args().url
    parsed_url = urlparse(asset_url)
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != HOST
        or not parsed_url.path.startswith("/ch.meteoschweiz.ogd-surface-derived-grid/")
        or "rprelimd_ch01h" not in parsed_url.path
        or not parsed_url.path.endswith(".nc")
        or parsed_url.query
    ):
        raise ValueError("URL must identify one HTTPS RprelimD NetCDF asset on the official host.")

    date_match = re.search(r"_(\d{8})000000_\d{8}000000\.nc$", parsed_url.path)
    if not date_match:
        raise ValueError("Asset filename does not contain a single-day valid date.")
    valid_date = date_match.group(1)
    ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not Path(ca_bundle).is_file():
        raise RuntimeError("Set REQUESTS_CA_BUNDLE to an existing CA bundle.")
    if shutil.disk_usage("C:/").free < MIN_FREE_BYTES:
        raise RuntimeError("Free disk space is below 80 GiB.")

    temp_root = Path(tempfile.gettempdir()).resolve()
    sample_dir = (temp_root / SAMPLE_DIRECTORY_NAME).resolve()
    sample_dir.relative_to(temp_root)
    created_sample_dir = not sample_dir.exists()
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"meteoswiss_rhiresd_{uuid.uuid4().hex}.nc"
    proof_dir = ROOT / "prove" / "meteoswiss-rhiresd"
    proof_path = proof_dir / f"sample-netcdf-{valid_date}-metrics.json"
    if proof_path.exists():
        raise FileExistsError(proof_path)

    evidence: dict[str, object] = {
        "url": asset_url,
        "valid_date_from_filename": valid_date,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "observation_values_retained": False,
    }
    downloaded = 0
    started = time.perf_counter()
    try:
        with requests.Session() as session:
            _attendi_e_verifica_robots(asset_url, session)
            with session.get(
                asset_url,
                headers={"User-Agent": "dwf-data-source-inventory/1.0"},
                timeout=(15, 60),
                allow_redirects=False,
                stream=True,
                verify=ca_bundle,
            ) as response:
                if response.is_redirect or urlparse(response.url).hostname != HOST:
                    raise ValueError("Asset redirect or host change rejected.")
                response.raise_for_status()
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_SAMPLE_BYTES:
                    raise ValueError("Sample exceeds 50 MiB.")
                headers = {
                    key: response.headers[key]
                    for key in ("Content-Type", "Content-Length", "Last-Modified", "ETag", "Date")
                    if key in response.headers
                }
                with sample_path.open("xb") as sample_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_SAMPLE_BYTES:
                            raise ValueError("Sample exceeded 50 MiB.")
                        sample_file.write(chunk)
                status = response.status_code

        sample_bytes = sample_path.read_bytes()
        file_header = sample_bytes[:8]
        if file_header.startswith(b"\x89HDF\r\n\x1a\n"):
            header_format = "HDF5 container; NetCDF4-compatible format not confirmed"
        elif file_header.startswith((b"CDF\x01", b"CDF\x02", b"CDF\x05")):
            header_format = "NetCDF classic-family signature"
        else:
            header_format = "unrecognized signature"
        evidence.update(
            {
                "http_status": status,
                "response_headers": headers,
                "response_bytes": downloaded,
                "sha256": hashlib.sha256(sample_bytes).hexdigest(),
                "file_header_hex": file_header.hex(),
                "file_header_format": header_format,
            }
        )
        evidence["sample_summary"] = _netcdf_metadata(sample_path)
    except Exception as error:
        evidence.update(
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "response_bytes": downloaded,
            }
        )
    finally:
        sample_path.unlink(missing_ok=True)
        evidence["request_elapsed_seconds"] = round(time.perf_counter() - started, 3)
        evidence["sample_deleted"] = not sample_path.exists()
        proof_dir.mkdir(parents=True, exist_ok=True)
        proof_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if created_sample_dir and not any(sample_dir.iterdir()):
            sample_dir.rmdir()

    print(
        json.dumps(
            {
                "http_status": evidence.get("http_status"),
                "valid_date": valid_date,
                "response_bytes": downloaded,
                "sample_summary": evidence.get("sample_summary"),
                "sample_deleted": evidence.get("sample_deleted"),
                "evidence": proof_path.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=True,
        )
    )
    if "sample_summary" not in evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
