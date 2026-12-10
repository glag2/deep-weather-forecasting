"""Scarica e verifica l'archivio IFS senza ingerirlo nello store ERA5.

Esempi:
    python scripts/archivio_operativo.py --date 2026-09-20 --hours 0 6 12 18 --dry-run
    python scripts/archivio_operativo.py --date 2026-09-20 --hours 0 --steps 0
    python scripts/archivio_operativo.py --date 2026-09-20 --steps 0 3 6
    python scripts/archivio_operativo.py --date 2026-12-20 \
        --root datasets/operational_archive_globale --fields u250 v250 z250 u500 v500 z850

Un indice gia' su disco si riusa solo se si legge e ha tutti i campi chiesti: se no va da parte
(`<nome>.incompleto-<UTC>`, non si cancella) e si riscarica, anche dal mirror AWS.

Lo script non attiva attivita' pianificate e non modifica le configurazioni di training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from dwf.data.operational import (
    ANALYSIS_FIELDS,
    EXTENSION_FIELDS,
    GLOBAL_FIELDS,
    OPERATIONAL_PC_ROOT,
    SOURCE_ROOTS,
    OperationalRun,
    alternative_fields_used,
    byte_range,
    forecast_steps,
    has_hourly_forecast_steps,
    missing_analysis_fields,
    read_index,
    selected_analysis_bytes,
    selected_analysis_entries,
    stream_for_run,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "operational_archive"
COPIA_PC = OPERATIONAL_PC_ROOT
HOST_PC = urlsplit(OPERATIONAL_PC_ROOT).hostname
TOKEN_PC = "https://planetarycomputer.microsoft.com/api/sas/v1/token/ai4edataeuwest/ecmwf"
ANTICIPO_TOKEN = timedelta(minutes=10)


class FirmaPC:
    """Token SAS anonimo della copia del Planetary Computer, chiesto di nuovo poco prima che
    scada (o subito, con `rinnova`)."""

    def __init__(self) -> None:
        self._token = ""
        self._scadenza = datetime.min.replace(tzinfo=UTC)
        self._lucchetto = threading.Lock()

    def __call__(self, rinnova: bool = False) -> str:
        with self._lucchetto:
            if rinnova or datetime.now(UTC) + ANTICIPO_TOKEN >= self._scadenza:
                richiesta = Request(
                    TOKEN_PC, headers={"User-Agent": "deep-weather-forecasting/operational"}
                )
                with open_with_retry(richiesta) as risposta:
                    dati = json.load(risposta)
                self._token = str(dati["token"])
                self._scadenza = datetime.fromisoformat(dati["msft:expiry"])
            return self._token


_FIRMA_PC = FirmaPC()


def firma_pc(url: str, rinnova: bool = False) -> str:
    """L'URL con il token SAS in coda se punta alla copia del Planetary Computer, altrimenti
    invariato; un token gia' presente si sostituisce."""
    parti = urlsplit(url)
    if parti.hostname != HOST_PC:
        return url
    return urlunsplit(parti._replace(query=_FIRMA_PC(rinnova)))


def open_with_retry(request: Request):
    """Apre una URL riprovando gli errori transitori del mirror S3.

    Verso la copia del Planetary Computer firma l'URL; un 403 li' e' un token scaduto e si
    riprova una volta con un token nuovo.
    """
    request.full_url = firma_pc(request.full_url)
    token_rinnovato = False
    for attempt in range(4):
        try:
            return urlopen(request, timeout=180)
        except HTTPError as error:
            if error.code == 403 and urlsplit(request.full_url).hostname == HOST_PC:
                if token_rinnovato:
                    raise
                error.close()
                request.full_url = firma_pc(request.full_url, rinnova=True)
                token_rinnovato = True
                continue
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry_after = error.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else float(2**attempt)
            except ValueError:
                delay = float(2**attempt)
            error.close()
            time.sleep(delay)
        except (URLError, ConnectionError, TimeoutError):
            # Connessione chiusa o scaduta senza risposta: con la linea satura capita anche
            # al servizio del token, e un giorno intero non va perso per questo.
            if attempt == 3:
                raise
            time.sleep(5.0 * 2**attempt)
    raise RuntimeError("Risposta HTTP assente dopo i tentativi consentiti")


def download_atomic(url: str, target: Path) -> int:
    """Scarica un file con controllo della dimensione e rinomina atomica."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return target.stat().st_size

    with tempfile.NamedTemporaryFile(
        mode="wb", dir=target.parent, prefix=f"{target.name}.", suffix=".part", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            request = Request(url, headers={"User-Agent": "deep-weather-forecasting/operational"})
            with open_with_retry(request) as response:
                expected = response.headers.get("Content-Length")
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
            size = temporary.tell()
            if expected is not None and size != int(expected):
                raise RuntimeError(f"Dimensione inattesa per {url}: {size} != {expected}")
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(target)
    return size


def set_aside_incomplete(index_path: Path) -> Path:
    """Mette da parte un indice incompleto senza cancellarlo; se c'e' gia' una copia identica
    basta quella, cosi' i tentativi orari non accumulano doppioni."""
    digest = sha256_file(index_path)
    for kept in sorted(index_path.parent.glob(f"{index_path.name}.incompleto-*")):
        if sha256_file(kept) == digest:
            index_path.unlink()
            return kept
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    kept = index_path.with_name(f"{index_path.name}.incompleto-{stamp}")
    index_path.replace(kept)
    return kept


def download_index(
    url: str, target: Path, step_hours: int, fields: tuple[str, ...] | None
) -> tuple[int, tuple, tuple[str, ...]]:
    """Byte e voci dell'indice della corsa, con i campi chiesti che mancano.

    Una copia gia' su disco vale solo se si legge e ha tutti i campi: ECMWF puo' pubblicare prima
    un indice incompleto (30/11/2026 18z: `sd` al posto di `sf`) e riusarlo farebbe fallire ogni
    tentativo, anche dal mirror AWS. Se no va da parte (`set_aside_incomplete`) e si riscarica;
    anche un indice appena scaricato senza tutti i campi va da parte, cosi' il tentativo dopo lo
    richiede di nuovo.
    """
    if target.exists() and target.stat().st_size > 0:
        try:
            entries = read_index(target)
            missing = missing_analysis_fields(entries, step_hours, fields)
            problem = f"mancano {', '.join(missing)}" if missing else ""
        except ValueError as error:
            problem = f"illeggibile: {error}"
        if not problem:
            return target.stat().st_size, entries, ()
        kept = set_aside_incomplete(target)
        print(f"  indice salvato non valido ({problem}): messo da parte in {kept.name}", flush=True)
    size = download_atomic(url, target)
    entries = read_index(target)
    missing = missing_analysis_fields(entries, step_hours, fields)
    if missing:
        kept = set_aside_incomplete(target)
        print(f"  indice scaricato senza {', '.join(missing)}: messo da parte in {kept.name}")
    return size, entries, missing


def download_selected_atomic(
    url: str,
    entries: tuple,
    target: Path,
    step_hours: int,
    fields: tuple[str, ...] | None = None,
) -> int:
    """Concatena i soli messaggi selezionati usando richieste HTTP Range."""
    selected = selected_analysis_entries(entries, step_hours, fields)
    expected_size = selected_analysis_bytes(entries, step_hours, fields)
    if target.exists() and target.stat().st_size == expected_size:
        return expected_size

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=target.parent, prefix=f"{target.name}.", suffix=".part", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            for entry in selected:
                range_start, range_end = byte_range(entry)
                request = Request(
                    url,
                    headers={
                        "Range": f"bytes={range_start}-{range_end}",
                        "User-Agent": "deep-weather-forecasting/operational",
                    },
                )
                with open_with_retry(request) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"Server non ha rispettato Range {range_start}-{range_end}: "
                            f"HTTP {response.status}"
                        )
                    content_range = response.headers.get("Content-Range", "")
                    expected_range = f"bytes {range_start}-{range_end}/"
                    if not content_range.startswith(expected_range):
                        raise RuntimeError(
                            f"Content-Range inatteso: {content_range!r}, atteso {expected_range!r}"
                        )
                    before = temporary.tell()
                    while chunk := response.read(1024 * 1024):
                        temporary.write(chunk)
                    received = temporary.tell() - before
                    if received != entry.length:
                        raise RuntimeError(
                            f"Messaggio incompleto: {received} != {entry.length} byte"
                        )
            if temporary.tell() != expected_size:
                raise RuntimeError(
                    f"Archivio selettivo incompleto: {temporary.tell()} != {expected_size} byte"
                )
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(target)
    return expected_size


def load_manifest(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Calcola il digest SHA-256 di un file locale."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        temporary.replace(path)
    except PermissionError:
        # OneDrive o l'antivirus tengono il file un attimo (WinError 5 nel raccoglitore il 23/10 e
        # il 19/11). Import solo qui: dwf.data.features porta polars e scipy anche nei processi
        # che importano questo modulo (raccogli_operativo.py).
        from dwf.data.features import ritenta_se_bloccato

        ritenta_se_bloccato(temporary.replace)(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--fino", type=date.fromisoformat,
        help="Ultima data inclusa: archivia l'intervallo, saltando corse assenti o incomplete",
    )
    parser.add_argument("--hours", type=int, nargs="+", default=[0, 6, 12, 18])
    parser.add_argument("--steps", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--fields",
        nargs="+",
        choices=sorted({*ANALYSIS_FIELDS, *EXTENSION_FIELDS, *GLOBAL_FIELDS}),
        help="Solo questi canali (di default i 15 ingressi di H; i campi in quota e quelli della "
        "griglia globale solo se chiesti)",
    )
    parser.add_argument("--stream", choices=("oper", "scda"))
    parser.add_argument("--source", choices=tuple(SOURCE_ROOTS), default="aws")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_hours(hours: list[int]) -> list[int]:
    valid = sorted(set(hours))
    if any(hour not in (0, 6, 12, 18) for hour in valid):
        raise ValueError(f"Ore run non supportate: {valid}")
    return valid


def main() -> None:
    args = parse_args()
    hours = validate_hours(args.hours)
    steps = sorted(set(args.steps))
    if any(step < 0 for step in steps):
        raise ValueError(f"Passi negativi: {steps}")
    if args.fino is None:
        archive_date(args, args.date, hours, steps)
        return
    if args.fino < args.date:
        raise ValueError("--fino precede --date")
    skipped = 0
    for offset in range((args.fino - args.date).days + 1):
        current = args.date + timedelta(days=offset)
        try:
            archive_date(args, current, hours, steps)
        except (HTTPError, URLError, ConnectionError, TimeoutError, RuntimeError) as error:
            skipped += 1
            print(f"  saltata {current.isoformat()}: {error}", flush=True)
    print(f"intervallo completato, date con almeno una corsa saltata: {skipped}")


def archive_date(
    args: argparse.Namespace, run_date: date, hours: list[int], steps: list[int]
) -> None:
    manifest_path = args.root / "manifest.json"
    manifest = load_manifest(manifest_path)
    fields = tuple(args.fields) if args.fields else None
    for hour in hours:
        for step in steps:
            stream = args.stream or stream_for_run(run_date, hour)
            run = OperationalRun(run_date, hour, step, stream, args.source)
            run_dir = args.root / run.date_token / f"{hour:02d}z"
            index_path = run_dir / f"{run.stem}.index"
            grib_path = run_dir / f"{run.stem}.selected.grib2"
            print(f"data={run_date.isoformat()} ora={hour:02d} step={step}", flush=True)
            print(f"  indice={run.index_url}")
            print(f"  grib={run.grib_url}")
            if args.dry_run:
                continue

            index_size, entries, missing = download_index(run.index_url, index_path, step, fields)
            if missing:
                raise RuntimeError(f"Campi mancanti: {', '.join(missing)}")
            grib_size = download_selected_atomic(run.grib_url, entries, grib_path, step, fields)
            record_key = f"{run.date_token}/{hour:02d}z/{step}h"
            previous = manifest.get(record_key, {})
            record = {
                "date": run_date.isoformat(),
                "hour": hour,
                "step_hours": step,
                "stream": stream,
                "source": args.source,
                "index": str(index_path),
                "index_bytes": index_size,
                "index_sha256": sha256_file(index_path),
                "grib": str(grib_path),
                "grib_bytes": grib_size,
                "grib_sha256": sha256_file(grib_path),
                "selected_fields": list(fields or ANALYSIS_FIELDS),
                "verification": "verifica_grib_pendente",
                "analysis_fields_missing": list(missing),
                "alternative_fields": list(alternative_fields_used(entries, step, fields)),
                "tp_steps": list(forecast_steps(entries, "tp")),
                "sf_steps": list(forecast_steps(entries, "sf")),
                "hourly_accumulation_available": {
                    "tp": has_hourly_forecast_steps(entries, "tp"),
                    "sf": has_hourly_forecast_steps(entries, "sf"),
                },
                "recorded_at": previous.get("recorded_at", datetime.now(UTC).isoformat()),
            }
            if manifest.get(record_key) != record:
                manifest[record_key] = record
                write_manifest(manifest_path, manifest)
            print(f"  salvati: indice={index_size} B grib={grib_size} B")


if __name__ == "__main__":
    with registra_esecuzione("archivio_operativo"):
        main()
