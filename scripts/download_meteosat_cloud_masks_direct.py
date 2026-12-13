"""Scarica le cloud mask MSG full-disc ai quattro orari ERA5."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "EO:EUM:DAT:MSG:CLM"
DEFAULT_START = date(2009, 1, 1)
DEFAULT_END = date(2026, 8, 15)
DEFAULT_OUTPUT_DIR = ROOT / "datasets" / "raw_meteosat_clm_full"


def read_credential(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    dotenv = ROOT / ".env"
    if not dotenv.exists():
        return None
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        key, separator, candidate = line.partition("=")
        if separator and key.strip() == name:
            return candidate.strip().strip('"').strip("'")
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    parser.add_argument("--slot-hours", type=int, nargs="+", default=[0, 6, 12, 18])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-source-offset-minutes", type=int, default=45)
    parser.add_argument("--max-imputation-offset-minutes", type=int, default=360)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--key-env", default="EUMETSAT_CONSUMER_KEY")
    parser.add_argument("--secret-env", default="EUMETSAT_CONSUMER_SECRET")
    return parser.parse_args()


def target_key(target: datetime) -> str:
    return target.strftime("%Y%m%dT%H%MZ")


def target_times(start: date, end: date, hours: list[int]) -> list[datetime]:
    targets: list[datetime] = []
    current = start
    while current <= end:
        for hour in sorted(hours):
            targets.append(datetime(current.year, current.month, current.day, hour, tzinfo=UTC))
        current += timedelta(days=1)
    return targets


def manifest_path(output_dir: Path) -> Path:
    return output_dir / "manifest.jsonl"


def completed_targets(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            output = Path(record.get("path", ""))
            if record.get("status") == "unavailable" or (
                record.get("status") == "downloaded"
                and output.is_file()
                and output.stat().st_size == record.get("size_bytes")
            ):
                completed.add(record["target_utc"])
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return completed


def append_manifest(path: Path, record: dict[str, object], lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def product_identifier(product: object) -> str:
    for attribute in ("id", "identifier", "product_id"):
        value = getattr(product, attribute, None)
        if value:
            return str(value)
    value = str(product)
    if value and not value.startswith("<"):
        return value
    return "unknown"


def product_time(product: object) -> datetime:
    identifier = product_identifier(product)
    match = re.search(r"(?<!\d)(\d{14})(?!\d)", identifier)
    if not match:
        raise RuntimeError(f"Timestamp assente nell'identificativo {identifier!r}.")
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S").replace(tzinfo=UTC)


def select_product(
    collection: object,
    target: datetime,
    max_source_offset: timedelta,
) -> tuple[object | None, datetime | None, str]:
    products = list(
        collection.search(
            dtstart=target - max_source_offset,
            dtend=target + max_source_offset,
        )
    )
    candidates = [
        (abs(product_time(product) - target), product, product_time(product))
        for product in products
    ]
    if not candidates:
        return None, None, "unavailable"
    _, product, source_time = min(candidates, key=lambda candidate: candidate[0])
    return product, source_time, "nearest"


def select_past_product(
    collection: object,
    target: datetime,
    max_imputation_offset: timedelta,
) -> tuple[object | None, datetime | None]:
    products = list(
        collection.search(
            dtstart=target - max_imputation_offset,
            dtend=target,
        )
    )
    candidates = [
        (product_time(product), product) for product in products if product_time(product) <= target
    ]
    if not candidates:
        return None, None
    source_time, product = max(candidates, key=lambda candidate: candidate[0])
    return product, source_time


def download_target(
    collection: object,
    target: datetime,
    output_dir: Path,
    max_retries: int,
    max_source_offset: timedelta,
    max_imputation_offset: timedelta,
) -> dict[str, object]:
    destination_dir = output_dir / f"{target.year:04d}" / f"{target.month:02d}"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"clm_full_{target_key(target)}.zip"
    temporary = destination.with_suffix(".zip.part")
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            product, source_time, source_kind = select_product(
                collection, target, max_source_offset
            )
            if product is None or source_time is None:
                product, source_time = select_past_product(
                    collection, target, max_imputation_offset
                )
                source_kind = "forward_fill"
            if product is None or source_time is None:
                return {
                    "status": "unavailable",
                    "target_utc": target_key(target),
                    "collection": COLLECTION,
                    "max_source_offset_minutes": int(max_source_offset.total_seconds() / 60),
                    "max_imputation_offset_minutes": int(
                        max_imputation_offset.total_seconds() / 60
                    ),
                }
            digest = hashlib.sha256()
            size_bytes = 0
            with product.open() as source, temporary.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size_bytes += len(chunk)
            temporary.replace(destination)
            return {
                "status": "downloaded",
                "target_utc": target_key(target),
                "source_utc": target_key(source_time),
                "source_offset_minutes": int((source_time - target).total_seconds() / 60),
                "source_kind": source_kind,
                "imputed": source_kind == "forward_fill",
                "collection": COLLECTION,
                "product_id": product_identifier(product),
                "path": str(destination),
                "size_bytes": size_bytes,
                "sha256": digest.hexdigest(),
            }
        except Exception as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(60.0, 5.0 * attempt))
    raise RuntimeError(f"{target_key(target)}: {last_error}")


def validate_args(args: argparse.Namespace) -> None:
    if args.start > args.end:
        raise SystemExit("--start deve precedere o coincidere con --end.")
    if not args.slot_hours or any(hour not in range(24) for hour in args.slot_hours):
        raise SystemExit("--slot-hours deve contenere ore comprese fra 0 e 23.")
    if len(set(args.slot_hours)) != len(args.slot_hours):
        raise SystemExit("--slot-hours non puo contenere duplicati.")
    if not 1 <= args.workers <= 8:
        raise SystemExit("--workers deve essere compreso fra 1 e 8.")
    if args.max_retries < 1:
        raise SystemExit("--max-retries deve essere positivo.")
    if not 1 <= args.max_source_offset_minutes <= 90:
        raise SystemExit("--max-source-offset-minutes deve essere compreso fra 1 e 90.")
    if not args.max_source_offset_minutes <= args.max_imputation_offset_minutes <= 360:
        raise SystemExit(
            "--max-imputation-offset-minutes deve essere compreso fra l'offset sorgente e 360."
        )
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit deve essere positivo.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    targets = target_times(args.start, args.end, args.slot_hours)
    if args.limit:
        targets = targets[: args.limit]
    print(f"Target pianificati: {len(targets)}", flush=True)
    print(f"Stima raw full-disc: circa {len(targets) * 0.55 / 1000:.1f} GB", flush=True)
    if args.dry_run:
        return

    key = read_credential(args.key_env)
    secret = read_credential(args.secret_env)
    if not key or not secret:
        raise SystemExit(f"Credenziali mancanti: {args.key_env} e {args.secret_env}.")
    import eumdac

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_path(args.output_dir)
    completed = completed_targets(manifest)
    pending = [target for target in targets if target_key(target) not in completed]
    print(f"Gia completi: {len(targets) - len(pending)}; da scaricare: {len(pending)}", flush=True)
    if not pending:
        return

    token = eumdac.AccessToken((key, secret), cache=False)
    collection = eumdac.DataStore(token).get_collection(COLLECTION)
    manifest_lock = threading.Lock()
    progress_lock = threading.Lock()
    progress = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_target,
                collection,
                target,
                args.output_dir,
                args.max_retries,
                timedelta(minutes=args.max_source_offset_minutes),
                timedelta(minutes=args.max_imputation_offset_minutes),
            ): target
            for target in pending
        }
        for future in as_completed(futures):
            target = futures[future]
            with progress_lock:
                progress += 1
                current = progress
            try:
                record = future.result()
                append_manifest(manifest, record, manifest_lock)
                if record["status"] == "unavailable":
                    print(
                        f"[{current}/{len(pending)}] indisponibile {record['target_utc']}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{current}/{len(pending)}] scaricato {record['target_utc']}: "
                            f"{record['size_bytes']} byte",
                        flush=True,
                    )
            except Exception as error:
                append_manifest(
                    manifest,
                    {
                        "status": "failed",
                        "target_utc": target_key(target),
                        "error": str(error),
                    },
                    manifest_lock,
                )
                print(
                    f"[{current}/{len(pending)}] fallito {target_key(target)}: {error}", flush=True
                )


if __name__ == "__main__":
    main()
