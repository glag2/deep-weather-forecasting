"""Scarica cloud mask MSG ritagliate sul dominio ERA5 tramite EUMETSAT Data Tailor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "EO:EUM:DAT:MSG:CLM"
ROI_NSWE = [75.0, 10.0, -40.0, 60.0]
DEFAULT_START = date(2009, 1, 1)
DEFAULT_END = date(2026, 8, 15)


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
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "datasets" / "raw_meteosat_clm_era5"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--job-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--key-env", default="EUMETSAT_CONSUMER_KEY")
    parser.add_argument("--secret-env", default="EUMETSAT_CONSUMER_SECRET")
    return parser.parse_args()


def target_key(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%MZ")


def target_times(start: date, end: date, hours: list[int]):
    current = start
    while current <= end:
        for hour in sorted(hours):
            yield datetime(current.year, current.month, current.day, hour, tzinfo=UTC)
        current += timedelta(days=1)


def append_manifest(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def completed_targets(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            output = Path(record.get("path", ""))
            if (
                record.get("status") == "downloaded"
                and output.is_file()
                and output.stat().st_size == record.get("size_bytes")
            ):
                completed.add(record["target_utc"])
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return completed


def product_id(product: object) -> str:
    for attribute in ("id", "identifier", "product_id"):
        value = getattr(product, attribute, None)
        if value:
            return str(value)
    value = str(product)
    if value and not value.startswith("<"):
        return value
    raise RuntimeError("EUMDAC non ha esposto l'identificativo del prodotto.")


def select_product(collection: object, target: datetime) -> object:
    products = list(collection.search(dtstart=target - timedelta(minutes=1), dtend=target))
    if len(products) != 1:
        raise RuntimeError(
            f"Atteso un solo prodotto per {target.isoformat()}, trovati {len(products)}."
        )
    return products[0]


def wait_for_done(customisation: object, poll_seconds: float, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        status = str(customisation.status).upper()
        if status == "DONE":
            return
        if status in {"FAILED", "KILLED", "ERROR"}:
            raise RuntimeError(f"Data Tailor ha restituito lo stato {status}.")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Job non completato entro {timeout_seconds:.0f} secondi.")
        time.sleep(poll_seconds)


def write_output(customisation: object, destination: Path) -> tuple[int, str]:
    outputs = list(customisation.outputs)
    if len(outputs) != 1:
        raise RuntimeError(f"Il job ha generato {len(outputs)} output invece di uno.")
    temporary = destination.with_suffix(".zip.part")
    digest = hashlib.sha256()
    size = 0
    try:
        with customisation.stream_output(outputs[0]) as source, temporary.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def download_one(
    collection: object,
    datatailor: object,
    chain: object,
    target: datetime,
    output_dir: Path,
    poll_seconds: float,
    timeout_seconds: float,
) -> dict[str, object]:
    product = select_product(collection, target)
    destination_dir = output_dir / f"{target.year:04d}" / f"{target.month:02d}"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"clm_era5_{target_key(target)}.zip"
    customisation = datatailor.new_customisation(product, chain=chain)
    job_id = str(customisation)
    try:
        wait_for_done(customisation, poll_seconds, timeout_seconds)
        size, checksum = write_output(customisation, destination)
    finally:
        try:
            customisation.delete()
        except Exception as error:
            print(f"Avviso: cleanup job {job_id} fallito: {error}")
    return {
        "status": "downloaded",
        "target_utc": target_key(target),
        "collection": COLLECTION,
        "product_id": product_id(product),
        "job_id": job_id,
        "roi_nswe": ROI_NSWE,
        "path": str(destination),
        "size_bytes": size,
        "sha256": checksum,
    }


def main() -> None:
    args = parse_args()
    if args.start > args.end:
        raise SystemExit("--start deve precedere o coincidere con --end.")
    if (
        not args.slot_hours
        or any(hour not in range(24) for hour in args.slot_hours)
        or len(set(args.slot_hours)) != len(args.slot_hours)
    ):
        raise SystemExit("--slot-hours deve contenere ore distinte comprese fra 0 e 23.")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit deve essere positivo.")
    if args.max_retries < 1 or args.poll_seconds <= 0 or args.job_timeout_seconds <= 0:
        raise SystemExit("Retry, polling e timeout devono essere positivi.")

    targets = list(target_times(args.start, args.end, args.slot_hours))
    if args.limit:
        targets = targets[: args.limit]
    print(f"Target pianificati: {len(targets)}")
    print(f"Dominio ERA5 NSWE: {ROI_NSWE}")
    print(f"Stima conservativa file compressi: {len(targets) * 0.55 / 1000:.1f} GB")
    if args.dry_run:
        return

    key = read_credential(args.key_env)
    secret = read_credential(args.secret_env)
    if not key or not secret:
        raise SystemExit(f"Credenziali mancanti: {args.key_env} e {args.secret_env}.")
    import eumdac

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    completed = completed_targets(manifest)
    token = eumdac.AccessToken((key, secret), cache=False)
    collection = eumdac.DataStore(token).get_collection(COLLECTION)
    datatailor = eumdac.DataTailor(token)
    chain = eumdac.tailor_models.Chain(
        product="MSGCLMK",
        format="geotiff",
        projection="geographic",
        roi={"NSWE": ROI_NSWE},
        compression={"format": "zip"},
    )

    for index, target in enumerate(targets, start=1):
        key = target_key(target)
        if key in completed:
            print(f"[{index}/{len(targets)}] gia presente {key}")
            continue
        for attempt in range(1, args.max_retries + 1):
            try:
                record = download_one(
                    collection,
                    datatailor,
                    chain,
                    target,
                    args.output_dir,
                    args.poll_seconds,
                    args.job_timeout_seconds,
                )
                append_manifest(manifest, record)
                print(f"[{index}/{len(targets)}] scaricato {key}: {record['size_bytes']} byte")
                break
            except Exception as error:
                print(
                    f"[{index}/{len(targets)}] tentativo {attempt}/{args.max_retries} fallito per "
                        f"{key}: {error}"
                )
                if attempt == args.max_retries:
                    append_manifest(
                        manifest, {"status": "failed", "target_utc": key, "error": str(error)}
                    )
                else:
                    time.sleep(min(60.0, 5.0 * attempt))


if __name__ == "__main__":
    main()
