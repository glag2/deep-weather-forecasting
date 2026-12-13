# Scarica un pilot Meteosat ufficiale EUMETSAT e registra peso e metadati.
# ATTENZIONE: MSG HRSEVIRI non copre gennaio 2002; quel mese richiede un prodotto MFG distinto.
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLECTION = "EO:EUM:DAT:MSG:HRSEVIRI"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "datasets" / "raw_meteosat_pilot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--start", required=True, help="UTC YYYY-MM-DD o YYYY-MM-DDTHH:MM:SS")
    parser.add_argument("--end", required=True, help="UTC YYYY-MM-DD o YYYY-MM-DDTHH:MM:SS")
    parser.add_argument("--max-products", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--key-env", default="EUMETSAT_CONSUMER_KEY")
    parser.add_argument("--secret-env", default="EUMETSAT_CONSUMER_SECRET")
    return parser.parse_args()


def parse_time(value: str) -> datetime:
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    return instant.astimezone(UTC)


def product_id(product: object, index: int) -> str:
    value = getattr(product, "id", None) or getattr(product, "identifier", None)
    return str(value or f"product_{index:04d}")


def read_credential(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    dotenv = PROJECT_ROOT / ".env"
    if not dotenv.exists():
        return None
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        key, separator, candidate = line.partition("=")
        if separator and key.strip() == name:
            return candidate.strip().strip(chr(34)).strip(chr(39))
    return None


def main() -> None:
    args = parse_args()
    if args.max_products not in range(1, 101):
        raise SystemExit("--max-products deve essere compreso fra 1 e 100.")
    start = parse_time(args.start)
    end = parse_time(args.end)
    if not start.__lt__(end):
        raise SystemExit("--start deve precedere --end.")
    key = read_credential(args.key_env)
    secret = read_credential(args.secret_env)
    if not key or not secret:
        raise SystemExit(
            f"Credenziali mancanti. Impostare {args.key_env} e {args.secret_env} nel terminale."
        )
    try:
        import eumdac
    except ImportError as error:
        raise SystemExit(
            "Manca eumdac. Installare il client ufficiale EUMETSAT prima di eseguire il pilot."
        ) from error

    token = eumdac.AccessToken((key, secret), cache=False)
    store = eumdac.DataStore(token)
    collection = store.get_collection(args.collection)
    results = collection.search(dtstart=start, dtend=end)

    products = []
    for product in results:
        products.append(product)
        if len(products) >= args.max_products:
            break
    print(f"Collezione: {args.collection}")
    print(f"Intervallo UTC: {start.isoformat()} - {end.isoformat()}")
    print(f"Prodotti trovati: {len(products)}")
    for index, product in enumerate(products, start=1):
        print(f"  {index}: {product_id(product, index)}")
    if not products:
        raise SystemExit(
            "Nessun prodotto trovato. Gennaio 2002 precede MSG HRSEVIRI: provare un prodotto MFG."
        )
    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, product in enumerate(products, start=1):
        identifier = product_id(product, index)
        destination = args.output_dir / f"{identifier}.native"
        digest = hashlib.sha256()
        size_bytes = 0
        with product.open() as source, destination.open("wb") as target:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                digest.update(chunk)
                size_bytes += len(chunk)
        manifest.append(
            {
                "collection": args.collection,
                "product_id": identifier,
                "path": str(destination),
                "size_bytes": size_bytes,
                "sha256": digest.hexdigest(),
                "start_utc": start.isoformat(),
                "end_utc": end.isoformat(),
            }
        )
        print(f"Scaricato {destination.name}: {size_bytes / 1e6:.1f} MB")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
