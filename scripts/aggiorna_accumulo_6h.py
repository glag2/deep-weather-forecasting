"""Scarica e sostituisce tp/sf ERA5 con finestre di 6 ore, un mese alla volta.

Il nuovo store parte da una copia con hardlink dello store ERA5 esistente: i dati diversi
restano condivisi sul disco, mentre i chunk tp/sf vengono riscritti. Il CDS riceve una
richiesta per blocco di `YEARS_PER_REQUEST` anni (l'attesa in coda e' per richiesta, di ore),
divisa poi in GRIB mensili per istante valido. Il GRIB di un mese resta finche' non e' stato
scritto il mese dopo, che ne legge l'ultima ora; poi si cancella.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import zarr

from dwf.config import Config
from dwf.data.download import (
    DownloadTask,
    build_payload,
    dataset_for,
    make_client,
    recupera_con_ripresa,
    run_task,
)
from dwf.data.ingest import read_accumulated, slot_positions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACCUMULATED_VARIABLES = ("total_precipitation", "snowfall")
SOURCE_STORE_NAME = "era5_slots_g_4slot.zarr"
TARGET_STORE_NAME = "era5_slots_g_6h.zarr"
RAW_SUBDIR = "raw_accum_6h"
MANIFEST_NAME = "accumulated_6h_manifest.json"
# Un anno costa 17.520 sul limite CDS di 121.000 (10/12/2026). Tre anni sono ~10 GB di GRIB:
# un errore che rimanda la richiesta in coda costa ancora poco.
YEARS_PER_REQUEST = 3


def month_range(start: date, end: date) -> list[tuple[int, int]]:
    return [
        (year, month)
        for year in range(start.year, end.year + 1)
        for month in range(1, 13)
        if (year, month) >= (start.year, start.month) and (year, month) <= (end.year, end.month)
    ]


def month_days(year: int, month: int, start: date, end: date) -> tuple[int, ...]:
    first = max(date(year, month, 1), start)
    last = min(date(year, month, calendar.monthrange(year, month)[1]), end)
    if first > last:
        return ()
    return tuple(range(first.day, last.day + 1))


def previous_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def build_config(base: Config, raw_subdir: str) -> Config:
    data = base.model_dump()
    data["time"].update(accum_window_hours=6, accum_alignment="precedente")
    data["variables"]["accumulated"] = list(ACCUMULATED_VARIABLES)
    data["paths"]["raw_subdir"] = raw_subdir
    data["paths"]["zarr_name"] = TARGET_STORE_NAME
    data["paths"]["models_subdir"] = "accumulated_6h"
    return Config.model_validate(data)


def clone_store_with_shared_chunks(source: Path, target: Path) -> None:
    """Completa la copia con hardlink: i file gia' presenti restano, i mancanti si aggiungono.

    Una copia interrotta lasciava cartelle vuote che zarr legge come NaN senza errori; per questo
    non basta che la destinazione esista.
    """
    if not source.exists():
        raise FileNotFoundError(f"Store sorgente assente: {source}")
    target.mkdir(parents=True, exist_ok=True)
    replaced = {"tp", "sf"}
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        metadati = path.name in {".zarray", ".zattrs"}
        if relative.parts and relative.parts[0] in replaced and not metadati:
            continue
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.parts and relative.parts[0] in replaced:
            shutil.copy2(path, destination)
        else:
            os.link(path, destination)


def task_for(config: Config, year: int, month: int, days: tuple[int, ...]) -> DownloadTask:
    return DownloadTask(
        kind="accumulated",
        variables=ACCUMULATED_VARIABLES,
        hours=tuple(config.time.hourly_hours),
        year=year,
        month=month,
        target=config.raw_dir / f"accumulated_{year:04d}-{month:02d}.grib",
        days=days,
    )


def month_file(config: Config, year: int, month: int) -> Path:
    return config.raw_dir / f"accumulated_{year:04d}-{month:02d}.grib"


def months_to_prefetch(
    config: Config, year: int, months: list[tuple[int, int]], manifest: dict[str, dict[str, object]]
) -> list[int]:
    """Mesi dell'anno da chiedere: quelli da scrivere senza GRIB, piu' il mese prima del primo
    se nello stesso anno e senza GRIB (ne serve l'ultima ora)."""
    da_scrivere = [
        month
        for anno, month in months
        if anno == year and f"{anno:04d}-{month:02d}" not in manifest
    ]
    if not da_scrivere:
        return []
    candidati = set(da_scrivere)
    if da_scrivere[0] > 1:
        candidati.add(da_scrivere[0] - 1)
    return sorted(month for month in candidati if not month_file(config, year, month).exists())


def block_to_prefetch(
    config: Config,
    year: int,
    months: list[tuple[int, int]],
    manifest: dict[str, dict[str, object]],
    years_per_request: int = YEARS_PER_REQUEST,
) -> tuple[list[int], list[int]]:
    """Anni e mesi della prossima richiesta, a partire da `year`.

    Il CDS chiede il prodotto cartesiano di anni e mesi: un anno entra nel blocco solo se gli
    mancano gli stessi mesi del primo, cosi' non si scarica nulla che non serva.
    """
    da_chiedere = months_to_prefetch(config, year, months, manifest)
    if not da_chiedere:
        return [], []
    anni = [year]
    while len(anni) < years_per_request:
        successivo = anni[-1] + 1
        if months_to_prefetch(config, successivo, months, manifest) != da_chiedere:
            break
        anni.append(successivo)
    return anni, da_chiedere


def split_by_valid_month(source: Path, config: Config) -> list[Path]:
    """Divide un GRIB in un file per mese dell'istante valido, senza ricodificare i messaggi.

    Si divide per istante valido e non per data di riferimento: le cumulate ERA5 dell'ora 00 del
    primo giorno sono codificate come previsione partita il giorno prima.
    """
    import eccodes

    destinazioni: dict[str, Path] = {}
    aperti: dict[str, object] = {}
    try:
        with source.open("rb") as grezzo:
            while (messaggio := eccodes.codes_grib_new_from_file(grezzo)) is not None:
                try:
                    data = f"{eccodes.codes_get(messaggio, 'validityDate'):08d}"
                    chiave = f"{data[:4]}-{data[4:6]}"
                    if chiave not in aperti:
                        destinazioni[chiave] = config.raw_dir / f"accumulated_{chiave}.grib.partial"
                        aperti[chiave] = destinazioni[chiave].open("wb")
                    aperti[chiave].write(eccodes.codes_get_message(messaggio))
                finally:
                    eccodes.codes_release(messaggio)
    finally:
        for file in aperti.values():
            file.close()
    finali = []
    for _, parziale in sorted(destinazioni.items()):
        finale = parziale.with_suffix("")
        parziale.replace(finale)
        finali.append(finale)
    return finali


def prefetch_block(
    config: Config,
    client: object,
    years: list[int],
    months: list[int],
    retries: int,
    backoff: float,
) -> None:
    """Una sola richiesta CDS per i mesi dati degli anni dati, poi divisa in GRIB mensili."""
    primo = task_for(config, years[0], months[0], tuple(range(1, 32)))
    payload = build_payload(primo, config)
    payload["year"] = [f"{year:04d}" for year in years]
    payload["month"] = [f"{month:02d}" for month in months]
    dataset = dataset_for(primo)
    nome = f"{years[0]:04d}" if len(years) == 1 else f"{years[0]:04d}_{years[-1]:04d}"
    target = config.raw_dir / f"accumulated_{nome}.grib"
    staging = target.with_suffix(target.suffix + ".partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            if not target.exists():
                recupera_con_ripresa(client, dataset, payload, staging)
                staging.replace(target)
            break
        except Exception as errore:  # il client CDS solleva Exception generiche
            # Il parziale resta: il prossimo tentativo lo riprende se il risultato e' lo stesso.
            if attempt == retries:
                raise RuntimeError(f"accumulated {nome}: {errore}") from errore
            time.sleep(backoff * attempt)
    scritti = split_by_valid_month(target, config)
    attesi = {month_file(config, year, month) for year in years for month in months}
    mancanti = sorted(str(percorso.name) for percorso in attesi - set(scritti))
    if mancanti:
        raise RuntimeError(f"accumulated {nome}: mesi assenti dal GRIB del blocco: {mancanti}")
    target.unlink()
    print(f"accumulated {nome}: {len(years) * len(months)} mesi in una richiesta", flush=True)


def delete_grib(path: Path) -> None:
    """Cancella un GRIB con i suoi indici di cfgrib."""
    for generated_file in path.parent.glob(f"{path.name}*"):
        if generated_file.is_file():
            generated_file.unlink()


def load_manifest(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict[str, dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def process_month(
    config: Config,
    client: object,
    target_store: Path,
    manifest: dict[str, dict[str, object]],
    year: int,
    month: int,
    start: date,
    end: date,
    keep_grib: bool,
) -> None:
    days = month_days(year, month, start, end)
    if not days:
        return
    previous_year, previous = previous_month(year, month)
    boundary_days = (calendar.monthrange(previous_year, previous)[1],)
    tasks = [
        task_for(config, previous_year, previous, boundary_days),
        task_for(config, year, month, days),
    ]
    started = time.perf_counter()
    for task in tasks:
        outcome = run_task(task, config, client)
        if outcome.status == "failed":
            raise RuntimeError(f"{task.label}: {outcome.message}")
        print(f"{task.label}: {outcome.status}, {outcome.size_bytes / 2**20:.1f} MiB", flush=True)

    positions, times = slot_positions(config, year, month)
    fields = read_accumulated(config, year, month, times, "precedente")
    for name in ACCUMULATED_VARIABLES:
        array = zarr.open_array(
            str(target_store / {"total_precipitation": "tp", "snowfall": "sf"}[name]), mode="r+"
        )
        values = np.asarray(
            fields["tp" if name == "total_precipitation" else "sf"], dtype=np.float32
        )
        array[positions, :, :] = values
        assert np.isfinite(array[positions, :, :]).all(), (
            f"NaN dopo scrittura: {name} {year}-{month:02d}"
        )

    manifest[f"{year:04d}-{month:02d}"] = {
        "days": [int(day) for day in days],
        "slots": len(times),
        "max_tp": float(np.max(fields["tp"])),
        "max_sf": float(np.max(fields["sf"])),
        "seconds": time.perf_counter() - started,
    }
    save_manifest(config.tables_dir / MANIFEST_NAME, manifest)
    if not keep_grib:
        # Il GRIB del mese resta: il mese dopo ne legge l'ultima ora senza un'altra richiesta.
        delete_grib(tasks[0].target)
    print(f"{year:04d}-{month:02d}: verificato e scritto", flush=True)


def mark_store_6h(target: Path) -> None:
    """Dichiara nello store la finestra di 6 ore, poi riconsolida i metadati.

    La radice dello store nasce come hardlink di quella dello store a 1 ora: zarr la riscrive con
    un file nuovo (scrittura atomica), quindi lo store sorgente resta com'era. La consolidazione
    serve perche' chi apre con `consolidated=True` legge gli attributi da `.zmetadata`.
    """
    gruppo = zarr.open_group(str(target), mode="r+")
    gruppo.attrs.update({"accum_window_hours": 6, "accum_alignment": "precedente"})
    zarr.consolidate_metadata(str(target))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "h_feat_1_sole.yaml"
    )
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-grib", action="store_true")
    args = parser.parse_args()

    base = Config.load(args.config, project_root=PROJECT_ROOT)
    start = args.start or base.time.start_date
    end = args.end or base.time.end_date
    config = build_config(base, RAW_SUBDIR)
    source = config.data_root / SOURCE_STORE_NAME
    target = config.data_root / TARGET_STORE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    months = month_range(start, end)
    print(f"mesi: {len(months)} | sorgente: {source} | destinazione: {target}")
    print(
        f"raw temporanei: {config.raw_dir} | griglia: {config.region.n_lat} x {config.region.n_lon}"
    )
    if args.dry_run:
        for year, month in months[:3]:
            print(
                task_for(
                    config,
                    *previous_month(year, month),
                    (calendar.monthrange(*previous_month(year, month))[1],),
                ).label
            )
            print(task_for(config, year, month, month_days(year, month, start, end)).label)
        return

    clone_store_with_shared_chunks(source, target)
    manifest_path = config.tables_dir / MANIFEST_NAME
    manifest = load_manifest(manifest_path)
    client = make_client(args.env_file)
    for year, month in months:
        key = f"{year:04d}-{month:02d}"
        if key in manifest:
            print(f"{key}: gia' verificato", flush=True)
            continue
        anni, da_chiedere = block_to_prefetch(config, year, months, manifest)
        if da_chiedere:
            prefetch_block(
                config,
                client,
                anni,
                da_chiedere,
                config.download.max_retries,
                config.download.retry_backoff_seconds,
            )
        process_month(config, client, target, manifest, year, month, start, end, args.keep_grib)
    if not args.keep_grib:
        for year, month in months[-1:]:
            delete_grib(month_file(config, year, month))
    periodo = month_range(base.time.start_date, base.time.end_date)
    if all(f"{year:04d}-{month:02d}" in manifest for year, month in periodo):
        mark_store_6h(target)
        print(f"{target.name}: finestra di 6 ore dichiarata nei metadati", flush=True)


if __name__ == "__main__":
    main()
