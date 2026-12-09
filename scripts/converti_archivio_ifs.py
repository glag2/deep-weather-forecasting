"""Converte le analisi IFS archiviate in uno store Zarr sul reticolo di H/ERA5.

Uso:
    python scripts/converti_archivio_ifs.py --config configs/h_feat_1_sole.yaml
    python scripts/converti_archivio_ifs.py --config configs/h_feat_1_sole.yaml \
        --from 2025-11-21 --to 2025-11-21 --store ztemp/ifs_un_giorno.zarr

Lo store contiene un asse slot comune con i campi ERA5 e i 15 canali dinamici del
contratto. Gli slot non archiviati restano NaN. `tp` e `sf` da analisi IFS a step 0
restano NaN: non sono precipitazioni osservate. Le conversioni sono idempotenti e
verificano SHA-256 dei GRIB archiviati.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr

from dwf.config import Config
from dwf.data.archivio_ifs import CAMPI_NON_OSSEVAZIONALI, decodifica_analisi, grib_archiviato
from dwf.data.operational import ANALYSIS_FIELDS
from dwf.persistence import rimuovi_cartella

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = PROJECT_ROOT / "datasets" / "operational_archive_storico"
OPERATIVO_ROOT = PROJECT_ROOT / "datasets" / "operational_archive"
STORE_PATH = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper.zarr"
CONVERSION_MANIFEST = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper_manifest.json"
CHUNK_SLOTS = 1
ATTRIBUTI_STORE = {
    "source": "ECMWF IFS Open Data analyses, step 0",
    "grid": "cropped from global 0.25 degree to H/ERA5 grid",
    "unavailable_observation_inputs": ",".join(CAMPI_NON_OSSEVAZIONALI),
    "z500_alternative": "gh500 geopotential_height * 9.80665 m s-2",
    "nota": "tp/sf are NaN: step-0 forecast accumulations are not observations",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def leggi_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    valore = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(valore, dict):
        raise ValueError(f"Manifest non e' una mappa: {path}")
    return valore


def scrivi_manifest(path: Path, manifest: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaneo = path.with_suffix(path.suffix + ".part")
    temporaneo.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporaneo.replace(path)


def records_analisi(
    archive_manifest: dict[str, dict[str, Any]], start: date | None, end: date | None
) -> list[tuple[str, dict[str, Any]]]:
    records = []
    for key, record in archive_manifest.items():
        if int(record.get("step_hours", -1)) != 0:
            continue
        run_date = date.fromisoformat(str(record["date"]))
        fuori_inizio = start is not None and run_date < start
        fuori_fine = end is not None and run_date > end
        if fuori_inizio or fuori_fine:
            continue
        records.append((key, record))
    return sorted(records, key=lambda item: (item[1]["date"], int(item[1]["hour"])))


def calendario(
    records: list[tuple[str, dict[str, Any]]],
    start: date | None,
    end: date | None,
) -> list[datetime]:
    if not records and (start is None or end is None):
        raise ValueError("Il manifest non contiene analisi IFS nell'intervallo")
    first = start or min(date.fromisoformat(str(record["date"])) for _, record in records)
    last = end or max(date.fromisoformat(str(record["date"])) for _, record in records)
    if last < first:
        raise ValueError(f"Intervallo temporale invertito: {first} .. {last}")
    slots = []
    giorno = first
    while giorno <= last:
        slots.extend(datetime.combine(giorno, time(hour=ora)) for ora in (0, 6, 12, 18))
        giorno += timedelta(days=1)
    return slots


def inizializza_store(
    path: Path,
    config: Config,
    slots: list[datetime],
    *,
    overwrite: bool,
    campi: Sequence[str] = tuple(ANALYSIS_FIELDS),
) -> list[datetime]:
    """Crea lo store o ne allunga l'asse; restituisce l'asse finale degli istanti.

    `campi` sono le variabili dello store (di default i 15 canali del contratto).
    """
    if path.exists():
        if not overwrite:
            dataset = xr.open_zarr(path, consolidated=True)
            try:
                attuali = dataset.valid_time.values
                attesi = np.array(slots, dtype="datetime64[ns]")
                comuni = min(len(attuali), len(attesi))
                # Ammesso solo allungare: gli slot gia' scritti non cambiano indice.
                if not np.array_equal(attuali[:comuni], attesi[:comuni]):
                    raise ValueError(
                        f"Store {path} ha un asse temporale diverso: usare --overwrite"
                    )
                lat_attese = config.region.latitudes.astype(np.float32)
                lon_attese = config.region.longitudes.astype(np.float32)
                griglia_lat_ok = np.array_equal(dataset.latitude.values, lat_attese)
                griglia_lon_ok = np.array_equal(dataset.longitude.values, lon_attese)
                if not (griglia_lat_ok and griglia_lon_ok):
                    raise ValueError(f"Store {path} ha una griglia diversa: usare --overwrite")
            finally:
                dataset.close()
            if len(attesi) > len(attuali):
                _allunga(path, config, slots[len(attuali):], len(attuali), campi)
                return list(slots)
            return [datetime.fromisoformat(str(t)) for t in attuali.astype("datetime64[s]")]
        rimuovi_cartella(path)

    altezza, larghezza = config.region.n_lat, config.region.n_lon
    forma = (len(slots), altezza, larghezza)
    chunk = (CHUNK_SLOTS, altezza, larghezza)
    vuoto = da.full(forma, np.float32(np.nan), dtype=np.float32, chunks=chunk)
    dims = ("slot", "latitude", "longitude")
    dataset = xr.Dataset(
        {nome: (dims, vuoto) for nome in campi},
        coords={
            "slot": np.arange(len(slots), dtype=np.int32),
            "valid_time": ("slot", np.array(slots, dtype="datetime64[ns]")),
            "latitude": config.region.latitudes.astype(np.float32),
            "longitude": config.region.longitudes.astype(np.float32),
        },
        attrs=ATTRIBUTI_STORE,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_zarr(
        path,
        mode="w",
        consolidated=True,
        zarr_format=2,
        write_empty_chunks=False,
        compute=False,
    )
    return list(slots)


def _allunga(
    path: Path,
    config: Config,
    nuovi: list[datetime],
    primo_indice: int,
    campi: Sequence[str] = tuple(ANALYSIS_FIELDS),
) -> None:
    altezza, larghezza = config.region.n_lat, config.region.n_lon
    forma = (len(nuovi), altezza, larghezza)
    vuoto = da.full(forma, np.float32(np.nan), dtype=np.float32,
                    chunks=(CHUNK_SLOTS, altezza, larghezza))
    dims = ("slot", "latitude", "longitude")
    xr.Dataset(
        {nome: (dims, vuoto) for nome in campi},
        coords={
            "slot": np.arange(primo_indice, primo_indice + len(nuovi), dtype=np.int32),
            "valid_time": ("slot", np.array(nuovi, dtype="datetime64[ns]")),
            "latitude": config.region.latitudes.astype(np.float32),
            "longitude": config.region.longitudes.astype(np.float32),
        },
        # Con `append_dim` gli attributi globali diventano quelli del dataset scritto.
        attrs=ATTRIBUTI_STORE,
    ).to_zarr(path, append_dim="slot", consolidated=True, write_empty_chunks=False)
    print(f"store allungato di {len(nuovi)} slot fino a {nuovi[-1]}", flush=True)


def posizione_slot(lookup: dict[datetime, int], record: dict[str, Any]) -> int:
    istante = datetime.combine(
        date.fromisoformat(str(record["date"])), time(hour=int(record["hour"]))
    )
    try:
        return lookup[istante]
    except KeyError as errore:
        raise ValueError(f"Istante IFS fuori dall'asse dello store: {istante}") from errore


def scrivi_slot(path: Path, position: int, campi: dict[str, np.ndarray]) -> None:
    presenti = {
        nome: (("slot", "latitude", "longitude"), valori[np.newaxis, :, :])
        for nome, valori in campi.items()
    }
    xr.Dataset(presenti).to_zarr(
        path,
        mode="r+",
        region={"slot": slice(position, position + 1)},
        consolidated=False,
    )


def converti(
    archive_roots: list[Path],
    output_store: Path,
    output_manifest_path: Path,
    config: Config,
    start: date | None = None,
    end: date | None = None,
    overwrite: bool = False,
) -> tuple[int, int]:
    source_manifest: dict[str, dict[str, Any]] = {}
    for archive_root in archive_roots:
        for chiave, voce in leggi_manifest(archive_root / "manifest.json").items():
            source_manifest[chiave] = {
                **voce, "grib": str(grib_archiviato(archive_root, str(voce["grib"])))
            }
    records = records_analisi(source_manifest, start, end)
    slots = inizializza_store(
        output_store, config, calendario(records, start, end), overwrite=overwrite
    )
    output_manifest = {} if overwrite else leggi_manifest(output_manifest_path)
    lookup = {istante: indice for indice, istante in enumerate(slots)}
    slots_scritti = 0
    slots_skipped = 0

    for key, record in records:
        checksum = str(record.get("grib_sha256", ""))
        precedente = output_manifest.get(key, {})
        if precedente.get("source_sha256") == checksum and not overwrite:
            slots_skipped += 1
            continue
        percorso = Path(str(record["grib"]))
        if not percorso.is_absolute():
            percorso = PROJECT_ROOT / percorso
        if not percorso.is_file():
            raise FileNotFoundError(f"GRIB registrato ma assente: {percorso}")
        actual_checksum = sha256_file(percorso)
        if checksum and actual_checksum != checksum:
            raise ValueError(f"SHA-256 diverso dal manifest per {key}: {percorso}")
        if record.get("analysis_fields_missing"):
            # Una corsa incompleta non ferma la conversione delle altre; si ritenta dopo.
            print(f"saltata {key}: campi mancanti {record['analysis_fields_missing']}")
            continue

        campi = decodifica_analisi(
            percorso,
            config.region.latitudes,
            config.region.longitudes,
            istante_atteso=np.datetime64(
                datetime.combine(
                    date.fromisoformat(str(record["date"])),
                    time(hour=int(record["hour"])),
                ),
                "ns",
            ),
        )
        posizione = posizione_slot(lookup, record)
        scrivi_slot(output_store, posizione, campi)
        output_manifest[key] = {
            "slot_index": posizione,
            "valid_time": slots[posizione].isoformat() + "Z",
            "source": record.get("source"),
            "source_stream": record.get("stream"),
            "source_grib": str(percorso),
            "source_sha256": actual_checksum,
            "fields_written": sorted(campi),
            "fields_unavailable": list(CAMPI_NON_OSSEVAZIONALI),
            "alternative_fields": list(record.get("alternative_fields", [])),
        }
        scrivi_manifest(output_manifest_path, output_manifest)
        slots_scritti += 1
        if slots_scritti == 1 or slots_scritti % 10 == 0:
            print(
                f"convertiti {slots_scritti}, gia' presenti {slots_skipped}; ultimo {key}",
                flush=True,
            )

    return slots_scritti, slots_skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs" / "h_feat_1_sole.yaml",
    )
    parser.add_argument(
        "--archive-root", type=Path, action="append",
        help="archivio GRIB (ripetibile); default: storico e operativo",
    )
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--manifest", type=Path, default=CONVERSION_MANIFEST)
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--to", dest="end", type=date.fromisoformat)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Ricrea lo store e la conversione da zero (non cancella l'archivio GRIB).",
    )
    args = parser.parse_args()
    if args.start is not None and args.end is not None and args.end < args.start:
        raise SystemExit("--to precede --from")
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    scritto, saltato = converti(
        args.archive_root or [ARCHIVE_ROOT, OPERATIVO_ROOT],
        args.store,
        args.manifest,
        config,
        start=args.start,
        end=args.end,
        overwrite=args.overwrite,
    )
    print(f"completato: {scritto} nuovi slot, {saltato} gia' presenti, store {args.store}")


if __name__ == "__main__":
    main()
