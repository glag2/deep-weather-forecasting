"""Store IFS con i campi in quota per la prova con i venti: canali IFS copiati e 5 campi nuovi.

Lo store nuovo (`era5_slots_ifs_oper_quota.zarr`, manifest `_manifest.json` accanto) ha asse,
reticolo, blocchi e codifica di `era5_slots_ifs_oper.zarr`, che con il suo manifest si legge
soltanto. Per ogni istante convertito nello store IFS si copiano i suoi campi e si aggiungono
u/v a 850 e 700 hPa e q a 850 hPa dall'archivio in quota (`scarica_campi_quota_ifs.py`), con il
GRIB verificato dallo SHA-256. Un istante senza i campi in quota resta tutto NaN, come quelli non
archiviati: lo store contiene solo istanti completi. Riprende da dove si e' fermato e riscrive un
istante solo se cambia uno dei due GRIB di origine. Con `--soglia-impegno` aspetta, prima di ogni
istante, che la memoria impegnata scenda sotto la soglia (percento del limite di Windows).

Uso:
    python scripts/converti_campi_quota_ifs.py
    python scripts/converti_campi_quota_ifs.py --soglia-impegno 90 --file-stop <file>
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import xarray as xr
from converti_archivio_ifs import (
    CONVERSION_MANIFEST,
    STORE_PATH,
    inizializza_store,
    leggi_manifest,
    scrivi_manifest,
    scrivi_slot,
    sha256_file,
)

from dwf.data.archivio_ifs import ConversioneIFSException, decodifica_campi_quota, grib_archiviato
from dwf.data.operational import EXTENSION_FIELDS
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVIO_QUOTA = PROJECT_ROOT / "datasets" / "operational_archive_quota"
STORE_QUOTA = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper_quota.zarr"
MANIFEST_QUOTA = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper_quota_manifest.json"
CAMPI_QUOTA = tuple(EXTENSION_FIELDS)
OGNI_QUANTI_MANIFEST = 20


class _InformazioniPrestazioni(ctypes.Structure):
    """PERFORMANCE_INFORMATION di psapi `GetPerformanceInfo` (dimensioni in pagine)."""

    _fields_ = (
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    )


def impegno_memoria_percento() -> float | None:
    """Memoria impegnata in percento del limite (oltre: errore 1455); None fuori da Windows."""
    if os.name != "nt":
        return None
    informazioni = _InformazioniPrestazioni()
    informazioni.cb = ctypes.sizeof(informazioni)
    try:
        psapi = ctypes.WinDLL("psapi")
        if (
            psapi.GetPerformanceInfo(ctypes.byref(informazioni), informazioni.cb)
            and informazioni.CommitLimit
        ):
            return 100.0 * informazioni.CommitTotal / informazioni.CommitLimit
    except (OSError, AttributeError):
        pass
    return None


def attendi_memoria(
    soglia: float | None,
    *,
    impegno: Callable[[], float | None] = impegno_memoria_percento,
    attendi: Callable[[float], None] = time.sleep,
    pausa_s: float = 60.0,
) -> None:
    """Aspetta finche' la memoria impegnata supera `soglia`; None = nessuna attesa."""
    if soglia is None:
        return
    attese = 0
    while (valore := impegno()) is not None and valore > soglia:
        if attese % 10 == 0:
            print(f"memoria impegnata {valore:.1f}% > {soglia:.0f}%: attendo", flush=True)
        attese += 1
        attendi(pausa_s)


def controlla_destinazione(
    store: Path, manifest: Path, store_ifs: Path, manifest_ifs: Path
) -> None:
    """Rifiuta di scrivere nello store IFS dei 15 canali, nel suo manifest o dentro lo store."""
    store, manifest = store.resolve(), manifest.resolve()
    store_ifs, manifest_ifs = store_ifs.resolve(), manifest_ifs.resolve()
    if (
        store in (store_ifs, manifest_ifs)
        or manifest in (store_ifs, manifest_ifs)
        or store_ifs in store.parents
        or store_ifs in manifest.parents
        or store in store_ifs.parents
    ):
        raise ValueError(f"Lo store IFS {store_ifs} e il suo manifest si leggono soltanto")


def istante_del_manifest(voce: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(voce["valid_time"]).removesuffix("Z"))


def converti_quota(
    store_ifs: Path,
    manifest_ifs: Path,
    archivio_quota: Path,
    store: Path,
    manifest: Path,
    *,
    overwrite: bool = False,
    soglia_impegno: float | None = None,
    min_libero_gb: float = 10.0,
    file_stop: Path | None = None,
    decodifica: Callable[..., dict[str, np.ndarray]] = decodifica_campi_quota,
    attendi_memoria_fn: Callable[[float | None], None] = attendi_memoria,
) -> dict[str, Any]:
    """Converte gli istanti dello store IFS che hanno i campi in quota; restituisce i conteggi.

    `file_stop`, se esiste, ferma la conversione prima del prossimo istante da scrivere.
    """
    controlla_destinazione(store, manifest, store_ifs, manifest_ifs)
    voci_ifs = leggi_manifest(manifest_ifs)
    voci_quota = leggi_manifest(archivio_quota / "manifest.json")
    esito: dict[str, Any] = {
        "scritti": 0, "gia_presenti": 0, "senza_quota": [], "oltre_asse": 0, "errori": [],
        "fermata": False,
    }
    with xr.open_zarr(store_ifs, consolidated=True, chunks=None) as base:
        latitudini = np.asarray(base.latitude.values)
        longitudini = np.asarray(base.longitude.values)
        asse = [
            datetime.fromisoformat(str(tempo))
            for tempo in base.valid_time.values.astype("datetime64[s]")
        ]
        griglia = SimpleNamespace(
            region=SimpleNamespace(
                latitudes=latitudini,
                longitudes=longitudini,
                n_lat=latitudini.size,
                n_lon=longitudini.size,
            )
        )
        campi = (*base.data_vars, *(nome for nome in CAMPI_QUOTA if nome not in base.data_vars))
        slots = inizializza_store(store, griglia, asse, overwrite=overwrite, campi=campi)
        uscita = {} if overwrite else leggi_manifest(manifest)
        da_salvare = 0
        ordinate = sorted(voci_ifs.items(), key=lambda item: int(item[1]["slot_index"]))
        try:
            for chiave, voce in ordinate:
                posizione = int(voce["slot_index"])
                if posizione >= len(asse):
                    esito["oltre_asse"] += 1
                    continue
                if slots[posizione] != istante_del_manifest(voce):
                    raise ValueError(f"{chiave}: lo slot {posizione} vale {slots[posizione]}")
                quota = voci_quota.get(chiave)
                if (
                    not isinstance(quota, dict)
                    or quota.get("analysis_fields_missing")
                    or sorted(quota.get("selected_fields", [])) != sorted(CAMPI_QUOTA)
                ):
                    esito["senza_quota"].append(chiave)
                    continue
                precedente = uscita.get(chiave, {})
                if (
                    precedente.get("slot_index") == posizione
                    and precedente.get("source_sha256") == voce.get("source_sha256")
                    and precedente.get("quota_sha256") == quota.get("grib_sha256")
                ):
                    esito["gia_presenti"] += 1
                    continue
                if shutil.disk_usage(store).free / 1e9 < min_libero_gb:
                    raise RuntimeError(
                        f"disco libero sotto {min_libero_gb:.0f} GB: fermo prima di {chiave}"
                    )
                if file_stop is not None and file_stop.exists():
                    print(f"file di stop {file_stop}: fermo prima di {chiave}", flush=True)
                    esito["fermata"] = True
                    break
                attendi_memoria_fn(soglia_impegno)
                grib = grib_archiviato(archivio_quota, str(quota["grib"]))
                try:
                    impronta = sha256_file(grib)
                    if impronta != quota.get("grib_sha256"):
                        raise ValueError(f"SHA-256 diverso dal manifest: {grib}")
                    nuovi = decodifica(
                        grib, latitudini, longitudini, np.datetime64(slots[posizione], "ns")
                    )
                    copiati = {
                        nome: np.asarray(base[nome].isel(slot=posizione).values, dtype=np.float32)
                        for nome in voce["fields_written"]
                    }
                    non_finiti = [
                        nome for nome, valori in copiati.items() if not np.isfinite(valori).all()
                    ]
                    if non_finiti:
                        raise ValueError(f"campi non finiti nello store IFS: {non_finiti}")
                except (ConversioneIFSException, ValueError, OSError) as errore:
                    esito["errori"].append(f"{chiave}: {type(errore).__name__}: {errore}")
                    print(f"saltata {chiave}: {type(errore).__name__}: {errore}", flush=True)
                    continue
                scrivi_slot(store, posizione, {**copiati, **nuovi})
                uscita[chiave] = {
                    "slot_index": posizione,
                    "valid_time": voce["valid_time"],
                    "source_grib": voce.get("source_grib"),
                    "source_sha256": voce.get("source_sha256"),
                    "source_stream": voce.get("source_stream"),
                    "quota_grib": str(grib),
                    "quota_sha256": impronta,
                    "quota_stream": quota.get("stream"),
                    "fields_copied": sorted(copiati),
                    "fields_decoded": sorted(nuovi),
                    "fields_written": sorted({*copiati, *nuovi}),
                    "fields_unavailable": list(voce.get("fields_unavailable", [])),
                }
                esito["scritti"] += 1
                da_salvare += 1
                if da_salvare >= OGNI_QUANTI_MANIFEST:
                    scrivi_manifest(manifest, uscita)
                    da_salvare = 0
                    print(
                        f"convertiti {esito['scritti']}, gia' presenti {esito['gia_presenti']}, "
                        f"senza quota {len(esito['senza_quota'])}; ultimo {chiave}",
                        flush=True,
                    )
        finally:
            if da_salvare or not manifest.exists():
                scrivi_manifest(manifest, uscita)
    return esito


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-ifs", type=Path, default=STORE_PATH)
    parser.add_argument("--manifest-ifs", type=Path, default=CONVERSION_MANIFEST)
    parser.add_argument("--archivio-quota", type=Path, default=ARCHIVIO_QUOTA)
    parser.add_argument("--store", type=Path, default=STORE_QUOTA)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_QUOTA)
    parser.add_argument("--soglia-impegno", type=float, help="percento, es. 90")
    parser.add_argument("--min-libero-gb", type=float, default=20.0)
    parser.add_argument(
        "--file-stop", type=Path, help="se il file esiste si ferma prima del prossimo istante"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="ricrea lo store in quota da zero (non tocca store IFS, archivi e loro manifest)",
    )
    args = parser.parse_args()
    inizio = time.monotonic()
    esito = converti_quota(
        args.store_ifs,
        args.manifest_ifs,
        args.archivio_quota,
        args.store,
        args.manifest,
        overwrite=args.overwrite,
        soglia_impegno=args.soglia_impegno,
        min_libero_gb=args.min_libero_gb,
        file_stop=args.file_stop,
    )
    print(
        f"{'fermato' if esito['fermata'] else 'completato'} in "
        f"{(time.monotonic() - inizio) / 60:.1f} min: {esito['scritti']} istanti "
        f"scritti, {esito['gia_presenti']} gia' presenti, {len(esito['senza_quota'])} senza campi "
        f"in quota, {esito['oltre_asse']} oltre l'asse, {len(esito['errori'])} errori; "
        f"store {args.store}"
    )
    for voce in esito["senza_quota"][:20]:
        print(f"  senza quota: {voce}")
    for voce in esito["errori"][:20]:
        print(f"  errore: {voce}")
    if esito["errori"] or esito["fermata"]:
        raise SystemExit(1)


if __name__ == "__main__":
    with registra_esecuzione("converti_campi_quota_ifs"):
        main()
