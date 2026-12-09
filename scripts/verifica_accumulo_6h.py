"""Verifica copertura, finitezza, metadati e coerenza dello store ERA5 a 6 ore.

Confronta il manifest mensile con il periodo configurato, controlla ogni slot di `tp` e
`sf` a blocchi, e verifica che l'accumulo di 6 ore che termina sullo slot non sia minore
del valore ERA5 dell'ultima ora nello store originale. Non modifica gli store.

Uso:
    python scripts/verifica_accumulo_6h.py --config configs/h_feat_1_sole.yaml
"""

from __future__ import annotations

import argparse
import calendar
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import zarr

from dwf.config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_STORE = "era5_slots_g_6h.zarr"
SOURCE_STORE = "era5_slots_g_4slot.zarr"
MANIFEST_NAME = "accumulated_6h_manifest.json"
CHUNK_SLOTS = 8


class VerificaAccumuloError(RuntimeError):
    """Copertura o valori dello store non coerenti col contratto 6h."""


def giorni_attesi(year: int, month: int, start: date, end: date) -> list[int]:
    primo = max(start, date(year, month, 1))
    ultimo = min(end, date(year, month, calendar.monthrange(year, month)[1]))
    if primo > ultimo:
        return []
    return list(range(primo.day, ultimo.day + 1))


def verifica_manifest(
    manifest: dict[str, dict[str, Any]], start: date, end: date
) -> int:
    """Controlla che ogni mese/giorno/slot del periodo sia registrato esattamente."""
    numero_mesi = 0
    slot_attesi = 0
    mese = date(start.year, start.month, 1)
    while mese <= end:
        chiave = f"{mese.year:04d}-{mese.month:02d}"
        record = manifest.get(chiave)
        if record is None:
            raise VerificaAccumuloError(f"Mese assente dal manifest: {chiave}")
        giorni = giorni_attesi(mese.year, mese.month, start, end)
        if record.get("days") != giorni:
            raise VerificaAccumuloError(
                f"{chiave}: giorni manifest {record.get('days')} != attesi {giorni}"
            )
        n_slot = len(giorni) * 4
        if int(record.get("slots", -1)) != n_slot:
            raise VerificaAccumuloError(
                f"{chiave}: slots {record.get('slots')} != attesi {n_slot}"
            )
        if not np.isfinite(float(record.get("max_tp", np.nan))) or not np.isfinite(
            float(record.get("max_sf", np.nan))
        ):
            raise VerificaAccumuloError(f"{chiave}: massimi mancanti o non finiti")
        slot_attesi += n_slot
        numero_mesi += 1
        mese = date(mese.year + (mese.month == 12), mese.month % 12 + 1, 1)
    if len(manifest) != numero_mesi:
        extra = sorted(set(manifest) - {
            f"{date(year, month, 1):04d}-{month:02d}"
            for year, month in _month_keys(start, end)
        })
        raise VerificaAccumuloError(f"Mesi inattesi nel manifest: {extra[:10]}")
    return slot_attesi


def _month_keys(start: date, end: date):
    mese = date(start.year, start.month, 1)
    while mese <= end:
        yield mese.year, mese.month
        mese = date(mese.year + (mese.month == 12), mese.month % 12 + 1, 1)


def verifica_store(
    source_path: Path,
    target_path: Path,
    attesi: int,
    *,
    chunk_slots: int = CHUNK_SLOTS,
    tolleranza: float = 1e-7,
) -> dict[str, float | int]:
    """Controlla griglia/tempo, NaN e che tp a 6h contenga l'ultima ora dello slot."""
    iniziato = time.perf_counter()
    sorgente = xr.open_zarr(source_path, consolidated=True, chunks=None)
    destinazione = xr.open_zarr(target_path, consolidated=True, chunks=None)
    try:
        if int(destinazione.sizes["slot"]) != attesi:
            raise VerificaAccumuloError(
                f"Asse temporale: {destinazione.sizes['slot']} slot, attesi {attesi}"
            )
        for asse in ("valid_time", "latitude", "longitude"):
            if not np.array_equal(sorgente[asse].values[:attesi], destinazione[asse].values):
                raise VerificaAccumuloError(f"Coordinata {asse} diversa dallo store ERA5 originale")
        gruppo = zarr.open_group(str(target_path), mode="r")
        attrs = dict(gruppo.attrs)
        if attrs.get("accum_window_hours") != 6 or attrs.get("accum_alignment") != "precedente":
            raise VerificaAccumuloError(f"Attributi accumulo non coerenti: {attrs}")

        conteggio_nan = {nome: 0 for nome in ("tp", "sf")}
        minimi = {nome: np.inf for nome in ("tp", "sf")}
        massimi = {nome: -np.inf for nome in ("tp", "sf")}
        conteggio_negativi = {nome: 0 for nome in ("tp", "sf")}
        violazioni = 0
        confronto = 0
        massimo_scarto = -np.inf
        for inizio in range(0, attesi, chunk_slots):
            fine = min(inizio + chunk_slots, attesi)
            campi_6h = {
                nome: np.asarray(destinazione[nome].isel(slot=slice(inizio, fine)).values)
                for nome in ("tp", "sf")
            }
            for nome, valori in campi_6h.items():
                finiti = np.isfinite(valori)
                conteggio_nan[nome] += int(valori.size - finiti.sum())
                if finiti.any():
                    minimi[nome] = min(minimi[nome], float(valori[finiti].min()))
                    massimi[nome] = max(massimi[nome], float(valori[finiti].max()))
                    conteggio_negativi[nome] += int(
                        np.count_nonzero(valori[finiti] < -tolleranza)
                    )
            tp_6h = campi_6h["tp"]
            tp_1h = np.asarray(sorgente["tp"].isel(slot=slice(inizio, fine)).values)
            validi = np.isfinite(tp_6h) & np.isfinite(tp_1h)
            differenza = tp_6h[validi] - tp_1h[validi]
            confronto += differenza.size
            if differenza.size:
                violazioni += int(np.count_nonzero(differenza < -tolleranza))
                massimo_scarto = max(massimo_scarto, float(differenza.min()))
            if fine == attesi or fine % 4096 == 0:
                print(
                    f"verificati {fine}/{attesi} slot, "
                    f"tp celle controllate {confronto}, violazioni {violazioni}, "
                    f"{time.perf_counter() - iniziato:.0f} s",
                    flush=True,
                )
        if any(conteggio_nan.values()):
            raise VerificaAccumuloError(f"Valori NaN: {conteggio_nan}")
        if any(conteggio_negativi.values()):
            raise VerificaAccumuloError(f"Valori negativi: {conteggio_negativi}")
        if violazioni:
            raise VerificaAccumuloError(
                f"tp_6h < tp_1h in {violazioni} celle (min differenza {massimo_scarto} m)"
            )
        return {
            "slots": attesi,
            "mesi": sum(
                1
                for _ in _month_keys(
                    date.fromisoformat(attrs["periodo_inizio"]),
                    date.fromisoformat(attrs["periodo_fine"]),
                )
            ),
            "tp_min_m": minimi["tp"],
            "tp_max_m": massimi["tp"],
            "sf_min_m": minimi["sf"],
            "sf_max_m": massimi["sf"],
            "celle_confrontate_tp6_ge_tp1": confronto,
            "violazioni_tp6_ge_tp1": violazioni,
        }
    finally:
        sorgente.close()
        destinazione.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs" / "h_feat_1_sole.yaml",
    )
    args = parser.parse_args()
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    store = config.data_root / TARGET_STORE
    source = config.data_root / SOURCE_STORE
    manifest_path = config.tables_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attesi = verifica_manifest(manifest, config.time.start_date, config.time.end_date)
    risultati = verifica_store(source, store, attesi)
    grezzi = list((config.data_root / "raw_accum_6h").glob("accumulated_*.grib*"))
    print(json.dumps(risultati, indent=2))
    print(f"GRIB temporanei residui: {len(grezzi)}")


if __name__ == "__main__":
    main()
