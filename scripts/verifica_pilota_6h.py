"""Verifica del mese pilota a 6 ore: lo store ingerito contro la somma diretta dei GRIB orari.

Uso: python scripts/verifica_pilota_6h.py --config configs/pilota_6h.yaml
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.ingest import _hourly_accumulated

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _somma_diretta(serie: dict, slot: datetime, ore: int, nome: str) -> np.ndarray:
    """Somma le ore (slot - ore, slot] leggendo ciascuna dal file del proprio mese.

    Il GRIB mensile contiene anche ore del mese adiacente, vuote: la regola di calendario
    e' indipendente da quella dell'ingestione, che sceglie l'ora con dati finiti.
    """
    totale = None
    for passo in range(ore):
        istante = pd.Timestamp((slot - timedelta(hours=passo)).replace(tzinfo=None))
        mese = istante.to_period("M")
        posizione_di, orari = serie[(mese.year, mese.month)]
        if istante not in posizione_di:
            raise SystemExit(f"Ora {istante} assente dal file {mese}")
        valore = orari[nome][posizione_di[istante]]
        totale = valore.copy() if totale is None else totale + valore
    return np.clip(totale, 0.0, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pilota_6h.yaml")
    args = parser.parse_args()
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    if config.time.accum_alignment != "precedente":
        raise SystemExit("La verifica riguarda le finestre che terminano sullo slot")

    inizio = config.time.start_date
    vigilia = inizio - timedelta(days=1)
    serie = {
        (inizio.year, inizio.month): _hourly_accumulated(config, inizio.year, inizio.month),
        (vigilia.year, vigilia.month): _hourly_accumulated(config, vigilia.year, vigilia.month),
    }
    store = xr.open_zarr(config.zarr_path, consolidated=True)
    tempi = pd.to_datetime(store["valid_time"].values)

    for percorso in sorted(config.raw_dir.glob("*.grib")):
        print(f"{percorso.name:32s} {percorso.stat().st_size / 2**20:8.1f} MiB")

    primo = datetime(inizio.year, inizio.month, inizio.day, 0, tzinfo=UTC)
    controlli = [primo, primo + timedelta(days=14, hours=12)]
    esito = True
    for slot in controlli:
        indice = int(np.flatnonzero(tempi == pd.Timestamp(slot.replace(tzinfo=None)))[0])
        for nome in sorted(serie[(inizio.year, inizio.month)][1]):
            atteso = _somma_diretta(serie, slot, config.time.accum_window_hours, nome)
            ingerito = np.asarray(store[nome][indice].values)
            scarto = float(np.max(np.abs(ingerito - atteso)))
            uguale = np.allclose(ingerito, atteso, rtol=1e-6, atol=1e-9)
            esito &= uguale
            print(f"{slot:%Y-%m-%d %H} UTC {nome}: max {atteso.max() * 1000:.2f} mm, "
                  f"media {atteso.mean() * 1000:.4f} mm, scarto {scarto:.2e}, "
                  f"{'OK' if uguale else 'DIVERSO'}")
    if not esito:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
