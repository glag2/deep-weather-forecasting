"""Stima lo scarto medio delle analisi IFS rispetto a ERA5, per canale, ora UTC e cella.

Usa gli istanti comuni fra lo store IFS convertito e lo store ERA5 su cui la rete e'
addestrata, escludendo il periodo di validazione (e i 5 giorni di ingresso che lo
precedono) perche' la correzione verra' giudicata proprio li'. Lo scarto e' IFS - ERA5 nelle
unita' dello store (le differenze non risentono del passaggio kelvin -> Celsius).

Con `--quota` (config con u/v 850-700 e q850 fra gli ingressi) legge lo store IFS `_quota`
(`converti_campi_quota_ifs.py`) e scrive `correzione_ifs_era5_quota.npz`, che copre anche quei
campi; le variabili vengono dalla config, non da un checkpoint, e il file senza `_quota` non si
tocca.

Uso:
    python scripts/stima_correzione_ifs.py --config configs/h_6h_base.yaml
    python scripts/stima_correzione_ifs.py --config configs/h_6h_5g_sat_quota40.yaml --quota
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.ingressi_ifs import CAMPI_QUOTA, correzione_ifs_per_variabili, store_ifs_per_variabili
from dwf.train import load_checkpoint
from dwf.variables import spec_by_short_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_IFS = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper.zarr"
USCITA = PROJECT_ROOT / "datasets" / "correzione_ifs_era5.npz"
ORE = (0, 6, 12, 18)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--escludi-da", type=date.fromisoformat, default=date(2026, 1, 26))
    parser.add_argument("--escludi-a", type=date.fromisoformat, default=date(2026, 4, 4))
    parser.add_argument(
        "--quota", action="store_true",
        help="campi in quota: store IFS e uscita `_quota` accanto, variabili dalla config",
    )
    parser.add_argument("--uscita", type=Path, help=f"default {USCITA.name} (o `_quota`)")
    args = parser.parse_args()
    uscita = args.uscita or (
        correzione_ifs_per_variabili(USCITA, CAMPI_QUOTA) if args.quota else USCITA
    )
    if args.quota and Path(uscita).resolve() == Path(USCITA).resolve():
        parser.error(f"con --quota non si riscrive {USCITA}")

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    if args.quota:
        # La correzione serve prima di addestrare il modello: niente checkpoint.
        dinamiche = list(config.variables.dynamic_short_names)
        store_ifs = store_ifs_per_variabili(STORE_IFS, CAMPI_QUOTA)
    else:
        _, _, input_layout, _ = load_checkpoint(config, args.fold)
        dinamiche = list(input_layout.dynamic_variables)
        store_ifs = STORE_IFS
    ifs = xr.open_zarr(store_ifs, chunks=None)
    era5 = xr.open_zarr(config.zarr_path, chunks=None)
    # Tutti i campi d'analisi, non i soli ingressi della config: il file e' unico e condiviso.
    variabili = [
        nome
        for nome in dinamiche
        if nome in ifs.data_vars and spec_by_short_name(nome).kind != "accumulated"
    ]
    if args.quota:
        assenti = [
            nome for nome in CAMPI_QUOTA if nome not in variabili or nome not in era5.data_vars
        ]
        if assenti:
            raise SystemExit(
                f"campi in quota {assenti} assenti dalla config, dallo store IFS {store_ifs} o "
                f"dallo store ERA5 {config.zarr_path}"
            )
    tempi_ifs = pd.to_datetime(ifs.valid_time.values)
    posizione_era5 = {
        istante: indice for indice, istante in enumerate(pd.to_datetime(era5.valid_time.values))
    }
    fuori = (tempi_ifs.date < args.escludi_da) | (tempi_ifs.date > args.escludi_a)
    coppie = [
        (indice, posizione_era5[istante])
        for indice, istante in enumerate(tempi_ifs)
        if fuori[indice] and istante in posizione_era5
    ]
    forma = (len(variabili), len(ORE), ifs.sizes["latitude"], ifs.sizes["longitude"])
    somme, conteggi = np.zeros(forma), np.zeros(forma)
    for posizione, variabile in enumerate(variabili):
        for indice_ifs, indice_era5 in coppie:
            differenza = ifs[variabile].isel(slot=indice_ifs).values.astype(np.float64) - era5[
                variabile
            ].isel(slot=indice_era5).values.astype(np.float64)
            ora = ORE.index(tempi_ifs[indice_ifs].hour)
            valido = np.isfinite(differenza)
            somme[posizione, ora] += np.where(valido, differenza, 0.0)
            conteggi[posizione, ora] += valido
        media = somme[posizione].sum() / max(conteggi[posizione].sum(), 1)
        print(
            f"{variabile:6s} scarto medio IFS-ERA5 {media:+.4g} su {len(coppie)} istanti",
            flush=True,
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        scarto = np.where(conteggi > 0, somme / conteggi, 0.0).astype(np.float32)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        uscita,
        variabili=np.array(variabili),
        ore=np.array(ORE),
        scarto=scarto,
        conteggi=conteggi.astype(np.int32),
        escluso=np.array([args.escludi_da.isoformat(), args.escludi_a.isoformat()]),
    )
    print(
        f"salvato {uscita}: {len(coppie)} istanti, "
        f"periodo escluso {args.escludi_da} - {args.escludi_a}"
    )


if __name__ == "__main__":
    main()
