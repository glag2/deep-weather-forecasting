"""Quanto costa prevedere da analisi IFS invece che da ERA5, con e senza correzione dello scarto.

Sulle finestre di validazione (una ogni `--passo`) esegue lo stesso checkpoint con tre
ingressi: ERA5 (come in addestramento), analisi IFS convertite e IFS corrette con lo scarto
di `scripts/stima_correzione_ifs.py` (stimato fuori dalla validazione). Confronta tutte e tre
con la verita' ERA5 per regione e fascia di quota.

Uso:
    python scripts/valuta_ingressi_ifs.py --config configs/h_6h_base.yaml [--passo 4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dwf.config import Config
from dwf.data.dataset import ZarrWindowReader, build_reader, sample_starts
from dwf.data.features import WIND_SPEED
from dwf.data.finestra_ifs import LettoreCorretto
from dwf.data.topography import quota_in_metri
from dwf.predict import predict_window
from dwf.train import load_checkpoint
from dwf.valutazione_quota import gruppi_di_valutazione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_IFS = PROJECT_ROOT / "datasets" / "era5_slots_ifs_oper.zarr"
CORREZIONE = PROJECT_ROOT / "datasets" / "correzione_ifs_era5.npz"
GRUPPI = ("dominio/tutte", "dominio/>1700", "dolomiti/tutte", "dolomiti/>1700")
INGRESSI = ("era5", "ifs", "ifs_corretto")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--passo", type=int, default=4)
    parser.add_argument("--correzione", type=Path, default=CORREZIONE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    if config.features.correzione_ifs_canali:
        raise SystemExit(
            f"{args.config}: il modello riceve le analisi IFS grezze con la correzione mensile "
            "accanto, qui gli ingressi IFS hanno lo scarto medio tolto o nessuna correzione: "
            "usare valuta_per_quota.py --ingressi-ifs"
        )
    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    era5 = build_reader(config, input_layout)
    dinamiche = [nome for nome in input_layout.dynamic_variables if nome != WIND_SPEED]
    ifs = ZarrWindowReader(
        STORE_IFS,
        dinamiche,
        static_path=config.static_path if input_layout.static_variables else None,
        static_variables=input_layout.static_variables,
    )
    lettori = {"era5": era5, "ifs": ifs, "ifs_corretto": LettoreCorretto(ifs, args.correzione)}
    indice_ifs = {ifs.valid_time(indice): indice for indice in range(ifs.n_slots)}
    n_ingresso, n_uscita = config.windows.input_slots, config.windows.output_slots
    gruppi = gruppi_di_valutazione(
        quota_in_metri(era5.static["z"]),
        era5.static["lsm"],
        era5.latitudes,
        era5.longitudes,
        center_lat=config.training.spatial_weighting.focus_lat,
        center_lon=config.training.spatial_weighting.focus_lon,
        radius_deg=config.training.spatial_weighting.focus_radius_deg,
    )
    maschere = {nome: gruppi.maschere[gruppi.nomi.index(nome)] for nome in GRUPPI}

    starts = sample_starts(config, args.fold, "val")[:: args.passo]
    errori = {ingresso: {g: np.zeros(n_uscita) for g in GRUPPI} for ingresso in INGRESSI}
    usate = 0
    for inizio in starts:
        primo = era5.valid_time(inizio)
        if primo not in indice_ifs or indice_ifs[primo] + n_ingresso > ifs.n_slots:
            continue
        vero = era5.read_window(inizio + n_ingresso, n_uscita)["t2m"]
        for ingresso, lettore in lettori.items():
            partenza = inizio if ingresso == "era5" else indice_ifs[primo]
            previsione = predict_window(
                config, network, input_layout, output_layout, stats, lettore, partenza
            )
            assoluto = np.abs(previsione.t2m_mean - vero)
            for gruppo, maschera in maschere.items():
                errori[ingresso][gruppo] += assoluto[:, maschera].mean(axis=1)
        usate += 1
        print(f"  {usate} finestre", flush=True)

    print(
        f"\nMAE t2m (C) contro ERA5 vero, {usate} finestre di validazione, per scadenza +6...+54 h"
    )
    for gruppo in GRUPPI:
        for ingresso in INGRESSI:
            serie = errori[ingresso][gruppo] / max(usate, 1)
            valori = " ".join(f"{valore:5.2f}" for valore in serie)
            print(f"{gruppo:<16} {ingresso:<13} media {serie.mean():5.2f} | {valori}")


if __name__ == "__main__":
    main()
