"""Frequenza climatologica su terra degli eventi delle teste per soglia della neve a 24 h.

Campiona finestre dal train del fold e ne costruisce i bersagli con `build_targets`, la stessa
funzione del dataset di addestramento: evento e maschera (`target_<v>_soglia_k`,
`mask_<v>_soglie`) sono quindi quelli della perdita. Conta le sole celle di terra
(land_sea_mask >= 0,5 nello store statico), una volta per ogni scadenza con 24 h previste alle
spalle: le finestre di 24 h scorrono di uno slot, quindi le celle-giorno non sono indipendenti.
`frequenze` va in `soglie_24h_frequenze`; `frequenze_pesate` usa il peso spaziale della
perdita (area e luogo di interesse) ed e' solo un confronto.

Uso:
    python scripts/frequenze_soglie_neve.py --config configs/h_6h_prova_base40.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numcodecs import blosc

from dwf.config import Config
from dwf.data.dataset import ZarrWindowReader, build_targets, sample_starts, target_specs
from dwf.data.features import LAND_SEA_VARIABLE, NormStats
from dwf.models.heads import PREFISSO_SOGLIA
from dwf.weighting import spatial_weight

RADICE = Path(__file__).resolve().parents[1]
FRAZIONE_DI_TERRA = 0.5
THREAD = 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--finestre", type=int, default=400)
    parser.add_argument("--seme", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(THREAD)
    blosc.set_nthreads(THREAD)
    avvio = time.perf_counter()

    config = Config.load(args.config, project_root=RADICE)
    neve = next((bersaglio for bersaglio in config.targets if bersaglio.soglie_24h_mm), None)
    if neve is None or neve.reference is None:
        raise SystemExit(f"{args.config}: nessun bersaglio con soglie_24h_mm")
    specs = [spec for spec in target_specs(config) if spec.name in (neve.name, neve.reference)]
    # Servono solo alla quantita' normalizzata del riferimento, che qui non si usa.
    stats = NormStats(
        mean={spec.name: 0.0 for spec in specs},
        std={spec.name: 1.0 for spec in specs},
        transform={spec.name: "identity" for spec in specs},
        scale={spec.name: 1.0 for spec in specs},
        computed_on_split="train",
    )

    inizi = sample_starts(config, args.fold, "train")
    quante = min(args.finestre, len(inizi))
    scelte = np.sort(np.random.default_rng(args.seme).choice(len(inizi), quante, replace=False))
    lettore = ZarrWindowReader(
        config.zarr_path,
        [neve.reference, neve.name],
        static_path=config.static_path,
        static_variables=(LAND_SEA_VARIABLE,),
    )
    terra = lettore.static[LAND_SEA_VARIABLE] >= FRAZIONE_DI_TERRA
    pesi = config.training.spatial_weighting
    peso = spatial_weight(
        lettore.latitudes,
        lettore.longitudes,
        use_area=pesi.use_area,
        focus_gain=pesi.focus_gain,
        focus_radius_deg=pesi.focus_radius_deg,
        center_lat=pesi.focus_lat,
        center_lon=pesi.focus_lon,
    ).astype(np.float64)

    ingressi = config.windows.input_slots
    totale = ingressi + config.windows.output_slots
    n_soglie = len(neve.soglie_24h_mm)
    eventi = np.zeros(n_soglie, dtype=np.int64)
    eventi_pesati = np.zeros(n_soglie)
    valide = 0
    valide_pesate = 0.0
    for posizione in scelte:
        finestra = lettore.read_window(inizi[posizione], totale)
        uscita = {nome: valori[ingressi:] for nome, valori in finestra.items()}
        bersagli = build_targets(specs, uscita, stats)
        ammesse = (bersagli[f"mask_{neve.name}_soglie"].numpy() > 0) & terra
        valide += int(ammesse.sum())
        valide_pesate += float((ammesse * peso).sum())
        for indice in range(n_soglie):
            evento = bersagli[f"target_{neve.name}_{PREFISSO_SOGLIA}{indice}"].numpy() > 0
            eventi[indice] += int((evento & ammesse).sum())
            eventi_pesati[indice] += float(((evento & ammesse) * peso).sum())

    esito = {
        "config": args.config.name,
        "fold": args.fold,
        "bersaglio": neve.name,
        "soglie_24h_mm": list(neve.soglie_24h_mm),
        "finestre_train": len(inizi),
        "finestre": quante,
        "seme": args.seme,
        "celle_terra": int(terra.sum()),
        "celle_giorno_valide": valide,
        "eventi": eventi.tolist(),
        "frequenze": (eventi / max(valide, 1)).tolist(),
        "frequenze_pesate": (eventi_pesati / max(valide_pesate, 1e-12)).tolist(),
        "secondi": round(time.perf_counter() - avvio, 1),
    }
    print(json.dumps(esito, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
