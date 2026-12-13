"""Misura il costo di caricamento di un campione dal dataset reale.

Il numero che conta non e' la dimensione del modello ma il tempo per campione: se leggere
i 47 MB di una finestra costa piu' del passo di ottimizzazione, l'architettura e'
irrilevante e la rete resta ferma ad aspettare il disco.

Si misurano tre regimi diversi perche' dicono cose diverse:

accesso casuale    e' il caso dell'addestramento con rimescolamento, il piu' sfavorevole;
accesso sequenziale dice quanto guadagnerebbe una cache, dato che campioni consecutivi
                   condividono 20 slot su 21;
con processi       dice se il caricamento in parallelo copre il costo del calcolo.

Uso:
    python scripts/misura_dataloader.py --campioni 20
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]

VARIABILI = (
    "d2m", "msl", "q700", "sd", "sf", "sp", "t2m", "t500",
    "t850", "tcc", "tcwv", "tp", "u10", "v10", "z500",
)
# Le quattro statiche classiche: terra/mare, orografia, sua variabilita' e pendenza.
# Le altre sei disponibili (copertura vegetale, laghi, anisotropia) restano fuori finche'
# non c'e' una misura che ne giustifichi il costo.
STATICHE = ("lsm", "z", "sdor", "slor")


def megabyte(elemento: dict[str, torch.Tensor]) -> float:
    return sum(v.numel() * v.element_size() for v in elemento.values()) / 1024**2


def cronometra(insieme, indici) -> tuple[float, float]:
    tempi = []
    dimensione = 0.0
    for indice in indici:
        avvio = time.perf_counter()
        elemento = insieme[int(indice)]
        tempi.append(time.perf_counter() - avvio)
        dimensione = megabyte(elemento)
    return float(np.median(tempi)), dimensione


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--campioni", type=int, default=20)
    parser.add_argument("--slot-ingresso", type=int, default=21)
    parser.add_argument("--slot-uscita", type=int, default=9)
    parser.add_argument("--slot-satellite", type=int, default=8)
    parser.add_argument("--processi", type=int, default=4)
    argomenti = parser.parse_args()

    from dwf.fusione_satellite.dataset import SatelliteFusionDataset, calcola_normalizzazione

    tabelle = ROOT / "datasets/tables_g_4slot"
    era5 = ROOT / "datasets/era5_slots_g_4slot.zarr"

    avvio = time.perf_counter()
    normalizzazione = calcola_normalizzazione(
        era5, tabelle / "folds.parquet", argomenti.fold, VARIABILI, campioni=256
    )
    print(f"Statistiche di normalizzazione: {time.perf_counter() - avvio:.1f} s")
    for nome, media, scarto in zip(
        VARIABILI, normalizzazione.media, normalizzazione.deviazione, strict=False
    ):
        print(f"  {nome:<6} media {media:>12.3f}  deviazione {scarto:>10.3f}")

    avvio = time.perf_counter()
    insieme = SatelliteFusionDataset(
        era5=era5,
        tabelle=tabelle,
        fold=argomenti.fold,
        split="train",
        variabili=VARIABILI,
        slot_ingresso=argomenti.slot_ingresso,
        slot_uscita=argomenti.slot_uscita,
        maschere=ROOT / "datasets/msg_clm_griglia.zarr",
        statiche=ROOT / "datasets/era5_static.zarr",
        variabili_statiche=STATICHE,
        slot_satellite=argomenti.slot_satellite,
        normalizzazione=normalizzazione,
    )
    print(f"\nCostruzione e verifica delle finestre: {time.perf_counter() - avvio:.1f} s")
    print(f"Campioni nel fold {argomenti.fold}: {len(insieme)}")

    generatore = np.random.default_rng(0)
    casuali = generatore.choice(len(insieme), size=argomenti.campioni, replace=False)
    mediana_casuale, dimensione = cronometra(insieme, casuali)
    print(f"\nDimensione di un campione: {dimensione:.1f} MB")
    print(f"Accesso casuale:     {mediana_casuale * 1000:.0f} ms per campione")

    inizio = int(generatore.integers(0, len(insieme) - argomenti.campioni))
    mediana_sequenziale, _ = cronometra(insieme, range(inizio, inizio + argomenti.campioni))
    print(f"Accesso sequenziale: {mediana_sequenziale * 1000:.0f} ms per campione")

    for processi in (0, argomenti.processi):
        caricatore = DataLoader(insieme, batch_size=2, num_workers=processi, shuffle=True)
        iteratore = iter(caricatore)
        next(iteratore)  # il primo lotto paga l'avvio dei processi
        avvio = time.perf_counter()
        lotti = 0
        for _ in range(3):
            next(iteratore)
            lotti += 1
        per_campione = (time.perf_counter() - avvio) / (lotti * 2)
        etichetta = "senza processi" if processi == 0 else f"con {processi} processi"
        print(f"DataLoader {etichetta}: {per_campione * 1000:.0f} ms per campione")

    print(
        f"\nUn'epoca da {len(insieme)} campioni costerebbe "
        f"{len(insieme) * mediana_casuale / 3600:.1f} ore di solo caricamento."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
