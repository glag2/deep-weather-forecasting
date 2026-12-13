"""Verifica lo store delle maschere nuvole riproiettate sulla griglia ERA5.

Il controllo decisivo e' il confronto con ``tcc``: la copertura nuvolosa totale di ERA5 e
la frazione di nuvola ricavata da SEVIRI misurano la stessa grandezza per vie del tutto
indipendenti. Una correlazione alta conferma in un colpo solo navigazione, aggregazione,
allineamento temporale e quantizzazione. Una correlazione bassa dice che qualcosa nella
catena e' rotto.

Non ci si aspetta 1: la CLM e' binaria per pixel mentre ``tcc`` e' una frazione di
copertura modellata, le nuvole sottili sfuggono alla maschera, e ai bordi del dominio la
parallasse sposta le nuvole di decine di chilometri.

Uso:
    python scripts/verifica_maschere.py --campioni 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
CLASSE_NUVOLA = 2
CLASSE_SENZA_DATO = 3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maschere", default="datasets/msg_clm_griglia.zarr")
    parser.add_argument("--era5", default="datasets/era5_slots_g_4slot.zarr")
    parser.add_argument("--campioni", type=int, default=200)
    parser.add_argument("--seme", type=int, default=1234)
    argomenti = parser.parse_args()

    maschere = xr.open_zarr(ROOT / argomenti.maschere, consolidated=True)
    era5 = xr.open_zarr(ROOT / argomenti.era5, consolidated=True)

    osservato = maschere["osservato"].values.astype(bool)
    pixel = maschere["pixel_per_cella"].values
    print(f"Slot con osservazione: {int(osservato.sum())} su {osservato.size}")
    print(f"Celle con almeno un pixel: {int((pixel > 0).sum())} su {pixel.size}")
    print(
        f"Pixel per cella: minimo {int(pixel[pixel > 0].min())}, "
        f"mediana {int(np.median(pixel[pixel > 0]))}, massimo {int(pixel.max())}"
    )

    indici = np.nonzero(osservato)[0]
    if indici.size == 0:
        raise SystemExit("nessuno slot osservato")
    primo, ultimo = maschere["valid_time"].values[indici[[0, -1]]]
    print(f"Copertura temporale: {primo} .. {ultimo}")

    generatore = np.random.default_rng(argomenti.seme)
    scelti = np.sort(
        generatore.choice(indici, size=min(argomenti.campioni, indici.size), replace=False)
    )

    somme = []
    nuvola_tutte = []
    tcc_tutte = []
    for slot in scelti:
        frazioni = maschere["frazioni"].isel(slot=int(slot)).values.astype(np.float32) / 255.0
        somme.append(float(frazioni.sum(axis=0).max()))

        osservabile = frazioni[CLASSE_SENZA_DATO] < 0.5
        utile = osservabile & (pixel >= 10)
        if utile.sum() < 1000:
            continue
        nuvola_tutte.append(frazioni[CLASSE_NUVOLA][utile])
        tcc_tutte.append(era5["tcc"].isel(slot=int(slot)).values[utile])

    print(f"Somma delle classi per cella: massimo osservato {max(somme):.4f} (atteso ~1)")

    nuvola = np.concatenate(nuvola_tutte)
    tcc = np.concatenate(tcc_tutte)
    correlazione = float(np.corrcoef(nuvola, tcc)[0, 1])
    print(f"Celle confrontate: {nuvola.size} su {len(nuvola_tutte)} slot")
    print(f"Frazione nuvolosa SEVIRI: media {nuvola.mean():.3f}")
    print(f"Copertura ERA5 tcc:       media {tcc.mean():.3f}")
    print(f"CORRELAZIONE nuvola-tcc:  {correlazione:.4f}")

    if correlazione > 0.6:
        esito = "OK, la catena regge"
    elif correlazione > 0.3:
        esito = "DEBOLE, da indagare"
    else:
        esito = "FALLITA, qualcosa nella catena e' rotto"
    print(f"Esito: {esito}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
