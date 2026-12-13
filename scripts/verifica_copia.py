"""Confronta le statistiche della copia locale con quelle prodotte sul PC di origine.

Il conteggio dei file non distingue un file integro da uno troncato o alterato. Qui si
rilegge l'intero store e si ricalcolano per ogni slot e ogni variabile il numero di valori
validi, i NaN, minimo, massimo e media, confrontandoli con ``slot_stats.parquet``, che e'
stata prodotta dalla finalizzazione sulla macchina di origine.

E' una verifica di contenuto, non di forma, e il riferimento esiste gia': non serve
ricalcolare hash di un centinaio di gigabyte confrontandoli con l'altra macchina.

I conteggi devono coincidere esattamente. Le statistiche in virgola mobile possono
differire di pochissimo perche' l'ordine delle somme cambia con la forma dei blocchi: la
soglia serve a distinguere questo dal dato corrotto, non a essere indulgenti.

Uso:
    python scripts/verifica_copia.py
    python scripts/verifica_copia.py --blocco 256 --variabili t2m tp
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
TOLLERANZA_RELATIVA = 1e-5


def variabili_dinamiche(dataset: xr.Dataset) -> list[str]:
    return sorted(nome for nome, campo in dataset.data_vars.items() if "slot" in campo.dims)


def statistiche_locali(
    dataset: xr.Dataset, variabili: list[str], blocco: int
) -> dict[str, np.ndarray]:
    n_slot = dataset.sizes["slot"]
    forma = (n_slot, len(variabili))
    risultato = {
        "n_valid": np.zeros(forma, dtype=np.int64),
        "n_nan": np.zeros(forma, dtype=np.int64),
        "minimum": np.full(forma, np.nan, dtype=np.float64),
        "maximum": np.full(forma, np.nan, dtype=np.float64),
        "mean": np.full(forma, np.nan, dtype=np.float64),
    }

    avvio = time.time()
    for inizio in range(0, n_slot, blocco):
        fine = min(inizio + blocco, n_slot)
        for colonna, nome in enumerate(variabili):
            valori = dataset[nome].isel(slot=slice(inizio, fine)).values.astype(np.float64)
            piatti = valori.reshape(valori.shape[0], -1)
            finiti = np.isfinite(piatti)
            risultato["n_valid"][inizio:fine, colonna] = finiti.sum(axis=1)
            risultato["n_nan"][inizio:fine, colonna] = (~finiti).sum(axis=1)
            # Gli slot interamente vuoti esistono e sono noti (agosto 2026): silenziare
            # solo questo avviso evita che nasconda quelli veri.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                warnings.filterwarnings("ignore", message="Mean of empty slice")
                risultato["minimum"][inizio:fine, colonna] = np.nanmin(piatti, axis=1)
                risultato["maximum"][inizio:fine, colonna] = np.nanmax(piatti, axis=1)
                risultato["mean"][inizio:fine, colonna] = np.nanmean(piatti, axis=1)
        if inizio % (blocco * 20) == 0:
            print(
                f"  {fine}/{n_slot} ({100 * fine // n_slot}%) - {time.time() - avvio:.0f} s",
                flush=True,
            )
    return risultato


def confronta(
    riferimento: pl.DataFrame,
    calcolate: dict[str, np.ndarray],
    variabili: list[str],
) -> int:
    problemi = 0
    for colonna, nome in enumerate(variabili):
        atteso = riferimento.filter(pl.col("variable") == nome).sort("slot_index")
        if atteso.height != calcolate["n_valid"].shape[0]:
            print(
                f"  {nome}: righe di riferimento {atteso.height}, slot "
                    f"{calcolate['n_valid'].shape[0]}"
            )
            problemi += 1
            continue

        for campo in ("n_valid", "n_nan"):
            differenti = np.nonzero(atteso[campo].to_numpy() != calcolate[campo][:, colonna])[0]
            if differenti.size:
                print(
                    f"  {nome}/{campo}: {differenti.size} slot diversi, primi "
                        f"{differenti[:5].tolist()}"
                )
                problemi += differenti.size

        for campo in ("minimum", "maximum", "mean"):
            atteso_valori = atteso[campo].to_numpy()
            nostri = calcolate[campo][:, colonna]
            entrambi = np.isfinite(atteso_valori) & np.isfinite(nostri)
            scala = np.maximum(np.abs(atteso_valori[entrambi]), 1.0)
            scarto = np.abs(atteso_valori[entrambi] - nostri[entrambi]) / scala
            oltre = np.nonzero(scarto > TOLLERANZA_RELATIVA)[0]
            if oltre.size:
                print(
                    f"  {nome}/{campo}: {oltre.size} slot oltre tolleranza, "
                    f"scarto massimo {scarto.max():.3e}"
                )
                problemi += oltre.size
            elif scarto.size:
                print(f"  {nome}/{campo}: ok, scarto massimo {scarto.max():.3e}")
    return problemi


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="datasets/era5_slots_g_4slot.zarr")
    parser.add_argument("--riferimento", default="datasets/tables_g_4slot/slot_stats.parquet")
    parser.add_argument("--blocco", type=int, default=128)
    parser.add_argument("--variabili", nargs="*", default=None)
    argomenti = parser.parse_args()

    dataset = xr.open_zarr(ROOT / argomenti.store, consolidated=True)
    variabili = argomenti.variabili or variabili_dinamiche(dataset)
    print(f"Store: {ROOT / argomenti.store}")
    print(f"Slot: {dataset.sizes['slot']} | variabili: {len(variabili)}")

    riferimento = pl.read_parquet(ROOT / argomenti.riferimento)
    calcolate = statistiche_locali(dataset, variabili, argomenti.blocco)

    print("\nConfronto con il riferimento prodotto sulla macchina di origine:")
    problemi = confronta(riferimento, calcolate, variabili)

    if problemi:
        print(f"\nESITO: {problemi} discordanze. La copia NON e' integra.")
        return 1
    print("\nESITO: nessuna discordanza. La copia e' integra.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
