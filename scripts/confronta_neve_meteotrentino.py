"""Neve fresca a 24 h: ERA5 (il bersaglio di H) contro i rilievi dei campi neve di Meteotrentino.

Per ogni campo prende la cella ERA5 piu' vicina e somma `sf` delle 24 ore che finiscono alle 06 UTC
del giorno del rilievo (slot 12 e 18 del giorno prima, 00 e 06 del giorno), contro l'acqua
equivalente della neve fresca osservata (`dwf.data.meteotrentino`). Dice quanto ERA5, cioe' cio'
che H impara a prevedere, sbaglia gia' rispetto alla neve vera, per soglia e fascia di quota. Il
periodo riservato R (01/10/2023-30/09/2025) e' escluso: nessuna scelta puo' guardarlo.

Uso:
    python scripts/confronta_neve_meteotrentino.py --config configs/h_6h_base.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.meteotrentino import leggi_campi, leggi_rilievi
from dwf.data.topography import quota_in_metri
from dwf.neve24 import SOGLIE_MM, metriche_da_conteggi
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARTELLA = PROJECT_ROOT / "datasets" / "stazioni" / "meteotrentino"
PERIODO_R = (pd.Timestamp("2023-10-01"), pd.Timestamp("2025-09-30"))
FASCE_M = ((0, 1500), (1500, 2000), (2000, 4000))


def sf_24h_alle_06(sf_mm: pd.DataFrame) -> pd.DataFrame:
    """Somma delle quattro 6 ore che finiscono alle 06 UTC, indicizzata per giorno."""
    somma = sf_mm.rolling(4, min_periods=4).sum()
    alle_06 = somma[somma.index.hour == 6]
    alle_06.index = alle_06.index.normalize()
    return alle_06


def metriche_per_soglia(coppie: pd.DataFrame) -> list[dict[str, object]]:
    righe = []
    for soglia in SOGLIE_MM:
        osservato = coppie["swe_mm"].to_numpy() >= soglia
        previsto = coppie["era5_mm"].to_numpy() >= soglia
        tabella = np.array([
            np.count_nonzero(previsto & osservato), np.count_nonzero(previsto & ~osservato),
            np.count_nonzero(~previsto & osservato), np.count_nonzero(~previsto & ~osservato),
        ])
        righe.append({
            "soglia_mm": soglia,
            "giorni_evento": int(coppie.loc[osservato, "data"].nunique()),
            **metriche_da_conteggi(tabella),
        })
    return righe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = Config.load(args.config, project_root=PROJECT_ROOT)

    campi = leggi_campi(CARTELLA)
    rilievi = leggi_rilievi(CARTELLA)
    rilievi = rilievi[rilievi["campo"].isin(campi) & rilievi["swe_mm"].notna()]
    rilievi = rilievi[(rilievi["data"] < PERIODO_R[0]) | (rilievi["data"] > PERIODO_R[1])]

    store = xr.open_zarr(config.zarr_path, consolidated=True)
    latitudini, longitudini = store["latitude"].values, store["longitude"].values
    statici = xr.open_zarr(config.static_path, consolidated=True)
    quota_celle = quota_in_metri(np.asarray(statici["z"].values))
    indici = {
        codice: (int(np.abs(latitudini - campo.lat).argmin()),
                 int(np.abs(longitudini - campo.lon).argmin()))
        for codice, campo in campi.items()
    }
    celle = sorted(set(indici.values()))
    punti_lat = xr.DataArray([c[0] for c in celle], dims="cella")
    punti_lon = xr.DataArray([c[1] for c in celle], dims="cella")
    print(f"{len(rilievi)} rilievi su {rilievi['campo'].nunique()} campi, {len(celle)} celle ERA5",
          flush=True)
    serie = store["sf"].isel(latitude=punti_lat, longitude=punti_lon).values * 1000.0
    tempi = pd.to_datetime(store["valid_time"].values)
    giornaliere = sf_24h_alle_06(pd.DataFrame(serie, index=tempi, columns=range(len(celle))))

    posizione = {cella: indice for indice, cella in enumerate(celle)}
    rilievi = rilievi.assign(
        colonna=[posizione[indici[c]] for c in rilievi["campo"]],
        quota_campo=[campi[c].quota_m for c in rilievi["campo"]],
        quota_cella=[float(quota_celle[indici[c]]) for c in rilievi["campo"]],
    )
    rilievi = rilievi[rilievi["data"].isin(giornaliere.index)]
    rilievi["era5_mm"] = giornaliere.to_numpy()[
        giornaliere.index.get_indexer(rilievi["data"]), rilievi["colonna"].to_numpy()
    ]
    coppie = rilievi.drop(columns="colonna").reset_index(drop=True)
    uscita = CARTELLA / "neve_era5_coppie.csv"
    coppie.to_csv(uscita, index=False)

    gruppi = {"tutti": coppie} | {
        f"{basso}-{alto} m": coppie[(coppie.quota_campo >= basso) & (coppie.quota_campo < alto)]
        for basso, alto in FASCE_M
    }
    print(f"\ncoppie campo-giorno {len(coppie)}, periodo {coppie.data.min().date()} - "
          f"{coppie.data.max().date()} (R escluso); salvate in {uscita}")
    print(f"{'gruppo':<14} {'n':>6} {'campi':>5} {'dquota':>7} {'oss':>6} {'era5':>6} "
          f"{'corr':>5} {'soglia':>6} {'giorni':>6} {'POD':>6} {'FAR':>6} {'bias':>6} {'SEDI':>6}")
    for nome, parte in gruppi.items():
        dquota = float((parte.quota_cella - parte.quota_campo).median())
        corr = float(np.corrcoef(parte.swe_mm, parte.era5_mm)[0, 1])
        for riga in metriche_per_soglia(parte):
            falsi = riga["falsi_allarmi"] / max(riga["successi"] + riga["falsi_allarmi"], 1)
            print(
                f"{nome:<14} {len(parte):>6} {parte.campo.nunique():>5} {dquota:>7.0f} "
                f"{parte.swe_mm.mean():>6.2f} {parte.era5_mm.mean():>6.2f} {corr:>5.2f} "
                f"{riga['soglia_mm']:>6.0f} {riga['giorni_evento']:>6} "
                f"{riga['tasso_successi']:>6.3f} {falsi:>6.3f} {riga['bias_frequenza']:>6.2f} "
                f"{riga['sedi']:>6.3f}"
            )
    misurata = coppie[~coppie.swe_stimata & (coppie.hn_cm > 0)]
    print(f"\nsolo densita' misurata ({len(misurata)} coppie con neve): "
          f"oss {misurata.swe_mm.mean():.2f} mm, era5 {misurata.era5_mm.mean():.2f} mm")


if __name__ == "__main__":
    with registra_esecuzione("confronta_neve_meteotrentino"):
        main()
