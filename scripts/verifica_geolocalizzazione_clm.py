"""Verifica della geolocalizzazione delle maschere nuvole SEVIRI, ristretta alle coste.

La prima versione di questa prova non discriminava: la correlazione sull'intero dominio e'
dominata dalla struttura a grande scala (oceano a nord-ovest, continente a sud-est), che
sopravvive a qualunque traslazione. Qui si guardano solo le celle costiere, dove la
maschera terra/mare cambia su poche decine di chilometri, e si scandiscono le traslazioni:
se la navigazione e' corretta il massimo deve cadere esattamente a traslazione nulla.

Uso:
    python scripts/verifica_geolocalizzazione_clm.py --campioni 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dwf.fusione_satellite.cloudmask import CLM_CLASSES, read_cloud_mask
from dwf.fusione_satellite.geostationary import (
    RegularGrid,
    block_lonlat,
    geometry_from_grib,
)

GRID = RegularGrid(north=75.0, west=-40.0, south=10.0, east=60.0, step=0.25)
CLEAR_WATER, CLEAR_LAND = 0, 1
PIXEL_MINIMI = 30
TRASLAZIONI = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)


def carica_lsm(percorso: Path) -> np.ndarray:
    dataset = xr.open_zarr(percorso, consolidated=True)
    valori = dataset["lsm"].values
    while valori.ndim > 2:
        valori = valori[0]
    return np.asarray(valori, dtype=np.float64)


def maschera_costiera(lsm: np.ndarray) -> np.ndarray:
    """Celle in cui la frazione di terra cambia nell'intorno immediato.

    Sono le uniche in cui un errore di geolocalizzazione di poche celle produce un effetto
    misurabile: nell'entroterra o in mare aperto uno spostamento non cambia nulla.
    """
    finestre = np.stack(
        [
            np.roll(np.roll(lsm, dy, axis=0), dx, axis=1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
    )
    return (finestre.max(axis=0) - finestre.min(axis=0)) > 0.5


def lonlat_completi(geometria, blocco: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forma = (geometria.ny, geometria.nx)
    latitudine = np.empty(forma, dtype=np.float32)
    longitudine = np.empty(forma, dtype=np.float32)
    valido = np.empty(forma, dtype=bool)
    for inizio in range(0, geometria.ny, blocco):
        fine = min(inizio + blocco, geometria.ny)
        lat, lon, ok = block_lonlat(geometria, inizio, fine)
        latitudine[inizio:fine] = lat
        longitudine[inizio:fine] = lon
        valido[inizio:fine] = ok
    return latitudine.reshape(-1), longitudine.reshape(-1), valido.reshape(-1)


def indice_celle(
    latitudine: np.ndarray,
    longitudine: np.ndarray,
    valido: np.ndarray,
    spostamento_lat: float,
    spostamento_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    righe = np.rint((GRID.north - (latitudine + spostamento_lat)) / GRID.step)
    colonne = np.rint(((longitudine + spostamento_lon) - GRID.west) / GRID.step)
    dentro = (
        valido
        & (righe >= 0)
        & (righe < GRID.height)
        & (colonne >= 0)
        & (colonne < GRID.width)
    )
    righe = np.where(dentro, righe, 0).astype(np.int32)
    colonne = np.where(dentro, colonne, 0).astype(np.int32)
    return righe * GRID.width + colonne, dentro


def conteggi(scene: list[np.ndarray], indice: np.ndarray, dentro: np.ndarray) -> np.ndarray:
    totale = np.zeros(GRID.n_cells * CLM_CLASSES, dtype=np.int64)
    celle = indice[dentro].astype(np.int64)
    for scena in scene:
        codici = celle * CLM_CLASSES + scena[dentro].astype(np.int64)
        totale += np.bincount(codici, minlength=GRID.n_cells * CLM_CLASSES)
    return totale.reshape(GRID.n_cells, CLM_CLASSES)


def punteggio(conta: np.ndarray, lsm_piatto: np.ndarray, costa_piatta: np.ndarray) -> tuple[float, int]:
    sereno = conta[:, CLEAR_WATER] + conta[:, CLEAR_LAND]
    utilizzabili = costa_piatta & (sereno >= PIXEL_MINIMI)
    if utilizzabili.sum() < 200:
        return float("nan"), int(utilizzabili.sum())
    quota = conta[utilizzabili, CLEAR_LAND] / sereno[utilizzabili]
    riferimento = lsm_piatto[utilizzabili]
    if quota.std() == 0 or riferimento.std() == 0:
        return float("nan"), int(utilizzabili.sum())
    return float(np.corrcoef(quota, riferimento)[0, 1]), int(utilizzabili.sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--radice", default="datasets/raw_meteosat_clm_full")
    parser.add_argument("--statico", default="datasets/era5_static.zarr")
    parser.add_argument("--campioni", type=int, default=4)
    argomenti = parser.parse_args()

    lsm = carica_lsm(ROOT / argomenti.statico)
    costa = maschera_costiera(lsm)
    print(f"Celle costiere: {int(costa.sum())} su {lsm.size}")

    tutti = sorted((ROOT / argomenti.radice).glob("*/*/*.zip"))
    passo = max(1, len(tutti) // argomenti.campioni)
    archivi = tutti[::passo][: argomenti.campioni]

    scene = []
    chiavi_per_file = []
    for archivio in archivi:
        classi, chiavi = read_cloud_mask(archivio)
        scene.append(classi.reshape(-1))
        chiavi_per_file.append((archivio.name, chiavi["dx"], chiavi["dy"]))
        print(f"  {archivio.name} dx={chiavi['dx']} dy={chiavi['dy']}")

    if len({(dx, dy) for _, dx, dy in chiavi_per_file}) > 1:
        print("Attenzione: dx/dy non sono costanti nell'archivio, vedi sopra.")

    geometria = geometry_from_grib(chiavi, step_source="nominal")
    print('Segni di scansione:', geometria.x_sign, geometria.y_sign)
    print(f"Passo nominale: x {geometria.x_step:.6e} rad, y {geometria.y_step:.6e} rad")
    latitudine, longitudine, valido = lonlat_completi(geometria)
    print(f"Pixel sul disco: {int(valido.sum())}")

    lsm_piatto = lsm.reshape(-1)
    costa_piatta = costa.reshape(-1)

    for asse in ("latitudine", "longitudine"):
        print(f"\nScansione in {asse}:")
        migliore = (float("-inf"), None)
        for spostamento in TRASLAZIONI:
            dlat = spostamento if asse == "latitudine" else 0.0
            dlon = spostamento if asse == "longitudine" else 0.0
            indice, dentro = indice_celle(latitudine, longitudine, valido, dlat, dlon)
            conta = conteggi(scene, indice, dentro)
            valore, celle = punteggio(conta, lsm_piatto, costa_piatta)
            marcatore = " <- allineato" if spostamento == 0.0 else ""
            print(f"  {spostamento:+.2f} gradi  correlazione {valore: .4f}  celle {celle}{marcatore}")
            if valore > migliore[0]:
                migliore = (valore, spostamento)
        esito = "OK" if migliore[1] == 0.0 else "SOSPETTO"
        print(f"  massimo a {migliore[1]:+.2f} gradi -> {esito}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
