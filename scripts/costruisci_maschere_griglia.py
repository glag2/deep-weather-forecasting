"""Riproietta le maschere nuvole SEVIRI sulla griglia ERA5 e le salva come frazioni di classe.

Per ogni slot a sei ore produce la frazione di ciascuna classe CLM dentro ogni cella ERA5.
Aggregare, invece di campionare il pixel piu' vicino, e' l'unica scelta sensata: una cella
a 0.25 gradi contiene decine di pixel SEVIRI, e la frazione nuvolosa e' proprio la
grandezza confrontabile con ``tcc``.

La geometria e' statica, quindi la mappa pixel-cella si calcola una volta sola e si riusa.
Anche il numero di pixel per cella e' statico e viene salvato come campo a se', non
ripetuto per ogni istante.

Il lavoro e' ripartibile e riavviabile: ``osservato`` tiene traccia degli slot gia'
scritti, e ``--da``/``--a`` permettono di dividere il periodo fra piu' processi purche' i
limiti siano allineati ai chunk.

Uso:
    python scripts/costruisci_maschere_griglia.py --da 0 --a 4096
    python scripts/costruisci_maschere_griglia.py            # tutto, riprendendo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dwf.fusione_satellite.cloudmask import CLM_CLASSES, read_cloud_mask  # noqa: E402
from dwf.fusione_satellite.geostationary import (  # noqa: E402
    RegularGrid,
    build_cell_index,
    geometry_from_grib,
)

GRID = RegularGrid(north=75.0, west=-40.0, south=10.0, east=60.0, step=0.25)
BLOCCO_SLOT = 16
NOMI_CLASSE = ("sereno_acqua", "sereno_terra", "nuvola", "senza_dato")


def mappa_archivi(manifest: Path) -> dict[str, dict]:
    """Da istante UTC al record del manifest, tenendo solo gli archivi presenti su disco."""
    per_istante: dict[str, dict] = {}
    with manifest.open(encoding="utf-8") as sorgente:
        for riga in sorgente:
            riga = riga.strip()
            if not riga:
                continue
            record = json.loads(riga)
            percorso = record.get("path")
            istante = record.get("target_utc")
            if not percorso or not istante:
                continue
            if Path(percorso).exists():
                per_istante[istante] = record
    return per_istante


def eta_minuti(record: dict) -> int:
    """Quanto e' vecchia la scena usata per riempire lo slot.

    Il campo esiste solo per gli istanti riempiti in avanti; altrove l'osservazione e'
    contemporanea allo slot e l'eta' e' nulla.
    """
    valore = record.get("source_offset_minutes", 0)
    try:
        return int(abs(float(valore)))
    except (TypeError, ValueError):
        return 0


def chiave_istante(momento: np.datetime64) -> str:
    return np.datetime_as_string(momento, unit="m").replace("-", "").replace(":", "")[:13] + "Z"


def verifica_griglia(latitudini: np.ndarray, longitudini: np.ndarray) -> None:
    """La griglia dello store deve coincidere con quella usata per la mappa dei pixel.

    Se divergessero, ogni cella riceverebbe i pixel sbagliati senza che nulla lo segnali.
    """
    atteso = (GRID.height, GRID.width)
    trovato = (latitudini.size, longitudini.size)
    if trovato != atteso:
        raise SystemExit(f"griglia ERA5 {trovato}, attesa {atteso}")
    if not np.isclose(latitudini[0], GRID.north) or not np.isclose(latitudini[-1], GRID.south):
        raise SystemExit(
            f"latitudini da {latitudini[0]} a {latitudini[-1]}, attese {GRID.north}..{GRID.south}"
        )
    if not np.isclose(longitudini[0], GRID.west) or not np.isclose(longitudini[-1], GRID.east):
        raise SystemExit(
            f"longitudini da {longitudini[0]} a {longitudini[-1]}, attese {GRID.west}..{GRID.east}"
        )


def prepara_indice(archivio: Path, cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mappa pixel-cella e conteggio di pixel per cella, con cache su disco."""
    if cache.exists():
        dati = np.load(cache)
        return dati["indice"], dati["dentro"], dati["pixel_per_cella"]

    _, chiavi = read_cloud_mask(archivio)
    geometria = geometry_from_grib(chiavi, step_source="nominal")
    indice, dentro = build_cell_index(geometria, GRID)
    conteggio = np.bincount(indice[dentro].astype(np.int64), minlength=GRID.n_cells)
    pixel_per_cella = conteggio.reshape(GRID.height, GRID.width).astype(np.int32)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, indice=indice, dentro=dentro, pixel_per_cella=pixel_per_cella)
    return indice, dentro, pixel_per_cella


def inizializza_store(
    destinazione: Path,
    tempi: np.ndarray,
    pixel_per_cella: np.ndarray,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
) -> None:
    import dask.array as da

    n_slot = tempi.size
    # Inizializzazione pigra: materializzare qui i chunk vuoti costerebbe minuti e spazio.
    vuoto = xr.Dataset(
        {
            "frazioni": (
                ("slot", "classe", "latitude", "longitude"),
                da.zeros(
                    (n_slot, CLM_CLASSES, GRID.height, GRID.width),
                    dtype=np.uint8,
                    chunks=(BLOCCO_SLOT, CLM_CLASSES, GRID.height, GRID.width),
                ),
            ),
            "osservato": (("slot",), np.zeros(n_slot, dtype=np.uint8)),
            "eta_minuti": (("slot",), np.zeros(n_slot, dtype=np.int16)),
            "pixel_per_cella": (("latitude", "longitude"), pixel_per_cella),
        },
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "classe": np.array(NOMI_CLASSE, dtype=object),
            "latitude": latitudini,
            "longitude": longitudini,
            "valid_time": (("slot",), tempi),
        },
    )
    vuoto.to_zarr(
        destinazione,
        mode="w",
        consolidated=True,
        zarr_format=2,
        write_empty_chunks=False,
        compute=False,
    )


def frazioni_slot(archivio: Path, indice: np.ndarray, dentro: np.ndarray) -> np.ndarray:
    classi, _ = read_cloud_mask(archivio)
    piatte = classi.reshape(-1)
    codici = indice[dentro].astype(np.int64) * CLM_CLASSES + piatte[dentro].astype(np.int64)
    conta = np.bincount(codici, minlength=GRID.n_cells * CLM_CLASSES).reshape(
        GRID.n_cells, CLM_CLASSES
    )
    totale = conta.sum(axis=1)
    quote = np.zeros((GRID.n_cells, CLM_CLASSES), dtype=np.float32)
    pieni = totale > 0
    quote[pieni] = conta[pieni] / totale[pieni, None]
    # Quantizzazione a 8 bit: 1/255 di frazione e' ben sotto l'incertezza di
    # geolocalizzazione, e dimezza abbondantemente lo spazio occupato.
    scala = np.rint(quote * 255.0).astype(np.uint8)
    return scala.reshape(GRID.height, GRID.width, CLM_CLASSES).transpose(2, 0, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--era5", default="datasets/era5_slots_g_4slot.zarr")
    parser.add_argument("--radice", default="datasets/raw_meteosat_clm_full")
    parser.add_argument("--destinazione", default="datasets/msg_clm_griglia.zarr")
    parser.add_argument("--da", type=int, default=0)
    parser.add_argument("--a", type=int, default=-1)
    parser.add_argument("--forza", action="store_true")
    argomenti = parser.parse_args()

    era5 = xr.open_zarr(ROOT / argomenti.era5, consolidated=True)
    tempi = era5["valid_time"].values
    latitudini = era5["latitude"].values
    longitudini = era5["longitude"].values
    verifica_griglia(latitudini, longitudini)
    n_slot = tempi.size
    inizio = argomenti.da
    fine = n_slot if argomenti.a < 0 else min(argomenti.a, n_slot)
    if inizio % BLOCCO_SLOT or (fine % BLOCCO_SLOT and fine != n_slot):
        raise SystemExit(f"--da e --a devono essere multipli di {BLOCCO_SLOT}")

    radice = ROOT / argomenti.radice
    archivi = mappa_archivi(radice / "manifest.jsonl")
    print(f"Slot ERA5: {n_slot} | archivi disponibili: {len(archivi)}")

    primo = next(iter(archivi.values()))["path"]
    indice, dentro, pixel_per_cella = prepara_indice(
        Path(primo), ROOT / "datasets/tables_g_4slot/indice_seviri.npz"
    )
    print(
        f"Pixel dentro il dominio: {int(dentro.sum())} | "
        f"celle coperte: {int((pixel_per_cella > 0).sum())} su {GRID.n_cells}"
    )

    destinazione = ROOT / argomenti.destinazione
    if not destinazione.exists():
        inizializza_store(destinazione, tempi, pixel_per_cella, latitudini, longitudini)
        print(f"Store creato: {destinazione}")

    gia_fatto = xr.open_zarr(destinazione, consolidated=True)["osservato"].values

    avvio = time.time()
    scritti = 0
    for blocco in range(inizio, fine, BLOCCO_SLOT):
        limite = min(blocco + BLOCCO_SLOT, fine)
        if not argomenti.forza and gia_fatto[blocco:limite].all():
            continue

        frazioni = np.zeros((limite - blocco, CLM_CLASSES, GRID.height, GRID.width), dtype=np.uint8)
        osservato = np.zeros(limite - blocco, dtype=np.uint8)
        eta = np.zeros(limite - blocco, dtype=np.int16)

        for posizione, slot in enumerate(range(blocco, limite)):
            record = archivi.get(chiave_istante(tempi[slot]))
            if record is None:
                continue
            frazioni[posizione] = frazioni_slot(Path(record["path"]), indice, dentro)
            osservato[posizione] = 1
            eta[posizione] = eta_minuti(record)

        pezzo = xr.Dataset(
            {
                "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
                "osservato": (("slot",), osservato),
                "eta_minuti": (("slot",), eta),
            }
        )
        pezzo.to_zarr(destinazione, region={"slot": slice(blocco, limite)})
        scritti += int(osservato.sum())

        if (blocco - inizio) % (BLOCCO_SLOT * 32) == 0:
            trascorso = time.time() - avvio
            fatti = limite - inizio
            print(
                f"  slot {limite}/{fine} ({100 * fatti // max(1, fine - inizio)}%) "
                f"- osservati {scritti} - {trascorso:.0f} s",
                flush=True,
            )

    print(f"Slot con osservazione scritti: {scritti}")
    print(f"Tempo totale: {time.time() - avvio:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
