"""Scarica da CDSE la copertura nevosa CLMS SCE 500 m (MODIS) e la aggrega sul reticolo di H.

Uso:
    python scripts/scarica_copertura_neve.py --config configs/h_feat_1_sole.yaml
    python scripts/scarica_copertura_neve.py --config configs/h_feat_1_sole.yaml \
        --from 2026-01-01 --to 2026-01-10 --store ztemp/neve_prova.zarr

I GeoTIFF restano in memoria e non vengono salvati: su disco va solo lo store giornaliero
(`frazione_neve` 0-100 con 255 senza dati, `pixel_validi` 0-100 %). La ripresa salta i giorni
gia' nel manifest con lo stesso prodotto. Credenziali CDSE da `.env`, mai stampate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from threading import local
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr

from dwf.config import Config
from dwf.credentials import load_env_file
from dwf.data.copertura_neve import (
    NESSUN_DATO,
    ClienteCdse,
    Prodotto,
    aggrega_su_griglia,
    elenca_prodotti,
    estrai_tif,
    leggi_geotiff,
)
from dwf.persistence import rimuovi_cartella

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = PROJECT_ROOT / "datasets" / "copertura_neve_sce500.zarr"
PRIMO_GIORNO = date(2017, 3, 1)
SALVA_MANIFEST_OGNI = 25


def leggi_manifest(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def scrivi_manifest(path: Path, manifest: dict[str, dict[str, Any]]) -> None:
    temporaneo = path.with_suffix(path.suffix + ".part")
    temporaneo.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    # Su Windows un lettore esterno (antivirus, indicizzatore) puo' bloccare il file per un attimo.
    for attesa_s in (0.5, 2.0, 5.0, None):
        try:
            temporaneo.replace(path)
            return
        except PermissionError:
            if attesa_s is None:
                raise
            time.sleep(attesa_s)


def inizializza_store(path: Path, config: Config, giorni: list[date], *, overwrite: bool) -> None:
    latitudini = config.region.latitudes.astype(np.float32)
    longitudini = config.region.longitudes.astype(np.float32)
    asse = np.array(giorni, dtype="datetime64[D]").astype("datetime64[ns]")
    if path.exists() and not overwrite:
        with xr.open_zarr(path, consolidated=True) as esistente:
            stesso_asse = np.array_equal(esistente.giorno.values, asse)
            stessa_griglia = np.array_equal(
                esistente.latitude.values, latitudini
            ) and np.array_equal(esistente.longitude.values, longitudini)
        if not (stesso_asse and stessa_griglia):
            raise SystemExit(f"{path} ha asse o griglia diversi: usare --overwrite")
        return
    if path.exists():
        rimuovi_cartella(path)
    forma = (len(giorni), config.region.n_lat, config.region.n_lon)
    blocchi = (1, config.region.n_lat, config.region.n_lon)
    dims = ("giorno", "latitude", "longitude")
    dataset = xr.Dataset(
        {
            "frazione_neve": (dims, da.full(forma, NESSUN_DATO, dtype=np.uint8, chunks=blocchi)),
            "pixel_validi": (dims, da.zeros(forma, dtype=np.uint8, chunks=blocchi)),
        },
        coords={"giorno": asse, "latitude": latitudini, "longitude": longitudini},
        attrs={
            "source": "CLMS Snow Cover Extent 500 m Europe daily V1, MODIS line, from CDSE",
            "frazione_neve": "mean snow fraction (percent) over valid pixels; 255 = no valid pixel",
            "pixel_validi": "percent of the cell covered by valid pixels (not cloud, sea, outside)",
            "disponibilita": "product of day D is published about 20 UTC: use from slot D+1 00 UTC",
        },
    )
    for nome in ("frazione_neve", "pixel_validi"):
        dataset[nome].encoding["_FillValue"] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_zarr(path, mode="w", consolidated=True, zarr_format=2, compute=False)


def scrivi_giorno(path: Path, posizione: int, frazione: np.ndarray, validi: np.ndarray) -> None:
    dims = ("giorno", "latitude", "longitude")
    xr.Dataset(
        {"frazione_neve": (dims, frazione[np.newaxis]), "pixel_validi": (dims, validi[np.newaxis])}
    ).to_zarr(
        path, mode="r+", region={"giorno": slice(posizione, posizione + 1)}, consolidated=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--from", dest="inizio", type=date.fromisoformat, default=PRIMO_GIORNO)
    parser.add_argument(
        "--to", dest="fine", type=date.fromisoformat, default=date.today() - timedelta(days=1)
    )
    parser.add_argument("--store", type=Path, default=STORE_PATH)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.fine < args.inizio:
        raise SystemExit("Intervallo invertito")
    if not 1 <= args.workers <= 4:
        raise SystemExit("--workers fra 1 e 4 (limite di connessioni CDSE)")

    load_env_file(args.env_file)
    username, password = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not username or not password:
        raise SystemExit("Mancano CDSE_USERNAME e CDSE_PASSWORD (file .env)")

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    latitudini, longitudini = config.region.latitudes, config.region.longitudes
    giorni = [args.inizio + timedelta(days=n) for n in range((args.fine - args.inizio).days + 1)]
    inizializza_store(args.store, config, giorni, overwrite=args.overwrite)
    manifest_path = args.store.with_name(args.store.stem + "_manifest.json")
    manifest = {} if args.overwrite else leggi_manifest(manifest_path)
    posizioni = {giorno: indice for indice, giorno in enumerate(giorni)}

    prodotti = elenca_prodotti(args.inizio, args.fine)
    da_fare = [
        prodotto
        for giorno, prodotto in prodotti.items()
        if manifest.get(giorno.isoformat(), {}).get("prodotto") != prodotto.nome
    ]
    gigabyte = sum(prodotto.byte for prodotto in da_fare) / 1e9
    print(
        f"giorni {len(giorni)}, prodotti {len(prodotti)}, "
        f"da scaricare {len(da_fare)} ({gigabyte:.2f} GB)"
    )

    per_thread = local()

    def elabora(prodotto: Prodotto) -> tuple[Prodotto, np.ndarray, np.ndarray, str, int]:
        if not hasattr(per_thread, "cliente"):
            per_thread.cliente = ClienteCdse(username, password)
        tif = estrai_tif(per_thread.cliente.scarica(prodotto.url))
        valori, sorgente = leggi_geotiff(tif)
        frazione, validi = aggrega_su_griglia(valori, sorgente, latitudini, longitudini)
        return prodotto, frazione, validi, hashlib.sha256(tif).hexdigest(), len(tif)

    avvio, fatti, errori = time.monotonic(), 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as esecutore:
        futuri = {esecutore.submit(elabora, prodotto): prodotto for prodotto in da_fare}
        try:
            for futuro in as_completed(futuri):
                try:
                    prodotto, frazione, validi, impronta, dimensione = futuro.result()
                except Exception as errore:  # un giorno fallito non ferma gli altri
                    errori.append(f"{futuri[futuro].giorno}: {errore}")
                    continue
                scrivi_giorno(args.store, posizioni[prodotto.giorno], frazione, validi)
                con_dati = frazione != NESSUN_DATO
                manifest[prodotto.giorno.isoformat()] = {
                    "prodotto": prodotto.nome,
                    "tif_sha256": impronta,
                    "tif_byte": dimensione,
                    "celle_con_dati": int(con_dati.sum()),
                    "celle_con_neve": int((con_dati & (frazione > 0)).sum()),
                }
                fatti += 1
                if fatti % SALVA_MANIFEST_OGNI == 0:
                    scrivi_manifest(manifest_path, manifest)
                    trascorsi = time.monotonic() - avvio
                    print(
                        f"  {fatti}/{len(da_fare)} in {trascorsi / 60:.1f} min, "
                        f"ultimo {prodotto.giorno}",
                        flush=True,
                    )
        except BaseException:
            # Senza questo, all'uscita dal with i worker scaricherebbero tutta la coda a vuoto.
            esecutore.shutdown(wait=False, cancel_futures=True)
            raise
    scrivi_manifest(manifest_path, manifest)
    mancanti = len(giorni) - len(prodotti)
    print(f"scritti {fatti}, errori {len(errori)}, giorni senza prodotto in catalogo {mancanti}")
    for riga in errori[:20]:
        print("  errore", riga)


if __name__ == "__main__":
    main()
