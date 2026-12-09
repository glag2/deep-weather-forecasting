"""Scarica IMERG Late V07 ritagliato sul dominio e lo accumula a 6 ore sul reticolo di H.

Uso:
    python scripts/scarica_imerg.py --config configs/h_6h_base.yaml \
        --from 2019-01-01 --to 2019-01-31
    python scripts/scarica_imerg.py --config configs/h_6h_base.yaml   # 2002-01-01 -> ieri

Su disco va solo `datasets/imerg_late_6h.zarr` (`tp_imerg` in metri, float32, NaN dove manca
una mezz'ora) con manifest; i file IMERG restano in memoria. La ripresa salta gli slot gia' nel
manifest; con un `--to` piu' avanti l'asse del tempo si allunga (stesso `--from`), cosi' lo
stesso comando aggiorna lo store ogni giorno. Prima di partire e durante il lavoro controlla
che restino almeno `--min-free-gb` GB liberi. Credenziali Earthdata da `.env`, mai stampate.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import local
from typing import Any

import dask.array as da
import numpy as np
import requests
import xarray as xr

from dwf.config import Config
from dwf.credentials import load_env_file
from dwf.data.imerg import (
    ClienteEarthdata,
    ImergError,
    Ritaglio,
    accumulo_6h,
    elenca_mezzore,
    leggi_mezzora,
    mezzore_dello_slot,
    url_mezzora,
)
from dwf.persistence import rimuovi_cartella

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = PROJECT_ROOT / "datasets" / "imerg_late_6h.zarr"
PRIMO_GIORNO = date(2002, 1, 1)
SALVA_MANIFEST_OGNI = 20
TENTATIVI_CATALOGO = 5
ATTESA_CATALOGO_S = 60
ATTRIBUTI_STORE = {
    "source": "NASA GPM IMERG Late Run V07 half-hourly (GPM_3IMERGHHL.07), GES DISC",
    "units": "m",
    "accum_window_hours": 6,
    "accum_alignment": "precedente",
    "nota": "somma delle 12 mezz'ore in (t-6h, t], media conservativa 0,1 -> 0,25 gradi",
}


def elenca_con_tentativi(inizio: datetime, fine: datetime) -> dict[datetime, str]:
    """`elenca_mezzore` ritentato: il catalogo CMR a volte non risponde per minuti."""
    for tentativo in range(1, TENTATIVI_CATALOGO + 1):
        try:
            return elenca_mezzore(inizio, fine)
        except requests.RequestException as errore:
            if tentativo == TENTATIVI_CATALOGO:
                raise
            print(f"catalogo, tentativo {tentativo} fallito ({errore}); riprovo", flush=True)
            time.sleep(ATTESA_CATALOGO_S * tentativo)
    raise AssertionError("irraggiungibile")


def leggi_manifest(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def scrivi_manifest(path: Path, manifest: dict[str, dict[str, Any]]) -> None:
    temporaneo = path.with_suffix(path.suffix + ".part")
    temporaneo.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    # Su Windows un lettore esterno (antivirus, indicizzatore) puo' bloccare il file per un attimo.
    for attesa_s in (0.5, 2.0, 5.0, 15.0, 30.0, None):
        try:
            temporaneo.replace(path)
            return
        except PermissionError:
            if attesa_s is None:
                # Non fermare il download: gli slot gia' scritti nel manifest vecchio si
                # riscaricano alla ripresa, e il prossimo salvataggio riprova.
                print(f"manifest non aggiornato (file bloccato): {path}", flush=True)
                return
            time.sleep(attesa_s)


def spazio_libero_gb(path: Path) -> float:
    return shutil.disk_usage(path.anchor or path).free / 1e9


def inizializza_store(path: Path, config: Config, slot: list[datetime], *, overwrite: bool) -> None:
    latitudini = config.region.latitudes.astype(np.float32)
    longitudini = config.region.longitudes.astype(np.float32)
    asse = np.array(slot, dtype="datetime64[ns]")
    if path.exists() and not overwrite:
        with xr.open_zarr(path, consolidated=True) as esistente:
            attuale = esistente.time.values
            stessa_griglia = np.array_equal(
                esistente.latitude.values, latitudini
            ) and np.array_equal(esistente.longitude.values, longitudini)
        presenti = len(attuale)
        # L'asse puo' solo allungarsi: gli indici degli slot gia' scritti non cambiano.
        if not stessa_griglia or presenti > len(asse) or not np.array_equal(
            attuale, asse[:presenti]
        ):
            raise SystemExit(f"{path} ha asse o griglia diversi: usare --overwrite")
        if presenti < len(asse):
            nuovi = asse[presenti:]
            forma = (len(nuovi), config.region.n_lat, config.region.n_lon)
            xr.Dataset(
                {
                    "tp_imerg": (
                        ("time", "latitude", "longitude"),
                        da.full(forma, np.nan, dtype=np.float32, chunks=(1, *forma[1:])),
                    )
                },
                coords={"time": nuovi, "latitude": latitudini, "longitude": longitudini},
                # Con `append_dim` gli attributi globali diventano quelli del dataset scritto.
                attrs=ATTRIBUTI_STORE,
            ).to_zarr(path, append_dim="time", consolidated=True)
            print(f"store esteso di {len(nuovi)} slot fino a {nuovi[-1]}", flush=True)
        return
    if path.exists():
        rimuovi_cartella(path)
    forma = (len(slot), config.region.n_lat, config.region.n_lon)
    dataset = xr.Dataset(
        {
            "tp_imerg": (
                ("time", "latitude", "longitude"),
                da.full(forma, np.nan, dtype=np.float32, chunks=(1, *forma[1:])),
            )
        },
        coords={"time": asse, "latitude": latitudini, "longitude": longitudini},
        attrs=ATTRIBUTI_STORE,
    )
    dataset["tp_imerg"].encoding["_FillValue"] = np.float32(np.nan)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_zarr(path, mode="w", consolidated=True, zarr_format=2, compute=False)


def scrivi_slot(path: Path, posizione: int, campo: np.ndarray) -> None:
    xr.Dataset({"tp_imerg": (("time", "latitude", "longitude"), campo[np.newaxis])}).to_zarr(
        path, mode="r+", region={"time": slice(posizione, posizione + 1)}, consolidated=False
    )


def blocchi_mensili(inizio: date, fine: date) -> list[tuple[date, date]]:
    blocchi, corrente = [], inizio
    while corrente <= fine:
        prossimo = (corrente.replace(day=1) + timedelta(days=32)).replace(day=1)
        blocchi.append((corrente, min(prossimo - timedelta(days=1), fine)))
        corrente = prossimo
    return blocchi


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
    parser.add_argument("--min-free-gb", type=float, default=80.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.fine < args.inizio:
        raise SystemExit("Intervallo invertito")
    if not 1 <= args.workers <= 8:
        raise SystemExit("--workers fra 1 e 8")
    if spazio_libero_gb(args.store.resolve()) < args.min_free_gb:
        raise SystemExit(f"Meno di {args.min_free_gb} GB liberi: download non avviato")

    load_env_file(args.env_file)
    username, password = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not username or not password:
        raise SystemExit("Mancano EARTHDATA_USERNAME e EARTHDATA_PASSWORD (file .env)")

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    ritaglio = Ritaglio.per_griglia(config.region.latitudes, config.region.longitudes)
    primo_slot = datetime.combine(args.inizio, datetime.min.time())
    numero = ((args.fine - args.inizio).days + 1) * 4
    slot = [primo_slot + timedelta(hours=6 * passo) for passo in range(numero)]
    inizializza_store(args.store, config, slot, overwrite=args.overwrite)
    manifest_path = args.store.with_name(args.store.stem + "_manifest.json")
    manifest = {} if args.overwrite else leggi_manifest(manifest_path)
    posizioni = {istante: indice for indice, istante in enumerate(slot)}
    per_thread = local()

    def elabora(istante: datetime, granuli: list[str]) -> tuple[datetime, np.ndarray, list[str]]:
        if not hasattr(per_thread, "cliente"):
            per_thread.cliente = ClienteEarthdata(username, password)
        medie = []
        for atteso, granulo in zip(mezzore_dello_slot(istante), granuli, strict=True):
            letto, campo = leggi_mezzora(
                per_thread.cliente.scarica(url_mezzora(granulo, ritaglio)), ritaglio
            )
            if letto != atteso:
                raise ImergError(f"{granulo}: istante {letto}, atteso {atteso}")
            medie.append(ritaglio.aggrega(campo))
        return istante, accumulo_6h(medie), granuli

    avvio, fatti, errori = time.monotonic(), 0, []
    for inizio_blocco, fine_blocco in blocchi_mensili(args.inizio, args.fine):
        da_fare = [
            istante
            for istante in slot
            if inizio_blocco <= istante.date() <= fine_blocco
            and istante.isoformat() not in manifest
        ]
        if not da_fare:
            continue
        if spazio_libero_gb(args.store.resolve()) < args.min_free_gb:
            print(f"fermo: meno di {args.min_free_gb} GB liberi")
            break
        catalogo = elenca_con_tentativi(
            da_fare[0] - timedelta(hours=6), da_fare[-1] + timedelta(minutes=1)
        )
        lavori = {}
        for istante in da_fare:
            granuli = [catalogo.get(mezzora) for mezzora in mezzore_dello_slot(istante)]
            if None in granuli:
                errori.append(f"{istante}: {granuli.count(None)} mezz'ore assenti nel catalogo")
                continue
            lavori[istante] = granuli
        with ThreadPoolExecutor(max_workers=args.workers) as esecutore:
            futuri = {esecutore.submit(elabora, ist, gr): ist for ist, gr in lavori.items()}
            try:
                for futuro in as_completed(futuri):
                    try:
                        istante, campo, granuli = futuro.result()
                    except Exception as errore:  # uno slot fallito non ferma gli altri
                        errori.append(f"{futuri[futuro]}: {errore}")
                        continue
                    scrivi_slot(args.store, posizioni[istante], campo)
                    manifest[istante.isoformat()] = {
                        "granuli": [granulo.split(":", 1)[1] for granulo in granuli],
                        "celle_nan": int(np.isnan(campo).sum()),
                    }
                    fatti += 1
                    if fatti % SALVA_MANIFEST_OGNI == 0:
                        scrivi_manifest(manifest_path, manifest)
            except BaseException:
                esecutore.shutdown(wait=False, cancel_futures=True)
                raise
        scrivi_manifest(manifest_path, manifest)
        trascorsi = time.monotonic() - avvio
        print(
            f"  {fine_blocco:%Y-%m}: {fatti} slot in {trascorsi / 60:.1f} min, "
            f"errori {len(errori)}, liberi {spazio_libero_gb(args.store.resolve()):.1f} GB",
            flush=True,
        )
    scrivi_manifest(manifest_path, manifest)
    print(f"scritti {fatti}, errori {len(errori)}")
    for riga in errori[:20]:
        print("  errore", riga)


if __name__ == "__main__":
    main()
