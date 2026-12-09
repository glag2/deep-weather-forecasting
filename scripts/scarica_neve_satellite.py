"""Scarica la copertura nevosa giornaliera da satellite e la aggrega sul reticolo di H.

Uso:
    python scripts/scarica_neve_satellite.py --config configs/h_6h_prova_base40.yaml \
        --from 2002-01-01 --to 2026-10-24
    python scripts/scarica_neve_satellite.py --config configs/h_6h_prova_base40.yaml \
        --incrementale [--prova]

Storico (senza `--incrementale`): fonte per giorno MODIS Terra `MOD10C1` prima del 19/01/2012,
VIIRS `VNP10C1` da quel giorno (MODIS se VIIRS manca). Su disco va solo
`datasets/neve_satellite.zarr` (giorno, lat, lon): `neve` e `sereno` in centesimi (uint8, 255 =
assente) e `fonte` per giorno (`FONTI`: 0 nessuna, 1 MOD10C1, 2 VNP10C1, 3 VJ110C1, 4 VJ210C1),
con manifest; i file NASA restano in memoria. Ripresa dal manifest, saltando i giorni registrati
in `<store>_mai_pubblicati.json`; con un `--to` piu' avanti l'asse dei giorni si allunga, ma non
piu' quando c'e' lo store operativo. Credenziali Earthdata da `.env`, mai stampate.

Con `--incrementale` (lavoro giornaliero) lo store storico, letto dalle corse, non si scrive: i
giorni dopo la sua fine vanno nello store operativo accanto, `<store>_recente.zarr`
(`dwf.data.neve_operativa.percorso_operativo`), con la stessa griglia e la stessa codifica, un
asse che continua quello storico e si allunga solo in coda, e manifest e
`<store>_recente_mai_pubblicati.json` propri. Per giorno vale il primo prodotto nel catalogo
secondo `PRIORITA_OPERATIVA`: VNP10C1, poi i VIIRS di NOAA-20 (VJ110C1) e NOAA-21 (VJ210C1),
per ultimo MOD10C1; un giorno scritto non si riscrive. Si riprendono i giorni dell'asse operativo
non ancora scritti e non registrati, cercando nel catalogo solo attorno a loro. Un giorno senza
granulo non e' un errore finche' e' recente (`classifica_assenti`); un buco piu' vecchio di
GIORNI_ATTESA_BUCO giorni si registra come mai pubblicato e non si ritenta. Esce con 1 solo per
errori di scarico o con le fonti ferme da piu' di GIORNI_ATTESA_FERMO giorni. `--prova` elenca
cosa farebbe senza scrivere nulla e senza leggere le credenziali.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from collections.abc import Iterable, Sequence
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
from dwf.data.neve_operativa import NeveOperativaError, controlla_continuita, percorso_operativo
from dwf.data.neve_satellite import (
    CAMPI_VIIRS,
    ClienteNsidc,
    NeveSatelliteError,
    aggrega_su_h,
    elenca_granuli,
    leggi_cmg,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = PROJECT_ROOT / "datasets" / "neve_satellite.zarr"
PRIMO_GIORNO = date(2002, 1, 1)
INIZIO_VIIRS = date(2012, 1, 19)
# Codici di `fonte`; VJ110C1 e VJ210C1 solo nello store operativo.
FONTI = {"MOD10C1": 1, "VNP10C1": 2, "VJ110C1": 3, "VJ210C1": 4}
# Primo giorno delle collezioni su NSIDC (catalogo CMR, 02/11/2026).
INIZIO_PRODOTTI = {
    "MOD10C1": date(2000, 2, 24),
    "VNP10C1": INIZIO_VIIRS,
    "VJ110C1": date(2018, 1, 5),
    "VJ210C1": date(2023, 2, 10),
}
# SNPP (VNP10C1) non consegna piu' dal 02/11/2026 alle 13 UTC; NOAA-20 e NOAA-21 hanno lo stesso
# VIIRS e lo stesso algoritmo; Terra (MOD10C1) perde dati dal 2023 ed e' a fine vita.
PRIORITA_OPERATIVA = ("VNP10C1", "VJ110C1", "VJ210C1", "MOD10C1")
VIIRS_JPSS = ("VJ110C1", "VJ210C1")
ASSENTE = 255
SALVA_MANIFEST_OGNI = 25
# Ritardo di produzione dai nomi dei granuli nel manifest (02/11/2026, dalla fine del giorno):
# VNP10C1 2024-2026 mediana 13-14 h, 90% entro 3,6-5,7 giorni, massimo 20 giorni.
GIORNI_ATTESA_FERMO = 7
GIORNI_ATTESA_BUCO = 21
# Giorni da cercare nel catalogo piu' distanti di cosi' vanno in richieste separate.
SALTO_BLOCCHI_GIORNI = 31


def prodotti_del_giorno(giorno: date, operativo: bool = False) -> tuple[str, ...]:
    """Prodotti da cercare per il giorno, in ordine di preferenza; `operativo` per lo store
    operativo (`PRIORITA_OPERATIVA`), altrimenti quelli dello storico."""
    if operativo:
        return tuple(
            prodotto for prodotto in PRIORITA_OPERATIVA if INIZIO_PRODOTTI[prodotto] <= giorno
        )
    return ("VNP10C1", "MOD10C1") if giorno >= INIZIO_VIIRS else ("MOD10C1",)


def leggi_granulo(contenuto: bytes, prodotto: str) -> tuple[np.ndarray, np.ndarray]:
    """Come `leggi_cmg`; VJ110C1 e VJ210C1 hanno i campi HDF-EOS5 di VNP10C1 (guida NSIDC comune).

    Se la loro griglia HDF-EOS avesse un altro nome, vale quella con `Snow_Cover` e `Clear_Index`.
    """
    if prodotto not in VIIRS_JPSS:
        return leggi_cmg(contenuto, prodotto)
    import h5py

    with h5py.File(io.BytesIO(contenuto), "r") as file:
        griglie = file.get("HDFEOS/GRIDS", {})
        for cartella in [CAMPI_VIIRS, *(f"HDFEOS/GRIDS/{nome}/Data Fields" for nome in griglie)]:
            if f"{cartella}/Snow_Cover" in file and f"{cartella}/Clear_Index" in file:
                neve = np.asarray(file[f"{cartella}/Snow_Cover"][()], dtype=np.uint8)
                sereno = np.asarray(file[f"{cartella}/Clear_Index"][()], dtype=np.uint8)
                break
        else:
            raise NeveSatelliteError(f"{prodotto}: nessuna griglia con Snow_Cover e Clear_Index")
    if neve.shape != (3600, 7200) or sereno.shape != (3600, 7200):
        raise NeveSatelliteError(f"{prodotto}: griglia inattesa {neve.shape}")
    return neve, sereno


def campi_su_h(
    contenuto: bytes, prodotto: str, latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Frazioni di neve e di sereno di un granulo sul reticolo di H, prima della codifica."""
    return aggrega_su_h(*leggi_granulo(contenuto, prodotto), latitudini, longitudini)


def blocchi_di_giorni(giorni: Sequence[date]) -> list[tuple[date, date]]:
    """Intervalli che coprono i giorni ordinati, spezzati dove due distano piu' del salto."""
    blocchi: list[tuple[date, date]] = []
    for giorno in giorni:
        if blocchi and (giorno - blocchi[-1][1]).days <= SALTO_BLOCCHI_GIORNI:
            blocchi[-1] = (blocchi[-1][0], giorno)
        else:
            blocchi.append((giorno, giorno))
    return blocchi


def classifica_assenti(
    assenti: Iterable[date], ultimo_pubblicato: date, oggi: date
) -> tuple[list[date], list[date], list[date]]:
    """Giorni senza granulo: in attesa, mai pubblicati (da registrare) e a fonte ferma.

    Un buco prima dell'ultimo giorno pubblicato si aspetta `GIORNI_ATTESA_BUCO` giorni, poi e'
    mai pubblicato. Dopo l'ultimo giorno pubblicato si aspetta `GIORNI_ATTESA_FERMO` giorni, poi
    e' un errore ma non si registra: quando la fonte riparte gli arretrati possono uscire.
    """
    attesa: list[date] = []
    mai: list[date] = []
    ferma: list[date] = []
    for giorno in sorted(assenti):
        trascorsi = (oggi - giorno).days
        if giorno < ultimo_pubblicato and trascorsi > GIORNI_ATTESA_BUCO:
            mai.append(giorno)
        elif giorno > ultimo_pubblicato and trascorsi > GIORNI_ATTESA_FERMO:
            ferma.append(giorno)
        else:
            attesa.append(giorno)
    return attesa, mai, ferma


def leggi_manifest(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def scrivi_manifest(path: Path, manifest: dict[str, dict[str, Any]]) -> None:
    temporaneo = path.with_suffix(path.suffix + ".part")
    temporaneo.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for attesa_s in (0.5, 2.0, 5.0, 15.0, None):
        try:
            temporaneo.replace(path)
            return
        except PermissionError:
            if attesa_s is None:
                print(f"manifest non aggiornato (file bloccato): {path}", flush=True)
                return
            time.sleep(attesa_s)


def attributi_store(attributi: dict[str, str] | None = None) -> dict[str, str]:
    """Attributi globali dello store; `attributi` aggiunge quelli dello store operativo."""
    return {
        "source": (
            "NSIDC MOD10C1 v61 (Terra, prima del 19/01/2012) e VNP10C1 v2 (VIIRS SNPP); nello "
            "store operativo anche VJ110C1 v2 (VIIRS NOAA-20) e VJ210C1 v2 (VIIRS NOAA-21)"
        ),
        "neve": (
            "terra della cella vista innevata, centesimi (255 = assente); la terra sotto nuvola "
            "conta senza neve: neve del sereno = neve / sereno"
        ),
        "sereno": "quota della cella vista senza nuvole (Clear_Index), centesimi",
        "fonte": ", ".join(
            ["0 nessuna", *(f"{codice} {nome}" for nome, codice in FONTI.items())]
        ),
        "aggregazione": "finestre 6 x 6 di pixel CMG 0,05 gradi, bordi a peso 0,5",
        **(attributi or {}),
    }


def inizializza_store(
    path: Path, config: Config, giorni: list[date], attributi: dict[str, str] | None = None
) -> None:
    latitudini = config.region.latitudes.astype(np.float32)
    longitudini = config.region.longitudes.astype(np.float32)
    asse = np.array(giorni, dtype="datetime64[ns]")

    def dataset(asse_giorni: np.ndarray) -> xr.Dataset:
        forma = (len(asse_giorni), config.region.n_lat, config.region.n_lon)
        campo = da.full(forma, ASSENTE, dtype=np.uint8, chunks=(1, *forma[1:]))
        return xr.Dataset(
            {
                "neve": (("giorno", "latitude", "longitude"), campo),
                "sereno": (("giorno", "latitude", "longitude"), campo),
                "fonte": (("giorno",), np.zeros(len(asse_giorni), dtype=np.uint8)),
            },
            coords={"giorno": asse_giorni, "latitude": latitudini, "longitude": longitudini},
        )

    if path.exists():
        with xr.open_zarr(path, consolidated=True) as esistente:
            attuale = esistente.giorno.values
            stessa_griglia = np.array_equal(esistente.latitude.values, latitudini) and (
                np.array_equal(esistente.longitude.values, longitudini)
            )
        presenti = len(attuale)
        if (
            not stessa_griglia
            or presenti > len(asse)
            or not np.array_equal(attuale, asse[:presenti])
        ):
            raise SystemExit(f"{path} ha asse o griglia diversi: stesso --from e stessa config")
        if presenti < len(asse):
            # Con `append_dim` gli attributi globali diventano quelli del dataset scritto.
            dataset(asse[presenti:]).assign_attrs(attributi_store(attributi)).to_zarr(
                path, append_dim="giorno", consolidated=True
            )
            print(f"store esteso di {len(asse) - presenti} giorni fino a {giorni[-1]}", flush=True)
        return
    nuovo = dataset(asse)
    for nome in ("neve", "sereno"):
        # Senza fill value i blocchi non scritti si leggerebbero come 0 (sereno, niente neve).
        nuovo[nome].encoding["_FillValue"] = np.uint8(ASSENTE)
    nuovo.attrs.update(attributi_store(attributi))
    path.parent.mkdir(parents=True, exist_ok=True)
    nuovo.to_zarr(path, mode="w", consolidated=True, zarr_format=2, compute=False)
    xr.Dataset({"fonte": (("giorno",), np.zeros(len(asse), dtype=np.uint8))}).to_zarr(
        path, mode="r+", region={"giorno": slice(0, len(asse))}, consolidated=False
    )


def ultimo_giorno(path: Path) -> date:
    """Ultimo giorno dell'asse di uno store, senza leggere i campi."""
    with xr.open_zarr(path, consolidated=True, chunks=None) as dati:
        return dati.giorno.values[-1].astype("datetime64[D]").item()


def controlla_store_operativo(storico: Path, operativo: Path) -> None:
    """Esce se lo store operativo non continua lo storico (`controlla_continuita`)."""
    with (
        xr.open_zarr(storico, consolidated=True, chunks=None) as dati_storici,
        xr.open_zarr(operativo, consolidated=True, chunks=None) as dati_operativi,
    ):
        try:
            controlla_continuita(dati_storici, dati_operativi)
        except NeveOperativaError as errore:
            raise SystemExit(f"{operativo}: {errore}") from None


def in_centesimi(frazione: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(frazione), np.round(np.clip(frazione, 0, 1) * 100), ASSENTE).astype(
        np.uint8
    )


def scrivi_giorno(
    path: Path, posizione: int, neve: np.ndarray, sereno: np.ndarray, fonte: int
) -> None:
    xr.Dataset(
        {
            "neve": (("giorno", "latitude", "longitude"), in_centesimi(neve)[np.newaxis]),
            "sereno": (("giorno", "latitude", "longitude"), in_centesimi(sereno)[np.newaxis]),
            "fonte": (("giorno",), np.array([fonte], dtype=np.uint8)),
        }
    ).to_zarr(
        path, mode="r+", region={"giorno": slice(posizione, posizione + 1)}, consolidated=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--from",
        dest="inizio",
        type=date.fromisoformat,
        default=None,
        help=f"primo giorno dello storico (default {PRIMO_GIORNO}); non con --incrementale",
    )
    parser.add_argument(
        "--to", dest="fine", type=date.fromisoformat, default=date.today() - timedelta(days=1)
    )
    parser.add_argument("--store", type=Path, default=STORE_PATH, help="store storico")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument(
        "--incrementale",
        action="store_true",
        help="lavoro giornaliero nello store operativo <store>_recente.zarr: i giorni non ancora "
        "o mai pubblicati non sono errori",
    )
    parser.add_argument(
        "--prova", action="store_true", help="solo elenco: niente scritto, niente credenziali"
    )
    args = parser.parse_args()
    if args.incrementale and args.inizio is not None:
        raise SystemExit("--from non vale con --incrementale: l'asse continua lo store storico")
    inizio = PRIMO_GIORNO if args.inizio is None else args.inizio
    if not args.incrementale and args.fine < inizio:
        raise SystemExit("Intervallo invertito")
    if not 1 <= args.workers <= 6:
        raise SystemExit("--workers fra 1 e 6")
    if not args.prova:
        load_env_file(args.env_file)
    username, password = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not args.prova and (not username or not password):
        raise SystemExit("Mancano EARTHDATA_USERNAME e EARTHDATA_PASSWORD (file .env)")

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    latitudini, longitudini = config.region.latitudes, config.region.longitudes
    operativo = percorso_operativo(args.store)
    fine = args.fine
    if args.incrementale:
        if not args.store.exists():
            raise SystemExit(f"--incrementale continua lo store storico: {args.store} assente")
        inizio = ultimo_giorno(args.store) + timedelta(days=1)
        if operativo.exists():
            controlla_store_operativo(args.store, operativo)
            # L'asse operativo non si accorcia: un --to vecchio non sposta i giorni scritti.
            fine = max(fine, ultimo_giorno(operativo))
        store = operativo
        print(f"store operativo {store.name}: giorni dal {inizio} al {fine}", flush=True)
    else:
        store = args.store
        if operativo.exists() and store.exists() and fine > ultimo_giorno(store):
            raise SystemExit(
                f"{store.name} finisce il {ultimo_giorno(store)} e non si allunga piu': i giorni "
                f"dopo stanno in {operativo.name} (--incrementale)"
            )
    giorni = [inizio + timedelta(days=passo) for passo in range((fine - inizio).days + 1)]
    manifest_path = store.with_name(store.stem + "_manifest.json")
    manifest = leggi_manifest(manifest_path)
    if not args.prova and giorni:
        attributi = {"store_storico": args.store.name} if args.incrementale else None
        inizializza_store(store, config, giorni, attributi)
        if args.incrementale:
            controlla_store_operativo(args.store, store)
    mai_path = store.with_name(store.stem + "_mai_pubblicati.json")
    mai_pubblicati = leggi_manifest(mai_path)
    posizioni = {giorno: indice for indice, giorno in enumerate(giorni)}
    da_fare = [
        giorno
        for giorno in giorni
        if giorno.isoformat() not in manifest and giorno.isoformat() not in mai_pubblicati
    ]
    print(f"{len(da_fare)} giorni da scaricare su {len(giorni)}", flush=True)
    if not da_fare:
        return

    catalogo: dict[str, dict[date, str]] = {}
    for prodotto in PRIORITA_OPERATIVA if args.incrementale else ("MOD10C1", "VNP10C1"):
        catalogo[prodotto] = {}
        # Per blocchi: pochi giorni mancanti di anni fa non fanno rileggere tutto il catalogo.
        for primo, ultimo in blocchi_di_giorni(da_fare):
            primo_utile = max(primo, INIZIO_PRODOTTI[prodotto])
            if primo_utile <= ultimo:
                catalogo[prodotto].update(elenca_granuli(prodotto, primo_utile, ultimo))
        print(f"{prodotto}: {len(catalogo[prodotto])} granuli nel catalogo", flush=True)
    per_thread = local()

    def prodotti(giorno: date) -> tuple[str, ...]:
        return prodotti_del_giorno(giorno, operativo=args.incrementale)

    def elabora(giorno: date) -> tuple[date, np.ndarray, np.ndarray, str, str]:
        if not hasattr(per_thread, "cliente"):
            per_thread.cliente = ClienteNsidc(username, password)
        for prodotto in prodotti(giorno):
            url = catalogo[prodotto].get(giorno)
            if url:
                contenuto = per_thread.cliente.scarica(url)
                neve_h, sereno_h = campi_su_h(contenuto, prodotto, latitudini, longitudini)
                return giorno, neve_h, sereno_h, prodotto, url.rsplit("/", 1)[-1]
        raise NeveSatelliteError(f"{giorno}: nessun granulo nel catalogo")

    assenti = [
        giorno
        for giorno in da_fare
        if not any(giorno in catalogo[prodotto] for prodotto in prodotti(giorno))
    ]
    senza_granulo = set(assenti)
    # Lo storico tenta anche i giorni senza granulo, che restano errori come prima.
    lavori = [g for g in da_fare if g not in senza_granulo] if args.incrementale else da_fare
    if args.prova:
        for giorno in da_fare:
            for prodotto in prodotti(giorno):
                if giorno in catalogo[prodotto]:
                    nome = catalogo[prodotto][giorno].rsplit("/", 1)[-1]
                    print(f"da scaricare {giorno} {prodotto} {nome}", flush=True)
                    break
        lavori = []

    avvio, fatti, errori = time.monotonic(), 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as esecutore:
        futuri = {esecutore.submit(elabora, giorno): giorno for giorno in lavori}
        for futuro in as_completed(futuri):
            # Un futuro tenuto nel dizionario trattiene i suoi campi: ~0,8 MB per giorno.
            giorno_atteso = futuri.pop(futuro)
            try:
                giorno, neve, sereno, prodotto, nome = futuro.result()
            except Exception as errore:  # un giorno fallito non ferma gli altri
                errori.append(f"{giorno_atteso}: {errore}")
                continue
            scrivi_giorno(store, posizioni[giorno], neve, sereno, FONTI[prodotto])
            manifest[giorno.isoformat()] = {"prodotto": prodotto, "granulo": nome}
            fatti += 1
            if fatti % SALVA_MANIFEST_OGNI == 0:
                scrivi_manifest(manifest_path, manifest)
                minuti = (time.monotonic() - avvio) / 60
                liberi = shutil.disk_usage(store.resolve().anchor).free / 1e9
                print(
                    f"{fatti}/{len(lavori)} giorni in {minuti:.1f} min, errori {len(errori)}, "
                    f"liberi {liberi:.1f} GB",
                    flush=True,
                )
                if liberi < args.min_free_gb:
                    print(f"fermo: meno di {args.min_free_gb} GB liberi", flush=True)
                    esecutore.shutdown(wait=False, cancel_futures=True)
                    break
    if args.incrementale:
        oggi = date.today()
        # Prima del primo giorno operativo scritto vale l'ultimo storico, il giorno prima dell'asse.
        pubblicati = [inizio - timedelta(days=1), *map(date.fromisoformat, manifest)]
        pubblicati.extend(giorno for giorno in da_fare if giorno not in senza_granulo)
        ultimo_pubblicato = max(pubblicati)
        attesa, mai, ferma = classifica_assenti(assenti, ultimo_pubblicato, oggi)
        if attesa:
            print(f"in attesa di pubblicazione: {', '.join(map(str, attesa))}", flush=True)
        if mai:
            for giorno in mai:
                mai_pubblicati[giorno.isoformat()] = {
                    "prodotti": list(prodotti(giorno)),
                    "registrato": oggi.isoformat(),
                }
            if not args.prova:
                scrivi_manifest(mai_path, mai_pubblicati)
            stato = "da registrare" if args.prova else "registrati"
            print(f"{stato} come mai pubblicati: {', '.join(map(str, mai))}", flush=True)
        errori += [
            f"{giorno}: nessun granulo e nessun giorno pubblicato dopo il {ultimo_pubblicato}"
            for giorno in ferma
        ]
    elif args.prova:
        errori += [f"{giorno}: nessun granulo nel catalogo" for giorno in assenti]
    if args.prova:
        print("prova: nessun file scritto", flush=True)
    else:
        scrivi_manifest(manifest_path, manifest)
    for riga in errori[:20]:
        print("errore", riga, flush=True)
    print(f"scritti {fatti}, errori {len(errori)}", flush=True)
    if errori:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
