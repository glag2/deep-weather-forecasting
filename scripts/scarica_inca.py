"""Scarica l'analisi INCA di GeoSphere (1 km, oraria) attorno a Vigo di Cadore e la aggrega a 6 ore.

INCA (GeoSphere Austria, `inca-v1-1h-1km`, licenza CC BY 4.0) e' un'analisi oraria a 1 km che
unisce stazioni, radar, satellite e modello, dal 15/03/2011 a oggi, aggiornata ogni ora. Si
scaricano i file mensili per parametro del Data Hub (dominio intero, ~230 MB l'uno; quello del
mese in corso cresce ogni ora) e se ne tiene il riquadro del cerchio di 100 km attorno a Vigo
fin dove arriva il dominio, che a sud si ferma a 45,77 N: ~91% del cerchio, 172 x 203 celle
della griglia Austria Lambert (EPSG:31287), la stessa che l'API restituisce per quel riquadro.
GeoSphere smette di aggiornare la versione 1 nel corso di dicembre 2026 e la chiude a fine anno;
la versione 2 (`--versione 2`: stessa griglia, dominio 30 km piu' a sud, orografia nuova, nomi
dei parametri diversi) esiste dal 01/10/2026 e dal 2027 dara' il tempo reale. Della v2 si tiene
lo stesso riquadro della v1, in uno store a parte, per il raccordo fra le due.

Lo store `datasets/inca_vigo_6h.zarr` (v1; `inca_v2_vigo_6h.zarr` per la v2) usa l'asse degli
slot ERA5 (0 = 2002-01-01 00 UTC, passo 6 h; prima del 2011 resta vuoto): a ogni slot t i campi
istantanei a t (`t2m`, `td2m`, `u10`, `v10`), la somma della pioggia oraria (`tp6`, mm) e la
media della radiazione globale (`gl`) sulle sei ore etichettate t-5 ... t; NaN se manca un'ora.
INCA etichetta la pioggia oraria a fine ora (contro le stazioni ARPAV orarie la correlazione e'
massima senza spostamento), quindi `tp6` copre (t-6 h, t] come ERA5; la radiazione vale invece
all'ora dell'etichetta (il massimo medio cade sul mezzogiorno solare, in v1 come in v2), quindi
`gl` copre circa (t-5,5 h, t+0,5 h]. Un thread per parametro scorre i mesi in ordine e porta le
ultime 5 ore di un mese nel successivo. Il manifest elenca i mesi completi gia' scritti: la
ripresa li salta, il mese in corso si riscarica a ogni avvio. Di `tp6` e `gl` le ultime 5 ore
grezze di ogni mese completo restano in `<store>_code/` (scritte prima del manifest): un mese
letto senza il precedente le prende da li' o, se mancano, dal file del mese prima, cosi' lo slot
delle 00 del primo del mese non resta vuoto alla ripresa.

Uso:
    python scripts/scarica_inca.py                                  # 2011-03 -> mese in corso
    python scripts/scarica_inca.py --versione 2                     # 2026-10 -> mese in corso
    python scripts/scarica_inca.py --da 2026-10 --a 2026-11 --store <prova>.zarr
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import dask.array as da
import h5py
import numpy as np
import requests
import xarray as xr
from numcodecs import Blosc

from dwf.data.stazioni import salva_atomico
from dwf.persistence import rimuovi_cartella

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINE = datetime(2002, 1, 1)
PASSO = timedelta(hours=6)
PRIMO_MESE = date(2011, 3, 1)
# Riquadro del cerchio di 100 km attorno a Vigo nella griglia Austria Lambert (metri, estremi
# inclusi): quello che l'API restituisce per il cerchio tagliato a 45,78 N.
X_RIQUADRO = (232_000, 434_000)
Y_RIQUADRO = (220_000, 391_000)
SLOT_PER_CHUNK = 28
# Variabile dello store: (aggregazione, arrotondamento, unita', descrizione).
VARIABILI = {
    "t2m": ("istante", 0.05, "degC", "temperatura a 2 m, istantanea a t"),
    "td2m": ("istante", 0.05, "degC", "temperatura di rugiada a 2 m, istantanea a t"),
    "u10": ("istante", 0.1, "m s-1", "vento verso est, istantaneo a t"),
    "v10": ("istante", 0.1, "m s-1", "vento verso nord, istantaneo a t"),
    "tp6": ("somma", 0.05, "mm", "precipitazione sommata sulle ore (t-6 h, t]"),
    "gl": ("media", 2.0, "W m-2", "radiazione globale media dei valori alle ore t-5 ... t"),
}
TENTATIVI = 6


@dataclass(frozen=True, slots=True)
class VersioneInca:
    """Dataset INCA del Data Hub: file mensili, primo mese e nome di ogni parametro."""

    dataset: str
    url: str
    primo_mese: date
    store: Path
    parametri: dict[str, str]
    orografia: str


VERSIONI = {
    1: VersioneInca(
        dataset="inca-v1-1h-1km",
        url="https://public.hub.geosphere.at/datahub/resources/inca-v1-1h-1km/filelisting/"
        "{parametro}/INCAL_HOURLY_{parametro}_{mese:%Y%m}.nc",
        primo_mese=PRIMO_MESE,
        store=PROJECT_ROOT / "datasets" / "inca_vigo_6h.zarr",
        parametri={"t2m": "T2M", "td2m": "TD2M", "u10": "UU", "v10": "VV", "tp6": "RR", "gl": "GL"},
        orografia="https://public.hub.geosphere.at/public/resources/misc/INCA_v1_DEM.nc",
    ),
    2: VersioneInca(
        dataset="inca-v2-1h-1km",
        url="https://public.hub.geosphere.at/datahub/resources/inca-v2-1h-1km/filelisting/"
        "{parametro}/inca_hourly_{parametro}_{mese:%Y%m}.nc",
        primo_mese=date(2026, 10, 1),
        store=PROJECT_ROOT / "datasets" / "inca_v2_vigo_6h.zarr",
        parametri={
            "t2m": "2t",
            "td2m": "2d",
            "u10": "10u",
            "v10": "10v",
            "tp6": "tp",
            "gl": "ssrd",
        },
        orografia="https://public.hub.geosphere.at/public/resources/misc/inca/INCA_v2_DEM.nc",
    ),
}


def slot_di(istante: datetime) -> int:
    return int((istante - ORIGINE) / PASSO)


def istante_di(slot: int) -> datetime:
    return ORIGINE + slot * PASSO


def mese_successivo(mese: date) -> date:
    return (mese.replace(day=1) + timedelta(days=32)).replace(day=1)


def mesi(da_mese: date, a_mese: date, primo_mese: date = PRIMO_MESE) -> list[date]:
    elenco, corrente = [], max(da_mese.replace(day=1), primo_mese)
    while corrente <= a_mese:
        elenco.append(corrente)
        corrente = mese_successivo(corrente)
    return elenco


def slot_del_mese(mese: date) -> range:
    inizio = datetime(mese.year, mese.month, 1)
    fine = datetime(mese_successivo(mese).year, mese_successivo(mese).month, 1)
    return range(slot_di(inizio), slot_di(fine))


def aggrega(ore: np.ndarray, valori: np.ndarray, slot: range | list[int], modo: str) -> np.ndarray:
    """Valori a 6 ore di una variabile: l'ora t ("istante"), o somma/media delle ore t-5 ... t."""
    posizione = {ora: indice for indice, ora in enumerate(ore.astype("datetime64[h]"))}
    uscita = np.full((len(slot), *valori.shape[1:]), np.nan, dtype=np.float32)
    for riga, numero in enumerate(slot):
        istante = np.datetime64(istante_di(numero), "h")
        if modo == "istante":
            if istante in posizione:
                uscita[riga] = valori[posizione[istante]]
            continue
        finestra = [istante - np.timedelta64(ritardo, "h") for ritardo in range(5, -1, -1)]
        if all(ora in posizione for ora in finestra):
            ore_finestra = valori[[posizione[ora] for ora in finestra]]
            uscita[riga] = (
                ore_finestra.sum(axis=0) if modo == "somma" else ore_finestra.mean(axis=0)
            )
    return uscita


class LimiteBanda:
    """Tetto di byte al secondo condiviso fra i thread.

    Leggere piu' piano svuota la finestra TCP e rallenta il server: su un collegamento saturo
    la coda del router si accorcia e la latenza degli altri download torna bassa.
    """

    def __init__(self, byte_al_secondo: float, orologio=time.monotonic, dormi=time.sleep) -> None:
        if byte_al_secondo <= 0:
            raise ValueError("il tetto di banda deve essere positivo")
        self._byte_al_secondo = byte_al_secondo
        self._orologio = orologio
        self._dormi = dormi
        self._lucchetto = threading.Lock()
        self._prossimo = orologio()

    def consuma(self, byte: int) -> None:
        """Attende quanto serve perche' `byte` stiano sotto il tetto."""
        with self._lucchetto:
            adesso = self._orologio()
            partenza = max(self._prossimo, adesso)
            self._prossimo = partenza + byte / self._byte_al_secondo
            attesa = partenza - adesso
        if attesa > 0:
            self._dormi(attesa)


def scarica_file(url: str, destinazione: Path, limite: LimiteBanda | None = None) -> bool:
    """Scarica `url` in `destinazione`; False se il file non esiste (404)."""
    pezzo_byte = 1 << 22 if limite is None else 1 << 18
    for tentativo in range(1, TENTATIVI + 1):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as risposta:
                if risposta.status_code == 404:
                    return False
                risposta.raise_for_status()
                with destinazione.open("wb") as file:
                    for pezzo in risposta.iter_content(chunk_size=pezzo_byte):
                        if limite is not None:
                            limite.consuma(len(pezzo))
                        file.write(pezzo)
            return True
        except (requests.RequestException, OSError) as errore:
            if tentativo == TENTATIVI:
                raise
            print(f"{url.rsplit('/', 1)[-1]}: {errore}; riprovo", flush=True)
            time.sleep(30 * tentativo)
    return False


def leggi_riquadro(
    percorso: Path, parametro: str, indici_ore: slice | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Ore (datetime64[s]), valori (ora, y, x) del riquadro in unita' fisiche, coordinate.

    `indici_ore` sceglie le ore del file da leggere, per esempio le ultime 5: `slice(-5, None)`.
    """
    ore_lette = slice(None) if indici_ore is None else indici_ore
    with h5py.File(percorso, "r") as file:
        x, y = file["x"][:], file["y"][:]
        colonne = np.flatnonzero((x >= X_RIQUADRO[0]) & (x <= X_RIQUADRO[1]))
        righe = np.flatnonzero((y >= Y_RIQUADRO[0]) & (y <= Y_RIQUADRO[1]))
        finestra = (slice(righe[0], righe[-1] + 1), slice(colonne[0], colonne[-1] + 1))
        dati = file[parametro]
        interi = dati[ore_lette, finestra[0], finestra[1]]
        valori = interi.astype(np.float32) * float(dati.attrs["scale_factor"][0])
        valori[interi == dati.attrs["_FillValue"][0]] = np.nan
        secondi = np.asarray(file["time"][ore_lette], dtype=np.int64)
        coordinate = {
            "x": x[finestra[1]],
            "y": y[finestra[0]],
            "lat": file["lat"][finestra],
            "lon": file["lon"][finestra],
        }
    ore = np.datetime64("1961-01-01T00:00:00", "s") + secondi.astype("timedelta64[s]")
    # Lo store ha y crescente (da sud a nord), come i file e l'API.
    if coordinate["y"][0] > coordinate["y"][-1]:
        valori = valori[:, ::-1]
        coordinate = {
            nome: v[::-1] if nome in ("y", "lat", "lon") else v for nome, v in coordinate.items()
        }
    return ore, valori, coordinate


def codifica() -> dict[str, dict]:
    compressore = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    return {
        nome: {
            "dtype": "int16",
            "scale_factor": passo,
            "_FillValue": -32768,
            "compressor": compressore,
        }
        for nome, (_, passo, _, _) in VARIABILI.items()
    }


def attributi_store(versione: VersioneInca) -> dict[str, object]:
    """Attributi globali dello store; `dataset_inca` lo lega alla sua versione."""
    return {
        "source": f"GeoSphere Austria, INCA analysis ({versione.dataset}), file mensili",
        "dataset_inca": versione.dataset,
        "license": "CC BY 4.0, GeoSphere Austria",
        "crs": "EPSG:31287 (MGI / Austria Lambert), x e y in metri",
        "riquadro_x_y_m": [*X_RIQUADRO, *Y_RIQUADRO],
        "asse": "slot ERA5: 0 = 2002-01-01 00 UTC, passo 6 h",
        "nota": "istantanee a t; tp6 somma e gl media delle ore t-5 ... t; NaN se manca un'ora",
    }


def prepara_store(
    percorso: Path, ultimo_slot: int, coordinate: dict[str, np.ndarray], versione: VersioneInca
) -> None:
    """Crea lo store vuoto o ne allunga l'asse fino a `ultimo_slot` (gli indici non cambiano)."""
    n_slot = (ultimo_slot // SLOT_PER_CHUNK + 1) * SLOT_PER_CHUNK
    righe, colonne = coordinate["lat"].shape

    def vuoto(inizio: int, fine: int) -> xr.Dataset:
        forma = (fine - inizio, righe, colonne)
        blocchi = (SLOT_PER_CHUNK, righe, colonne)
        istanti = np.array([istante_di(s) for s in range(inizio, fine)], dtype="datetime64[ns]")
        return xr.Dataset(
            {
                nome: (("slot", "y", "x"), da.full(forma, np.nan, dtype=np.float32, chunks=blocchi))
                for nome in VARIABILI
            },
            coords={"slot": np.arange(inizio, fine), "valid_time": ("slot", istanti)},
        )

    if percorso.exists():
        with xr.open_zarr(percorso, consolidated=True) as esistente:
            presenti = esistente.sizes["slot"]
            stessa_griglia = np.array_equal(
                esistente["x"].values, coordinate["x"]
            ) and np.array_equal(esistente["y"].values, coordinate["y"])
        if not stessa_griglia:
            raise SystemExit(f"{percorso} ha un'altra griglia: usare --ricrea")
        if presenti < n_slot:
            # Anche con `append_dim` gli attributi globali diventano quelli del dataset scritto.
            vuoto(presenti, n_slot).assign_attrs(attributi_store(versione)).to_zarr(
                percorso, append_dim="slot", consolidated=True
            )
            print(f"asse allungato da {presenti} a {n_slot} slot", flush=True)
        return
    dataset = vuoto(0, n_slot).assign_coords(
        y=("y", coordinate["y"].astype(np.int32)),
        x=("x", coordinate["x"].astype(np.int32)),
        lat=(("y", "x"), coordinate["lat"].astype(np.float32)),
        lon=(("y", "x"), coordinate["lon"].astype(np.float32)),
    )
    for nome, (modo, _, unita, descrizione) in VARIABILI.items():
        dataset[nome].attrs.update(
            {
                "units": unita,
                "long_name": descrizione,
                "parametro_inca": versione.parametri[nome],
                "aggregazione": modo,
            }
        )
    dataset.attrs.update(attributi_store(versione))
    percorso.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_zarr(
        percorso, mode="w", consolidated=True, zarr_format=2, compute=False, encoding=codifica()
    )


def scrivi(percorso: Path, nome: str, slot: range, valori: np.ndarray) -> None:
    xr.Dataset({nome: (("slot", "y", "x"), valori)}).to_zarr(
        percorso, mode="r+", region={"slot": slice(slot.start, slot.stop)}, consolidated=False
    )


def aggiungi_orografia(percorso: Path, versione: VersioneInca) -> None:
    """Scrive nello store la `quota` (m) del modello INCA della versione, sullo stesso riquadro."""
    with tempfile.TemporaryDirectory(prefix="inca_dem_") as cartella:
        file = Path(cartella) / "dem.nc"
        if not scarica_file(versione.orografia, file):
            raise SystemExit(f"Orografia assente: {versione.orografia}")
        with h5py.File(file, "r") as dem:
            x, y = dem["x"][:], dem["y"][:]
            quota = dem["ZH"][:].astype(np.float32)
    with xr.open_zarr(percorso, consolidated=True) as store:
        y_store, x_store = store["y"].values, store["x"].values
        # `to_zarr(mode="a")` sostituisce gli attributi globali con quelli del dataset scritto:
        # senza questi lo store perderebbe `dataset_inca` e la versione non si riconoscerebbe.
        attributi = dict(store.attrs)
    righe = np.searchsorted(y, y_store)
    colonne = np.searchsorted(x, x_store)
    if not (np.array_equal(y[righe], y_store) and np.array_equal(x[colonne], x_store)):
        raise SystemExit("L'orografia non copre il riquadro dello store")
    campo = xr.DataArray(quota[np.ix_(righe, colonne)], dims=("y", "x"))
    campo.attrs.update(
        {"units": "m", "long_name": "quota del modello INCA", "fonte": versione.orografia}
    )
    xr.Dataset({"quota": campo}, attrs=attributi).to_zarr(percorso, mode="a", consolidated=True)
    print(f"quota in {percorso}: {campo.values.min():.0f}-{campo.values.max():.0f} m", flush=True)


class Manifest:
    """Mesi completi gia' scritti per ogni parametro, salvati in modo atomico."""

    def __init__(self, percorso: Path) -> None:
        self.percorso = percorso
        self.lucchetto = threading.Lock()
        grezzo = json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {}
        self.fatti = {nome: set(grezzo.get(nome, [])) for nome in VARIABILI}

    def contiene(self, nome: str, mese: date) -> bool:
        return f"{mese:%Y-%m}" in self.fatti[nome]

    def aggiungi(self, nome: str, mese: date) -> None:
        with self.lucchetto:
            self.fatti[nome].add(f"{mese:%Y-%m}")
            temporaneo = self.percorso.with_suffix(".part")
            temporaneo.write_text(
                json.dumps({n: sorted(m) for n, m in self.fatti.items()}, indent=1) + "\n",
                encoding="utf-8",
            )
            # Un lettore esterno (OneDrive, antivirus) puo' bloccare il file per un attimo.
            for attesa_s in (0.5, 2.0, 5.0, 15.0, None):
                try:
                    temporaneo.replace(self.percorso)
                    return
                except PermissionError:
                    if attesa_s is None:
                        print(
                            f"manifest non aggiornato (file bloccato): {self.percorso}", flush=True
                        )
                        return
                    time.sleep(attesa_s)


def ore_prima_del_mese(mese: date) -> np.ndarray:
    """Etichette delle 5 ore che con la prima del mese formano il suo primo slot cumulato."""
    inizio = np.datetime64(datetime(mese.year, mese.month, 1), "h")
    return inizio - np.arange(5, 0, -1).astype("timedelta64[h]")


def file_della_coda(cartella_code: Path, nome: str, mese: date) -> Path:
    return cartella_code / f"{nome}_{mese:%Y-%m}.npz"


def salva_coda(
    percorso: Path, coda: tuple[np.ndarray, np.ndarray], coordinate: dict[str, np.ndarray]
) -> None:
    """Ultime ore grezze di un mese completo, con la griglia del riquadro."""
    contenuto = io.BytesIO()
    np.savez_compressed(
        contenuto, ore=coda[0], valori=coda[1], x=coordinate["x"], y=coordinate["y"]
    )
    salva_atomico(percorso, contenuto.getvalue())


def coda_del_mese_prima(
    versione: VersioneInca,
    nome: str,
    mese: date,
    coordinate: dict[str, np.ndarray],
    cartella_code: Path,
    temporanea: Path,
    limite: LimiteBanda | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Ultime 5 ore grezze del mese prima di `mese`: dalla sua coda o, se manca, dal suo file.

    None se quelle ore non esistono (mese prima della versione, file assente o incompleto):
    allora lo slot delle 00 del primo di `mese` resta NaN.
    """
    precedente = (mese - timedelta(days=1)).replace(day=1)
    if precedente < versione.primo_mese:
        return None
    attese = ore_prima_del_mese(mese)
    percorso = file_della_coda(cartella_code, nome, precedente)
    if percorso.exists():
        with np.load(percorso) as salvata:
            if (
                np.array_equal(salvata["ore"].astype("datetime64[h]"), attese)
                and np.array_equal(salvata["x"], coordinate["x"])
                and np.array_equal(salvata["y"], coordinate["y"])
            ):
                return salvata["ore"], salvata["valori"]
    parametro = versione.parametri[nome]
    file = temporanea / f"{parametro}_{precedente:%Y%m}_coda.nc"
    if not scarica_file(versione.url.format(parametro=parametro, mese=precedente), file, limite):
        print(f"{nome} {precedente:%Y-%m}: file assente", flush=True)
        return None
    ore, valori, coordinate_file = leggi_riquadro(file, parametro, slice(-5, None))
    file.unlink()
    if not np.array_equal(ore.astype("datetime64[h]"), attese):
        print(f"{nome} {precedente:%Y-%m}: mancano le ultime ore del mese", flush=True)
        return None
    salva_coda(percorso, (ore, valori), coordinate_file)
    print(f"{nome} {precedente:%Y-%m}: ultime 5 ore dal file del mese", flush=True)
    return ore, valori


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--versione", type=int, choices=sorted(VERSIONI), default=1)
    parser.add_argument("--da", type=lambda s: date.fromisoformat(f"{s}-01"), default=None)
    parser.add_argument("--a", type=lambda s: date.fromisoformat(f"{s}-01"), default=None)
    parser.add_argument(
        "--store", type=Path, default=None, help="predefinito: quello della versione"
    )
    parser.add_argument("--min-free-gb", type=float, default=15.0)
    parser.add_argument(
        "--max-mb-s",
        type=float,
        default=None,
        help="tetto di banda di tutti i parametri insieme (MB/s); predefinito: nessuno",
    )
    parser.add_argument("--ricrea", action="store_true", help="cancella e ricrea lo store")
    parser.add_argument(
        "--orografia", action="store_true", help="scrive solo la quota INCA nello store esistente"
    )
    args = parser.parse_args()
    versione = VERSIONI[args.versione]
    args.store = args.store or versione.store
    if args.orografia:
        aggiungi_orografia(args.store, versione)
        return
    adesso = datetime.now(UTC).replace(tzinfo=None)
    elenco = mesi(
        args.da or versione.primo_mese,
        args.a or adesso.date().replace(day=1),
        versione.primo_mese,
    )
    ultimo_slot = slot_del_mese(elenco[-1]).stop - 1
    manifest_percorso = args.store.with_name(args.store.name + "_manifest.json")
    cartella_code = args.store.with_name(args.store.name + "_code")
    if args.ricrea:
        if args.store.exists():
            rimuovi_cartella(args.store)
        if cartella_code.exists():
            rimuovi_cartella(cartella_code)
        manifest_percorso.unlink(missing_ok=True)
    manifest = Manifest(manifest_percorso)
    limite = None if args.max_mb_s is None else LimiteBanda(args.max_mb_s * 1e6)
    temporanea = Path(tempfile.mkdtemp(prefix="inca_"))
    scrittura = threading.Lock()
    store_pronto = threading.Event()
    errori: list[str] = []
    if args.store.exists():
        store_pronto.set()
    print(
        f"{len(elenco)} mesi ({elenco[0]:%Y-%m} -> {elenco[-1]:%Y-%m}), store {args.store}",
        flush=True,
    )

    def flusso(nome: str) -> None:
        parametro, modo = versione.parametri[nome], VARIABILI[nome][0]
        coda: tuple[np.ndarray, np.ndarray] | None = None
        for mese in elenco:
            if manifest.contiene(nome, mese):
                coda = None
                continue
            if shutil.disk_usage(temporanea).free / 1e9 < args.min_free_gb:
                errori.append(f"{nome}: meno di {args.min_free_gb} GB liberi, fermo a {mese:%Y-%m}")
                return
            file = temporanea / f"{parametro}_{mese:%Y%m}.nc"
            partenza = time.monotonic()
            if not scarica_file(versione.url.format(parametro=parametro, mese=mese), file, limite):
                print(f"{nome} {mese:%Y-%m}: file assente", flush=True)
                coda = None
                continue
            megabyte = file.stat().st_size / 1e6
            ore, valori, coordinate = leggi_riquadro(file, parametro)
            file.unlink()
            if coda is None and modo != "istante":
                # Mese prima saltato (manifest, --da): le sue ultime ore servono lo stesso.
                coda = coda_del_mese_prima(
                    versione, nome, mese, coordinate, cartella_code, temporanea, limite
                )
            if coda is not None:
                ore, valori = np.concatenate([coda[0], ore]), np.concatenate([coda[1], valori])
            coda = (ore[-5:], valori[-5:])
            slot = slot_del_mese(mese)
            campo = aggrega(ore, valori, slot, modo)
            with scrittura:
                if not store_pronto.is_set():
                    prepara_store(args.store, ultimo_slot, coordinate, versione)
                    store_pronto.set()
                scrivi(args.store, nome, slot, campo)
            completo = ore[-1].astype("datetime64[h]") >= np.datetime64(
                istante_di(slot.stop - 1), "h"
            )
            if completo:
                if modo != "istante":
                    # Prima del manifest: un mese segnato completo ha sempre la sua coda.
                    salva_coda(file_della_coda(cartella_code, nome, mese), coda, coordinate)
                manifest.aggiungi(nome, mese)
            durata = time.monotonic() - partenza
            print(
                f"{nome} {mese:%Y-%m}: {megabyte:.0f} MB in {durata:.0f} s "
                f"({megabyte / durata:.1f} MB/s){'' if completo else ', mese incompleto'}",
                flush=True,
            )

    def protetto(nome: str) -> None:
        try:
            flusso(nome)
        except Exception as errore:  # gli altri parametri continuano; la ripresa riparte da qui
            errori.append(f"{nome}: {errore!r}")

    if store_pronto.is_set():
        with xr.open_zarr(args.store, consolidated=True) as esistente:
            coordinate = {nome: esistente[nome].values for nome in ("x", "y", "lat")}
            origine = esistente.attrs.get("dataset_inca", VERSIONI[1].dataset)
        if origine != versione.dataset:
            raise SystemExit(f"{args.store} contiene {origine}, non {versione.dataset}")
        prepara_store(args.store, ultimo_slot, coordinate, versione)
    thread = [threading.Thread(target=protetto, args=(nome,), name=nome) for nome in VARIABILI]
    for filo in thread:
        filo.start()
    for filo in thread:
        filo.join()
    shutil.rmtree(temporanea, ignore_errors=True)
    print(f"fatto; errori: {errori or 'nessuno'}", flush=True)
    if errori:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
