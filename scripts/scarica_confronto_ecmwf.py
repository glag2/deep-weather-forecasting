"""Scarica e misura le corse di ECMWF del confronto: IFS HRES (base) e AIFS Single (bersaglio).

Per ogni T0 e modello prende dalla copia di ECMWF Open Data sul Planetary Computer i sei campi che
prevediamo anche noi (t2m, vento a 10 m, nuvole, pioggia, neve) agli step +6...+120 h e l'orografia
dello step 0, con le sole richieste HTTP Range dei messaggi: circa 88 MB a corsa e modello. I GRIB
restano in memoria e non toccano il disco: decodificati (in un solo thread: eccodes non regge la
decodifica in parallelo) e ritagliati sul dominio, diventano le somme degli errori contro ERA5 e
contro l'analisi IFS, i valori alle stazioni e i nodi delle Dolomiti
(`dwf.confronto_ecmwf.misura_corsa`), circa 0,3 MB a corsa in
`datasets/confronto_ecmwf/<modello>/<AAAAMMGGHH>.npz`. Le corse gia' misurate si saltano: per
riprendere basta rilanciare. Non usa torch e gira a priorita' bassa, ma prende fino a 0,35 GB di RAM
(0,8 impegnati, 0,25 con OPENBLAS_NUM_THREADS=1): su un PC da 16 GB non accanto a un addestramento.

Di default le 80 corse delle 00 UTC che corrispondono alle finestre di test del fold 94 (T0 dal
15/04 al 03/07/2026). Il 13/05/2026, dentro il periodo, cambiano insieme le versioni di entrambi
(IFS da 49r1 a 50r1, AIFS da 1.1 a 2.0): la versione di ogni corsa si legge dai GRIB e si salva. Si
ferma con `datasets/confronto_ecmwf.ferma` o sotto `--disco-minimo-gb`.

Uso:
    python scripts/scarica_confronto_ecmwf.py --prova
    python scripts/scarica_confronto_ecmwf.py
    python scripts/scarica_confronto_ecmwf.py --da 2026-02-06 --fino 2026-03-28 --ogni-giorni 5
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections.abc import Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from datetime import date, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Any, NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import Request

import numpy as np

from dwf.config import Config
from dwf.confronto_ecmwf import (
    MODELLI_ECMWF,
    SCADENZE_ORE,
    ConfrontoError,
    VeritaSullaGriglia,
    campi_della_corsa,
    in_unita_comuni,
    leggi_dominio,
    leggi_stazioni_dei_punti,
    misura_corsa,
    percorso_corsa,
    salva_corsa,
)
from dwf.data.operational import (
    ARCHIVED_SOURCE,
    GRAVITY_M_S2,
    IndexEntry,
    OperationalRun,
    byte_range,
    find_entry,
    parse_index,
)
from dwf.registro import registra_esecuzione

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.archivio_operativo import open_with_retry  # noqa: E402

CONFIG_DEL_DOMINIO = RADICE / "configs" / "h_6h_5g_globale_crps.yaml"
CARTELLA = "confronto_ecmwf"
# T0 alle 00 UTC delle finestre di test del fold 94.
PRIMO_T0 = date(2026, 4, 15)
ULTIMO_T0 = date(2026, 7, 3)
# Nome di lavoro -> parametro di Open Data.
PARAMETRI = {"t2m": "2t", "u10": "10u", "v10": "10v", "tcc": "tcc", "tp": "tp", "sf": "sf"}
OROGRAFIA = "z"
INTESTAZIONI = {"User-Agent": "deep-weather-forecasting/operational"}
TENTATIVI_LETTURA = 4


class Messaggio(NamedTuple):
    """Un messaggio GRIB da scaricare: campo di lavoro, step e posizione nel file."""

    campo: str
    ore: int
    url: str
    voce: IndexEntry


def leggi_url(url: str, voce: IndexEntry | None = None) -> bytes:
    """Il contenuto di `url`, o il solo messaggio `voce` con una richiesta Range controllata; una
    risposta interrotta a meta' si richiede da capo (gli errori prima della risposta li ritenta gia'
    `open_with_retry`)."""
    intestazioni = dict(INTESTAZIONI)
    if voce is not None:
        inizio, fine = byte_range(voce)
        intestazioni["Range"] = f"bytes={inizio}-{fine}"
    for tentativo in range(TENTATIVI_LETTURA):
        try:
            with open_with_retry(Request(url, headers=intestazioni)) as risposta:
                contenuto = risposta.read()
                stato = risposta.status
            break
        except (HTTPException, ConnectionError, TimeoutError):
            if tentativo == TENTATIVI_LETTURA - 1:
                raise
            time.sleep(2.0**tentativo)
    if voce is None:
        return contenuto
    intero = contenuto[:4] == b"GRIB" and contenuto[-4:] == b"7777"
    if stato != 206 or len(contenuto) != voce.length or not intero:
        raise ConfrontoError(
            f"messaggio non valido da {url}: HTTP {stato}, {len(contenuto)} byte su {voce.length}"
        )
    return contenuto


def messaggi_dello_step(modello: str, corsa: datetime, ore: int) -> list[Messaggio]:
    """I messaggi da scaricare di uno step: i sei campi, o la sola orografia allo step 0."""
    run = OperationalRun(
        corsa.date(), corsa.hour, ore, source=ARCHIVED_SOURCE, model=MODELLI_ECMWF[modello].percorso
    )
    voci = parse_index(leggi_url(run.index_url).decode("utf-8"), run.index_url)
    parametri = PARAMETRI if ore else {OROGRAFIA: OROGRAFIA}
    messaggi = []
    for campo, parametro in parametri.items():
        voce = find_entry(voci, parameter=parametro, level_type="sfc", step_hours=ore)
        if voce is None:
            raise ConfrontoError(f"{run.stem} ({modello}): manca {parametro}")
        messaggi.append(Messaggio(campo, ore, run.grib_url, voce))
    return messaggi


def nodi_nel_grib(
    eccodes: Any, messaggio: Any, latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Righe e colonne dei nodi del dominio nella griglia regolare globale del messaggio."""

    def chiave(nome: str) -> Any:
        return eccodes.codes_get(messaggio, nome)

    diverse = ("iScansNegatively", "jScansPositively", "jPointsAreConsecutive", "bitmapPresent")
    if chiave("gridType") != "regular_ll" or any(chiave(nome) for nome in diverse):
        raise ConfrontoError("griglia GRIB inattesa: serve una regolare globale senza mancanti")
    righe = (chiave("latitudeOfFirstGridPointInDegrees") - np.asarray(latitudini, np.float64)) / (
        chiave("jDirectionIncrementInDegrees")
    )
    colonne = (
        (np.asarray(longitudini, np.float64) - chiave("longitudeOfFirstGridPointInDegrees")) % 360.0
    ) / chiave("iDirectionIncrementInDegrees")
    for posizioni, nodi in ((righe, chiave("Nj")), (colonne, chiave("Ni"))):
        interi = np.rint(posizioni)
        if np.abs(posizioni - interi).max() > 1e-3 or interi.min() < 0 or interi.max() >= nodi:
            raise ConfrontoError("i nodi del dominio non sono nodi della griglia GRIB")
    return np.rint(righe).astype(np.int64), np.rint(colonne).astype(np.int64)


def decodifica(
    contenuto: bytes,
    atteso: Messaggio,
    corsa: datetime,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Campo `(lat, lon)` sui nodi del dominio nelle unita' di `dwf.confronto_ecmwf.CAMPI`
    (l'orografia in metri) e versione del modello scritta nel GRIB."""
    import eccodes

    messaggio = eccodes.codes_new_from_message(contenuto)
    try:
        trovato = tuple(
            eccodes.codes_get(messaggio, nome)
            for nome in ("shortName", "endStep", "dataDate", "dataTime")
        )
        parametro = PARAMETRI.get(atteso.campo, atteso.campo)
        richiesto = (parametro, atteso.ore, int(f"{corsa:%Y%m%d}"), corsa.hour * 100)
        if trovato != richiesto:
            raise ConfrontoError(f"messaggio {trovato}, atteso {richiesto}")
        righe, colonne = nodi_nel_grib(eccodes, messaggio, latitudini, longitudini)
        forma = (eccodes.codes_get(messaggio, "Nj"), eccodes.codes_get(messaggio, "Ni"))
        valori = eccodes.codes_get_values(messaggio).reshape(forma)[np.ix_(righe, colonne)]
        unita = eccodes.codes_get(messaggio, "units")
        versione = str(eccodes.codes_get(messaggio, "modelVersion"))
    finally:
        eccodes.codes_release(messaggio)
    if atteso.campo == OROGRAFIA:
        return (valori / GRAVITY_M_S2).astype(np.float32), versione
    return in_unita_comuni(atteso.campo, valori, unita), versione


class CorsaScaricata(NamedTuple):
    """Una corsa di ECMWF nei `CAMPI`, con quota del modello, versione e byte ricevuti."""

    campi: dict[str, np.ndarray]
    quota_m: np.ndarray
    versione: str
    byte: int


def scarica_corsa(
    modello: str,
    corsa: datetime,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    esecutore: Executor,
) -> CorsaScaricata:
    """Tutti i messaggi di una corsa: rete in parallelo, decodifica nel thread di chi chiama."""
    per_step = esecutore.map(
        lambda ore: messaggi_dello_step(modello, corsa, ore), (0, *SCADENZE_ORE)
    )
    messaggi = [messaggio for elenco in per_step for messaggio in elenco]
    forma = (len(SCADENZE_ORE), len(latitudini), len(longitudini))
    passi = {campo: np.full(forma, np.nan, dtype=np.float32) for campo in PARAMETRI}
    quota = None
    versioni = set()
    ricevuti = 0
    contenuti = esecutore.map(lambda m: leggi_url(m.url, m.voce), messaggi)
    for messaggio, contenuto in zip(messaggi, contenuti, strict=True):
        ricevuti += len(contenuto)
        valori, versione = decodifica(contenuto, messaggio, corsa, latitudini, longitudini)
        versioni.add(versione)
        if messaggio.campo == OROGRAFIA:
            quota = valori
        else:
            passi[messaggio.campo][SCADENZE_ORE.index(messaggio.ore)] = valori
    if quota is None or len(versioni) != 1:
        raise ConfrontoError(f"corsa {corsa} di {modello}: versioni {sorted(versioni)}")
    return CorsaScaricata(campi_della_corsa(passi), quota, versioni.pop(), ricevuti)


def corse_richieste(
    primo: date, ultimo: date, ore: list[int], ogni_giorni: int = 1
) -> Iterator[datetime]:
    """Gli istanti T0 da `primo` a `ultimo` compresi, un giorno ogni `ogni_giorni`, alle `ore`."""
    for giorno in range(0, (ultimo - primo).days + 1, ogni_giorni):
        for ora in sorted(set(ore)):
            yield datetime(primo.year, primo.month, primo.day, ora) + timedelta(days=giorno)


def controlla_se_fermarsi(cartella: Path, disco_minimo_gb: float) -> None:
    ferma = cartella.with_name(cartella.name + ".ferma")
    if ferma.exists():
        raise SystemExit(f"trovato {ferma}: mi fermo, si riprende rilanciando")
    libero = shutil.disk_usage(cartella.parent).free / 1e9
    if libero < disco_minimo_gb:
        raise SystemExit(f"disco libero {libero:.1f} GB sotto {disco_minimo_gb} GB: mi fermo")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--da", type=date.fromisoformat, default=PRIMO_T0, help="primo T0")
    parser.add_argument("--fino", type=date.fromisoformat, default=ULTIMO_T0, help="ultimo T0")
    parser.add_argument("--ogni-giorni", type=int, default=1, help="un T0 ogni tanti giorni")
    parser.add_argument("--ore", type=int, nargs="+", choices=(0, 12), default=[0])
    parser.add_argument(
        "--modelli", nargs="+", choices=tuple(MODELLI_ECMWF), default=list(MODELLI_ECMWF)
    )
    parser.add_argument("--config", type=Path, default=CONFIG_DEL_DOMINIO)
    parser.add_argument(
        "--progetto", type=Path, default=RADICE, help="cartella che contiene datasets/"
    )
    parser.add_argument("--thread-rete", type=int, default=6)
    parser.add_argument("--disco-minimo-gb", type=float, default=5.0)
    parser.add_argument("--prova", action="store_true", help="solo l'elenco, senza rete")
    args = parser.parse_args()

    import psutil

    processo = psutil.Process()
    processo.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    config = Config.load(args.config, project_root=args.progetto)
    cartella = config.data_root / CARTELLA
    richieste = [
        (modello, corsa)
        for corsa in corse_richieste(args.da, args.fino, args.ore, args.ogni_giorni)
        for modello in args.modelli
    ]
    da_fare = [
        (modello, corsa)
        for modello, corsa in richieste
        if not percorso_corsa(cartella / modello, corsa).exists()
    ]
    print(f"{len(richieste)} corse, {len(richieste) - len(da_fare)} gia' misurate in {cartella}")
    if args.prova or not da_fare:
        return

    dominio = leggi_dominio(config)
    era5 = VeritaSullaGriglia(config.zarr_path, con_pioggia=True)
    # `ifs_store_path` senza i campi in quota: qui servono solo quelli al suolo.
    analisi_ifs = VeritaSullaGriglia(config.ifs_store_path, con_pioggia=False)
    stazioni = leggi_stazioni_dei_punti(config.stazioni_punti_path)
    saltate = []
    totale = 0
    with ThreadPoolExecutor(args.thread_rete) as esecutore:
        for numero, (modello, corsa) in enumerate(da_fare, 1):
            controlla_se_fermarsi(cartella, args.disco_minimo_gb)
            inizio = time.perf_counter()
            try:
                scaricata = scarica_corsa(
                    modello, corsa, dominio.latitudini, dominio.longitudini, esecutore
                )
                rete = time.perf_counter() - inizio
                contenuto = misura_corsa(
                    scaricata.campi, corsa, dominio, era5, analisi_ifs, stazioni, scaricata.quota_m
                )
            except (ConfrontoError, HTTPError, URLError, HTTPException, OSError) as errore:
                saltate.append(f"{modello} {corsa:%d/%m/%Y %H}")
                print(f"  saltata {modello} {corsa:%Y-%m-%d %H}: {errore}", flush=True)
                continue
            contenuto["modello"] = np.array(modello)
            contenuto["versione"] = np.array(scaricata.versione)
            salva_corsa(percorso_corsa(cartella / modello, corsa), contenuto)
            totale += scaricata.byte
            print(
                f"  {numero}/{len(da_fare)} {modello} {corsa:%Y-%m-%d %H} UTC "
                f"({scaricata.versione}): {scaricata.byte / 1e6:.0f} MB in {rete:.0f} s, conti "
                f"{time.perf_counter() - inizio - rete:.0f} s, memoria "
                f"{processo.memory_info().rss / 1e6:.0f} MB",
                flush=True,
            )
    print(f"scaricati {totale / 1e9:.2f} GB; saltate {len(saltate)}: {', '.join(saltate) or '-'}")
    if saltate:
        raise SystemExit(1)


if __name__ == "__main__":
    with registra_esecuzione("scarica_confronto_ecmwf"):
        main()
