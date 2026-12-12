"""Analisi IFS globali a 2 gradi per la griglia globale (todo A27), dagli archivi e dal mirror AWS.

Per ogni slot chiesto (`--da`/`--fino` o `--slot-file`; lo slot 0 e' il 01/01/2002 00 UTC, uno ogni
6 ore come negli store regionali) costruisce i 16 campi dello store ERA5 globale
(`scripts/scarica_era5_globale.py`) dall'analisi IFS di ECMWF Open Data a 0,25 gradi. Dieci sono
gia' negli archivi locali: msl, 2t, tcwv, 10u, 10v, t e z (o gh) a 500 hPa e t a 850 fra i 15
canali (`operational_archive_storico`, poi `operational_archive`), u e v a 850 fra i campi in quota
(`operational_archive_quota`). Gli altri sei (u, v e z a 250 hPa, u e v a 500, z a 850) si chiedono
con richieste HTTP Range, dall'indice gia' archiviato, al mirror AWS (a data.ecmwf.int le corse di
meno di 2 giorni) e restano in `operational_archive_globale` con lo stesso layout
(`<data>/<ora>z/<stem>.index`, `.selected.grib2`, `manifest.json`): lo stesso archivio che dal
ricongelamento di P riempie la raccolta (`raccogli_operativo.py --root
datasets/operational_archive_globale --fields u250 v250 z250 u500 v500 z850`); cio' che c'e' gia'
non si riscarica. Prima del ciclo 50r1 (13/05/2026) Open Data pubblica gh e non z: z = gh x
9,80665, esatto per definizione.

Medie conservative a 2 gradi, azzeramento nel riquadro di H, `scritto` e formato sono quelli dello
store ERA5 globale (`crea_store`, `Store`), che `dwf.data.era5_globale.LettoreEra5Globale` legge.
L'asse va dal 2002 a `--fine-asse` (default fine 2027): il periodo di P si aggiunge rilanciando con
altre date. Gli slot gia' scritti si saltano; quelli senza archivi locali completi restano non
scritti.

Con `--pause-p` aspetta fuori dalle giornate di P (09:20-10:45 e 13:15-14:15 UTC; P e' chiuso
dall'11/12/2026, D48, quindi di default non aspetta); si ferma con `<store>.ferma`,
sotto `--disco-minimo-gb` di disco libero o sopra `--memoria-massima-gb` di memoria del processo,
e si riparte rilanciando. Gira a priorita' bassa, con un campo a 0,25 gradi alla volta in memoria.

Uso (dalla radice del progetto):
    python scripts/costruisci_ifs_globale.py --da 2026-02-01T12 --fino 2026-03-28T06 --prova
    python scripts/costruisci_ifs_globale.py --slot-file slot.txt
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, install_opener, urlopen

import numpy as np
import scarica_campi_quota_ifs as quota
import scarica_era5_globale as era5
from archivio_operativo import load_manifest, sha256_file, write_manifest

from dwf.data.features import ritenta_se_bloccato
from dwf.data.operational import (
    ARCHIVED_SOURCE,
    GRAVITY_M_S2,
    IndexEntry,
    OperationalRun,
    byte_range,
    find_entry,
    read_index,
    stream_for_run,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINE = datetime(2002, 1, 1)
FINE_ASSE = datetime(2027, 12, 31, 18)
ARCHIVI_15 = ("operational_archive_storico", "operational_archive")
ARCHIVIO_QUOTA = "operational_archive_quota"
ARCHIVIO_GLOBALE = "operational_archive_globale"
NOME_STORE = "ifs_globale_2p0.zarr"
# Ore UTC delle giornate di P, in cui non si scarica ne' si scrive.
PAUSE_P = (("09:20", "10:45"), ("13:15", "14:15"))
INTESTAZIONE = {"User-Agent": "deep-weather-forecasting/operational"}
# Rete assente: si riprova lo slot con attese che raddoppiano, poi ci si ferma.
TENTATIVI_RETE = 6
ATTESA_RETE_INIZIALE_S = 120.0
ATTESA_RETE_MASSIMA_S = 1800.0
# Per campo dello store i parametri Open Data ammessi, il primo se c'e', e il livello in hPa.
MESSAGGI: dict[str, tuple[tuple[str, ...], int | None]] = {
    "u250": (("u",), 250),
    "v250": (("v",), 250),
    "z250": (("z", "gh"), 250),
    "u500": (("u",), 500),
    "v500": (("v",), 500),
    "z500": (("z", "gh"), 500),
    "t500": (("t",), 500),
    "u850": (("u",), 850),
    "v850": (("v",), 850),
    "z850": (("z", "gh"), 850),
    "t850": (("t",), 850),
    "msl": (("msl",), None),
    "t2m": (("2t",), None),
    "tcwv": (("tcwv",), None),
    "u10": (("10u",), None),
    "v10": (("10v",), None),
}
DA_SCARICARE = ("u250", "v250", "z250", "u500", "v500", "z850")


class Fermata(Exception):
    """Arresto chiesto o necessario: si riprende rilanciando."""


class CorsaIncompleta(Exception):
    """Archivi locali, indice o GRIB senza tutto cio' che serve allo slot."""


def stampa(testo: str) -> None:
    print(f"[{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}] {testo}", flush=True)


# --------------------------------------------------------------------------- #
# Asse degli slot
# --------------------------------------------------------------------------- #


def istante_utc(testo: str) -> datetime:
    """Istante ISO 8601 come UTC senza fuso (senza fuso vale gia' come UTC)."""
    istante = datetime.fromisoformat(testo)
    return istante.astimezone(UTC).replace(tzinfo=None) if istante.tzinfo else istante


def slot_di(istante: datetime) -> int:
    """Slot di un istante UTC sull'asse degli store (0 = 01/01/2002 00 UTC)."""
    numero, resto = divmod(istante - ORIGINE, timedelta(hours=6))
    if resto or numero < 0:
        raise ValueError(f"{istante:%Y-%m-%d %H:%M} non e' uno slot a 6 ore dal 2002")
    return numero


def istante_di(slot: int) -> datetime:
    return ORIGINE + timedelta(hours=6 * int(slot))


def tempi_dell_asse(fine: datetime) -> np.ndarray:
    passi = np.arange(slot_di(fine) + 1) * np.timedelta64(6, "h")
    return np.datetime64(ORIGINE, "ns") + passi


def slot_richiesti(da: datetime | None, fino: datetime | None, file_slot: Path | None) -> list[int]:
    """Gli slot dell'intervallo `[da, fino]` oppure quelli del file (uno per riga), ordinati."""
    if file_slot is not None:
        if da is not None or fino is not None:
            raise ValueError("--slot-file esclude --da e --fino")
        slot = sorted({int(riga) for riga in file_slot.read_text(encoding="utf-8").split()})
        if not slot:
            raise ValueError(f"{file_slot} non elenca slot")
        return slot
    if da is None or fino is None or fino < da:
        raise ValueError("servono --da e --fino in ordine, oppure --slot-file")
    return list(range(slot_di(da), slot_di(fino) + 1))


# --------------------------------------------------------------------------- #
# Archivi e indici
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Corsa:
    """L'analisi (step 0) di uno slot negli archivi locali."""

    corsa: OperationalRun
    indice: Path
    grib_15: Path
    grib_quota: Path

    @property
    def cartella(self) -> Path:
        return Path(self.corsa.date_token) / f"{self.corsa.run_hour:02d}z"


def corsa_dello_slot(dati: Path, slot: int, adesso: datetime) -> Corsa:
    """I file locali dell'analisi dello slot; `adesso` (UTC senza fuso) sceglie la sorgente come
    la raccolta: data.ecmwf.int sotto i 2 giorni, poi il mirror AWS."""
    istante = istante_di(slot)
    sorgente = "ecmwf" if adesso - istante < quota.ETA_MASSIMA_ECMWF else ARCHIVED_SOURCE
    stream = stream_for_run(istante.date(), istante.hour)
    corsa = OperationalRun(istante.date(), istante.hour, 0, stream, sorgente)
    cartella = Path(corsa.date_token) / f"{istante.hour:02d}z"
    for archivio in ARCHIVI_15:
        indice = dati / archivio / cartella / f"{corsa.stem}.index"
        grib_15 = indice.with_name(f"{corsa.stem}.selected.grib2")
        if indice.is_file() and grib_15.is_file():
            break
    else:
        raise CorsaIncompleta("analisi assente dagli archivi dei 15 canali")
    grib_quota = dati / ARCHIVIO_QUOTA / cartella / f"{corsa.stem}.selected.grib2"
    if not grib_quota.is_file():
        raise CorsaIncompleta("campi in quota assenti dal loro archivio")
    return Corsa(corsa, indice, grib_15, grib_quota)


def voci_da_scaricare(voci: Sequence[IndexEntry]) -> dict[str, IndexEntry]:
    """Il messaggio a step 0 di ognuno dei 6 campi da scaricare, z prima di gh."""
    trovate = {}
    for campo in DA_SCARICARE:
        parametri, livello = MESSAGGI[campo]
        candidate = (
            find_entry(
                tuple(voci), parameter=parametro, level_type="pl", step_hours=0, level_hpa=livello
            )
            for parametro in parametri
        )
        voce = next((candidata for candidata in candidate if candidata is not None), None)
        if voce is None:
            raise CorsaIncompleta(f"{campo} assente dall'indice")
        trovate[campo] = voce
    return trovate


# --------------------------------------------------------------------------- #
# Rete
# --------------------------------------------------------------------------- #


@dataclass
class Traffico:
    """Richieste, byte ricevuti e risposte di rallentamento (429 e 5xx) per codice."""

    apri_url: Callable[..., Any] = urlopen
    richieste: int = 0
    byte: int = 0
    rallentamenti: Counter[int] = field(default_factory=Counter)

    def apri(self, richiesta: Request) -> Any:
        """Una richiesta: i ritentativi li fa `scarica_campi_quota_ifs.apri_con_pazienza`."""
        self.richieste += 1
        try:
            return self.apri_url(richiesta, timeout=180)
        except HTTPError as errore:
            if errore.code in quota.CODICI_RALLENTAMENTO:
                self.rallentamenti[errore.code] += 1
            raise


def scarica_messaggi(
    url: str,
    voci: Sequence[IndexEntry],
    destinazione: Path,
    traffico: Traffico,
    attendi: Callable[[float], None],
) -> None:
    """I messaggi in ordine di offset con richieste HTTP Range; il file prende il suo nome solo se
    ogni messaggio e' un GRIB2 intero della lunghezza dell'indice."""
    ordinate = sorted(voci, key=lambda voce: voce.offset)
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destinazione.parent,
        prefix=f"{destinazione.name}.",
        suffix=".part",
        delete=False,
    ) as temporaneo:
        parziale = Path(temporaneo.name)
        try:
            for voce in ordinate:
                inizio, fine = byte_range(voce)
                richiesta = Request(
                    url, headers={**INTESTAZIONE, "Range": f"bytes={inizio}-{fine}"}
                )
                with quota.apri_con_pazienza(
                    richiesta, apri=traffico.apri, attendi=attendi
                ) as risposta:
                    intervallo = risposta.headers.get("Content-Range", "")
                    if risposta.status != 206 or not intervallo.startswith(
                        f"bytes {inizio}-{fine}/"
                    ):
                        raise RuntimeError(
                            f"Range {inizio}-{fine} non rispettato: HTTP {risposta.status}, "
                            f"Content-Range {intervallo!r}"
                        )
                    messaggio = risposta.read()
                if len(messaggio) != voce.length:
                    raise RuntimeError(f"messaggio di {len(messaggio)} byte, attesi {voce.length}")
                traffico.byte += len(messaggio)
                temporaneo.write(messaggio)
            temporaneo.flush()
            os.fsync(temporaneo.fileno())
        except BaseException:
            temporaneo.close()
            parziale.unlink(missing_ok=True)
            raise
    try:
        quota.controlla_messaggi(parziale, [voce.length for voce in ordinate])
    except RuntimeError:
        parziale.unlink(missing_ok=True)
        raise
    ritenta_se_bloccato(parziale.replace)(destinazione)


def archivia_corsa(
    dati: Path, corsa: Corsa, traffico: Traffico, attendi: Callable[[float], None]
) -> Path:
    """I 6 messaggi della corsa in `operational_archive_globale`, con la copia dell'indice e la
    voce del manifest; se il GRIB c'e' gia' con i byte giusti non si scarica nulla."""
    voci = voci_da_scaricare(read_index(corsa.indice))
    radice = dati / ARCHIVIO_GLOBALE
    indice = radice / corsa.cartella / corsa.indice.name
    grib = indice.with_name(f"{corsa.corsa.stem}.selected.grib2")
    chiave = f"{corsa.cartella.as_posix()}/0h"
    manifest = load_manifest(radice / "manifest.json")
    attesi = sum(voce.length for voce in voci.values())
    completo = grib.is_file() and grib.stat().st_size == attesi
    if completo and chiave in manifest:
        return grib
    if not completo:
        scarica_messaggi(corsa.corsa.grib_url, list(voci.values()), grib, traffico, attendi)
    if not indice.is_file():
        copia = indice.with_name(indice.name + ".part")
        shutil.copyfile(corsa.indice, copia)
        ritenta_se_bloccato(copia.replace)(indice)
    manifest[chiave] = {
        "date": corsa.corsa.run_date.isoformat(),
        "hour": corsa.corsa.run_hour,
        "step_hours": 0,
        "stream": corsa.corsa.stream,
        "source": corsa.corsa.source,
        "index": str(indice),
        "index_bytes": indice.stat().st_size,
        "index_sha256": sha256_file(indice),
        "grib": str(grib),
        "grib_bytes": grib.stat().st_size,
        "grib_sha256": sha256_file(grib),
        "selected_fields": list(DA_SCARICARE),
        "analysis_fields_missing": [],
        "alternative_fields": [campo for campo, voce in voci.items() if voce.parameter == "gh"],
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    write_manifest(radice / "manifest.json", manifest)
    return grib


# --------------------------------------------------------------------------- #
# Decodifica e medie a 2 gradi
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Griglia:
    """Reticolo regolare di un messaggio: (prima, ultima, quante) latitudini e (prima, passo,
    quante) longitudini, nell'ordine dei valori."""

    latitudini: tuple[float, float, int]
    longitudini: tuple[float, float, int]

    def coordinate(self) -> tuple[np.ndarray, np.ndarray]:
        """Centri delle celle; longitudini in [-180, 180), anche dopo il giro."""
        primo, passo, quante = self.longitudini
        longitudini = (primo + passo * np.arange(quante) + 180.0) % 360.0 - 180.0
        return np.linspace(*self.latitudini), longitudini


def campo_del_messaggio(parametro: str, livello: int | None) -> str | None:
    """Il campo dello store di un messaggio (parametro Open Data, livello in hPa o None)."""
    for campo, (parametri, livello_campo) in MESSAGGI.items():
        if parametro in parametri and livello == livello_campo:
            return campo
    return None


def in_unita_dello_store(parametro: str, valori: np.ndarray) -> np.ndarray:
    """gh (metri geopotenziali) diventa z (m2/s2); il resto e' gia' nelle unita' dell'ERA5."""
    return valori * GRAVITY_M_S2 if parametro == "gh" else valori


class Medie:
    """Medie conservative a 2 gradi, con i pesi calcolati una volta per reticolo sorgente."""

    def __init__(self) -> None:
        self._pesi: dict[Griglia, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, valori: np.ndarray, griglia: Griglia) -> np.ndarray:
        if griglia not in self._pesi:
            latitudini, longitudini = griglia.coordinate()
            # Pesi sulle longitudini ordinate, riportati poi alle colonne del messaggio.
            ordine = np.argsort(longitudini)
            pesi_lon = np.empty((era5.LONGITUDINI.size, longitudini.size))
            pesi_lon[:, ordine] = era5.pesi_longitudine(longitudini[ordine], era5.LONGITUDINI)
            pesi_lat = era5.pesi_latitudine(latitudini, era5.LATITUDINI)
            self._pesi[griglia] = (pesi_lat, pesi_lon)
        return era5.ricampiona(valori[None], *self._pesi[griglia])[0]


def _leggi_messaggio(
    eccodes: Any, messaggio: Any, nome_file: str
) -> tuple[str, str, np.ndarray, Griglia] | None:
    """Campo, parametro, valori `(lat, lon)` e reticolo di un messaggio; None se non serve."""

    def chiave(nome: str) -> Any:
        return eccodes.codes_get(messaggio, nome)

    parametro = chiave("shortName")
    livello = int(chiave("level")) if chiave("typeOfLevel") == "isobaricInhPa" else None
    campo = campo_del_messaggio(parametro, livello)
    if campo is None:
        return None
    if chiave("bitmapPresent") or chiave("jPointsAreConsecutive"):
        raise CorsaIncompleta(f"{campo} in {nome_file}: valori mancanti o in colonne")
    ni, nj = int(chiave("Ni")), int(chiave("Nj"))
    passo = float(chiave("iDirectionIncrementInDegrees"))
    griglia = Griglia(
        (
            float(chiave("latitudeOfFirstGridPointInDegrees")),
            float(chiave("latitudeOfLastGridPointInDegrees")),
            nj,
        ),
        (
            float(chiave("longitudeOfFirstGridPointInDegrees")),
            -passo if chiave("iScansNegatively") else passo,
            ni,
        ),
    )
    valori = eccodes.codes_get_values(messaggio).reshape(nj, ni)
    return campo, parametro, valori, griglia


def leggi_campi(grib: Iterable[Path], medie: Medie) -> dict[str, np.ndarray]:
    """I 16 campi a 2 gradi dai GRIB, un messaggio alla volta; errore se un campo manca, e' doppio
    o ha valori non finiti."""
    import eccodes

    campi: dict[str, np.ndarray] = {}
    for percorso in grib:
        with percorso.open("rb") as file:
            while (messaggio := eccodes.codes_grib_new_from_file(file)) is not None:
                try:
                    letto = _leggi_messaggio(eccodes, messaggio, percorso.name)
                finally:
                    eccodes.codes_release(messaggio)
                if letto is None:
                    continue
                campo, parametro, valori, griglia = letto
                if campo in campi:
                    raise CorsaIncompleta(f"{campo} due volte (in {percorso.name})")
                campi[campo] = medie(in_unita_dello_store(parametro, valori), griglia)
    mancanti = sorted(set(MESSAGGI) - set(campi))
    if mancanti:
        raise CorsaIncompleta(f"campi assenti dai GRIB: {mancanti}")
    non_finiti = sorted(nome for nome, valori in campi.items() if not np.isfinite(valori).all())
    if non_finiti:
        raise CorsaIncompleta(f"valori non finiti in {non_finiti}")
    return campi


def prepara_store(destinazione: Path, fine_asse: datetime) -> era5.Store:
    """Lo store delle analisi IFS, creato vuoto con l'asse fino a `fine_asse` se manca."""
    if not destinazione.exists():
        era5.crea_store(
            destinazione,
            tempi_dell_asse(fine_asse),
            attributi={
                "descrizione": "analisi IFS globali a 2 gradi, medie conservative, slot a 6 ore "
                "dal 2002-01-01 come gli store regionali (formato dello store ERA5 globale)",
                "fonti": "ECMWF Open Data a 0,25 gradi (CC-BY-4.0) dagli archivi operativi e dal "
                "mirror AWS; z = gh x 9,80665 dove Open Data non ha z",
                "riquadro_h": "nel riquadro di H i campi gia' nello store regionale valgono 0",
                "creato": datetime.now(UTC).date().isoformat(),
            },
        )
    return era5.Store(destinazione)


# --------------------------------------------------------------------------- #
# Guardia
# --------------------------------------------------------------------------- #


def in_pausa_p(adesso: datetime) -> bool:
    ora = adesso.strftime("%H:%M")
    return any(inizio <= ora < fine for inizio, fine in PAUSE_P)


def memoria_del_processo_gb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 1e9


def priorita_bassa() -> None:
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)


class Guardia:
    """File di arresto, disco libero, memoria del processo e, con `pause_p`, giornate di P."""

    def __init__(
        self,
        destinazione: Path,
        disco_minimo_gb: float,
        memoria_massima_gb: float,
        *,
        pause_p: bool = False,
        adesso: Callable[[], datetime] = lambda: datetime.now(UTC),
        disco_libero_gb: Callable[[Path], float] = quota.libero_gb,
        memoria_gb: Callable[[], float] = memoria_del_processo_gb,
        dormi: Callable[[float], None] = time.sleep,
    ) -> None:
        self.file_ferma = destinazione.with_name(destinazione.name + ".ferma")
        self.cartella = destinazione.parent
        self.disco_minimo_gb = disco_minimo_gb
        self.memoria_massima_gb = memoria_massima_gb
        self.pause_p = pause_p
        self.adesso = adesso
        self.disco_libero_gb = disco_libero_gb
        self.memoria_gb = memoria_gb
        self.dormi = dormi
        self.memoria_di_picco_gb = 0.0

    def controlla(self) -> None:
        if self.file_ferma.exists():
            raise Fermata(f"trovato {self.file_ferma.name}")
        libero = self.disco_libero_gb(self.cartella)
        if libero < self.disco_minimo_gb:
            raise Fermata(f"disco libero {libero:.1f} GB sotto {self.disco_minimo_gb} GB")
        memoria = self.memoria_gb()
        self.memoria_di_picco_gb = max(self.memoria_di_picco_gb, memoria)
        if memoria > self.memoria_massima_gb:
            raise Fermata(f"memoria del processo {memoria:.2f} GB oltre {self.memoria_massima_gb}")

    def fuori_da_p(self) -> None:
        if self.pause_p and in_pausa_p(self.adesso()):
            stampa("giornata di P: in pausa")
            while in_pausa_p(self.adesso()):
                self.controlla()
                self.dormi(60.0)
            stampa("fine della pausa")
        self.controlla()

    def attendi(self, secondi: float) -> None:
        """Attesa fra due tentativi di rete, che con `pause_p` non sconfina nelle giornate di P."""
        self.dormi(secondi)
        self.fuori_da_p()


# --------------------------------------------------------------------------- #
# Giro
# --------------------------------------------------------------------------- #


def campi_dello_slot(
    dati: Path, slot: int, traffico: Traffico, medie: Medie, guardia: Guardia, adesso: datetime
) -> dict[str, np.ndarray]:
    corsa = corsa_dello_slot(dati, slot, adesso)
    grib_globale = archivia_corsa(dati, corsa, traffico, guardia.attendi)
    return leggi_campi((corsa.grib_15, corsa.grib_quota, grib_globale), medie)


def costruisci(
    dati: Path,
    slot: Sequence[int],
    guardia: Guardia,
    *,
    fine_asse: datetime = FINE_ASSE,
    pausa_s: float = 0.5,
    traffico: Traffico | None = None,
    adesso: Callable[[], datetime] = lambda: datetime.now(UTC).replace(tzinfo=None),
) -> dict[str, Any]:
    """Scrive gli slot chiesti non ancora scritti; restituisce i conteggi del giro."""
    traffico = traffico or Traffico()
    ultimo = slot_di(fine_asse)
    fuori = [numero for numero in slot if not 0 <= numero <= ultimo]
    if fuori:
        raise ValueError(f"slot fuori dall'asse 0-{ultimo}: {fuori[:5]}")
    guardia.fuori_da_p()
    store = prepara_store(dati / NOME_STORE, fine_asse)
    scritti_prima = store.scritti()
    if scritti_prima.size <= max(slot):
        raise ValueError(
            f"lo store ha {scritti_prima.size} slot: va ricreato con un asse piu' lungo"
        )
    medie = Medie()
    esito: dict[str, Any] = {"scritti": 0, "gia_scritti": 0, "saltati": {}}
    partenza = time.monotonic()
    for numero, scelto in enumerate(slot, 1):
        guardia.fuori_da_p()
        if scritti_prima[scelto]:
            esito["gia_scritti"] += 1
            continue
        campi, motivo, attesa = None, "", ATTESA_RETE_INIZIALE_S
        for tentativo in range(TENTATIVI_RETE):
            try:
                campi = campi_dello_slot(dati, scelto, traffico, medie, guardia, adesso())
                break
            except HTTPError as errore:
                motivo, transitorio = (
                    f"HTTP {errore.code}",
                    errore.code in quota.CODICI_RALLENTAMENTO,
                )
            except (URLError, TimeoutError, ConnectionError, HTTPException) as errore:
                motivo, transitorio = f"{type(errore).__name__}: {errore}", True
            except (CorsaIncompleta, RuntimeError, ValueError) as errore:
                motivo, transitorio = f"{type(errore).__name__}: {errore}", False
            if not transitorio:
                break
            if tentativo == TENTATIVI_RETE - 1:
                raise Fermata(f"rete assente allo slot {scelto} ({motivo})")
            stampa(f"slot {scelto}: {motivo}, nuova prova fra {attesa:.0f} s")
            guardia.attendi(attesa)
            attesa = min(2 * attesa, ATTESA_RETE_MASSIMA_S)
        if campi is None:
            esito["saltati"][scelto] = motivo
            stampa(f"slot {scelto} ({istante_di(scelto):%d/%m/%Y %H} UTC) saltato: {motivo}")
            continue
        ritenta_se_bloccato(store.scrivi)(
            scelto, {nome: valori[None] for nome, valori in campi.items()}
        )
        esito["scritti"] += 1
        if numero % 20 == 0 or numero == len(slot):
            stampa(
                f"{numero}/{len(slot)}: scritti {esito['scritti']}, gia' scritti "
                f"{esito['gia_scritti']}, saltati {len(esito['saltati'])}; "
                f"{traffico.byte / 1e6:.1f} MB in {traffico.richieste} richieste, rallentamenti "
                f"{dict(traffico.rallentamenti)}; {(time.monotonic() - partenza) / 60:.1f} min"
            )
        guardia.dormi(pausa_s)
    esito.update(
        richieste=traffico.richieste,
        mb=round(traffico.byte / 1e6, 2),
        rallentamenti=dict(traffico.rallentamenti),
        minuti=round((time.monotonic() - partenza) / 60, 1),
        memoria_di_picco_gb=round(guardia.memoria_di_picco_gb, 3),
    )
    return esito


def prova(dati: Path, slot: Sequence[int]) -> None:
    """Slot con archivi locali completi e byte da scaricare, senza rete ne' scritture."""
    adesso = datetime.now(UTC).replace(tzinfo=None)
    byte, assenti = 0, Counter()
    for scelto in slot:
        try:
            corsa = corsa_dello_slot(dati, scelto, adesso)
            byte += sum(
                voce.length for voce in voci_da_scaricare(read_index(corsa.indice)).values()
            )
        except (CorsaIncompleta, ValueError) as errore:
            assenti[str(errore)] += 1
    stampa(
        f"{len(slot)} slot dal {istante_di(slot[0]):%d/%m/%Y %H} al "
        f"{istante_di(slot[-1]):%d/%m/%Y %H} UTC: {len(slot) - sum(assenti.values())} con gli "
        f"archivi locali, {byte / 1e6:.1f} MB da scaricare; senza: {dict(assenti)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dati", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--da", type=istante_utc, help="primo istante UTC incluso")
    parser.add_argument("--fino", type=istante_utc, help="ultimo istante UTC incluso")
    parser.add_argument("--slot-file", type=Path, help="slot da scrivere, uno per riga")
    parser.add_argument("--fine-asse", type=istante_utc, default=FINE_ASSE)
    parser.add_argument("--disco-minimo-gb", type=float, default=5.0)
    parser.add_argument("--memoria-massima-gb", type=float, default=0.5)
    parser.add_argument("--pausa", type=float, default=0.5, help="secondi fra due slot")
    parser.add_argument("--prova", action="store_true", help="conta senza rete ne' scritture")
    parser.add_argument(
        "--pause-p", action="store_true", help="non scarica ne' scrive nelle giornate di P"
    )
    args = parser.parse_args()
    try:
        slot = slot_richiesti(args.da, args.fino, args.slot_file)
    except ValueError as errore:
        parser.error(str(errore))
    dati = args.dati.resolve()
    if args.prova:
        prova(dati, slot)
        return 0
    priorita_bassa()
    install_opener(build_opener(quota.RedirectControllato()))
    guardia = Guardia(
        dati / NOME_STORE, args.disco_minimo_gb, args.memoria_massima_gb, pause_p=args.pause_p
    )
    try:
        esito = costruisci(dati, slot, guardia, fine_asse=args.fine_asse, pausa_s=args.pausa)
    except Fermata as fermata:
        stampa(f"FERMATA: {fermata}")
        return 1
    stampa(f"fatto: {esito}")
    return 1 if esito["saltati"] else 0


if __name__ == "__main__":
    with registra_esecuzione("costruisci_ifs_globale"):
        codice = main()
    raise SystemExit(codice)
