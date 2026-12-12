"""ERA5 globale a 2 gradi: il contesto delle correnti attorno al dominio di H (todo A27).

16 campi a 6 ore sugli stessi slot dello store ERA5 regionale (01/01/2002 - fine dello store):
vento e geopotenziale a 250, 500 e 850 hPa, temperatura a 500 e 850 hPa, pressione al livello del
mare, temperatura a 2 m, vapore totale e vento a 10 m. Fino al 10/01/2023 dalla copia ERA5 a 1,5
gradi, gia' ricampionata in modo conservativo, di WeatherBench2 (Google Cloud Storage pubblico,
nessuna coda); poi dal CDS a 1 grado, una richiesta per anno e per tipo di livello, UNA ALLA VOLTA
(ECMWF disattiva gli account con richieste in parallelo). Entrambe le fonti vanno a 2 gradi con
medie conservative sulle celle. Dentro il riquadro di H (`riquadro_h` = 1) i campi che lo store
regionale ha gia' valgono 0; quelli che non ha (vento a 250 e 500 hPa, geopotenziale a 250 e 850
hPa) restano interi, perche' la corrente a getto esce dall'Atlantico proprio li'.

Ripartibile: `scritto` vale 1 per gli slot scritti; il manifest tiene le richieste CDS e alla
ripartenza riprende quella in corso invece di inviarne un'altra. Si ferma con `<store>.ferma`,
sotto `--disco-minimo-gb` di disco libero o se lo store supera `--budget-gb`; si riparte
rilanciando. Con `--pause-p` gli scarichi si fermano durante le giornate di P (09:20-10:40,
13:20-14:10 UTC); senza, P e' chiuso dall'11/12/2026 (D48), non si fermano.

Uso (dalla radice del progetto):
    python scripts/scarica_era5_globale.py --env-file <file .env con le chiavi del CDS>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATI = PROJECT_ROOT / "datasets"
STORE_REGIONALE = DATI / "era5_slots_g_6h_quota.zarr"
# Lo store in quota nasce come copia di questo, con lo stesso asse degli slot: finche' non c'e'
# l'asse si legge da qui (todo A27, 12/12/2026).
STORE_REGIONALE_BASE = DATI / "era5_slots_g_6h.zarr"
DESTINAZIONE = DATI / "era5_globale_2p0.zarr"
LATITUDINI = np.linspace(90.0, -90.0, 91)
LONGITUDINI = np.arange(-180.0, 180.0, 2.0)
DIMENSIONI = ("slot", "latitude", "longitude")
SLOT_PER_BLOCCO = 64
# Riquadro di H: sud, nord, ovest, est.
RIQUADRO_H = (10.0, 75.0, -40.0, 60.0)

WB2 = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
)
WB2_ORIGINE = np.datetime64("1959-01-01T00", "h")
WB2_ISTANTI_PER_BLOCCO = 8
WB2_OPERAI = 8
CDS_PRESSIONE = "reanalysis-era5-pressure-levels"
CDS_SUPERFICIE = "reanalysis-era5-single-levels"
CDS_LIVELLI = (250, 500, 850)
INTESTAZIONE = {"User-Agent": "deep-weather-forecasting/era5-globale"}
TENTATIVI = 5
# Ore UTC in cui gli scarichi lasciano la rete alla giornata di P (solo con --pause-p).
PAUSE_P = (("09:20", "10:40"), ("13:20", "14:10"))


@dataclass(frozen=True)
class Campo:
    """Un campo dello store: sorgenti, codifica e se lo store regionale lo ha gia'."""

    nome: str
    variabile: str
    livello: int | None
    # Nome breve nei GRIB del CDS.
    grib: str
    # ("bit", bit di mantissa) oppure ("int16", passo, centro).
    codifica: tuple[Any, ...]
    nel_regionale: bool


def _vento(nome: str, componente: str, livello: int | None, regionale: bool) -> Campo:
    prefisso = "10m_" if livello is None else ""
    grib = f"10{componente}" if livello is None else componente
    return Campo(
        nome,
        f"{prefisso}{componente}_component_of_wind",
        livello,
        grib,
        ("int16", 0.05, 0.0),
        regionale,
    )


CAMPI = (
    _vento("u250", "u", 250, False),
    _vento("v250", "v", 250, False),
    Campo("z250", "geopotential", 250, "z", ("int16", 10.0, 100000.0), False),
    _vento("u500", "u", 500, False),
    _vento("v500", "v", 500, False),
    Campo("z500", "geopotential", 500, "z", ("int16", 10.0, 54000.0), True),
    Campo("t500", "temperature", 500, "t", ("bit", 11), True),
    _vento("u850", "u", 850, True),
    _vento("v850", "v", 850, True),
    Campo("z850", "geopotential", 850, "z", ("int16", 10.0, 14000.0), False),
    Campo("t850", "temperature", 850, "t", ("bit", 11), True),
    Campo("msl", "mean_sea_level_pressure", None, "msl", ("bit", 12), True),
    Campo("t2m", "2m_temperature", None, "2t", ("bit", 11), True),
    Campo("tcwv", "total_column_water_vapour", None, "tcwv", ("int16", 0.05, 30.0), True),
    _vento("u10", "u", None, True),
    _vento("v10", "v", None, True),
)


class Fermata(RuntimeError):
    """Arresto chiesto o necessario: si riprende rilanciando."""


def stampa(testo: str) -> None:
    print(f"[{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}] {testo}", flush=True)


# --------------------------------------------------------------------------- #
# Medie conservative
# --------------------------------------------------------------------------- #


def _bordi(centri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    passo = abs(float(centri[1] - centri[0]))
    return centri - passo / 2, centri + passo / 2


def pesi_latitudine(sorgente: np.ndarray, destinazione: np.ndarray) -> np.ndarray:
    """Matrice (destinazione, sorgente) della media conservativa in latitudine: le celle pesano
    per area, cioe' per differenza del seno della latitudine; ai poli sono mezze celle."""
    s0, s1 = (np.clip(bordo, -90.0, 90.0) for bordo in _bordi(np.asarray(sorgente, float)))
    d0, d1 = (np.clip(bordo, -90.0, 90.0) for bordo in _bordi(np.asarray(destinazione, float)))
    basso = np.maximum(d0[:, None], s0[None, :])
    alto = np.minimum(d1[:, None], s1[None, :])
    pesi = np.where(alto > basso, np.sin(np.radians(alto)) - np.sin(np.radians(basso)), 0.0)
    return pesi / pesi.sum(axis=1, keepdims=True)


def pesi_longitudine(sorgente: np.ndarray, destinazione: np.ndarray) -> np.ndarray:
    """Matrice (destinazione, sorgente) della media conservativa in longitudine, periodica."""
    s0, s1 = _bordi(np.asarray(sorgente, float))
    d0, d1 = _bordi(np.asarray(destinazione, float))
    pesi = np.zeros((len(d0), len(s0)))
    for giro in (-360.0, 0.0, 360.0):
        basso = np.maximum(d0[:, None], s0[None, :] + giro)
        alto = np.minimum(d1[:, None], s1[None, :] + giro)
        pesi += np.clip(alto - basso, 0.0, None)
    return pesi / pesi.sum(axis=1, keepdims=True)


def ricampiona(campo: np.ndarray, peso_lat: np.ndarray, peso_lon: np.ndarray) -> np.ndarray:
    """`(istanti, lat, lon)` della sorgente -> `(istanti, 91, 180)` a 2 gradi."""
    return np.einsum(
        "ij,tjk,lk->til", peso_lat, np.asarray(campo, np.float64), peso_lon, optimize=True
    ).astype(np.float32)


def maschera_riquadro() -> np.ndarray:
    sud, nord, ovest, est = RIQUADRO_H
    latitudini, longitudini = LATITUDINI, LONGITUDINI
    dentro_lat = (latitudini >= sud) & (latitudini <= nord)
    dentro_lon = (longitudini >= ovest) & (longitudini <= est)
    return dentro_lat[:, None] & dentro_lon[None, :]


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


def _codec(campo: Campo) -> tuple[Any, Any]:
    from numcodecs import BitRound, Blosc, FixedScaleOffset

    if campo.codifica[0] == "bit":
        filtro = BitRound(keepbits=campo.codifica[1])
        return filtro, Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    _, passo, centro = campo.codifica
    filtro = FixedScaleOffset(offset=centro, scale=1.0 / passo, dtype="<f4", astype="<i2")
    return filtro, Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)


def crea_store(
    destinazione: Path, tempi: np.ndarray, attributi: dict[str, str] | None = None
) -> None:
    """Store vuoto sugli slot `tempi`; `attributi` sostituisce la descrizione dell'ERA5 globale
    (lo store delle analisi IFS a 2 gradi ha lo stesso formato)."""
    import dask.array as da

    n = len(tempi)
    forma = (n, len(LATITUDINI), len(LONGITUDINI))
    blocchi = (SLOT_PER_BLOCCO, len(LATITUDINI), len(LONGITUDINI))
    dati: dict[str, Any] = {
        campo.nome: (DIMENSIONI, da.zeros(forma, dtype=np.float32, chunks=blocchi))
        for campo in CAMPI
    }
    dati["scritto"] = (("slot",), da.zeros(n, dtype=np.uint8, chunks=SLOT_PER_BLOCCO))
    dati["riquadro_h"] = (("latitude", "longitude"), maschera_riquadro().astype(np.uint8))
    codifica: dict[str, dict[str, Any]] = {}
    for campo in CAMPI:
        filtro, compressore = _codec(campo)
        codifica[campo.nome] = {"chunks": blocchi, "filters": [filtro], "compressor": compressore}
    codifica["scritto"] = {"chunks": (SLOT_PER_BLOCCO,)}
    xr.Dataset(
        dati,
        coords={
            "valid_time": ("slot", tempi.astype("datetime64[ns]")),
            "latitude": LATITUDINI,
            "longitude": LONGITUDINI,
        },
        attrs=attributi
        or {
            "descrizione": "ERA5 globale a 2 gradi, medie conservative, slot dello store regionale",
            "fonti": "WeatherBench2 ERA5 1,5 gradi conservativo fino al 2023-01-10 18 UTC, poi "
            "CDS a 1 grado; contiene informazioni modificate del Copernicus Climate Change Service",
            "riquadro_h": "dentro il riquadro di H i campi gia' nello store regionale valgono 0",
            "creato": datetime.now(UTC).date().isoformat(),
        },
    ).to_zarr(
        destinazione,
        mode="w",
        consolidated=True,
        zarr_format=2,
        compute=False,
        encoding=codifica,
        write_empty_chunks=False,
    )
    with xr.open_zarr(destinazione, consolidated=True, chunks=None) as creato:
        if np.asarray(creato["scritto"].values).any():
            raise SystemExit("Il segno degli slot scritti risulta gia' acceso in uno store vuoto")


class Store:
    """Scritture per regione sull'asse degli slot; una serratura le mette in fila."""

    def __init__(self, destinazione: Path) -> None:
        self.destinazione = destinazione
        self.dentro = maschera_riquadro()
        self.serratura = threading.Lock()

    def scrivi(self, inizio: int, campi: dict[str, np.ndarray]) -> None:
        quanti = next(iter(campi.values())).shape[0]
        dati: dict[str, Any] = {}
        for campo in CAMPI:
            valori = campi[campo.nome]
            if valori.shape != (quanti, len(LATITUDINI), len(LONGITUDINI)):
                raise ValueError(f"{campo.nome}: forma {valori.shape} dallo slot {inizio}")
            if not np.isfinite(valori).all():
                raise ValueError(f"{campo.nome}: valori non finiti dallo slot {inizio}")
            if campo.nel_regionale:
                valori = valori.copy()
                valori[:, self.dentro] = 0.0
            dati[campo.nome] = (DIMENSIONI, valori)
        dati["scritto"] = (("slot",), np.ones(quanti, dtype=np.uint8))
        with self.serratura:
            xr.Dataset(dati).to_zarr(
                self.destinazione,
                mode="r+",
                region={"slot": slice(inizio, inizio + quanti)},
                consolidated=False,
            )

    def scritti(self) -> np.ndarray:
        with self.serratura, xr.open_zarr(self.destinazione, consolidated=True, chunks=None) as s:
            return np.asarray(s["scritto"].values).astype(bool)

    def leggi(self, inizio: int, fine: int) -> dict[str, np.ndarray]:
        with self.serratura, xr.open_zarr(self.destinazione, consolidated=True, chunks=None) as s:
            return {
                campo.nome: np.asarray(s[campo.nome].isel(slot=slice(inizio, fine)).values)
                for campo in CAMPI
            }

    def peso_gb(self) -> float:
        return sum(f.stat().st_size for f in self.destinazione.rglob("*") if f.is_file()) / 1e9


class Guardia:
    """Arresto con il file `.ferma`, disco, budget dello store e pause per P."""

    def __init__(
        self, store: Store, disco_minimo_gb: float, budget_gb: float, *, pause_p: bool = False
    ) -> None:
        self.store = store
        self.pause_p = pause_p
        self.file_ferma = store.destinazione.with_name(store.destinazione.name + ".ferma")
        self.disco_minimo_gb = disco_minimo_gb
        self.budget_gb = budget_gb
        self.motivo: str | None = None
        self.serratura = threading.Lock()

    def ferma(self, motivo: str) -> None:
        with self.serratura:
            if self.motivo is None:
                self.motivo = motivo
                stampa(f"FERMATA: {motivo}")

    def controlla(self) -> None:
        if self.motivo is None and self.file_ferma.exists():
            self.ferma(f"trovato {self.file_ferma.name}")
        libero = shutil.disk_usage(self.store.destinazione.parent).free / 1e9
        if self.motivo is None and libero < self.disco_minimo_gb:
            self.ferma(f"disco libero {libero:.1f} GB sotto {self.disco_minimo_gb} GB")
        if self.motivo is not None:
            raise Fermata(self.motivo)

    def proiezione_gb(self) -> float:
        scritti = self.store.scritti()
        proiezione = self.store.peso_gb() * scritti.size / max(int(scritti.sum()), 1)
        if proiezione > self.budget_gb:
            self.ferma(f"store proiettato a {proiezione:.1f} GB, oltre {self.budget_gb} GB")
        return proiezione

    def attendi_fuori_da_p(self) -> None:
        while True:
            self.controlla()
            if not self.pause_p:
                return
            adesso = datetime.now(UTC).strftime("%H:%M")
            if not any(inizio <= adesso < fine for inizio, fine in PAUSE_P):
                return
            time.sleep(60)


def con_tentativi(azione: Callable[[], Any], descrizione: str, guardia: Guardia) -> Any:
    for tentativo in range(1, TENTATIVI + 1):
        guardia.controlla()
        try:
            return azione()
        except Exception as errore:  # rete o server: si riprova
            if tentativo == TENTATIVI:
                raise
            stampa(
                f"{descrizione}: tentativo {tentativo} fallito ({type(errore).__name__}: "
                f"{str(errore)[:200]}), riprovo"
            )
            time.sleep(30 * tentativo)
    raise AssertionError("non raggiunto")


# --------------------------------------------------------------------------- #
# WeatherBench2
# --------------------------------------------------------------------------- #


class SorgenteWb2:
    """Blocchi della copia WeatherBench2, decodificati e ridotti ai livelli che servono."""

    def __init__(self, guardia: Guardia) -> None:
        self.guardia = guardia
        self.metadati = json.loads(self._leggi(f"{WB2}/.zmetadata"))["metadata"]
        self.variabili = sorted({campo.variabile for campo in CAMPI})
        self.livelli = {
            variabile: sorted({c.livello for c in CAMPI if c.variabile == variabile and c.livello})
            for variabile in self.variabili
        }
        for variabile in self.variabili:
            dimensioni = self.metadati[f"{variabile}/.zattrs"]["_ARRAY_DIMENSIONS"]
            attese = ["time", "level", "longitude", "latitude"]
            if not self.livelli[variabile]:
                attese.remove("level")
            if dimensioni != attese or self.metadati[f"{variabile}/.zarray"].get("filters"):
                raise SystemExit(f"{variabile}: struttura WeatherBench2 inattesa {dimensioni}")
            if self.metadati[f"{variabile}/.zarray"]["chunks"][0] != WB2_ISTANTI_PER_BLOCCO:
                raise SystemExit(f"{variabile}: blocchi WeatherBench2 non da 8 istanti")
        self.indice_livello = {
            int(livello): posizione for posizione, livello in enumerate(self._coordinata("level"))
        }
        latitudini, longitudini = self._coordinata("latitude"), self._coordinata("longitude")
        if not (np.isclose(latitudini[0], -90.0) and np.isclose(longitudini[0], 0.0)):
            raise SystemExit("Reticolo WeatherBench2 inatteso")
        self.peso_lat = pesi_latitudine(latitudini, LATITUDINI)
        self.peso_lon = pesi_longitudine(longitudini, LONGITUDINI)

    def _leggi(self, url: str) -> bytes:
        def leggi() -> bytes:
            with urlopen(Request(url, headers=INTESTAZIONE), timeout=180) as risposta:
                return risposta.read()

        return con_tentativi(leggi, url.removeprefix(WB2), self.guardia)

    def _decodifica(self, nome: str, grezzo: bytes) -> np.ndarray:
        from numcodecs import get_codec

        matrice = self.metadati[f"{nome}/.zarray"]
        valori = np.frombuffer(get_codec(matrice["compressor"]).decode(grezzo), matrice["dtype"])
        return valori.reshape(matrice["chunks"])[: matrice["shape"][0]]

    def _coordinata(self, nome: str) -> np.ndarray:
        return self._decodifica(nome, self._leggi(f"{WB2}/{nome}/0")).astype(float)

    def controlla_tempo(self, indice: int, atteso: np.datetime64) -> None:
        """Il blocco WeatherBench2 dell'istante `indice` deve cadere all'istante `atteso`."""
        from numcodecs import get_codec

        matrice = self.metadati["time/.zarray"]
        blocco, posizione = divmod(indice, matrice["chunks"][0])
        grezzo = self._leggi(f"{WB2}/time/{blocco}")
        valori = np.frombuffer(get_codec(matrice["compressor"]).decode(grezzo), matrice["dtype"])
        ore = int(valori[posizione])
        trovato = WB2_ORIGINE + np.timedelta64(ore, "h")
        if trovato != atteso.astype("datetime64[h]"):
            raise SystemExit(f"WeatherBench2: istante {indice} = {trovato}, atteso {atteso}")

    def blocco(self, variabile: str, indice: int) -> tuple[int, dict[int | None, np.ndarray]]:
        """Byte scaricati e campi `(istanti, lat, lon)` per livello (None in superficie)."""
        dimensioni = len(self.metadati[f"{variabile}/.zarray"]["shape"])
        chiave = ".".join([str(indice)] + ["0"] * (dimensioni - 1))
        grezzo = self._leggi(f"{WB2}/{variabile}/{chiave}")
        valori = self._decodifica(variabile, grezzo)
        if not self.livelli[variabile]:
            return len(grezzo), {None: valori.transpose(0, 2, 1).copy()}
        return len(grezzo), {
            livello: valori[:, self.indice_livello[livello]].transpose(0, 2, 1).copy()
            for livello in self.livelli[variabile]
        }


def fase_wb2(store: Store, tempi: np.ndarray, guardia: Guardia, blocchi: int) -> None:
    """Blocchi dello store da 0 a `blocchi` escluso, ciascuno da 8 blocchi WeatherBench2."""
    sorgente = SorgenteWb2(guardia)
    origine = int((tempi[0].astype("datetime64[h]") - WB2_ORIGINE) // np.timedelta64(6, "h"))
    if origine % WB2_ISTANTI_PER_BLOCCO:
        raise SystemExit("Gli slot non sono allineati ai blocchi di WeatherBench2")
    sorgente.controlla_tempo(origine, tempi[0])
    sorgente.controlla_tempo(
        origine + blocchi * SLOT_PER_BLOCCO - 1, tempi[blocchi * SLOT_PER_BLOCCO - 1]
    )
    per_blocco = SLOT_PER_BLOCCO // WB2_ISTANTI_PER_BLOCCO
    scritti = store.scritti()
    da_fare = [
        b
        for b in range(blocchi)
        if not scritti[b * SLOT_PER_BLOCCO : (b + 1) * SLOT_PER_BLOCCO].all()
    ]
    stampa(f"wb2: {len(da_fare)} blocchi da {SLOT_PER_BLOCCO} slot da fare su {blocchi}")
    avvio, scaricati = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=WB2_OPERAI) as esecutore:

        def invia(blocco: int) -> list[tuple[str, Future]]:
            guardia.attendi_fuori_da_p()
            primo = origine // WB2_ISTANTI_PER_BLOCCO + per_blocco * blocco
            return [
                (variabile, esecutore.submit(sorgente.blocco, variabile, primo + k))
                for variabile in sorgente.variabili
                for k in range(per_blocco)
            ]

        in_volo = {da_fare[0]: invia(da_fare[0])} if da_fare else {}
        for fatti, blocco in enumerate(da_fare, start=1):
            if fatti < len(da_fare):
                in_volo[da_fare[fatti]] = invia(da_fare[fatti])
            parti: dict[tuple[str, int | None], list[np.ndarray]] = {}
            for variabile, futuro in in_volo.pop(blocco):
                byte, livelli = futuro.result()
                scaricati += byte
                for livello, valori in livelli.items():
                    parti.setdefault((variabile, livello), []).append(valori)
            campi = {
                campo.nome: ricampiona(
                    np.concatenate(parti[(campo.variabile, campo.livello)]),
                    sorgente.peso_lat,
                    sorgente.peso_lon,
                )
                for campo in CAMPI
            }
            store.scrivi(blocco * SLOT_PER_BLOCCO, campi)
            if fatti == 1 or fatti % 20 == 0 or fatti == len(da_fare):
                durata = time.monotonic() - avvio
                ultimo = pd.Timestamp(tempi[(blocco + 1) * SLOT_PER_BLOCCO - 1])
                stampa(
                    f"wb2: {fatti}/{len(da_fare)} blocchi (fino al {ultimo:%d/%m/%Y %H}), "
                    f"{scaricati / 2**30:.1f} GiB a {scaricati / 2**20 / durata:.1f} MiB/s, "
                    f"fine fra ~{durata / fatti * (len(da_fare) - fatti) / 3600:.1f} h, store "
                    f"proiettato {guardia.proiezione_gb():.1f} GB"
                )
            guardia.controlla()
    stampa("wb2: finito")


# --------------------------------------------------------------------------- #
# CDS
# --------------------------------------------------------------------------- #


class Manifest:
    def __init__(self, percorso: Path) -> None:
        self.percorso = percorso
        self.dati: dict[str, dict[str, Any]] = (
            json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {}
        )

    def voce(self, chiave: str) -> dict[str, Any]:
        return self.dati.get(chiave, {})

    def aggiorna(self, chiave: str, **campi: Any) -> None:
        self.dati.setdefault(chiave, {}).update(campi)
        parziale = self.percorso.with_suffix(".json.part")
        parziale.write_text(json.dumps(self.dati, indent=2, sort_keys=True), encoding="utf-8")
        parziale.replace(self.percorso)


def richiesta_cds(tipo: str, anno: int, mesi: list[int]) -> tuple[str, dict[str, Any]]:
    comuni = {
        "product_type": ["reanalysis"],
        "year": [f"{anno:04d}"],
        "month": [f"{mese:02d}" for mese in mesi],
        "day": [f"{giorno:02d}" for giorno in range(1, 32)],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "data_format": "grib",
        "download_format": "unarchived",
        "grid": [1.0, 1.0],
    }
    if tipo == "pressione":
        variabili = sorted({campo.variabile for campo in CAMPI if campo.livello is not None})
        livelli = [str(livello) for livello in CDS_LIVELLI]
        return CDS_PRESSIONE, {**comuni, "variable": variabili, "pressure_level": livelli}
    variabili = sorted({campo.variabile for campo in CAMPI if campo.livello is None})
    return CDS_SUPERFICIE, {**comuni, "variable": variabili}


class SorgenteCds:
    """Richieste al CDS una alla volta, riprese dal manifest dopo una ripartenza."""

    def __init__(
        self, env_file: Path, cartella: Path, manifest: Manifest, guardia: Guardia
    ) -> None:
        from dwf.credentials import require_credentials

        require_credentials(env_file)
        import cdsapi

        # debug=False: a quel livello il client registrerebbe la chiave nei log.
        self.cliente = cdsapi.Client(
            quiet=True, debug=False, progress=False, wait_until_complete=True
        ).client
        self.cartella = cartella
        self.manifest = manifest
        self.guardia = guardia

    def scarica(self, tipo: str, anno: int, mesi: list[int]) -> Path:
        chiave = f"{anno}_{tipo}"
        destinazione = self.cartella / f"era5_globale_{chiave}.grib"
        voce = self.manifest.voce(chiave)
        if voce.get("stato") == "scaricata" and destinazione.exists():
            return destinazione
        dataset, richiesta = richiesta_cds(tipo, anno, mesi)
        for tentativo in range(1, TENTATIVI + 1):
            self.guardia.controlla()
            remoto = None
            in_corso = self.manifest.voce(chiave).get("richiesta")
            if in_corso:
                try:
                    remoto = self.cliente.get_remote(in_corso)
                    if remoto.status not in ("accepted", "running", "successful"):
                        remoto = None
                except Exception:  # scaduta o cancellata sul CDS: se ne invia un'altra
                    remoto = None
            if remoto is None:
                remoto = self.cliente.submit(dataset, richiesta)
                self.manifest.aggiorna(
                    chiave,
                    stato="inviata",
                    richiesta=remoto.request_id,
                    inviata_utc=datetime.now(UTC).isoformat(),
                )
                stampa(f"cds: {chiave} inviata ({remoto.request_id})")
            else:
                stampa(f"cds: {chiave} ripresa ({remoto.request_id}, {remoto.status})")
            avvio = time.monotonic()
            try:
                risultati = remoto.get_results()
                pronta = time.monotonic()
                self.guardia.attendi_fuori_da_p()
                parziale = destinazione.with_name(destinazione.name + ".partial")
                risultati.download(str(parziale))
                parziale.replace(destinazione)
            except Fermata:
                raise
            except Exception as errore:  # il client CDS solleva errori generici
                stampa(
                    f"cds: {chiave} tentativo {tentativo} fallito: {type(errore).__name__}: "
                    f"{str(errore)[:300]}"
                )
                self.manifest.aggiorna(chiave, stato="fallita", richiesta=None)
                time.sleep(300 * tentativo)
                continue
            byte = destinazione.stat().st_size
            self.manifest.aggiorna(
                chiave,
                stato="scaricata",
                grib=destinazione.name,
                byte=byte,
                minuti_coda=round((pronta - avvio) / 60, 1),
            )
            stampa(
                f"cds: {chiave} pronta in {(pronta - avvio) / 60:.0f} min, "
                f"{byte / 2**30:.2f} GiB scaricati"
            )
            return destinazione
        raise Fermata(f"cds: {chiave}, {TENTATIVI} tentativi falliti")


def leggi_grib(
    percorso: Path, slot_di: dict[np.datetime64, int], primo: int, campi: dict[str, np.ndarray]
) -> int:
    """Ricampiona a 2 gradi i messaggi del GRIB a 1 grado e li mette negli array per slot."""
    import eccodes

    peso_lat = pesi_latitudine(np.linspace(90.0, -90.0, 181), LATITUDINI)
    peso_lon = pesi_longitudine(np.arange(0.0, 360.0, 1.0), LONGITUDINI)
    per_grib = {(campo.grib, campo.livello): campo.nome for campo in CAMPI}
    usati = 0
    with percorso.open("rb") as file:
        while (messaggio := eccodes.codes_grib_new_from_file(file)) is not None:
            try:
                nome = eccodes.codes_get(messaggio, "shortName")
                tipo_livello = eccodes.codes_get(messaggio, "typeOfLevel")
                livello = (
                    eccodes.codes_get(messaggio, "level")
                    if tipo_livello == "isobaricInhPa"
                    else None
                )
                campo = per_grib.get((nome, livello))
                if campo is None:
                    continue
                if (
                    eccodes.codes_get(messaggio, "Ni") != 360
                    or eccodes.codes_get(messaggio, "Nj") != 181
                    or eccodes.codes_get(messaggio, "latitudeOfFirstGridPointInDegrees") != 90
                    or eccodes.codes_get(messaggio, "longitudeOfFirstGridPointInDegrees") != 0
                ):
                    raise SystemExit(f"{percorso.name}: reticolo inatteso per {nome} {livello}")
                data = str(eccodes.codes_get(messaggio, "validityDate"))
                ora = int(eccodes.codes_get(messaggio, "validityTime")) // 100
                istante = np.datetime64(f"{data[:4]}-{data[4:6]}-{data[6:]}T{ora:02d}", "h")
                slot = slot_di.get(istante)
                if slot is None or slot < primo or slot - primo >= campi[campo].shape[0]:
                    continue
                valori = eccodes.codes_get_values(messaggio).reshape(181, 360)
                campi[campo][slot - primo] = ricampiona(valori[None], peso_lat, peso_lon)[0]
                usati += 1
            finally:
                eccodes.codes_release(messaggio)
    return usati


def fase_cds(
    store: Store,
    tempi: np.ndarray,
    guardia: Guardia,
    primo_blocco: int,
    env_file: Path,
    cartella: Path,
) -> None:
    """Dal blocco `primo_blocco` alla fine dello store, un anno alla volta."""
    manifest = Manifest(store.destinazione.with_name(store.destinazione.name + "_cds.json"))
    scritti = store.scritti()
    inizio = primo_blocco * SLOT_PER_BLOCCO
    mancanti = np.flatnonzero(~scritti[inizio:]) + inizio
    if not mancanti.size:
        stampa("cds: niente da fare")
        return
    sorgente = SorgenteCds(env_file, cartella, manifest, guardia)
    slot_di = {np.datetime64(t, "h"): indice for indice, t in enumerate(tempi)}
    anni = pd.DatetimeIndex(tempi).year.to_numpy()
    for anno in range(int(anni[mancanti[0]]), int(anni[-1]) + 1):
        nel_anno = np.flatnonzero((anni == anno) & ~store.scritti())
        nel_anno = nel_anno[nel_anno >= inizio]
        if not nel_anno.size:
            continue
        primo, ultimo = int(nel_anno[0]), int(nel_anno[-1]) + 1
        mesi = sorted(set(pd.DatetimeIndex(tempi[primo:ultimo]).month.tolist()))
        stampa(f"cds: anno {anno}, slot {primo}-{ultimo - 1}, mesi {mesi}")
        griglie = [sorgente.scarica(tipo, anno, mesi) for tipo in ("pressione", "superficie")]
        campi = {
            campo.nome: np.full(
                (ultimo - primo, len(LATITUDINI), len(LONGITUDINI)), np.nan, dtype=np.float32
            )
            for campo in CAMPI
        }
        usati = sum(leggi_grib(grib, slot_di, primo, campi) for grib in griglie)
        if primo == inizio:
            salva_sovrapposizione(store, slot_di, griglie, inizio)
        store.scrivi(primo, campi)
        manifest.aggiorna(f"{anno}_pressione", stato="ingerita")
        manifest.aggiorna(f"{anno}_superficie", stato="ingerita")
        for grib in griglie:
            grib.unlink(missing_ok=True)
        stampa(
            f"cds: anno {anno} scritto ({usati} campi usati), store proiettato "
            f"{guardia.proiezione_gb():.1f} GB"
        )
    stampa("cds: finito")


SOVRAPPOSIZIONE = 40


def _file_sovrapposizione(store: Store) -> Path:
    return store.destinazione.with_name(store.destinazione.name + "_cds_sovrapposizione.npz")


def salva_sovrapposizione(
    store: Store, slot_di: dict[np.datetime64, int], griglie: list[Path], primo_cds: int
) -> None:
    """Gli ultimi 10 giorni di WeatherBench2 (1-10/01/2023) visti dal CDS, per il confronto."""
    campi = {
        campo.nome: np.full(
            (SOVRAPPOSIZIONE, len(LATITUDINI), len(LONGITUDINI)), np.nan, np.float32
        )
        for campo in CAMPI
    }
    for grib in griglie:
        leggi_grib(grib, slot_di, primo_cds - SOVRAPPOSIZIONE, campi)
    np.savez_compressed(_file_sovrapposizione(store), primo=primo_cds - SOVRAPPOSIZIONE, **campi)


def confronta_sovrapposizione(store: Store) -> None:
    """Scarto fra CDS e WeatherBench2 sui 10 giorni che hanno entrambe, fuori dal riquadro."""
    percorso = _file_sovrapposizione(store)
    if not percorso.exists():
        return
    with np.load(percorso) as cds:
        primo = int(cds["primo"])
        if not store.scritti()[primo : primo + SOVRAPPOSIZIONE].all():
            return
        wb2 = store.leggi(primo, primo + SOVRAPPOSIZIONE)
        fuori = ~maschera_riquadro()
        for campo in CAMPI:
            differenza = cds[campo.nome][:, fuori] - wb2[campo.nome][:, fuori]
            stampa(
                f"cds - wb2, 1-10/01/2023, {campo.nome}: media {np.nanmean(differenza):+.3g}, "
                f"scarto quadratico {np.sqrt(np.nanmean(differenza**2)):.3g}, deviazione del "
                f"campo {wb2[campo.nome][:, fuori].std():.3g}"
            )


# --------------------------------------------------------------------------- #
# Avvio
# --------------------------------------------------------------------------- #


def store_dell_asse(quota: Path = STORE_REGIONALE, base: Path = STORE_REGIONALE_BASE) -> Path:
    """Lo store regionale da cui leggere l'asse degli slot: quello in quota, o la sua base."""
    if quota.exists():
        return quota
    if base.exists():
        return base
    raise SystemExit(f"Ne' {quota.name} ne' {base.name}: manca l'asse degli slot regionali")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--budget-gb", type=float, default=11.0)
    parser.add_argument("--disco-minimo-gb", type=float, default=5.0)
    parser.add_argument("--solo", choices=("wb2", "cds"))
    parser.add_argument(
        "--pause-p", action="store_true", help="lascia la rete alle giornate di P negli orari fissi"
    )
    args = parser.parse_args()

    blocco_file = DESTINAZIONE.with_name(DESTINAZIONE.name + ".blocco")
    if blocco_file.exists():
        pid = int(blocco_file.read_text().split()[0])
        try:
            import psutil

            vivo = psutil.pid_exists(pid)
        except ImportError:
            vivo = True
        if vivo:
            raise SystemExit(f"gia' in corso (PID {pid}, {blocco_file.name})")
    blocco_file.write_text(f"{os.getpid()}\n")
    try:
        with xr.open_zarr(store_dell_asse(), consolidated=True, chunks=None) as regionale:
            tempi = np.asarray(regionale.valid_time.values).astype("datetime64[h]")
        if not DESTINAZIONE.exists():
            crea_store(DESTINAZIONE, tempi)
            stampa(f"creato {DESTINAZIONE} con {len(tempi)} slot")
        store = Store(DESTINAZIONE)
        guardia = Guardia(store, args.disco_minimo_gb, args.budget_gb, pause_p=args.pause_p)
        fine_wb2 = np.datetime64("2023-01-10T18", "h")
        blocchi_wb2 = int((tempi <= fine_wb2).sum()) // SLOT_PER_BLOCCO
        cartella = DATI / "era5_globale_grib"
        cartella.mkdir(exist_ok=True)
        lavori = {
            "wb2": lambda: fase_wb2(store, tempi, guardia, blocchi_wb2),
            "cds": lambda: fase_cds(store, tempi, guardia, blocchi_wb2, args.env_file, cartella),
        }
        esiti: dict[str, str] = {}

        def esegui(nome: str) -> None:
            try:
                lavori[nome]()
                esiti[nome] = "finito"
            except Fermata as fermata:
                esiti[nome] = f"fermato: {fermata}"
            except BaseException as errore:
                esiti[nome] = f"errore: {type(errore).__name__}: {errore}"
                stampa(f"{nome}: {esiti[nome]}")

        fili = [
            threading.Thread(target=esegui, args=(nome,), name=nome)
            for nome in lavori
            if args.solo in (None, nome)
        ]
        for filo in fili:
            filo.start()
        for filo in fili:
            filo.join()
        confronta_sovrapposizione(store)
        scritti = store.scritti()
        stampa(
            f"esiti {esiti}; slot scritti {int(scritti.sum())}/{scritti.size}, "
            f"store {store.peso_gb():.2f} GB"
        )
        if scritti.all():
            import zarr

            zarr.consolidate_metadata(str(DESTINAZIONE))
            stampa("store completo")
        return 0 if all(esito == "finito" for esito in esiti.values()) else 1
    finally:
        blocco_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
