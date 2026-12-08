"""Precipitazione osservata NASA IMERG Late V07 (GES DISC) accumulata a 6 ore sul reticolo di H.

Ogni mezz'ora IMERG (0,1 gradi, mm/h) si scarica gia' ritagliata sul dominio tramite OPeNDAP
in netCDF-4 compresso, si legge in memoria e si media sulle celle di H pesando la
sovrapposizione delle aree. Lo slot t somma le 12 mezz'ore in (t-6h, t], come `tp` ERA5 nello
store a 6 ore (allineamento "precedente"). Le credenziali Earthdata vanno solo al server di
login NASA; i redirect verso altri host vengono rifiutati.

Uso:
    cliente = ClienteEarthdata(username, password)
    granuli = elenca_mezzore(datetime(2019, 1, 1), datetime(2019, 1, 2))
    ritaglio = Ritaglio.per_griglia(latitudini, longitudini)
    campi = [leggi_mezzora(cliente.scarica(url_mezzora(granuli[t], ritaglio)), ritaglio)[1] ...]
    tp_m = accumulo_6h([ritaglio.aggrega(campo) for campo in campi])
"""

from __future__ import annotations

import io
import math
import re
import time
import urllib.parse
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import h5py
import numpy as np
import requests

COLLEZIONE = "C2723754845-GES_DISC"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
OPENDAP = "https://opendap.earthdata.nasa.gov/collections/{collezione}/granules/{granulo}.dap.nc4"
HOST_LOGIN = "urs.earthdata.nasa.gov"
HOST_DATI = "opendap.earthdata.nasa.gov"
PASSO_GRADI = 0.1
MEZZORE_PER_SLOT = 12
ORE_PER_SLOT = 6
FRAZIONE_VALIDA_MIN = 0.5
TIMEOUT_S = 180
_NOME = re.compile(
    r"^GPM_3IMERGHHL\.07:3B-HHR-L\.MS\.MRG\.3IMERG\.(\d{8})-S(\d{6})-E\d{6}\.\d{4}\.V07([A-Z])\.HDF5$"
)
_ATTESE_RIPROVA_S = (5, 20, 60, 180)
_EPOCA_GPS = datetime(1980, 1, 6, tzinfo=UTC)


class ImergError(RuntimeError):
    """Granulo assente, non leggibile o incoerente con il reticolo atteso."""


def mezzore_dello_slot(slot: datetime) -> list[datetime]:
    """Inizi delle 12 mezz'ore in (slot-6h, slot]."""
    inizio = slot - timedelta(hours=ORE_PER_SLOT)
    return [inizio + timedelta(minutes=30 * passo) for passo in range(MEZZORE_PER_SLOT)]


def elenca_mezzore(inizio: datetime, fine: datetime) -> dict[datetime, str]:
    """GranuleUR per inizio di mezz'ora in [inizio, fine); a pari istante, revisione piu' alta."""
    scelti: dict[datetime, tuple[str, str]] = {}
    intestazioni: dict[str, str] = {}
    intervallo = f"{inizio:%Y-%m-%dT%H:%M:%SZ},{fine - timedelta(seconds=1):%Y-%m-%dT%H:%M:%SZ}"
    while True:
        risposta = requests.get(
            CMR,
            params={
                "collection_concept_id": COLLEZIONE,
                "temporal": intervallo,
                "page_size": 2000,
                "sort_key": "start_date",
            },
            headers=intestazioni,
            timeout=TIMEOUT_S,
        )
        risposta.raise_for_status()
        voci = risposta.json().get("items", [])
        for voce in voci:
            nome = voce["umm"]["GranuleUR"]
            corrispondenza = _NOME.match(nome)
            if corrispondenza is None:
                continue
            giorno, ora, revisione = corrispondenza.groups()
            istante = datetime.strptime(giorno + ora, "%Y%m%d%H%M%S")
            if not inizio <= istante < fine:
                continue
            if istante not in scelti or revisione > scelti[istante][0]:
                scelti[istante] = (revisione, nome)
        cursore = risposta.headers.get("CMR-Search-After")
        if not voci or not cursore:
            break
        intestazioni = {"CMR-Search-After": cursore}
    return {istante: nome for istante, (_, nome) in sorted(scelti.items())}


def _pesi_sovrapposizione(
    bordi_sorgente: np.ndarray, centri: np.ndarray, mezzo_passo: float
) -> np.ndarray:
    """Matrice (destinazione, sorgente) con la frazione di ogni cella di destinazione coperta."""
    basso, alto = bordi_sorgente[:-1][np.newaxis, :], bordi_sorgente[1:][np.newaxis, :]
    giu, su = (centri - mezzo_passo)[:, np.newaxis], (centri + mezzo_passo)[:, np.newaxis]
    return np.clip(np.minimum(alto, su) - np.maximum(basso, giu), 0.0, None) / (2 * mezzo_passo)


@dataclass(frozen=True)
class Ritaglio:
    """Indici IMERG che coprono il reticolo di H e pesi per la media conservativa."""

    lon_inizio: int
    lon_fine: int
    lat_inizio: int
    lat_fine: int
    pesi_lat: np.ndarray
    pesi_lon: np.ndarray

    @classmethod
    def per_griglia(cls, latitudini: np.ndarray, longitudini: np.ndarray) -> Ritaglio:
        latitudini = np.asarray(latitudini, dtype=np.float64)
        longitudini = np.asarray(longitudini, dtype=np.float64)
        mezzo_lat = abs(float(latitudini[1] - latitudini[0])) / 2
        mezzo_lon = abs(float(longitudini[1] - longitudini[0])) / 2

        def indici(minimo: float, massimo: float, origine: float) -> tuple[int, int]:
            primo = math.floor(round((minimo - origine) / PASSO_GRADI, 6))
            ultimo = math.ceil(round((massimo - origine) / PASSO_GRADI, 6)) - 1
            return primo, ultimo

        lon_inizio, lon_fine = indici(
            longitudini.min() - mezzo_lon, longitudini.max() + mezzo_lon, -180.0
        )
        lat_inizio, lat_fine = indici(
            latitudini.min() - mezzo_lat, latitudini.max() + mezzo_lat, -90.0
        )
        if lon_inizio < 0 or lon_fine >= 3600 or lat_inizio < 0 or lat_fine >= 1800:
            raise ImergError("Il reticolo esce dalla griglia globale IMERG")
        bordi_lon = -180.0 + PASSO_GRADI * np.arange(lon_inizio, lon_fine + 2)
        bordi_lat = -90.0 + PASSO_GRADI * np.arange(lat_inizio, lat_fine + 2)
        return cls(
            lon_inizio,
            lon_fine,
            lat_inizio,
            lat_fine,
            _pesi_sovrapposizione(bordi_lat, latitudini, mezzo_lat),
            _pesi_sovrapposizione(bordi_lon, longitudini, mezzo_lon),
        )

    @property
    def vincolo(self) -> str:
        lon = f"[{self.lon_inizio}:1:{self.lon_fine}]"
        lat = f"[{self.lat_inizio}:1:{self.lat_fine}]"
        return f"/Grid/precipitation[0:1:0]{lon}{lat};/Grid/lon{lon};/Grid/lat{lat};/Grid/time"

    def aggrega(self, campo: np.ndarray) -> np.ndarray:
        """Media pesata (lon, lat) IMERG -> (lat, lon) H; NaN se meno di meta' cella e' valida."""
        attesa = (self.pesi_lon.shape[1], self.pesi_lat.shape[1])
        if campo.shape != attesa:
            raise ImergError(f"Campo {campo.shape}, atteso {attesa}")
        validi = np.isfinite(campo)
        somma = self.pesi_lon @ np.where(validi, campo, 0.0) @ self.pesi_lat.T
        copertura = self.pesi_lon @ validi.astype(np.float64) @ self.pesi_lat.T
        with np.errstate(invalid="ignore", divide="ignore"):
            media = np.where(copertura >= FRAZIONE_VALIDA_MIN, somma / copertura, np.nan)
        return media.T


def url_mezzora(granulo: str, ritaglio: Ritaglio) -> str:
    base = OPENDAP.format(collezione=COLLEZIONE, granulo=urllib.parse.quote(granulo, safe=".-_"))
    return base + "?" + urllib.parse.urlencode({"dap4.ce": ritaglio.vincolo})


def leggi_mezzora(contenuto: bytes, ritaglio: Ritaglio) -> tuple[datetime, np.ndarray]:
    """Inizio della mezz'ora e campo (lon, lat) in mm/h con NaN dove manca il dato."""
    with h5py.File(io.BytesIO(contenuto), "r") as file:
        dati = file["Grid/precipitation"]
        if dati.attrs.get("DimensionNames", b"") != b"time,lon,lat":
            raise ImergError(f"Dimensioni inattese: {dati.attrs.get('DimensionNames')!r}")
        if dati.attrs.get("units", b"") != b"mm/hr":
            raise ImergError(f"Unita' inattesa: {dati.attrs.get('units')!r}")
        campo = np.asarray(dati[0], dtype=np.float64)
        riempimento = float(np.asarray(dati.attrs["_FillValue"]).ravel()[0])
        longitudini = np.asarray(file["Grid/lon"][...], dtype=np.float64)
        latitudini = np.asarray(file["Grid/lat"][...], dtype=np.float64)
        secondi = int(np.asarray(file["Grid/time"][...]).ravel()[0])
    attese_lon = -180.0 + PASSO_GRADI * (
        np.arange(ritaglio.lon_inizio, ritaglio.lon_fine + 1) + 0.5
    )
    attese_lat = -90.0 + PASSO_GRADI * (np.arange(ritaglio.lat_inizio, ritaglio.lat_fine + 1) + 0.5)
    if longitudini.shape != attese_lon.shape or not np.allclose(longitudini, attese_lon, atol=1e-3):
        raise ImergError("Longitudini del ritaglio diverse da quelle richieste")
    if latitudini.shape != attese_lat.shape or not np.allclose(latitudini, attese_lat, atol=1e-3):
        raise ImergError("Latitudini del ritaglio diverse da quelle richieste")
    campo[(campo == riempimento) | (campo < 0)] = np.nan
    # Secondi dall'epoca GPS: l'arrotondamento al minuto assorbe i secondi intercalari.
    istante = (_EPOCA_GPS + timedelta(seconds=round(secondi / 60) * 60)).replace(tzinfo=None)
    return istante, campo


def accumulo_6h(medie_mm_h: list[np.ndarray]) -> np.ndarray:
    """Somma di 12 mezz'ore (mm/h) in metri, come `tp` ERA5; NaN se manca una mezz'ora."""
    if len(medie_mm_h) != MEZZORE_PER_SLOT:
        raise ImergError(f"Servono {MEZZORE_PER_SLOT} mezz'ore, ricevute {len(medie_mm_h)}")
    return (np.sum(np.stack(medie_mm_h), axis=0) * 0.5 / 1000.0).astype(np.float32)


class ClienteEarthdata:
    """Scarica da OPeNDAP NASA seguendo a mano i redirect; credenziali solo al login NASA."""

    def __init__(self, username: str, password: str) -> None:
        self._credenziali = (username, password)
        self._sessione = requests.Session()

    def scarica(self, url: str) -> bytes:
        errore: Exception = ImergError("nessun tentativo")
        for attesa in (*_ATTESE_RIPROVA_S, None):
            try:
                risposta = self._segui(url)
                if risposta.status_code not in (429, 500, 502, 503, 504):
                    risposta.raise_for_status()
                    return risposta.content
                errore = ImergError(f"HTTP {risposta.status_code}")
            except (requests.ConnectionError, requests.Timeout) as eccezione:
                errore = eccezione
            if attesa is None:
                break
            time.sleep(attesa)
        raise ImergError(f"Download fallito dopo i tentativi: {errore}")

    def _segui(self, url: str) -> requests.Response:
        for _ in range(8):
            host = urllib.parse.urlsplit(url).hostname
            if urllib.parse.urlsplit(url).scheme != "https" or host not in (HOST_DATI, HOST_LOGIN):
                raise ImergError(f"Redirect verso un host non ammesso: {host}")
            risposta = self._sessione.get(
                url,
                auth=self._credenziali if host == HOST_LOGIN else None,
                timeout=TIMEOUT_S,
                allow_redirects=False,
            )
            if risposta.status_code not in (301, 302, 303, 307, 308):
                if risposta.status_code == 401:
                    raise ImergError("Credenziali Earthdata rifiutate (401)")
                return risposta
            url = urllib.parse.urljoin(url, risposta.headers["Location"])
        raise ImergError("Troppi redirect")


__all__ = [
    "ClienteEarthdata",
    "ImergError",
    "Ritaglio",
    "accumulo_6h",
    "elenca_mezzore",
    "leggi_mezzora",
    "mezzore_dello_slot",
    "url_mezzora",
]
