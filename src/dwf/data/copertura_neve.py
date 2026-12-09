"""Copertura nevosa osservata da satellite (CLMS SCE 500 m, Europa, MODIS) sul reticolo di H.

Il prodotto giornaliero Copernicus Land Snow Cover Extent arriva da CDSE come GeoTIFF
cloud-optimized in EPSG:4326 a 0,005 gradi: 100-200 = frazione di neve 0-100 % per pixel,
255 = nessun dato (nubi, mare, fuori area). Ogni cella di H riceve la frazione media sui
pixel validi e la percentuale di pixel validi. Il prodotto del giorno D esce verso le 20 UTC,
quindi e' utilizzabile solo dagli slot del giorno D+1.

Uso:
    cliente = ClienteCdse(username, password)
    prodotti = elenca_prodotti(date(2026, 1, 1), date(2026, 1, 31))
    tif = estrai_tif(cliente.scarica(prodotti[date(2026, 1, 15)].url))
    frazione, validi = aggrega_su_griglia(*leggi_geotiff(tif), latitudini, longitudini)
"""

from __future__ import annotations

import io
import re
import time
import urllib.parse
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import requests
from PIL import Image

from dwf.data.dem import CATALOGO, DOWNLOAD, TIMEOUT_S, host_cdse, token_di_accesso

NESSUN_DATO = 255
VALORE_MIN, VALORE_MAX = 100, 200
LINEA = "CEURO_MODIS"
_NOME = re.compile(r"^c_gls_SCE500_(\d{8})0000_CEURO_MODIS_V(\d+)\.(\d+)\.(\d+)_cog$")
_DURATA_TOKEN_S = 480
_ATTESE_RIPROVA_S = (5, 20, 60)


class CoperturaNeveError(RuntimeError):
    """Prodotto assente, non leggibile o non allineabile al reticolo."""


@dataclass(frozen=True, slots=True)
class Prodotto:
    giorno: date
    identificativo: str
    nome: str
    byte: int

    @property
    def url(self) -> str:
        return DOWNLOAD.format(id=self.identificativo)


def elenca_prodotti(inizio: date, fine: date) -> dict[date, Prodotto]:
    """Prodotti COG della linea MODIS per giorno; a pari giorno vince la versione maggiore."""
    filtro = (
        f"contains(Name,'SCE500_') and contains(Name,'{LINEA}') and endswith(Name,'_cog') "
        f"and ContentDate/Start ge {inizio.isoformat()}T00:00:00.000Z "
        f"and ContentDate/Start lt {(fine + timedelta(days=1)).isoformat()}T00:00:00.000Z"
    )
    scelti: dict[date, tuple[tuple[int, ...], Prodotto]] = {}
    salto = 0
    while True:
        risposta = requests.get(
            CATALOGO,
            params={
                "$filter": filtro,
                "$orderby": "ContentDate/Start asc",
                "$top": "1000",
                "$skip": str(salto),
                "$select": "Id,Name,ContentLength",
            },
            timeout=TIMEOUT_S,
        )
        risposta.raise_for_status()
        pagina = risposta.json().get("value", [])
        for voce in pagina:
            corrispondenza = _NOME.match(voce["Name"])
            if corrispondenza is None:
                continue
            giorno = datetime.strptime(corrispondenza.group(1), "%Y%m%d").date()
            versione = tuple(int(parte) for parte in corrispondenza.groups()[1:])
            prodotto = Prodotto(
                giorno, voce["Id"], voce["Name"], int(voce.get("ContentLength") or 0)
            )
            if giorno not in scelti or versione > scelti[giorno][0]:
                scelti[giorno] = (versione, prodotto)
        if len(pagina) < 1000:
            break
        salto += len(pagina)
    return {giorno: prodotto for giorno, (_, prodotto) in sorted(scelti.items())}


class ClienteCdse:
    """Scarica prodotti CDSE in memoria; rinnova il token e riprova su errori transitori."""

    def __init__(self, username: str, password: str) -> None:
        self._username, self._password = username, password
        self._sessione = requests.Session()
        self._scadenza = 0.0

    def _autentica(self) -> None:
        token = token_di_accesso(self._username, self._password)
        self._sessione.headers["Authorization"] = f"Bearer {token}"
        self._scadenza = time.monotonic() + _DURATA_TOKEN_S

    def scarica(self, url: str) -> bytes:
        for attesa in (*_ATTESE_RIPROVA_S, None):
            try:
                if time.monotonic() >= self._scadenza:
                    self._autentica()
                risposta = self._segui(url)
                if risposta.status_code == 401:
                    self._scadenza = 0.0
                elif risposta.status_code not in (429, 500, 502, 503, 504):
                    risposta.raise_for_status()
                    return risposta.content
                errore: Exception = CoperturaNeveError(f"HTTP {risposta.status_code}")
            except (requests.ConnectionError, requests.Timeout) as eccezione:
                errore = eccezione
            if attesa is None:
                raise CoperturaNeveError(f"Download fallito dopo i tentativi: {errore}")
            time.sleep(attesa)
        raise AssertionError("irraggiungibile")

    def _segui(self, url: str) -> requests.Response:
        # Il server ridirige: si segue a mano per non inviare il token fuori da CDSE.
        if not host_cdse(url):
            raise CoperturaNeveError(
                f"Host non CDSE: {urllib.parse.urlsplit(url).hostname}"
            )
        for _ in range(5):
            risposta = self._sessione.get(url, timeout=TIMEOUT_S, allow_redirects=False)
            if risposta.status_code not in (301, 302, 303, 307, 308):
                return risposta
            url = urllib.parse.urljoin(url, risposta.headers["Location"])
            if not host_cdse(url):
                raise CoperturaNeveError(
                    f"Redirect verso un host non CDSE: {urllib.parse.urlsplit(url).hostname}"
                )
        raise CoperturaNeveError("Troppi redirect")


def estrai_tif(pacchetto: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(pacchetto)) as archivio:
        candidati = [
            nome for nome in archivio.namelist() if nome.lower().endswith((".tif", ".tiff"))
        ]
        if len(candidati) != 1:
            raise CoperturaNeveError(f"Atteso un solo GeoTIFF nel pacchetto, trovati {candidati}")
        return archivio.read(candidati[0])


@dataclass(frozen=True, slots=True)
class GrigliaSorgente:
    """Angolo nord-ovest del primo pixel e passo in gradi (pixel come area)."""

    lon_ovest: float
    lat_nord: float
    passo: float


def _chiave_geo(chiavi: tuple[int, ...], codice: int) -> int | None:
    for posizione in range(4, len(chiavi) - 3, 4):
        if chiavi[posizione] == codice and chiavi[posizione + 1] == 0:
            return chiavi[posizione + 3]
    return None


def leggi_geotiff(contenuto: bytes) -> tuple[np.ndarray, GrigliaSorgente]:
    """Valori uint8 a piena risoluzione e georeferenziazione; solo EPSG:4326 con pixel come area."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(contenuto)) as immagine:
        etichette = immagine.tag_v2
        scala, aggancio = etichette.get(33550), etichette.get(33922)
        chiavi = tuple(etichette.get(34735) or ())
        valori = np.asarray(immagine)
    if scala is None or aggancio is None or len(aggancio) < 6:
        raise CoperturaNeveError("GeoTIFF senza scala o punto di aggancio")
    if _chiave_geo(chiavi, 2048) != 4326 or _chiave_geo(chiavi, 1025) != 1:
        raise CoperturaNeveError("Attesi EPSG:4326 e pixel come area")
    if aggancio[0] != 0 or aggancio[1] != 0 or abs(scala[0] - scala[1]) > 1e-9:
        raise CoperturaNeveError(f"Georeferenziazione non supportata: {scala}, {aggancio}")
    if valori.ndim != 2 or valori.min() < 0 or valori.max() > NESSUN_DATO:
        raise CoperturaNeveError(f"Raster inatteso: forma {valori.shape}")
    return valori.astype(np.uint8), GrigliaSorgente(
        float(aggancio[3]), float(aggancio[4]), float(scala[0])
    )


def _intero(valore: float, descrizione: str) -> int:
    arrotondato = round(valore)
    if abs(valore - arrotondato) > 1e-6:
        raise CoperturaNeveError(f"{descrizione} non allineato ai pixel: {valore}")
    return int(arrotondato)


def aggrega_su_griglia(
    valori: np.ndarray, sorgente: GrigliaSorgente, latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Frazione di neve (0-100, 255 senza dati) e pixel validi (0-100 %) per cella di H.

    Le celle sono centrate sui nodi del reticolo (latitudini decrescenti) e larghe un passo.
    """
    passo_h = float(longitudini[1] - longitudini[0])
    if abs(float(latitudini[0] - latitudini[1]) - passo_h) > 1e-9:
        raise CoperturaNeveError("Il reticolo di destinazione deve avere passo uguale in lat e lon")
    fattore = _intero(passo_h / sorgente.passo, "Rapporto fra i passi")
    colonna_zero = _intero(
        (longitudini[0] - passo_h / 2 - sorgente.lon_ovest) / sorgente.passo, "Bordo ovest"
    )
    riga_zero = _intero(
        (sorgente.lat_nord - latitudini[0] - passo_h / 2) / sorgente.passo, "Bordo nord"
    )
    altezza, larghezza = valori.shape

    def intervallo(origine: int, celle: int, estensione: int) -> tuple[int, int]:
        indici = np.arange(celle)
        dentro = indici[
            (origine + (indici + 1) * fattore > 0) & (origine + indici * fattore < estensione)
        ]
        return (int(indici[0]), 0) if dentro.size == 0 else (int(dentro[0]), int(dentro[-1]) + 1)

    prima_riga, fine_riga = intervallo(riga_zero, len(latitudini), altezza)
    prima_colonna, fine_colonna = intervallo(colonna_zero, len(longitudini), larghezza)
    frazione = np.full((len(latitudini), len(longitudini)), NESSUN_DATO, dtype=np.uint8)
    validi = np.zeros_like(frazione)
    righe, colonne = fine_riga - prima_riga, fine_colonna - prima_colonna
    if righe <= 0 or colonne <= 0:
        return frazione, validi

    tela = np.full((righe * fattore, colonne * fattore), NESSUN_DATO, dtype=np.uint8)
    inizio_r, inizio_c = riga_zero + prima_riga * fattore, colonna_zero + prima_colonna * fattore
    sorgente_r = slice(max(inizio_r, 0), min(inizio_r + tela.shape[0], altezza))
    sorgente_c = slice(max(inizio_c, 0), min(inizio_c + tela.shape[1], larghezza))
    tela[
        sorgente_r.start - inizio_r : sorgente_r.stop - inizio_r,
        sorgente_c.start - inizio_c : sorgente_c.stop - inizio_c,
    ] = valori[sorgente_r, sorgente_c]

    blocchi = tela.reshape(righe, fattore, colonne, fattore)
    valido = (blocchi >= VALORE_MIN) & (blocchi <= VALORE_MAX)
    conteggio = valido.sum(axis=(1, 3), dtype=np.int32)
    somma = np.where(valido, blocchi.astype(np.int32) - VALORE_MIN, 0).sum(axis=(1, 3))
    media = np.divide(somma, conteggio, out=np.zeros(conteggio.shape), where=conteggio > 0)
    blocco_frazione = np.where(conteggio > 0, np.rint(media), NESSUN_DATO).astype(np.uint8)
    frazione[prima_riga:fine_riga, prima_colonna:fine_colonna] = blocco_frazione
    validi[prima_riga:fine_riga, prima_colonna:fine_colonna] = np.rint(
        100.0 * conteggio / fattore**2
    ).astype(np.uint8)
    return frazione, validi


__all__ = [
    "NESSUN_DATO",
    "ClienteCdse",
    "CoperturaNeveError",
    "GrigliaSorgente",
    "Prodotto",
    "aggrega_su_griglia",
    "elenca_prodotti",
    "estrai_tif",
    "leggi_geotiff",
]
