"""Copertura nevosa giornaliera da satellite (MODIS Terra MOD10C1, VIIRS VNP10C1) sul reticolo di H.

I prodotti CMG sono globali a 0,05 gradi (3600 x 7200, angolo nord-ovest a 90 N, 180 W).
Ogni cella di H (0,25 gradi) raccoglie 6 x 6 pixel CMG, quelli di bordo a peso 0,5 perche'
il confine della cella cade a meta' pixel. Per cella si tengono due frazioni in [0, 1]:

- `neve`: media dei codici 0-100 dei pixel di terra, NaN se nessuno; la terra sotto nuvola vale
  0 (controllo del 26/10: neve > sereno in meno dell'1% delle celle), quindi la neve della
  terra serena e' `neve / sereno`;
- `sereno`: quota di cella vista senza nuvole (`Clear_Index`), 0 sull'acqua e di notte.

Uso:
    cliente = ClienteNsidc(username, password)
    granuli = elenca_granuli("VNP10C1", date(2026, 10, 1), date(2026, 10, 24))
    neve, sereno = leggi_cmg(cliente.scarica(granuli[date(2026, 10, 24)]), "VNP10C1")
    neve_h, sereno_h = aggrega_su_h(neve, sereno, latitudini_h, longitudini_h)
"""

from __future__ import annotations

import io
import os
import tempfile
import time
import urllib.parse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import requests
import urllib3

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
# VJ110C1 (VIIRS NOAA-20) e VJ210C1 (NOAA-21) solo per il catalogo del lavoro giornaliero.
VERSIONI = {"MOD10C1": "61", "VNP10C1": "2", "VJ110C1": "2", "VJ210C1": "2"}
CAMPI_VIIRS = "HDFEOS/GRIDS/VIIRS_Daily_SnowCover_CMG/Data Fields"
PASSO_CMG = 0.05
HOST_DATI = "data.nsidc.earthdatacloud.nasa.gov"
HOST_LOGIN = "urs.earthdata.nasa.gov"
# Dopo il login NSIDC risponde con un URL firmato su CloudFront o S3: solo questi host.
SUFFISSI_FIRMATI = (".cloudfront.net", ".s3.us-west-2.amazonaws.com")
_ATTESE_RIPROVA_S = (10, 30, 90)
TIMEOUT_S = 180
# Un granulo pesa 5-7 MB: una connessione che arriva a goccia (25/10: 20 min senza un giorno
# finito) si chiude e si rifa' da capo.
DURATA_MAX_S = 300


class NeveSatelliteError(RuntimeError):
    """Granulo assente, illeggibile o scaricato da un host non ammesso."""


def elenca_granuli(prodotto: str, inizio: date, fine: date) -> dict[date, str]:
    """URL del granulo di ogni giorno in [inizio, fine] dal catalogo CMR (pubblico)."""
    if prodotto not in VERSIONI:
        raise NeveSatelliteError(f"Prodotto non gestito: {prodotto}")
    granuli: dict[date, str] = {}
    pagina = 1
    while True:
        risposta = requests.get(
            CMR,
            params={
                "short_name": prodotto,
                "version": VERSIONI[prodotto],
                "temporal": f"{inizio.isoformat()}T00:00:00Z,{fine.isoformat()}T23:59:59Z",
                "page_size": 2000,
                "page_num": pagina,
                "sort_key": "start_date",
            },
            timeout=TIMEOUT_S,
        )
        risposta.raise_for_status()
        voci = risposta.json().get("feed", {}).get("entry", [])
        for voce in voci:
            giorno = datetime.fromisoformat(voce["time_start"].replace("Z", "+00:00")).date()
            dati = [
                collegamento["href"]
                for collegamento in voce.get("links", [])
                if collegamento.get("href", "").startswith(f"https://{HOST_DATI}/")
                and collegamento["href"].endswith((".h5", ".hdf"))
            ]
            if dati and inizio <= giorno <= fine:
                # A parita' di giorno vince l'ultima produzione (riprocessamenti).
                granuli[giorno] = max(dati)
        if len(voci) < 2000:
            return granuli
        pagina += 1


class ClienteNsidc:
    """Scarica da NSIDC seguendo a mano i redirect; credenziali solo al login NASA."""

    def __init__(self, username: str, password: str) -> None:
        self._credenziali = (username, password)
        self._sessione = requests.Session()

    def scarica(self, url: str) -> bytes:
        errore: Exception = NeveSatelliteError("nessun tentativo")
        for attesa in (*_ATTESE_RIPROVA_S, None):
            try:
                risposta = self._segui(url)
                if risposta.status_code not in (429, 500, 502, 503, 504):
                    risposta.raise_for_status()
                    return self._contenuto_entro(risposta)
                risposta.close()
                errore = NeveSatelliteError(f"HTTP {risposta.status_code}")
            except (requests.ConnectionError, requests.Timeout) as eccezione:
                errore = eccezione
                self._sessione.close()
                self._sessione = requests.Session()
            if attesa is None:
                break
            time.sleep(attesa)
        raise NeveSatelliteError(f"Download fallito dopo i tentativi: {errore}")

    @staticmethod
    def _contenuto_entro(risposta: requests.Response) -> bytes:
        # iter_content aspetta di riempire il blocco: una connessione che manda pochi byte alla
        # volta non lo chiude mai ne' fa scattare il timeout di lettura (10/12: 20 min fermi su
        # un granulo che da solo arriva in 20 s). read1 rende subito quello che e' arrivato,
        # cosi' la scadenza si controlla a ogni lettura.
        scadenza = time.monotonic() + DURATA_MAX_S
        blocchi = []
        try:
            while blocco := risposta.raw.read1(1 << 16, decode_content=True):
                blocchi.append(blocco)
                if time.monotonic() > scadenza:
                    risposta.close()
                    raise requests.Timeout(f"download oltre {DURATA_MAX_S} s")
        except urllib3.exceptions.ReadTimeoutError as errore:
            raise requests.Timeout(str(errore)) from errore
        except urllib3.exceptions.HTTPError as errore:
            raise requests.ConnectionError(str(errore)) from errore
        return b"".join(blocchi)

    def _segui(self, url: str) -> requests.Response:
        for _ in range(10):
            parti = urllib.parse.urlsplit(url)
            host = parti.hostname or ""
            ammesso = host in (HOST_DATI, HOST_LOGIN) or host.endswith(SUFFISSI_FIRMATI)
            if parti.scheme != "https" or not ammesso:
                raise NeveSatelliteError(f"Redirect verso un host non ammesso: {host}")
            risposta = self._sessione.get(
                url,
                auth=self._credenziali if host == HOST_LOGIN else None,
                timeout=TIMEOUT_S,
                allow_redirects=False,
                stream=True,
            )
            if risposta.status_code not in (301, 302, 303, 307, 308):
                if risposta.status_code == 401:
                    raise NeveSatelliteError("Credenziali Earthdata rifiutate (401)")
                return risposta
            risposta.close()
            url = urllib.parse.urljoin(url, risposta.headers["Location"])
        raise NeveSatelliteError("Troppi redirect")


def leggi_cmg(contenuto: bytes, prodotto: str) -> tuple[np.ndarray, np.ndarray]:
    """Copertura nevosa e indice di sereno (uint8, 3600 x 7200) di un granulo CMG."""
    if prodotto == "VNP10C1":
        import h5py

        with h5py.File(io.BytesIO(contenuto), "r") as file:
            neve = file[f"{CAMPI_VIIRS}/Snow_Cover"][()]
            sereno = file[f"{CAMPI_VIIRS}/Clear_Index"][()]
    elif prodotto == "MOD10C1":
        from pyhdf.SD import SD, SDC

        # pyhdf legge solo da file: copia temporanea, cancellata subito dopo.
        descrittore, nome = tempfile.mkstemp(suffix=".hdf")
        try:
            with os.fdopen(descrittore, "wb") as file:
                file.write(contenuto)
            sd = SD(nome, SDC.READ)
            try:
                neve = sd.select("Day_CMG_Snow_Cover")[:]
                sereno = sd.select("Day_CMG_Clear_Index")[:]
            finally:
                sd.end()
        finally:
            Path(nome).unlink(missing_ok=True)
    else:
        raise NeveSatelliteError(f"Prodotto non gestito: {prodotto}")
    neve, sereno = np.asarray(neve, dtype=np.uint8), np.asarray(sereno, dtype=np.uint8)
    if neve.shape != (3600, 7200) or sereno.shape != (3600, 7200):
        raise NeveSatelliteError(f"{prodotto}: griglia inattesa {neve.shape}")
    return neve, sereno


def _pesi_finestra() -> np.ndarray:
    lato = np.array([0.5, 1.0, 1.0, 1.0, 1.0, 0.5])
    return np.outer(lato, lato)


def aggrega_su_h(
    neve: np.ndarray, sereno: np.ndarray, latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Frazioni di neve (sulla terra, nuvole comprese come senza neve) e di sereno
    sulle celle di H, float32."""
    latitudini, longitudini = np.asarray(latitudini), np.asarray(longitudini)
    # Primo pixel della finestra 6 x 6: quello che contiene il bordo nord/ovest della cella.
    righe = np.floor((90.0 - (latitudini + 0.125)) / PASSO_CMG + 1e-6).astype(int)
    colonne = np.floor((longitudini - 0.125 + 180.0) / PASSO_CMG + 1e-6).astype(int)
    if righe.min() < 0 or righe.max() + 6 > 3600 or colonne.min() < 0 or colonne.max() + 6 > 7200:
        raise NeveSatelliteError("Reticolo di H fuori dalla griglia CMG")
    indici_r = righe[:, None] + np.arange(6)[None, :]
    indici_c = colonne[:, None] + np.arange(6)[None, :]
    blocchi_neve = neve[indici_r[:, None, :, None], indici_c[None, :, None, :]].astype(np.float32)
    blocchi_sereno = sereno[indici_r[:, None, :, None], indici_c[None, :, None, :]].astype(
        np.float32
    )
    pesi = _pesi_finestra()[None, None]
    terra = blocchi_neve <= 100
    peso_terra = np.where(terra, pesi, 0.0).sum(axis=(2, 3))
    somma_neve = np.where(terra, blocchi_neve * pesi, 0.0).sum(axis=(2, 3))
    frazione_neve = np.where(
        peso_terra > 0, somma_neve / 100.0 / np.maximum(peso_terra, 1e-9), np.nan
    )
    valido_sereno = blocchi_sereno <= 100
    frazione_sereno = (
        np.where(valido_sereno, blocchi_sereno * pesi, 0.0).sum(axis=(2, 3)) / 100.0 / pesi.sum()
    )
    return frazione_neve.astype(np.float32), frazione_sereno.astype(np.float32)


# Canali della neve per una finestra: l'ultimo giorno abbastanza sereno fra GIORNI_INDIETRO.
GIORNI_INDIETRO = 10
SERENO_MINIMO = 0.5
# Sotto questa quota di terra (lsm) il rapporto neve / sereno e' solo rumore.
TERRA_MINIMA = 0.1
# Eta' in giorni divisa per questa scala; 1 = nessuna osservazione utile.
SCALA_ETA_GIORNI = 12.0


def ultimo_sereno(
    neve: np.ndarray, sereno: np.ndarray, terra: np.ndarray, ritardo: int
) -> np.ndarray:
    """Neve della terra serena nell'ultimo giorno abbastanza sereno e sua eta', `(2, H, W)`.

    `neve` e `sereno` sono frazioni `(giorni, H, W)` dello store in ordine cronologico, con
    l'ultimo giorno `ritardo` giorni prima di quello di riferimento; `terra` e' la quota di
    terra della cella. `sereno` conta l'acqua come non serena, quindi la terra serena e'
    `sereno / terra` e la sua neve `neve * terra / sereno`. Senza giorni utili: neve 0, eta' 1.
    """
    giorni = neve.shape[0]
    sereno_terra = sereno / np.maximum(terra, TERRA_MINIMA)
    utile = (
        np.isfinite(neve)
        & np.isfinite(sereno_terra)
        & (terra >= TERRA_MINIMA)
        & (sereno_terra >= SERENO_MINIMO)
    )
    trovato = utile.any(axis=0)
    # Sull'asse rovesciato argmax trova il giorno utile piu' recente.
    ultimo = giorni - 1 - utile[::-1].argmax(axis=0)
    righe, colonne = np.indices(trovato.shape)
    scelta = np.nan_to_num(neve[ultimo, righe, colonne])
    sereno_scelto = np.nan_to_num(sereno_terra[ultimo, righe, colonne])
    frazione = np.clip(scelta / np.maximum(sereno_scelto, SERENO_MINIMO), 0.0, 1.0)
    eta = np.minimum((ritardo + giorni - 1 - ultimo) / SCALA_ETA_GIORNI, 1.0)
    return np.stack([np.where(trovato, frazione, 0.0), np.where(trovato, eta, 1.0)]).astype(
        np.float32
    )


__all__ = [
    "GIORNI_INDIETRO",
    "VERSIONI",
    "ClienteNsidc",
    "NeveSatelliteError",
    "aggrega_su_h",
    "elenca_granuli",
    "leggi_cmg",
    "ultimo_sereno",
]
