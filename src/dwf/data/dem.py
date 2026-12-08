"""Scarica un tile Copernicus DEM GLO-30 da Copernicus Data Space Ecosystem (CDSE).

Il catalogo OData e' pubblico; il download richiede un account CDSE con accesso alle
Copernicus Contributing Missions. Le credenziali si leggono da `CDSE_USERNAME` e
`CDSE_PASSWORD` (per esempio caricate da `.env`) e non vengono mai stampate.

Uso:
    percorso = assicura_tile(46.5004, 12.4726, Path("datasets/dem"))
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
import zipfile
from pathlib import Path

import requests

from dwf.punto import nome_tile_copernicus

CATALOGO = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
DATASET = "COP-DEM_GLO-30-DGED"
TIMEOUT_S = 120


class DemError(RuntimeError):
    """Tile non trovato, accesso negato o pacchetto inatteso."""


def host_cdse(url: str) -> bool:
    """Il token si invia solo in HTTPS ai domini di Copernicus Data Space."""
    parti = urllib.parse.urlsplit(url)
    host = parti.hostname or ""
    return parti.scheme == "https" and (
        host == "dataspace.copernicus.eu" or host.endswith(".dataspace.copernicus.eu")
    )


def cerca_tile(lat: float, lon: float) -> tuple[str, str]:
    """Id del prodotto e rilascio piu' recente del tile GLO-30 che contiene il punto."""
    filtro = (
        "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'datasetFull' and "
        f"att/OData.CSC.StringAttribute/Value eq '{DATASET}') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon:.6f} {lat:.6f})')"
    )
    url = f"{CATALOGO}?$top=50&$expand=Attributes&$filter={urllib.parse.quote(filtro)}"
    risposta = requests.get(url, timeout=TIMEOUT_S)
    risposta.raise_for_status()
    rilasci = []
    for prodotto in risposta.json().get("value", []):
        attributi = {a["Name"]: a.get("Value") for a in prodotto.get("Attributes", [])}
        rilasci.append((str(attributi.get("dataset", "")), prodotto["Id"]))
    if not rilasci:
        raise DemError(f"Nessun tile {DATASET} contiene {lat}, {lon}")
    rilascio, identificativo = max(rilasci)
    return identificativo, rilascio


def token_di_accesso(username: str, password: str) -> str:
    risposta = requests.post(
        TOKEN,
        data={
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": username,
            "password": password,
        },
        timeout=TIMEOUT_S,
    )
    if risposta.status_code != 200:
        raise DemError(f"Autenticazione CDSE fallita: HTTP {risposta.status_code}")
    return str(risposta.json()["access_token"])


def estrai_dem(pacchetto: Path, destinazione: Path) -> Path:
    """Copia dal pacchetto l'unico GeoTIFF di quota (`*_DEM.tif`), esclusi i livelli ausiliari."""
    with zipfile.ZipFile(pacchetto) as archivio:
        candidati = [
            nome for nome in archivio.namelist()
            if nome.endswith("_DEM.tif") and "AUXFILES" not in nome.upper()
        ]
        if len(candidati) != 1:
            raise DemError(f"Attesa una sola quota nel pacchetto, trovate {candidati}")
        destinazione.parent.mkdir(parents=True, exist_ok=True)
        temporaneo = destinazione.with_suffix(".tif.part")
        with archivio.open(candidati[0]) as sorgente, temporaneo.open("wb") as uscita:
            shutil.copyfileobj(sorgente, uscita)
    temporaneo.replace(destinazione)
    return destinazione


def assicura_tile(lat: float, lon: float, cartella: Path) -> Path:
    """Percorso del tile in cache; se manca lo scarica da CDSE."""
    destinazione = cartella / nome_tile_copernicus(lat, lon)
    if destinazione.exists():
        return destinazione
    username, password = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not username or not password:
        raise DemError("Mancano CDSE_USERNAME e CDSE_PASSWORD (file .env)")
    identificativo, rilascio = cerca_tile(lat, lon)
    sessione = requests.Session()
    sessione.headers["Authorization"] = f"Bearer {token_di_accesso(username, password)}"
    url = DOWNLOAD.format(id=identificativo)
    # Il server ridirige: si segue a mano per non perdere l'intestazione di autorizzazione.
    for _ in range(5):
        risposta = sessione.get(url, timeout=TIMEOUT_S, stream=True, allow_redirects=False)
        if risposta.status_code not in (301, 302, 303, 307, 308):
            break
        url = urllib.parse.urljoin(url, risposta.headers["Location"])
        if not host_cdse(url):
            host = urllib.parse.urlsplit(url).hostname
            raise DemError(f"Redirect verso un host non CDSE: {host}")
    if risposta.status_code == 403:
        raise DemError(
            "CDSE nega il download (403): serve l'accesso alle Copernicus Contributing "
            "Missions sull'account"
        )
    risposta.raise_for_status()
    with tempfile.TemporaryDirectory() as cartella_temporanea:
        pacchetto = Path(cartella_temporanea) / "pacchetto.zip"
        with pacchetto.open("wb") as uscita:
            for blocco in risposta.iter_content(chunk_size=1 << 20):
                uscita.write(blocco)
        estrai_dem(pacchetto, destinazione)
    print(f"DEM {rilascio} salvato in {destinazione}")
    return destinazione


__all__ = ["DemError", "assicura_tile", "cerca_tile", "estrai_dem", "host_cdse", "token_di_accesso"]
