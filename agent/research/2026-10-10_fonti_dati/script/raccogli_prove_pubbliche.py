"""Raccoglie risposte HTTP pubbliche e testuali per le fonti prioritarie."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests

CARTELLA = Path(__file__).resolve().parents[1]
PROVE = CARTELLA / "prove"
LIMITE_TESTO = 1_000_000
LIMITE_PROVA_JSON = 1_000_000
USER_AGENT = "dwf-data-source-inventory/1.0"
ROBOTS_AGENT = "dwf-data-source-inventory"
ROBOTS_CACHE: dict[str, tuple[RobotFileParser, float]] = {}
ULTIMA_RICHIESTA_HOST: dict[str, float] = {}

URL = {
    "cds-era5-single-levels": "https://cds.climate.copernicus.eu/api/catalogue/v1/collections/reanalysis-era5-single-levels",
    "cds-era5-land": "https://cds.climate.copernicus.eu/api/catalogue/v1/collections/reanalysis-era5-land",
    "cds-cerra": "https://cds.climate.copernicus.eu/api/catalogue/v1/collections/reanalysis-cerra-single-levels",
    "cdse-stac": "https://stac.dataspace.copernicus.eu/v1/collections?limit=500",
    "ecmwf-open-data": "https://www.ecmwf.int/en/forecasts/datasets/open-data",
    "ecmwf-aws-listing": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/?list-type=2&prefix=20260920/00z/ifs/0p25/oper/&max-keys=5",
    "gpm-imerg-v07": "https://cmr.earthdata.nasa.gov/search/collections.json?short_name=GPM_3IMERGHH&version=07&page_size=5",
    "imerg-early-granules": "https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2723758340-GES_DISC&page_size=1&sort_key%5B%5D=-start_date",
    "imerg-late-granules": "https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2723754845-GES_DISC&page_size=1&sort_key%5B%5D=-start_date",
    "arpav-live-page": "https://www.arpa.veneto.it/dati-ambientali/dati-in-diretta/meteo-idro-nivo/variabili_meteo",
    "arpav-hourly-form": "https://www.arpa.veneto.it/dati-ambientali/dati-storici/meteo-idro-nivo/dispenser-meteo-orari",
    "arpav-climate-catalog": "https://www.arpa.veneto.it/dati-ambientali/open-data/clima/principali-variabili-meteorologiche",
    "arpav-station-registry": "https://api.arpa.veneto.it/REST/v1/meteo_meteogrammi?rete=MGRAMMI&coordcd=18&orario=0&rnd=0.08030207994478744",
    "arpav-legacy-hourly": "https://www.ambienteveneto.it/datiorari/",
    "arpav-live-client-script": "https://www.arpa.veneto.it/static/js/client.4052bb11.chunk.js",
    "arpav-hourly-legacy-script": "https://www.ambienteveneto.it/datiorari/VediOrari.js?v=1.2",
    "arpav-hourly-precip-stations": "https://www.ambienteveneto.it/datiorari/getXmlStazioniOrari.php?anno=2026&sensore=PREC",
    "arpav-hourly-xml": "https://www.ambienteveneto.it/datiorari/getXmlSensore.php?cd=3110&an=2026",
    "arpav-hourly-csv": "https://www.ambienteveneto.it/datiorari/getXmlSensore.php?cd=3110&an=2026&csv",
    "trentino-home-json-page": "https://www.meteotrentino.it/wp-json/wp/v2/pages/176",
    "trentino-stations-page": "https://www.meteotrentino.it/dati/meteo/mappa-delle-stazioni/",
    "trentino-stations-page-json": "https://www.meteotrentino.it/wp-json/wp/v2/pages/210",
    "trentino-maps-layer-script": "https://www.meteotrentino.it/wp-content/plugins/maps-layer/build/view.js?ver=46489b09583c8d6e7f39",
    "trentino-locations-json": "https://www.meteotrentino.it/wp-content/uploads/jsonfiles/locations.json",
    "bolzano-home-script": "https://meteo.provincia.bz.it/shp.js?v=2026-07-27T14:55:00.000Z",
    "bolzano-stations-valley": "https://static-meteo.provincia.bz.it/stations-data/website/valley.json",
    "bolzano-stations-mountain": "https://static-meteo.provincia.bz.it/stations-data/website/mountain.json",
    "bolzano-stations-watercourse": "https://static-meteo.provincia.bz.it/stations-data/website/watercourse.json",
    "bolzano-station-sensor-types": "https://static-meteo.provincia.bz.it/stations-data/website/sensor_type.json",
    "modis-mod10a1": "https://cmr.earthdata.nasa.gov/search/collections.json?short_name=MOD10A1&page_size=5",
    "noaa-ims": "https://www.nesdis.noaa.gov/our-environment/ice-and-snow/ims-snow-and-ice-products",
    "noaa-isd": "https://www.ncei.noaa.gov/data/global-hourly/doc/",
    "noaa-ghcn-d": "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily",
    "dwd-radolan": "https://opendata.dwd.de/weather/radar/radolan/",
    "dwd-radklim": "https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/",
    "eumetsat-data-store": "https://api.eumetsat.int/data/store/v1/collections",
    "eumetsat-h-saf": "https://hsaf.meteoam.it/",
    "jaxa-gsmap": "https://sharaku.eorc.jaxa.jp/GSMaP/",
    "eobs": "https://surfobs.climate.copernicus.eu/dataaccess/access_eobs.php",
    "geosphere-inform": "https://dataset.api.hub.geosphere.at/v1/",
    "geosphere-api-endpoints": "https://dataset.api.hub.geosphere.at/v1/docs/user-guide/endpoints.html",
    "geosphere-api-license": "https://dataset.api.hub.geosphere.at/v1/docs/user-guide/license.html",
    "geosphere-open-data": "https://data.hub.geosphere.at/",
    "geosphere-stations-current": "https://dataset.api.hub.geosphere.at/v1/datasets?type=station&mode=current",
    "geosphere-stations-historical": "https://dataset.api.hub.geosphere.at/v1/datasets?type=station&mode=historical",
    "geosphere-stations-all": "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v1-1h/filter",
    "geosphere-hourly-metadata": "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v1-1h/metadata",
    "geosphere-stations-tirol": "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v1-1h/filter?state=Tirol",
    "geosphere-stations-kaernten": "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v1-1h/filter?state=K%C3%A4rnten",
    "geosphere-grids-current": "https://dataset.api.hub.geosphere.at/v1/datasets?type=grid&mode=current",
    "aemet-opendata": "https://opendata.aemet.es/centrodedescargas/productosAEMETopendata",
    "aemet-opendata-home": "https://opendata.aemet.es/centrodedescargas/inicio",
    "aemet-faqs": "https://opendata.aemet.es/centrodedescargas/faqs",
    "meteogalicia-observations": "https://www.meteogalicia.gal/web/rss-georss-json",
    "meteogalicia-station-network": "https://www.meteogalicia.gal/web/observacion/rede",
    "meteogalicia-updates": "https://www.meteogalicia.gal/web/actualizacions-avisos-rss",
    "ipma-open-data": "https://api.ipma.pt/",
    "ipma-stations": "https://api.ipma.pt/open-data/observation/meteorology/stations/stations.json",
    "meteoswiss-opendata": "https://opendatadocs.meteoswiss.ch/",
    "meteo-france-arome": "https://meteo.data.gouv.fr/",
    "clms-snow-cover": "https://land.copernicus.eu/en/products/snow/snow-cover-extent-europe",
    "clms-wsi": "https://land.copernicus.eu/en/products/snow-and-ice",
    "copernicus-dem": "https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM",
    "nasa-merra2": "https://disc.gsfc.nasa.gov/datasets?keywords=MERRA-2",
    "jma-jra3q": "https://jra.kishou.go.jp/JRA-3Q/",
    "dwd-cosmo-rea6": "https://opendata.dwd.de/climate_environment/REA/COSMO_REA6/",
    "dwd-icon-open-data": "https://opendata.dwd.de/weather/nwp/icon/",
    "eumetsat-data-store-docs": "https://user.eumetsat.int/resources/user-guides/eumetsat-data-store-user-guide",
    "wmo-wis2": "https://wis2box.wis.wmo.int/",
}

with (CARTELLA / "script" / "candidati_sezione_3.json").open(encoding="utf-8") as file_candidati:
    for candidato in json.load(file_candidati):
        URL[candidato["id"]] = candidato["url"]

with (CARTELLA / "fonti.csv").open(encoding="utf-8", newline="") as file_fonti:
    for fonte in csv.DictReader(file_fonti):
        url_accesso = fonte.get("url_accesso", "")
        if url_accesso.startswith("https://"):
            URL[fonte["id"]] = url_accesso

URL.update(
    {
        "hsaf-products-index": "https://hsaf.meteoam.it/products/download-products",
        "hsaf-products-map": "https://hsaf.meteoam.it/service/product_map.php",
        "hsaf-precipitation-category": "https://hsaf.meteoam.it/products/precipitation",
        "hsaf-snow-category": "https://hsaf.meteoam.it/products/snow",
        "hsaf-h65-detail": "https://hsaf.meteoam.it/service/detail.php?product=h65",
        "hsaf-h68-detail": "https://hsaf.meteoam.it/service/detail.php?product=h68",
        "hsaf-h90-detail": "https://hsaf.meteoam.it/service/detail.php?product=h90",
        "ims-nsidc-landing": "https://nsidc.org/data/g02156/versions/1",
        "ims-nsidc-metadata": "https://nsidc.org/api/dataset/metadata/v2/oai?verb=GetRecord&metadataPrefix=dif&identifier=G02156.001",
        "ims-nsidc-data": "https://noaadata.apps.nsidc.org/NOAA/G02156/",
        "ims-4km-first": "https://noaadata.apps.nsidc.org/NOAA/G02156/4km/2004/",
        "ims-4km-latest": "https://noaadata.apps.nsidc.org/NOAA/G02156/4km/2026/",
        "ims-1km-first": "https://noaadata.apps.nsidc.org/NOAA/G02156/1km/2014/",
        "ims-1km-latest": "https://noaadata.apps.nsidc.org/NOAA/G02156/1km/2026/",
        "geosphere-api-resources": "https://dataset.api.hub.geosphere.at/v1/docs/user-guide/resource.html",
        "geosphere-api-openapi-docs": "https://dataset.api.hub.geosphere.at/v1/openapi-docs",
        "geosphere-api-openapi": "https://dataset.api.hub.geosphere.at/v1/openapi.json",
        "geosphere-api-openapi-guide": "https://dataset.api.hub.geosphere.at/v1/docs/user-guide/openapi.html",
        "geosphere-tawes-current-metadata": "https://dataset.api.hub.geosphere.at/v1/station/current/tawes-v1-10min/metadata",
        "geosphere-tawes-historical-metadata": "https://dataset.api.hub.geosphere.at/v1/station/historical/tawes-v1-10min/metadata",
        "meteoswiss-radar-stac": "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-radar-precip",
        "meteoswiss-radar-stac-items": "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-radar-precip/items?limit=3",
        "opera": "https://www.eumetnet.eu/observations/weather-radar-network/",
    }
)

URL_ALTERNATIVI = {
    "ims-4km": (
        "https://www.ncei.noaa.gov/products/ims-snow-ice-analysis",
        "https://www.nesdis.noaa.gov/our-environment/ice-and-snow/ims-snow-and-ice-products",
    ),
    "ims-1km": (
        "https://www.ncei.noaa.gov/products/ims-snow-ice-analysis",
        "https://www.nesdis.noaa.gov/our-environment/ice-and-snow/ims-snow-and-ice-products",
    ),
    "clms-hr-wsi": (
        "https://land.copernicus.eu/en/products/snow/snow-cover-extent-europe",
        "https://land.copernicus.eu/en/products",
    ),
}


def nome_sicuro(valore: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", valore.lower()).strip("-")


def _robots_policy(url: str, sessione: requests.Session) -> tuple[str, RobotFileParser, float]:
    parsed = urlparse(url)
    origine = f"{parsed.scheme}://{parsed.netloc}"
    if origine in ROBOTS_CACHE:
        parser, intervallo = ROBOTS_CACHE[origine]
        return origine, parser, intervallo

    url_robots = f"{origine}/robots.txt"
    for _ in range(6):
        risposta = sessione.get(
            url_robots,
            headers={"User-Agent": USER_AGENT},
            timeout=(15, 45),
            stream=True,
            allow_redirects=False,
        )
        if risposta.is_redirect or risposta.is_permanent_redirect:
            destinazione = urlparse(urljoin(url_robots, risposta.headers.get("Location", "")))
            risposta.close()
            if destinazione.scheme != "https" or destinazione.hostname != parsed.hostname:
                raise ValueError(
                    f"Redirect robots.txt fuori host rifiutato: {destinazione.geturl()}"
                )
            url_robots = destinazione.geturl()
            continue
        if risposta.status_code == 404:
            contenuto = ""
        elif risposta.status_code == 200:
            corpo = bytearray()
            for pezzo in risposta.iter_content(chunk_size=16384):
                corpo.extend(pezzo[: max(0, 1_000_000 - len(corpo))])
                if len(corpo) >= 1_000_000:
                    break
            contenuto = bytes(corpo).decode("utf-8", errors="replace")
        else:
            stato = risposta.status_code
            risposta.close()
            raise requests.HTTPError(f"robots.txt non verificabile: HTTP {stato}")
        risposta.close()
        parser = RobotFileParser()
        parser.set_url(f"{origine}/robots.txt")
        parser.parse(contenuto.splitlines())
        ritardo = parser.crawl_delay(ROBOTS_AGENT) or parser.crawl_delay("*") or 0
        limite = parser.request_rate(ROBOTS_AGENT) or parser.request_rate("*")
        if limite:
            ritardo = max(ritardo, limite.seconds / limite.requests)
        intervallo = max(1.0, float(ritardo))
        ROBOTS_CACHE[origine] = (parser, intervallo)
        return origine, parser, intervallo
    raise requests.TooManyRedirects(f"Troppi redirect robots.txt: {url}")


def _attendi_e_verifica_robots(url: str, sessione: requests.Session) -> None:
    origine, parser, intervallo = _robots_policy(url, sessione)
    if not parser.can_fetch(ROBOTS_AGENT, url):
        raise ValueError(f"robots.txt vieta la richiesta: {url}")
    trascorso = time.monotonic() - ULTIMA_RICHIESTA_HOST.get(origine, 0.0)
    if trascorso < intervallo:
        time.sleep(intervallo - trascorso)
    ULTIMA_RICHIESTA_HOST[origine] = time.monotonic()


def recupera(url: str) -> dict[str, object]:
    inizio = time.monotonic()
    host = urlparse(url).hostname or ""
    if not host or urlparse(url).scheme != "https":
        raise ValueError(f"URL non HTTPS o host assente: {url}")
    ultimo_errore = ""
    ultimo_codice: int | None = None
    for tentativo in range(4):
        url_corrente = url
        try:
            with requests.Session() as sessione:
                for _ in range(6):
                    _attendi_e_verifica_robots(url_corrente, sessione)
                    risposta = sessione.get(
                        url_corrente,
                        headers={"User-Agent": USER_AGENT},
                        timeout=(15, 45),
                        stream=True,
                        allow_redirects=False,
                    )
                    if risposta.is_redirect or risposta.is_permanent_redirect:
                        url_destinazione = urljoin(
                            url_corrente, risposta.headers.get("Location", "")
                        )
                        risposta.close()
                        destinazione = urlparse(url_destinazione)
                        if destinazione.scheme != "https" or destinazione.hostname != host:
                            raise ValueError(f"Redirect fuori host rifiutato: {url_destinazione}")
                        url_corrente = url_destinazione
                        continue
                    if risposta.status_code in (429, 503):
                        retry_after = risposta.headers.get("Retry-After", "")
                        ultimo_codice = risposta.status_code
                        risposta.close()
                        if tentativo == 3:
                            raise requests.HTTPError(f"HTTP {ultimo_codice}; tentativi esauriti")
                        try:
                            attesa = min(600, max(0, int(retry_after)))
                        except ValueError:
                            try:
                                data_retry = parsedate_to_datetime(retry_after)
                                attesa = min(
                                    600,
                                    max(
                                        0,
                                        int(
                                            (
                                                data_retry - datetime.now(data_retry.tzinfo)
                                            ).total_seconds()
                                        ),
                                    ),
                                )
                            except (TypeError, ValueError, OverflowError):
                                attesa = 2 ** (tentativo + 1)
                        time.sleep(attesa)
                        break
                    if risposta.status_code >= 400:
                        break
                    risposta.raise_for_status()
                    break
                else:
                    raise requests.TooManyRedirects(f"Troppi redirect: {url}")
                if risposta.status_code in (429, 503):
                    continue
                if risposta.status_code >= 400:
                    try:
                        intestazioni = dict(risposta.headers)
                        corpo = bytearray()
                        for pezzo in risposta.iter_content(chunk_size=65536):
                            if pezzo:
                                corpo.extend(pezzo[: max(0, LIMITE_TESTO - len(corpo))])
                            if len(corpo) >= LIMITE_TESTO:
                                break
                        try:
                            testo = bytes(corpo).decode(
                                risposta.encoding or "utf-8", errors="replace"
                            )
                        except LookupError:
                            testo = bytes(corpo).decode("utf-8", errors="replace")
                        ultimo_codice = risposta.status_code
                        return {
                            "url_richiesto": url,
                            "url_finale": risposta.url,
                            "host_finale": urlparse(risposta.url).hostname,
                            "codice_http": risposta.status_code,
                            "intestazioni": {
                                chiave: intestazioni[chiave]
                                for chiave in (
                                    "Content-Type",
                                    "Content-Length",
                                    "Last-Modified",
                                    "ETag",
                                    "Date",
                                    "Retry-After",
                                )
                                if chiave in intestazioni
                            },
                            "byte_testo_salvati": len(corpo),
                            "estratto": testo[:100000],
                            "errore": f"HTTP {risposta.status_code}",
                            "tempo_totale_s": round(time.monotonic() - inizio, 3),
                            "rilevato_utc": datetime.now(UTC).isoformat(),
                        }
                    finally:
                        risposta.close()
                try:
                    intestazioni = dict(risposta.headers)
                    pezzi: list[bytes] = []
                    totale = 0
                    for pezzo in risposta.iter_content(chunk_size=65536):
                        if not pezzo:
                            continue
                        residuo = LIMITE_TESTO - totale
                        if residuo <= 0:
                            break
                        pezzi.append(pezzo[:residuo])
                        totale += min(len(pezzo), residuo)
                        if totale >= LIMITE_TESTO:
                            break
                    corpo = b"".join(pezzi)
                    tipo_contenuto = intestazioni.get("Content-Type", "")
                    try:
                        testo = corpo.decode(risposta.encoding or "utf-8", errors="replace")
                    except LookupError:
                        testo = corpo.decode("utf-8", errors="replace")
                    corpo_json_valido = False
                    if "json" in tipo_contenuto.lower() and totale < LIMITE_TESTO:
                        try:
                            json.loads(testo)
                            corpo_json_valido = True
                        except json.JSONDecodeError:
                            pass
                    path = urlparse(url).path
                    limite_estratto = (
                        1_000_000
                        if path.endswith(".js") or url == URL.get("trentino-stations")
                        else 100000
                    )
                    return {
                        "url_richiesto": url,
                        "url_finale": risposta.url,
                        "host_finale": urlparse(risposta.url).hostname,
                        "codice_http": risposta.status_code,
                        "intestazioni": {
                            chiave: intestazioni[chiave]
                            for chiave in (
                                "Content-Type",
                                "Content-Length",
                                "Last-Modified",
                                "ETag",
                                "Date",
                                "Retry-After",
                            )
                            if chiave in intestazioni
                        },
                        "byte_testo_salvati": len(corpo),
                        "testo_troncato_a_1mb": totale >= LIMITE_TESTO,
                        "limite_estratto_caratteri": limite_estratto,
                        "tempo_totale_s": round(time.monotonic() - inizio, 3),
                        "estratto": testo[:limite_estratto],
                        "json_completo_salvato": corpo_json_valido,
                        "corpo_json_raw": corpo if corpo_json_valido else None,
                        "rilevato_utc": datetime.now(UTC).isoformat(),
                    }
                finally:
                    risposta.close()
        except requests.RequestException as errore:
            ultimo_errore = f"{type(errore).__name__}: {errore}"
            if getattr(errore, "response", None) is not None:
                ultimo_codice = errore.response.status_code
            if tentativo == 3:
                break
            if ultimo_codice not in (429, 503):
                time.sleep(min(600, 2 ** (tentativo + 1)))
        except ValueError as errore:
            ultimo_errore = f"{type(errore).__name__}: {errore}"
            break
    return {
        "url_richiesto": url,
        "codice_http": ultimo_codice,
        "errore": ultimo_errore,
        "tempo_totale_s": round(time.monotonic() - inizio, 3),
        "rilevato_utc": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", choices=sorted(URL), default=sorted(URL))
    args = parser.parse_args()
    if not os.environ.get("REQUESTS_CA_BUNDLE"):
        raise RuntimeError("Impostare REQUESTS_CA_BUNDLE prima di ogni richiesta HTTPS")
    PROVE.mkdir(parents=True, exist_ok=True)
    indice_path = PROVE / "indice_richieste.json"
    indice: dict[str, object] = (
        json.loads(indice_path.read_text(encoding="utf-8")) if indice_path.exists() else {}
    )
    for percorso in PROVE.glob("*/risposta.json"):
        identificativo = percorso.parent.name
        if identificativo in URL:
            dati_precedenti = json.loads(percorso.read_text(encoding="utf-8"))
            indice.setdefault(
                identificativo,
                {
                    "codice_http": dati_precedenti.get("codice_http"),
                    "url_finale": dati_precedenti.get("url_finale"),
                    "file_prova": percorso.relative_to(CARTELLA).as_posix(),
                },
            )
    for identificativo in args.ids:
        destinazione = PROVE / nome_sicuro(identificativo)
        destinazione.mkdir(parents=True, exist_ok=True)
        percorso = destinazione / "risposta.json"
        tentativi_precedenti: list[dict[str, object]] = []
        if percorso.exists():
            prova_precedente = json.loads(percorso.read_text(encoding="utf-8"))
            tentativi_precedenti = prova_precedente.get("tentativi", [])[-10:]
            if not tentativi_precedenti:
                tentativi_precedenti = [prova_precedente]
        tentativi_correnti = []
        for url in (URL[identificativo], *URL_ALTERNATIVI.get(identificativo, ())):
            prova = recupera(url)
            tentativi_correnti.append(prova)
            if isinstance(prova.get("codice_http"), int) and 200 <= prova["codice_http"] < 300:
                break
        dati = tentativi_correnti[-1]
        corpo_json_raw = dati.pop("corpo_json_raw", None)
        if isinstance(corpo_json_raw, bytes):
            dati["file_corpo_json"] = "risposta_body.json"
        if len(tentativi_precedenti) + len(tentativi_correnti) > 1:
            dati["tentativi"] = [
                {
                    chiave: elemento.get(chiave)
                    for chiave in (
                        "url_richiesto",
                        "url_finale",
                        "codice_http",
                        "intestazioni",
                        "byte_testo_salvati",
                        "errore",
                        "rilevato_utc",
                    )
                    if chiave in elemento
                }
                for elemento in (*tentativi_precedenti, *tentativi_correnti)[-10:]
            ]
        contenuto = json.dumps(dati, indent=2, ensure_ascii=True) + "\n"
        while len(contenuto.encode("utf-8")) > LIMITE_PROVA_JSON:
            estratto = dati.get("estratto")
            if isinstance(estratto, str) and estratto:
                dati["estratto"] = estratto[: len(estratto) // 2]
                dati["prova_json_troncata"] = True
            elif dati.get("tentativi"):
                dati["tentativi"] = dati["tentativi"][1:]
            else:
                raise ValueError(f"Prova JSON oltre 1 MB senza campi riducibili: {percorso}")
            contenuto = json.dumps(dati, indent=2, ensure_ascii=True) + "\n"
        percorso.write_text(contenuto, encoding="utf-8")
        if isinstance(corpo_json_raw, bytes):
            if len(corpo_json_raw) > LIMITE_PROVA_JSON:
                raise ValueError(f"Corpo JSON oltre 1 MB: {percorso}")
            (destinazione / "risposta_body.json").write_bytes(corpo_json_raw)
        indice[identificativo] = {
            "codice_http": dati.get("codice_http"),
            "url_finale": dati.get("url_finale"),
            "file_prova": percorso.relative_to(CARTELLA).as_posix(),
        }
        print(f"{identificativo}: HTTP {dati.get('codice_http')} -> {percorso}")
    indice_path.write_text(json.dumps(indice, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
