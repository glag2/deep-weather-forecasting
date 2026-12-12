"""Scarica le stazioni MeteoSvizzera (Open Government Data, CC BY 4.0) attorno a un punto.

Reti: SwissMetNet automatica (`ogd-smn`: giornaliero e orario dal 2000) e rete manuale
(`ogd-nime`: giornaliero, con neve fresca 6-6 UTC `hns000d0` e altezza neve `hto000d0`).
I CSV si salvano come pubblicati da MeteoSvizzera; con `--aggiorna` si riscaricano i file
"recent" (anno in corso fino a ieri, aggiornati ogni giorno) e gli storici solo se MeteoSvizzera
li ha aggiornati dopo la copia locale (una volta l'anno, `updated` dell'asset STAC). Entro
`--raggio-completo-km` da PDI tutto; oltre, fino a `--raggio-km` (di norma tutta la rete), solo
gli orari SwissMetNet, ingressi di H.

Uso:
    python scripts/scarica_stazioni_meteoswiss.py [--raggio-km 2000] [--raggio-completo-km 250]
"""

from __future__ import annotations

import argparse
import csv
import io
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests

from dwf.data.stazioni import (
    USCITA_CON_RIFIUTI,
    con_pazienza,
    distanza_km,
    elabora_coda,
    salva_atomico,
    scrivi_anagrafica,
)
from dwf.punto import PDI_CENTRO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.{rete}"
DATI = "https://data.geo.admin.ch/ch.meteoschweiz.{rete}/"
RETI: dict[str, tuple[str, ...]] = {
    "ogd-smn": (
        "_d_historical.csv",
        "_d_recent.csv",
        "_h_historical_2000-2009.csv",
        "_h_historical_2010-2019.csv",
        "_h_historical_2020-2029.csv",
        "_h_recent.csv",
    ),
    "ogd-nime": ("_d_historical.csv", "_d_recent.csv"),
}
RETE_INGRESSI = "ogd-smn"
SUFFISSI_INGRESSI = tuple(s for s in RETI[RETE_INGRESSI] if s.startswith("_h_"))
TIMEOUT_S = 300
# opendatadocs.meteoswiss.ch/general/download, "Update frequency": i file "historical" (fino al
# 31/12 dell'anno scorso) cambiano una volta l'anno, i "recent" ogni giorno, i "now" ogni 10 minuti.
SUFFISSI_CHE_CAMBIANO = ("_recent.csv", "_now.csv")
# Stessa pagina: gli oggetti degli asset restano in cache 2 ore.
CACHE_ASSET = timedelta(hours=2)


def suffissi_da_scaricare(
    rete: str, distanza_km: float, raggio_completo_km: float
) -> tuple[str, ...]:
    """Tutti i file vicino a PDI; piu' lontano solo gli orari SwissMetNet, ingressi di H."""
    if distanza_km <= raggio_completo_km:
        return RETI[rete]
    return SUFFISSI_INGRESSI if rete == RETE_INGRESSI else ()


def da_scaricare(nome: str, risorsa: dict, percorso: Path, aggiorna: bool) -> bool:
    """Se scaricare il file `nome` (asset STAC `risorsa`) in `percorso`: se manca; con `aggiorna`
    anche i "recent" e "now" e uno storico che MeteoSvizzera ha aggiornato (`updated`
    dell'asset) dopo la copia locale o meno di `CACHE_ASSET` prima, o senza data."""
    if not percorso.exists():
        return True
    if not aggiorna:
        return False
    if nome.endswith(SUFFISSI_CHE_CAMBIANO):
        return True
    try:
        aggiornato = datetime.fromisoformat(str(risorsa["updated"]))
    except (KeyError, ValueError):
        return True
    if aggiornato.tzinfo is None:
        aggiornato = aggiornato.replace(tzinfo=UTC)
    copia = datetime.fromtimestamp(percorso.stat().st_mtime, UTC)
    return copia < aggiornato + CACHE_ASSET


def leggi_csv_meteoswiss(contenuto: bytes) -> list[dict[str, str]]:
    """I metadati MeteoSvizzera sono CSV con ';', in UTF-8 o Windows-1252."""
    try:
        testo = contenuto.decode("utf-8")
    except UnicodeDecodeError:
        testo = contenuto.decode("cp1252")
    return list(csv.DictReader(io.StringIO(testo), delimiter=";"))


def stazioni_vicine(
    righe: list[dict[str, str]], lat: float, lon: float, raggio_km: float
) -> list[dict]:
    scelte = []
    for riga in righe:
        lat_s = float(riga["station_coordinates_wgs84_lat"])
        lon_s = float(riga["station_coordinates_wgs84_lon"])
        km = distanza_km(lat, lon, lat_s, lon_s)
        if km <= raggio_km:
            scelte.append(
                {
                    "id": riga["station_abbr"].lower(),
                    "nome": riga["station_name"],
                    "lat": lat_s,
                    "lon": lon_s,
                    "quota_m": float(riga["station_height_masl"] or "nan"),
                    "dati_dal": riga["station_data_since"],
                    "distanza_km": round(km, 1),
                }
            )
    return sorted(scelte, key=lambda stazione: stazione["distanza_km"])


def scarica(sessione: requests.Session, url: str) -> requests.Response:
    risposta = sessione.get(url, timeout=TIMEOUT_S)
    risposta.raise_for_status()
    return risposta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=PDI_CENTRO[0])
    parser.add_argument("--lon", type=float, default=PDI_CENTRO[1])
    parser.add_argument("--raggio-km", type=float, default=2000.0)
    parser.add_argument("--raggio-completo-km", type=float, default=250.0)
    parser.add_argument(
        "--destinazione", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni" / "meteoswiss"
    )
    parser.add_argument(
        "--aggiorna",
        action="store_true",
        help="Riscarica i file presenti che possono essere cambiati (recent, storici aggiornati)",
    )
    args = parser.parse_args()
    sessione = requests.Session()
    rifiutati: list[str] = []
    for rete in RETI:
        url_rete = STAC.format(rete=rete)
        collezione = con_pazienza(lambda url=url_rete: scarica(sessione, url).json(), rete)
        cartella = args.destinazione / rete
        metadati = {}
        for nome in ("stations", "parameters", "datainventory"):
            file = f"{rete}_meta_{nome}.csv"
            url_file = DATI.format(rete=rete) + file
            metadati[nome] = con_pazienza(lambda url=url_file: scarica(sessione, url), file)
            salva_atomico(cartella / file, metadati[nome].content)
        righe = leggi_csv_meteoswiss(metadati["stations"].content)
        stazioni = [
            stazione
            for stazione in stazioni_vicine(righe, args.lat, args.lon, args.raggio_km)
            if suffissi_da_scaricare(rete, stazione["distanza_km"], args.raggio_completo_km)
        ]

        da_fare: list[tuple[Path, str]] = []

        def elenca(
            stazione: dict,
            rete: str = rete,
            url_rete: str = url_rete,
            cartella: Path = cartella,
            da_fare: list[tuple[Path, str]] = da_fare,
        ) -> None:
            """Gli asset STAC della stazione da tenere; i file da scaricare vanno in `da_fare`
            solo a elenco riuscito, cosi' un elenco ripetuto non li duplica."""
            suffissi = suffissi_da_scaricare(rete, stazione["distanza_km"], args.raggio_completo_km)
            risorse = scarica(sessione, f"{url_rete}/items/{stazione['id']}").json()
            tenuti, nuovi = [], []
            for nome, risorsa in sorted(risorse.get("assets", {}).items()):
                if not nome.endswith(suffissi):
                    continue
                percorso = cartella / stazione["id"] / nome
                tenuti.append(nome)
                if da_scaricare(nome, risorsa, percorso, args.aggiorna):
                    nuovi.append((percorso, risorsa["href"]))
            stazione["file"] = tenuti
            da_fare.extend(nuovi)

        def salva(lavoro: tuple[Path, str]) -> None:
            percorso, url = lavoro
            salva_atomico(percorso, scarica(sessione, url).content)
            time.sleep(0.2)

        senza_elenco = elabora_coda(
            stazioni, elenca, descrivi=lambda stazione, rete=rete: f"{rete} {stazione['id']}"
        )
        respinti = elabora_coda(da_fare, salva, descrivi=lambda lavoro: lavoro[1])
        rifiutati += [f"{rete} {stazione['id']}" for stazione in senza_elenco]
        rifiutati += [url for _, url in respinti]
        for stazione in stazioni:
            print(
                f"{rete} {stazione['id']} {stazione['nome']} {stazione['quota_m']:.0f} m, "
                f"{stazione['distanza_km']} km: {len(stazione.get('file', []))} file",
                flush=True,
            )
        scrivi_anagrafica(
            cartella,
            fonte=f"MeteoSvizzera Open Government Data, {collezione.get('title', rete)}",
            licenza=f"{collezione.get('license', 'CC-BY')} (attribuzione: MeteoSvizzera)",
            punto=(args.lat, args.lon),
            raggio_km=args.raggio_km,
            stazioni=stazioni,
            note="Tempi in UTC; significato dei parametri in *_meta_parameters.csv.",
        )
    if rifiutati:
        print(f"rifiutati per sempre dal server: {rifiutati}", flush=True)
        return USCITA_CON_RIFIUTI
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
