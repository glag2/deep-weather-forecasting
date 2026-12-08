"""Scarica le stazioni della Provincia di Bolzano (open data CC0) attorno a un punto.

L'API provinciale (`geoservices.buergernetz.bz.it/services/meteo/v1`, elencata nel catalogo
CKAN `misure-meteo-e-idrografiche`) fornisce valori a 10 minuti dal 30/06/2021. Per ogni
stazione nel raggio e ogni sensore meteorologico si scarica la serie a blocchi mensili e la si
salva come `DATE;VALUE` in ordine di tempo; gli orari restano quelli dell'API (CET/CEST
esplicito). I file presenti non si riscaricano, salvo `--aggiorna`. Entro `--raggio-completo-km`
da Vigo tutti i sensori; oltre, fino a `--raggio-km` (di norma tutta la provincia), solo
temperatura e pioggia, ingressi di H.

Uso:
    python scripts/scarica_stazioni_bolzano.py [--raggio-km 2000] [--raggio-completo-km 60]
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date
from pathlib import Path

import requests

from dwf.data.stazioni import distanza_km, salva_atomico, scrivi_anagrafica
from dwf.punto import VIGO_DI_CADORE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://geoservices.buergernetz.bz.it/services/meteo/v1/"
SENSORI = ("LT", "LF", "N", "HS", "WG", "WG.BOE", "WR", "LD.RED", "GS", "SD")
SENSORI_INGRESSI = ("LT", "N")
PRIMO_MESE = date(2021, 6, 1)
TIMEOUT_S = 300


def sensori_da_scaricare(stazione: dict, raggio_completo_km: float) -> list[str]:
    """Tutti i sensori vicino a Vigo; piu' lontano solo temperatura e pioggia, ingressi di H."""
    if stazione["distanza_km"] <= raggio_completo_km:
        return list(stazione["sensori"])
    return [tipo for tipo in stazione["sensori"] if tipo in SENSORI_INGRESSI]


def mesi(inizio: date, fine: date) -> list[tuple[date, date]]:
    blocchi, corrente = [], inizio.replace(day=1)
    while corrente <= fine:
        prossimo = date(corrente.year + corrente.month // 12, corrente.month % 12 + 1, 1)
        blocchi.append((corrente, min(date.fromordinal(prossimo.toordinal() - 1), fine)))
        corrente = prossimo
    return blocchi


def stazioni_vicine(
    stazioni: dict, sensori: list[dict], lat: float, lon: float, raggio_km: float
) -> list[dict]:
    tipi: dict[str, set[str]] = {}
    for sensore in sensori:
        tipi.setdefault(sensore["SCODE"], set()).add(sensore["TYPE"])
    scelte = []
    for elemento in stazioni["features"]:
        proprieta = elemento["properties"]
        presenti = sorted(tipi.get(proprieta["SCODE"], set()) & set(SENSORI))
        km = distanza_km(lat, lon, proprieta["LAT"], proprieta["LONG"])
        if km <= raggio_km and presenti:
            scelte.append(
                {
                    "id": proprieta["SCODE"],
                    "nome": proprieta["NAME_I"],
                    "lat": proprieta["LAT"],
                    "lon": proprieta["LONG"],
                    "quota_m": proprieta["ALT"],
                    "sensori": presenti,
                    "distanza_km": round(km, 1),
                }
            )
    return sorted(scelte, key=lambda stazione: stazione["distanza_km"])


def serie_csv(valori: list[dict]) -> bytes:
    righe = sorted({(voce["DATE"], voce["VALUE"]) for voce in valori})
    return ("DATE;VALUE\n" + "".join(f"{data};{valore}\n" for data, valore in righe)).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=VIGO_DI_CADORE[0])
    parser.add_argument("--lon", type=float, default=VIGO_DI_CADORE[1])
    parser.add_argument("--raggio-km", type=float, default=2000.0)
    parser.add_argument("--raggio-completo-km", type=float, default=60.0)
    parser.add_argument(
        "--destinazione", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni" / "bolzano"
    )
    parser.add_argument("--aggiorna", action="store_true", help="Riscarica i file presenti")
    args = parser.parse_args()
    os.environ.setdefault(
        "REQUESTS_CA_BUNDLE", str(Path(os.environ["TEMP"]) / "dwf_bench" / "windows_roots.pem")
    )
    sessione = requests.Session()
    stazioni = stazioni_vicine(
        sessione.get(BASE + "stations", timeout=TIMEOUT_S).json(),
        sessione.get(BASE + "sensors", timeout=TIMEOUT_S).json(),
        args.lat,
        args.lon,
        args.raggio_km,
    )
    for stazione in stazioni:
        for tipo in sensori_da_scaricare(stazione, args.raggio_completo_km):
            percorso = args.destinazione / "10min" / f"{stazione['id']}_{tipo}.csv"
            if percorso.exists() and not args.aggiorna:
                continue
            valori: list[dict] = []
            for inizio, fine in mesi(PRIMO_MESE, date.today()):
                risposta = sessione.get(
                    BASE + "timeseries",
                    params={
                        "station_code": stazione["id"],
                        "sensor_code": tipo,
                        "output_format": "JSON",
                        "date_from": f"{inizio:%Y%m%d}0000",
                        "date_to": f"{fine:%Y%m%d}2359",
                    },
                    timeout=TIMEOUT_S,
                )
                risposta.raise_for_status()
                valori.extend(risposta.json())
                time.sleep(0.2)
            salva_atomico(percorso, serie_csv(valori))
            print(f"{stazione['id']} {stazione['nome']} {tipo}: {len(valori)} valori", flush=True)
    scrivi_anagrafica(
        args.destinazione,
        fonte="Provincia autonoma di Bolzano, Ufficio meteorologia (API meteo v1)",
        licenza="CC0 1.0 (catalogo CKAN daten.buergernetz.bz.it, misure-meteo-e-idrografiche)",
        punto=(args.lat, args.lon),
        raggio_km=args.raggio_km,
        stazioni=stazioni,
        note="Valori a 10 minuti dal 30/06/2021; orari con fuso CET/CEST esplicito.",
    )


if __name__ == "__main__":
    main()
