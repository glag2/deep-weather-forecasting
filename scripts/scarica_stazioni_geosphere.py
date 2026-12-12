"""Scarica le osservazioni GeoSphere Austria (DataHub, CC BY 4.0) attorno a un punto.

Stazioni attive entro un raggio dal punto, serie giornaliere (`klima-v2-1d`: temperatura
media/massima/minima, precipitazione, altezza neve, neve fresca, vento) e orarie
(`klima-v2-1h`: temperatura, precipitazione, altezza neve, vento) dal 2002. Salva i CSV
grezzi dell'API, con i flag di qualita' se esistono, e l'anagrafica con quota e distanza.
Un file gia' scaricato non si riscarica, salvo `--aggiorna`. Entro `--raggio-completo-km` da PDI
tutto; oltre, fino a `--raggio-km` (di norma tutta la rete), solo temperatura e pioggia orarie,
ingressi di H.

Uso:
    python scripts/scarica_stazioni_geosphere.py [--raggio-km 2000] [--raggio-completo-km 60]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, date, datetime
from pathlib import Path

import requests

from dwf.data.stazioni import USCITA_CON_RIFIUTI, con_pazienza, elabora_coda
from dwf.punto import PDI_CENTRO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://dataset.api.hub.geosphere.at/v1/station/historical/"
RISORSE: dict[str, tuple[str, ...]] = {
    "klima-v2-1d": (
        "tl_mittel", "tlmax", "tlmin", "rr", "sh", "sh_manu", "shneu_manu", "vv_mittel"
    ),
    "klima-v2-1h": ("tl", "rr", "sh", "ff"),
}
RISORSA_INGRESSI = "klima-v2-1h"
PARAMETRI_INGRESSI = ("tl", "rr")
INIZIO = date(2002, 1, 1)
TIMEOUT_S = 300
# L'API concede 5 richieste al secondo e 240 l'ora; oltre risponde 429 con l'attesa in secondi.
TENTATIVI = 5


def distanza_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    medio = math.radians((lat1 + lat2) / 2.0)
    return 6371.0 * math.hypot(
        math.radians(lat2 - lat1), math.radians(lon2 - lon1) * math.cos(medio)
    )


def stazioni_vicine(metadati: dict, lat: float, lon: float, raggio_km: float) -> list[dict]:
    """Stazioni attive nel raggio con dati dopo l'inizio, dalla piu' vicina."""
    scelte = []
    for stazione in metadati["stations"]:
        fine = datetime.fromisoformat(stazione["valid_to"]).date()
        if not stazione.get("is_active") or fine < INIZIO:
            continue
        km = distanza_km(lat, lon, stazione["lat"], stazione["lon"])
        if km <= raggio_km:
            scelte.append({**stazione, "distanza_km": round(km, 1)})
    return sorted(scelte, key=lambda s: s["distanza_km"])


def parametri_con_flag(metadati: dict, richiesti: tuple[str, ...]) -> list[str]:
    disponibili = {p["name"] for p in metadati["parameters"]}
    mancanti = [p for p in richiesti if p not in disponibili]
    if mancanti:
        raise SystemExit(f"Parametri assenti dal dataset: {mancanti}")
    flag = [f"{p}_flag" for p in richiesti if f"{p}_flag" in disponibili]
    return [*richiesti, *flag]


def parametri_da_scaricare(
    risorsa: str, distanza_km: float, raggio_completo_km: float
) -> tuple[str, ...]:
    """Tutti i parametri vicino a PDI; piu' lontano solo quelli orari degli ingressi di H."""
    if distanza_km <= raggio_completo_km:
        return RISORSE[risorsa]
    return PARAMETRI_INGRESSI if risorsa == RISORSA_INGRESSI else ()


def scarica(risorsa: str, stazione: dict, parametri: list[str], fine: str, percorso: Path) -> int:
    for _ in range(TENTATIVI):
        risposta = requests.get(
            BASE + risorsa,
            params={
                "parameters": ",".join(parametri),
                "station_ids": str(stazione["id"]),
                "start": INIZIO.isoformat(),
                "end": fine,
                "output_format": "csv",
            },
            timeout=TIMEOUT_S,
        )
        if risposta.status_code == 429:
            time.sleep(float(risposta.headers.get("ratelimit-reset", 60)) + 1)
        elif risposta.status_code >= 500:
            time.sleep(30)
        else:
            break
    risposta.raise_for_status()
    righe = risposta.text.count("\n")
    if righe < 2:
        raise ValueError(f"{risorsa} {stazione['id']}: risposta vuota")
    temporaneo = percorso.with_suffix(".csv.part")
    temporaneo.write_text(risposta.text, encoding="utf-8")
    temporaneo.replace(percorso)
    return righe - 1


def leggi_metadati(risorsa: str) -> dict:
    risposta = requests.get(f"{BASE}{risorsa}/metadata", timeout=TIMEOUT_S)
    risposta.raise_for_status()
    return risposta.json()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=PDI_CENTRO[0])
    parser.add_argument("--lon", type=float, default=PDI_CENTRO[1])
    parser.add_argument("--raggio-km", type=float, default=2000.0)
    parser.add_argument("--raggio-completo-km", type=float, default=60.0)
    parser.add_argument(
        "--destinazione", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni" / "geosphere"
    )
    parser.add_argument("--aggiorna", action="store_true", help="Riscarica i file esistenti")
    parser.add_argument("--paralleli", type=int, default=2, help="richieste contemporanee")
    args = parser.parse_args()
    oggi = datetime.now(UTC).date().isoformat()

    anagrafica: dict[str, list[dict]] = {}
    rifiutati: list[str] = []
    for risorsa in RISORSE:
        metadati = con_pazienza(
            lambda risorsa=risorsa: leggi_metadati(risorsa), f"{risorsa} metadati"
        )
        stazioni = [
            stazione
            for stazione in stazioni_vicine(metadati, args.lat, args.lon, args.raggio_km)
            if parametri_da_scaricare(risorsa, stazione["distanza_km"], args.raggio_completo_km)
        ]
        anagrafica[risorsa] = stazioni
        cartella = args.destinazione / risorsa
        cartella.mkdir(parents=True, exist_ok=True)
        fine = oggi if risorsa.endswith("1d") else f"{oggi}T23:00"

        def una(
            stazione: dict, risorsa: str = risorsa, fine: str = fine, metadati: dict = metadati
        ) -> None:
            percorso = args.destinazione / risorsa / f"{stazione['id']}.csv"
            if percorso.exists() and not args.aggiorna:
                print(f"{risorsa} {stazione['id']} {stazione['name']}: gia' presente")
                return
            parametri = parametri_con_flag(
                metadati,
                parametri_da_scaricare(risorsa, stazione["distanza_km"], args.raggio_completo_km),
            )
            # Gli errori di rete risalgono alla coda, che riprova la stazione; una risposta vuota
            # e' un dato (nessuna misura nel periodo) e non si riprova.
            try:
                righe = scarica(risorsa, stazione, parametri, fine, percorso)
            except ValueError as errore:
                print(f"{risorsa} {stazione['id']} {stazione['name']}: {str(errore)[:120]}",
                      flush=True)
                return
            # `altitude` null (11808, 02/12/2026) faceva cadere il giro dopo aver salvato il CSV.
            quota = stazione.get("altitude")
            altezza = "quota assente" if quota is None else f"{quota:.0f} m"
            print(
                f"{risorsa} {stazione['id']} {stazione['name']} {altezza}, "
                f"{stazione['distanza_km']} km: {righe} righe",
                flush=True,
            )

        # Sotto-stazioni dei siti combinati (`group_id`): doppioni che la lettura scarta.
        da_scaricare = [
            stazione
            for stazione in stazioni
            if risorsa != RISORSA_INGRESSI or stazione.get("group_id") is None
        ]
        respinti = elabora_coda(
            da_scaricare,
            una,
            descrivi=lambda stazione, risorsa=risorsa: f"{risorsa} {stazione['id']}",
            paralleli=max(1, args.paralleli),
        )
        rifiutati += [f"{risorsa} {stazione['id']}" for stazione in respinti]

    (args.destinazione / "anagrafica.json").write_text(
        json.dumps(
            {"punto": [args.lat, args.lon], "raggio_km": args.raggio_km, "scaricato": oggi,
             "licenza": "CC BY 4.0, GeoSphere Austria", "stazioni": anagrafica},
            indent=2, ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    if rifiutati:
        print(f"rifiutati per sempre dal server: {rifiutati}", flush=True)
        return USCITA_CON_RIFIUTI
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
