"""Raccoglie i dati di Meteotrentino senza chiave: stazioni in tempo reale e rilievi neve.

Il servizio `dati.meteotrentino.it/service.asmx` espone senza chiave tre cose utili:
- `datiRealtimeUnaStazione`: misure a 5-10 minuti di una stazione, solo le ultime 168 ore.
  Si fondono in `realtime/<codice>.csv` (una riga per istante, orari come li da' l'ente, con
  fuso esplicito): va eseguito almeno ogni 6 giorni, o si perdono dati.
- `getValoriAggregatiGiornoJson`: minima, massima e pioggia giornaliere di tutte le stazioni
  sugli ultimi giorni, fuse in `giornalieri.csv`.
- `rilieviNeveDiUnGiornoJson`: rilievi manuali dei campi neve di un giorno qualsiasi (dal 2003
  almeno), con neve fresca HN in cm e densita' `rho`. Si salvano grezzi in
  `neve/<anno>/rilievi_<data>.json`; i giorni gia' presenti non si riscaricano, tranne gli
  ultimi `--riscarica-giorni` (l'ente corregge i rilievi recenti).
Lo storico delle misure a 5 minuti (SMET) richiede una chiave e non e' usato.

Uso:
    python scripts/scarica_meteotrentino.py [--raggio-km 120] [--neve-dal 2003-10-01]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import requests

from dwf.data.stazioni import distanza_km, salva_atomico, scrivi_anagrafica
from dwf.punto import VIGO_DI_CADORE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://dati.meteotrentino.it/service.asmx/"
ORE_REALTIME = 168
TIMEOUT_S = 300
PAUSA_S = 0.2


def stazioni_attive(siti: list[dict], lat: float, lon: float, raggio_km: float) -> list[dict]:
    """Stazioni senza data di fine entro il raggio, in ordine di distanza."""
    scelte = []
    for sito in siti:
        km = distanza_km(lat, lon, sito["latitudine"], sito["longitudine"])
        if sito.get("fine") or km > raggio_km:
            continue
        scelte.append({
            "id": sito["codice"],
            "nome": sito["nome"],
            "lat": sito["latitudine"],
            "lon": sito["longitudine"],
            "quota_m": sito["quota"],
            "inizio": sito.get("inizio"),
            "distanza_km": round(km, 1),
        })
    return sorted(scelte, key=lambda stazione: stazione["distanza_km"])


def fondi_righe(
    esistente: str | None, nuove: list[dict[str, str]], chiave: tuple[str, ...]
) -> tuple[bytes, int]:
    """Unisce righe CSV per chiave (prevalgono le nuove); restituisce CSV e righe aggiunte."""
    righe: dict[tuple[str, ...], dict[str, str]] = {}
    colonne: list[str] = []
    if esistente:
        lettore = csv.DictReader(io.StringIO(esistente))
        colonne = list(lettore.fieldnames or [])
        for riga in lettore:
            righe[tuple(riga[nome] for nome in chiave)] = riga
    prima = len(righe)
    for riga in nuove:
        for nome in riga:
            if nome not in colonne:
                colonne.append(nome)
        righe[tuple(str(riga[nome]) for nome in chiave)] = riga
    uscita = io.StringIO()
    scrittore = csv.DictWriter(uscita, fieldnames=colonne, restval="", lineterminator="\n")
    scrittore.writeheader()
    for indice in sorted(righe):
        scrittore.writerow(righe[indice])
    return uscita.getvalue().encode("utf-8"), len(righe) - prima


def righe_realtime(collezione: dict) -> list[dict[str, str]]:
    righe = []
    for elemento in collezione.get("features", []):
        proprieta = dict(elemento["properties"])
        for nome in ("idente", "staz", "quota", "code"):
            proprieta.pop(nome, None)
        righe.append(_come_testo(proprieta))
    return righe


def _come_testo(voce: dict) -> dict[str, str]:
    return {nome: "" if valore is None else str(valore) for nome, valore in voce.items()}


def fondi_csv(percorso: Path, nuove: list[dict[str, str]], chiave: tuple[str, ...]) -> int:
    esistente = percorso.read_text(encoding="utf-8") if percorso.exists() else None
    contenuto, aggiunte = fondi_righe(esistente, nuove, chiave)
    salva_atomico(percorso, contenuto)
    return aggiunte


def giorni(inizio: date, fine: date) -> list[date]:
    return [inizio + timedelta(days=passo) for passo in range((fine - inizio).days + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=VIGO_DI_CADORE[0])
    parser.add_argument("--lon", type=float, default=VIGO_DI_CADORE[1])
    parser.add_argument("--raggio-km", type=float, default=120.0)
    parser.add_argument("--neve-dal", type=date.fromisoformat, default=date(2003, 10, 1))
    parser.add_argument("--riscarica-giorni", type=int, default=7)
    parser.add_argument(
        "--destinazione",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "stazioni" / "meteotrentino",
    )
    args = parser.parse_args()
    os.environ.setdefault(
        "REQUESTS_CA_BUNDLE", str(Path(os.environ["TEMP"]) / "dwf_bench" / "windows_roots.pem")
    )
    sessione = requests.Session()

    def chiama(operazione: str, **parametri: object) -> requests.Response:
        risposta = sessione.post(BASE + operazione, data=parametri, timeout=TIMEOUT_S)
        risposta.raise_for_status()
        time.sleep(PAUSA_S)
        return risposta

    stazioni = stazioni_attive(
        chiama("listaStazioniJson").json()["sites"], args.lat, args.lon, args.raggio_km
    )
    falliti: list[str] = []
    for stazione in stazioni:
        try:
            nuove = righe_realtime(
                chiama("datiRealtimeUnaStazione", stazione=stazione["id"], h=ORE_REALTIME).json()
            )
        except (requests.RequestException, ValueError) as errore:
            falliti.append(f"realtime {stazione['id']}: {errore}")
            continue
        aggiunte = fondi_csv(
            args.destinazione / "realtime" / f"{stazione['id']}.csv", nuove, ("datetime",)
        )
        print(f"{stazione['id']} {stazione['nome']}: {len(nuove)} righe, {aggiunte} nuove",
              flush=True)

    aggregati = chiama("getValoriAggregatiGiornoJson").json()["valoriAggregati"]
    righe = [_come_testo(voce) for voce in aggregati]
    aggiunte = fondi_csv(args.destinazione / "giornalieri.csv", righe, ("idstaz", "giorno"))
    print(f"giornalieri: {len(righe)} righe, {aggiunte} nuove", flush=True)

    campi = chiama("listaCampiNeveJson").json()["listacampineve"]
    salva_atomico(
        args.destinazione / "neve" / "campi.json",
        (json.dumps(campi, indent=1, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    print(f"campi neve: {len(campi)}", flush=True)

    ieri = date.today() - timedelta(days=1)
    recenti = ieri - timedelta(days=args.riscarica_giorni)
    scaricati = 0
    for giorno in giorni(args.neve_dal, ieri):
        percorso = args.destinazione / "neve" / f"{giorno.year}" / f"rilievi_{giorno}.json"
        if percorso.exists() and giorno <= recenti:
            continue
        try:
            risposta = chiama(
                "rilieviNeveDiUnGiornoJson", anno=giorno.year, mese=giorno.month, giorno=giorno.day
            )
            risposta.json()
        except (requests.RequestException, ValueError) as errore:
            falliti.append(f"neve {giorno}: {errore}")
            continue
        salva_atomico(percorso, risposta.content)
        scaricati += 1
        if scaricati % 100 == 0:
            print(f"rilievi neve: {scaricati} giorni, fino al {giorno}", flush=True)
    print(f"rilievi neve: {scaricati} giorni scaricati", flush=True)

    scrivi_anagrafica(
        args.destinazione,
        fonte="Meteotrentino, Provincia autonoma di Trento (dati.meteotrentino.it/service.asmx)",
        licenza="CC BY (Creative Commons con attribuzione), pagina OpenData di meteotrentino.it",
        punto=(args.lat, args.lon),
        raggio_km=args.raggio_km,
        stazioni=stazioni,
        note=(
            "realtime: ultime 168 h per stazione, fuse per istante con fuso dell'ente; "
            "giornalieri: aggregati degli ultimi giorni; neve: rilievi manuali grezzi per giorno."
        ),
    )
    for messaggio in falliti:
        print(f"ATTENZIONE {messaggio}", flush=True)
    if falliti:
        raise SystemExit(f"{len(falliti)} richieste fallite: rieseguire")


if __name__ == "__main__":
    main()
