"""Allunga l'archivio delle stazioni ARPAV in tempo reale (`dwf.data.arpav_tempo_reale`).

L'API dei dati in diretta tiene ~2,5 giorni: il supervisore ripete lo script ogni 6 ore, cosi'
l'archivio (`datasets/stazioni/arpav/tempo_reale`) non ha buchi e le stazioni ARPAV, ingressi di
H dal 14/11/2026, coprono in esercizio tutta la finestra di 5 giorni. Si scaricano le stazioni
dell'anagrafica dell'archivio orario (`scripts/scarica_stazioni_arpav.py`). Esce con 1 se una
richiesta fallisce o se non arriva nessuna stazione.

Uso:
    python -u scripts/scarica_arpav_tempo_reale.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests

from dwf.data.arpav_tempo_reale import aggiorna_archivio
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVIO = PROJECT_ROOT / "datasets" / "stazioni" / "arpav"


def main() -> int:
    os.environ.setdefault(
        "REQUESTS_CA_BUNDLE", str(Path(os.environ["TEMP"]) / "dwf_bench" / "windows_roots.pem")
    )
    anagrafica = json.loads((ARCHIVIO / "anagrafica.json").read_text(encoding="utf-8"))
    codici = [str(voce["id"]) for voce in anagrafica["stazioni"]]
    tabelle, fallite = aggiorna_archivio(requests.Session(), ARCHIVIO, codici)
    ultime = [
        tabella.dropna(how="all").index.max()
        for tabella in tabelle.values()
        if not tabella.dropna(how="all").empty
    ]
    print(
        f"{len(tabelle)} stazioni su {len(codici)} nell'archivio del tempo reale, ultima ora "
        f"{max(ultime):%d/%m %H} UTC" if ultime else "nessuna stazione nell'archivio",
        flush=True,
    )
    if fallite:
        print(f"richieste fallite: {', '.join(fallite)}", flush=True)
    return 1 if fallite or not tabelle else 0


if __name__ == "__main__":
    with registra_esecuzione("scarica_arpav_tempo_reale"):
        esito = main()
    raise SystemExit(esito)
