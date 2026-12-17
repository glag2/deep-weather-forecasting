"""Stazioni ARPAV in tempo reale: API dei dati in diretta e archivio locale delle ore.

L'API pubblica (`api.arpa.veneto.it/REST/v1`, quella della pagina "Variabili meteorologiche" dei
dati in diretta ARPAV) da' gli ultimi ~2,5 giorni di ogni stazione, non validati, a 10 minuti
(temperatura) e 5 minuti (pioggia), con ~20 minuti di ritardo; l'archivio orario pubblicato
(`scripts/scarica_stazioni_arpav.py`) arriva invece con ~8 giorni di ritardo. Ogni giro aggiunge le
ore scaricate a `<cartella>/tempo_reale/<codice>.csv` (UTC a fine ora, colonne di
`dwf.osservazioni`), che `dwf.osservazioni.leggi_arpav` unisce all'archivio pubblicato: va
ripetuto almeno ogni due giorni perche' non restino buchi.

Uso:
    archivio = Path("datasets/stazioni/arpav")
    tabelle, fallite = aggiorna_archivio(requests.Session(), archivio, ["53", "59"])
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import requests

from dwf.data.stazioni import salva_atomico
from dwf.osservazioni import (
    CARTELLA_TEMPO_REALE_ARPAV,
    serie_arpav_tempo_reale,
    tabella_tempo_reale_arpav,
    unisci_serie,
)

API = "https://api.arpa.veneto.it/REST/v1/"
# Sensori di cui si chiede l'elenco delle stazioni, come nella pagina: temperatura e pioggia.
SENSORI_ELENCO = (18, 23)
TIMEOUT_S = 120
PAUSA_S = 0.2
TENTATIVI_ELENCO = 3
ATTESA_ELENCO_S = 5.0


def codici_sequenziali(sessione: requests.Session) -> dict[str, str]:
    """Codice della stazione (lo stesso dell'archivio orario) -> `codseqst` dell'API."""
    codici: dict[str, str] = {}
    for sensore in SENSORI_ELENCO:
        for tentativo in range(1, TENTATIVI_ELENCO + 1):
            try:
                risposta = sessione.get(
                    API + "meteo_meteogrammi",
                    params={"rete": "MGRAMMI", "coordcd": sensore, "orario": 0},
                    timeout=TIMEOUT_S,
                )
                risposta.raise_for_status()
                voci = risposta.json()["data"]
                break
            except requests.RequestException as errore:
                stato = getattr(getattr(errore, "response", None), "status_code", None)
                if (
                    tentativo == TENTATIVI_ELENCO
                    or (isinstance(stato, int) and 400 <= stato < 500 and stato not in (408, 429))
                ):
                    raise
                time.sleep(ATTESA_ELENCO_S * tentativo)
        for voce in voci:
            codici.setdefault(str(voce["codice_stazione"]), str(voce["codseqst"]))
    return codici


def aggiungi_all_archivio(cartella: Path, codice: str, nuova: pd.DataFrame) -> pd.DataFrame:
    """Unisce `nuova` all'archivio della stazione e lo riscrive: un valore nuovo sostituisce il
    vecchio, un buco nuovo (ora incompleta all'inizio della finestra dell'API) non lo cancella."""
    file = cartella / CARTELLA_TEMPO_REALE_ARPAV / f"{codice}.csv"
    tabella = nuova
    if file.exists():
        tabella = nuova.combine_first(tabella_tempo_reale_arpav(file))
    tabella = unisci_serie([tabella])
    salva_atomico(file, tabella.to_csv(index_label="tempo").encode("utf-8"))
    return tabella


def aggiorna_archivio(
    sessione: requests.Session, cartella: Path, codici: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Scarica le stazioni `codici` e le aggiunge all'archivio. Restituisce, per codice, la
    tabella oraria dell'archivio (anche di quelle la cui richiesta e' fallita, ritentate al giro
    dopo) e i codici falliti; un elenco delle stazioni irraggiungibile e' un errore."""
    sequenziali = codici_sequenziali(sessione)
    tabelle = {}
    fallite = []
    for codice in codici:
        file = cartella / CARTELLA_TEMPO_REALE_ARPAV / f"{codice}.csv"
        if codice not in sequenziali:
            if file.exists():
                tabelle[codice] = tabella_tempo_reale_arpav(file)
            continue
        try:
            risposta = sessione.get(
                API + "meteo_meteogrammi_tabella",
                params={"codseqst": sequenziali[codice]},
                timeout=TIMEOUT_S,
            )
            risposta.raise_for_status()
            righe = risposta.json()["data"]
        except (requests.RequestException, ValueError, KeyError):
            fallite.append(codice)
            if file.exists():
                tabelle[codice] = tabella_tempo_reale_arpav(file)
            continue
        nuova = serie_arpav_tempo_reale(righe)
        if nuova is not None and not nuova.empty:
            try:
                tabelle[codice] = aggiungi_all_archivio(cartella, codice, nuova)
            except OSError:
                fallite.append(codice)
                if file.exists():
                    tabelle[codice] = tabella_tempo_reale_arpav(file)
        elif file.exists():
            tabelle[codice] = tabella_tempo_reale_arpav(file)
        time.sleep(PAUSA_S)
    return tabelle, fallite


__all__ = ["aggiorna_archivio", "aggiungi_all_archivio", "codici_sequenziali"]
