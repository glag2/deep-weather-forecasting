"""Copertura storica delle analisi IFS di ECMWF Open Data sui mirror, senza scaricare GRIB.

Elenca le cartelle-giorno della copia del Planetary Computer (prima, ultima, buchi) e, per alcune
date campione, se l'indice dell'analisi (step 0) delle 4 corse risponde sulla copia PC e sul
mirror AWS. Il mirror AWS risponde alle HEAD anche quando rifiuta le GET con 503: la risposta
200 qui dice che il file c'e', non che si possa scaricare. Esito del 09/12/2026 in
`agent/research/2026-12-09_piano_dati_a27.md`.

Uso (dalla radice del progetto):
    python -m scripts.sonda_mirror_ifs
    python -m scripts.sonda_mirror_ifs --date 2024-02-28 2024-02-29 2026-06-01
"""

from __future__ import annotations

import argparse
import re
import time
from datetime import date, timedelta
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dwf.data.operational import OperationalRun, stream_for_run
from scripts.scarica_storico_ifs import COPIA_PC, FirmaPC, indirizzi

AGENTE = {"User-Agent": "deep-weather-forecasting/sonda"}
DATE_CAMPIONE = (
    date(2024, 2, 28),
    date(2024, 2, 29),
    date(2024, 12, 1),
    date(2025, 6, 1),
    date(2025, 11, 21),
    date(2026, 6, 1),
)
ORE = (0, 6, 12, 18)
TENTATIVI = 4


def stato_http(url: str) -> str:
    """Codice HTTP di una HEAD, o il nome dell'errore di rete."""
    try:
        with urlopen(Request(url, headers=AGENTE, method="HEAD"), timeout=60) as risposta:
            return str(risposta.status)
    except HTTPError as errore:
        return str(errore.code)
    except (URLError, TimeoutError, ConnectionError) as errore:
        return type(errore).__name__


def leggi_con_tentativi(url: str) -> str:
    """Testo di una GET; le connessioni interrotte dal server si riprovano con attesa crescente."""
    for tentativo in range(TENTATIVI):
        try:
            with urlopen(Request(url, headers=AGENTE), timeout=120) as risposta:
                return risposta.read().decode()
        except (URLError, TimeoutError, ConnectionError):
            if tentativo == TENTATIVI - 1:
                raise
            time.sleep(10 * (tentativo + 1))
    raise AssertionError("non raggiunto")


def cartelle_copia_pc(firma: FirmaPC) -> list[str]:
    """Cartelle di primo livello del container della copia PC, pagina per pagina."""
    cartelle: list[str] = []
    marcatore = ""
    while True:
        url = f"{COPIA_PC}?restype=container&comp=list&delimiter=/&{firma()}"
        if marcatore:
            url += f"&marker={marcatore}"
        testo = leggi_con_tentativi(url)
        cartelle += re.findall(r"<BlobPrefix><Name>([^<]+)/</Name>", testo)
        trovato = re.search(r"<NextMarker>([^<]*)</NextMarker>", testo)
        marcatore = trovato.group(1) if trovato else ""
        if not marcatore:
            return cartelle


def buchi(giorni: set[date]) -> list[tuple[date, date]]:
    """Intervalli di giorni assenti fra il primo e l'ultimo presente."""
    intervalli: list[tuple[date, date]] = []
    inizio_buco = None
    giorno, ultimo = min(giorni), max(giorni)
    while giorno <= ultimo:
        if giorno not in giorni and inizio_buco is None:
            inizio_buco = giorno
        elif giorno in giorni and inizio_buco is not None:
            intervalli.append((inizio_buco, giorno - timedelta(days=1)))
            inizio_buco = None
        giorno += timedelta(days=1)
    return intervalli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, nargs="+", default=list(DATE_CAMPIONE))
    args = parser.parse_args()

    firma = FirmaPC()
    cartelle = cartelle_copia_pc(firma)
    giorni = {
        date(int(nome[:4]), int(nome[4:6]), int(nome[6:]))
        for nome in cartelle
        if re.fullmatch(r"\d{8}", nome)
    }
    if giorni:
        mancanti = buchi(giorni)
        print(f"copia PC: {len(giorni)} giorni, dal {min(giorni)} al {max(giorni)}")
        print(
            f"copia PC: {sum((fine - inizio).days + 1 for inizio, fine in mancanti)} "
            "giorni mancanti in mezzo"
        )
        for inizio, fine in mancanti:
            print(f"   buco {inizio} -> {fine}")
    else:
        print("copia PC: nessuna cartella-giorno")
    altre = [nome for nome in cartelle if not re.fullmatch(r"\d{8}", nome)]
    if altre:
        print(f"copia PC, altre cartelle: {', '.join(altre)}")

    print("indice dell'analisi 0,25 gradi (step 0), codice HTTP di una HEAD:")
    for giorno in args.date:
        stati = []
        for ora in ORE:
            corsa = OperationalRun(giorno, ora, 0, stream_for_run(giorno, ora))
            indice_pc, _ = indirizzi(corsa, firma)
            stati.append(f"{ora:02d}z PC {stato_http(indice_pc)} AWS {stato_http(corsa.index_url)}")
        print(f"  {giorno}: " + " | ".join(stati))


if __name__ == "__main__":
    main()
