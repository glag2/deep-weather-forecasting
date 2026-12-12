"""Funzioni comuni agli scaricatori di stazioni: distanza, coda dei download, scrittura atomica,
anagrafica."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

# Codice d'uscita degli scaricatori finiti con risorse rifiutate per sempre dal server: rilanciarli
# non serve, ma l'elenco va guardato.
USCITA_CON_RIFIUTI = 3

RAGGIO_TERRA_KM = 6371.0
# Su Windows la sostituzione e' negata finche' un altro processo (sincronizzazione OneDrive,
# antivirus, un lettore) tiene aperto il file: si ritenta per qualche secondo.
TENTATIVI_SOSTITUZIONE = 10
PAUSA_SOSTITUZIONE_S = 0.5


def distanza_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distanza equirettangolare: errore trascurabile entro qualche centinaio di km."""
    medio = math.radians((lat1 + lat2) / 2.0)
    return RAGGIO_TERRA_KM * math.hypot(
        math.radians(lat2 - lat1), math.radians(lon2 - lon1) * math.cos(medio)
    )


def errore_definitivo(errore: BaseException) -> bool:
    """Vero se il server ha rifiutato la richiesta in modo che riprovarla non serve (4xx, salvo
    408 e 429): una risorsa che non esiste resterebbe in coda per sempre."""
    codice = getattr(getattr(errore, "response", None), "status_code", None)
    return isinstance(codice, int) and 400 <= codice < 500 and codice not in (408, 429)


def errore_temporaneo(errore: BaseException) -> bool:
    """Vero per gli errori di rete e di server che possono sparire riprovando piu' tardi."""
    import requests

    if errore_definitivo(errore):
        return False
    return isinstance(errore, (requests.RequestException, OSError))


def elabora_coda[T](
    lavori: Iterable[T],
    esegui: Callable[[T], object],
    *,
    descrivi: Callable[[T], str] = str,
    paralleli: int = 1,
    pausa_s: float = 60.0,
    pausa_massima_s: float = 1800.0,
    dormi: Callable[[float], None] = time.sleep,
) -> list[T]:
    """Esegue ogni lavoro; quelli falliti per un errore temporaneo tornano in coda e la coda si
    rielabora, dopo una pausa che raddoppia finche' nessun lavoro riesce, fino a svuotarsi.

    Restituisce i lavori rifiutati in modo definitivo dal server (`errore_definitivo`), che non
    si riprovano; gli altri errori (difetti del codice, dati inattesi) si propagano.
    """
    coda = list(lavori)
    rifiutati: list[T] = []
    giri_a_vuoto = 0

    def prova(lavoro: T) -> BaseException | None:
        try:
            esegui(lavoro)
        except Exception as errore:  # classificato sotto: si rilancia cio' che non e' di rete
            return errore
        return None

    while coda:
        if paralleli > 1:
            with ThreadPoolExecutor(max_workers=paralleli) as esecutore:
                esiti = list(esecutore.map(prova, coda))
        else:
            esiti = [prova(lavoro) for lavoro in coda]
        falliti: list[T] = []
        for lavoro, errore in zip(coda, esiti, strict=True):
            if errore is None:
                continue
            print(f"{descrivi(lavoro)}: {type(errore).__name__}: {str(errore)[:160]}", flush=True)
            if errore_definitivo(errore):
                rifiutati.append(lavoro)
            elif errore_temporaneo(errore):
                falliti.append(lavoro)
            else:
                raise errore
        if falliti:
            giri_a_vuoto = giri_a_vuoto + 1 if len(falliti) == len(coda) else 1
            attesa = min(pausa_s * 2 ** (giri_a_vuoto - 1), pausa_massima_s)
            print(f"{len(falliti)} in coda di nuovo, si riprova fra {attesa:.0f} s", flush=True)
            dormi(attesa)
        coda = falliti
    return rifiutati


def con_pazienza[R](azione: Callable[[], R], descrizione: str, **opzioni: Any) -> R:
    """Il risultato di `azione`, riprovata come un lavoro di `elabora_coda` finche' riesce; un
    rifiuto definitivo del server si rilancia, perche' senza quel risultato non si prosegue."""
    risultati: list[R] = []
    errori: list[BaseException] = []

    def esegui(_: str) -> None:
        try:
            risultati.append(azione())
        except Exception as errore:
            if errore_definitivo(errore):
                errori.append(errore)
                return
            raise

    elabora_coda([descrizione], esegui, **opzioni)
    if errori:
        raise errori[0]
    return risultati[0]


def salva_atomico(percorso: Path, contenuto: bytes) -> None:
    percorso.parent.mkdir(parents=True, exist_ok=True)
    temporaneo = percorso.with_name(percorso.name + ".part")
    temporaneo.write_bytes(contenuto)
    for tentativo in range(TENTATIVI_SOSTITUZIONE):
        try:
            temporaneo.replace(percorso)
            return
        except PermissionError:
            if tentativo == TENTATIVI_SOSTITUZIONE - 1:
                raise
            time.sleep(PAUSA_SOSTITUZIONE_S)


def scrivi_anagrafica(
    cartella: Path,
    *,
    fonte: str,
    licenza: str,
    punto: tuple[float, float],
    raggio_km: float,
    stazioni: list[dict[str, Any]],
    note: str = "",
) -> None:
    contenuto = {
        "fonte": fonte,
        "licenza": licenza,
        "punto": list(punto),
        "raggio_km": raggio_km,
        "scaricato": date.today().isoformat(),
        "note": note,
        "stazioni": sorted(stazioni, key=lambda stazione: stazione["distanza_km"]),
    }
    salva_atomico(
        cartella / "anagrafica.json",
        (json.dumps(contenuto, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )


__all__ = ["distanza_km", "salva_atomico", "scrivi_anagrafica"]
