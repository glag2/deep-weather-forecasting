"""Funzioni comuni agli scaricatori di stazioni: distanza, scrittura atomica, anagrafica."""

from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path
from typing import Any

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
