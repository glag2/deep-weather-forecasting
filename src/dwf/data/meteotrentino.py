"""Rilievi manuali dei campi neve di Meteotrentino (modello 1 AINEVA) in tabella.

Legge i file giornalieri di `scripts/scarica_meteotrentino.py` (`neve/<anno>/rilievi_*.json`) e
l'elenco dei campi (`neve/campi.json`). Convenzioni dei codici, verificate contro il servizio
`rilieviNeveDiUnGiornoJson_pulita` dell'ente: `HN` = neve fresca delle 24 ore in cm; `8xx` = xx cm
con pioggia; `999` e `899` = tracce (< 1 cm, la seconda con pioggia); `///` = non osservato.
`rho` e' la densita' della neve fresca in kg/m3, misurata in circa un rilievo su tre: dove manca
l'acqua equivalente si stima con `DENSITA_PREDEFINITA` e la colonna `swe_stimata` lo dichiara.
Il rilievo si fa al mattino (quasi sempre fra le 7 e le 10 locali): copre le 24 ore che finiscono
verso le 06-09 UTC del giorno indicato.

Uso:
    campi = leggi_campi(Path("datasets/stazioni/meteotrentino"))
    rilievi = leggi_rilievi(Path("datasets/stazioni/meteotrentino"))
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DENSITA_PREDEFINITA = 100.0
DENSITA_PLAUSIBILE = (20.0, 600.0)
CODICI_TRACCE = {"999", "899"}


@dataclass(frozen=True)
class CampoNeve:
    codice: str
    nome: str
    lat: float
    lon: float
    quota_m: float


def leggi_campi(cartella: Path) -> dict[str, CampoNeve]:
    voci = json.loads((cartella / "neve" / "campi.json").read_text(encoding="utf-8"))
    return {
        voce["codice"]: CampoNeve(
            voce["codice"], voce["nome"], float(voce["lat"]), float(voce["lon"]),
            float(voce["quota"]),
        )
        for voce in voci
    }


def _numero(testo: object) -> float:
    pulito = str(testo or "").strip()
    if not pulito.lstrip("-").isdigit():
        return np.nan
    # `isdigit` accetta anche "--5" e cifre come "²", che `float` rifiuta: un solo campo cosi'
    # fermava la lettura di tutto l'archivio.
    try:
        return float(pulito)
    except ValueError:
        return np.nan


def riga_da_osservazione(voce: dict) -> dict[str, object]:
    """Una riga della tabella da un'osservazione grezza del servizio."""
    codice_hn = str(voce.get("HN") or "").strip()
    tracce = codice_hn in CODICI_TRACCE
    pioggia = (len(codice_hn) == 3 and codice_hn.startswith("8")) or bool(voce.get("pioggia"))
    hn_cm = 0.0 if tracce else _numero(voce.get("HNnum"))
    codice_hs = str(voce.get("HS") or "").strip()
    hs_cm = np.nan if codice_hs == "999" else _numero(codice_hs)
    rho = _numero(voce.get("rho"))
    if not DENSITA_PLAUSIBILE[0] <= rho <= DENSITA_PLAUSIBILE[1]:
        rho = np.nan
    stimata = bool(hn_cm > 0) and np.isnan(rho)
    swe_mm = hn_cm * (DENSITA_PREDEFINITA if np.isnan(rho) else rho) / 100.0
    return {
        "campo": voce["codice_campo"],
        "data": pd.Timestamp(str(voce["DataRilievo"])[:10]),
        "ora_locale": int(voce["Ora"]) if voce.get("Ora") is not None else -1,
        "hn_cm": hn_cm,
        "hs_cm": hs_cm,
        "rho_kg_m3": rho,
        "swe_mm": swe_mm,
        "swe_stimata": stimata,
        "pioggia": pioggia,
        "tracce": tracce,
    }


def leggi_rilievi(cartella: Path) -> pd.DataFrame:
    """Tutti i rilievi scaricati, uno per campo e giorno (l'ultimo file prevale)."""
    righe = []
    for file in sorted((cartella / "neve").rglob("rilievi_*.json")):
        voci = json.loads(file.read_text(encoding="utf-8")).get("osservazioni", [])
        righe.extend(riga_da_osservazione(voce) for voce in voci)
    tabella = pd.DataFrame(righe)
    return tabella.drop_duplicates(["campo", "data"], keep="last").reset_index(drop=True)


__all__ = [
    "CODICI_TRACCE",
    "DENSITA_PREDEFINITA",
    "CampoNeve",
    "leggi_campi",
    "leggi_rilievi",
    "riga_da_osservazione",
]
