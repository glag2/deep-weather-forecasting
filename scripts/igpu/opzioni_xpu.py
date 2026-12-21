"""Leve dell'addestramento sulla iGPU, con i valori collaudati su A27 (20/12/2026) come predefiniti.

Ogni leva si cambia con la variabile d'ambiente omonima in maiuscolo o con il file ztemp/<nome>.txt,
che vince: si legge a ogni tentativo, quindi si cambia senza riavviare il lanciatore.

- `diagnosi_xpu`: voci di diagnosi_xpu.py; `serializza` evita le cadute del driver;
- `passi_parziale_xpu`: uno snapshot a meta' epoca ogni tanti passi (il progetto ne fa uno ogni
  256);
- `anticipo_xpu`: `attivo` o `spento`, la lettura anticipata di anticipo_xpu.py (13,6 -> 11,6 s a
  passo).
"""

from __future__ import annotations

import os
from pathlib import Path

CARTELLA = Path(__file__).resolve().parents[2] / "ztemp"
PREDEFINITE = {
    "diagnosi_xpu": "serializza",
    "passi_parziale_xpu": "64",
    "anticipo_xpu": "attivo",
}


def opzione(nome: str) -> str:
    """Il valore della leva `nome`: file in ztemp, poi ambiente, poi predefinito."""
    file = CARTELLA / f"{nome}.txt"
    if file.exists():
        return file.read_text(encoding="utf-8-sig").strip()
    return os.environ.get(nome.upper(), PREDEFINITE[nome]).strip()
