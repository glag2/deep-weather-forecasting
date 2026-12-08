"""Retro-previsioni di H con la catena operativa di P, salvate fuori dall'archivio di P.

Esegue `scripts/previsione_operativa.py` (congelato, non modificato) per ogni emissione delle
00 UTC fra `--da` e `--a`, con la cartella d'uscita spostata in
`datasets/previsioni_retrospettive/`: servono al confronto con IFS della presentazione, su giorni
che nessun addestramento ha visto. Gli ingressi sono quelli archiviati, quindi a volte piu'
completi di quelli disponibili in tempo reale; le emissioni gia' calcolate si saltano.

Uso:
    python scripts/presentazione/retroprevisioni.py --da 2026-10-06 --a 2026-11-19
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_OPERATIVO = PROJECT_ROOT / "scripts" / "previsione_operativa.py"
CARTELLA_RETROSPETTIVE = PROJECT_ROOT / "datasets" / "previsioni_retrospettive"


def carica_previsione_operativa() -> ModuleType:
    """Il modulo della previsione operativa con l'uscita deviata fuori dall'archivio di P."""
    specifica = importlib.util.spec_from_file_location("previsione_operativa", SCRIPT_OPERATIVO)
    if specifica is None or specifica.loader is None:
        raise SystemExit(f"impossibile caricare {SCRIPT_OPERATIVO}")
    modulo = importlib.util.module_from_spec(specifica)
    specifica.loader.exec_module(modulo)
    modulo.CARTELLA_USCITA = CARTELLA_RETROSPETTIVE
    return modulo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/h_6h_5g_finale.yaml"))
    parser.add_argument("--da", type=date.fromisoformat, required=True)
    parser.add_argument("--a", type=date.fromisoformat, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.a < args.da:
        raise SystemExit("--a precede --da")

    CARTELLA_RETROSPETTIVE.mkdir(parents=True, exist_ok=True)
    modulo = carica_previsione_operativa()
    # Per convenzione del progetto il nome della config coincide con `models_subdir`.
    modello = args.config.stem
    fallite = []
    giorno = args.da
    while giorno <= args.a:
        uscita = CARTELLA_RETROSPETTIVE / f"{giorno:%Y%m%d}00_{modello}.csv"
        if uscita.exists():
            print(f"{giorno}: gia' calcolata", flush=True)
        else:
            sys.argv = [
                str(SCRIPT_OPERATIVO),
                "--config",
                str(args.config),
                "--emissione",
                f"{giorno:%Y-%m-%d}T00",
                "--threads",
                str(args.threads),
            ]
            try:
                modulo.main()
                print(f"{giorno}: fatta", flush=True)
            except SystemExit as errore:
                if errore.code not in (None, 0):
                    fallite.append(giorno)
                    print(f"{giorno}: fermata ({errore})", flush=True)
            except Exception:
                fallite.append(giorno)
                traceback.print_exc()
            gc.collect()
        giorno += timedelta(days=1)
    print(f"fine: {len(fallite)} emissioni fallite {[str(giorno) for giorno in fallite]}")


if __name__ == "__main__":
    main()
