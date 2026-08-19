"""Elenca le corse salvate sotto `models/`, con le scelte che le hanno prodotte.

A che serve. Dopo una notte di bracci sperimentali ci sono cinque cartelle e cinque
`metrics.parquet` che dicono tutti `dwf, fold 0`. La domanda che si fa e' sempre la stessa,
quale peso ha prodotto quale numero, e finora l'unica risposta era fidarsi del nome della
cartella. Questo comando la risponde leggendo `metadata.json`, che dalla tracciatura in poi
contiene la configurazione risolta di ogni corsa.

Uso:
    python scripts/elenca_corse.py                      elenco compatto
    python scripts/elenca_corse.py --dettaglio          con i pesi della perdita per ciascuna
    python scripts/elenca_corse.py --confronta          solo cio' che differisce fra le corse
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dwf.provenienza import CHIAVE_PROVENIENZA, riassunto_provenienza

RADICE = Path(__file__).resolve().parents[1]


def corse_salvate(radice_modelli: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Ogni cartella che contiene un `metadata.json` leggibile, in ordine di percorso."""
    trovate: list[tuple[Path, dict[str, Any]]] = []
    for percorso in sorted(radice_modelli.rglob("metadata.json")):
        try:
            trovate.append((percorso.parent, json.loads(percorso.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError) as errore:
            print(f"  ! {percorso.parent} illeggibile: {errore}")
    return trovate


def metrica_principale(cartella: Path) -> str:
    """L'errore quadratico a +24 ore, se la valutazione e' stata prodotta.

    La scadenza 2 e' la terza, cioe' +24 ore esatte per ogni fase: le altre scadenze non hanno
    un orizzonte fisso, quindi non sarebbero confrontabili fra corse.
    """
    percorso = cartella / "metrics.parquet"
    if not percorso.exists():
        return "non valutata"
    try:
        import polars as pl

        dati = pl.read_parquet(percorso).filter(
            (pl.col("variable") == "t2m")
            & (pl.col("metric") == "rmse_celsius")
            & (pl.col("month") == -1)
            & (pl.col("lead_slot") == 2)
            & (pl.col("model") == "dwf")
        )
    # Un parquet corrotto di una corsa non deve impedire di elencare le altre.
    except Exception as errore:
        return f"illeggibile ({type(errore).__name__})"
    if dati.height == 0:
        return "senza la scadenza +24 h"
    return f"{dati['value'][0]:.4f} gradi a +24 h"


def _pesi_di(metadati: dict[str, Any]) -> dict[str, Any]:
    blocco = metadati.get(CHIAVE_PROVENIENZA)
    if not isinstance(blocco, dict):
        return {}
    return (blocco.get("addestramento") or {}).get("loss_weights") or {}


def stampa_elenco(corse: list[tuple[Path, dict[str, Any]]], dettaglio: bool) -> None:
    for cartella, metadati in corse:
        blocco = metadati.get(CHIAVE_PROVENIENZA)
        impronta = "—"
        if isinstance(blocco, dict):
            impronta = str(blocco.get("impronta_configurazione", "—"))[:12]
        print()
        print(f"{cartella.relative_to(RADICE)}")
        print(f"   impronta      {impronta}")
        print(f"   canali        {metadati.get('in_channels', '?')}")
        print(f"   architettura  {metadati.get('architecture', '?')}")
        print(f"   epoca scelta  {metadati.get('epoch', '?')}  "
              f"(perdita di validazione {metadati.get('val_loss', float('nan')):.4f})")
        print(f"   risultato     {metrica_principale(cartella)}")
        if dettaglio:
            for riga in riassunto_provenienza(metadati):
                print(f"   {riga}")


def stampa_confronto(corse: list[tuple[Path, dict[str, Any]]]) -> None:
    """Solo i pesi che differiscono fra le corse: e' cio' che distingue un braccio dall'altro."""
    tracciate = [(c, _pesi_di(m)) for c, m in corse if _pesi_di(m)]
    if len(tracciate) < 2:
        print()
        print("Servono almeno due corse con la provenienza registrata per un confronto.")
        print("Le corse anteriori alla tracciatura non dichiarano i loro pesi.")
        return

    nomi: list[str] = []
    for _, pesi in tracciate:
        for nome in pesi:
            if nome not in nomi:
                nomi.append(nome)

    differenti = [
        nome
        for nome in nomi
        if len({json.dumps(pesi.get(nome), sort_keys=True) for _, pesi in tracciate}) > 1
    ]
    if not differenti:
        print()
        print("Tutte le corse tracciate hanno gli stessi pesi della perdita.")
        return

    print()
    etichette = [c.name if c.name != "fold_00" else c.parent.name for c, _ in tracciate]
    largh = max(len(n) for n in differenti) + 2
    print("peso".ljust(largh) + "  ".join(e.rjust(14) for e in etichette))
    for nome in differenti:
        valori = [json.dumps(p.get(nome), sort_keys=True) for _, p in tracciate]
        print(nome.ljust(largh) + "  ".join(v.rjust(14) for v in valori))


def main() -> None:
    analizzatore = argparse.ArgumentParser(description=__doc__)
    analizzatore.add_argument("--models-dir", type=Path, default=RADICE / "models")
    analizzatore.add_argument("--dettaglio", action="store_true")
    analizzatore.add_argument("--confronta", action="store_true")
    argomenti = analizzatore.parse_args()

    if not argomenti.models_dir.exists():
        print(f"Cartella dei modelli assente: {argomenti.models_dir}")
        return

    corse = corse_salvate(argomenti.models_dir)
    print(f"Corse trovate in {argomenti.models_dir.relative_to(RADICE)}: {len(corse)}")
    senza = sum(1 for _, m in corse if not isinstance(m.get(CHIAVE_PROVENIENZA), dict))
    if senza:
        print(f"Di queste, {senza} senza provenienza registrata (anteriori alla tracciatura): "
              f"per loro i pesi non sono ricostruibili dagli artefatti.")

    if argomenti.confronta:
        stampa_confronto(corse)
    else:
        stampa_elenco(corse, argomenti.dettaglio)


if __name__ == "__main__":
    main()
