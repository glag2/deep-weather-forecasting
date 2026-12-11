"""Caricato da Python all'avvio quando questa cartella e' in PYTHONPATH.

Attiva il rallentamento dinamico delle letture di rete solo se DWF_PRECEDENZA_RETE e' impostata;
un errore qui non deve mai impedire al processo di partire.
"""

import os

if os.environ.get("DWF_PRECEDENZA_RETE"):
    try:
        import dwf_ritmo_rete

        dwf_ritmo_rete.installa_da_ambiente()
    except Exception as eccezione:
        import sys

        print(f"[ritmo_rete] non attivato: {eccezione}", file=sys.stderr)
