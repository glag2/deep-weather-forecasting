"""Avvia scripts/train_model.py invariato sulla iGPU con un tetto all'allocatore XPU di PyTorch.

Senza tetto l'allocatore crede di avere 6,99 GiB e allarga la sua cache (in validazione fino a
5,33 GiB riservati con 1,3-1,7 allocati), ma Windows concede alla memoria condivisa della iGPU
meta' della RAM, da dividere con il driver (~1 GB) e con gli altri programmi (~1,3 GB): la iGPU
cade con UR_RESULT_ERROR_UNKNOWN o DEVICE_LOST. Con il tetto, arrivato al limite libera la cache e
riprova; i calcoli non cambiano (stesse perdite della CPU sulla prova da 16 campioni, 19/12).

Variabili: FRAZIONE_XPU (frazione della memoria del device, predefinita 0.69 = 4,82 GiB, sopra il
picco allocato misurato di 4,52), OSSERVA_XPU_SECONDI (statistiche dell'allocatore su stderr, 0 =
no), RIPRESE_FINI_XPU (0 = spente). Le altre leve (diagnosi, snapshot a meta' epoca, lettura
anticipata) e i loro valori collaudati sono in opzioni_xpu.py.
"""

import os
import runpy
import sys
import threading
import time
from pathlib import Path

# Come train_model.py, prima di importare torch.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import diagnosi_xpu
from opzioni_xpu import opzione

voci_diagnosi = diagnosi_xpu.imposta_ambiente()
import torch  # noqa: E402

RADICE = Path(__file__).resolve().parents[2]
frazione = float(os.environ.get("FRAZIONE_XPU", "0.69"))
intervallo = float(os.environ.get("OSSERVA_XPU_SECONDI", "0"))

torch.xpu.set_per_process_memory_fraction(frazione)
totale = torch.xpu.get_device_properties().total_memory
print(
    f"[xpu] tetto allocatore {frazione * totale / 2**30:.2f} GiB su {totale / 2**30:.2f}",
    file=sys.stderr,
    flush=True,
)


def osserva() -> None:
    # Legge soltanto i contatori dell'allocatore: nessuna operazione sul device da questo thread.
    while True:
        time.sleep(intervallo)
        print(
            f"[xpu {time.strftime('%H:%M:%S')}] "
            f"allocata {torch.xpu.memory_allocated() / 2**30:.2f} "
            f"riservata {torch.xpu.memory_reserved() / 2**30:.2f} "
            f"picco allocata {torch.xpu.max_memory_allocated() / 2**30:.2f} "
            f"picco riservata {torch.xpu.max_memory_reserved() / 2**30:.2f}",
            file=sys.stderr,
            flush=True,
        )


import dwf.train  # noqa: E402  (lo stesso modulo che usera' train_model.py)

dwf.train.PASSI_PARZIALE = int(opzione("passi_parziale_xpu"))
print(
    f"[xpu] snapshot a meta' epoca ogni {dwf.train.PASSI_PARZIALE} passi",
    file=sys.stderr,
    flush=True,
)

anticipo = opzione("anticipo_xpu") != "spento"
if anticipo:
    import anticipo_xpu  # prima di riprese_fini_xpu.attiva(): ne legge la firma di run_epoch

if os.environ.get("RIPRESE_FINI_XPU", "1") != "0":
    # Fine addestramento e validazione riprendibili (riprese_fini_xpu.py): la
    # validazione intera non sta fra due cadute del driver.
    import riprese_fini_xpu  # questa cartella e' ancora sys.path[0]

    riprese_fini_xpu.attiva()
if anticipo:
    anticipo_xpu.attiva()  # per ultimo: e' l'involucro esterno, vede il loader intero

if intervallo > 0:
    threading.Thread(target=osserva, name="osservatore_xpu", daemon=True).start()
script = RADICE / "scripts" / "train_model.py"
sys.argv = [str(script), *sys.argv[1:]]
sys.path[0] = str(script.parent)  # come se lo script fosse lanciato direttamente
diagnosi_xpu.attiva(voci_diagnosi)
try:
    runpy.run_path(str(script), run_name="__main__")
except BaseException as errore:
    if voci_diagnosi and not isinstance(errore, SystemExit):
        diagnosi_xpu.scarica(errore, voci_diagnosi)
    raise
