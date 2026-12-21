"""Diagnosi delle cadute della iGPU (UR_RESULT_ERROR_DEVICE_LOST / UNKNOWN), 20/12.

Le cadute emergono alla copia di un lotto, il primo punto in cui si aspetta la iGPU: il guasto e' in
un'operazione precedente, ancora in coda. Voci dell'opzione `diagnosi_xpu` (opzioni_xpu.py), una per
riga o separate da virgole; `nessuna` le spegne:

- `serializza`: UR_L0_SERIALIZE=2, ogni chiamata al driver aspetta la fine dei comandi inviati;
  l'errore emerge nell'operazione che fallisce. Se con questa le cadute spariscono, il difetto
  dipende dalla sovrapposizione dei comandi (una corsa nel runtime o nel driver), non da un calcolo
  preciso. E' la predefinita: con questa le cadute sono cessate (20/12), senza un costo misurabile;
- `serializza1`: UR_L0_SERIALIZE=1, le chiamate al driver passano una alla volta (anche da thread
  diversi) ma non aspettano la fine dei comandi;
- `log`: messaggi di errore dell'adattatore Level Zero su stderr (UR_LOG_LEVEL_ZERO);
- `registra`: le ultime operazioni di PyTorch (nome, forme, modulo della rete, fase, nodo di
  autograd), ciascuna segnata `in corso` prima e `fatta` dopo; alla caduta vanno in
  ztemp/log/diagnosi_xpu_<ora>.txt con memoria dell'allocatore e del sistema.

`imposta_ambiente()` va chiamata prima di importare torch, `attiva()` dopo.
"""

from __future__ import annotations

import collections
import ctypes
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from opzioni_xpu import opzione

RADICE = Path(__file__).resolve().parents[2]
CARTELLA_LOG = RADICE / "ztemp" / "log"
ULTIME = 400


def voci() -> set[str]:
    scritte = opzione("diagnosi_xpu").replace(",", "\n").splitlines()
    return {voce.strip() for voce in scritte if voce.strip()} - {"nessuna"}


def imposta_ambiente() -> set[str]:
    attive = voci()
    if "serializza" in attive:
        os.environ["UR_L0_SERIALIZE"] = "2"
    elif "serializza1" in attive:
        # Solo un lucchetto attorno alle chiamate al driver, senza aspettare la fine dei comandi.
        os.environ["UR_L0_SERIALIZE"] = "1"
    if "log" in attive:
        os.environ["UR_LOG_LEVEL_ZERO"] = "level:error;flush:error;output:stderr"
    if attive:
        print(f"[diagnosi] voci attive: {', '.join(sorted(attive))}", file=sys.stderr, flush=True)
    return attive


# --- registratore ---------------------------------------------------------------------------------

_registro: collections.deque[list[Any]] = collections.deque(maxlen=ULTIME)
_moduli: list[str] = []
_nomi_moduli: dict[int, str] = {}
_fase = {"ottimizzatore": False}
_conteggio = {"operazioni": 0, "passi_ottimizzatore": 0}
_inizio = time.perf_counter()


_radici: set[int] = set()


def _nome_modulo(modulo: Any) -> str:
    nome = _nomi_moduli.get(id(modulo))
    if nome is None:
        # Un modulo mai visto che parte a pila vuota e' una radice (la rete, il criterio): se ne
        # mappano tutti i sottomoduli.
        if not _moduli:
            _radici.add(id(modulo))
            for sotto, figlio in modulo.named_modules():
                _nomi_moduli.setdefault(id(figlio), sotto or type(modulo).__name__)
        nome = _nomi_moduli.get(id(modulo), type(modulo).__name__)
    return nome


def _prima(modulo: Any, *_: Any) -> None:
    # Il ricalcolo di `checkpoint` si interrompe a meta' senza le uscite dai moduli: la pila si
    # riparte da capo a ogni radice.
    if id(modulo) in _radici:
        _moduli.clear()
    _moduli.append(_nome_modulo(modulo))


def _dopo(modulo: Any, *_: Any) -> None:
    if _moduli:
        _moduli.pop()


def _forme(argomenti: tuple[Any, ...]) -> str:
    import torch

    parti = []
    for valore in argomenti[:4]:
        if isinstance(valore, torch.Tensor):
            parti.append(
                f"{tuple(valore.shape)}:{str(valore.dtype).removeprefix('torch.')}"
                f":{valore.device.type}"
            )
        elif isinstance(valore, (list, tuple)) and valore and isinstance(valore[0], torch.Tensor):
            parti.append(f"[{len(valore)} tensori]")
    return " ".join(parti)


def _fase_corrente() -> tuple[str, str]:
    import torch

    if _fase["ottimizzatore"]:
        return "ottimizzatore", ""
    nodo = torch._C._current_autograd_node()
    if nodo is not None:
        return "indietro", nodo.name()
    return ("avanti" if torch.is_grad_enabled() else "valutazione"), ""


def _crea_modo() -> Any:
    from torch.utils._python_dispatch import TorchDispatchMode

    class Registratore(TorchDispatchMode):
        def __torch_dispatch__(
            self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None
        ) -> Any:
            fase, nodo = _fase_corrente()
            voce = [
                time.perf_counter() - _inizio,
                "in corso",
                fase,
                nodo,
                _moduli[-1] if _moduli else "",
                str(func),
                _forme(args),
                _conteggio["passi_ottimizzatore"],
            ]
            _registro.append(voce)
            _conteggio["operazioni"] += 1
            risultato = func(*args, **(kwargs or {}))
            voce[1] = "fatta"
            return risultato

    return Registratore()


def attiva(attive: set[str]) -> None:
    if "registra" not in attive:
        return
    import torch
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    torch.nn.modules.module.register_module_forward_pre_hook(_prima)
    torch.nn.modules.module.register_module_forward_hook(_dopo)

    def prima_passo(*_: Any) -> None:
        _fase["ottimizzatore"] = True

    def dopo_passo(*_: Any) -> None:
        _fase["ottimizzatore"] = False
        _conteggio["passi_ottimizzatore"] += 1

    register_optimizer_step_pre_hook(prima_passo)
    register_optimizer_step_post_hook(dopo_passo)
    _crea_modo().__enter__()  # resta attivo per tutto il processo, nel thread che addestra
    print("[diagnosi] registratore delle operazioni attivo", file=sys.stderr, flush=True)


class _Memoria(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def scarica(errore: BaseException, attive: set[str]) -> None:
    """Scrive il registro alla caduta; non solleva mai."""
    try:
        import torch

        CARTELLA_LOG.mkdir(parents=True, exist_ok=True)
        file = CARTELLA_LOG / f"diagnosi_xpu_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        memoria = _Memoria()
        memoria.dwLength = ctypes.sizeof(_Memoria)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memoria))
        righe = [
            f"caduta alle {time.strftime('%H:%M:%S')}, voci {sorted(attive)}",
            f"errore: {type(errore).__name__}: {errore}",
            f"operazioni registrate {_conteggio['operazioni']}, "
            f"passi dell'ottimizzatore {_conteggio['passi_ottimizzatore']}",
            f"RAM disponibile {memoria.ullAvailPhys / 2**30:.2f} GiB "
            f"su {memoria.ullTotalPhys / 2**30:.2f}, "
            f"impegno disponibile {memoria.ullAvailPageFile / 2**30:.2f} GiB",
        ]
        try:
            righe.append(
                f"allocatore xpu: allocata {torch.xpu.memory_allocated() / 2**30:.2f} GiB, "
                f"riservata {torch.xpu.memory_reserved() / 2**30:.2f}, "
                f"picco {torch.xpu.max_memory_allocated() / 2**30:.2f}"
            )
        except Exception as altro:
            righe.append(f"allocatore xpu illeggibile: {altro!r}")
        righe.append("moduli aperti: " + " > ".join(_moduli))
        righe.append("")
        righe.append(
            "secondi  stato     fase           passo  modulo | operazione | forme | nodo autograd"
        )
        for istante, stato, fase, nodo, modulo, operazione, forme, passo in _registro:
            righe.append(
                f"{istante:9.3f} {stato:9s} {fase:14s} {passo:5d}  "
                f"{modulo} | {operazione} | {forme} | {nodo}"
            )
        righe.append("")
        righe.append("".join(traceback.format_exception(errore)))
        file.write_text("\n".join(righe), encoding="utf-8")
        print(f"[diagnosi] registro della caduta in {file}", file=sys.stderr, flush=True)
    except Exception as fallito:
        print(f"[diagnosi] registro non scritto: {fallito!r}", file=sys.stderr, flush=True)
