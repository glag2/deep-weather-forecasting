"""Addestramento su iGPU Intel senza FP64 (Iris Xe, Tiger Lake): ripiego su CPU delle operazioni
che il driver rifiuta o sbaglia, senza toccare il resto del codice.

Con `torch 2.13.0+xpu` su Xe-LP (device 0x9A49, `has_fp64` falso) due famiglie di kernel non vanno:

- le conversioni fra tipi (`_to_copy`, alcune `pow`/`add` con cast) contengono istruzioni FP64 e
  il driver ne rifiuta il lancio con `UR_RESULT_ERROR_INVALID_ARGUMENT` (pytorch #153996, chiuso
  "not planned"; l'emulazione FP64 del compilatore non basta);
- i kernel `_foreach_*` danno risultati sbagliati senza errore (`_foreach_norm` fuori di un
  fattore 2 o radice di 2) o perdono il device.

`RipiegoConversioni` prova ogni operazione sulla XPU e, se il driver la rifiuta, la rifa' su CPU
e riporta il risultato sulla XPU; la firma fallita si ricorda, cosi' il tentativo non si ripete.
Le `_foreach_*` vanno sempre su CPU. `disattiva_foreach_xpu` fa usare a ottimizzatori e
`clip_grad_norm_` il percorso per singolo tensore, che resta sulla XPU: va chiamata prima di
creare l'ottimizzatore. Misure e limiti in `agent/research/2026-12-09_igpu_iris_xe.md`.
"""

from __future__ import annotations

import sys
from collections import Counter
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

# Solo INVALID_ARGUMENT indica un kernel con istruzioni FP64 rifiutato dal driver Xe-LP.
# UR_RESULT_ERROR_UNKNOWN e DEVICE_LOST sono errori di memoria/contesto e non vanno mascherati.
ERRORI_DRIVER = ("UR_RESULT_ERROR_INVALID_ARGUMENT",)
PREFISSI_SEMPRE_CPU = ("aten._foreach_",)


def _firma(valore: object) -> object:
    """Tipo e device di un argomento: a parita' di firma un'operazione fallisce allo stesso modo."""
    if isinstance(valore, torch.Tensor):
        return (valore.dtype, valore.device.type)
    if isinstance(valore, (list, tuple)):
        return tuple(_firma(elemento) for elemento in valore)
    if isinstance(valore, torch.dtype):
        return valore
    return None


class RipiegoConversioni(TorchDispatchMode):
    """Modo di dispatch che esegue su CPU le operazioni che la iGPU rifiuta (vedi il modulo)."""

    def __init__(self, prefissi_sempre_cpu: tuple[str, ...] = PREFISSI_SEMPRE_CPU) -> None:
        super().__init__()
        self.prefissi_sempre_cpu = prefissi_sempre_cpu
        self.firme_fallite: set[object] = set()
        self.ripieghi: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(func.overloadpacket).startswith(self.prefissi_sempre_cpu):
            return self._su_cpu(func, args, kwargs)
        chiave = (
            func,
            _firma(args),
            tuple(sorted((nome, _firma(v)) for nome, v in kwargs.items())),
        )
        if chiave not in self.firme_fallite:
            try:
                return func(*args, **kwargs)
            except RuntimeError as errore:
                if not any(testo in str(errore) for testo in ERRORI_DRIVER):
                    raise
                self.firme_fallite.add(chiave)
        return self._su_cpu(func, args, kwargs)

    def _su_cpu(self, func, args: tuple, kwargs: dict[str, Any]):
        self.ripieghi[str(func)] += 1
        tensori_xpu = [
            valore
            for valore in tree_leaves((args, kwargs))
            if isinstance(valore, torch.Tensor) and valore.device.type == "xpu"
        ]
        richiesto = kwargs.get("device")
        if richiesto is not None:
            destinazione: torch.device | None = torch.device(richiesto)
        else:
            destinazione = tensori_xpu[0].device if tensori_xpu else None

        def a_cpu(valore: object) -> object:
            if isinstance(valore, torch.Tensor) and valore.device.type == "xpu":
                return valore.cpu()
            return valore

        args_cpu = tree_map(a_cpu, args)
        kwargs_cpu = tree_map(a_cpu, kwargs)
        if "device" in kwargs_cpu:
            kwargs_cpu["device"] = torch.device("cpu")
        risultato = func(*args_cpu, **kwargs_cpu)

        # Argomenti modificati sul posto: il valore calcolato su CPU torna nel tensore originale,
        # che resta quello restituito (le operazioni `_` restituiscono il proprio argomento).
        originali: dict[int, torch.Tensor] = {}
        for indice, argomento in enumerate(func._schema.arguments):
            if argomento.alias_info is None or not argomento.alias_info.is_write:
                continue
            if indice < len(args):
                originale, copia = args[indice], args_cpu[indice]
            else:
                originale, copia = kwargs.get(argomento.name), kwargs_cpu.get(argomento.name)
            coppie = (
                list(zip(originale, copia, strict=True))
                if isinstance(originale, (list, tuple))
                else [(originale, copia)]
            )
            for tensore_originale, tensore_copia in coppie:
                if (
                    isinstance(tensore_originale, torch.Tensor)
                    and tensore_originale is not tensore_copia
                ):
                    tensore_originale.copy_(tensore_copia)
                    originali[id(tensore_copia)] = tensore_originale

        def a_destinazione(valore: object) -> object:
            if not isinstance(valore, torch.Tensor):
                return valore
            if id(valore) in originali:
                return originali[id(valore)]
            if destinazione is not None and valore.device != destinazione:
                return valore.to(destinazione)
            return valore

        return tree_map(a_destinazione, risultato)


def xpu_senza_fp64() -> bool:
    """Vero se c'e' una XPU e non ha FP64: la iGPU che ha bisogno del ripiego."""
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    return not torch.xpu.get_device_properties().has_fp64


def disattiva_foreach_xpu() -> None:
    """Fa usare a ottimizzatori e `clip_grad_norm_` il percorso per singolo tensore sulla XPU.

    I kernel `_foreach_*` sbagliano sulla iGPU; le stesse operazioni tensore per tensore restano
    sulla XPU senza copie verso la CPU. Sugli altri device non cambia nulla.
    """
    import torch.nn.utils.clip_grad as modulo_clip
    import torch.optim.optimizer as modulo_ottimizzatore
    import torch.utils._foreach_utils as utilita_foreach

    supporto_originale = utilita_foreach._device_has_foreach_support
    supporto_tensori_originale = utilita_foreach._has_foreach_support
    default_originale = modulo_ottimizzatore._default_to_fused_or_foreach

    def supporto(device) -> bool:
        return False if torch.device(device).type == "xpu" else supporto_originale(device)

    def supporto_tensori(tensori, device) -> bool:
        return (
            False
            if torch.device(device).type == "xpu"
            else supporto_tensori_originale(tensori, device)
        )

    def default(params, differentiable, use_fused=False):
        if any(
            isinstance(parametro, torch.Tensor) and parametro.device.type == "xpu"
            for parametro in params
        ):
            return False, False
        return default_originale(params, differentiable, use_fused)

    utilita_foreach._device_has_foreach_support = supporto
    modulo_clip._device_has_foreach_support = supporto
    modulo_clip._has_foreach_support = supporto_tensori
    modulo_ottimizzatore._default_to_fused_or_foreach = default
    # I moduli degli ottimizzatori hanno importato la funzione per nome: va sostituita anche li'.
    for nome in ("adam", "adamw", "sgd"):
        modulo = sys.modules.get(f"torch.optim.{nome}")
        if modulo is not None and hasattr(modulo, "_default_to_fused_or_foreach"):
            modulo._default_to_fused_or_foreach = default
