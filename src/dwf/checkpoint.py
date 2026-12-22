"""Persistenza sicura dello stato necessario a riprendere un addestramento."""

from __future__ import annotations

import io
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dwf.persistence import PersistenceError, contenuti_della_generazione, salva_generazione

STATE_ARRAYS_NAME = "training_state.npz"
STATE_METADATA_NAME = "training_state.json"


class CheckpointError(RuntimeError):
    """Errore nella lettura o scrittura dello stato di training."""


def _encode(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, torch.Tensor):
        key = f"array_{len(arrays):06d}"
        arrays[key] = value.detach().cpu().numpy().copy()
        return {"kind": "tensor", "array": key}
    if isinstance(value, np.ndarray):
        key = f"array_{len(arrays):06d}"
        arrays[key] = np.asarray(value).copy()
        return {"kind": "ndarray", "array": key}
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": [[_encode(key, arrays), _encode(item, arrays)] for key, item in value.items()],
        }
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_encode(item, arrays) for item in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_encode(item, arrays) for item in value]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    raise CheckpointError(f"Tipo non serializzabile nello stato di training: {type(value)!r}")


def _decode(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if not isinstance(value, dict) or "kind" not in value:
        return value
    kind = value["kind"]
    if kind == "tensor":
        return torch.from_numpy(np.array(arrays[value["array"]], copy=True))
    if kind == "ndarray":
        return np.array(arrays[value["array"]], copy=True)
    if kind == "dict":
        return {_decode(key, arrays): _decode(item, arrays) for key, item in value["items"]}
    if kind == "tuple":
        return tuple(_decode(item, arrays) for item in value["items"])
    if kind == "list":
        return [_decode(item, arrays) for item in value["items"]]
    raise CheckpointError(f"Tipo serializzato sconosciuto: {kind!r}")


def _xpu(dispositivo: torch.device | None) -> bool:
    """`dispositivo` e' una XPU utilizzabile? Solo allora se ne salva e ripristina il generatore."""
    return (
        dispositivo is not None
        and dispositivo.type == "xpu"
        and hasattr(torch, "xpu")
        and torch.xpu.is_available()
    )


def contenuti_dello_stato(
    *,
    epoch: int,
    best_epoch: int,
    best_val_loss: float | None,
    history: list[dict[str, Any]],
    completed: bool,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    media: Any,
    dispositivo: torch.device | None = None,
    aggiunte: dict[str, Any] | None = None,
) -> dict[str, bytes]:
    """I due file dello stato runtime in byte, per una generazione di `dwf.persistence`.

    Con `dispositivo` XPU c'e' anche il suo generatore; `aggiunte` sono voci in coda al JSON.
    `best_val_loss` None negli snapshot prima di una validazione: epoca 0 o perdita cambiata.
    """
    arrays: dict[str, np.ndarray] = {}
    runtime = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "media": (
            {"ombra": media.state_dict(), "passi": media.passi, "decay": media.decay}
            if media is not None
            else None
        ),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    if _xpu(dispositivo):
        runtime["xpu_rng"] = torch.xpu.get_rng_state(dispositivo)
    payload = {
        "version": 1,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "completed": completed,
        "runtime": _encode(runtime, arrays),
    } | (aggiunte or {})
    return _in_byte(payload, arrays)


def contenuti_dello_stato_letto(stato: dict[str, Any]) -> dict[str, bytes]:
    """I due file di uno stato di `load_training_state`, per riscriverlo dopo una modifica."""
    arrays: dict[str, np.ndarray] = {}
    return _in_byte(stato | {"runtime": _encode(stato["runtime"], arrays)}, arrays)


def _in_byte(payload: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, bytes]:
    archive = io.BytesIO()
    np.savez(archive, **arrays)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    return {
        STATE_ARRAYS_NAME: archive.getvalue(),
        # A capo del sistema, come quando il JSON si scriveva in modo testo.
        STATE_METADATA_NAME: text.replace("\n", os.linesep).encode("utf-8"),
    }


def save_training_state(
    directory: Path,
    *,
    epoch: int,
    best_epoch: int,
    best_val_loss: float,
    history: list[dict[str, Any]],
    completed: bool,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    media: Any,
    dispositivo: torch.device | None = None,
) -> None:
    """Salva lo stato runtime senza usare pickle, in una generazione (`salva_generazione`)."""
    salva_generazione(
        directory,
        contenuti_dello_stato(
            epoch=epoch,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            history=history,
            completed=completed,
            optimizer=optimizer,
            scheduler=scheduler,
            media=media,
            dispositivo=dispositivo,
        ),
    )


def load_training_state(directory: Path) -> dict[str, Any]:
    """Carica lo stato runtime verificando i tipi degli array."""
    metadata_path = directory / STATE_METADATA_NAME
    arrays_path = directory / STATE_ARRAYS_NAME
    try:
        # I due file della stessa generazione, verificati; assenti per lo stato scritto prima.
        verificati = contenuti_della_generazione(
            directory, (STATE_METADATA_NAME, STATE_ARRAYS_NAME)
        )
    except PersistenceError as error:
        raise CheckpointError(f"Stato di training non valido in {directory}: {error}") from error
    metadata_bytes = verificati.get(STATE_METADATA_NAME)
    arrays_bytes = verificati.get(STATE_ARRAYS_NAME)
    if (metadata_bytes is None and not metadata_path.exists()) or (
        arrays_bytes is None and not arrays_path.exists()
    ):
        raise CheckpointError(f"Stato di training incompleto in {directory}")
    try:
        payload = json.loads(
            metadata_path.read_text(encoding="utf-8") if metadata_bytes is None else metadata_bytes
        )
        with np.load(
            arrays_path if arrays_bytes is None else io.BytesIO(arrays_bytes), allow_pickle=False
        ) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        payload["runtime"] = _decode(payload["runtime"], arrays)
        return payload
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise CheckpointError(f"Stato di training illeggibile in {directory}: {error}") from error


def restore_training_state(
    payload: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    media: Any,
    dispositivo: torch.device | None = None,
) -> None:
    """Ripristina ottimizzatore, scheduler, EMA e generatori casuali."""
    runtime = payload["runtime"]
    optimizer.load_state_dict(runtime["optimizer"])
    if scheduler is not None:
        saved_scheduler = runtime["scheduler"]
        if saved_scheduler is None:
            raise CheckpointError("Lo snapshot non contiene lo stato dello scheduler")
        scheduler.load_state_dict(saved_scheduler)
    elif runtime["scheduler"] is not None:
        raise CheckpointError("La configurazione corrente non usa lo scheduler dello snapshot")
    if media is not None:
        saved_media = runtime["media"]
        if saved_media is None:
            raise CheckpointError("Lo snapshot non contiene lo stato EMA")
        media.ombra = {nome: valore.clone() for nome, valore in saved_media["ombra"].items()}
        media.passi = int(saved_media["passi"])
    elif runtime["media"] is not None:
        raise CheckpointError("La configurazione corrente non usa EMA nello snapshot")
    ripristina_generatori(runtime, dispositivo)


def ripristina_generatori(runtime: dict[str, Any], dispositivo: torch.device | None = None) -> None:
    """Generatori di torch, NumPy e Python come nello stato; quello della XPU se lo stato lo ha
    e `dispositivo` e' una XPU (gli stati salvati prima non lo hanno: resta com'e')."""
    torch.set_rng_state(runtime["torch_rng"])
    np.random.set_state(runtime["numpy_rng"])
    random.setstate(runtime["python_rng"])
    stato_xpu = runtime.get("xpu_rng")
    if stato_xpu is not None and _xpu(dispositivo):
        torch.xpu.set_rng_state(stato_xpu, dispositivo)


__all__ = [
    "STATE_ARRAYS_NAME",
    "STATE_METADATA_NAME",
    "CheckpointError",
    "contenuti_dello_stato",
    "contenuti_dello_stato_letto",
    "load_training_state",
    "restore_training_state",
    "ripristina_generatori",
    "save_training_state",
]
