"""Contratto d'installazione: script dichiarati, import dell'addestramento, dipendenze di base."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import tomllib
from pathlib import Path

import pytest

RADICE = Path(__file__).resolve().parents[1]
TRAIN_MODEL = RADICE / "scripts" / "train_model.py"


def _progetto() -> dict:
    with (RADICE / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]


def _modulo_esiste(nome: str) -> bool:
    try:
        return importlib.util.find_spec(nome) is not None
    except ModuleNotFoundError:
        return False


def _nome_del_requisito(requisito: str) -> str:
    """Nome normalizzato (PEP 503) del pacchetto di un requisito PEP 508."""
    nome = re.match(r"[A-Za-z0-9._-]+", requisito).group()
    return re.sub(r"[-_.]+", "-", nome).lower()


def _import_incondizionati(percorso: Path) -> list[str]:
    """Moduli importati al livello del modulo, quindi a ogni avvio dello script."""
    moduli = []
    for nodo in ast.parse(percorso.read_text(encoding="utf-8")).body:
        if isinstance(nodo, ast.Import):
            moduli.extend(alias.name for alias in nodo.names)
        elif isinstance(nodo, ast.ImportFrom) and nodo.level == 0:
            moduli.append(nodo.module)
    return moduli


def test_ogni_script_installato_punta_a_un_modulo_esistente() -> None:
    rotti = {
        nome: destinazione
        for nome, destinazione in _progetto().get("scripts", {}).items()
        if not _modulo_esiste(destinazione.split(":")[0].strip())
    }
    assert not rotti, f"script che puntano a moduli inesistenti: {rotti}"


@pytest.mark.parametrize("modulo", _import_incondizionati(TRAIN_MODEL))
def test_train_model_importa_soltanto_moduli_disponibili(modulo: str) -> None:
    importlib.import_module(modulo)


def test_psutil_e_una_dipendenza_di_base() -> None:
    nomi = {_nome_del_requisito(requisito) for requisito in _progetto()["dependencies"]}
    assert "psutil" in nomi, "train_model.py importa psutil: serve in [project].dependencies"
