"""Fixture comuni a tutti i test."""

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _niente_token_pc_dalla_rete(monkeypatch: pytest.MonkeyPatch) -> None:
    """I test non chiedono il token SAS del Planetary Computer: un token vuoto lascia gli URL
    della copia come sono, cosi' i mirror finti li riconoscono. Lo script e' importato sia come
    `archivio_operativo` sia come `scripts.archivio_operativo`."""
    for nome in ("archivio_operativo", "scripts.archivio_operativo"):
        modulo = sys.modules.get(nome)
        if modulo is not None and hasattr(modulo, "_FIRMA_PC"):
            monkeypatch.setattr(modulo, "_FIRMA_PC", lambda rinnova=False: "")
