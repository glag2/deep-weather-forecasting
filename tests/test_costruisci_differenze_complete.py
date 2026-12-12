"""Differenze IFS - ERA5 complete: quando fermarsi invece di lasciare un buco nello store."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from scripts.costruisci_differenze_complete import corse_non_convertite, errore_temporaneo


def _errore_http(codice: int) -> HTTPError:
    return HTTPError("https://esempio", codice, "prova", {}, None)


@pytest.mark.parametrize(
    ("errore", "atteso"),
    [
        (URLError("getaddrinfo failed"), True),
        (TimeoutError(), True),
        (ConnectionResetError(10054, "chiusa"), True),
        (RuntimeError("Messaggio incompleto"), True),
        (_errore_http(503), True),
        (_errore_http(429), True),
        (_errore_http(408), True),
        (_errore_http(403), False),
        (_errore_http(400), False),
    ],
)
def test_si_ferma_sugli_errori_che_riprovando_possono_sparire(errore, atteso) -> None:
    assert errore_temporaneo(errore) is atteso


def _manifest(cartella: Path, chiavi: list[str]) -> Path:
    cartella.mkdir(parents=True, exist_ok=True)
    percorso = cartella / "manifest.json"
    percorso.write_text(json.dumps({chiave: {} for chiave in chiavi}), encoding="utf-8")
    return percorso


def test_le_corse_archiviate_non_convertite_bloccano_la_partenza(tmp_path) -> None:
    storico = tmp_path / "storico"
    operativo = tmp_path / "operativo"
    quota = tmp_path / "quota"
    _manifest(storico, ["20251121/00z/0h", "20251121/06z/0h"])
    _manifest(operativo, ["20260402/00z/0h"])
    # La corsa del 12 UTC ha i campi in quota ma non i 15 canali: non si puo' convertire.
    _manifest(quota, ["20251121/00z/0h", "20251121/06z/0h", "20251121/12z/0h", "20260402/00z/0h"])
    convertite = tmp_path / "store_quota_manifest.json"

    assert corse_non_convertite([storico, operativo], quota, convertite) == [
        "20251121/00z/0h", "20251121/06z/0h", "20260402/00z/0h"
    ]
    convertite.write_text(json.dumps({"20251121/00z/0h": {}, "20251121/06z/0h": {}}))
    assert corse_non_convertite([storico, operativo], quota, convertite) == ["20260402/00z/0h"]
    convertite.write_text(
        json.dumps({chiave: {} for chiave in ("20251121/00z/0h", "20251121/06z/0h",
                                                "20260402/00z/0h")})
    )
    assert corse_non_convertite([storico, operativo], quota, convertite) == []
