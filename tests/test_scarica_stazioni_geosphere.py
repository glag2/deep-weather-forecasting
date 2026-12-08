"""Test offline della selezione delle stazioni GeoSphere."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scarica_stazioni_geosphere import (
    distanza_km,
    parametri_con_flag,
    stazioni_vicine,
)

METADATI = {
    "stations": [
        {"id": 1, "name": "Vicina", "lat": 46.75, "lon": 12.42, "altitude": 1081.0,
         "valid_to": "2100-12-31T00:00+00:00", "is_active": True},
        {"id": 2, "name": "Chiusa", "lat": 46.6, "lon": 12.5, "altitude": 900.0,
         "valid_to": "1999-12-31T00:00+00:00", "is_active": False},
        {"id": 3, "name": "Lontana", "lat": 48.2, "lon": 16.4, "altitude": 200.0,
         "valid_to": "2100-12-31T00:00+00:00", "is_active": True},
        {"id": 4, "name": "Piu' vicina", "lat": 46.55, "lon": 12.47, "altitude": 1000.0,
         "valid_to": "2100-12-31T00:00+00:00", "is_active": True},
    ],
    "parameters": [{"name": "tl"}, {"name": "tl_flag"}, {"name": "rr"}],
}


def test_distanza_nota() -> None:
    # Vigo di Cadore - Sillian, ~27,6 km secondo il metadato GeoSphere.
    assert distanza_km(46.5004, 12.4726, 46.7519, 12.4219) == pytest.approx(28.2, abs=1.0)


def test_solo_stazioni_attive_nel_raggio_dalla_piu_vicina() -> None:
    scelte = stazioni_vicine(METADATI, 46.5004, 12.4726, 60.0)
    assert [s["id"] for s in scelte] == [4, 1]
    assert scelte[0]["distanza_km"] < scelte[1]["distanza_km"]


def test_flag_aggiunti_e_parametri_mancanti_rifiutati() -> None:
    assert parametri_con_flag(METADATI, ("tl", "rr")) == ["tl", "rr", "tl_flag"]
    with pytest.raises(SystemExit, match="assenti"):
        parametri_con_flag(METADATI, ("sh",))
