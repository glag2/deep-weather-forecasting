"""Lettura dei rilievi neve di Meteotrentino: codici AINEVA e acqua equivalente."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dwf.data.meteotrentino import leggi_campi, leggi_rilievi, riga_da_osservazione


def _voce(**valori: object) -> dict[str, object]:
    base = {"codice_campo": "21MB", "DataRilievo": "2024-01-03T00:00:00", "Ora": 815,
            "HN": "012", "HNnum": "12 ", "HS": "041", "rho": "///", "pioggia": None}
    return base | valori


def test_neve_fresca_con_densita_misurata() -> None:
    riga = riga_da_osservazione(_voce(rho="080"))
    assert riga["hn_cm"] == 12.0
    assert riga["swe_mm"] == pytest.approx(9.6)
    assert not riga["swe_stimata"]


def test_densita_mancante_si_stima_e_si_dichiara() -> None:
    riga = riga_da_osservazione(_voce())
    assert riga["swe_mm"] == pytest.approx(12.0)
    assert riga["swe_stimata"]


@pytest.mark.parametrize("codice", ["999", "899"])
def test_tracce_valgono_zero(codice: str) -> None:
    riga = riga_da_osservazione(_voce(HN=codice, HNnum="1  ", rho="000"))
    assert riga["tracce"]
    assert riga["hn_cm"] == 0.0
    assert riga["swe_mm"] == 0.0
    assert not riga["swe_stimata"]


def test_codice_8xx_e_neve_con_pioggia() -> None:
    riga = riga_da_osservazione(_voce(HN="805", HNnum="5  ", pioggia="con pioggia"))
    assert riga["hn_cm"] == 5.0
    assert riga["pioggia"]


def test_non_osservato_resta_nan() -> None:
    riga = riga_da_osservazione(_voce(HN="///", HNnum=None, HS="999"))
    assert np.isnan(riga["hn_cm"])
    assert np.isnan(riga["hs_cm"])


def test_letture_da_cartella(tmp_path) -> None:
    neve = tmp_path / "neve" / "2024"
    neve.mkdir(parents=True)
    (tmp_path / "neve" / "campi.json").write_text(json.dumps([
        {"codice": "21MB", "nome": "MALGA BISSINA", "quota": 1780, "lat": 46.05, "lon": 10.51},
    ]), encoding="utf-8")
    (neve / "rilievi_2024-01-03.json").write_text(
        json.dumps({"osservazioni": [_voce(), _voce(HN="020", HNnum="20 ")]}), encoding="utf-8"
    )
    campi = leggi_campi(tmp_path)
    rilievi = leggi_rilievi(tmp_path)
    assert campi["21MB"].quota_m == 1780.0
    assert len(rilievi) == 1
    assert rilievi.loc[0, "hn_cm"] == 20.0
