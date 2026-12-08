"""Stazioni e correzione A10 nella previsione operativa: riepilogo, avvisi, neve corretta."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from dwf.data.features import STAZIONI_T2M, STAZIONI_TP
from dwf.neve_osservata import carica_correzione
from scripts import previsione_operativa as operativa

CORREZIONE = (
    Path(__file__).resolve().parents[1] / "datasets" / "stazioni" / "meteotrentino"
    / "correzione_neve.json"
)


@pytest.mark.skipif(not CORREZIONE.exists(), reason="correzione A10 non scaricata")
def test_neve_corretta_al_punto() -> None:
    nomi = {1.0: "p1", 10.0: "p10", 20.0: "p20"}
    serie = {"p1": np.full(20, 0.6), "p10": np.full(20, 0.2), "p20": np.full(20, 0.05)}
    giorni = np.array([0.0, 2.0, 12.0, 25.0, 0.5])
    uscita = operativa.neve_corretta_al_punto(
        serie, nomi, giorni, 951.0, carica_correzione(CORREZIONE)
    )
    assert uscita["quota_m"] == 951.0
    assert len(uscita["swe_24h_mm"]) == 5 and uscita["swe_24h_mm"][0] == 0.0
    assert set(uscita["probabilita_24h"]) == {"1", "10", "20"}
    for giorno in range(5):
        valori = [uscita["probabilita_24h"][soglia][giorno] for soglia in ("1", "10", "20")]
        presenti = [valore for valore in valori if valore is not None]
        assert all(0.0 <= valore <= 1.0 for valore in presenti)
        assert presenti == sorted(presenti, reverse=True)


def test_riepilogo_e_avvisi_delle_stazioni() -> None:
    istanti = [datetime(2026, 11, 30, 12), datetime(2026, 11, 30, 18), datetime(2026, 12, 1, 0)]
    campi = {
        nome: np.full((3, 2, 2), np.nan, dtype=np.float32) for nome in (STAZIONI_T2M, STAZIONI_TP)
    }
    campi[STAZIONI_T2M][1, 0, 0] = 1.0
    campi[STAZIONI_T2M][2] = 2.0
    campi[STAZIONI_TP][2, 1, 1] = 1e-3
    riepilogo, avvisi = operativa.riepilogo_stazioni(campi, istanti)
    assert riepilogo["celle_temperatura_ultimo_slot"] == 4
    assert riepilogo["celle_pioggia_ultimo_slot"] == 1
    assert riepilogo["slot_senza_stazioni"] == ["2026-11-30T12:00Z"]
    assert len(avvisi) == 1 and "30/11 12" in avvisi[0]

    campi[STAZIONI_T2M][0, 1, 1] = 0.5
    assert operativa.riepilogo_stazioni(campi, istanti)[1] == []


class _StoreFinto:
    """Lo store recente come lo apre `copertura_delle_stazioni`: solo gli attributi."""

    def __init__(self, attributi: dict[str, str]) -> None:
        self.attrs = attributi

    def __enter__(self) -> _StoreFinto:
        return self

    def __exit__(self, *errore: object) -> None:
        return None


def test_copertura_dell_ultimo_aggiornamento_e_avvisi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copertura = {
        "aggiornato_utc": "2026-12-05T09:40Z",
        "esito": "reti ferme",
        "reti": {
            "dwd": {"stazioni": 771, "con_dati": 760, "fallite": ["1", "2"], "non_tentate": ["3"]},
            "bolzano": {"stazioni": 76, "con_dati": 76, "fallite": [], "non_tentate": []},
            "arpav": {"stazioni": 202, "con_dati": 0, "errore": "ConnectionError: caduta"},
        },
    }
    attributi = {"copertura": json.dumps(copertura)}
    monkeypatch.setattr(operativa.xr, "open_zarr", lambda *_, **__: _StoreFinto(attributi))
    recente = tmp_path / "stazioni_punti_recente.zarr"
    assert operativa.copertura_delle_stazioni(recente) is None
    recente.mkdir()
    assert operativa.copertura_delle_stazioni(recente) == copertura
    assert operativa.avvisi_copertura(copertura) == [
        "aggiornamento delle stazioni del 2026-12-05T09:40Z: dwd 3 stazioni su 771 senza dati "
        "nuovi; arpav senza risposta (ConnectionError: caduta)"
    ]
    # Store scritto prima del 05/12/2026, senza l'attributo; aggiornamento completo.
    attributi.clear()
    assert operativa.copertura_delle_stazioni(recente) is None
    assert operativa.avvisi_copertura(None) == []
    copertura["reti"] = {"bolzano": copertura["reti"]["bolzano"]}
    assert operativa.avvisi_copertura(copertura) == []
