"""Test di `dwf.data.finestra_ifs`: scelta delle analisi e finestra in memoria."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dwf.data.finestra_ifs import (
    FinestraIncompleta,
    LettoreFinestra,
    analisi_disponibili,
    ultima_finestra,
)


def _archivio(cartella: Path, voci: dict[str, dict]) -> Path:
    cartella.mkdir(parents=True)
    for voce in voci.values():
        file = cartella.joinpath(*Path(voce["grib"]).parts[-3:])
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"GRIB")
    (cartella / "manifest.json").write_text(json.dumps(voci), encoding="utf-8")
    return cartella


def test_analisi_disponibili_filtra_e_da_priorita_all_ultimo_archivio(tmp_path: Path) -> None:
    def voce(nome: str, ora: int, step: int = 0, mancanti: list[str] | None = None) -> dict:
        # Percorso assoluto registrato prima che il progetto fosse spostato altrove.
        vecchio = tmp_path / "prima_dello_spostamento" / "20261010" / f"{ora:02d}z" / nome
        return {
            "date": "2026-10-10",
            "hour": ora,
            "step_hours": step,
            "analysis_fields_missing": mancanti or [],
            "grib": str(vecchio),
        }

    storico = _archivio(tmp_path / "storico", {"a": voce("a.grib2", 0), "b": voce("b.grib2", 6)})
    operativo = _archivio(
        tmp_path / "operativo",
        {
            "c": voce("c.grib2", 6),
            "d": voce("d.grib2", 12, step=6),
            "e": voce("e.grib2", 18, mancanti=["sd"]),
        },
    )
    disponibili = analisi_disponibili([storico, operativo])
    assert list(disponibili) == [datetime(2026, 10, 10, 0), datetime(2026, 10, 10, 6)]
    assert disponibili[datetime(2026, 10, 10, 6)].name == "c.grib2"
    assert disponibili[datetime(2026, 10, 10, 6)].is_relative_to(operativo)


def test_ultima_finestra_salta_le_sequenze_con_buchi() -> None:
    ore = [0, 6, 12, 24, 30]
    disponibili = {datetime(2026, 10, 10) + timedelta(hours=h): Path("x") for h in ore}
    assert ultima_finestra(disponibili, 2) == [datetime(2026, 10, 11, 0), datetime(2026, 10, 11, 6)]
    assert ultima_finestra(disponibili, 3) == [
        datetime(2026, 10, 10, 0),
        datetime(2026, 10, 10, 6),
        datetime(2026, 10, 10, 12),
    ]
    with pytest.raises(FinestraIncompleta):
        ultima_finestra(disponibili, 4)


def test_lettore_finestra_interfaccia() -> None:
    istanti = [datetime(2026, 10, 10, h) for h in (0, 6, 12)]
    lettore = LettoreFinestra(
        {"t2m": np.arange(3.0)[:, None, None] * np.ones((3, 2, 2))},
        istanti,
        {"z": np.zeros((2, 2))},
        np.array([47.0, 46.0]),
        np.array([12.0, 13.0]),
    )
    assert lettore.n_slots == 3 and lettore.valid_time(2) == istanti[2]
    assert lettore.read_window(1, 2)["t2m"][:, 0, 0].tolist() == [1.0, 2.0]
    with pytest.raises(FinestraIncompleta):
        lettore.read_window(2, 2)


def test_da_analisi_porta_le_temperature_in_celsius(monkeypatch) -> None:
    import dwf.data.finestra_ifs as modulo

    def finta(percorso, latitudini, longitudini, istante):
        return {"t2m": np.full((2, 2), 273.15), "msl": np.full((2, 2), 101000.0)}

    monkeypatch.setattr(modulo, "decodifica_analisi", finta)
    istanti = [datetime(2026, 10, 10, 0), datetime(2026, 10, 10, 6)]
    lettore = LettoreFinestra.da_analisi(
        {istante: Path("x") for istante in istanti},
        istanti,
        ("t2m", "msl", "tp"),
        {},
        np.array([47.0, 46.0]),
        np.array([12.0, 13.0]),
        escluse_dagli_ingressi=("tp",),
    )
    finestra = lettore.read_window(0, 2)
    assert np.allclose(finestra["t2m"], 0.0) and np.allclose(finestra["msl"], 101000.0)
    assert np.allclose(finestra["tp"], 0.0)
    with pytest.raises(FinestraIncompleta, match="mancano"):
        LettoreFinestra.da_analisi(
            {istante: Path("x") for istante in istanti},
            istanti,
            ("t2m", "sd"),
            {},
            np.array([47.0, 46.0]),
            np.array([12.0, 13.0]),
        )


def test_lettore_corretto_sottrae_lo_scarto_per_ora(tmp_path: Path) -> None:
    from dwf.data.finestra_ifs import LettoreCorretto

    scarto = np.zeros((1, 4, 2, 2), dtype=np.float32)
    scarto[0, 1] = 0.5  # 06 UTC
    archivio = tmp_path / "correzione.npz"
    np.savez(archivio, variabili=np.array(["t2m"]), ore=np.array([0, 6, 12, 18]), scarto=scarto)
    istanti = [datetime(2026, 10, 10, h) for h in (0, 6)]
    base = LettoreFinestra(
        {"t2m": np.ones((2, 2, 2)), "msl": np.ones((2, 2, 2))},
        istanti,
        {},
        np.array([47.0, 46.0]),
        np.array([12.0, 13.0]),
    )
    finestra = LettoreCorretto(base, archivio).read_window(0, 2)
    assert finestra["t2m"][:, 0, 0].tolist() == [1.0, 0.5]
    assert finestra["msl"][:, 0, 0].tolist() == [1.0, 1.0]
    assert LettoreCorretto(base, archivio).n_slots == 2
