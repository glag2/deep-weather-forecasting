"""Confronto di corse complete e interrotte senza modificare checkpoint o dati."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import confronta_corse


def test_cronologia_da_snapshot_quando_la_corsa_e_interrotta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confronta_corse, "PROJECT_ROOT", tmp_path)
    latest = tmp_path / "models" / "h_2" / "fold_94" / "latest"
    latest.mkdir(parents=True)
    latest.joinpath("training_state.json").write_text(
        json.dumps({
            "epoch": 2, "best_epoch": 1,
            "history": [
                {"epoch": 0, "val_loss": 12, "val_components": {"t2m_mae_celsius": 2}},
                {"epoch": 1, "val_loss": 9, "val_components": {"t2m_mae_celsius": 1.5}},
                {"epoch": 2, "val_loss": 10, "val_components": {"t2m_mae_celsius": 1.4}},
            ],
        }),
        encoding="utf-8",
    )
    best = confronta_corse.migliore_epoca("h_2", 94)
    assert (best["epoch"], best["epoche_totali"], best["parziale"]) == (1, 3, True)


def test_snapshot_incoerente_non_viene_confrontato(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confronta_corse, "PROJECT_ROOT", tmp_path)
    latest = tmp_path / "models" / "h_2" / "fold_94" / "latest"
    latest.mkdir(parents=True)
    (latest / "training_state.json").write_text(
        json.dumps({"epoch": 2, "best_epoch": 0, "history": [{"epoch": 1, "val_loss": 1}]}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="incoerenti"):
        confronta_corse.migliore_epoca("h_2", 94)
