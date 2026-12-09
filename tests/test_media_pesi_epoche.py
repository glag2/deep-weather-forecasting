"""Pesi delle ultime epoche: tenuti a rotazione e mediati a fine corsa."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from dwf.config import Config
from dwf.persistence import load_model
from dwf.train import EPOCHE_NAME, EPOCHE_TENUTE, _salva_pesi_epoca
from scripts import media_pesi_epoche

RADICE = Path(__file__).resolve().parents[1]


def test_si_tengono_solo_le_ultime_epoche(tmp_path) -> None:
    for epoca in range(EPOCHE_TENUTE + 3):
        _salva_pesi_epoca(tmp_path, epoca, {"w": np.full(2, epoca, np.float32)}, {"epoch": epoca})
    salvate = sorted(item.name for item in (tmp_path / EPOCHE_NAME).iterdir())
    assert salvate == [f"epoca_{epoca:03d}" for epoca in range(3, EPOCHE_TENUTE + 3)]
    pesi, metadati = load_model(tmp_path / EPOCHE_NAME / salvate[-1])
    assert metadati["epoch"] == EPOCHE_TENUTE + 2
    assert np.array_equal(pesi["w"], np.full(2, EPOCHE_TENUTE + 2, np.float32))


def test_la_media_tocca_solo_i_tensori_in_virgola_mobile(tmp_path) -> None:
    for epoca in (1, 2, 3):
        _salva_pesi_epoca(
            tmp_path,
            epoca,
            {"w": np.full(2, epoca, np.float32), "conteggio": np.array([epoca], np.int64)},
            {"epoch": epoca},
        )
    cartelle = sorted((tmp_path / EPOCHE_NAME).iterdir())
    pesi, metadati = media_pesi_epoche.media_pesi(cartelle)
    assert np.allclose(pesi["w"], 2.0) and pesi["w"].dtype == np.float32
    assert pesi["conteggio"].tolist() == [3]
    assert metadati["epoch"] == 3


def _corsa(radice: Path, epoche: list[int]) -> Path:
    """Config con le cartelle sotto `radice` e i pesi delle `epoche` nel fold 94."""
    dati = yaml.safe_load((RADICE / "configs" / "default.yaml").read_text(encoding="utf-8"))
    dati["paths"]["models_subdir"] = "prova"
    config = radice / "prova.yaml"
    config.write_text(yaml.safe_dump(dati, sort_keys=False), encoding="utf-8")
    fold = Config.load(config, project_root=radice).fold_dir(94)
    fold.mkdir(parents=True)
    (fold / "history.json").write_text("[]", encoding="utf-8")
    for epoca in epoche:
        _salva_pesi_epoca(fold, epoca, {"w": np.full(2, epoca, np.float32)}, {"epoch": epoca})
    return config


def _media(monkeypatch, radice: Path, config: Path) -> int:
    monkeypatch.setattr(media_pesi_epoche, "RADICE", radice)
    monkeypatch.setattr(sys, "argv", ["media_pesi_epoche.py", "--config", str(config)])
    return media_pesi_epoche.main()


def test_la_media_registra_le_epoche_mediate(tmp_path, monkeypatch) -> None:
    config = _corsa(tmp_path, [71, 72, 73, 74, 75])
    assert _media(monkeypatch, tmp_path, config) == 0
    pesi, metadati = load_model(tmp_path / "models" / "prova_media" / "fold_94")
    assert metadati["epoche_mediate"] == [71, 72, 73, 74, 75]
    assert metadati["weights"] == "media_epoche_epoca_071_epoca_075"
    assert np.allclose(pesi["w"], 73.0)


def test_un_buco_fra_le_epoche_ferma_la_media(tmp_path, monkeypatch) -> None:
    # Pesi dell'epoca 73 non salvati: la corsa prosegue (`_salva_pesi_epoca`) e resta un buco.
    config = _corsa(tmp_path, [70, 71, 72, 74, 75])
    with pytest.raises(SystemExit, match=r"non consecutive .*\[70, 71, 72, 74, 75\]"):
        _media(monkeypatch, tmp_path, config)
    # Nulla di scritto: ne' la config gemella ne' la cartella della media.
    assert not (tmp_path / "models" / "prova_media").exists()
