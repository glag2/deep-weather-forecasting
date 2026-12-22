"""Cambio di perdita a meta' corsa (`scripts/cambia_perdita.py`) con la rete minima."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_checkpoint_ripresa import (
    SALVA_LATEST,
    Interruzione,
    _config,
    _ferma_all_epoca,
    senza_dati,  # noqa: F401  (fixture)
)

import dwf.train as train
import scripts.cambia_perdita as cambio
from dwf.checkpoint import load_training_state
from dwf.config import Config
from dwf.persistence import load_model
from dwf.train import LATEST_NAME, PARZIALE_NAME, TrainingError, train_fold

COMUNI = {
    "epochs": 5,
    "early_stopping_patience": 0,
    "ema_decay": 0.9,
    "lr_schedule": "plateau",
    "plateau_pazienza": 1,
}


@pytest.fixture(autouse=True)
def senza_git(monkeypatch: pytest.MonkeyPatch, senza_dati: None) -> None:  # noqa: F811
    monkeypatch.setattr(cambio, "provenienza", train.provenienza)


def _con_crps(config: Config, cartella: str, **altro: object) -> Config:
    dati = config.model_dump()
    dati["paths"]["models_subdir"] = cartella
    dati["training"]["loss_weights"] |= {
        "gaussian_form": "crps",
        "gaussian_per_target": {"t2m": 8.0},
    }
    dati["training"] |= altro
    return Config.model_validate(dati)


def _fermata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoca: int = 2) -> Config:
    """Una corsa con la NLL fermata prima del latest di `epoca`."""
    sorgente = _config(tmp_path, "nll", **COMUNI)
    _ferma_all_epoca(monkeypatch, epoca)
    with pytest.raises(Interruzione):
        train_fold(sorgente, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    return sorgente


def test_la_corsa_prosegue_con_la_perdita_nuova(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sorgente = _fermata(tmp_path, monkeypatch)
    prima = {f: f.read_bytes() for f in sorgente.fold_dir(0).rglob("*") if f.is_file()}
    nuova = _con_crps(sorgente, "crps")
    registro = cambio.cambia_perdita(sorgente, nuova, 0)
    assert (registro["epoca"], registro["passi_dell_epoca_dopo"]) == (1, 0)

    pesi, _ = load_model(sorgente.fold_dir(0) / LATEST_NAME)
    copiati, _ = load_model(nuova.fold_dir(0) / LATEST_NAME)
    assert all(np.array_equal(copiati[nome], valori) for nome, valori in pesi.items())
    vecchio = load_training_state(sorgente.fold_dir(0) / LATEST_NAME)["runtime"]
    stato = load_training_state(nuova.fold_dir(0) / LATEST_NAME)["runtime"]
    assert stato["media"]["passi"] == vecchio["media"]["passi"] > 0
    fattore, precedente = (s["scheduler"]["lr_lambdas"][0] for s in (stato, vecchio))
    assert precedente["migliore"] is not None
    assert (fattore["migliore"], fattore["epoche_ferme"]) == (None, 0)
    assert fattore["livello"] == precedente["livello"]

    esito = train_fold(nuova, 0, device="cpu", verbose=False, resume=True)
    assert [record.epoch for record in esito.history] == [2, 3, 4]
    assert all("t2m_crps" in record.val_components for record in esito.history)
    # Il migliore e' il minimo della perdita nuova, anche se vale piu' della vecchia.
    assert esito.best_val_loss == min(record.val_loss for record in esito.history)
    assert {f: f.read_bytes() for f in prima} == prima


def test_dopo_il_cambio_una_caduta_si_riprende_come_la_continua(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La caduta fra il primo migliore e latest lascia ancora lo stato senza un migliore."""
    sorgente = _fermata(tmp_path, monkeypatch)
    continua, interrotta = (_con_crps(sorgente, nome) for nome in ("continua", "interrotta"))
    for config in (continua, interrotta):
        cambio.cambia_perdita(sorgente, config, 0)
    atteso = train_fold(continua, 0, device="cpu", verbose=False, resume=True)
    _ferma_all_epoca(monkeypatch, 2)
    with pytest.raises(Interruzione):
        train_fold(interrotta, 0, device="cpu", verbose=False, resume=True)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    esito = train_fold(interrotta, 0, device="cpu", verbose=False, resume=True)
    assert (esito.best_epoch, esito.best_val_loss) == (atteso.best_epoch, atteso.best_val_loss)
    attesi, _ = load_model(continua.fold_dir(0) / LATEST_NAME)
    ottenuti, _ = load_model(interrotta.fold_dir(0) / LATEST_NAME)
    assert all(np.array_equal(ottenuti[nome], valori) for nome, valori in attesi.items())


def test_i_passi_di_meta_epoca_restano_nei_pesi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "PASSI_PARZIALE", 2)
    sorgente = _fermata(tmp_path, monkeypatch)
    nuova = _con_crps(sorgente, "crps")
    registro = cambio.cambia_perdita(sorgente, nuova, 0)
    assert (registro["epoca"], registro["passi_dell_epoca_dopo"]) == (1, 2)
    attesi, _ = load_model(sorgente.fold_dir(0) / PARZIALE_NAME)
    copiati, metadati = load_model(nuova.fold_dir(0) / LATEST_NAME)
    assert metadati["epoch"] == 1
    assert all(np.array_equal(copiati[nome], valori) for nome, valori in attesi.items())
    esito = train_fold(nuova, 0, device="cpu", verbose=False, resume=True)
    assert [record.epoch for record in esito.history] == [2, 3, 4]


def test_solo_la_perdita_puo_cambiare_e_nulla_si_sovrascrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sorgente = _fermata(tmp_path, monkeypatch)
    with pytest.raises(TrainingError, match=r"training\.learning_rate"):
        cambio.cambia_perdita(sorgente, _con_crps(sorgente, "crps", learning_rate=1e-5), 0)
    stessa = _config(tmp_path, "stessa", **COMUNI)
    with pytest.raises(TrainingError, match="stessa perdita"):
        cambio.cambia_perdita(sorgente, stessa, 0)
    nuova = _con_crps(sorgente, "crps")
    assert not nuova.fold_dir(0).exists()
    cambio.cambia_perdita(sorgente, nuova, 0)
    with pytest.raises(TrainingError, match="non e' vuota"):
        cambio.cambia_perdita(sorgente, nuova, 0)
