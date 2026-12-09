"""Protezioni di `train_model.py`: una sola corsa per cartella, niente ripartenze distruttive."""

from __future__ import annotations

import json
import os

import psutil
import pytest

from dwf.train import LATEST_NAME, TrainingError
from scripts import train_model


def test_blocco_rifiuta_un_secondo_addestramento_vivo(tmp_path) -> None:
    # Formato di prima, solo il PID (come il blocco della rifinitura D41 in corso).
    (tmp_path / train_model.NOME_BLOCCO).write_text(str(os.getpid()), encoding="utf-8")
    with (
        pytest.raises(TrainingError, match="un altro addestramento"),
        train_model.blocca_destinazione(tmp_path),
    ):
        pass


def test_blocco_orfano_si_sostituisce_e_si_rimuove(tmp_path) -> None:
    (tmp_path / train_model.NOME_BLOCCO).write_text("999999999", encoding="utf-8")
    with train_model.blocca_destinazione(tmp_path):
        assert (tmp_path / train_model.NOME_BLOCCO).read_text() == _blocco_di_questo_processo()
    assert not (tmp_path / train_model.NOME_BLOCCO).exists()


def _blocco_di_questo_processo(avvio: float | None = None) -> str:
    """Testo del blocco col PID di questo processo e il suo istante di creazione, o `avvio`."""
    if avvio is None:
        avvio = psutil.Process().create_time()
    return f"{os.getpid()} {avvio!r}"


def test_blocco_con_pid_e_avvio_rifiuta_lo_stesso_processo_vivo(tmp_path) -> None:
    blocco = tmp_path / train_model.NOME_BLOCCO
    with train_model.blocca_destinazione(tmp_path):
        assert blocco.read_text(encoding="utf-8") == _blocco_di_questo_processo()
        assert train_model.pid_del_blocco(blocco) == os.getpid()
        with (
            pytest.raises(TrainingError, match="un altro addestramento"),
            train_model.blocca_destinazione(tmp_path),
        ):
            pass
        assert blocco.read_text(encoding="utf-8") == _blocco_di_questo_processo()
    assert not blocco.exists()


def test_blocco_con_pid_riusato_e_orfano(tmp_path, monkeypatch) -> None:
    # Il PID del blocco ora e' di un processo nato un'ora dopo quello che l'ha scritto (riuso dopo
    # un arresto forzato): il blocco e' orfano e si sostituisce.
    blocco = tmp_path / train_model.NOME_BLOCCO
    prima = psutil.Process().create_time() - 3600.0
    blocco.write_text(_blocco_di_questo_processo(prima), encoding="utf-8")
    assert train_model.pid_del_blocco(blocco) is None
    with train_model.blocca_destinazione(tmp_path):
        assert blocco.read_text(encoding="utf-8") == _blocco_di_questo_processo()
    assert not blocco.exists()
    # Stesso istante, ma il processo con quel PID non e' Python: orfano anche cosi'.
    blocco.write_text(_blocco_di_questo_processo(), encoding="utf-8")
    monkeypatch.setattr(psutil.Process, "name", lambda processo: "cmd.exe")
    assert train_model.pid_del_blocco(blocco) is None


def test_blocco_del_formato_di_prima_vale_come_prima(tmp_path) -> None:
    # Solo il PID, come i blocchi scritti prima (la rifinitura D41 in corso): vale finche' il PID
    # esiste, anche se ora fosse di un altro processo; un PID morto o un testo illeggibile no.
    blocco = tmp_path / train_model.NOME_BLOCCO
    assert train_model.pid_del_blocco(blocco) is None
    for testo, atteso in (
        (str(os.getpid()), os.getpid()),
        (f"{os.getpid()}\n", os.getpid()),
        ("999999999", None),
        ("", None),
        ("pid", None),
    ):
        blocco.write_text(testo, encoding="utf-8")
        assert train_model.pid_del_blocco(blocco) == atteso


def test_snapshot_da_riprendere(tmp_path) -> None:
    assert train_model.snapshot_da_riprendere(tmp_path) is None
    stato = tmp_path / LATEST_NAME / "training_state.json"
    stato.parent.mkdir()
    stato.write_text(json.dumps({"epoch": 1, "completed": False}), encoding="utf-8")
    assert train_model.snapshot_da_riprendere(tmp_path) == 1
    stato.write_text(json.dumps({"epoch": 59, "completed": True}), encoding="utf-8")
    assert train_model.snapshot_da_riprendere(tmp_path) is None
