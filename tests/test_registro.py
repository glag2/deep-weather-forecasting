"""Test del registro delle esecuzioni."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from dwf.registro import VARIABILE_REGISTRO, conserva_precedente, registra_esecuzione


def test_il_log_contiene_intestazione_uscita_ed_esito(tmp_path: Path) -> None:
    with registra_esecuzione("prova", cartella=tmp_path) as log:
        print("riga dal programma")
        assert os.environ[VARIABILE_REGISTRO] == str(log)
    testo = log.read_text(encoding="utf-8")
    assert "esecuzione   prova" in testo
    assert "riga dal programma" in testo
    assert "esito        riuscita" in testo
    assert VARIABILE_REGISTRO not in os.environ


def test_un_errore_viene_registrato_con_il_traceback(tmp_path: Path) -> None:
    with pytest.raises(ValueError), registra_esecuzione("guasto", cartella=tmp_path):
        raise ValueError("rotto")
    testo = next(tmp_path.glob("*.log")).read_text(encoding="utf-8")
    assert "esito        fallita: ValueError" in testo
    assert "ValueError: rotto" in testo


def test_l_uscita_con_codice_zero_non_e_un_fallimento(tmp_path: Path) -> None:
    with pytest.raises(SystemExit), registra_esecuzione("uscita", cartella=tmp_path):
        raise SystemExit(0)
    assert "esito        riuscita" in next(tmp_path.glob("*.log")).read_text(encoding="utf-8")


def test_l_archivio_contiene_il_codice_del_progetto(tmp_path: Path) -> None:
    with registra_esecuzione("archivio", archivia_codice=True, cartella=tmp_path):
        pass
    archivio = next(tmp_path.glob("*_codice.zip"))
    with zipfile.ZipFile(archivio) as contenuto:
        nomi = contenuto.namelist()
    assert "src/dwf/registro.py" in nomi
    assert not any("__pycache__" in nome for nome in nomi)


def test_lo_stato_di_git_non_dipende_dalla_cartella_di_lancio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with registra_esecuzione("altrove", cartella=tmp_path) as log:
        pass
    assert "git          None None" not in log.read_text(encoding="utf-8")


def test_conserva_precedente_sposta_invece_di_sovrascrivere(tmp_path: Path) -> None:
    file = tmp_path / "metrics.parquet"
    assert conserva_precedente(file) is None
    file.write_text("vecchio", encoding="utf-8")
    spostato = conserva_precedente(file)
    assert spostato is not None and spostato.parent.name == "storico"
    assert spostato.read_text(encoding="utf-8") == "vecchio"
    assert not file.exists()


def test_due_esecuzioni_nello_stesso_secondo_non_condividono_il_log(tmp_path: Path) -> None:
    with (
        registra_esecuzione("prova", cartella=tmp_path) as primo,
        registra_esecuzione("prova", cartella=tmp_path) as secondo,
    ):
        print("dentro il secondo")
    assert primo != secondo
    assert len(list(tmp_path.glob("*_prova.log"))) == 2
