"""Storico IFS delle Dolomiti: giorni da fare, copie che non li hanno e file troncati."""

from __future__ import annotations

import io
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import scarica_storico_ifs as storico


def _npz_troncato() -> bytes:
    contenuto = io.BytesIO()
    np.savez_compressed(contenuto, t2m=np.arange(1000.0))
    return contenuto.getvalue()[: len(contenuto.getvalue()) // 2]


def test_un_file_troncato_vale_come_mancante(tmp_path: Path) -> None:
    intero, troncato, vuoto = date(2025, 1, 3), date(2025, 1, 2), date(2025, 1, 1)
    np.savez_compressed(tmp_path / storico.nome_corsa(intero), t2m=np.zeros(3))
    (tmp_path / storico.nome_corsa(troncato)).write_bytes(_npz_troncato())
    (tmp_path / storico.nome_corsa(vuoto)).write_bytes(b"")
    assert storico.corsa_salvata(tmp_path / storico.nome_corsa(intero))
    assert not storico.corsa_salvata(tmp_path / "assente.npz")
    assert storico.giorni_da_fare(vuoto, intero, tmp_path, {}, "pc") == [troncato, vuoto]


def test_un_giorno_assente_da_una_copia_si_ritenta_con_l_altra(tmp_path: Path) -> None:
    file = tmp_path / "mancanti.txt"
    # Formato di prima del 05/12/2026: solo il giorno, senza la copia.
    file.write_text("2025-01-26\n2025-01-27\n", encoding="utf-8")
    mancanti = storico.leggi_mancanti(file)
    assert mancanti == {date(2025, 1, 26): set(), date(2025, 1, 27): set()}
    mancanti[date(2025, 1, 26)].add("pc")
    storico.scrivi_mancanti(file, mancanti)
    assert file.read_text(encoding="utf-8") == "2025-01-26 pc\n2025-01-27\n"
    assert storico.leggi_mancanti(file) == mancanti
    da, a = date(2025, 1, 26), date(2025, 1, 27)
    assert storico.giorni_da_fare(da, a, tmp_path, mancanti, "pc") == [a]
    assert storico.giorni_da_fare(da, a, tmp_path, mancanti, "aws") == [a, da]


def test_una_scrittura_interrotta_non_lascia_la_corsa(tmp_path: Path, monkeypatch) -> None:
    giorno = date(2025, 1, 27)
    troncato = _npz_troncato()

    def scrittura_interrotta(percorso, **campi) -> None:
        Path(percorso).write_bytes(troncato)
        raise OSError("disco pieno")

    monkeypatch.setattr(storico.np, "savez_compressed", scrittura_interrotta)
    with pytest.raises(OSError):
        storico.salva_corsa(tmp_path, giorno, np.zeros(1), np.zeros(1), {"t2m": np.zeros(1)})
    assert not (tmp_path / storico.nome_corsa(giorno)).exists()
    assert storico.giorni_da_fare(giorno, giorno, tmp_path, {}, "pc") == [giorno]


def test_il_giro_annota_la_copia_e_toglie_i_giorni_salvati(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "mancanti.txt").write_text("2025-01-27\n2025-01-28 pc\n", encoding="utf-8")
    (tmp_path / storico.nome_corsa(date(2025, 1, 28))).write_bytes(_npz_troncato())
    chiesti = []

    def dal_mirror(giorno, latitudini, longitudini, temporanea, paralleli, firma=None):
        chiesti.append((giorno, firma))
        if giorno == date(2025, 1, 26):
            return None
        return {nome: np.zeros((storico.SCADENZE, 1, 1)) for nome in storico.CAMPI_STEP}, 1000

    config = SimpleNamespace(targets=[SimpleNamespace(name="tp", threshold=0.0001)])
    monkeypatch.setattr(storico, "Config", SimpleNamespace(load=lambda *_, **__: config))
    monkeypatch.setattr(
        storico, "riquadro_delle_dolomiti", lambda cartella: (np.array([46.5]), np.array([12.5]))
    )
    monkeypatch.setattr(storico, "campi_ifs", lambda *_: None)
    monkeypatch.setattr(storico, "corsa_dal_mirror", dal_mirror)
    argomenti = ["--da", "2025-01-26", "--a", "2025-01-28", "--fonte", "aws", "--pausa", "0"]
    argomenti += ["--min-free-gb", "0", "--cartella", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["scarica_storico_ifs.py", *argomenti])
    assert storico.main() == 0
    # Il 28 (assente dal Planetary Computer, file troncato) e il 27 (riga senza copia) si
    # ritentano dal mirror AWS e si tolgono da mancanti.txt; il 26 vi entra con la copia.
    assert chiesti == [
        (date(2025, 1, 28), None),
        (date(2025, 1, 27), None),
        (date(2025, 1, 26), None),
    ]
    assert (tmp_path / "mancanti.txt").read_text(encoding="utf-8") == "2025-01-26 aws\n"
    for giorno in (date(2025, 1, 27), date(2025, 1, 28)):
        assert storico.corsa_salvata(tmp_path / storico.nome_corsa(giorno))
