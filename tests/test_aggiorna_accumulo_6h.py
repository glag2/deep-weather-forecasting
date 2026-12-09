"""Copia con hardlink dello store ERA5 per gli accumuli a 6 ore: una copia interrotta riprende."""

from __future__ import annotations

import os
from pathlib import Path

from scripts.aggiorna_accumulo_6h import clone_store_with_shared_chunks


def crea_sorgente(radice: Path) -> Path:
    sorgente = radice / "sorgente.zarr"
    for variabile in ("t2m", "sd", "tp", "sf"):
        cartella = sorgente / variabile
        cartella.mkdir(parents=True)
        (cartella / ".zarray").write_text(f"{variabile} metadati", encoding="utf-8")
        for pezzo in ("0.0.0", "1.0.0"):
            (cartella / pezzo).write_bytes(f"{variabile} {pezzo}".encode())
    (sorgente / ".zgroup").write_text("{}", encoding="utf-8")
    return sorgente


def test_copia_interrotta_si_completa_senza_toccare_tp_e_sf(tmp_path):
    sorgente = crea_sorgente(tmp_path)
    destinazione = tmp_path / "destinazione.zarr"
    # Stato di una copia interrotta: sd a meta', t2m vuota, tp gia' riscritto dagli accumuli.
    (destinazione / "sd").mkdir(parents=True)
    os.link(sorgente / "sd" / "0.0.0", destinazione / "sd" / "0.0.0")
    (destinazione / "t2m").mkdir()
    (destinazione / "tp").mkdir()
    (destinazione / "tp" / "0.0.0").write_bytes(b"accumulo a 6 ore")

    clone_store_with_shared_chunks(sorgente, destinazione)

    for variabile in ("t2m", "sd"):
        for nome in (".zarray", "0.0.0", "1.0.0"):
            assert os.path.samefile(sorgente / variabile / nome, destinazione / variabile / nome)
    assert os.path.samefile(sorgente / ".zgroup", destinazione / ".zgroup")
    for variabile in ("tp", "sf"):
        metadati_sorgente = sorgente / variabile / ".zarray"
        metadati_destinazione = destinazione / variabile / ".zarray"
        assert metadati_destinazione.read_text(encoding="utf-8") == f"{variabile} metadati"
        assert not os.path.samefile(metadati_sorgente, metadati_destinazione)
        assert not (destinazione / variabile / "1.0.0").exists()
    assert (destinazione / "tp" / "0.0.0").read_bytes() == b"accumulo a 6 ore"


def test_seconda_chiamata_non_cambia_nulla(tmp_path):
    sorgente = crea_sorgente(tmp_path)
    destinazione = tmp_path / "destinazione.zarr"
    clone_store_with_shared_chunks(sorgente, destinazione)
    prima = sorted(str(percorso.relative_to(destinazione)) for percorso in destinazione.rglob("*"))
    clone_store_with_shared_chunks(sorgente, destinazione)
    dopo = sorted(str(percorso.relative_to(destinazione)) for percorso in destinazione.rglob("*"))
    assert prima == dopo
