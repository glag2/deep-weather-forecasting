"""Copia con hardlink dello store ERA5 per gli accumuli a 6 ore: una copia interrotta riprende."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.aggiorna_accumulo_6h import (
    block_to_prefetch,
    clone_store_with_shared_chunks,
    mark_store_6h,
    months_to_prefetch,
    split_by_valid_month,
)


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


def test_richiesta_annuale_solo_mesi_mancanti_e_mese_di_confine(tmp_path):
    config = SimpleNamespace(raw_dir=tmp_path)
    mesi = [(2002, mese) for mese in range(1, 13)] + [(2003, 1)]
    manifest = {"2002-01": {}, "2002-02": {}}
    # Il GRIB di febbraio resta (marzo ne legge l'ultima ora), maggio e' gia' scaricato.
    (tmp_path / "accumulated_2002-02.grib").write_bytes(b"x")
    (tmp_path / "accumulated_2002-05.grib").write_bytes(b"x")

    assert months_to_prefetch(config, 2002, mesi, manifest) == [3, 4, 6, 7, 8, 9, 10, 11, 12]
    (tmp_path / "accumulated_2002-02.grib").unlink()
    assert months_to_prefetch(config, 2002, mesi, manifest)[0] == 2
    assert months_to_prefetch(config, 2003, mesi, {}) == [1]
    fatti = {f"2002-{mese:02d}": {} for mese in range(1, 13)}
    assert months_to_prefetch(config, 2002, mesi, fatti) == []


def test_blocco_di_anni_con_gli_stessi_mesi_mancanti(tmp_path):
    config = SimpleNamespace(raw_dir=tmp_path)
    # Periodo 2002-01 -> 2007-08: l'ultimo anno e' parziale.
    mesi = [(anno, mese) for anno in range(2002, 2008) for mese in range(1, 13)]
    mesi = [(anno, mese) for anno, mese in mesi if (anno, mese) <= (2007, 8)]
    manifest = {"2002-01": {}, "2002-02": {}}
    (tmp_path / "accumulated_2002-02.grib").write_bytes(b"x")

    # Il 2002 parziale va da solo; poi blocchi di tre anni interi; il 2007 parziale da solo.
    assert block_to_prefetch(config, 2002, mesi, manifest, 3) == ([2002], list(range(3, 13)))
    tutti = list(range(1, 13))
    assert block_to_prefetch(config, 2003, mesi, manifest, 3) == ([2003, 2004, 2005], tutti)
    assert block_to_prefetch(config, 2006, mesi, manifest, 3) == ([2006], tutti)
    assert block_to_prefetch(config, 2007, mesi, manifest, 3) == ([2007], list(range(1, 9)))
    # Un anno gia' scaricato in parte spezza il blocco.
    (tmp_path / "accumulated_2004-06.grib").write_bytes(b"x")
    assert block_to_prefetch(config, 2003, mesi, manifest, 3) == ([2003], tutti)


def test_divisione_per_istante_valido(tmp_path):
    eccodes = pytest.importorskip("eccodes")
    annuale = tmp_path / "accumulated_2002.grib"
    # (data di riferimento, ora, passo finale): l'istante valido decide il mese.
    messaggi = [(20011231, 1800, 6), (20020131, 1800, 5), (20020131, 1800, 6), (20020201, 600, 1)]
    with annuale.open("wb") as file:
        for data, ora, passo in messaggi:
            messaggio = eccodes.codes_grib_new_from_samples("GRIB2")
            eccodes.codes_set(messaggio, "dataDate", data)
            eccodes.codes_set(messaggio, "dataTime", ora)
            eccodes.codes_set(messaggio, "productDefinitionTemplateNumber", 8)
            eccodes.codes_set(messaggio, "endStep", passo)
            file.write(eccodes.codes_get_message(messaggio))
            eccodes.codes_release(messaggio)

    scritti = split_by_valid_month(annuale, SimpleNamespace(raw_dir=tmp_path))

    assert [percorso.name for percorso in scritti] == [
        "accumulated_2002-01.grib",
        "accumulated_2002-02.grib",
    ]
    conteggi = []
    for percorso in scritti:
        with percorso.open("rb") as file:
            conteggi.append(eccodes.codes_count_in_file(file))
    # Il messaggio partito il 31/12/2001 alle 18 vale il 01/01/2002 alle 00: va in gennaio.
    assert conteggi == [2, 2]
    assert not list(tmp_path.glob("*.partial"))


def test_la_finestra_di_6_ore_si_dichiara_senza_toccare_lo_store_a_1_ora(tmp_path) -> None:
    import numpy as np
    import xarray as xr
    import zarr

    sorgente = tmp_path / "uno.zarr"
    xr.Dataset(
        {"tp": (("slot",), np.zeros(4, np.float32))}, attrs={"accum_window_hours": 1}
    ).to_zarr(sorgente, zarr_format=2, consolidated=True)
    destinazione = tmp_path / "sei.zarr"
    clone_store_with_shared_chunks(sorgente, destinazione)
    # Come nello store vero: la radice e' lo stesso file nei due store.
    assert os.path.samefile(sorgente / ".zattrs", destinazione / ".zattrs")

    mark_store_6h(destinazione)

    assert zarr.open_group(str(sorgente), mode="r").attrs["accum_window_hours"] == 1
    with xr.open_zarr(sorgente, consolidated=True) as uno:
        assert uno.attrs["accum_window_hours"] == 1
    with xr.open_zarr(destinazione, consolidated=True) as sei:
        assert sei.attrs["accum_window_hours"] == 6
        assert sei.attrs["accum_alignment"] == "precedente"
