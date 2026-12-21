"""Test di `dwf.punto`: interpolazione, correzione di quota e lettura del tile DEM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dwf.punto import (
    GRADIENTE_TERMICO_K_PER_M,
    PDI_ARROTONDATO,
    centro_pdi,
    correggi_t2m_per_quota,
    interpola_al_punto,
    nome_tile_copernicus,
    previsione_al_punto,
    quota_da_tile,
)

LATITUDINI = np.array([47.0, 46.75, 46.5, 46.25])
LONGITUDINI = np.array([12.0, 12.25, 12.5, 12.75])


def _campo_lineare() -> np.ndarray:
    return 2.0 * LATITUDINI[:, None] + 3.0 * LONGITUDINI[None, :]


def test_interpolazione_esatta_su_campo_lineare_con_latitudini_decrescenti() -> None:
    valore = interpola_al_punto(_campo_lineare(), LATITUDINI, LONGITUDINI, 46.6, 12.4)
    assert valore == pytest.approx(2.0 * 46.6 + 3.0 * 12.4)


def test_interpolazione_su_nodo_e_con_assi_iniziali() -> None:
    campi = np.stack([_campo_lineare(), 10.0 * _campo_lineare()])
    valori = interpola_al_punto(campi, LATITUDINI, LONGITUDINI, 46.75, 12.25)
    assert valori == pytest.approx([2.0 * 46.75 + 3.0 * 12.25, 10.0 * (2.0 * 46.75 + 3.0 * 12.25)])


def test_punto_fuori_griglia_rifiutato() -> None:
    with pytest.raises(ValueError, match="fuori"):
        interpola_al_punto(_campo_lineare(), LATITUDINI, LONGITUDINI, 48.0, 12.4)


def test_correzione_di_quota_scalda_il_fondovalle() -> None:
    corretta = correggi_t2m_per_quota(np.array([0.0]), 1463.0, 951.0)
    assert corretta[0] == pytest.approx(-GRADIENTE_TERMICO_K_PER_M * 512.0)
    assert 2.5 < corretta[0] < 3.2


def test_previsione_al_punto_corregge_solo_t2m() -> None:
    quota = np.full((4, 4), 1463.0)
    campi = {"t2m": np.zeros((3, 4, 4)), "tcc": np.full((3, 4, 4), 0.5)}
    serie = previsione_al_punto(campi, LATITUDINI, LONGITUDINI, quota, 46.5, 12.47, 951.0)
    assert serie["t2m_griglia"] == pytest.approx(np.zeros(3))
    assert serie["t2m"] == pytest.approx(np.full(3, -GRADIENTE_TERMICO_K_PER_M * 512.0))
    assert serie["tcc"] == pytest.approx(np.full(3, 0.5))
    assert float(serie["quota_griglia_m"]) == pytest.approx(1463.0)


def test_nome_tile_copernicus() -> None:
    assert nome_tile_copernicus(46.5, 12.5) == "Copernicus_DSM_COG_10_N46_00_E012_00_DEM.tif"
    assert nome_tile_copernicus(-0.5, -0.5) == "Copernicus_DSM_COG_10_S01_00_W001_00_DEM.tif"


def test_quota_letta_dal_pixel_giusto(tmp_path: Path) -> None:
    from PIL import Image, TiffImagePlugin, TiffTags

    dati = np.zeros((10, 10), dtype=np.float32)
    dati[5, 4] = 951.0
    immagine = Image.fromarray(dati)
    tag = TiffImagePlugin.ImageFileDirectory_v2()
    tag[33550] = (0.1, 0.1, 0.0)
    tag.tagtype[33550] = TiffTags.DOUBLE
    tag[33922] = (0.0, 0.0, 0.0, 12.0, 47.0, 0.0)
    tag.tagtype[33922] = TiffTags.DOUBLE
    percorso = tmp_path / "tile.tif"
    immagine.save(percorso, tiffinfo=tag)
    # Riga 5 copre 46,5-46,4 N, colonna 4 copre 12,4-12,5 E.
    assert quota_da_tile(percorso, 46.45, 12.45) == pytest.approx(951.0)
    with pytest.raises(ValueError, match="fuori"):
        quota_da_tile(percorso, 45.5, 12.45)


def test_centro_pdi_da_ambiente_poi_env_poi_arrotondato(monkeypatch, tmp_path):
    file_env = tmp_path / ".env"
    monkeypatch.delenv("DWF_PDI", raising=False)
    assert centro_pdi(file_env) == PDI_ARROTONDATO
    file_env.write_text("DWF_PDI=45.25,11.75\n", encoding="utf-8")
    assert centro_pdi(file_env) == (45.25, 11.75)
    monkeypatch.setenv("DWF_PDI", "44.5, 10.5")
    assert centro_pdi(file_env) == (44.5, 10.5)
    monkeypatch.setenv("DWF_PDI", "144.5,10.5")
    with pytest.raises(ValueError, match="DWF_PDI"):
        centro_pdi(file_env)
