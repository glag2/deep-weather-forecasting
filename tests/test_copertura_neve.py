"""Test offline di `dwf.data.copertura_neve`: lettura GeoTIFF, pacchetto e aggregazione."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from dwf.data.copertura_neve import (
    NESSUN_DATO,
    ClienteCdse,
    CoperturaNeveError,
    GrigliaSorgente,
    aggrega_su_griglia,
    estrai_tif,
    leggi_geotiff,
)

# Chiavi GeoTIFF minime: modello geografico, pixel come area, EPSG:4326.
_CHIAVI_4326 = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)


def _geotiff(
    valori: np.ndarray, lon: float, lat: float, passo: float, chiavi=_CHIAVI_4326
) -> bytes:
    etichette = ImageFileDirectory_v2()
    etichette[33550] = (passo, passo, 0.0)
    etichette[33922] = (0.0, 0.0, 0.0, lon, lat, 0.0)
    etichette[34735] = chiavi
    buffer = io.BytesIO()
    Image.fromarray(valori.astype(np.uint8)).save(buffer, format="TIFF", tiffinfo=etichette)
    return buffer.getvalue()


def test_legge_valori_e_georeferenziazione() -> None:
    valori = np.array([[100, 200], [255, 150]], dtype=np.uint8)
    letti, griglia = leggi_geotiff(_geotiff(valori, -11.0, 72.0, 0.005))
    assert letti.tolist() == valori.tolist()
    assert griglia == GrigliaSorgente(-11.0, 72.0, 0.005)


def test_rifiuta_pixel_come_punto() -> None:
    chiavi = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 2, 2048, 0, 1, 4326)
    with pytest.raises(CoperturaNeveError, match="pixel come area"):
        leggi_geotiff(_geotiff(np.zeros((2, 2)), 0.0, 0.0, 0.1, chiavi))


def test_estrae_l_unico_tif() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archivio:
        archivio.writestr("cartella/prodotto.tiff", b"tif")
        archivio.writestr("cartella/leggimi.xml", b"xml")
    assert estrai_tif(buffer.getvalue()) == b"tif"


def test_aggrega_frazione_e_pixel_validi_per_cella() -> None:
    # Reticolo H con passo 1 grado e celle centrate su 10/11 E, 46/45 N; sorgente a 0,5 gradi
    # con angolo nord-ovest in 9,5 E 46,5 N: ogni cella copre 2x2 pixel.
    latitudini, longitudini = np.array([46.0, 45.0]), np.array([10.0, 11.0])
    valori = np.array(
        [
            [100, 200, 150, 150],
            [255, 200, 255, 255],
            [100, 100, 255, 255],
            [100, 100, 255, 255],
        ],
        dtype=np.uint8,
    )
    frazione, validi = aggrega_su_griglia(
        valori, GrigliaSorgente(9.5, 46.5, 0.5), latitudini, longitudini
    )
    assert frazione.tolist() == [[67, 50], [0, NESSUN_DATO]]
    assert validi.tolist() == [[75, 50], [100, 0]]


def test_celle_fuori_dalla_sorgente_restano_senza_dati() -> None:
    latitudini, longitudini = np.array([47.0, 46.0, 45.0]), np.array([9.0, 10.0, 11.0])
    valori = np.full((2, 2), 200, dtype=np.uint8)
    frazione, validi = aggrega_su_griglia(
        valori, GrigliaSorgente(9.5, 46.5, 0.5), latitudini, longitudini
    )
    assert frazione[1, 1] == 100 and validi[1, 1] == 100
    assert (frazione[[0, 2], :] == NESSUN_DATO).all() and (frazione[:, [0, 2]] == NESSUN_DATO).all()


def test_rifiuta_reticoli_non_allineati() -> None:
    with pytest.raises(CoperturaNeveError, match="allineato"):
        aggrega_su_griglia(
            np.zeros((4, 4), dtype=np.uint8),
            GrigliaSorgente(9.6, 46.5, 0.5),
            np.array([46.0, 45.0]),
            np.array([10.0, 11.0]),
        )


def test_il_token_non_parte_verso_un_host_non_cdse() -> None:
    cliente = ClienteCdse("utente", "segreto")
    cliente._sessione.headers["Authorization"] = "Bearer finto"
    cliente._sessione.get = lambda *a, **k: pytest.fail("richiesta inviata")  # type: ignore[method-assign]

    with pytest.raises(CoperturaNeveError, match="non CDSE"):
        cliente._segui("https://esempio.invalid/prodotto")
