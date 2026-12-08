"""Test offline di `dwf.data.dem`: estrazione del pacchetto e domini ammessi per il token."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from dwf.data.dem import DemError, estrai_dem, host_cdse


def _pacchetto(percorso: Path, nomi: list[str]) -> Path:
    with zipfile.ZipFile(percorso, "w") as archivio:
        for nome in nomi:
            archivio.writestr(nome, nome.encode())
    return percorso


def test_estrae_solo_la_quota_e_non_i_livelli_ausiliari(tmp_path: Path) -> None:
    base = "Copernicus_DSM_10_N46_00_E012_00"
    pacchetto = _pacchetto(
        tmp_path / "p.zip",
        [
            f"{base}/DEM/{base}_DEM.tif",
            f"{base}/AUXFILES/{base}_EDM.tif",
            f"{base}/AUXFILES/{base}_DEM.tif.aux.xml",
        ],
    )
    destinazione = estrai_dem(pacchetto, tmp_path / "dem" / "tile.tif")
    assert destinazione.read_bytes() == f"{base}/DEM/{base}_DEM.tif".encode()
    assert not destinazione.with_suffix(".tif.part").exists()


def test_pacchetto_senza_quota_rifiutato(tmp_path: Path) -> None:
    pacchetto = _pacchetto(tmp_path / "p.zip", ["x/AUXFILES/x_WBM.tif"])
    with pytest.raises(DemError, match="una sola quota"):
        estrai_dem(pacchetto, tmp_path / "tile.tif")


@pytest.mark.parametrize(
    ("url", "ammesso"),
    [
        ("https://download.dataspace.copernicus.eu/odata/v1/Products(x)/$value", True),
        ("https://zipper.dataspace.copernicus.eu/x", True),
        ("http://download.dataspace.copernicus.eu/x", False),
        ("https://dataspace.copernicus.eu.evil.example/x", False),
        ("https://evil.example/?h=dataspace.copernicus.eu", False),
    ],
)
def test_token_solo_verso_cdse_in_https(url: str, ammesso: bool) -> None:
    assert host_cdse(url) is ammesso
