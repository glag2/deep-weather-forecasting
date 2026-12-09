"""Stima della correzione IFS - ERA5: le variabili non dipendono dalle esclusioni della config."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from scripts import stima_correzione_ifs

DINAMICHE = ("t2m", "tcc", "sd", "tp", "sf")


def _archivio(valore: float) -> xr.Dataset:
    tempi = [datetime(2025, 12, 1) + timedelta(hours=6 * passo) for passo in range(8)]
    forma = (len(tempi), 2, 3)
    return xr.Dataset(
        {
            nome: (("slot", "latitude", "longitude"), np.full(forma, valore, dtype=np.float32))
            for nome in DINAMICHE
        },
        coords={
            "valid_time": ("slot", np.array(tempi, dtype="datetime64[ns]")),
            "latitude": np.array([46.0, 45.75]),
            "longitude": np.array([12.0, 12.25, 12.5]),
        },
    )


def _leggi(percorso: Path) -> dict[str, np.ndarray]:
    with np.load(percorso) as dati:
        return {nome: dati[nome] for nome in dati.files}


def test_le_esclusioni_della_config_non_tolgono_variabili_dal_file(
    tmp_path: Path, monkeypatch
) -> None:
    # Store in memoria al posto degli Zarr su disco.
    archivi = {"ifs": _archivio(1.5), "era5": _archivio(1.0)}
    monkeypatch.setattr(stima_correzione_ifs, "STORE_IFS", "ifs")
    monkeypatch.setattr(
        stima_correzione_ifs,
        "xr",
        SimpleNamespace(open_zarr=lambda percorso, chunks=None: archivi[percorso]),
    )
    layout = SimpleNamespace(dynamic_variables=DINAMICHE)
    monkeypatch.setattr(
        stima_correzione_ifs, "load_checkpoint", lambda config, fold: (None, None, layout, None)
    )
    uscite = {}
    # Config di base e prove A/B, che tolgono tcc e sd dagli ingressi.
    for prova, escluse in (("base", ["tp", "sf"]), ("a_b", ["tp", "sf", "tcc", "sd"])):
        config = SimpleNamespace(
            zarr_path="era5", features=SimpleNamespace(exclude_input_variables=escluse)
        )
        monkeypatch.setattr(
            stima_correzione_ifs,
            "Config",
            SimpleNamespace(load=lambda percorso, project_root, config=config: config),
        )
        uscite[prova] = tmp_path / f"{prova}.npz"
        monkeypatch.setattr(
            sys, "argv", ["stima", "--config", f"{prova}.yaml", "--uscita", str(uscite[prova])]
        )
        stima_correzione_ifs.main()

    base, a_b = _leggi(uscite["base"]), _leggi(uscite["a_b"])
    # Config di base: stesse chiavi e stessa lista dei suoi ingressi (tutto tranne tp e sf).
    assert sorted(base) == ["conteggi", "escluso", "ore", "scarto", "variabili"]
    assert base["variabili"].tolist() == ["t2m", "tcc", "sd"]
    assert base["scarto"].shape == (3, 4, 2, 3)
    np.testing.assert_allclose(base["scarto"], 0.5)
    for nome in base:
        np.testing.assert_array_equal(a_b[nome], base[nome])
