"""Scelta dello store IFS con i campi in quota: lettore della valutazione e previsione operativa.

Le config senza u/v 850-700 e q850 fra gli ingressi leggono lo store e gli archivi di sempre;
quelle che li elencano in `variables.pressure` leggono lo store `_quota` accanto e, in esercizio,
i GRIB dell'archivio in quota. Lo stesso per la correzione IFS - ERA5 (`_quota` accanto), che
`stima_correzione_ifs.py --quota` produce senza toccare il file di base.
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from dwf.config import Config
from dwf.data.ingressi_ifs import (
    CAMPI_QUOTA,
    IngressiIfsError,
    LettoreIngressiIfs,
    campi_quota_della_config,
    correzione_ifs_per_variabili,
    store_ifs_per_variabili,
)
from dwf.data.operational import EXTENSION_FIELDS
from dwf.persistence import WEIGHTS_NAME
from dwf.train import fold_dir
from scripts import controlla_archivi as controllo
from scripts import previsione_operativa as operativa
from scripts import stima_correzione_ifs, valuta_per_quota

RADICE = Path(__file__).resolve().parents[1]
INIZIO = datetime(2025, 11, 21)
VARIABILI_ERA5 = ("t2m", "u10", *CAMPI_QUOTA)


class _LettoreFinto:
    """Lettore ERA5 in memoria: ogni campo vale 100 + indice dello slot."""

    def __init__(self, n_slot: int) -> None:
        self.n_slots = n_slot
        self.latitudes = np.array([46.0, 45.75], dtype=np.float32)
        self.longitudes = np.array([12.0, 12.25, 12.5], dtype=np.float32)
        self.static = {"z": np.zeros((2, 3), dtype=np.float32)}

    def valid_time(self, slot: int) -> datetime:
        return INIZIO + timedelta(hours=6 * slot)

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        base = (100.0 + np.arange(start, start + length, dtype=np.float32))[:, None, None]
        return {nome: np.broadcast_to(base, (length, 2, 3)).copy() for nome in VARIABILI_ERA5}


def _store(percorso: Path, variabili: tuple[str, ...], scarto: float, n_slot: int = 20) -> Path:
    """Store IFS sullo stesso asse di ERA5: ogni campo vale scarto + indice dello slot."""
    tempi = [INIZIO + timedelta(hours=6 * passo) for passo in range(n_slot)]
    valori = scarto + np.arange(n_slot, dtype=np.float32)[:, None, None]
    campo = np.broadcast_to(valori, (n_slot, 2, 3)).copy()
    xr.Dataset(
        {nome: (("slot", "latitude", "longitude"), campo) for nome in variabili},
        coords={
            "slot": np.arange(n_slot),
            "valid_time": ("slot", np.array(tempi, dtype="datetime64[ns]")),
            "latitude": [46.0, 45.75],
            "longitude": [12.0, 12.25, 12.5],
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return percorso


def _config(*nomi_pressione: str, escluse: tuple[str, ...] = ()) -> SimpleNamespace:
    voci = [SimpleNamespace(spec=SimpleNamespace(short_name=nome)) for nome in nomi_pressione]
    return SimpleNamespace(
        variables=SimpleNamespace(pressure=voci),
        features=SimpleNamespace(exclude_input_variables=list(escluse)),
    )


def test_store_scelto_dalle_variabili_richieste() -> None:
    assert tuple(EXTENSION_FIELDS) == CAMPI_QUOTA == ("u850", "v850", "q850", "u700", "v700")
    base = Path("datasets") / "era5_slots_ifs_oper.zarr"
    quota = Path("datasets") / "era5_slots_ifs_oper_quota.zarr"
    assert store_ifs_per_variabili(base, ["t2m", "u10", "q700", "t850", "z500"]) == base
    assert store_ifs_per_variabili(base, ["t2m", "u850"]) == quota
    assert store_ifs_per_variabili(quota, ["t2m", "u850"]) == quota


def test_il_lettore_legge_lo_store_in_quota_solo_se_servono_i_campi(tmp_path) -> None:
    base = _store(tmp_path / "ifs.zarr", ("t2m", "u10"), 0.0)
    _store(tmp_path / "ifs_quota.zarr", ("t2m", "u10", *CAMPI_QUOTA), 1000.0)

    vecchio = LettoreIngressiIfs(_LettoreFinto(20), base, ["t2m", "u10"], ingressi=3)
    assert vecchio.percorso_store == base
    assert np.allclose(vecchio.read_window(5, 6)["u10"][:3, 0, 0], [5, 6, 7])

    nuovo = LettoreIngressiIfs(
        _LettoreFinto(20), base, ["t2m", "u10", "u850", "q850"], ingressi=3
    )
    assert nuovo.percorso_store == tmp_path / "ifs_quota.zarr"
    finestra = nuovo.read_window(5, 6)
    assert np.allclose(finestra["u850"][:3, 0, 0], [1005, 1006, 1007])
    assert np.allclose(finestra["q850"][3:, 0, 0], [108, 109, 110])
    assert np.allclose(finestra["u10"][:3, 0, 0], [1005, 1006, 1007])
    assert nuovo.inizi_coperti(range(0, 10)) == list(range(0, 10))
    copia = pickle.loads(pickle.dumps(nuovo))
    assert copia.percorso_store == tmp_path / "ifs_quota.zarr"
    assert np.allclose(copia.read_window(2, 4)["u850"][:3, 0, 0], [1002, 1003, 1004])
    # I campi non chiesti restano quelli del lettore ERA5.
    assert np.allclose(copia.read_window(2, 4)["v700"][:3, 0, 0], [102, 103, 104])


def test_senza_store_in_quota_il_lettore_si_ferma(tmp_path) -> None:
    base = _store(tmp_path / "ifs.zarr", ("t2m", "u10"), 0.0)
    with pytest.raises(IngressiIfsError, match="converti_campi_quota_ifs"):
        LettoreIngressiIfs(_LettoreFinto(20), base, ["t2m", "u850"], ingressi=3)


def test_campi_in_quota_della_config() -> None:
    assert campi_quota_della_config(_config("t850", "q700", "z500", "t500")) == ()
    nuova = _config("z500", "t500", "t850", "q700", "v700", "u700", "q850", "v850", "u850")
    assert campi_quota_della_config(nuova) == CAMPI_QUOTA
    escluse = _config("u850", "v850", "q850", "u700", "v700", escluse=("u700", "tp"))
    assert campi_quota_della_config(escluse) == ("u850", "v850", "q850", "v700")


@pytest.mark.parametrize(
    "nome",
    ["h_6h_5g_base40.yaml", "h_6h_5g_sat40.yaml", "h_6h_base.yaml", "h_feat_1_sole.yaml"],
)
def test_le_config_esistenti_non_chiedono_campi_in_quota(nome) -> None:
    percorso = RADICE / "configs" / nome
    if not percorso.exists():
        pytest.skip(f"{nome} assente")
    config = Config.load(percorso, project_root=RADICE)
    assert campi_quota_della_config(config) == ()
    assert store_ifs_per_variabili(config.ifs_store_path, config.variables.dynamic_short_names) == (
        config.ifs_store_path
    )
    disponibili = {INIZIO: Path("a.grib2")}
    assert operativa.analisi_con_quota(config, disponibili)[0] is disponibili


def test_la_config_con_i_venti_in_quota_li_chiede_tutti() -> None:
    percorso = RADICE / "configs" / "h_6h_5g_sat_quota40.yaml"
    if not percorso.exists():
        pytest.skip("config della prova in quota assente")
    config = Config.load(percorso, project_root=RADICE)
    assert campi_quota_della_config(config) == CAMPI_QUOTA
    variabili = config.variables.dynamic_short_names
    assert store_ifs_per_variabili(config.ifs_store_path, variabili).name == (
        "era5_slots_ifs_oper_quota.zarr"
    )
    assert correzione_ifs_per_variabili(config.ifs_correction_path, variabili).name == (
        "correzione_ifs_era5_quota.npz"
    )


def _archivio_quota(cartella: Path, istanti: list[datetime]) -> None:
    voci = {}
    for istante in istanti:
        grib = cartella / f"{istante:%Y%m%d}" / f"{istante:%H}z" / f"{istante:%H}.selected.grib2"
        grib.parent.mkdir(parents=True, exist_ok=True)
        grib.write_bytes(b"GRIB")
        voci[f"{istante:%Y%m%d}/{istante:%H}z/0h"] = {
            "date": istante.date().isoformat(), "hour": istante.hour, "step_hours": 0,
            "grib": str(grib), "analysis_fields_missing": [], "selected_fields": list(CAMPI_QUOTA),
        }
    (cartella / "manifest.json").write_text(json.dumps(voci), encoding="utf-8")


def test_in_esercizio_solo_le_analisi_che_hanno_anche_i_campi_in_quota(tmp_path) -> None:
    istanti = [INIZIO + timedelta(hours=6 * passo) for passo in range(3)]
    disponibili = {istante: tmp_path / f"{passo}.grib2" for passo, istante in enumerate(istanti)}
    vecchia = _config("t850", "q700")
    assert operativa.analisi_con_quota(vecchia, disponibili, tmp_path / "quota") == (
        disponibili, {}, ()
    )
    _archivio_quota(tmp_path / "quota", istanti[:2])
    usabili, quota, campi = operativa.analisi_con_quota(
        _config(*CAMPI_QUOTA), disponibili, tmp_path / "quota"
    )
    assert campi == CAMPI_QUOTA
    assert list(usabili) == istanti[:2] and list(quota) == istanti[:2]
    assert usabili[istanti[0]] == disponibili[istanti[0]]


def test_campi_in_quota_della_finestra_in_ordine(monkeypatch) -> None:
    istanti = [INIZIO + timedelta(hours=6 * passo) for passo in range(3)]
    chiamate = []

    def decodifica(percorso, latitudini, longitudini, istante):
        chiamate.append(istante)
        passo = int(Path(percorso).stem)
        return {
            nome: np.full((latitudini.size, longitudini.size), 10.0 * numero + passo)
            for numero, nome in enumerate(CAMPI_QUOTA)
        }

    monkeypatch.setattr(operativa, "decodifica_campi_quota", decodifica)
    quota = {istante: Path(f"{passo}.grib2") for passo, istante in enumerate(istanti)}
    campi = operativa.campi_quota_per_istanti(
        quota, istanti, ("u850", "v700"), np.zeros(2), np.zeros(3)
    )
    assert set(campi) == {"u850", "v700"}
    assert campi["u850"].shape == (3, 2, 3) and campi["u850"].dtype == np.float32
    assert campi["u850"][:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert campi["v700"][:, 0, 0].tolist() == [40.0, 41.0, 42.0]
    assert chiamate == [np.datetime64(istante, "ns") for istante in istanti]


def _correzione(percorso: Path, variabili: tuple[str, ...], scarto: float) -> Path:
    np.savez_compressed(
        percorso,
        variabili=np.array(variabili),
        ore=np.array([0, 6, 12, 18]),
        scarto=np.full((len(variabili), 4, 2, 3), scarto, dtype=np.float32),
    )
    return percorso


def test_correzione_scelta_dalle_variabili_richieste() -> None:
    base = Path("datasets") / "correzione_ifs_era5.npz"
    quota = Path("datasets") / "correzione_ifs_era5_quota.npz"
    assert correzione_ifs_per_variabili(base, ["t2m", "q700"]) == base
    assert correzione_ifs_per_variabili(base, ["t2m", "v700"]) == quota
    assert correzione_ifs_per_variabili(quota, ["v700"]) == quota
    assert correzione_ifs_per_variabili(None, ["u850"]) is None


def test_il_lettore_usa_la_correzione_in_quota_e_si_ferma_senza(tmp_path) -> None:
    base = _store(tmp_path / "ifs.zarr", ("t2m", "u10"), 0.0)
    _store(tmp_path / "ifs_quota.zarr", ("t2m", "u10", *CAMPI_QUOTA), 1000.0)
    correzione = _correzione(tmp_path / "corr.npz", ("t2m", "u10"), 1.0)
    chiesti = ["t2m", "u850"]
    with pytest.raises(IngressiIfsError, match=r"stima_correzione_ifs\.py --quota"):
        LettoreIngressiIfs(_LettoreFinto(20), base, chiesti, ingressi=3, correzione=correzione)
    _correzione(tmp_path / "corr_quota.npz", ("t2m", "u10"), 1.0)
    with pytest.raises(IngressiIfsError, match="non copre"):
        LettoreIngressiIfs(_LettoreFinto(20), base, chiesti, ingressi=3, correzione=correzione)
    _correzione(tmp_path / "corr_quota.npz", ("t2m", "u10", *CAMPI_QUOTA), 2.0)
    nuovo = LettoreIngressiIfs(_LettoreFinto(20), base, chiesti, ingressi=3, correzione=correzione)
    assert nuovo.percorso_correzione == tmp_path / "corr_quota.npz"
    assert np.allclose(nuovo.read_window(5, 6)["u850"][:3, 0, 0], [1003, 1004, 1005])
    # Senza campi in quota: store e correzione quelli dati.
    vecchio = LettoreIngressiIfs(
        _LettoreFinto(20), base, ["t2m", "u10"], ingressi=3, correzione=correzione
    )
    assert vecchio.percorso_correzione == correzione
    assert np.allclose(vecchio.read_window(5, 6)["u10"][:3, 0, 0], [4, 5, 6])


def test_correzione_e_avvisi_in_esercizio(tmp_path) -> None:
    correzione = _correzione(tmp_path / "c.npz", ("t2m", "u850", "v850"), 0.0)
    assert operativa.campi_senza_correzione(correzione, CAMPI_QUOTA) == ["q850", "u700", "v700"]
    assert operativa.campi_senza_correzione(tmp_path / "assente.npz", ("u850",)) == ["u850"]
    istanti = [INIZIO + timedelta(hours=6 * passo) for passo in range(3)]
    dopo = [INIZIO + timedelta(hours=18), INIZIO + timedelta(hours=24)]
    assert operativa.avvisi_quota(istanti, istanti, istanti) == []
    (avviso,) = operativa.avvisi_quota(istanti, [*istanti, *dopo], istanti)
    assert "21/11 18, 22/11 00" in avviso and "ferma alle 21/11 12" in avviso


def test_la_cache_della_valutazione_segue_store_e_correzione_in_quota(
    tmp_path, monkeypatch
) -> None:
    config = Config.load(RADICE / "configs" / "default.yaml", project_root=tmp_path)
    pesi = fold_dir(config, 94) / WEIGHTS_NAME
    pesi.parent.mkdir(parents=True)
    pesi.write_bytes(b"pesi")
    correzioni = {
        "base": config.ifs_correction_path,
        "quota": correzione_ifs_per_variabili(config.ifs_correction_path, CAMPI_QUOTA),
    }
    for nome, percorso in correzioni.items():
        percorso.parent.mkdir(parents=True, exist_ok=True)
        percorso.write_bytes(nome.encode())
        chiesti = CAMPI_QUOTA if nome == "quota" else ()
        store = store_ifs_per_variabili(config.ifs_store_path, chiesti)
        store.mkdir(parents=True)
        (store / ".zmetadata").write_text(json.dumps({"store": nome}), encoding="utf-8")

    base = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True)
    monkeypatch.setattr(valuta_per_quota, "campi_quota_della_config", lambda _config: CAMPI_QUOTA)
    quota = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True)
    assert quota != base
    correzioni["base"].write_bytes(b"base 2")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) == quota
    correzioni["quota"].write_bytes(b"quota 2")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) != quota


def test_piano_di_p_chiede_anche_i_campi_in_quota(monkeypatch, tmp_path, capsys) -> None:
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    # Previsione del 30/11 salvata completa (`previsione_completa`): JSON del modello e CSV.
    modello = "h_6h_prova_base40"
    (tmp_path / f"2026113000_{modello}.csv").write_text("", encoding="utf-8")
    (tmp_path / f"2026113000_{modello}.json").write_text(
        json.dumps({"modello": modello}), encoding="utf-8"
    )
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", tmp_path)
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 20), datetime(2026, 12, 3), controllo.ORE_ANALISI
        )
    )
    # 27/11 06 sta nelle finestre del 01/12 e del 02/12, non in quella del 03/12.
    quota = analisi - {datetime(2026, 11, 27, 6)}

    def disponibili(archivi, campi=()):
        if list(archivi) == [controllo.ARCHIVIO_QUOTA]:
            assert campi == CAMPI_QUOTA
            return dict.fromkeys(quota)
        return dict.fromkeys(analisi)

    monkeypatch.setattr(controllo, "analisi_disponibili", disponibili)
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(analisi), analisi, set()))
    monkeypatch.setattr(controllo, "campi_quota_della_config", lambda _config: CAMPI_QUOTA)
    # Inizio di P fisso: quello vero dipende dal manifesto del congelamento.
    monkeypatch.setattr(controllo, "inizio_di_p", lambda: (date(2026, 11, 1), "prova"))
    controllo.stampa_piano([config], None, 0, datetime(2026, 12, 3, 9))
    uscita = capsys.readouterr().out
    assert [riga for riga in uscita.splitlines() if riga.startswith("DA_CALCOLARE")] == [
        "DA_CALCOLARE 0 2026-12-03T00"
    ]
    assert "2026-12-01T00 ingressi incompleti (mancano: campi in quota IFS 27/11 06)" in uscita
    assert controllo.quota_mancanti(datetime(2026, 12, 2), 21, analisi, quota) == [
        datetime(2026, 11, 27, 6)
    ]


def _dati_stima(valore: float, variabili: tuple[str, ...]) -> xr.Dataset:
    tempi = [datetime(2025, 12, 1) + timedelta(hours=6 * passo) for passo in range(8)]
    forma = (len(tempi), 2, 3)
    return xr.Dataset(
        {
            nome: (("slot", "latitude", "longitude"), np.full(forma, valore, dtype=np.float32))
            for nome in variabili
        },
        coords={
            "valid_time": ("slot", np.array(tempi, dtype="datetime64[ns]")),
            "latitude": [46.0, 45.75],
            "longitude": [12.0, 12.25, 12.5],
        },
    )


def test_stima_della_correzione_in_quota_senza_checkpoint(tmp_path, monkeypatch) -> None:
    dinamiche = ("t2m", "tp", *CAMPI_QUOTA)
    # Store in memoria al posto degli Zarr su disco, per nome.
    archivi = {
        "ifs_quota.zarr": _dati_stima(1.5, dinamiche),
        "era5_quota.zarr": _dati_stima(1.0, dinamiche),
    }
    monkeypatch.setattr(stima_correzione_ifs, "STORE_IFS", tmp_path / "ifs.zarr")
    monkeypatch.setattr(stima_correzione_ifs, "USCITA", tmp_path / "correzione.npz")
    monkeypatch.setattr(
        stima_correzione_ifs,
        "xr",
        SimpleNamespace(open_zarr=lambda percorso, chunks=None: archivi[Path(percorso).name]),
    )
    monkeypatch.setattr(
        stima_correzione_ifs,
        "spec_by_short_name",
        lambda nome: SimpleNamespace(kind="accumulated" if nome == "tp" else "instantaneous"),
    )

    def senza_checkpoint(_config, _fold):
        raise AssertionError("con --quota la correzione non chiede un checkpoint")

    monkeypatch.setattr(stima_correzione_ifs, "load_checkpoint", senza_checkpoint)
    config = SimpleNamespace(
        zarr_path=tmp_path / "era5_quota.zarr",
        variables=SimpleNamespace(dynamic_short_names=list(dinamiche)),
    )
    monkeypatch.setattr(
        stima_correzione_ifs, "Config", SimpleNamespace(load=lambda percorso, project_root: config)
    )
    monkeypatch.setattr(sys, "argv", ["stima", "--config", "quota.yaml", "--quota"])
    stima_correzione_ifs.main()
    assert not (tmp_path / "correzione.npz").exists()
    with np.load(tmp_path / "correzione_quota.npz") as dati:
        assert dati["variabili"].tolist() == ["t2m", *CAMPI_QUOTA]
        assert dati["scarto"].shape == (6, 4, 2, 3)
        np.testing.assert_allclose(dati["scarto"], 0.5)

    config.variables.dynamic_short_names = ["t2m", "tp"]
    with pytest.raises(SystemExit, match="campi in quota"):
        stima_correzione_ifs.main()
    argomenti = ["stima", "--config", "q.yaml", "--quota", "--uscita"]
    monkeypatch.setattr(sys, "argv", [*argomenti, str(tmp_path / "correzione.npz")])
    with pytest.raises(SystemExit):
        stima_correzione_ifs.main()
    assert not (tmp_path / "correzione.npz").exists()
