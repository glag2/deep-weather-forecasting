"""Mesi, slot e aggregazione a 6 ore dello scaricamento INCA (senza rete)."""

import shutil
import sys
from dataclasses import replace
from datetime import date, datetime

import h5py
import numpy as np
import xarray as xr

from scripts import scarica_inca
from scripts.scarica_inca import (
    VARIABILI,
    VERSIONI,
    aggiungi_orografia,
    aggrega,
    istante_di,
    mesi,
    prepara_store,
    slot_del_mese,
    slot_di,
)


def _ore(inizio: str, numero: int) -> np.ndarray:
    return np.datetime64(inizio, "s") + np.arange(numero).astype("timedelta64[h]")


def test_le_due_versioni_danno_le_stesse_variabili_con_file_e_mesi_propri():
    for versione in VERSIONI.values():
        assert set(versione.parametri) == set(VARIABILI)
    assert (
        VERSIONI[2]
        .url.format(parametro="2t", mese=date(2026, 10, 1))
        .endswith("inca-v2-1h-1km/filelisting/2t/inca_hourly_2t_202610.nc")
    )
    assert (
        VERSIONI[1]
        .url.format(parametro="RR", mese=date(2012, 3, 1))
        .endswith("inca-v1-1h-1km/filelisting/RR/INCAL_HOURLY_RR_201203.nc")
    )
    assert mesi(date(2026, 1, 1), date(2026, 11, 1), VERSIONI[2].primo_mese) == [
        date(2026, 10, 1),
        date(2026, 11, 1),
    ]
    assert VERSIONI[1].store != VERSIONI[2].store


def test_slot_sull_asse_era5_e_mesi_dal_primo_di_inca():
    assert slot_di(datetime(2002, 1, 1)) == 0
    assert istante_di(13441) == datetime(2011, 3, 15, 6)
    assert mesi(date(2010, 5, 1), date(2011, 5, 1)) == [
        date(2011, 3, 1),
        date(2011, 4, 1),
        date(2011, 5, 1),
    ]
    novembre = slot_del_mese(date(2026, 11, 1))
    assert len(novembre) == 30 * 4
    assert istante_di(novembre.start) == datetime(2026, 11, 1)


def test_istante_somma_e_media_sulle_sei_ore_precedenti():
    ore = _ore("2026-11-20T00", 13)
    valori = np.arange(13, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)
    slot = [slot_di(datetime(2026, 11, 20, 6)), slot_di(datetime(2026, 11, 20, 12))]
    np.testing.assert_allclose(aggrega(ore, valori, slot, "istante")[:, 0, 0], [6.0, 12.0])
    np.testing.assert_allclose(
        aggrega(ore, np.ones_like(valori), slot, "somma")[:, 0, 0], [6.0, 6.0]
    )
    np.testing.assert_allclose(aggrega(ore, valori, slot, "media")[:, 0, 0], [3.5, 9.5])


def test_finestra_incompleta_lascia_nan_solo_sulle_cumulate():
    ore = _ore("2026-11-20T03", 4)
    valori = np.ones((4, 2, 3), np.float32)
    slot = [slot_di(datetime(2026, 11, 20, 6))]
    assert np.isfinite(aggrega(ore, valori, slot, "istante")).all()
    assert np.isnan(aggrega(ore, valori, slot, "somma")).all()


def test_orografia_conserva_gli_attributi_dello_store(tmp_path, monkeypatch):
    # Il 26/11 l'orografia aveva cancellato `dataset_inca`: la v2 non si aggiornava piu'.
    versione = VERSIONI[2]
    y_store = np.array([220_000, 221_000])
    x_store = np.array([232_000, 233_000, 234_000])
    lat, lon = np.meshgrid([46.6, 46.5], [12.1, 12.2, 12.3], indexing="ij")
    store = tmp_path / "inca.zarr"
    prepara_store(store, 0, {"x": x_store, "y": y_store, "lat": lat, "lon": lon}, versione)

    def dem_finto(url: str, destinazione) -> bool:
        y = np.array([219_000, 220_000, 221_000, 222_000])
        x = np.array([231_000, 232_000, 233_000, 234_000])
        with h5py.File(destinazione, "w") as dem:
            dem["x"], dem["y"] = x, y
            dem["ZH"] = np.arange(y.size * x.size, dtype=np.float32).reshape(y.size, x.size)
        return True

    monkeypatch.setattr(scarica_inca, "scarica_file", dem_finto)
    aggiungi_orografia(store, versione)
    with xr.open_zarr(store, consolidated=True) as letto:
        assert letto.attrs["dataset_inca"] == versione.dataset
        np.testing.assert_array_equal(letto["quota"].values, [[5, 6, 7], [9, 10, 11]])


def test_l_asse_allungato_conserva_gli_attributi_dello_store(tmp_path):
    # Il 02/12 l'allungamento dell'asse a inizio mese aveva di nuovo cancellato `dataset_inca`.
    versione = VERSIONI[2]
    lat, lon = np.meshgrid([46.6, 46.5], [12.1, 12.2, 12.3], indexing="ij")
    coordinate = {
        "x": np.array([232_000, 233_000, 234_000]),
        "y": np.array([220_000, 221_000]),
        "lat": lat,
        "lon": lon,
    }
    store = tmp_path / "inca.zarr"
    prepara_store(store, 0, coordinate, versione)
    prepara_store(store, scarica_inca.SLOT_PER_CHUNK, coordinate, versione)
    with xr.open_zarr(store, consolidated=True) as letto:
        assert letto.sizes["slot"] == 2 * scarica_inca.SLOT_PER_CHUNK
        assert letto.attrs == scarica_inca.attributi_store(versione)


class _DataHubFinto:
    """File mensili sintetici come quelli del Data Hub, pubblicati fino a `ultima_ora`."""

    def __init__(self, ultima_ora: str) -> None:
        self.ultima_ora = np.datetime64(ultima_ora, "h")
        self.richieste: list[tuple[str, str]] = []

    def __call__(self, url: str, destinazione, limite=None) -> bool:
        _, parametro, mese = url.split("/")
        self.richieste.append((parametro, mese))
        inizio = np.datetime64(f"{mese}-01T00", "h")
        fine_mese = (inizio.astype("datetime64[M]") + 1).astype("datetime64[h]")
        ore = np.arange(inizio, min(fine_mese, self.ultima_ora + 1), dtype="datetime64[h]")
        if ore.size == 0:
            return False
        ore_1961 = (ore - np.datetime64("1961-01-01T00", "h")).astype(np.int64)
        # Un valore diverso per ogni ora e cella: un'ora sbagliata o mancante cambia gli slot.
        interi = (ore_1961 % 997)[:, None, None] + np.arange(9).reshape(1, 3, 3)
        with h5py.File(destinazione, "w") as file:
            file["x"] = np.array([231_000, 232_000, 233_000])  # la prima colonna e' fuori
            file["y"] = np.array([222_000, 221_000, 220_000])
            file["lat"], file["lon"] = np.meshgrid([46.7, 46.6, 46.5], [12.1, 12.2, 12.3])
            file["time"] = ore_1961 * 3600
            dati = file.create_dataset(parametro, data=interi.astype(np.int16))
            dati.attrs["scale_factor"] = np.array([0.1], dtype=np.float32)
            dati.attrs["_FillValue"] = np.array([-9999], dtype=np.int16)
        return True


def _versione_finta(monkeypatch, primo_mese: date) -> None:
    """Versione 1 sul Data Hub finto, con una variabile istantanea, una somma e una media."""
    versione = replace(VERSIONI[1], url="finto/{parametro}/{mese:%Y-%m}", primo_mese=primo_mese)
    monkeypatch.setitem(scarica_inca.VERSIONI, 1, versione)
    variabili = {nome: VARIABILI[nome] for nome in ("t2m", "tp6", "gl")}
    monkeypatch.setattr(scarica_inca, "VARIABILI", variabili)


def _scarica(monkeypatch, store, da: str, a: str) -> None:
    argomenti = ["--da", da, "--a", a, "--store", str(store), "--min-free-gb", "0"]
    monkeypatch.setattr(sys, "argv", ["scarica_inca.py", *argomenti])
    scarica_inca.main()


def _leggi(store, primo: date, ultimo: date) -> dict[str, np.ndarray]:
    slot = slice(slot_del_mese(primo).start, slot_del_mese(ultimo).stop)
    with xr.open_zarr(store, consolidated=True) as letto:
        return {nome: letto[nome].isel(slot=slot).values for nome in ("t2m", "tp6", "gl")}


def test_ripresa_mese_per_mese_uguale_al_run_continuo(tmp_path, monkeypatch):
    # R07: un mese gia' nel manifest non passava le sue ultime ore al mese dopo: tp6 e gl delle
    # 00 del primo del mese restavano NaN a ogni ripresa (01/11 e 01/12/2026 negli store veri).
    _versione_finta(monkeypatch, date(2026, 12, 1))
    data_hub = _DataHubFinto("2027-03-02T05")
    monkeypatch.setattr(scarica_inca, "scarica_file", data_hub)
    _scarica(monkeypatch, tmp_path / "continuo.zarr", "2026-12", "2027-03")
    # Un avvio per mese, a cavallo dell'anno e di febbraio; il mese in corso si riscarica.
    for ultimo in ("2026-12", "2027-01", "2027-02", "2027-03", "2027-03"):
        _scarica(monkeypatch, tmp_path / "ripreso.zarr", "2026-12", ultimo)
    atteso = _leggi(tmp_path / "continuo.zarr", date(2026, 12, 1), date(2027, 3, 1))
    letto = _leggi(tmp_path / "ripreso.zarr", date(2026, 12, 1), date(2027, 3, 1))
    for nome, valori in atteso.items():
        np.testing.assert_array_equal(letto[nome], valori, err_msg=nome)
    for mese in (date(2027, 1, 1), date(2027, 2, 1), date(2027, 3, 1)):
        riga = slot_del_mese(mese).start - slot_del_mese(date(2026, 12, 1)).start
        assert np.isfinite(letto["tp6"][riga]).all() and np.isfinite(letto["gl"][riga]).all()
    # Il primo mese della versione non ha ore prima: niente richiesta, primo slot vuoto.
    assert np.isnan(letto["gl"][0]).all() and ("GL", "2026-11") not in data_hub.richieste
    # Le ultime ore dei mesi completi vengono dalle code conservate, non riscaricate.
    assert data_hub.richieste.count(("GL", "2027-01")) == 2


def test_senza_coda_le_ultime_ore_vengono_dal_file_del_mese_prima(tmp_path, monkeypatch):
    # Store scritti prima delle code: alla ripresa si riscarica il mese prima, solo per le
    # variabili cumulate, e la sua coda resta per gli avvii successivi.
    _versione_finta(monkeypatch, date(2026, 10, 1))
    data_hub = _DataHubFinto("2026-12-02T05")
    monkeypatch.setattr(scarica_inca, "scarica_file", data_hub)
    _scarica(monkeypatch, tmp_path / "continuo.zarr", "2026-10", "2026-12")
    _scarica(monkeypatch, tmp_path / "ripreso.zarr", "2026-10", "2026-11")
    shutil.rmtree(tmp_path / "ripreso.zarr_code", ignore_errors=True)
    data_hub.richieste.clear()
    _scarica(monkeypatch, tmp_path / "ripreso.zarr", "2026-10", "2026-12")
    atteso = _leggi(tmp_path / "continuo.zarr", date(2026, 10, 1), date(2026, 12, 1))
    letto = _leggi(tmp_path / "ripreso.zarr", date(2026, 10, 1), date(2026, 12, 1))
    for nome, valori in atteso.items():
        np.testing.assert_array_equal(letto[nome], valori, err_msg=nome)
    mese_in_corso = [("GL", "2026-12"), ("RR", "2026-12"), ("T2M", "2026-12")]
    assert sorted(data_hub.richieste) == sorted(
        [*mese_in_corso, ("GL", "2026-11"), ("RR", "2026-11")]
    )
    data_hub.richieste.clear()
    _scarica(monkeypatch, tmp_path / "ripreso.zarr", "2026-10", "2026-12")
    assert sorted(data_hub.richieste) == mese_in_corso


def test_il_tetto_di_banda_distanzia_i_pezzi_anche_fra_thread():
    adesso = [100.0]
    attese: list[float] = []

    def dormi(secondi: float) -> None:
        attese.append(secondi)

    limite = scarica_inca.LimiteBanda(1000, orologio=lambda: adesso[0], dormi=dormi)
    limite.consuma(500)
    limite.consuma(500)
    limite.consuma(1000)
    assert attese == [0.5, 1.0]
    adesso[0] = 110.0
    limite.consuma(100)
    assert attese == [0.5, 1.0]
