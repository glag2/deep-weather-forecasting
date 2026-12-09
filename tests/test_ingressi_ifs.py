"""Ingressi IFS al posto di quelli ERA5 nei primi slot della finestra (todo A11)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from dwf.data.ingressi_ifs import (
    VARIABILE_SCRITTO,
    IngressiIfsError,
    LettoreDifferenzeIfs,
    LettoreIngressiIfs,
)

INIZIO = datetime(2025, 11, 21)
ORE = 6
ORE_SLOT = (0, 6, 12, 18)


class _LettoreFinto:
    """Lettore ERA5 in memoria: ogni campo vale 100 + indice dello slot."""

    def __init__(self, n_slot: int) -> None:
        self.n_slots = n_slot
        self.latitudes = np.array([46.0, 45.75], dtype=np.float32)
        self.longitudes = np.array([12.0, 12.25, 12.5], dtype=np.float32)
        self.static = {"z": np.zeros((2, 3), dtype=np.float32)}

    def valid_time(self, slot: int) -> datetime:
        return INIZIO + timedelta(hours=ORE * slot)

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        base = (100.0 + np.arange(start, start + length, dtype=np.float32))[:, None, None]
        forma = (length, 2, 3)
        return {nome: np.broadcast_to(base, forma).copy() for nome in ("t2m", "u10", "tp")}


def _store_ifs(percorso, n_slot: int, scarto_slot: int = 0, buco: int | None = None):
    """Store IFS che inizia `scarto_slot` slot dopo ERA5; ogni campo vale l'indice ERA5."""
    tempi = [INIZIO + timedelta(hours=ORE * (scarto_slot + passo)) for passo in range(n_slot)]
    valori = np.arange(scarto_slot, scarto_slot + n_slot, dtype=np.float32)[:, None, None]
    campo = np.broadcast_to(valori, (n_slot, 2, 3)).copy()
    if buco is not None:
        campo[buco - scarto_slot] = np.nan
    xr.Dataset(
        {nome: (("slot", "latitude", "longitude"), campo) for nome in ("t2m", "u10", "tp")},
        coords={
            "slot": np.arange(n_slot),
            "valid_time": ("slot", np.array(tempi, dtype="datetime64[ns]")),
            "latitude": [46.0, 45.75],
            "longitude": [12.0, 12.25, 12.5],
        },
    ).to_zarr(percorso, consolidated=True)
    return percorso


def test_i_primi_slot_diventano_ifs_e_il_resto_resta_era5(tmp_path) -> None:
    lettore = LettoreIngressiIfs(
        _LettoreFinto(20), _store_ifs(tmp_path / "ifs.zarr", 20), ["t2m", "u10"], ingressi=3
    )
    finestra = lettore.read_window(5, 6)
    # t2m e' in kelvin nello store e passa a gradi Celsius come nel lettore ERA5.
    assert np.allclose(finestra["t2m"][:3, 0, 0], np.array([5, 6, 7]) - 273.15)
    assert np.allclose(finestra["u10"][:3, 0, 0], [5, 6, 7])
    assert np.allclose(finestra["u10"][3:, 0, 0], [108, 109, 110])
    assert np.allclose(finestra["tp"][:, 0, 0], np.arange(105, 111))


def test_la_correzione_si_toglie_per_ora_del_giorno(tmp_path) -> None:
    correzione = tmp_path / "correzione.npz"
    scarto = np.zeros((1, 4, 2, 3), dtype=np.float32)
    scarto[0, 1] = 2.0  # solo alle 06 UTC
    np.savez(correzione, variabili=np.array(["u10"]), ore=np.array([0, 6, 12, 18]), scarto=scarto)
    lettore = LettoreIngressiIfs(
        _LettoreFinto(20), _store_ifs(tmp_path / "ifs.zarr", 20), ["u10"],
        ingressi=4, correzione=correzione,
    )
    finestra = lettore.read_window(0, 4)
    assert np.allclose(finestra["u10"][:, 0, 0], [0, 1 - 2, 2, 3])


def test_inizi_coperti_esclude_slot_assenti_o_non_finiti(tmp_path) -> None:
    lettore = LettoreIngressiIfs(
        _LettoreFinto(20), _store_ifs(tmp_path / "ifs.zarr", 15, scarto_slot=2, buco=9),
        ["t2m"], ingressi=3,
    )
    # Coperti: slot 2-16 tranne il 9 (NaN).
    assert lettore.inizi_coperti(range(0, 18)) == [2, 3, 4, 5, 6, 10, 11, 12, 13, 14]
    with pytest.raises(IngressiIfsError):
        lettore.read_window(0, 3)


def test_la_cache_del_lettore_era5_non_viene_toccata(tmp_path) -> None:
    base = _LettoreFinto(20)
    letta = base.read_window(5, 6)
    base.read_window = lambda start, length: letta
    lettore = LettoreIngressiIfs(base, _store_ifs(tmp_path / "ifs.zarr", 20), ["u10"], ingressi=3)
    lettore.read_window(5, 6)
    assert np.allclose(letta["u10"][:, 0, 0], np.arange(105, 111))


def test_si_ricostruisce_dopo_la_serializzazione(tmp_path) -> None:
    import pickle

    lettore = LettoreIngressiIfs(
        _LettoreFinto(20), _store_ifs(tmp_path / "ifs.zarr", 20), ["u10"], ingressi=3
    )
    copia = pickle.loads(pickle.dumps(lettore))
    assert np.allclose(copia.read_window(2, 4)["u10"][:3, 0, 0], [2, 3, 4])
    assert copia.n_slots == 20


def _store_differenze(percorso, n_istanti: int, buco: int | None = None, completo: bool = True):
    """Differenze ogni 6 ore da INIZIO senza l'istante `buco`: in t2m ogni istante vale la sua
    posizione nella serie completa, in u10 l'opposto, in v10 il doppio. Se non `completo`,
    all'ultimo istante manca il segno di fine costruzione."""
    passi = [passo for passo in range(n_istanti) if passo != buco]
    tempi = [INIZIO + timedelta(hours=ORE * passo) for passo in passi]
    campo = np.broadcast_to(np.array(passi, dtype=np.float32)[:, None, None], (len(passi), 2, 3))
    scritto = np.ones(len(passi), dtype=np.uint8)
    scritto[-1] = int(completo)
    dimensioni = ("istante", "latitude", "longitude")
    xr.Dataset(
        {
            "t2m": (dimensioni, campo),
            "u10": (dimensioni, -campo),
            "v10": (dimensioni, 2 * campo),
            VARIABILE_SCRITTO: ("istante", scritto),
        },
        coords={
            "valid_time": ("istante", np.array(tempi, dtype="datetime64[ns]")),
            "slot": ("istante", np.array(passi, dtype=np.int32)),
            "latitude": [46.0, 45.75],
            "longitude": [12.0, 12.25, 12.5],
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return percorso


def test_le_sequenze_di_differenze_sono_consecutive_e_partono_all_ora_chiesta(tmp_path) -> None:
    lettore = LettoreDifferenzeIfs(
        _store_differenze(tmp_path / "differenze.zarr", 40, buco=17),
        lunghezza=5, forma=(2, 3), ore=ORE_SLOT,
    )
    # Inizi completi 0-12 e 18-35 (31), per ora del primo istante.
    assert lettore.sequenze_per_ora == {0: 8, 6: 7, 12: 8, 18: 8}
    generatore = np.random.default_rng(0)
    for ora in ORE_SLOT:
        for _ in range(30):
            sequenza = lettore.sequenza(ora, generatore)
            passi = sequenza["t2m"][:, 0, 0]
            assert np.array_equal(np.diff(passi), np.ones(4))
            assert (INIZIO + timedelta(hours=ORE * float(passi[0]))).hour == ora
            assert np.array_equal(sequenza["u10"], -sequenza["t2m"])
            assert np.array_equal(sequenza["v10"], 2 * sequenza["t2m"])


def test_il_lettore_delle_differenze_rifiuta_store_incompleti_o_non_adatti(tmp_path) -> None:
    store = _store_differenze(tmp_path / "differenze.zarr", 12)
    with pytest.raises(IngressiIfsError, match="Reticolo"):
        LettoreDifferenzeIfs(store, lunghezza=5, forma=(3, 3), ore=ORE_SLOT)
    with pytest.raises(IngressiIfsError, match="ogni 6 ore"):
        LettoreDifferenzeIfs(store, lunghezza=5, forma=(2, 3), ore=(6, 12, 18))
    # 12 istanti e sequenze da 10: tre inizi, alle 00, 06 e 12.
    with pytest.raises(IngressiIfsError, match=r"\[18\]"):
        LettoreDifferenzeIfs(store, lunghezza=10, forma=(2, 3), ore=ORE_SLOT)
    with pytest.raises(IngressiIfsError, match="assente"):
        LettoreDifferenzeIfs(tmp_path / "manca.zarr", lunghezza=5, forma=(2, 3), ore=ORE_SLOT)
    incompleto = _store_differenze(tmp_path / "incompleto.zarr", 12, completo=False)
    with pytest.raises(IngressiIfsError, match="incompleto"):
        LettoreDifferenzeIfs(incompleto, lunghezza=5, forma=(2, 3), ore=ORE_SLOT)


def test_il_lettore_delle_differenze_si_ricostruisce_dopo_la_serializzazione(tmp_path) -> None:
    import pickle

    lettore = LettoreDifferenzeIfs(
        _store_differenze(tmp_path / "differenze.zarr", 40), lunghezza=5, forma=(2, 3),
        ore=ORE_SLOT,
    )
    copia = pickle.loads(pickle.dumps(lettore))
    prima = lettore.sequenza(6, np.random.default_rng(3))
    dopo = copia.sequenza(6, np.random.default_rng(3))
    assert all(np.array_equal(prima[nome], dopo[nome]) for nome in prima)
    assert copia.sequenze_per_ora == lettore.sequenze_per_ora
    stagione = {"giorno_dell_anno": 330, "sigma_giorni": 3.0}
    prima = lettore.sequenza(6, np.random.default_rng(3), **stagione)
    dopo = copia.sequenza(6, np.random.default_rng(3), **stagione)
    assert all(np.array_equal(prima[nome], dopo[nome]) for nome in prima)


def _lettore_stagionale(percorso) -> tuple[LettoreDifferenzeIfs, pd.DatetimeIndex]:
    """Istanti come lo store reale: ogni 6 ore dal 21/11/2025 al 24/01/2026 e dal 10/04 al
    31/07/2026, 712 in tutto, 168 sequenze da 21 per ora. Ogni istante vale la sua posizione."""
    passo = np.timedelta64(6, "h")
    tempi = np.concatenate([
        np.arange(np.datetime64("2025-11-21T00"), np.datetime64("2026-01-25T00"), passo),
        np.arange(np.datetime64("2026-04-10T00"), np.datetime64("2026-08-01T00"), passo),
    ]).astype("datetime64[ns]")
    campo = np.broadcast_to(
        np.arange(tempi.size, dtype=np.float32)[:, None, None], (tempi.size, 2, 3)
    )
    dimensioni = ("istante", "latitude", "longitude")
    xr.Dataset(
        {
            "t2m": (dimensioni, campo),
            "u10": (dimensioni, campo),
            "v10": (dimensioni, campo),
            VARIABILE_SCRITTO: ("istante", np.ones(tempi.size, dtype=np.uint8)),
        },
        coords={
            "valid_time": ("istante", tempi),
            "latitude": [46.0, 45.75],
            "longitude": [12.0, 12.25, 12.5],
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    lettore = LettoreDifferenzeIfs(percorso, lunghezza=21, forma=(2, 3), ore=ORE_SLOT)
    return lettore, pd.DatetimeIndex(tempi)


def test_senza_stagione_le_differenze_si_estraggono_come_prima(tmp_path) -> None:
    """Sigma 0, anche con la vecchia firma: una sola `integers` sul generatore e lo stesso
    inizio dell'estrazione uniforme di prima."""
    lettore, tempi = _lettore_stagionale(tmp_path / "differenze.zarr")
    valori = tempi.to_numpy()
    complete = np.flatnonzero(valori[20:] - valori[:-20] == np.timedelta64(120, "h"))
    for ora in ORE_SLOT:
        inizi = complete[tempi[complete].hour == ora]
        vecchia, nuova, attesa = (np.random.default_rng(11) for _ in range(3))
        for _ in range(40):
            atteso = inizi[attesa.integers(inizi.size)]
            assert lettore.sequenza(ora, vecchia)["t2m"][0, 0, 0] == atteso
            senza = lettore.sequenza(ora, nuova, giorno_dell_anno=46, sigma_giorni=0.0)
            assert senza["t2m"][0, 0, 0] == atteso
        assert nuova.bit_generator.state == attesa.bit_generator.state


def test_con_la_stagione_febbraio_riceve_soprattutto_differenze_invernali(tmp_path) -> None:
    """Finestra del 15/02 alle 00, sigma 30 giorni: senza peso novembre-gennaio darebbe 60
    sequenze su 168 (36%), col peso circa l'83%. Novembre e dicembre restano vicini a
    febbraio: la distanza e' circolare sull'anno."""
    lettore, tempi = _lettore_stagionale(tmp_path / "differenze.zarr")
    assert lettore.sequenze_per_ora == dict.fromkeys(ORE_SLOT, 168)
    generatore = np.random.default_rng(0)
    stagione = {"giorno_dell_anno": 46, "sigma_giorni": 30.0}
    posizioni = [
        int(lettore.sequenza(0, generatore, **stagione)["t2m"][0, 0, 0]) for _ in range(500)
    ]
    estratte = tempi[posizioni]
    assert (estratte.hour == 0).all()
    assert np.isin(estratte.month, (11, 12, 1)).mean() >= 0.8
    assert np.isin(estratte.month, (11, 12)).mean() >= 0.1


def test_con_pesi_tutti_nulli_si_torna_all_estrazione_uniforme(tmp_path) -> None:
    """15/10 e sigma mezzo giorno: la sequenza piu' vicina dista 37 giorni, i pesi vanno tutti
    a zero e si estrae come senza stagione."""
    lettore, _ = _lettore_stagionale(tmp_path / "differenze.zarr")
    uniforme, stagione = np.random.default_rng(4), np.random.default_rng(4)
    for _ in range(20):
        prima = lettore.sequenza(0, uniforme)["t2m"][0, 0, 0]
        dopo = lettore.sequenza(0, stagione, giorno_dell_anno=288, sigma_giorni=0.5)
        assert dopo["t2m"][0, 0, 0] == prima
