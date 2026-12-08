"""Stazioni come ingresso di H: celle, quota, valori a 6 ore, store e campi densi."""

from __future__ import annotations

import os
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dwf.data.stazioni_ingresso import (
    STAZIONI_T2M,
    STAZIONI_TP,
    StazioniError,
    assegna_celle,
    campi_densi,
    celle_dello_store,
    metadati_stazioni,
    scrivi_store,
    scrivi_store_punti,
    stazioni_per_istanti,
    stazioni_punti_per_istanti,
    store_recente,
    una_per_cella,
    valori_alle_celle,
    valori_alle_stazioni,
    variabili_attive,
)
from dwf.osservazioni import Stazione

# Griglia come ERA5: latitudini decrescenti, passo 0,25 gradi.
LATITUDINI = np.array([47.0, 46.75, 46.5, 46.25])
LONGITUDINI = np.array([12.0, 12.25, 12.5, 12.75, 13.0])
QUOTA = np.arange(20, dtype=np.float64).reshape(4, 5) * 100.0


def _stazione(codice: str, lat: float, lon: float, quota: float, fonte: str = "rete") -> Stazione:
    return Stazione(fonte, codice, f"stazione {codice}", lat, lon, quota)


def test_cella_piu_vicina_numeri_e_fuori_dominio() -> None:
    stazioni = [
        _stazione("1", 46.52, 12.47, 900.0),
        _stazione("2", 46.48, 12.55, 1100.0),
        _stazione("3", 45.0, 12.5, 500.0),
        _stazione("4", 46.99, 12.01, 300.0),
    ]
    celle = {voce.id: voce for voce in assegna_celle(stazioni, LATITUDINI, LONGITUDINI, QUOTA)}
    assert "3" not in celle
    assert (celle["1"].riga, celle["1"].colonna) == (2, 2)
    assert celle["1"].cella == celle["2"].cella == 1
    assert celle["4"].cella == 0
    assert celle["1"].quota_cella_m == QUOTA[2, 2]


def test_media_per_cella_con_quota_e_pioggia_a_sei_ore() -> None:
    ore = pd.date_range("2026-01-01 00:00", "2026-01-01 12:00", freq="h")
    prima = pd.DataFrame({"t2m_c": 1.0, "tp_mm": 0.5}, index=ore)
    seconda = pd.DataFrame({"t2m_c": 3.0, "tp_mm": 1.0}, index=ore)
    seconda.loc[pd.Timestamp("2026-01-01 10:00"), "tp_mm"] = np.nan
    stazioni = [
        _stazione("1", 46.52, 12.47, QUOTA[2, 2]),
        _stazione("2", 46.48, 12.55, QUOTA[2, 2] + 100.0),
        _stazione("4", 46.99, 12.01, 300.0),
    ]
    celle = assegna_celle(stazioni, LATITUDINI, LONGITUDINI, QUOTA)
    istanti = [datetime(2026, 1, 1, 6), datetime(2026, 1, 1, 12)]
    valori = valori_alle_celle({("rete", "1"): prima, ("rete", "2"): seconda}, celle, istanti)
    assert valori["t2m"].shape == valori["tp6"].shape == (2, 2)
    # La seconda e' 100 m sopra la cella: portata giu' si scalda di 0,65 C.
    assert valori["t2m"][0, 1] == pytest.approx((1.0 + 3.65) / 2)
    assert valori["tp6"][0, 1] == pytest.approx((3.0 + 6.0) / 2)
    # Un'ora mancante toglie la seconda stazione dalla pioggia delle 12, non dalla temperatura.
    assert valori["tp6"][1, 1] == pytest.approx(3.0)
    assert valori["t2m"][1, 1] == pytest.approx((1.0 + 3.65) / 2)
    # La stazione 4 non ha serie: la sua cella resta vuota.
    assert np.isnan(valori["t2m"][:, 0]).all() and np.isnan(valori["tp6"][:, 0]).all()


def test_campi_densi() -> None:
    campi = campi_densi(
        np.array([[1.0, 2.0]], dtype=np.float32), np.array([0, 3]), np.array([1, 4]), (4, 5)
    )
    assert campi.shape == (1, 4, 5)
    assert campi[0, 0, 1] == 1.0 and campi[0, 3, 4] == 2.0
    assert int(np.isnan(campi).sum()) == 18


def test_variabili_attive_rispetto_all_ultimo_dato_della_rete() -> None:
    ore = pd.date_range("2026-01-01", "2026-03-01", freq="h")
    piena = pd.DataFrame({"t2m_c": 1.0, "tp_mm": 0.0}, index=ore)
    chiusa = piena.loc[:"2026-01-15"]
    senza_pluviometro = pd.DataFrame({"t2m_c": 1.0, "tp_mm": np.nan}, index=ore)
    # Un'altra rete scaricata un mese prima: conta il suo ultimo dato, non quello globale.
    indietro = pd.DataFrame({"t2m_c": 1.0, "tp_mm": 0.0}, index=ore[ore <= "2026-02-01"])
    attive = variabili_attive(
        {
            ("a", "piena"): piena,
            ("a", "chiusa"): chiusa,
            ("a", "secca"): senza_pluviometro,
            ("b", "indietro"): indietro,
            ("b", "vuota"): pd.DataFrame(columns=["t2m_c", "tp_mm"], dtype=float),
        },
        giorni=30,
    )
    assert attive == {
        ("a", "piena"): ("t2m", "tp6"),
        ("a", "secca"): ("t2m",),
        ("b", "indietro"): ("t2m", "tp6"),
    }


def test_una_stazione_per_cella_e_variabile_la_piu_vicina_alla_quota() -> None:
    quota_cella = QUOTA[2, 2]
    stazioni = [
        _stazione("valle", 46.52, 12.47, quota_cella - 600.0),
        _stazione("vetta", 46.48, 12.55, quota_cella + 900.0),
        _stazione("vicina", 46.51, 12.52, quota_cella + 50.0),
        _stazione("chiusa", 46.49, 12.49, quota_cella),
        _stazione("sola", 46.99, 12.01, 300.0),
        # Unica della sua cella e chiusa: la cella sparisce e quella dopo si rinumera.
        _stazione("spenta", 46.74, 12.26, 500.0),
    ]
    attive = {
        ("rete", "valle"): ("t2m", "tp6"),
        ("rete", "vetta"): ("t2m", "tp6"),
        # La piu' vicina alla quota non ha pluviometro: la pioggia viene dalla seconda.
        ("rete", "vicina"): ("t2m",),
        ("rete", "sola"): ("t2m", "tp6"),
    }
    celle = una_per_cella(assegna_celle(stazioni, LATITUDINI, LONGITUDINI, QUOTA), attive)
    per_id = {voce.id: voce for voce in celle}
    assert set(per_id) == {"vicina", "valle", "sola"}
    assert per_id["vicina"].variabili == ("t2m",)
    assert per_id["valle"].variabili == ("tp6",)
    assert per_id["sola"].variabili == ("t2m", "tp6")
    assert per_id["vicina"].cella == per_id["valle"].cella == 1 and per_id["sola"].cella == 0

    ore = pd.date_range("2026-01-01 00:00", "2026-01-01 12:00", freq="h")
    serie = {
        ("rete", nome): pd.DataFrame({"t2m_c": temperatura, "tp_mm": pioggia}, index=ore)
        for nome, temperatura, pioggia in (
            ("valle", 5.0, 1.0), ("vetta", -8.0, 3.0), ("vicina", -1.0, 9.0), ("sola", 2.0, 0.0)
        )
    }
    valori = valori_alle_celle(serie, celle, [datetime(2026, 1, 1, 6)])
    # Niente media con vetta e fondovalle: temperatura della sola `vicina`, ridotta di 50 m.
    assert valori["t2m"][0, 1] == pytest.approx(-1.0 + 0.0065 * 50.0)
    assert valori["tp6"][0, 1] == pytest.approx(6.0)
    assert valori["t2m"].shape == (1, 2)


def test_lo_store_recente_segue_il_nome_dello_storico() -> None:
    assert store_recente(Path("dati/stazioni_ingresso_6h.zarr")) == Path(
        "dati/stazioni_ingresso_recente.zarr"
    )
    assert store_recente(Path("dati/stazioni_ingresso_una_6h.zarr")) == Path(
        "dati/stazioni_ingresso_una_recente.zarr"
    )
    with pytest.raises(StazioniError, match=r"_6h\.zarr"):
        store_recente(Path("dati/stazioni.zarr"))


def _scrivi(percorso: Path, istanti: list[datetime], celle, primo_slot: int, base: float) -> None:
    valori = {
        "t2m": np.full((len(istanti), 2), base, dtype=np.float32),
        "tp6": np.full((len(istanti), 2), 2.0 * base, dtype=np.float32),
    }
    scrivi_store(percorso, istanti, valori, celle, primo_slot=primo_slot)


def test_store_storico_e_recente(tmp_path: Path) -> None:
    celle = assegna_celle(
        [_stazione("1", 46.52, 12.47, 900.0), _stazione("4", 46.99, 12.01, 300.0)],
        LATITUDINI, LONGITUDINI, QUOTA,
    )
    storico, recente = tmp_path / "storico.zarr", tmp_path / "recente.zarr"
    _scrivi(storico, [datetime(2026, 1, 1, ora) for ora in (0, 6, 12)], celle, 0, 1.0)
    _scrivi(recente, [datetime(2026, 1, 1, 18), datetime(2026, 1, 2, 0)], celle, 3, 5.0)
    # Riscrivere sostituisce lo store intero.
    _scrivi(recente, [datetime(2026, 1, 1, 18), datetime(2026, 1, 2, 0)], celle, 3, 4.0)
    assert celle_dello_store(storico) == celle
    scelte = una_per_cella(celle, {("rete", "1"): ("tp6",), ("rete", "4"): ("t2m", "tp6")})
    _scrivi(tmp_path / "scelte.zarr", [datetime(2026, 1, 1)], scelte, 0, 1.0)
    assert celle_dello_store(tmp_path / "scelte.zarr") == scelte

    istanti = [
        datetime(2026, 1, 1, 6),
        datetime(2026, 1, 2, 0, tzinfo=UTC),
        datetime(2026, 1, 3, 0),
    ]
    campi = stazioni_per_istanti(istanti, [storico, recente], (4, 5))
    assert campi[STAZIONI_T2M].shape == (3, 4, 5)
    assert campi[STAZIONI_T2M][0, 2, 2] == 1.0 and campi[STAZIONI_T2M][1, 0, 0] == 4.0
    # La pioggia passa da mm a m, l'unita' di `tp`.
    assert campi[STAZIONI_TP][1, 2, 2] == pytest.approx(8e-3)
    assert np.isnan(campi[STAZIONI_T2M][2]).all()
    assert np.isnan(campi[STAZIONI_T2M][0, 1, 1])

    altre = assegna_celle([_stazione("2", 46.48, 12.8, 1100.0)], LATITUDINI, LONGITUDINI, QUOTA)
    diverso = tmp_path / "diverso.zarr"
    scrivi_store(
        diverso, [datetime(2026, 1, 1, 18)],
        {"t2m": np.zeros((1, 1)), "tp6": np.zeros((1, 1))}, altre, primo_slot=3,
    )
    with pytest.raises(StazioniError, match="celle diverse"):
        stazioni_per_istanti(istanti, [storico, diverso], (4, 5))
    with pytest.raises(StazioniError, match="Nessuno store"):
        stazioni_per_istanti(istanti, [tmp_path / "assente.zarr"], (4, 5))


def _due_nella_stessa_cella():
    stazioni = [
        _stazione("valle", 46.52, 12.47, QUOTA[2, 2] - 600.0),
        _stazione("vetta", 46.48, 12.55, QUOTA[2, 2] + 900.0, fonte="bolzano"),
    ]
    return assegna_celle(stazioni, LATITUDINI, LONGITUDINI, QUOTA)


def test_per_stazione_niente_media_niente_gradiente_e_posizione_esatta() -> None:
    stazioni = _due_nella_stessa_cella()
    ore = pd.date_range("2026-01-01 00:00", "2026-01-01 12:00", freq="h")
    serie = {
        ("rete", "valle"): pd.DataFrame({"t2m_c": -5.0, "tp_mm": 1.0}, index=ore),
        ("bolzano", "vetta"): pd.DataFrame({"t2m_c": -12.0, "tp_mm": np.nan}, index=ore),
    }
    valori = valori_alle_stazioni(serie, stazioni, [datetime(2026, 1, 1, 6)])
    per_id = {voce.id: posizione for posizione, voce in enumerate(stazioni)}
    assert valori["t2m"][0, per_id["valle"]] == -5.0
    assert valori["t2m"][0, per_id["vetta"]] == -12.0
    assert valori["tp6"][0, per_id["valle"]] == pytest.approx(6.0)
    assert np.isnan(valori["tp6"][0, per_id["vetta"]])

    metadati = metadati_stazioni(stazioni, LATITUDINI, LONGITUDINI)
    vetta = metadati[per_id["vetta"]]
    assert vetta[:2] == pytest.approx([(47.0 - 46.48) / 0.25, (12.55 - 12.0) / 0.25])
    assert vetta[2] == pytest.approx(np.cos(np.radians(46.48)))
    assert vetta[5] == pytest.approx(0.9)
    assert list(vetta[8:]) == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert list(metadati[per_id["valle"], 8:]) == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_store_per_stazione_storico_e_recente(tmp_path: Path) -> None:
    stazioni = _due_nella_stessa_cella()
    storico, recente = tmp_path / "punti_6h.zarr", tmp_path / "punti_recente.zarr"
    assert store_recente(storico) == recente
    for percorso, istanti, base, primo in (
        (storico, [datetime(2026, 1, 1, 0), datetime(2026, 1, 1, 6)], 1.0, 0),
        (recente, [datetime(2026, 1, 1, 6), datetime(2026, 1, 1, 12)], 5.0, 2),
    ):
        valori = {
            "t2m": np.full((2, 2), base, dtype=np.float32),
            "tp6": np.full((2, 2), 2.0 * base, dtype=np.float32),
        }
        scrivi_store_punti(percorso, istanti, valori, stazioni, primo_slot=primo)
    assert celle_dello_store(storico) == stazioni

    istanti = [datetime(2026, 1, 1, 6), datetime(2026, 1, 1, 12, tzinfo=UTC),
               datetime(2026, 1, 2, 0)]
    valori, elenco = stazioni_punti_per_istanti(istanti, [storico, recente])
    assert elenco == stazioni
    # Le 06 sono in entrambi: vale lo storico, il primo della lista.
    assert valori[STAZIONI_T2M][0].tolist() == [1.0, 1.0]
    assert valori[STAZIONI_T2M][1].tolist() == [5.0, 5.0]
    assert valori[STAZIONI_TP][1] == pytest.approx([1e-2, 1e-2])
    assert np.isnan(valori[STAZIONI_T2M][2]).all()

    altre = assegna_celle([_stazione("x", 46.99, 12.01, 300.0)], LATITUDINI, LONGITUDINI, QUOTA)
    scrivi_store_punti(
        recente, [datetime(2026, 1, 1, 12)], {"t2m": np.zeros((1, 1)), "tp6": np.zeros((1, 1))},
        altre, primo_slot=2,
    )
    with pytest.raises(StazioniError, match="stazioni diverse"):
        stazioni_punti_per_istanti(istanti, [storico, recente])


def _valori_punti(base: float) -> dict[str, np.ndarray]:
    return {nome: np.full((2, 2), base, dtype=np.float32) for nome in ("t2m", "tp6")}


@pytest.mark.skipif(os.name != "nt", reason="la sola lettura sulle cartelle conta solo su Windows")
def test_riscrive_lo_store_con_le_cartelle_in_sola_lettura_come_su_onedrive(
    tmp_path: Path,
) -> None:
    stazioni = _due_nella_stessa_cella()
    recente = tmp_path / "punti_recente.zarr"
    istanti = [datetime(2026, 1, 1, 6), datetime(2026, 1, 1, 12)]
    scrivi_store_punti(recente, istanti, _valori_punti(1.0), stazioni, primo_slot=2)
    for cartella in [recente, *(voce for voce in recente.rglob("*") if voce.is_dir())]:
        os.chmod(cartella, stat.S_IREAD)

    scrivi_store_punti(recente, istanti, _valori_punti(5.0), stazioni, primo_slot=2)

    valori, _ = stazioni_punti_per_istanti(istanti, [recente])
    assert valori[STAZIONI_T2M].tolist() == [[5.0, 5.0], [5.0, 5.0]]
    assert [voce.name for voce in tmp_path.iterdir()] == ["punti_recente.zarr"]


def test_una_scrittura_fallita_lascia_intatto_lo_store_di_prima(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import xarray as xr

    stazioni = _due_nella_stessa_cella()
    recente = tmp_path / "punti_recente.zarr"
    istanti = [datetime(2026, 1, 1, 6), datetime(2026, 1, 1, 12)]
    scrivi_store_punti(recente, istanti, _valori_punti(1.0), stazioni, primo_slot=2)

    def scrittura_rotta(_: object, percorso: Path, *__: object, **___: object) -> None:
        # Come zarr con mode="w": svuota la destinazione, poi la scrittura s'interrompe.
        if Path(percorso).exists():
            shutil.rmtree(percorso)
        raise OSError("disco pieno")

    with monkeypatch.context() as contesto:
        contesto.setattr(xr.Dataset, "to_zarr", scrittura_rotta)
        with pytest.raises(OSError, match="disco pieno"):
            scrivi_store_punti(recente, istanti, _valori_punti(5.0), stazioni, primo_slot=2)

    valori, _ = stazioni_punti_per_istanti(istanti, [recente])
    assert valori[STAZIONI_T2M].tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_token_delle_stazioni() -> None:
    from dwf.data.features import NormStats, n_caratteristiche_stazione, token_stazioni

    stats = NormStats(
        mean={"t2m": 1.0, "tp": 0.0}, std={"t2m": 2.0, "tp": 1.0},
        transform={"t2m": "identity", "tp": "identity"}, scale={"t2m": 1.0, "tp": 1.0},
        computed_on_split="train",
    )
    t2m = np.array([[3.0, np.nan], [5.0, 1.0]], dtype=np.float32)
    tp = np.array([[np.nan, 0.5], [0.0, np.nan]], dtype=np.float32)
    metadati = metadati_stazioni(_due_nella_stessa_cella(), LATITUDINI, LONGITUDINI)
    token = token_stazioni(t2m, tp, metadati, stats)
    assert token.shape == (2, n_caratteristiche_stazione(2)) and token.dtype == np.float32
    fissi = metadati.shape[1]
    assert np.array_equal(token[:, :fissi], metadati)
    valori = token[:, fissi:]
    assert valori[0, 0:2].tolist() == [1.0, 2.0]
    assert valori[1, 0:2].tolist() == [0.0, 0.0]
    assert valori[:, 2:4].tolist() == [[0.0, 0.0], [0.5, 0.0]]
    assert valori[:, 4:6].tolist() == [[1.0, 1.0], [0.0, 1.0]]
    assert valori[:, 6:8].tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert np.isfinite(token).all()
