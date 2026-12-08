"""Previsione operativa: giorni della neve, IMERG visto dalla rete, avvisi sugli ingressi."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dwf.config import Config
from dwf.data.finestra_ifs import ultima_finestra
from dwf.valutazione_quota import INDICE, QUANTITA
from scripts import previsione_operativa as operativa

ORIGINE = datetime(2026, 12, 1)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _ogni_6_ore(inizio: datetime, quanti: int) -> list[datetime]:
    return [inizio + timedelta(hours=6 * passo) for passo in range(quanti)]


def test_il_giorno_parte_da_dove_inizia_l_accumulo() -> None:
    # Scadenze da T0 + 6 h: la prima somma copre T0 .. T0 + 24 h, non T0 + 6 h .. T0 + 30 h.
    scadenze = _ogni_6_ore(ORIGINE + timedelta(hours=6), 28)
    attesi = [ORIGINE + timedelta(days=giorno) for giorno in range(7)]
    assert operativa.inizi_24h(scadenze) == attesi


def test_imerg_visto_dalla_rete_non_conta_gli_slot_mascherati() -> None:
    imerg = np.zeros((21, 2, 3), dtype=np.float32)
    imerg[5] = np.nan
    # Coperto solo in parte: conta come presente.
    imerg[7, 0, 0] = np.nan
    assert operativa.conta_slot_imerg(imerg, 2) == (18, 20)
    # Ultimi tre slot non ancora pubblicati: il mascheramento ne copre due.
    imerg[18:] = np.nan
    assert operativa.conta_slot_imerg(imerg, 2) == (17, 17)
    assert operativa.conta_slot_imerg(imerg, 0) == (17, 17)


def test_avvisi_per_imerg_scarso_e_per_finestra_ifs_di_ripiego() -> None:
    finestra = _ogni_6_ore(ORIGINE, 21)
    disponibili = {istante: Path("x") for istante in finestra}
    assert operativa.avvisi_ingressi(finestra, disponibili, 19) == []
    assert operativa.avvisi_ingressi(finestra, disponibili, None) == []
    (avviso,) = operativa.avvisi_ingressi(finestra, disponibili, 17)
    assert "IMERG" in avviso and "17/21" in avviso

    # Arriva l'analisi delle 12 ma manca quella delle 06: si ripiega sulla finestra di prima.
    mancante = finestra[-1] + timedelta(hours=6)
    disponibili[finestra[-1] + timedelta(hours=12)] = Path("x")
    istanti = ultima_finestra(disponibili, 21)
    assert istanti == finestra
    (avviso,) = operativa.avvisi_ingressi(istanti, disponibili, 19)
    assert "finestra IFS" in avviso
    assert f"mancano le analisi delle {mancante:%d/%m %H} UTC" in avviso


class _AddestramentoFinto:
    """Lettore di addestramento con INCA su una griglia 2x2 dentro tre celle da 0,25 gradi."""

    latitudes = np.array([47.0, 46.75, 46.5])
    longitudes = np.array([12.0, 12.25, 12.5])
    geometria_inca = (np.array([[0.0, 0.0], [0.5, 0.5]]), np.array([[0.0, 0.5], [0.0, 0.5]]), None)
    statici_inca = np.array([[[-0.5, 0.0], [0.5, 1.0]]])

    def __init__(self) -> None:
        self.richieste: list[tuple[int, int]] = []

    def inca(self, start: int, length: int, variabili: tuple[str, ...]) -> dict[str, np.ndarray]:
        self.richieste.append((start, length))
        return {nome: np.zeros((length, 2, 2)) for nome in variabili}


def test_l_innesto_legge_inca_sugli_slot_della_finestra() -> None:
    assert operativa.slot_era5(datetime(2002, 1, 1, 6)) == 1
    primo = operativa.slot_era5(ORIGINE)
    assert primo == operativa.slot_era5(ORIGINE - timedelta(days=1)) + 4

    class _Finestra:
        nome = "finestra operativa"

    addestramento = _AddestramentoFinto()
    lettore = operativa.LettoreConInca(_Finestra(), addestramento, primo)
    assert lettore.nome == "finestra operativa"
    assert lettore.inca(3, 2, ("t2m",))["t2m"].shape == (2, 2, 2)
    assert addestramento.richieste == [(primo + 3, 2)]
    assert lettore.statici_inca is addestramento.statici_inca


def test_uscite_a_1_km_dalla_cella_piu_vicina_e_in_centesimi() -> None:
    addestramento = _AddestramentoFinto()
    media = np.array([[[1.234, np.nan], [0.0, -5.0]], [[2.0, 2.0], [2.0, -6.0]]])
    sigma = np.full_like(media, 0.5)
    campi_fini = {
        "t2m": (media, sigma),
        "u10": (np.full_like(media, -1.0), sigma),
        "v10": (np.zeros_like(media), sigma),
    }
    quota_cella = 1000.0 + operativa.QUOTA_RIFERIMENTO_M
    # Il punto cade sulla cella (1, 1), 500 m sotto la sua quota.
    punto, serie = operativa.serie_al_pixel(
        campi_fini, addestramento, 46.875, 12.125, quota_cella - 500.0
    )
    assert punto == {"pixel_y_x": [1, 1], "distanza_km": 0.0, "quota_pixel_m": quota_cella}
    attesa = operativa.correggi_t2m_per_quota(media[:, 1, 1], quota_cella, quota_cella - 500.0)
    np.testing.assert_allclose(serie["t2m_1km"], attesa)
    assert np.all(serie["t2m_1km"] > media[:, 1, 1])
    np.testing.assert_allclose(serie["vento_1km_ms"], 1.0)
    np.testing.assert_allclose(serie["vento_1km_da_gradi"], 90.0)
    assert "td2m_1km" not in serie

    uscita, mancanti = operativa.campi_1km(campi_fini, addestramento)
    assert uscita["t2m"].dtype == np.int16
    assert uscita["t2m"][0, 0, 0] == 123
    assert uscita["t2m"][0, 0, 1] == operativa.MANCANTE_1KM
    assert uscita["t2m_std"][0, 0, 0] == 50
    assert mancanti["t2m"] == {"non_finiti": 1, "fuori_scala": 0}
    assert mancanti["t2m_std"] == mancanti["u10"] == {"non_finiti": 0, "fuori_scala": 0}
    np.testing.assert_allclose(uscita["lat"], [[47.0, 47.0], [46.875, 46.875]])
    np.testing.assert_allclose(uscita["lon"], [[12.0, 12.125], [12.0, 12.125]])
    assert uscita["quota_m"][1, 1] == quota_cella


def test_a_1_km_i_valori_fuori_scala_diventano_mancanti_e_si_contano() -> None:
    limite = operativa.INTERO_MASSIMO_1KM * operativa.SCALA_1KM
    valori = np.array([limite, -limite, -327.68, 400.0, -400.0, np.nan, 1.234], dtype=np.float32)
    interi, conteggi = operativa.centesimi_1km(valori)
    mancante = operativa.MANCANTE_1KM
    assert interi.dtype == np.int16
    assert interi.tolist() == [32767, -32767, mancante, mancante, mancante, mancante, 123]
    assert conteggi == {"non_finiti": 1, "fuori_scala": 3}
    # Gli estremi rappresentabili tornano uguali al centesimo.
    np.testing.assert_allclose(interi[:2] * operativa.SCALA_1KM, [327.67, -327.67])
    # Una sigma di 400 col solo cast diventava -255,36: ora e' mancante, e si conta.
    media = np.zeros((1, 2, 2))
    uscita, mancanti = operativa.campi_1km(
        {"t2m": (media, np.full_like(media, 400.0))}, _AddestramentoFinto()
    )
    assert (uscita["t2m_std"] == mancante).all()
    assert mancanti == {
        "t2m": {"non_finiti": 0, "fuori_scala": 0},
        "t2m_std": {"non_finiti": 0, "fuori_scala": 4},
    }


def test_i_file_a_1_km_hanno_la_versione_e_si_rileggono(tmp_path: Path) -> None:
    limite = operativa.INTERO_MASSIMO_1KM * operativa.SCALA_1KM
    media = np.array([[[1.234, np.nan], [-limite, 400.0]]])
    sigma = np.array([[[0.5, 0.004], [limite, 0.0]]])
    uscita, _ = operativa.campi_1km({"t2m": (media, sigma)}, _AddestramentoFinto())
    assert uscita["versione"] == operativa.VERSIONE_1KM
    percorso = tmp_path / "2026120500_m_1km.npz"
    np.savez_compressed(percorso, **uscita)

    letti = operativa.leggi_1km(percorso)

    assert set(letti) == {"t2m", "t2m_std", "lat", "lon", "quota_m"}
    assert letti["t2m"].dtype == np.float32
    # Al centesimo; NaN dove il valore non era finito o era fuori scala.
    np.testing.assert_allclose(letti["t2m"], [[[1.23, np.nan], [-327.67, np.nan]]], atol=1e-4)
    np.testing.assert_allclose(letti["t2m_std"], [[[0.5, 0.0], [327.67, 0.0]]], atol=1e-4)
    np.testing.assert_array_equal(letti["quota_m"], uscita["quota_m"])
    # Un file senza versione (fino al 05/12/2026) si legge uguale; una versione ignota no.
    vecchio = tmp_path / "vecchio_1km.npz"
    senza_versione = {nome: valori for nome, valori in uscita.items() if nome != "versione"}
    np.savez_compressed(vecchio, **senza_versione)
    for nome, valori in operativa.leggi_1km(vecchio).items():
        np.testing.assert_array_equal(valori, letti[nome])
    futuro = tmp_path / "futuro_1km.npz"
    np.savez_compressed(futuro, **{**uscita, "versione": np.int16(operativa.VERSIONE_1KM + 1)})
    with pytest.raises(ValueError, match="versione 2"):
        operativa.leggi_1km(futuro)


def _somme_di_validazione(percorso: Path, mae_dolomiti: float) -> None:
    """Somme come le salva valuta_per_quota.py: (finestra, scadenza, gruppo, quantita')."""
    gruppi = ["dominio/tutte", "dolomiti/tutte"]
    somme = np.zeros((2, 3, len(gruppi), len(QUANTITA)))
    somme[..., INDICE["t2m_n"]] = 10.0
    somme[..., 0, INDICE["t2m_abs"]] = 10.0 * 3.0
    somme[..., 1, INDICE["t2m_abs"]] = 10.0 * mae_dolomiti
    np.savez_compressed(percorso, gruppi=np.array(gruppi), somme=somme)


def test_i_limiti_riportano_la_validazione_del_modello(tmp_path: Path) -> None:
    # Fino al 05/12/2026 ogni JSON diceva 1,56 contro 1,29 C, numeri di un altro modello.
    assert operativa.mae_dolomiti_in_validazione(tmp_path) is None
    assert "1,56" not in operativa.testo_dei_limiti(None)
    _somme_di_validazione(tmp_path / "valutazione_quota_val_ifs.npz", 1.7919)
    assert operativa.mae_dolomiti_in_validazione(tmp_path) is None
    _somme_di_validazione(tmp_path / "valutazione_quota_val.npz", 1.5876)
    mae = operativa.mae_dolomiti_in_validazione(tmp_path)
    assert mae == pytest.approx({"ifs": 1.7919, "era5": 1.5876})
    assert "resta 1,79 C contro 1,59 C con ingressi ERA5" in operativa.testo_dei_limiti(mae)
    # Un file troncato vale come mancante: la previsione non si ferma per questo.
    (tmp_path / "valutazione_quota_val.npz").write_bytes(b"PK\x03\x04troncato")
    assert operativa.mae_dolomiti_in_validazione(tmp_path) is None
    # Con la correzione accanto agli ingressi grezzi i limiti non parlano di scarto tolto.
    accanto = operativa.testo_dei_limiti(mae, correzione_accanto=True)
    assert accanto.startswith("La correzione accanto agli ingressi grezzi")
    assert "toglie" not in accanto
    assert "resta 1,79 C contro 1,59 C con ingressi ERA5" in accanto


def test_lo_scarto_medio_si_toglie_solo_ai_modelli_senza_correzione_accanto(
    tmp_path: Path,
) -> None:
    config = Config.load(CONFIG_PATH, project_root=tmp_path)
    scelta = tmp_path / "altra_correzione.npz"
    scarto = config.ifs_correction_path
    assert operativa.scarto_da_togliere(config, (), None, False) == scarto
    quota = operativa.scarto_da_togliere(config, ("u850",), None, False)
    assert quota == scarto.with_name(f"{scarto.stem}_quota{scarto.suffix}")
    assert operativa.scarto_da_togliere(config, ("u850",), scelta, False) == scelta
    assert operativa.scarto_da_togliere(config, (), scelta, True) is None
    caratteristiche = config.features.model_copy(update={"correzione_ifs_canali": True})
    grezzi = config.model_copy(update={"features": caratteristiche})
    assert operativa.scarto_da_togliere(grezzi, ("u850",), None, False) is None
    for argomenti in ((scelta, False), (None, True)):
        with pytest.raises(SystemExit, match="non si applicano"):
            operativa.scarto_da_togliere(grezzi, (), *argomenti)
