"""Test di `scripts/valuta_per_quota.py`: tcc limitata, Brier delle teste per soglia, cache,
intervalli dei confronti."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dwf.config import Config
from dwf.data.features import NormStats
from dwf.models.heads import OutputLayout
from dwf.neve24 import SOGLIE_MM
from dwf.persistence import WEIGHTS_NAME, PersistenceError, load_model, pesi_in_byte, save_model
from dwf.train import TrainingError, fold_dir
from dwf.valutazione_quota import (
    METRICHE,
    Gruppi,
    gruppi_di_valutazione,
    intervallo_variazione_relativa,
    somme_per_gruppo,
)
from scripts import valuta_per_quota

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
# Statistiche non banali per tcc: un limite applicato ai valori normalizzati si vedrebbe.
MEDIA_TCC, SCALA_TCC = 0.6, 0.3


def _layout(slot: int) -> OutputLayout:
    bersagli = [
        SimpleNamespace(name="t2m", head="gaussian"),
        SimpleNamespace(name="tp", head="hurdle"),
        SimpleNamespace(name="sf", head="fraction_of", soglie_24h_mm=list(SOGLIE_MM)),
        SimpleNamespace(name="tcc", head="gaussian"),
        SimpleNamespace(name="u10", head="gaussian"),
        SimpleNamespace(name="v10", head="gaussian"),
    ]
    return OutputLayout.from_targets(bersagli, slot)


def _stats() -> NormStats:
    nomi = ("t2m", "tp", "tcc", "u10", "v10")
    return NormStats(
        mean={**dict.fromkeys(nomi, 0.0), "tcc": MEDIA_TCC},
        std={**dict.fromkeys(nomi, 1.0), "tcc": SCALA_TCC},
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


def _campione(forma: tuple[int, ...]) -> dict[str, torch.Tensor]:
    """Bersagli e maschere nulli (scadenza, lat, lon) con le chiavi lette dallo script."""
    chiavi = (
        "target_t2m", "target_tcc", "target_u10", "target_v10", "target_tp_occurrence",
        "target_tp_amount", "mask_tp_amount", "target_sf_fraction", "mask_sf_fraction",
    )
    return {chiave: torch.zeros(forma) for chiave in chiavi}


def _imposta(
    previsione: torch.Tensor, layout: OutputLayout, variabile: str, componente: str, valori
) -> None:
    blocco = layout.block(variabile, componente)
    previsione[0, blocco.start : blocco.stop] = torch.as_tensor(valori, dtype=torch.float32)


def _gruppi() -> Gruppi:
    """Griglia 4 x 4 in cui ogni gruppo della neve ha almeno una cella."""
    quota = np.array([
        [500.0, 900.0, 1300.0, 0.0],
        [1800.0, 2100.0, 650.0, 0.0],
        [100.0, 1199.0, 1700.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    terra = np.ones_like(quota)
    terra[3, :] = 0.0
    return gruppi_di_valutazione(
        quota, terra, np.array([47.0, 46.5, 46.0, 30.0]), np.array([12.0, 12.5, 13.0, 0.0])
    )


def test_tcc_limitata_a_zero_uno_come_in_esercizio(capsys: pytest.CaptureFixture[str]) -> None:
    layout = _layout(4)
    previsione = torch.zeros(1, layout.total_channels, 1, 4)
    previsti = np.array([-0.2, 0.5, 1.3, 0.9])
    veri = np.array([0.0, 0.4, 1.0, 1.0])
    normalizzati = np.tile((previsti - MEDIA_TCC) / SCALA_TCC, (4, 1, 1))
    _imposta(previsione, layout, "tcc", "mean", normalizzati)
    campione = _campione((4, 1, 4))
    campione["target_tcc"] = torch.as_tensor(
        np.tile((veri - MEDIA_TCC) / SCALA_TCC, (4, 1, 1)), dtype=torch.float32
    )
    campi = valuta_per_quota.campi_della_finestra(previsione, campione, layout, _stats())
    # Senza limiti la prima e la terza cella costerebbero 20 e 30 punti percentuali.
    assert np.allclose(campi["tcc_abs_pp"], [0.0, 10.0, 0.0, 10.0], atol=1e-4)
    assert np.array_equal(campi["tcc_fuori"], np.tile([1.0, 0.0, 1.0, 0.0], (4, 1, 1)))

    gruppi = Gruppi(
        nomi=valuta_per_quota.GRUPPI_PER_SCADENZA, maschere=np.ones((2, 1, 4), dtype=bool)
    )
    somme = somme_per_gruppo(campi, gruppi.maschere)[None]
    fuori = valuta_per_quota.somma_per_gruppo(campi["tcc_fuori"], gruppi.maschere)[None]
    valuta_per_quota.stampa_tabella("prova", gruppi, somme, fuori)
    righe = capsys.readouterr().out.splitlines()
    riga = next(riga.split() for riga in righe if riga.startswith("dolomiti/tutte"))
    assert riga[2 + list(METRICHE).index("tcc_mae_pp")] == "5.0000"
    assert riga[-1] == "50.00"


def test_teste_lette_alla_scadenza_che_chiude_le_24_ore() -> None:
    layout = _layout(8)
    forma = (8, 1, 3)
    previsione = torch.zeros(1, layout.total_channels, 1, 3)
    for indice in range(len(SOGLIE_MM)):
        logit = np.full(forma, -4.0)
        if indice == 0:
            logit[3, 0, 0] = 4.0  # fine del primo giorno: conta
            logit[1, 0, 1] = 4.0  # a meta' giornata: non conta
        _imposta(previsione, layout, "sf", f"soglia_{indice}", logit)
    campione = _campione(forma)
    quantita = np.zeros(forma)
    quantita[:4, 0, 0] = 0.0005  # 2 mm di SWE nel primo giorno, tutta neve
    campione["target_tp_amount"] = torch.as_tensor(quantita, dtype=torch.float32)
    campione["target_sf_fraction"] = torch.ones(forma)

    contingenze, brier = valuta_per_quota.neve_della_finestra(
        previsione, campione, layout, _stats(), np.zeros((4, 1, 3)), np.ones((1, 1, 3), bool)
    )
    # Teste a p >= 0,5: un successo e cinque negativi corretti a 1 mm.
    assert contingenze[3, 0, 0].tolist() == [1.0, 0.0, 0.0, 5.0]
    metriche = valuta_per_quota.metriche_brier(brier)
    assert metriche["eventi"][:, :, 0].tolist() == [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    # Ogni cella del primo giorno sbaglia di sigmoid(-4): la p alta a meta' giornata non entra.
    assert metriche["brier"][0, 0, 0] == pytest.approx(1.0 / (1.0 + np.exp(4.0)) ** 2, rel=1e-4)


def test_brier_skill_uno_se_perfetta_e_zero_per_la_climatologia() -> None:
    osservati = np.array([[[0.0, 2.0], [12.0, 25.0]], [[0.5, 0.0], [1.5, 30.0]]])
    maschere = np.ones((1, 2, 2), dtype=bool)
    eventi = np.stack([osservati >= soglia for soglia in SOGLIE_MM]).astype(np.float64)

    perfetta = valuta_per_quota.metriche_brier(
        valuta_per_quota.somme_brier_soglie(eventi, osservati, maschere)
    )
    assert np.allclose(perfetta["brier"], 0.0)
    assert np.allclose(perfetta["skill"], 1.0)

    frequenze = np.broadcast_to(eventi.mean(axis=(2, 3), keepdims=True), eventi.shape)
    climatologia = valuta_per_quota.metriche_brier(
        valuta_per_quota.somme_brier_soglie(frequenze, osservati, maschere)
    )
    assert np.allclose(climatologia["brier"], climatologia["brier_clima"])
    assert np.allclose(climatologia["skill"], 0.0)


def test_brier_e_affidabilita_su_un_caso_a_mano() -> None:
    # Un giorno, quattro celle osservate e una senza osservazione.
    osservati = np.array([[[0.0, 3.0, 5.0, 2.0, np.nan]]])
    probabilita = np.zeros((len(SOGLIE_MM), 1, 1, 5))
    probabilita[0, 0, 0] = [0.0, 0.1, 0.6, 0.9, 0.7]
    somme = valuta_per_quota.somme_brier_soglie(
        probabilita, osservati, np.ones((1, 1, 5), dtype=bool)
    )
    metriche = valuta_per_quota.metriche_brier(somme)
    uno = {nome: valori[0, 0, 0] for nome, valori in metriche.items()}
    assert uno["eventi"] == 3.0
    assert uno["frequenza"] == pytest.approx(0.75)
    assert uno["brier"] == pytest.approx((0.0 + 0.81 + 0.16 + 0.01) / 4)
    assert uno["brier_clima"] == pytest.approx(0.75 * 0.25)
    assert uno["skill"] == pytest.approx(1.0 - 0.245 / 0.1875)
    # Classi [0,0.05) [0.05,0.2) [0.2,0.5) [0.5,0.8) [0.8,1]: la cella senza osservazione no.
    assert uno["classi_celle"].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0]
    assert np.allclose(uno["classi_p"], [0.0, 0.1, np.nan, 0.6, 0.9], equal_nan=True)
    assert np.allclose(uno["classi_frequenza"], [0.0, 1.0, np.nan, 1.0, 1.0], equal_nan=True)
    # A 10 mm nessun evento: la climatologia ha Brier nullo e la skill non e' definita.
    assert metriche["brier_clima"][1, 0, 0] == 0.0
    assert np.isnan(metriche["skill"][1, 0, 0])


def test_sezioni_della_neve_con_i_giorni_veri_e_il_brier(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gruppi = _gruppi()
    finestre, giorni = 12, 7
    generatore = np.random.default_rng(0)
    osservati = generatore.gamma(0.3, 8.0, size=(finestre, giorni, 4, 4))
    eventi = np.stack([osservati >= soglia for soglia in SOGLIE_MM], axis=1)
    rumore = generatore.uniform(0.0, 0.2, size=eventi.shape)
    modelli = (np.where(eventi, 0.8, 0.05) + rumore, np.where(eventi, 0.5, 0.2) + rumore)
    brier = [
        np.stack([
            valuta_per_quota.somme_brier_soglie(probabilita, osservati_finestra, gruppi.maschere)
            for probabilita, osservati_finestra in zip(modello, osservati, strict=True)
        ])
        for modello in modelli
    ]
    istanti = [datetime(2026, 1, 1) + timedelta(days=giorno) for giorno in range(finestre)]
    neve = np.zeros((finestre, 4, len(SOGLIE_MM), len(gruppi.nomi), 4))

    valuta_per_quota.stampa_neve("T0[ifs]", gruppi, neve, list(range(finestre)), giorni, True)
    valuta_per_quota.stampa_brier_soglie("T0[ifs]", gruppi, brier[0], istanti)
    valuta_per_quota.stampa_confronto_brier(
        ["T0[ifs]", "A[ifs]"], gruppi, brier, istanti,
        argparse.Namespace(giorni_per_blocco=5, ripetizioni=50, seme=0),
    )
    uscita = capsys.readouterr().out
    print(uscita)  # esempio dell'uscita, visibile con pytest -rP
    assert f"{finestre} finestre x {giorni} giorni" in uscita
    assert valuta_per_quota.PERSISTENZA_ERA5 in uscita
    assert "climatologia = frequenza osservata della soglia" in uscita
    righe = [riga.split() for riga in uscita.splitlines()]
    della_neve = [riga for riga in righe if riga and riga[0] in valuta_per_quota.GRUPPI_NEVE]
    per_giorno = [riga for riga in della_neve if riga[2].isdigit()]
    confronti = [riga for riga in della_neve if riga[2] == "mm"]
    assert len(per_giorno) == len(valuta_per_quota.GRUPPI_NEVE) * len(SOGLIE_MM) * giorni
    assert len(confronti) == len(valuta_per_quota.GRUPPI_NEVE) * len(SOGLIE_MM)
    assert all(riga.count("|") == giorni - 1 for riga in confronti)
    # Il primo modello separa bene gli eventi da 1 mm: skill alta in ogni giorno.
    dominio_1_mm = [riga for riga in per_giorno if riga[:2] == ["dominio/tutte", "1"]]
    assert all(float(riga[8]) > 0.5 for riga in dominio_1_mm)


def test_far_senza_eventi_previsti_non_definito(capsys: pytest.CaptureFixture[str]) -> None:
    gruppi = _gruppi()
    neve = np.zeros((1, 4, len(SOGLIE_MM), len(gruppi.nomi), 4))
    # [successi, falsi allarmi, mancati, negativi]: nessun evento previsto, poi due previsti.
    neve[0, 0, 0, gruppi.nomi.index("dominio/tutte")] = [0.0, 0.0, 5.0, 100.0]
    neve[0, 0, 0, gruppi.nomi.index("dolomiti/tutte")] = [1.0, 1.0, 4.0, 100.0]
    valuta_per_quota.stampa_neve("prova", gruppi, neve, [0], 1)
    righe = [riga.split() for riga in capsys.readouterr().out.splitlines()]

    def riga_di(gruppo: str) -> list[str]:
        return next(riga for riga in righe if riga[:3] == [gruppo, "1", "attesa"])

    # eventi, POD, FAR: senza eventi previsti il FAR e' "-", non 0.
    assert riga_di("dominio/tutte")[3:6] == ["5", "0.000", "-"]
    assert riga_di("dolomiti/tutte")[3:6] == ["5", "0.200", "0.500"]


def test_date_di_evento_contano_la_fine_delle_24_ore_una_volta() -> None:
    # Ultimi ingressi 01/02 00, 01/02 18 e 02/02 00 UTC: il giorno 1 finisce il 02/02 (due volte)
    # e il 03/02, il giorno 2 il 03/02 (due volte) e il 04/02.
    istanti = [datetime(2026, 2, 1, 6), datetime(2026, 2, 2), datetime(2026, 2, 2, 6)]
    eventi = np.ones((3, 1, 2, 1), dtype=bool)
    assert valuta_per_quota.date_di_evento(eventi, istanti)[0, :, 0].tolist() == [2, 2]
    eventi[2] = False
    assert valuta_per_quota.date_di_evento(eventi, istanti)[0, :, 0].tolist() == [1, 1]


def test_teste_con_meno_di_15_date_con_evento_sono_descrittive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """La regola del contratto: una soglia si giudica con almeno 15 date con evento. Finestre ogni
    6 ore per 20 giorni: eventi a 1 mm in tutte (20 date), a 10 mm nei primi 14 giorni, a 20 mm
    nei primi 15."""
    gruppi = _gruppi()
    finestre, giorni = 80, 2
    istanti = [datetime(2026, 2, 1, 6) + timedelta(hours=6 * k) for k in range(finestre)]
    forma = (finestre, len(SOGLIE_MM), giorni, len(gruppi.nomi), 3 + 3 * 5)
    brier = [np.zeros(forma), np.zeros(forma)]
    for modello, errore in zip(brier, (0.1, 0.12), strict=True):
        modello[..., 0] = errore
        modello[..., 1] = 1.0
        for posizione, ultima in enumerate((finestre, 56, 60)):
            modello[:ultima, posizione, ..., 2] = 1.0
    attese = {"1": "20", "10": "14", "20": "15"}
    valuta_per_quota.stampa_brier_soglie("A", gruppi, brier[0], istanti)
    valuta_per_quota.stampa_confronto_brier(
        ["A", "B"], gruppi, brier, istanti, argparse.Namespace(giorni_per_blocco=5)
    )
    righe = capsys.readouterr().out.splitlines()
    tabella = [riga.split() for riga in righe if riga.startswith("dominio/tutte ")]
    for riga in (riga for riga in tabella if riga[2].isdigit()):
        assert riga[3] == attese[riga[1]]
        assert (riga[-1] == "descrittiva") == (riga[1] == "10")
    confronti = [riga for riga in righe if riga.startswith("dominio/tutte ") and " mm " in riga]
    assert len(confronti) == len(SOGLIE_MM)
    for riga in confronti:
        soglia = riga.split()[1]
        for parte in riga.split(" | "):
            assert f"g_ev {attese[soglia]}" in parte
            assert parte.endswith("descrittiva") == (soglia == "10")


def test_confronto_con_l_intervallo_jackknife_condiviso(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gruppi = _gruppi()
    generatore = np.random.default_rng(7)
    forma = (50, 2, len(gruppi.nomi), len(valuta_per_quota.QUANTITA))
    somme = [generatore.uniform(0.5, 1.5, size=forma) for _ in range(2)]
    istanti = [datetime(2026, 1, 1) + timedelta(days=giorno) for giorno in range(50)]
    valuta_per_quota.stampa_confronto(
        ["A", "B"], gruppi, somme, istanti, argparse.Namespace(giorni_per_blocco=5)
    )
    uscita = capsys.readouterr().out
    riga = next(riga for riga in uscita.splitlines() if riga.startswith("dominio/tutte "))
    colonne = [valuta_per_quota.QUANTITA.index(nome) for nome in ("t2m_abs", "t2m_n")]
    basso, alto = intervallo_variazione_relativa(
        somme[1].sum(axis=1)[:, 0][:, colonne],
        somme[0].sum(axis=1)[:, 0][:, colonne],
        np.arange(50) // 5,
    )
    assert riga.split(" | ")[0].endswith(f"[{100 * basso:+.2f}, {100 * alto:+.2f}]")
    assert "50 finestre in 10 blocchi" in uscita and "jackknife-t" in uscita


def test_chiave_della_cache_segue_config_correzione_e_store_ifs(tmp_path: Path) -> None:
    config = Config.load(CONFIG_PATH, project_root=tmp_path)
    pesi = fold_dir(config, 94) / WEIGHTS_NAME
    pesi.parent.mkdir(parents=True)
    pesi.write_bytes(b"pesi")
    correzione = config.ifs_correction_path
    store = config.ifs_store_path
    store.mkdir(parents=True)
    (store / ".zmetadata").write_text('{"metadata": {}}', encoding="utf-8")
    correzione.write_bytes(b"correzione A")

    era5 = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=False)
    prima = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True)
    assert prima != era5
    correzione.write_bytes(b"correzione A")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) == prima
    correzione.write_bytes(b"correzione B")
    dopo = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True)
    assert dopo != prima
    # Senza ingressi IFS la correzione non conta.
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=False) == era5

    (store / ".zmetadata").write_text('{"metadata": {"t2m": 1}}', encoding="utf-8")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) != dopo
    altra = config.model_copy(
        update={"training": config.training.model_copy(update={"seed": config.training.seed + 1})}
    )
    assert valuta_per_quota.chiave_cache(altra, 94, ingressi_ifs=False) != era5


def test_con_la_correzione_accanto_la_chiave_segue_la_mensile_non_lo_scarto(
    tmp_path: Path,
) -> None:
    base = Config.load(CONFIG_PATH, project_root=tmp_path)
    caratteristiche = base.features.model_copy(update={"correzione_ifs_canali": True})
    config = base.model_copy(update={"features": caratteristiche})
    pesi = fold_dir(config, 94) / WEIGHTS_NAME
    pesi.parent.mkdir(parents=True)
    pesi.write_bytes(b"pesi")
    config.ifs_store_path.mkdir(parents=True)
    (config.ifs_store_path / ".zmetadata").write_text('{"metadata": {}}', encoding="utf-8")
    mensile = config.correzione_ifs_mensile_path
    mensile.write_bytes(b"mensile A")
    config.ifs_correction_path.write_bytes(b"scarto A")

    prima = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True)
    era5 = valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=False)
    # Lo scarto medio non entra negli ingressi di questo modello, la correzione mensile si'.
    config.ifs_correction_path.write_bytes(b"scarto B")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) == prima
    mensile.write_bytes(b"mensile B")
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=True) != prima
    # Con ERA5 le correzioni valgono 0: nessuna delle due conta.
    assert valuta_per_quota.chiave_cache(config, 94, ingressi_ifs=False) == era5


def test_con_la_griglia_globale_la_chiave_segue_lo_store_globale_degli_ingressi(
    tmp_path: Path,
) -> None:
    base = Config.load(CONFIG_PATH, project_root=tmp_path)
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_era5_globale": True})}
    )
    pesi = fold_dir(config, 94) / WEIGHTS_NAME
    pesi.parent.mkdir(parents=True)
    pesi.write_bytes(b"pesi")
    config.ifs_store_path.mkdir(parents=True)
    (config.ifs_store_path / ".zmetadata").write_text('{"metadata": {}}', encoding="utf-8")
    config.ifs_correction_path.write_bytes(b"correzione")
    for store in (config.era5_globale_path, config.ifs_globale_path):
        (store / "u250").mkdir(parents=True)
        (store / "u250" / "0.0.0").write_bytes(b"blocco")

    def chiave(con: Config, ingressi_ifs: bool) -> str:
        return valuta_per_quota.chiave_cache(con, 94, ingressi_ifs=ingressi_ifs)

    era5, ifs = chiave(config, False), chiave(config, True)
    senza = {ingressi_ifs: chiave(base, ingressi_ifs) for ingressi_ifs in (False, True)}
    # Uno slot scritto nello store IFS globale cambia la sola chiave con ingressi IFS.
    (config.ifs_globale_path / "u250" / "0.0.0").write_bytes(b"blocco con uno slot in piu'")
    assert chiave(config, True) != ifs
    assert chiave(config, False) == era5
    (config.era5_globale_path / "u250" / "0.0.0").write_bytes(b"blocco ERA5 riscritto")
    assert chiave(config, False) != era5
    # Senza la griglia globale gli store globali non contano.
    assert {ingressi_ifs: chiave(base, ingressi_ifs) for ingressi_ifs in (False, True)} == senza


def test_la_chiave_segue_statistiche_raccordo_store_letti_e_versione(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = Config.load(CONFIG_PATH, project_root=tmp_path)
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_inca": True})}
    )
    cartella = fold_dir(config, 94)
    cartella.mkdir(parents=True)
    (cartella / WEIGHTS_NAME).write_bytes(b"pesi")
    statistiche = cartella / "norm_stats.parquet"
    statistiche.write_bytes(b"statistiche A")
    for store in (config.zarr_path, config.inca_path):
        (store / "t2m").mkdir(parents=True)
        (store / ".zmetadata").write_text("{}", encoding="utf-8")
        (store / "t2m" / "0.0.0").write_bytes(b"blocco")
    raccordo = config.inca_raccordo_path
    raccordo.write_bytes(b"raccordo A")

    def chiave(con: Config = config) -> str:
        return valuta_per_quota.chiave_cache(con, 94, ingressi_ifs=False)

    prima = chiave()
    assert chiave() == prima
    # Una dipendenza alla volta: la chiave cambia e torna com'era quando la si ripristina.
    for file, altro in (
        (statistiche, b"statistiche B"),
        (raccordo, b"raccordo B"),
        (config.inca_path / "t2m" / "0.0.0", b"blocco riscritto"),
        (config.zarr_path / ".zmetadata", b'{"t2m": 1}'),
    ):
        contenuto = file.read_bytes()
        file.write_bytes(altro)
        assert chiave() != prima, file.name
        file.write_bytes(contenuto)
        assert chiave() == prima
    nuovo = config.inca_path / "t2m" / "1.0.0"
    nuovo.write_bytes(b"blocco")
    assert chiave() != prima
    nuovo.unlink()
    # Uno store che la config non legge non conta, come il raccordo senza INCA.
    (config.imerg_path / "tp").mkdir(parents=True)
    assert chiave() == prima
    senza_inca = chiave(base)
    raccordo.write_bytes(b"raccordo C")
    assert chiave(base) == senza_inca
    versione = valuta_per_quota.VERSIONE_METRICHE + 1
    monkeypatch.setattr(valuta_per_quota, "VERSIONE_METRICHE", versione)
    assert chiave(base) != senza_inca


def test_bootstrap_con_zero_uno_e_due_blocchi() -> None:
    somme = np.arange(12, dtype=np.float64).reshape(3, 2, 2) + 1.0
    for blocchi in (np.array([], dtype=np.int64), np.zeros(3, dtype=np.int64)):
        (ricampionate,) = valuta_per_quota.ricampiona_a_blocchi(
            [somme[: blocchi.size]], blocchi, ripetizioni=5, seme=0
        )
        assert ricampionate.shape == (5, 2, 2) and np.isnan(ricampionate).all()
    (due,) = valuta_per_quota.ricampiona_a_blocchi(
        [somme], np.array([0, 0, 1]), ripetizioni=5, seme=0
    )
    assert np.isfinite(due).all()
    finestre = np.ones((3, 1, 1, len(valuta_per_quota.QUANTITA)))
    for blocchi, stimabile in ((np.zeros(3), False), (np.array([0, 0, 1]), True)):
        (metriche,) = valuta_per_quota.bootstrap_stimabile(
            [finestre], blocchi, ripetizioni=5, seme=0
        )
        assert np.isfinite(metriche["t2m_mae_c"]).all() == stimabile
        assert stimabile or all(np.isnan(valori).all() for valori in metriche.values())


def test_con_pochi_blocchi_gli_intervalli_sono_indicativi_e_i_numeri_restano(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sotto `BLOCCHI_DECISIVI` le intestazioni dicono che gli intervalli non decidono; numeri e
    intervalli restano quelli senza la regola, e da 10 blocchi in su l'uscita e' identica."""
    note = [valuta_per_quota.nota_sui_blocchi(numero) for numero in (0, 1, 2, 9, 10, 40)]
    assert note[:2] == [" (intervalli non stimabili)"] * 2
    assert all("intervalli indicativi, non decisivi" in nota for nota in note[2:4])
    assert note[4:] == ["", ""]
    decisivi = valuta_per_quota.BLOCCHI_DECISIVI
    gruppi = _gruppi()
    argomenti = argparse.Namespace(giorni_per_blocco=5, ripetizioni=50, seme=0)
    for finestre, blocchi in ((12, 3), (50, 10)):
        generatore = np.random.default_rng(finestre)
        forma = (finestre, 2, len(gruppi.nomi), len(valuta_per_quota.QUANTITA))
        somme = [generatore.uniform(0.5, 1.5, size=forma) for _ in range(2)]
        osservati = generatore.gamma(0.3, 8.0, size=(finestre, 2, 4, 4))
        eventi = np.stack([osservati >= soglia for soglia in SOGLIE_MM], axis=1)
        brier = [
            np.stack(
                [
                    valuta_per_quota.somme_brier_soglie(probabilita, osservato, gruppi.maschere)
                    for probabilita, osservato in zip(modello, osservati, strict=True)
                ]
            )
            for modello in (np.where(eventi, 0.8, 0.05), np.where(eventi, 0.5, 0.2))
        ]
        istanti = [datetime(2026, 1, 1) + timedelta(days=giorno) for giorno in range(finestre)]
        uscite = []
        # Con 0 blocchi decisivi la regola e' spenta: l'uscita di prima.
        for soglia in (decisivi, 0):
            monkeypatch.setattr(valuta_per_quota, "BLOCCHI_DECISIVI", soglia)
            valuta_per_quota.stampa_confronto(["A", "B"], gruppi, somme, istanti, argomenti)
            valuta_per_quota.stampa_confronto_brier(["A", "B"], gruppi, brier, istanti, argomenti)
            uscite.append(capsys.readouterr().out.splitlines())
        diverse = [riga for riga, altra in zip(*uscite, strict=True) if riga != altra]
        assert len(diverse) == (0 if blocchi >= decisivi else 2)
        assert all("intervalli indicativi, non decisivi" in riga for riga in diverse)


def test_checkpoint_riletto_mentre_un_addestramento_lo_salva(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cartella = tmp_path / "fold_94"
    save_model(cartella, {"peso": np.zeros(2, np.float32)}, {"epoch": 1})
    # A meta' pubblicazione della generazione nuova (la gara della revisione R11): i pesi nuovi
    # sono gia' al loro posto, il manifesto e' ancora quello vecchio.
    nuovi = {"peso": np.ones(2, np.float32)}
    (cartella / WEIGHTS_NAME).write_bytes(pesi_in_byte(nuovi))
    with pytest.raises(PersistenceError):
        load_model(cartella)
    pause: list[float] = []

    def aspetta(secondi: float) -> None:
        pause.append(secondi)
        save_model(cartella, nuovi, {"epoch": 2})

    monkeypatch.setattr(valuta_per_quota, "time", SimpleNamespace(sleep=aspetta))
    pesi, metadati = valuta_per_quota.ritenta_se_in_scrittura(load_model)(cartella)
    assert (metadati["epoch"], pesi["peso"].tolist(), pause) == (2, [1.0, 1.0], [1.0])

    # Come in `load_checkpoint`: il TrainingError causato da PersistenceError si ritenta fino
    # all'ultimo tentativo, un altro TrainingError passa subito.
    def illeggibile() -> None:
        try:
            raise PersistenceError("manifesto illeggibile")
        except PersistenceError as errore:
            raise TrainingError(str(errore)) from errore

    def incompatibile() -> None:
        raise TrainingError("canali diversi")

    pause.clear()
    monkeypatch.setattr(valuta_per_quota, "time", SimpleNamespace(sleep=pause.append))
    with pytest.raises(TrainingError, match="manifesto"):
        valuta_per_quota.ritenta_se_in_scrittura(illeggibile)()
    assert pause == [1.0, 2.0, 4.0]
    pause.clear()
    with pytest.raises(TrainingError, match="canali"):
        valuta_per_quota.ritenta_se_in_scrittura(incompatibile)()
    assert pause == []
