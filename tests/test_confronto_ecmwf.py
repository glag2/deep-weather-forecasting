"""Confronto con IFS HRES e AIFS Single: calcoli comuni (`dwf.confronto_ecmwf`) e rapporto, dalla
rete finta al CSV (`scripts/confronta_ecmwf.py`)."""

import csv
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from dwf.confronto_ecmwf import (
    CAMPI,
    GIORNI,
    QUANTITA,
    SCADENZE_ORE,
    T2M_MAE,
    T2M_RMSE,
    TP_BRIER,
    TP_MAE,
    VENTO_MAE,
    ConfrontoError,
    Dominio,
    VeritaSullaGriglia,
    bias_di_frequenza,
    campi_della_corsa,
    conteggi_24h_alle_stazioni,
    esito,
    ets,
    in_unita_comuni,
    leggi_corsa,
    misura_corsa,
    percorso_corsa,
    raccogli_giorni,
    salva_corsa,
    senza_errore_medio,
    somme_alle_stazioni,
    somme_sulla_griglia,
    t2m_alla_quota,
    variazione,
)
from dwf.data.features import NormStats
from dwf.data.inca import QUOTA_RIFERIMENTO_M
from dwf.data.operational import GRAVITY_M_S2, OperationalRun
from dwf.models.heads import OutputLayout
from dwf.osservazioni import Stazione
from dwf.persistence import WEIGHTS_NAME, save_metadata
from dwf.punto import GRADIENTE_TERMICO_K_PER_M
from dwf.valutazione_quota import gruppi_di_valutazione
from scripts import confronta_ecmwf

LATITUDINI = np.arange(48.5, 44.9, -0.25)
LONGITUDINI = np.arange(10.0, 15.1, 0.25)
CORSA = datetime(2026, 6, 1)


def corsa_finta(t2m: float, pioggia_6h: float = 1.0, vento: float = 0.0) -> dict[str, np.ndarray]:
    """Una corsa di ECMWF costante, con la neve data piu' alta della pioggia."""
    forma = (len(SCADENZE_ORE), len(LATITUDINI), len(LONGITUDINI))
    cumulata = np.broadcast_to(
        pioggia_6h * np.arange(1.0, len(SCADENZE_ORE) + 1.0)[:, None, None], forma
    )
    return campi_della_corsa(
        {
            "t2m": np.full(forma, t2m, dtype=np.float32),
            "u10": np.full(forma, vento, dtype=np.float32),
            "v10": np.zeros(forma, dtype=np.float32),
            "tcc": np.full(forma, 1.2, dtype=np.float32),
            "tp": cumulata,
            "sf": 2.0 * cumulata,
        }
    )


def test_ifs_e_aifs_nelle_stesse_unita() -> None:
    np.testing.assert_allclose(in_unita_comuni("tp", [0.002], "m"), [2.0], rtol=1e-6)
    np.testing.assert_allclose(in_unita_comuni("tp", [2.0], "kg m**-2"), [2.0])
    np.testing.assert_allclose(in_unita_comuni("tcc", [50.0], "%"), [0.5])
    np.testing.assert_allclose(in_unita_comuni("tcc", [0.5], "(0 - 1)"), [0.5])
    np.testing.assert_allclose(in_unita_comuni("t2m", [273.15], "K"), [0.0], atol=1e-4)
    with pytest.raises(ConfrontoError, match="inattese"):
        in_unita_comuni("tp", [1.0], "%")


def test_il_percorso_di_aifs_e_un_modello_ignoto() -> None:
    run = OperationalRun(date(2026, 6, 1), 0, 24, source="pc", model="aifs-single")
    assert run.index_url.endswith(
        "/20260601/00z/aifs-single/0p25/oper/20260601000000-24h-oper-fc.index"
    )
    assert "/00z/ifs/0p25/oper/" in OperationalRun(date(2026, 6, 1), 0, 24).grib_url
    with pytest.raises(ValueError, match="Modello non supportato"):
        OperationalRun(date(2026, 6, 1), 0, 24, model="altro")


def test_le_cumulate_diventano_accumuli_e_la_neve_non_supera_la_pioggia() -> None:
    campi = corsa_finta(10.0)
    assert set(campi) == set(CAMPI)
    np.testing.assert_allclose(campi["tp6"], 1.0)
    np.testing.assert_allclose(campi["sf6"], 1.0)
    np.testing.assert_array_equal(campi["p_tp"], 1.0)
    np.testing.assert_array_equal(campi["tcc"], 1.0)
    np.testing.assert_array_equal(corsa_finta(10.0, pioggia_6h=0.05)["p_tp"], 0.0)


def test_somme_con_errore_costante_e_senza_pioggia_nella_verita() -> None:
    maschere = np.ones((1, len(LATITUDINI), len(LONGITUDINI)), dtype=bool)
    veri = corsa_finta(8.0, vento=3.0)
    previsti = corsa_finta(10.0, pioggia_6h=0.05)
    somme = somme_sulla_griglia(previsti, veri, maschere)
    np.testing.assert_allclose(T2M_MAE.valore(somme), 2.0)
    np.testing.assert_allclose(T2M_RMSE.valore(somme), 2.0)
    np.testing.assert_allclose(VENTO_MAE.valore(somme), 3.0)
    np.testing.assert_allclose(TP_MAE.valore(somme), 0.95, rtol=1e-6)
    np.testing.assert_allclose(TP_BRIER.valore(somme), 1.0)
    mancati = somme[..., QUANTITA.index("tp_mancati")]
    np.testing.assert_array_equal(mancati, maschere.sum())
    # L'analisi IFS non ha la pioggia: conteggio zero, misura non definita e non un falso zero.
    senza = {nome: valori for nome, valori in veri.items() if nome not in ("tp6", "sf6")}
    somme_senza = somme_sulla_griglia(previsti, senza, maschere)
    assert np.isnan(TP_MAE.valore(somme_senza)).all()
    np.testing.assert_allclose(T2M_MAE.valore(somme_senza), 2.0)


def test_errore_dimezzato_per_mae_e_rmse_e_verdetti() -> None:
    numero = np.array([1.0, 2.0, 3.0, 4.0])
    somme = {}
    for nome, errore in (("nostra", 1.0), ("rivale", 2.0)):
        somme[nome] = np.zeros((4, len(QUANTITA)))
        somme[nome][:, QUANTITA.index("n")] = numero
        somme[nome][:, QUANTITA.index("t2m_abs")] = errore * numero
        somme[nome][:, QUANTITA.index("t2m_quad")] = errore**2 * numero
    for misura in (T2M_MAE, T2M_RMSE):
        risultato = variazione(somme["nostra"], somme["rivale"], misura, np.arange(4))
        np.testing.assert_allclose([float(x) for x in risultato], -0.5, atol=1e-9)
    assert [esito(-0.2, -0.1), esito(-0.1, 0.1), esito(0.1, 0.2)] == ["meglio", "pari", "peggio"]
    assert esito(np.nan, np.nan) == "non stimabile"


def test_l_intervallo_dell_rmse_segue_quello_dei_quadrati() -> None:
    generatore = np.random.default_rng(3)
    somme = [np.zeros((40, len(QUANTITA))) for _ in range(2)]
    for valori, scala in zip(somme, (0.9, 1.0), strict=True):
        valori[:, QUANTITA.index("n")] = 100.0
        valori[:, QUANTITA.index("t2m_quad")] = scala * generatore.uniform(80.0, 120.0, 40)
    blocchi = np.arange(40) // 5
    rmse = variazione(*somme, T2M_RMSE, blocchi)
    assert rmse.basso < rmse.stima < rmse.alto
    mse = variazione(*somme, T2M_RMSE.__class__("mse", "", "t2m_quad", "n"), blocchi)
    np.testing.assert_allclose((1.0 + rmse.alto) ** 2, 1.0 + mse.alto)
    np.testing.assert_allclose((1.0 + rmse.stima) ** 2, 1.0 + mse.stima)


def test_i_giorni_raccolgono_quattro_scadenze_e_in_coda_c_e_il_totale() -> None:
    somme = np.arange(20.0)[None, :, None]
    giorni = raccogli_giorni(somme)[0, :, 0]
    np.testing.assert_array_equal(giorni[:GIORNI], somme.reshape(GIORNI, 4).sum(axis=1))
    assert giorni[-1] == somme.sum()
    with pytest.raises(ConfrontoError):
        raccogli_giorni(np.zeros((1, 7, 1)))


def test_ets_e_bias_di_frequenza() -> None:
    assert float(ets(np.array([5.0, 0.0, 0.0, 5.0]))) == pytest.approx(1.0)
    # Eventi previsti a caso: nessuna abilita'.
    assert float(ets(np.array([25.0, 25.0, 25.0, 25.0]))) == pytest.approx(0.0)
    assert float(bias_di_frequenza(np.array([3.0, 3.0, 1.0, 0.0]))) == pytest.approx(1.5)
    assert np.isnan(bias_di_frequenza(np.array([0.0, 3.0, 0.0, 9.0])))


def test_alle_stazioni_quota_valori_mancanti_ed_errore_medio() -> None:
    assert t2m_alla_quota(np.array([10.0]), np.array([500.0]), np.array([1500.0]))[
        0
    ] == pytest.approx(10.0 + 1000.0 * GRADIENTE_TERMICO_K_PER_M)
    vera = np.random.default_rng(0).normal(size=(6, 20, 3))
    vera[0, 0, 0] = np.nan
    tolta = senza_errore_medio(vera + 1.5, vera)
    np.testing.assert_allclose(tolta[1:], vera[1:], atol=1e-9)
    pioggia = np.ones((6, 20, 3))
    osservata = np.where(np.isnan(vera), np.nan, 1.0)
    maschere = np.array([[True, True, True], [True, False, False]])
    somme = somme_alle_stazioni(vera + 1.5, vera, pioggia, pioggia, osservata, maschere)
    assert somme[0, 0, :, QUANTITA.index("n")].tolist() == [2.0, 0.0]
    assert somme[0, 0, :, QUANTITA.index("tp_n")].tolist() == [2.0, 0.0]
    np.testing.assert_allclose(T2M_MAE.valore(somme.sum(axis=(0, 1))), 1.5)
    # 24 ore: 4 mm previsti e osservati; il giorno senza una delle quattro osservazioni non conta.
    tabella = conteggi_24h_alle_stazioni(pioggia, osservata, maschere)
    assert tabella.shape == (6, GIORNI, 3, 2, 4)
    assert tabella[0, 0, 0].tolist() == [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert tabella[1, 0, 1, 0].tolist() == [0.0, 0.0, 0.0, 3.0]


def _store_finto(percorso: Path, con_pioggia: bool, giorni: int = 10) -> Path:
    """Uno store `(slot, lat, lon)` ogni 6 ore da due giorni prima di `CORSA`, in unita' ERA5: 8 C,
    vento 5 m/s, 1 mm di pioggia ogni 6 ore."""
    gruppo = zarr.open_group(percorso, mode="w")
    ore = np.arange(0, 24 * giorni, 6)
    tempo = gruppo.create_array("valid_time", data=ore.astype(np.int64))
    tempo.attrs["units"] = "hours since 2026-05-30 00:00:00"
    forma = (len(ore), len(LATITUDINI), len(LONGITUDINI))
    campi = {"t2m": 281.15, "u10": 3.0, "v10": 4.0, "tcc": 0.5}
    if con_pioggia:
        campi |= {"tp": 0.001, "sf": 0.0}
    for nome, valore in campi.items():
        gruppo.create_array(nome, data=np.full(forma, valore, dtype=np.float32))
    return percorso


def test_una_corsa_misurata_si_salva_e_si_rilegge(tmp_path: Path) -> None:
    era5 = VeritaSullaGriglia(_store_finto(tmp_path / "era5.zarr", True), con_pioggia=True)
    analisi = VeritaSullaGriglia(_store_finto(tmp_path / "ifs.zarr", False), con_pioggia=False)
    quota = np.full((len(LATITUDINI), len(LONGITUDINI)), 700.0, dtype=np.float32)
    gruppi = gruppi_di_valutazione(quota, np.ones_like(quota), LATITUDINI, LONGITUDINI)
    dominio = Dominio(LATITUDINI, LONGITUDINI, quota, gruppi)
    stazioni = [Stazione("arpav", "1", "una", 46.4, 12.3, 900.0)]
    contenuto = misura_corsa(corsa_finta(10.0), CORSA, dominio, era5, analisi, stazioni, quota)
    percorso = percorso_corsa(tmp_path / "ifs", CORSA)
    assert percorso.name == "2026060100.npz"
    salva_corsa(percorso, contenuto)
    letto = leggi_corsa(percorso)
    assert set(letto) == set(contenuto)
    np.testing.assert_allclose(T2M_MAE.valore(letto["somme_era5"])[:, 0], 2.0, atol=1e-4)
    np.testing.assert_allclose(VENTO_MAE.valore(letto["somme_ifs"])[:, 0], 5.0, atol=1e-5)
    np.testing.assert_allclose(TP_MAE.valore(letto["somme_era5"])[:, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(letto["stazioni_t2m"], 10.0)
    np.testing.assert_allclose(letto["stazioni_quota_modello"], [700.0])
    assert letto["riquadro_t2m"].shape == (20, 12, 17)
    assert letto["riquadro_lat"][0] == 48.0 and letto["riquadro_lon"][-1] == 14.5
    # Una corsa che lo store non copre, o con un campo guasto, e' un errore e non un numero.
    with pytest.raises(ConfrontoError, match="non copre"):
        era5.leggi(CORSA + timedelta(days=30))
    guasta = corsa_finta(10.0)
    guasta["tcc"][3, 0, 0] = np.nan
    with pytest.raises(ConfrontoError, match="tcc"):
        misura_corsa(guasta, CORSA, dominio, era5, analisi, stazioni, quota)
    np.savez(percorso, versione_formato=np.int64(0))
    with pytest.raises(ConfrontoError, match="formato"):
        leggi_corsa(percorso)


QUOTA_MODELLO_M = 700.0
STAZIONI = [
    Stazione("arpav", "1", "nel riquadro", 46.4, 12.3, 900.0),
    Stazione("dwd", "2", "fuori dal riquadro", 48.0, 11.0, 600.0),
]
# T0 ogni 5 giorni: quattro blocchi da 10 giorni.
CORSE = [CORSA + timedelta(days=5 * indice) for indice in range(7)]


def _vera_alla_stazione(stazione: Stazione) -> float:
    return 8.0 + GRADIENTE_TERMICO_K_PER_M * (stazione.quota_m - QUOTA_MODELLO_M)


def _config_finta(radice: Path) -> SimpleNamespace:
    """Un progetto con gli store che il confronto legge."""
    dati = radice / "datasets"
    statici = zarr.open_group(dati / "statici.zarr", mode="w")
    statici.create_array("latitude", data=LATITUDINI)
    statici.create_array("longitude", data=LONGITUDINI)
    forma = (len(LATITUDINI), len(LONGITUDINI))
    statici.create_array("z", data=np.full(forma, QUOTA_MODELLO_M * GRAVITY_M_S2))
    statici.create_array("lsm", data=np.ones(forma))
    punti = zarr.open_group(dati / "stazioni.zarr", mode="w")
    punti.attrs["stazioni"] = json.dumps(
        [
            {
                "fonte": s.fonte,
                "id": s.id,
                "nome": s.nome,
                "lat": s.lat,
                "lon": s.lon,
                "quota_m": s.quota_m,
            }
            for s in STAZIONI
        ]
    )
    primo = (CORSA - confronta_ecmwf.ORIGINE_SLOT) // timedelta(hours=6)
    # 5 C in piu' alla stazione con medie orarie: conta la verita' all'istante, non lo store.
    vere = [_vera_alla_stazione(s) + (5.0 if s.fonte == "arpav" else 0.0) for s in STAZIONI]
    for nome, valori in (("t2m", vere), ("tp6", [1.0, 1.0])):
        punti.create_array(
            nome, shape=(primo + 200, 2), chunks=(1000, 2), dtype="f4", fill_value=np.nan
        )
        punti[nome][primo : primo + 200] = np.broadcast_to(np.float32(valori), (200, 2))
    return SimpleNamespace(
        data_root=dati,
        zarr_path=_store_finto(dati / "era5.zarr", True, giorni=45),
        ifs_store_path=_store_finto(dati / "ifs.zarr", False, giorni=45),
        static_path=dati / "statici.zarr",
        stazioni_punti_path=dati / "stazioni.zarr",
        paths=SimpleNamespace(models_subdir="finta"),
        windows=SimpleNamespace(input_slots=21, output_slots=len(SCADENZE_ORE)),
        features=SimpleNamespace(
            include_inca=True, inca_bersagli=["t2m"], correzione_ifs_canali=True
        ),
        training=SimpleNamespace(
            spatial_weighting=SimpleNamespace(focus_lat=46.4, focus_lon=12.4, focus_radius_deg=1.5)
        ),
    )


def _misura_ecmwf(config: SimpleNamespace) -> None:
    """IFS 2 C sopra il vero con 1 mm di pioggia di troppo, AIFS 1 C sopra; le versioni cambiano
    alla terza corsa."""
    dominio = confronta_ecmwf.leggi_dominio(config)
    era5 = VeritaSullaGriglia(config.zarr_path, con_pioggia=True)
    analisi = VeritaSullaGriglia(config.ifs_store_path, con_pioggia=False)
    for modello, t2m, pioggia in (("ifs", 10.0, 2.0), ("aifs", 9.0, 1.0)):
        for numero, corsa in enumerate(CORSE):
            contenuto = misura_corsa(
                corsa_finta(t2m, pioggia_6h=pioggia, vento=5.0),
                corsa,
                dominio,
                era5,
                analisi,
                STAZIONI,
                dominio.quota_m,
            )
            contenuto["modello"] = np.array(modello)
            contenuto["versione"] = np.array("vecchia" if numero < 2 else "nuova")
            salva_corsa(
                percorso_corsa(config.data_root / "confronto_ecmwf" / modello, corsa), contenuto
            )


class _ReteFinta:
    """Al posto di `valuta_innesto.Modello`: 8,5 C sulla griglia e 7 C a 1 km, a 1000 m."""

    costruite = 0

    def __init__(self, percorso: Path, args: object, radice: Path, correzione: str) -> None:
        type(self).costruite += 1
        assert correzione == confronta_ecmwf.CORREZIONE_DEL_TEST
        bersagli = [
            SimpleNamespace(name="t2m", head="gaussian"),
            SimpleNamespace(name="tp", head="hurdle"),
            SimpleNamespace(name="sf", head="fraction_of", soglie_24h_mm=[1.0, 10.0, 20.0]),
            SimpleNamespace(name="tcc", head="gaussian", limiti=[0.0, 1.0]),
            SimpleNamespace(name="u10", head="gaussian"),
            SimpleNamespace(name="v10", head="gaussian"),
        ]
        self.layout = OutputLayout.from_targets(bersagli, len(SCADENZE_ORE))
        nomi = [bersaglio.name for bersaglio in bersagli]
        # Come le statistiche vere: temperatura in gradi C, pioggia in m con log1p dei mm.
        self.stats = NormStats(
            mean={**dict.fromkeys(nomi, 0.0), "t2m": 14.0},
            std={**dict.fromkeys(nomi, 1.0), "t2m": 13.0},
            transform={**dict.fromkeys(nomi, "identity"), "tp": "log1p"},
            scale={**dict.fromkeys(nomi, 1.0), "tp": 1000.0},
            computed_on_split="train",
        )
        lat, lon = np.meshgrid([46.4, 46.39], [12.3, 12.31], indexing="ij")
        self.reader = SimpleNamespace(
            valid_time=lambda slot: CORSA + timedelta(hours=6 * slot),
            latitudes=LATITUDINI,
            longitudes=LONGITUDINI,
            geometria_inca=((LATITUDINI[0] - lat) / 0.25, (lon - LONGITUDINI[0]) / 0.25, 0.04),
            statici_inca=np.full((2, 2, 2), (1000.0 - QUOTA_RIFERIMENTO_M) / 1000.0),
        )
        # L'ultimo T0 non ha la finestra: come dove mancano gli ingressi IFS.
        self.starts = [20 * indice - 20 for indice in range(len(CORSE) - 1)]

    def prevedi(self, posizione: int) -> tuple[dict, None, torch.Tensor]:
        previsione = torch.zeros(
            1, self.layout.total_channels, len(LATITUDINI), len(LONGITUDINI)
        )
        for variabile, componente, valore in (
            ("t2m", "mean", self.stats.normalize("t2m", np.array([8.5]))[0]),
            ("tp", "occurrence_logit", 50.0),
            ("tp", "amount", self.stats.normalize("tp", np.array([0.001]))[0]),
            ("tcc", "mean", 1.3),
            ("u10", "mean", 3.0),
            ("v10", "mean", 4.0),
            *(("sf", f"soglia_{indice}", -50.0) for indice in range(3)),
        ):
            blocco = self.layout.block(variabile, componente)
            previsione[:, blocco.start : blocco.stop] = valore
        return {}, None, previsione

    def uscite_fini(self, campione, uscita, bersagli, n_uscita) -> dict[str, np.ndarray]:
        assert bersagli == ("t2m",)
        return {"t2m": np.full((n_uscita, 2, 2), 7.0)}


def test_dalla_rete_al_rapporto_con_errori_noti(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config_finta(tmp_path)
    _misura_ecmwf(config)
    pesi = tmp_path / "models" / "finta" / "fold_94"
    pesi.mkdir(parents=True)
    (pesi / WEIGHTS_NAME).write_bytes(b"pesi")
    save_metadata(pesi, {"epoch": 7})
    ore = pd.date_range(CORSA, CORSE[-1] + timedelta(days=6), freq="h")
    tabella = pd.DataFrame({"t2m_c": _vera_alla_stazione(STAZIONI[0]), "tp_mm": 0.0}, index=ore)
    monkeypatch.setattr(
        confronta_ecmwf, "Config", SimpleNamespace(load=lambda *_, **__: config)
    )
    monkeypatch.setattr(
        confronta_ecmwf, "leggi_arpav", lambda cartella, anni: {STAZIONI[0]: tabella}
    )
    monkeypatch.setattr("dwf.train.fold_dir", lambda *_: pesi)
    monkeypatch.setattr("scripts.valuta_innesto.Modello", _ReteFinta)
    monkeypatch.setattr(_ReteFinta, "costruite", 0)

    def lancia(fino: datetime) -> list[dict[str, str]]:
        argomenti = ["--config", "finta.yaml", "--nome", "Finta", "--progetto", str(tmp_path)]
        argomenti += ["--da", f"{CORSA:%Y-%m-%d}", "--fino", f"{fino:%Y-%m-%d}"]
        argomenti += ["--threads", str(torch.get_num_threads())]
        monkeypatch.setattr(sys, "argv", ["confronta_ecmwf.py", *argomenti])
        confronta_ecmwf.main()
        with (cartella / "rapporto.csv").open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    cartella = pesi / "confronto_ecmwf_ifs_test"
    # Senza la correzione stimata fuori dal periodo di test, ingressi compresi, non si misura.
    correzione = config.data_root / confronta_ecmwf.CORREZIONE_DEL_TEST
    for escluso in (None, "", ["2026-05-28", "2026-07-08"]):
        if escluso is not None:
            np.savez(correzione, escluso=np.array(escluso))
        with pytest.raises(SystemExit, match="--escludi 2026-05-27 2026-07-01"):
            lancia(CORSE[-1])
    np.savez(correzione, escluso=np.array(["2026-05-27", "2026-07-08"]))
    righe = lancia(CORSE[-1])
    assert "1 T0 senza finestra nello split test o senza ingressi ifs" in capsys.readouterr().out

    def riga(giudice: str, gruppo: str, misura: str) -> dict[str, str]:
        chiave = (giudice, gruppo, misura, "giorni 1-5")
        return next(
            r for r in righe if (r["giudice"], r["gruppo"], r["misura"], r["tempo"]) == chiave
        )

    for giudice, gruppo in (
        ("era5", "dominio/tutte"),
        ("era5", "dolomiti/tutte"),
        ("analisi_ifs", "dominio/tutte"),
        ("stazioni", "tutte"),
        ("stazioni", "arpav"),
    ):
        for misura in ("t2m_mae", "t2m_rmse"):
            trovata = riga(giudice, gruppo, misura)
            errori = [float(trovata[nome]) for nome in ("ifs", "aifs", "rete")]
            np.testing.assert_allclose(errori, [2.0, 1.0, 0.5], atol=1e-3)
            np.testing.assert_allclose(float(trovata["rete_contro_ifs"]), -0.75, atol=1e-3)
            np.testing.assert_allclose(float(trovata["rete_contro_aifs"]), -0.5, atol=1e-3)
            assert trovata["rete_contro_aifs_esito"] == "meglio"
    pioggia = riga("stazioni", "tutte", "tp_mae")
    errori = [float(pioggia[nome]) for nome in ("ifs", "aifs", "rete")]
    np.testing.assert_allclose(errori, [1.0, 0.0, 0.0], atol=1e-5)
    # A 1 km: 7 C a 1000 m portati ai 900 m dell'unica stazione del riquadro.
    fine = riga("stazioni_1km", "riquadro", "t2m_mae")
    attesa = abs(7.0 - 100.0 * GRADIENTE_TERMICO_K_PER_M - _vera_alla_stazione(STAZIONI[0]))
    np.testing.assert_allclose(float(fine["rete_1km"]), attesa, atol=1e-3)

    contenuto = leggi_corsa(percorso_corsa(cartella, CORSE[0]))
    for nome, valore in (("t2m", 8.5), ("tcc", 1.0), ("tp6", 1.0), ("sf6", 0.5), ("p_tp", 1.0)):
        np.testing.assert_allclose(contenuto[f"riquadro_{nome}"], valore, atol=1e-4)
    # Le teste per soglia decidono la neve a 24 ore: nessun evento previsto.
    assert contenuto["neve24_era5"][..., :2].sum() == 0
    testo = (cartella / "rapporto.md").read_text(encoding="utf-8")
    assert "# Confronto con ECMWF: Finta" in testo and "6 corse" in testo
    assert "Finta epoca 8, pesi " in testo
    assert "Solo con le ultime versioni dei modelli (4 corse dal 11/06/2026)" in testo
    assert "Vale AIFS Single al giorno" in testo

    # Con tutte le corse gia' misurate la rete non si ricarica; con altri pesi si rimisurano.
    assert _ReteFinta.costruite == 1
    lancia(CORSE[-2])
    assert _ReteFinta.costruite == 1
    (pesi / WEIGHTS_NAME).write_bytes(b"altri pesi")
    lancia(CORSE[-2])
    assert _ReteFinta.costruite == 2


def test_il_periodo_di_default_e_quello_dello_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dwf.data.dataset.split_bounds", lambda *_: (35460, 35820))
    args = SimpleNamespace(da=None, fino=None, fold=94, split="test")
    assert confronta_ecmwf.periodo_dei_t0(None, args) == (date(2026, 4, 10), date(2026, 7, 8))
    args.da = date(2026, 5, 13)
    assert confronta_ecmwf.periodo_dei_t0(None, args) == (date(2026, 5, 13), date(2026, 7, 8))
    monkeypatch.setattr("dwf.data.dataset.split_bounds", lambda *_: None)
    with pytest.raises(SystemExit, match="non ha lo split"):
        confronta_ecmwf.periodo_dei_t0(None, args)


def test_a_quale_giorno_il_rivale_fa_lo_stesso_errore() -> None:
    rivale = np.array([1.0, 1.2, 1.1, 1.6, 2.0])
    assert confronta_ecmwf.giorno_equivalente(0.9, rivale) == "<1"
    assert confronta_ecmwf.giorno_equivalente(1.1, rivale) == "1.5"
    assert confronta_ecmwf.giorno_equivalente(1.8, rivale) == "4.5"
    assert confronta_ecmwf.giorno_equivalente(2.5, rivale) == ">5"
    assert confronta_ecmwf.giorno_equivalente(np.nan, rivale) == "-"
