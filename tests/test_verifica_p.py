"""Test della verifica di P: emissioni, verita' ERA5, campi decodificati nel layout di H."""

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwf.config import Config
from dwf.data.dataset import build_targets, target_specs
from dwf.data.features import NormStats
from dwf.models.heads import OutputLayout
from dwf.neve24 import SOGLIE_MM
from dwf.predict import Forecast
from dwf.valutazione_quota import QUANTITA, gruppi_di_valutazione, intervallo_variazione_relativa
from scripts import previsione_operativa as operativa
from scripts import verifica_p
from scripts.valuta_per_quota import _probabilita_teste, campi_della_finestra
from scripts.valuta_periodo_r import Climatologia

RADICE = Path(__file__).resolve().parents[1]
SOGLIA_TP = 1e-4
STATS = NormStats(
    mean={"t2m": 5.0, "tp": 0.3, "tcc": 0.6, "u10": 0.5, "v10": -0.2},
    std={"t2m": 8.0, "tp": 0.9, "tcc": 0.35, "u10": 4.0, "v10": 3.5},
    transform={
        "t2m": "identity", "tp": "log1p", "tcc": "identity", "u10": "identity", "v10": "identity"
    },
    scale={"t2m": 1.0, "tp": 1000.0, "tcc": 1.0, "u10": 1.0, "v10": 1.0},
    computed_on_split="train",
)
# Riquadro del cerchio delle Dolomiti sulla griglia di H (righe 108-119, colonne 202-218).
LATITUDINI = np.arange(48.0, 45.0, -0.25, dtype=np.float32)
LONGITUDINI = np.arange(10.5, 14.75, 0.25, dtype=np.float32)


def _config() -> Config:
    return Config.load(verifica_p.CONFIG_P, project_root=RADICE)


def _verita(slot: int, inizio: datetime, seme: int = 0) -> verifica_p.Verita:
    generatore = np.random.default_rng(seme)
    forma = (slot, LATITUDINI.size, LONGITUDINI.size)
    tp = generatore.choice([0.0, 5e-5, 2e-4, 3e-3, 1.5e-2], size=forma).astype(np.float32)
    campi = {
        "t2m": (-10.0 + 20.0 * generatore.random(forma)).astype(np.float32),
        "tcc": generatore.random(forma).astype(np.float32),
        "u10": (5.0 * generatore.normal(size=forma)).astype(np.float32),
        "v10": (5.0 * generatore.normal(size=forma)).astype(np.float32),
        "tp": tp,
        "sf": (tp * generatore.random(forma)).astype(np.float32),
    }
    return verifica_p.Verita(pd.date_range(inizio, periods=slot, freq="6h"), campi)


def _campi_perfetti(verita: dict[str, np.ndarray], emissione: datetime) -> dict[str, np.ndarray]:
    """I campi di `campi_delle_dolomiti` di una previsione uguale alla verita' delle 20 scadenze."""
    bagnato = verita["tp"] > SOGLIA_TP
    frazione = np.zeros_like(verita["tp"])
    np.divide(verita["sf"], verita["tp"], out=frazione, where=bagnato)
    frazione = np.clip(frazione, 0.0, 1.0)
    probabilita = bagnato.astype(np.float32)
    neve_mm = 1000.0 * verita["tp"] * frazione
    soglie = {}
    for soglia in SOGLIE_MM:
        valori = np.full(verita["tp"].shape, np.nan, dtype=np.float32)
        for fine in range(3, verita["tp"].shape[0], 4):
            valori[fine] = neve_mm[fine - 3 : fine + 1].sum(axis=0) >= soglia
        soglie[soglia] = valori
    previsione = Forecast(
        init_time=emissione,
        valid_times=tuple(emissione + timedelta(hours=6 * (passo + 1)) for passo in range(20)),
        latitudes=LATITUDINI,
        longitudes=LONGITUDINI,
        t2m_mean=verita["t2m"],
        t2m_std=np.ones_like(verita["t2m"]),
        precip_probability=probabilita,
        precip_amount=1000.0 * verita["tp"] * probabilita,
        snow_probability=probabilita * frazione,
        tcc_percent=100.0 * verita["tcc"],
        u10=verita["u10"],
        v10=verita["v10"],
        snow_threshold_probability=soglie,
    )
    return operativa.campi_delle_dolomiti(previsione, 46.5004, 12.4726, 1.5)


def _previsione(cartella: Path, istante: datetime, modello: str, dolomiti: bool = True) -> None:
    """Una previsione salvata completa (`previsione_completa`), coi campi delle Dolomiti."""
    base = cartella / f"{istante:%Y%m%d%H}_{modello}"
    base.with_suffix(".csv").write_bytes(b"")
    provenienza = {"modello": modello, "emissione_utc": f"{istante:%Y-%m-%dT%H:%MZ}"}
    if dolomiti:
        campi = cartella / f"{base.name}_dolomiti.npz"
        campi.write_bytes(b"")
        provenienza["campi_dolomiti"] = {"file": campi.name}
    base.with_suffix(".json").write_text(json.dumps(provenienza), encoding="utf-8")


def test_emissioni_con_i_campi_di_tutti_i_modelli(tmp_path):
    finale, base40 = verifica_p.MODELLI
    for istante, modello in (
        (datetime(2026, 12, 1), finale),
        (datetime(2026, 12, 1), base40),
        (datetime(2026, 12, 2), finale),
        (datetime(2026, 12, 3), finale),
        (datetime(2026, 12, 3), base40),
        (datetime(2026, 12, 3, 6), finale),
        (datetime(2026, 11, 30), finale),
        (datetime(2026, 12, 1), "altro"),
    ):
        _previsione(tmp_path, istante, modello)

    emissioni, escluse = verifica_p.emissioni_disponibili(
        tmp_path,
        verifica_p.MODELLI,
        date(2026, 12, 1),
        date(2026, 12, 31),
        adesso=datetime(2026, 12, 5, 12),
    )

    assert [emissione.istante for emissione in emissioni] == [
        datetime(2026, 12, 1),
        datetime(2026, 12, 3),
    ]
    assert set(emissioni[0].file) == set(verifica_p.MODELLI)
    assert emissioni[0].file[finale] == tmp_path / f"2026120100_{finale}_dolomiti.npz"
    assert escluse == [
        "2026-12-02: h_6h_5g_base40 mancante",
        "2026-12-04: h_6h_5g_finale mancante, h_6h_5g_base40 mancante",
        "2026-12-05 - 2026-12-31: 27 emissioni non ancora dovute",
    ]


def test_il_calendario_segnala_i_giorni_senza_previsioni(tmp_path):
    for modello in verifica_p.MODELLI:
        _previsione(tmp_path, datetime(2026, 12, 2), modello)
    # 04/12: CSV e JSON di H scritti, il JSON vuoto e i campi delle Dolomiti no (interrotta).
    for estensione in ("csv", "json"):
        (tmp_path / f"2026120400_h_6h_5g_finale.{estensione}").write_bytes(b"")

    emissioni, escluse = verifica_p.emissioni_disponibili(
        tmp_path,
        verifica_p.MODELLI,
        date(2026, 12, 1),
        date(2026, 12, 3),
        adesso=datetime(2026, 12, 10),
    )

    assert [emissione.istante for emissione in emissioni] == [datetime(2026, 12, 2)]
    assert escluse == [
        "2026-12-01: h_6h_5g_finale mancante, h_6h_5g_base40 mancante",
        "2026-12-03: h_6h_5g_finale mancante, h_6h_5g_base40 mancante",
    ]
    # Dovuta 24 h dopo le 00 UTC: il 05/12 alle 10 UTC il 04/12 lo e', il 05 e il 06 no.
    _, escluse = verifica_p.emissioni_disponibili(
        tmp_path,
        verifica_p.MODELLI,
        date(2026, 12, 4),
        date(2026, 12, 6),
        adesso=datetime(2026, 12, 5, 10),
    )
    assert escluse == [
        "2026-12-04: h_6h_5g_finale parziale (previsione incompleta), h_6h_5g_base40 mancante",
        "2026-12-05 - 2026-12-06: 2 emissioni non ancora dovute",
    ]


def test_conta_solo_la_previsione_completa_come_per_il_pianificatore(tmp_path):
    finale, base40 = verifica_p.MODELLI
    for giorno in range(1, 6):
        _previsione(tmp_path, datetime(2026, 12, giorno), base40)
    _previsione(tmp_path, datetime(2026, 12, 1), finale)
    # 02/12: i soli campi delle Dolomiti, senza tabella e JSON (fino al 05/12 contava completa).
    (tmp_path / f"2026120200_{finale}_dolomiti.npz").write_bytes(b"")
    # 03/12: il JSON elenca i campi delle Dolomiti, che mancano.
    _previsione(tmp_path, datetime(2026, 12, 3), finale)
    (tmp_path / f"2026120300_{finale}_dolomiti.npz").unlink()
    # 04/12: completa per il pianificatore, ma come prima del 23/11/2026 senza campi.
    _previsione(tmp_path, datetime(2026, 12, 4), finale, dolomiti=False)
    # 05/12: il JSON e' di un'altra emissione.
    _previsione(tmp_path, datetime(2026, 12, 5), finale)
    provenienza = tmp_path / f"2026120500_{finale}.json"
    testo = provenienza.read_text(encoding="utf-8").replace("2026-12-05", "2026-12-04")
    provenienza.write_text(testo, encoding="utf-8")

    emissioni, escluse = verifica_p.emissioni_disponibili(
        tmp_path,
        verifica_p.MODELLI,
        date(2026, 12, 1),
        date(2026, 12, 5),
        adesso=datetime(2026, 12, 10),
    )

    assert [emissione.istante for emissione in emissioni] == [datetime(2026, 12, 1)]
    assert escluse == [
        "2026-12-02: h_6h_5g_finale parziale (previsione incompleta)",
        "2026-12-03: h_6h_5g_finale parziale (previsione incompleta)",
        "2026-12-04: h_6h_5g_finale parziale (senza campi delle Dolomiti)",
        "2026-12-05: h_6h_5g_finale parziale (previsione incompleta)",
    ]


def _cumulate(passi: int) -> dict[str, np.ndarray]:
    """Campi cumulati di una corsa IFS (step, lat, lon): t2m = numero dello step, tp cumulata
    1e-3 step^2 m, cioe' 1, 3, 5, ... mm negli step 1, 2, 3, ..."""
    passo = np.arange(1, passi + 1, dtype=np.float64)[:, None, None]
    forma = (passi, LATITUDINI.size, LONGITUDINI.size)
    campi = {nome: np.zeros(forma) for nome in verifica_p.CAMPI_STEP}
    campi["t2m"] = np.broadcast_to(passo, forma).copy()
    campi["tp"] = np.broadcast_to(1e-3 * passo**2, forma).copy()
    return campi


def test_la_cache_ifs_da_sempre_le_scadenze_chieste(tmp_path, monkeypatch):
    emissione = datetime(2026, 12, 2)
    archivio, cache = tmp_path / "archivio", tmp_path / "cache"
    corsa = archivio / "20261202" / "00z"
    corsa.mkdir(parents=True)

    def grib(passo: int) -> Path:
        return corsa / f"{emissione:%Y%m%d%H}0000-{6 * passo}h-oper-fc.selected.grib2"

    for passo in range(1, 29):
        grib(passo).write_bytes(b"")
    decodificati = []

    def decodifica(percorso, latitudini, longitudini):
        passo = int(percorso.name.split("-")[1].removesuffix("h")) // 6
        decodificati.append(passo)
        return {nome: valori[passo - 1] for nome, valori in _cumulate(28).items()}

    monkeypatch.setattr(verifica_p, "decodifica_step", decodifica)

    def chiedi(scadenze):
        return verifica_p.campi_ifs(
            emissione, scadenze, LATITUDINI, LONGITUDINI, SOGLIA_TP, archivio, cache
        )

    assert chiedi(20)["t2m"].shape == (20, LATITUDINI.size, LONGITUDINI.size)
    assert len(decodificati) == 20
    # Dalla cache di 20 step i primi 4, con gli accumuli dall'inizio della corsa.
    quattro = chiedi(4)
    assert quattro["t2m"][:, 0, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(quattro["precipitazione_mm"][:, 0, 0], [1.0, 3.0, 5.0, 7.0])
    assert len(decodificati) == 20
    # 28 step: la cache non basta, si ricostruisce dall'archivio e si allunga.
    assert chiedi(28)["t2m"].shape[0] == 28 and len(decodificati) == 48
    assert chiedi(24)["t2m"].shape[0] == 24 and len(decodificati) == 48
    # Un passo che l'archivio non ha: nessuna corsa, la cache resta quella da 28.
    assert chiedi(29) is None
    with np.load(cache / "2026120200_ifs_dolomiti.npz") as salvato:
        assert int(salvato["scadenze"]) == 28
        assert int(salvato["versione"]) == verifica_p.VERSIONE_CACHE_IFS


def test_la_cache_ifs_senza_numero_di_step_si_riusa_quella_incoerente_no(tmp_path):
    emissione, archivio = datetime(2026, 12, 2), tmp_path / "archivio"
    cache = tmp_path / "2026120200_ifs_dolomiti.npz"
    griglia = {"latitudini": LATITUDINI, "longitudini": LONGITUDINI}

    def chiedi(scadenze):
        return verifica_p.campi_ifs(
            emissione, scadenze, LATITUDINI, LONGITUDINI, SOGLIA_TP, archivio, tmp_path
        )

    # Cache di prima del numero di step: gli step sono il primo asse di ogni campo.
    np.savez_compressed(cache, **griglia, **_cumulate(20))
    assert chiedi(4)["t2m"].shape[0] == 4 and chiedi(20)["t2m"].shape[0] == 20
    # Piu' corta della richiesta, un campo corto o un'altra griglia: si ricostruisce, e senza
    # archivio non c'e' corsa.
    assert chiedi(21) is None
    corto = {**_cumulate(20), "tp": _cumulate(19)["tp"]}
    np.savez_compressed(cache, scadenze=20, **griglia, **corto)
    assert chiedi(4) is None
    altra = {**griglia, "latitudini": LATITUDINI + 0.25}
    np.savez_compressed(cache, scadenze=20, **altra, **_cumulate(20))
    assert chiedi(4) is None


def test_la_cache_ifs_ha_la_versione_e_le_vecchie_si_leggono(tmp_path):
    emissione, archivio = datetime(2026, 12, 2), tmp_path / "archivio"
    cache = tmp_path / "2026120200_ifs_dolomiti.npz"
    griglia = {"latitudini": LATITUDINI, "longitudini": LONGITUDINI, "scadenze": 20}

    def chiedi(scadenze):
        return verifica_p.campi_ifs(
            emissione, scadenze, LATITUDINI, LONGITUDINI, SOGLIA_TP, archivio, tmp_path
        )

    # Senza versione (prima del 05/12/2026) si legge come prima, come la versione attuale.
    np.savez_compressed(cache, **griglia, **_cumulate(20))
    assert chiedi(4)["t2m"].shape[0] == 4
    np.savez_compressed(cache, versione=verifica_p.VERSIONE_CACHE_IFS, **griglia, **_cumulate(20))
    assert chiedi(4)["t2m"].shape[0] == 4
    # Una versione che questo codice non conosce si ricostruisce: senza archivio, nessuna corsa.
    futura = verifica_p.VERSIONE_CACHE_IFS + 1
    np.savez_compressed(cache, versione=futura, **griglia, **_cumulate(20))
    assert chiedi(4) is None


def test_la_finestra_della_verita_vuole_tutti_gli_slot_finiti():
    verita = _verita(30, datetime(2026, 11, 30, 6))

    finestra = verita.finestra(datetime(2026, 11, 30, 12), 24)

    assert finestra is not None and finestra["t2m"].shape[0] == 24
    np.testing.assert_array_equal(finestra["t2m"], verita.campi["t2m"][1:25])
    assert verita.finestra(datetime(2026, 11, 30), 4) is None
    assert verita.finestra(datetime(2026, 12, 6), 24) is None
    verita.campi["tp"][10, 3, 4] = np.nan
    assert verita.finestra(datetime(2026, 11, 30, 12), 24) is None


def test_la_verita_si_legge_solo_sulla_griglia_dei_file_di_p(tmp_path):
    istanti = pd.date_range("2026-12-01", periods=3, freq="6h")
    forma = (3, LATITUDINI.size, LONGITUDINI.size)
    grezzi = {"t2m": 273.15, "tcc": 0.5, "u10": 1.0, "v10": -2.0, "tp": 1e-3, "sf": 5e-4}
    percorso = tmp_path / "verifica.zarr"
    xr.Dataset(
        {
            nome: (("valid_time", "latitude", "longitude"), np.full(forma, valore, np.float32))
            for nome, valore in grezzi.items()
        },
        coords={"valid_time": istanti, "latitude": LATITUDINI, "longitude": LONGITUDINI},
    ).to_zarr(percorso, consolidated=True)
    configurazione = SimpleNamespace(zarr_path=percorso)

    verita = verifica_p.leggi_verita(configurazione, LATITUDINI, LONGITUDINI)

    assert list(verita.istanti) == list(istanti)
    np.testing.assert_allclose(verita.campi["t2m"], 0.0, atol=1e-4)
    np.testing.assert_allclose(verita.campi["v10"], -2.0)
    with pytest.raises(SystemExit):
        verifica_p.leggi_verita(configurazione, LATITUDINI[::-1], LONGITUDINI)
    with pytest.raises(SystemExit):
        verifica_p.leggi_verita(configurazione, LATITUDINI, LONGITUDINI[:-1])


def test_i_campi_decodificati_tornano_gli_stessi_errori():
    config = _config()
    layout = OutputLayout.from_targets(config.targets, 20)
    emissione = datetime(2026, 12, 1)
    verita = _verita(20, emissione + timedelta(hours=6), seme=1).campi
    campione = build_targets(target_specs(config), verita, STATS)
    generatore = np.random.default_rng(2)
    forma = verita["t2m"].shape
    campi = {
        "t2m": verita["t2m"] + generatore.normal(size=forma).astype(np.float32),
        "prob_precipitazione": generatore.uniform(0.01, 0.99, forma).astype(np.float32),
        "nuvolosita_pct": (100.0 * generatore.random(forma)).astype(np.float32),
        "u10": verita["u10"] + 1.0,
        "v10": verita["v10"] - 2.0,
    }
    condizionata_mm = generatore.uniform(0.1, 20.0, forma).astype(np.float32)
    frazione = generatore.random(forma).astype(np.float32)
    campi["precipitazione_mm"] = condizionata_mm * campi["prob_precipitazione"]
    campi["prob_neve"] = frazione * campi["prob_precipitazione"]
    for soglia in SOGLIE_MM:
        teste = generatore.random(forma).astype(np.float32)
        teste[:3] = np.nan
        campi[f"p_neve24_ge_{soglia:g}mm"] = teste

    errori = campi_della_finestra(
        verifica_p.previsione_dai_campi(campi, STATS, layout), campione, layout, STATS
    )

    bagnato = verita["tp"] > SOGLIA_TP
    vera = np.zeros_like(verita["tp"])
    np.divide(verita["sf"], verita["tp"], out=vera, where=bagnato)
    np.testing.assert_allclose(errori["t2m_abs"], np.abs(campi["t2m"] - verita["t2m"]), atol=1e-4)
    np.testing.assert_allclose(
        errori["tcc_abs_pp"], np.abs(campi["nuvolosita_pct"] - 100 * verita["tcc"]), atol=1e-3
    )
    np.testing.assert_allclose(
        errori["wind_abs"],
        np.abs(np.hypot(campi["u10"], campi["v10"]) - np.hypot(verita["u10"], verita["v10"])),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        errori["tp_brier"], (campi["prob_precipitazione"] - bagnato) ** 2, atol=1e-5
    )
    np.testing.assert_allclose(
        errori["tp_wet_abs_mm"],
        np.where(bagnato, np.abs(condizionata_mm - 1000 * verita["tp"]), 0.0),
        rtol=1e-4, atol=1e-3,
    )
    np.testing.assert_allclose(
        errori["sf_abs"], np.where(bagnato, np.abs(frazione - np.clip(vera, 0, 1)), 0.0), atol=1e-5
    )
    teste = _probabilita_teste(
        verifica_p.previsione_dai_campi(campi, STATS, layout), layout, 5
    )
    attese = np.stack([campi[f"p_neve24_ge_{s:g}mm"][3::4] for s in SOGLIE_MM])
    np.testing.assert_allclose(teste, attese, atol=1e-5)


def test_una_previsione_perfetta_ha_errori_nulli_e_i_riferimenti_no(tmp_path):
    config = _config()
    layout = OutputLayout.from_targets(config.targets, 20)
    emissione = datetime(2026, 12, 1)
    verita = _verita(30, emissione - timedelta(hours=18), seme=3)
    bersagli = {nome: valori[4:24] for nome, valori in verita.campi.items()}
    campi = _campi_perfetti(bersagli, emissione)
    file = {}
    for modello in verifica_p.MODELLI:
        file[modello] = tmp_path / f"{emissione:%Y%m%d%H}_{modello}_dolomiti.npz"
        np.savez_compressed(file[modello], **campi)
    # Corsa IFS perfetta, gia' decodificata: istantanee e cumulate dall'inizio della corsa.
    cartella_ifs = tmp_path / "ifs"
    cartella_ifs.mkdir()
    np.savez_compressed(
        cartella_ifs / f"{emissione:%Y%m%d%H}_ifs_dolomiti.npz",
        latitudini=campi["latitudini"],
        longitudini=campi["longitudini"],
        **{nome: bersagli[nome] for nome in ("t2m", "tcc", "u10", "v10")},
        **{nome: np.cumsum(bersagli[nome], axis=0) for nome in ("tp", "sf")},
    )
    quota = np.linspace(500.0, 2500.0, LATITUDINI.size * LONGITUDINI.size).reshape(12, 17)
    tutti = gruppi_di_valutazione(quota, np.ones_like(quota), LATITUDINI, LONGITUDINI)
    scelti = [i for i, nome in enumerate(tutti.nomi) if nome.startswith("dolomiti/")]
    gruppi = verifica_p.Gruppi(tuple(tutti.nomi[i] for i in scelti), tutti.maschere[scelti])
    generatore = np.random.default_rng(4)

    def tabella(minimo, massimo, forma=(12, 4, 12, 17)):
        return (minimo + (massimo - minimo) * generatore.random(forma)).astype(np.float32)

    clima = Climatologia(
        t2m=tabella(-10, 10), tcc=tabella(0, 1), vento=tabella(0.5, 9),
        occorrenza=tabella(0.05, 0.6), quantita=tabella(2e-4, 5e-3), frazione=tabella(0, 1),
        neve24=tabella(0, 0.3, (12, 3, 12, 17)), slot=1, giorni=1,
    )

    somme, escluse = verifica_p.calcola_somme(
        [verifica_p.Emissione(emissione, file)], verita, clima, gruppi, config, STATS, layout,
        tmp_path / "step", cartella_ifs,
    )

    assert escluse == [] and somme.emissioni == [emissione]
    assert somme.nomi == ("H", "sicurezza", "IFS", "persistenza", "climatologia")
    totali = somme.somme.sum(axis=(1, 2))[:, 0]
    indice = {nome: posizione for posizione, nome in enumerate(QUANTITA)}
    conteggi = {
        "t2m_abs": "t2m_n", "tcc_abs_pp": "campo_n", "wind_abs": "campo_n",
        "tp_brier": "tp_n", "sf_abs": "sf_n",
    }
    for nome, conteggio in conteggi.items():
        n = totali[0, indice[conteggio]]
        for perfetta in (0, 2):
            assert totali[perfetta, indice[nome]] / n < 1e-3, nome
        assert totali[4, indice[nome]] / n > 1e-2, nome
    assert totali[0, indice["tp_wet_abs_mm"]] / totali[0, indice["tp_wet_n"]] < 1e-2
    # Brier delle teste delle previsioni perfette: zero, quello della climatologia no.
    assert somme.brier[0][..., 0].sum() < 1e-6 < somme.brier[4][..., 0].sum()
    assert somme.brier[2][..., 0].sum() < 1e-6


def test_emissione_senza_verita_completa_si_esclude(tmp_path):
    config = _config()
    layout = OutputLayout.from_targets(config.targets, 20)
    emissione = datetime(2026, 12, 1)
    verita = _verita(20, emissione - timedelta(hours=18))
    clima = Climatologia(*(np.zeros(1) for _ in range(7)), slot=0, giorni=0)
    gruppi = verifica_p.Gruppi(("dolomiti/tutte",), np.ones((1, 12, 17), dtype=bool))

    somme, escluse = verifica_p.calcola_somme(
        [verifica_p.Emissione(emissione, {})], verita, clima, gruppi, config, STATS, layout,
        tmp_path / "step", tmp_path / "ifs",
    )

    assert somme.emissioni == [] and escluse == ["2026-12-01: ERA5 incompleto"]


def test_corsa_ifs_come_previsione_deterministica():
    forma = (8, 2, 3)
    tp6 = np.zeros(forma)
    tp6[0:4, 0, 0] = [0.004, 0.003, 0.002, 0.0015]  # 10,5 mm di neve nelle prime 24 h
    tp6[5, 1, 1] = 5e-5  # sotto la soglia di occorrenza
    sf6 = tp6.copy()
    sf6[0:4, 0, 0] *= 1.2  # sf oltre tp per quantizzazione: frazione limitata a 1
    cumulate = {
        "t2m": np.full(forma, -3.0), "tcc": np.full(forma, 0.4),
        "u10": np.ones(forma), "v10": np.zeros(forma),
        "tp": np.cumsum(tp6, axis=0), "sf": np.cumsum(sf6, axis=0),
    }
    # Cumulata che scende: nessun passo negativo e nessuna pioggia aggiunta.
    cumulate["tp"][6] -= 1e-7

    campi = verifica_p.campi_da_step(cumulate, SOGLIA_TP)

    pioggia = campi["precipitazione_mm"][:, 0, 0]
    np.testing.assert_allclose(pioggia[0:4], [4.0, 3.0, 2.0, 1.5], atol=1e-3)
    # Il totale e' quello della corsa, salvo i passi sotto la soglia di occorrenza (0,0001 mm qui).
    assert pioggia.sum() == pytest.approx(1000.0 * cumulate["tp"][-1, 0, 0], abs=1e-3)
    assert campi["prob_precipitazione"][5, 1, 1] == 0 and campi["precipitazione_mm"][5, 1, 1] == 0
    assert (np.diff(cumulate["tp"], axis=0, prepend=0.0)[6] < 0).any()
    assert campi["precipitazione_mm"][6].min() == 0
    np.testing.assert_allclose(campi["prob_neve"][0:4, 0, 0], 1.0)
    assert np.isnan(campi["p_neve24_ge_1mm"][:3]).all()
    assert campi["p_neve24_ge_10mm"][3, 0, 0] == 1 and campi["p_neve24_ge_20mm"][3, 0, 0] == 0
    assert campi["p_neve24_ge_1mm"][7, 0, 0] == 0
    np.testing.assert_allclose(campi["nuvolosita_pct"], 40.0)


def test_la_cache_ifs_si_scrive_atomica_e_una_troncata_si_rifa(tmp_path, monkeypatch):
    emissione = datetime(2026, 12, 2)
    archivio, cartella = tmp_path / "archivio", tmp_path / "cache"
    corsa = archivio / "20261202" / "00z"
    corsa.mkdir(parents=True)
    for passo in range(1, 5):
        (corsa / f"{emissione:%Y%m%d%H}0000-{6 * passo}h-oper-fc.selected.grib2").write_bytes(b"")
    decodificati = []

    def decodifica(percorso, latitudini, longitudini):
        passo = int(percorso.name.split("-")[1].removesuffix("h")) // 6
        decodificati.append(passo)
        return {nome: valori[passo - 1] for nome, valori in _cumulate(4).items()}

    def chiedi():
        return verifica_p.campi_ifs(
            emissione, 4, LATITUDINI, LONGITUDINI, SOGLIA_TP, archivio, cartella
        )

    def interrotta(percorso, **campi):
        Path(percorso).write_bytes(b"PK\x03\x04 a meta'")
        raise OSError("scrittura interrotta")

    monkeypatch.setattr(verifica_p, "decodifica_step", decodifica)
    cache = cartella / "2026120200_ifs_dolomiti.npz"
    salva = np.savez_compressed
    monkeypatch.setattr(np, "savez_compressed", interrotta)
    with pytest.raises(OSError, match="interrotta"):
        chiedi()
    # Il nome finale non c'e': il giro dopo rifa' la corsa invece di leggere un file a meta'.
    assert not cache.exists()
    monkeypatch.setattr(np, "savez_compressed", salva)
    assert chiedi()["t2m"].shape[0] == 4 and len(decodificati) == 8
    assert [percorso.name for percorso in cartella.iterdir()] == [cache.name]
    # Una cache troncata (scrittura interrotta prima del 05/12/2026) vale come assente.
    dati = cache.read_bytes()
    cache.write_bytes(dati[: len(dati) // 2])
    assert chiedi()["t2m"].shape[0] == 4 and len(decodificati) == 12
    with np.load(cache) as salvato:
        assert int(salvato["scadenze"]) == 4
    cache.write_bytes(b"")
    for passo in corsa.iterdir():
        passo.unlink()
    assert chiedi() is None


def test_variazioni_e_bss_con_l_intervallo_jackknife_condiviso(capsys):
    generatore = np.random.default_rng(9)
    nomi = ("H", "sicurezza", "IFS", "persistenza", "climatologia")
    emissioni = [datetime(2026, 12, 21) + timedelta(days=giorno) for giorno in range(15)]
    gruppi = verifica_p.Gruppi(("dolomiti/tutte", "dolomiti/<700"), np.ones((2, 1, 1), bool))
    somme = generatore.uniform(0.5, 1.5, size=(5, 15, 20, 2, len(QUANTITA)))
    brier = generatore.uniform(0.0, 1.0, size=(5, 15, len(SOGLIE_MM), 5, 2, 18))
    brier[..., 1] = 10.0
    risultato = verifica_p.Somme(nomi, emissioni, somme, brier)
    verifica_p.stampa_per_giorno(risultato, gruppi, SimpleNamespace(giorni_per_blocco=5))
    verifica_p.stampa_neve(risultato, gruppi, SimpleNamespace(giorni_per_blocco=5))
    righe = capsys.readouterr().out.splitlines()
    blocchi = np.arange(15) // 5
    # H contro sicurezza, MAE di t2m al giorno 1.
    per_giorno = somme.reshape(5, 15, 5, 4, 2, len(QUANTITA)).sum(axis=3)
    colonne = [QUANTITA.index("t2m_abs"), QUANTITA.index("t2m_n")]
    basso, alto = intervallo_variazione_relativa(
        per_giorno[0][:, 0, 0, colonne], per_giorno[1][:, 0, 0, colonne], blocchi
    )
    riga = next(r for r in righe if r.split()[:3] == ["dolomiti/tutte", "t2m_mae_c", "g1"])
    assert riga.split(" | ")[0].endswith(f"[{100 * basso:+.1f}, {100 * alto:+.1f}]")
    # BSS di H contro la climatologia a 1 mm, giorni insieme: la variazione del Brier col segno
    # cambiato.
    insieme = brier[..., :2].sum(axis=3)
    basso, alto = intervallo_variazione_relativa(insieme[0][:, 0, 0], insieme[4][:, 0, 0], blocchi)
    riga = next(r for r in righe if r.split()[:3] == ["dolomiti/tutte", "1", "1-5"])
    assert riga.split(" | ")[0].endswith(f"[{-alto:.3f}, {-basso:.3f}]")
    costante = verifica_p._skill_con_intervallo(
        np.array([[1.0, 10.0]] * 10), np.array([[2.0, 10.0]] * 10), np.repeat([0, 1], 5)
    )
    assert costante == "0.500 [0.500, 0.500]"


class _ArgomentiLetti(Exception):
    """Fermata di `main` subito dopo la lettura degli argomenti, che porta in `args[0]`."""


_LEGGI_ARGOMENTI = argparse.ArgumentParser.parse_args


def _argomenti_di_main(monkeypatch, *valori: str) -> argparse.Namespace:
    """Gli argomenti letti dal parser vero di `verifica_p.main`, fermato subito dopo."""

    def leggi_e_ferma(parser, *args, **kwargs):
        raise _ArgomentiLetti(_LEGGI_ARGOMENTI(parser, *args, **kwargs))

    monkeypatch.setattr(sys, "argv", ["verifica_p.py", *valori])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", leggi_e_ferma)
    with pytest.raises(_ArgomentiLetti) as letti:
        verifica_p.main()
    return letti.value.args[0]


def test_la_verifica_di_p_a_blocchi_di_dieci_giorni_di_emissione(monkeypatch, capsys):
    # D44: senza --giorni-per-blocco blocchi di 10 giorni di emissione, detti accanto agli
    # intervalli; un'altra lunghezza solo se chiesta.
    args = _argomenti_di_main(monkeypatch)
    assert args.giorni_per_blocco == 10
    assert verifica_p.GIORNI_PER_BLOCCO == 10
    assert _argomenti_di_main(monkeypatch, "--giorni-per-blocco", "5").giorni_per_blocco == 5
    generatore = np.random.default_rng(12)
    nomi = ("H", "sicurezza", "IFS", "persistenza", "climatologia")
    emissioni = [datetime(2026, 12, 21) + timedelta(days=giorno) for giorno in range(30)]
    gruppi = verifica_p.Gruppi(("dolomiti/tutte", "dolomiti/<700"), np.ones((2, 1, 1), bool))
    somme = generatore.uniform(0.5, 1.5, size=(5, 30, 20, 2, len(QUANTITA)))
    brier = generatore.uniform(0.0, 1.0, size=(5, 30, len(SOGLIE_MM), 5, 2, 18))
    brier[..., 1] = 10.0
    risultato = verifica_p.Somme(nomi, emissioni, somme, brier)
    verifica_p.stampa_per_giorno(risultato, gruppi, args)
    verifica_p.stampa_neve(risultato, gruppi, args)
    uscita = capsys.readouterr().out
    assert uscita.count("[IC 95% jackknife-t, blocchi di 10 giorni di emissione]") == 2
    # Tre blocchi: 21-30/12, 31/12-09/01 e 10-19/01.
    per_giorno = somme.reshape(5, 30, 5, 4, 2, len(QUANTITA)).sum(axis=3)
    colonne = [QUANTITA.index("t2m_abs"), QUANTITA.index("t2m_n")]
    basso, alto = intervallo_variazione_relativa(
        per_giorno[0][:, 0, 0, colonne], per_giorno[1][:, 0, 0, colonne], np.arange(30) // 10
    )
    righe = uscita.splitlines()
    riga = next(r for r in righe if r.split()[:3] == ["dolomiti/tutte", "t2m_mae_c", "g1"])
    assert riga.split(" | ")[0].endswith(f"[{100 * basso:+.1f}, {100 * alto:+.1f}]")
