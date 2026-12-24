"""Ingressi grezzi con la correzione IFS -> ERA5 accanto e la provenienza (todo A26)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr
from test_dataset import LettoreFinto, differenze_finte, stats_neutre
from test_previsione_operativa_satellite import ReteRegistratrice

from dwf.config import Config
from dwf.data.dataset import KEY_FEATURES, DatasetError, WeatherWindowDataset
from dwf.data.features import (
    GROUP_CORREZIONE_IFS,
    GROUP_PROVENIENZA_IFS,
    GROUP_STATE,
    PROVENIENZA_IFS,
    InputLayout,
    NormStats,
    store_offset_of,
)
from dwf.data.finestra_ifs import LettoreFinestra
from dwf.data.ingressi_ifs import (
    MESI,
    VARIABILE_SCRITTO,
    CorrezioneMensileIfs,
    IngressiIfsError,
    LettoreDifferenzeIfs,
    LettoreIngressiIfs,
    ingressi_ifs_del_modello,
)
from dwf.models.heads import OutputLayout
from dwf.predict import PredictionError, predict_window
from dwf.provenienza import _configurazione_canonica
from scripts import stima_correzione_mensile
from scripts.stima_correzione_mensile import stima

RADICE = Path(__file__).resolve().parents[1]
ORE = (0, 6, 12, 18)
FORMA = (12, 14)


def config_con_correzione(radice: Path) -> Config:
    """La config di default a 6 ore, senza pioggia e neve fra gli ingressi (hanno una
    trasformazione) e con i canali di correzione; non si rivalida."""
    base = Config.load(RADICE / "configs" / "default.yaml", project_root=radice)
    caratteristiche = {"correzione_ifs_canali": True, "exclude_input_variables": ["tp", "sf"]}
    return base.model_copy(
        update={
            "time": base.time.model_copy(update={"slot_hours": list(ORE)}),
            "features": base.features.model_copy(update=caratteristiche),
        }
    )


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return config_con_correzione(tmp_path)


@pytest.fixture
def layout(config: Config) -> InputLayout:
    return InputLayout.from_config(config)


def variabili_di_stato(layout: InputLayout) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(c.source_variable for c in layout.channels if c.group == GROUP_STATE)
    )


def canali(layout: InputLayout, gruppo: str, variabile: str | None = None) -> list[int]:
    return [
        c.index
        for c in layout.channels
        if c.group == gruppo and (variabile is None or c.source_variable == variabile)
    ]


def correzione_finta(percorso: Path, variabili: tuple[str, ...]) -> Path:
    """Scarto IFS - ERA5 = 1 + 100 * variabile + 10 * mese + indice dell'ora: mai nullo."""
    variabile, mese, ora = np.meshgrid(
        np.arange(len(variabili)), np.arange(MESI), np.arange(len(ORE)), indexing="ij"
    )
    valori = (1.0 + 100.0 * variabile + 10.0 * mese + ora)[..., None, None]
    scarto = np.broadcast_to(valori, (len(variabili), MESI, len(ORE), *FORMA))
    np.savez(
        percorso, variabili=np.array(variabili), ore=np.array(ORE), scarto=scarto.astype(np.float32)
    )
    return percorso


def dataset_con_correzione(
    config: Config, layout: InputLayout, tmp_path: Path, stats: NormStats | None = None, **kwargs
) -> WeatherWindowDataset:
    stato = variabili_di_stato(layout)
    correzione = CorrezioneMensileIfs(
        correzione_finta(tmp_path / "correzione.npz", stato), stato, FORMA
    )
    return WeatherWindowDataset(
        config,
        layout,
        stats or stats_neutre(layout),
        list(range(30)),
        LettoreFinto(layout),
        crop_size=None,
        crops_per_window=1,
        seed=0,
        correzione_ifs=correzione,
        **kwargs,
    )


def test_il_layout_ha_quattro_correzioni_per_variabile_di_stato_e_la_provenienza(
    config: Config, layout: InputLayout
) -> None:
    stato = variabili_di_stato(layout)
    correzioni = [c for c in layout.channels if c.group == GROUP_CORREZIONE_IFS]
    assert [(c.source_variable, c.lag) for c in correzioni] == [
        (nome, lag) for nome in stato for lag in range(4)
    ]
    assert all(c.name == f"{c.source_variable}_corr_t-{c.lag}" for c in correzioni)
    assert not any(c.normalized for c in correzioni)
    provenienza = [c for c in layout.channels if c.group == GROUP_PROVENIENZA_IFS]
    assert [(c.name, c.lag) for c in provenienza] == [(PROVENIENZA_IFS, 0)]
    assert layout.include_correzione_ifs
    spenta = config.model_copy(
        update={"features": config.features.model_copy(update={"correzione_ifs_canali": False})}
    )
    senza = InputLayout.from_config(spenta)
    assert not senza.include_correzione_ifs
    assert senza.n_channels == layout.n_channels - 4 * len(stato) - 1


def test_la_correzione_mensile_cambia_segno_ordina_le_ore_e_interpola(tmp_path: Path) -> None:
    percorso = correzione_finta(tmp_path / "c.npz", ("t2m", "u10"))
    correzione = CorrezioneMensileIfs(percorso, ("u10",), FORMA)
    # Il 15/07 (giorno 196) pesa luglio per il 92%: scarto 1 + 100 + ~59,2 + indice dell'ora;
    # lag 0, 1, 2, 3 alle 12, 06, 00 e 18 UTC.
    luglio = correzione.correzione("u10", datetime(2026, 7, 15, 12))
    assert np.allclose(luglio[:, 0, 0], [-162.2, -161.2, -160.2, -163.2], atol=0.1)
    # Fra dicembre (211) e gennaio (101) l'interpolazione passa il capodanno senza gradini.
    capodanno = correzione.correzione("u10", datetime(2026, 1, 1, 0))[0, 0, 0]
    san_silvestro = correzione.correzione("u10", datetime(2025, 12, 31, 0))[0, 0, 0]
    assert -160.0 < capodanno < -150.0
    assert 0.0 < capodanno - san_silvestro < 5.0
    with pytest.raises(IngressiIfsError, match="non copre"):
        CorrezioneMensileIfs(percorso, ("tcc",), FORMA)
    with pytest.raises(IngressiIfsError, match="forma"):
        CorrezioneMensileIfs(percorso, ("u10",), (12, 13))


def test_correzione_e_provenienza_entrano_normalizzate_e_il_resto_non_cambia(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    nomi = list(layout.normalized_variables)
    stats = NormStats(
        mean=dict.fromkeys(nomi, 5.0),
        std={nome: 2.0 if nome == "t2m" else 1.0 for nome in nomi},
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )
    da_ifs = dataset_con_correzione(
        config, layout, tmp_path, stats, deterministic_crops=True, ingressi_ifs=True
    )
    da_era5 = dataset_con_correzione(config, layout, tmp_path, stats, deterministic_crops=True)
    con, senza = da_ifs[3][KEY_FEATURES].numpy(), da_era5[3][KEY_FEATURES].numpy()
    riferimento = da_ifs.reader.valid_time(3 + layout.input_slots - 1)
    for canale in layout.channels:
        if canale.group == GROUP_CORREZIONE_IFS:
            attesa = da_ifs.correzione_ifs.correzione(canale.source_variable, riferimento)
            divisore = 2.0 if canale.source_variable == "t2m" else 1.0
            assert np.allclose(con[canale.index], attesa[canale.lag] / divisore), canale.name
            assert not senza[canale.index].any()
        elif canale.group == GROUP_PROVENIENZA_IFS:
            assert (con[canale.index] == 1.0).all() and not senza[canale.index].any()
        else:
            assert np.array_equal(con[canale.index], senza[canale.index]), canale.name


def con_probabilita(config: Config, probabilita: float) -> Config:
    return config.model_copy(
        update={
            "training": config.training.model_copy(
                update={"differenze_ifs_probabilita": probabilita}
            )
        }
    )


def test_con_probabilita_meta_le_finestre_restano_era5_con_correzione_nulla(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    differenze = differenze_finte(tmp_path / "differenze.zarr")
    era5 = dataset_con_correzione(config, layout, tmp_path)
    aumentato = dataset_con_correzione(
        con_probabilita(config, 0.5), layout, tmp_path, differenze_ifs=differenze
    )
    provenienza = canali(layout, GROUP_PROVENIENZA_IFS)
    stato_t2m = canali(layout, GROUP_STATE, "t2m")
    correzioni_t2m = canali(layout, GROUP_CORREZIONE_IFS, "t2m")
    correzioni_d2m = canali(layout, GROUP_CORREZIONE_IFS, "d2m")
    viste = set()
    for indice in range(len(aumentato)):
        prima, dopo = era5[indice][KEY_FEATURES], aumentato[indice][KEY_FEATURES]
        da_ifs = bool(dopo[provenienza].eq(1.0).all())
        viste.add(da_ifs)
        assert da_ifs == (not torch.equal(prima[stato_t2m], dopo[stato_t2m]))
        assert bool(dopo[correzioni_t2m].ne(0).all()) == da_ifs
        # d2m non ha differenze nello store finto: resta ERA5, quindi niente correzione.
        assert not dopo[correzioni_d2m].any()
        assert not prima[provenienza].any() and not prima[correzioni_t2m].any()
    assert viste == {True, False}


def test_una_variabile_senza_differenze_resta_era5_e_senza_correzione(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    percorso = tmp_path / "differenze.zarr"
    differenze_finte(percorso)
    with xr.open_zarr(percorso) as originale:
        dati = originale.load()
    dati["u10"] = dati["u10"] * np.nan
    con_buchi = tmp_path / "con_buchi.zarr"
    dati.to_zarr(con_buchi, consolidated=True, zarr_format=2)
    lettore = LettoreDifferenzeIfs(con_buchi, lunghezza=21, forma=FORMA, ore=ORE)
    dataset = dataset_con_correzione(config, layout, tmp_path, differenze_ifs=lettore)
    finestra = dataset.reader.read_window(0, 30)
    aumentata, perturbate = dataset._con_differenze_ifs(finestra, 0, 0, 0)
    assert perturbate == ("t2m", "v10")
    assert np.array_equal(aumentata["u10"], finestra["u10"])
    campione = dataset[0][KEY_FEATURES]
    assert not campione[canali(layout, GROUP_CORREZIONE_IFS, "u10")].any()
    assert campione[canali(layout, GROUP_CORREZIONE_IFS, "v10")].ne(0).all()


def test_con_ingressi_ifs_veri_tutte_le_variabili_hanno_la_correzione(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    dataset = dataset_con_correzione(
        config, layout, tmp_path, deterministic_crops=True, ingressi_ifs=True
    )
    campione = dataset[0][KEY_FEATURES]
    assert campione[canali(layout, GROUP_PROVENIENZA_IFS)].eq(1.0).all()
    assert campione[canali(layout, GROUP_CORREZIONE_IFS)].ne(0).all()
    senza = WeatherWindowDataset(
        config,
        layout,
        stats_neutre(layout),
        [0],
        LettoreFinto(layout),
        deterministic_crops=True,
        ingressi_ifs=True,
    )
    with pytest.raises(DatasetError, match="manca la correzione mensile"):
        senza[0]


def test_la_config_vuole_le_differenze_su_tutte_le_variabili_di_stato() -> None:
    config = Config.load(RADICE / "configs" / "h_6h_5g_grezzi.yaml", project_root=RADICE)
    assert config.features.correzione_ifs_canali
    assert config.training.validazione_ingressi_ifs
    dati = config.model_dump()
    dati["training"]["differenze_ifs_variabili"] = ["t2m", "u10", "v10"]
    with pytest.raises(ValueError, match="tutte le variabili di stato"):
        Config.model_validate(dati)
    dati["training"]["differenze_ifs_variabili"] = ["t2m", "tp"]
    with pytest.raises(ValueError, match="non sono ingressi di stato"):
        Config.model_validate(dati)


def test_le_chiavi_nuove_non_cambiano_l_impronta_delle_config_vecchie() -> None:
    config = Config.load(RADICE / "configs" / "h_6h_5g_inca_integrata.yaml", project_root=RADICE)
    canonica = _configurazione_canonica(config)
    for sezione, campo in (
        ("features", "correzione_ifs_canali"),
        ("features", "correzione_ifs_mensile"),
        ("training", "differenze_ifs_variabili"),
        ("training", "differenze_ifs_probabilita"),
        ("training", "validazione_ingressi_ifs"),
    ):
        assert campo not in canonica[sezione], campo


def test_la_stima_mensile_usa_tre_mesi_e_ripiega_sull_anno(tmp_path: Path) -> None:
    tempi = np.arange(
        np.datetime64("2025-01-01T00"), np.datetime64("2026-01-01T00"), np.timedelta64(6, "h")
    ).astype("datetime64[ns]")
    mesi = (tempi.astype("datetime64[M]").astype(int) % 12).astype(np.float32)
    t2m = np.broadcast_to(mesi[:, None, None], (len(tempi), 2, 3)).astype(np.float32)
    # tcc solo da giugno ad agosto: dove i tre mesi non bastano vale la media dell'anno.
    estate = (mesi >= 5) & (mesi <= 7)
    tcc = np.where(estate[:, None, None], 1.0, np.nan) * np.ones((1, 2, 3))
    dimensioni = ("istante", "latitude", "longitude")
    percorso = tmp_path / "differenze.zarr"
    xr.Dataset(
        {
            "t2m": (dimensioni, t2m),
            "tcc": (dimensioni, tcc.astype(np.float32)),
            VARIABILE_SCRITTO: ("istante", np.ones(len(tempi), dtype=np.uint8)),
        },
        coords={"valid_time": ("istante", tempi)},
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    scarto, conteggi, ripiego = stima(percorso, ("t2m", "tcc"), minimo=60)
    # Febbraio: gennaio (0), febbraio (1) e marzo (2) pesati coi giorni; gennaio con dicembre.
    assert np.allclose(scarto[0, 1], (31 * 0 + 28 * 1 + 31 * 2) / 90, atol=1e-5)
    assert np.allclose(scarto[0, 0], (31 * 11 + 31 * 0 + 28 * 1) / 90, atol=1e-5)
    assert not ripiego[0].any() and conteggi[0, 1, 0] == 90
    # Luglio ha giugno-agosto (92 istanti per ora); maggio solo giugno (30 < 60): ripiego.
    assert not ripiego[1, 6].any() and ripiego[1, 4].all() and ripiego[1, 0].all()
    assert np.allclose(scarto[1], 1.0)
    # Senza marzo, estremi compresi: febbraio resta con gennaio (0) e febbraio (1).
    marzo = (date(2025, 3, 1), date(2025, 3, 31))
    scarto, conteggi, _ = stima(percorso, ("t2m",), minimo=30, escluso=marzo)
    assert np.allclose(scarto[0, 1], (31 * 0 + 28 * 1) / 59, atol=1e-5)
    assert conteggi[0, 1, 0] == 59 and conteggi[0, 2, 0] == 28 + 30


def test_la_stima_senza_un_periodo_non_tocca_il_file_dell_addestramento(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    finta = SimpleNamespace(
        training=SimpleNamespace(differenze_ifs_variabili=["t2m"]),
        differenze_ifs_path=tmp_path / "differenze.zarr",
        correzione_ifs_mensile_path=tmp_path / "correzione.npz",
    )
    monkeypatch.setattr(
        stima_correzione_mensile, "Config", SimpleNamespace(load=lambda *_, **__: finta)
    )
    argomenti = ["stima", "--config", "finta.yaml", "--escludi", "2026-04-10", "2026-07-08"]
    for uscita in ([], ["--uscita", str(tmp_path / "correzione.npz")]):
        monkeypatch.setattr("sys.argv", [*argomenti, *uscita])
        with pytest.raises(SystemExit):
            stima_correzione_mensile.main()
        assert "vuole un'altra --uscita" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Valutazione e previsione operativa con gli ingressi dell'addestramento
# --------------------------------------------------------------------------- #

# Analisi IFS = ERA5 del lettore finto + questo scarto; scarto medio A1 da togliere.
SCARTO_IFS = 1000.0
SCARTO_MEDIO = 7.0
INIZI = [2, 9]


class LettoreIfsFinto(LettoreFinto):
    """`LettoreFinto` con gli istanti senza fuso degli store, per allinearlo alle analisi IFS."""

    def valid_time(self, slot_index: int) -> datetime:
        return datetime(2024, 1, 1, 6) + timedelta(hours=6 * int(slot_index))


def senza_canali(config: Config) -> Config:
    """La stessa config per un modello senza la correzione accanto (finale, versione con INCA)."""
    caratteristiche = config.features.model_copy(update={"correzione_ifs_canali": False})
    return config.model_copy(update={"features": caratteristiche})


def dati_ifs(config: Config, base: LettoreFinto, variabili: tuple[str, ...]) -> Path:
    """Store delle analisi IFS (ERA5 di `base` + `SCARTO_IFS`, nelle unita' dello store), scarto
    medio A1 e correzione mensile sotto la radice dei dati; restituisce il file dello scarto."""
    config.data_root.mkdir(parents=True, exist_ok=True)
    slot = 40
    era5 = base.read_window(0, slot)
    xr.Dataset(
        {
            nome: (
                ("slot", "latitude", "longitude"),
                era5[nome] + SCARTO_IFS - store_offset_of(nome),
            )
            for nome in variabili
        },
        coords={
            "slot": np.arange(slot),
            "valid_time": (
                "slot",
                np.array([base.valid_time(passo) for passo in range(slot)], dtype="datetime64[ns]"),
            ),
            "latitude": base.latitudes,
            "longitude": base.longitudes,
        },
    ).to_zarr(config.ifs_store_path, consolidated=True, zarr_format=2)
    scarto = np.full((len(variabili), len(ORE), *FORMA), SCARTO_MEDIO, dtype=np.float32)
    np.savez(
        config.ifs_correction_path,
        variabili=np.array(variabili),
        ore=np.array(ORE),
        scarto=scarto,
    )
    correzione_finta(config.correzione_ifs_mensile_path, variabili)
    return config.ifs_correction_path


def dataset_di_valutazione(
    config: Config, layout: InputLayout, lettore: object, **kwargs
) -> WeatherWindowDataset:
    """Il dataset delle valutazioni (`valuta_per_quota.py`, `valuta_innesto.py`)."""
    return WeatherWindowDataset(
        config,
        layout,
        stats_neutre(layout),
        INIZI,
        lettore,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
        **kwargs,
    )


def test_in_valutazione_analisi_grezze_con_la_correzione_accanto_come_in_validazione(
    config: Config, layout: InputLayout
) -> None:
    stato = variabili_di_stato(layout)
    base = LettoreIfsFinto(layout)
    scarto_medio = dati_ifs(config, base, stato)
    era5 = base.read_window(INIZI[0], 30)

    # Lo scarto medio che gli script passano per i modelli di P non tocca questo modello.
    lettore, mensile = ingressi_ifs_del_modello(config, base, stato, correzione=scarto_medio)
    assert lettore.percorso_correzione is None
    assert mensile is not None and mensile.variabili == stato
    letta = lettore.read_window(INIZI[0], 30)
    for nome in stato:
        np.testing.assert_allclose(letta[nome][:21], era5[nome][:21] + SCARTO_IFS, atol=1e-3)
        np.testing.assert_array_equal(letta[nome][21:], era5[nome][21:])

    campione = dataset_di_valutazione(
        config, layout, lettore, correzione_ifs=mensile, ingressi_ifs=True
    )[0][KEY_FEATURES].numpy()
    # Come la validazione dell'addestramento (`dwf.train`): lettore senza correzione e la mensile.
    validazione = dataset_di_valutazione(
        config,
        layout,
        LettoreIngressiIfs(base, config.ifs_store_path, stato, ingressi=21, correzione=None),
        correzione_ifs=CorrezioneMensileIfs(config.correzione_ifs_mensile_path, stato, FORMA),
        ingressi_ifs=True,
    )
    np.testing.assert_array_equal(campione, validazione[0][KEY_FEATURES].numpy())
    assert (campione[canali(layout, GROUP_PROVENIENZA_IFS)] == 1.0).all()
    riferimento = base.valid_time(INIZI[0] + 20)
    for canale in layout.channels:
        if canale.group == GROUP_CORREZIONE_IFS:
            attesa = mensile.correzione(canale.source_variable, riferimento)[canale.lag]
            np.testing.assert_allclose(campione[canale.index], attesa)
    t2m = layout.index_of("t2m_t-0")
    np.testing.assert_allclose(campione[t2m], era5["t2m"][20] + SCARTO_IFS, atol=1e-3)

    # Il controllo con ERA5: provenienza 0 e correzioni nulle, come meta' dell'addestramento.
    controllo = dataset_di_valutazione(config, layout, base)[0][KEY_FEATURES].numpy()
    assert not controllo[canali(layout, GROUP_PROVENIENZA_IFS)].any()
    assert not controllo[canali(layout, GROUP_CORREZIONE_IFS)].any()


def test_in_valutazione_i_modelli_senza_canali_ricevono_gli_ingressi_di_prima(
    config: Config,
) -> None:
    vecchia = senza_canali(config)
    layout = InputLayout.from_config(vecchia)
    stato = variabili_di_stato(layout)
    base = LettoreIfsFinto(layout)
    scarto_medio = dati_ifs(vecchia, base, stato)

    lettore, mensile = ingressi_ifs_del_modello(vecchia, base, stato, correzione=scarto_medio)
    assert mensile is None and lettore.percorso_correzione == scarto_medio
    era5 = base.read_window(INIZI[0], 21)
    corretta = lettore.read_window(INIZI[0], 21)
    for nome in stato:
        attesa = era5[nome] + SCARTO_IFS - SCARTO_MEDIO
        np.testing.assert_allclose(corretta[nome], attesa, atol=1e-3)
    # Gli argomenti nuovi del dataset non cambiano nulla: lo stesso tensore degli script di prima.
    oggi = LettoreIngressiIfs(
        base, vecchia.ifs_store_path, stato, ingressi=21, correzione=scarto_medio
    )
    prima = dataset_di_valutazione(vecchia, layout, oggi)
    dopo = dataset_di_valutazione(
        vecchia, layout, lettore, correzione_ifs=mensile, ingressi_ifs=True
    )
    for posizione in range(len(INIZI)):
        assert torch.equal(prima[posizione][KEY_FEATURES], dopo[posizione][KEY_FEATURES])


def ingresso_operativo(
    config: Config, layout: InputLayout, base: LettoreFinto, stats: NormStats, **kwargs
) -> np.ndarray:
    """Il tensore che `predict_window` da' alla rete con la finestra in memoria dell'esercizio."""
    istanti = [base.valid_time(INIZI[0] + passo) for passo in range(21)]
    finestra = LettoreFinestra(
        dict(base.read_window(INIZI[0], 21)),
        istanti,
        base.static,
        base.latitudes,
        base.longitudes,
    )
    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    rete = ReteRegistratrice(uscita, FORMA)
    predict_window(config, rete, layout, uscita, stats, finestra, 0, **kwargs)
    assert rete.ingresso is not None
    return rete.ingresso


def test_in_esercizio_gli_ingressi_grezzi_della_validazione_e_del_controllo_era5(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    stato = variabili_di_stato(layout)
    mensile = CorrezioneMensileIfs(
        correzione_finta(tmp_path / "correzione.npz", stato), stato, FORMA
    )
    stats = stats_neutre(layout)
    base = LettoreFinto(layout)
    for argomenti, dataset in (
        (
            {"ingressi_ifs": True, "correzione_ifs": mensile},
            dataset_di_valutazione(config, layout, base, correzione_ifs=mensile, ingressi_ifs=True),
        ),
        ({}, dataset_di_valutazione(config, layout, base)),
    ):
        np.testing.assert_array_equal(
            ingresso_operativo(config, layout, base, stats, **argomenti),
            dataset[0][KEY_FEATURES].numpy(),
        )
    with pytest.raises(PredictionError, match="manca la correzione mensile"):
        ingresso_operativo(config, layout, base, stats, ingressi_ifs=True)


def test_in_esercizio_i_modelli_senza_canali_ricevono_gli_ingressi_di_prima(
    config: Config, tmp_path: Path
) -> None:
    vecchia = senza_canali(config)
    layout = InputLayout.from_config(vecchia)
    stato = variabili_di_stato(layout)
    mensile = CorrezioneMensileIfs(
        correzione_finta(tmp_path / "correzione.npz", stato), stato, FORMA
    )
    stats = stats_neutre(layout)
    base = LettoreFinto(layout)
    prima = ingresso_operativo(vecchia, layout, base, stats)
    for argomenti in ({"ingressi_ifs": True}, {"ingressi_ifs": True, "correzione_ifs": mensile}):
        np.testing.assert_array_equal(
            ingresso_operativo(vecchia, layout, base, stats, **argomenti), prima
        )
