"""Ingressi da satellite in esercizio: gli stessi canali del dataset, i mancanti, l'orizzonte."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from dwf.config import Config
from dwf.data.dataset import KEY_FEATURES, WeatherWindowDataset, ZarrWindowReader, build_reader
from dwf.data.features import (
    GROUP_NEVE,
    GROUP_NUVOLE,
    GROUP_NUVOLE_DISPONIBILE,
    NEVE_CANALI,
    NUVOLE_VARIABLE,
    InputLayout,
    NormStats,
    build_input_tensor,
)
from dwf.data.finestra_ifs import LettoreFinestra
from dwf.data.neve_operativa import percorso_operativo
from dwf.models.heads import OutputLayout
from dwf.neve24 import somme_24h
from dwf.predict import predict_window
from scripts import previsione_operativa as operativa

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
LATITUDINI = np.array([47.0, 46.75, 46.5, 46.25], dtype=np.float32)
LONGITUDINI = np.array([11.0, 11.25, 11.5, 11.75, 12.0], dtype=np.float32)
GRIGLIA = {"latitude": LATITUDINI, "longitude": LONGITUDINI}
FORMA = (LATITUDINI.size, LONGITUDINI.size)
# Mare, poca terra, coste e terraferma.
TERRA = np.array(
    [
        [0.0, 0.05, 0.3, 0.7, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [0.5, 1.0, 0.2, 1.0, 0.9],
        [1.0, 0.0, 1.0, 0.6, 1.0],
    ],
    dtype=np.float32,
)
PRIMO_SLOT = datetime(2026, 11, 5)
N_SLOT = 80
CLASSI = np.array(["sereno_acqua", "sereno_terra", "nuvola", "senza_dato"])
# In esercizio lo storico delle nuvole finisce prima di questo slot e lo store operativo continua.
PRIMO_OPERATIVO = 45
NUVOLE_MANCANTI = (35, 60)
GIORNI_NEVE = [date(2026, 11, 1) + timedelta(days=passo) for passo in range(21)]
# In esercizio lo storico della neve finisce prima di questo giorno e lo store operativo continua.
PRIMO_GIORNO_OPERATIVO = date(2026, 11, 15)
INIZIO_VIIRS = date(2026, 11, 8)
NON_SCRITTO = date(2026, 11, 12)
SENZA_CELLE = date(2026, 11, 15)
# Finestre che finiscono il 15/11 alle 00 (satelliti tutti dagli storici), il 18/11 alle 06 (a
# cavallo fra storici e operativi) e il 22/11 alle 00 (nuvole tutte dallo store operativo).
INIZI = (20, 33, 48)
SLOT_INGRESSO = 21
STORICO_NUVOLE = "esercizio/msg_clm_griglia.zarr"
STORICO_NEVE = "esercizio/neve_satellite.zarr"


def _istante(slot: int) -> datetime:
    return PRIMO_SLOT + timedelta(hours=6 * slot)


def _store_nuvole(percorso: Path, frazioni: np.ndarray, osservato: np.ndarray, primo: int) -> None:
    """Store con la forma di `msg_clm_griglia.zarr` sugli slot da `primo` in poi."""
    quanti = frazioni.shape[0]
    tempi = np.array([_istante(primo + passo) for passo in range(quanti)], dtype="datetime64[ns]")
    percorso.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
            "osservato": (("slot",), osservato.astype(np.uint8)),
            "eta_minuti": (("slot",), np.zeros(quanti, dtype=np.int16)),
        },
        coords={
            "slot": np.arange(primo, primo + quanti, dtype=np.int32),
            "classe": CLASSI,
            "valid_time": (("slot",), tempi),
            **GRIGLIA,
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)


def _in_centesimi(frazione: np.ndarray) -> np.ndarray:
    """Codifica dello store della neve: centesimi, 255 = assente."""
    valori = np.round(np.clip(np.nan_to_num(frazione), 0.0, 1.0) * 100)
    return np.where(np.isfinite(frazione), valori, 255).astype(np.uint8)


def _store_neve(
    percorso: Path, giorni: list[date], neve: np.ndarray, sereno: np.ndarray, fonte: np.ndarray
) -> None:
    """Store con la forma e la codifica di `neve_satellite.zarr`."""
    percorso.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {
            "neve": (("giorno", "latitude", "longitude"), _in_centesimi(neve)),
            "sereno": (("giorno", "latitude", "longitude"), _in_centesimi(sereno)),
            "fonte": (("giorno",), fonte),
        },
        coords={"giorno": np.array(giorni, dtype="datetime64[ns]"), **GRIGLIA},
        attrs={"fonte": "0 nessuna, 1 MOD10C1, 2 VNP10C1"},
    ).to_zarr(
        percorso,
        consolidated=True,
        zarr_format=2,
        encoding={nome: {"_FillValue": np.uint8(255)} for nome in ("neve", "sereno")},
    )


def _ambiente(cartella: Path) -> tuple[Config, InputLayout]:
    """Config di riferimento a 6 ore con nuvole e neve da satellite, store su un reticolo 4 x 5.

    Gli store delle nuvole e della neve di addestramento coprono tutto; in `esercizio/` lo stesso
    contenuto e' diviso fra storici troncati e store operativi che ne continuano l'asse.
    """
    dati = Config.load(CONFIG_PATH, project_root=cartella).model_dump()
    dati["features"].update(include_nuvole_satellite=True, include_neve_satellite=True)
    dati["time"].update(
        slot_hours=[0, 6, 12, 18], accum_window_hours=6, accum_alignment="precedente"
    )
    config = Config.model_validate(dati)
    layout = InputLayout.from_config(config)
    config.data_root.mkdir(parents=True)
    generatore = np.random.default_rng(3)

    tempi = np.array([_istante(slot) for slot in range(N_SLOT)], dtype="datetime64[ns]")
    asse = {"slot": np.arange(N_SLOT, dtype=np.int32), "valid_time": ("slot", tempi)}
    xr.Dataset(
        {
            nome: (
                ("slot", "latitude", "longitude"),
                np.abs(generatore.normal(0.0, 1e-3, (N_SLOT, *FORMA))).astype(np.float32),
            )
            for nome in layout.dynamic_variables
        },
        coords={**asse, **GRIGLIA},
    ).to_zarr(config.zarr_path, consolidated=True, zarr_format=2)
    xr.Dataset(
        {
            nome: (("latitude", "longitude"), TERRA if nome == "lsm" else np.zeros_like(TERRA))
            for nome in layout.static_variables
        },
        coords=GRIGLIA,
    ).to_zarr(config.static_path, consolidated=True, zarr_format=2)

    pesi = generatore.random((N_SLOT, len(CLASSI), *FORMA))
    pesi[:, :3] = 0.3 + 0.7 * pesi[:, :3]
    pesi[:, 3] *= 0.2
    # Cella quasi tutta senza dato: mai disponibile, come il bordo del disco.
    pesi[:, :, 0, 0] = (0.05, 0.05, 0.1, 0.8)
    frazioni = np.rint(pesi / pesi.sum(axis=1, keepdims=True) * 255.0).astype(np.uint8)
    osservato = np.ones(N_SLOT, dtype=np.uint8)
    osservato[list(NUVOLE_MANCANTI)] = 0
    _store_nuvole(config.nuvole_path, frazioni, osservato, 0)
    tronco = config.data_root / STORICO_NUVOLE
    _store_nuvole(tronco, frazioni[:PRIMO_OPERATIVO], osservato[:PRIMO_OPERATIVO], 0)
    _store_nuvole(
        tronco.with_name(operativa.STORE_NUVOLE_RECENTE),
        frazioni[PRIMO_OPERATIVO:],
        osservato[PRIMO_OPERATIVO:],
        PRIMO_OPERATIVO,
    )

    forma_neve = (len(GIORNI_NEVE), *FORMA)
    sereno = generatore.uniform(0.0, 1.0, forma_neve)
    neve = sereno * generatore.uniform(0.0, 1.0, forma_neve)
    neve[:, 0, 0] = np.nan  # solo mare nel CMG
    fonte = np.array([1 if giorno < INIZIO_VIIRS else 2 for giorno in GIORNI_NEVE], dtype=np.uint8)
    posizione = GIORNI_NEVE.index(NON_SCRITTO)
    neve[posizione] = sereno[posizione] = np.nan
    fonte[posizione] = 0
    neve[GIORNI_NEVE.index(SENZA_CELLE)] = np.nan
    _store_neve(config.neve_path, GIORNI_NEVE, neve, sereno, fonte)
    taglio = GIORNI_NEVE.index(PRIMO_GIORNO_OPERATIVO)
    storico = config.data_root / STORICO_NEVE
    _store_neve(storico, GIORNI_NEVE[:taglio], neve[:taglio], sereno[:taglio], fonte[:taglio])
    _store_neve(
        percorso_operativo(storico),
        GIORNI_NEVE[taglio:],
        neve[taglio:],
        sereno[taglio:],
        fonte[taglio:],
    )
    return config, layout


def _statistiche(layout: InputLayout) -> NormStats:
    nomi = list(layout.normalized_variables)
    return NormStats(
        mean=dict.fromkeys(nomi, 0.0),
        std=dict.fromkeys(nomi, 1.0),
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


class ReteRegistratrice(torch.nn.Module):
    """Uscita nulla della forma giusta; conserva il tensore d'ingresso che riceve."""

    def __init__(self, uscita: OutputLayout, forma: tuple[int, int]) -> None:
        super().__init__()
        self._forma = (1, uscita.total_channels, *forma)
        self.ingresso: np.ndarray | None = None

    def forward(self, ingresso: torch.Tensor) -> torch.Tensor:
        self.ingresso = ingresso[0].numpy().copy()
        return torch.zeros(self._forma)


def _era5(config: Config, layout: InputLayout) -> ZarrWindowReader:
    """Lettore delle analisi senza store satellitari: in esercizio i satelliti arrivano a parte."""
    return ZarrWindowReader(
        config.zarr_path,
        list(layout.dynamic_variables),
        static_path=config.static_path,
        static_variables=layout.static_variables,
    )


def _ingresso_di_predict_window(
    config: Config,
    layout: InputLayout,
    era5: ZarrWindowReader,
    inizio: int,
    nuvole: np.ndarray | None,
    neve: np.ndarray | None,
) -> np.ndarray:
    """Tensore che `predict_window` da' alla rete, con la finestra in memoria come in esercizio."""
    istanti = [era5.valid_time(inizio + passo) for passo in range(SLOT_INGRESSO)]
    campi = dict(era5.read_window(inizio, SLOT_INGRESSO))
    if nuvole is not None:
        campi[NUVOLE_VARIABLE] = nuvole
    lettore = LettoreFinestra(campi, istanti, era5.static, era5.latitudes, era5.longitudes)
    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    rete = ReteRegistratrice(uscita, era5.shape)
    predict_window(
        config, rete, layout, uscita, _statistiche(layout), lettore, 0, neve_satellite=neve
    )
    assert rete.ingresso is not None
    return rete.ingresso


def test_in_esercizio_gli_stessi_ingressi_del_dataset(tmp_path: Path) -> None:
    config, layout = _ambiente(tmp_path)
    # Il blocco satellitare: valori e disponibilita' delle nuvole per slot, poi i due della neve.
    nomi = [
        canale.name
        for canale in layout.channels
        if canale.group in (GROUP_NUVOLE, GROUP_NUVOLE_DISPONIBILE, GROUP_NEVE)
    ]
    lag = list(reversed(range(SLOT_INGRESSO)))
    assert nomi == (
        [f"{NUVOLE_VARIABLE}_t-{passo}" for passo in lag]
        + [f"{NUVOLE_VARIABLE}_disp_t-{passo}" for passo in lag]
        + list(NEVE_CANALI)
    )
    indici = [layout.index_of(nome) for nome in nomi]
    assert indici == list(range(indici[0], indici[0] + len(nomi)))

    dataset = WeatherWindowDataset(
        config,
        layout,
        _statistiche(layout),
        list(INIZI),
        build_reader(config, layout),
        deterministic_crops=True,
    )
    era5 = _era5(config, layout)
    esercizio = config.model_copy(
        update={
            "features": config.features.model_copy(
                update={"nuvole_store": STORICO_NUVOLE, "neve_store": STORICO_NEVE}
            )
        }
    )
    for posizione, inizio in enumerate(INIZI):
        istanti = [era5.valid_time(inizio + passo) for passo in range(SLOT_INGRESSO)]
        nuvole, neve, provenienza = operativa.ingressi_satellite(
            esercizio, layout, istanti, era5.static
        )
        ingresso = _ingresso_di_predict_window(config, layout, era5, inizio, nuvole, neve)
        atteso = dataset[posizione][KEY_FEATURES].numpy()
        np.testing.assert_array_equal(ingresso, atteso, err_msg=f"inizio {inizio}")

        ultimo = inizio + SLOT_INGRESSO - 1
        for slot in NUVOLE_MANCANTI:
            if inizio <= slot <= ultimo:
                assert not ingresso[layout.index_of(f"{NUVOLE_VARIABLE}_t-{ultimo - slot}")].any()
                assert not ingresso[
                    layout.index_of(f"{NUVOLE_VARIABLE}_disp_t-{ultimo - slot}")
                ].any()
        for passo, voce in enumerate(provenienza["nuvole"]):
            slot = inizio + passo
            assert voce["istante_utc"] == f"{_istante(slot):%Y-%m-%dT%H:%MZ}"
            assert voce["osservato"] is (slot not in NUVOLE_MANCANTI)
            if voce["osservato"]:
                store_nuvole = (
                    "msg_clm_griglia.zarr" if slot < PRIMO_OPERATIVO
                    else operativa.STORE_NUVOLE_RECENTE
                )
                assert voce["fonte"] == store_nuvole
                assert 0.0 < voce["frazione_celle_disponibili"] < 1.0
            else:
                assert voce["fonte"] is None and voce["frazione_celle_disponibili"] == 0.0

        giorni = provenienza["neve"]["giorni"]
        assert provenienza["neve"]["ritardo_giorni"] == config.features.neve_ritardo_valutazione
        assert [voce["giorno"] for voce in giorni] == [
            (istanti[-1].date() - timedelta(days=2 + passo)).isoformat()
            for passo in reversed(range(10))
        ]
        storico_neve = Path(STORICO_NEVE)
        for voce in giorni:
            giorno = date.fromisoformat(voce["giorno"])
            assert voce["osservato"] is (giorno not in (NON_SCRITTO, SENZA_CELLE))
            codice = 0 if giorno == NON_SCRITTO else 1 if giorno < INIZIO_VIIRS else 2
            assert voce["fonte"] == codice
            store_neve = (
                storico_neve if giorno < PRIMO_GIORNO_OPERATIVO
                else percorso_operativo(storico_neve)
            )
            assert voce["store"] == store_neve.name
            assert voce["frazione_terra_valida"] == (1.0 if voce["osservato"] else 0.0)
            assert (voce["motivo"] is None) is voce["osservato"]

        mancanti_nuvole = sum(inizio <= slot <= ultimo for slot in NUVOLE_MANCANTI)
        mancanti_neve = sum(not voce["osservato"] for voce in giorni)
        avvisi = operativa.avvisi_satellite(provenienza)
        assert len(avvisi) == 2
        assert f"{mancanti_nuvole}/{SLOT_INGRESSO} slot" in avvisi[0]
        assert f"{mancanti_neve}/10 giorni" in avvisi[1]
        righe = operativa.riepilogo_satellite(provenienza)
        assert righe[0].startswith(
            f"nuvole Meteosat: {SLOT_INGRESSO - mancanti_nuvole}/{SLOT_INGRESSO} slot osservati"
        )
        assert righe[1].startswith(f"neve da satellite: {10 - mancanti_neve}/10 giorni")
        # La provenienza va nel JSON della previsione cosi' com'e'.
        assert json.loads(json.dumps(provenienza)) == provenienza


def test_slot_e_giorni_mancanti_valgono_disponibilita_zero(tmp_path: Path) -> None:
    config, layout = _ambiente(tmp_path)
    era5 = _era5(config, layout)
    # Emissione dopo la fine di tutti gli store, e nessuno store operativo accanto a quelli usati.
    emissione = datetime(2026, 12, 10)
    assert not config.nuvole_path.with_name(operativa.STORE_NUVOLE_RECENTE).exists()
    assert not percorso_operativo(config.neve_path).exists()
    istanti = [emissione - timedelta(hours=6 * passo) for passo in reversed(range(SLOT_INGRESSO))]
    nuvole, neve, provenienza = operativa.ingressi_satellite(config, layout, istanti, era5.static)

    assert nuvole is not None and neve is not None
    assert nuvole.shape == (SLOT_INGRESSO, *FORMA) and np.isnan(nuvole).all()
    assert all(
        not voce["osservato"] and voce["fonte"] is None and voce["frazione_celle_disponibili"] == 0
        for voce in provenienza["nuvole"]
    )
    neve_provenienza = provenienza["neve"]
    assert not any(voce["osservato"] for voce in neve_provenienza["giorni"])
    assert all(
        voce["store"] is None and voce["fonte"] is None for voce in neve_provenienza["giorni"]
    )
    assert neve_provenienza["frazione_terra_con_giorno_utile"] == 0.0

    # La rete vede valore 0 e disponibilita' 0 per le nuvole, neve 0 ed eta' 1: mai dati inventati.
    ingresso = _ingresso_di_predict_window(config, layout, era5, 0, nuvole, neve)
    blocco = [
        layout.index_of(f"{NUVOLE_VARIABLE}{parte}_t-{passo}")
        for parte in ("", "_disp")
        for passo in range(SLOT_INGRESSO)
    ]
    assert not ingresso[blocco].any()
    np.testing.assert_array_equal(ingresso[layout.index_of(NEVE_CANALI[0])], 0.0)
    np.testing.assert_array_equal(ingresso[layout.index_of(NEVE_CANALI[1])], 1.0)

    avvisi = operativa.avvisi_satellite(provenienza)
    assert len(avvisi) == 2
    assert f"{SLOT_INGRESSO}/{SLOT_INGRESSO} slot" in avvisi[0] and "10/10 giorni" in avvisi[1]


def test_modello_senza_satellite_ingressi_invariati(tmp_path: Path) -> None:
    config = Config.load(CONFIG_PATH, project_root=tmp_path)
    layout = InputLayout.from_config(config)
    assert not (layout.include_nuvole_satellite or layout.include_neve_satellite)
    istanti = [
        datetime(2026, 11, 24) + timedelta(days=giorno, hours=ora)
        for giorno in range(7)
        for ora in config.time.slot_hours
    ]
    # Nessuno store su disco: un modello senza satellite non ne apre nessuno.
    assert operativa.ingressi_satellite(config, layout, istanti, {}) == (None, None, {})

    generatore = np.random.default_rng(5)
    campi = {
        nome: generatore.normal(size=(len(istanti), *FORMA)).astype(np.float32)
        for nome in layout.dynamic_variables
    }
    statici = {
        nome: generatore.normal(size=FORMA).astype(np.float32) for nome in layout.static_variables
    }
    lettore = LettoreFinestra(campi, istanti, statici, LATITUDINI, LONGITUDINI)
    stats = _statistiche(layout)
    # La chiamata di `predict_window` prima della neve da satellite.
    atteso = build_input_tensor(
        layout,
        lettore.read_window(0, len(istanti)),
        stats,
        static_fields=statici,
        latitudes=LATITUDINI,
        longitudes=LONGITUDINI,
        reference_time=istanti[-1],
        slot_hours=config.time.slot_hours,
        imerg_masked_slots=0,
    )
    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    con_nuvole = LettoreFinestra(
        {**campi, NUVOLE_VARIABLE: np.ones((len(istanti), *FORMA), dtype=np.float32)},
        istanti, statici, LATITUDINI, LONGITUDINI,
    )
    for lettura, neve in (
        (lettore, None),
        (lettore, np.ones((len(NEVE_CANALI), *FORMA), dtype=np.float32)),
        (con_nuvole, None),
    ):
        rete = ReteRegistratrice(uscita, FORMA)
        predict_window(config, rete, layout, uscita, stats, lettura, 0, neve_satellite=neve)
        np.testing.assert_array_equal(rete.ingresso, atteso)


def test_scadenze_e_giorni_seguono_l_orizzonte_del_modello(tmp_path: Path) -> None:
    emissione = datetime(2026, 12, 1)
    for slot, giorni in ((20, 5), (28, 7), (9, 2)):
        validi = [emissione + timedelta(hours=6 * (passo + 1)) for passo in range(slot)]
        assert operativa.scadenze_ore(emissione, validi) == list(range(6, 6 * slot + 1, 6))
        assert len(operativa.inizi_24h(validi)) == giorni == len(somme_24h(np.ones(slot)))

    # Un modello a 5 giorni (20 slot d'uscita) prevede fino a +120 h, cinque somme a 24 h.
    dati = Config.load(CONFIG_PATH, project_root=tmp_path).model_dump()
    dati["time"].update(
        slot_hours=[0, 6, 12, 18], accum_window_hours=6, accum_alignment="precedente"
    )
    dati["windows"]["output_slots"] = 20
    config = Config.model_validate(dati)
    layout = InputLayout.from_config(config)
    istanti = [emissione - timedelta(hours=6 * passo) for passo in reversed(range(SLOT_INGRESSO))]
    campi = {
        nome: np.zeros((SLOT_INGRESSO, *FORMA), dtype=np.float32)
        for nome in layout.dynamic_variables
    }
    statici = {nome: np.zeros(FORMA, dtype=np.float32) for nome in layout.static_variables}
    lettore = LettoreFinestra(campi, istanti, statici, LATITUDINI, LONGITUDINI)
    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    previsione = predict_window(
        config, ReteRegistratrice(uscita, FORMA), layout, uscita, _statistiche(layout), lettore, 0
    )
    assert previsione.n_lead == 20 and previsione.t2m_mean.shape == (20, *FORMA)
    assert operativa.scadenze_ore(previsione.init_time, previsione.valid_times)[-1] == 120
    assert operativa.inizi_24h(previsione.valid_times) == [
        emissione + timedelta(days=giorno) for giorno in range(5)
    ]
