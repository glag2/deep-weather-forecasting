"""Neve da satellite in esercizio: gli stessi canali del dataset per la stessa finestra."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from dwf.config import Config
from dwf.data.dataset import KEY_FEATURES, DatasetError, WeatherWindowDataset, build_reader
from dwf.data.features import NEVE_CANALI, WIND_SPEED, InputLayout, NormStats
from dwf.data.neve_operativa import (
    NeveOperativaError,
    canali_neve,
    giorni_letti,
    giorni_mancanti,
    giorno_di_riferimento,
    percorso_operativo,
)
from dwf.data.neve_satellite import GIORNI_INDIETRO, SCALA_ETA_GIORNI
from scripts.scarica_neve_satellite import inizializza_store, scrivi_giorno

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
LATITUDINI = np.array([47.0, 46.75, 46.5, 46.25], dtype=np.float32)
LONGITUDINI = np.array([11.0, 11.25, 11.5, 11.75, 12.0], dtype=np.float32)
# Mare, poca terra, coste e terraferma: lavorano tutte le soglie di `ultimo_sereno`.
TERRA = np.array(
    [
        [0.0, 0.05, 0.3, 0.7, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [0.5, 1.0, 0.2, 1.0, 0.9],
        [1.0, 0.0, 1.0, 0.6, 1.0],
    ],
    dtype=np.float32,
)
PRIMO_GIORNO = date(2026, 11, 1)
NON_SCRITTO = date(2026, 11, 12)
SENZA_CELLE = date(2026, 11, 15)
# Una cella di terra tutta serena con neve nota negli ultimi giorni.
CELLA = (1, 1)
NEVE_CELLA = {date(2026, 11, 17): 0.5, date(2026, 11, 18): 0.9, date(2026, 11, 19): 0.1}
# Una cella sempre coperta, tranne un giorno.
CELLA_VECCHIA = (1, 2)
GIORNO_VECCHIO = date(2026, 11, 6)
PRIMO_SLOT = datetime(2026, 11, 5)
N_SLOT = 72
GRIGLIA = {"latitude": LATITUDINI, "longitude": LONGITUDINI}


def _giorni(primo: date, ultimo: date) -> list[date]:
    return [primo + timedelta(days=passo) for passo in range((ultimo - primo).days + 1)]


def _griglia() -> SimpleNamespace:
    return SimpleNamespace(
        region=SimpleNamespace(
            latitudes=LATITUDINI,
            longitudes=LONGITUDINI,
            n_lat=LATITUDINI.size,
            n_lon=LONGITUDINI.size,
        )
    )


def _scrivi_neve(percorso: Path, ultimo: date, primo: date = PRIMO_GIORNO, fonte: int = 2) -> None:
    """Store della neve scritto con le funzioni dello scaricatore, da `primo` a `ultimo`.

    I valori di un giorno non dipendono da `primo`: si estraggono sempre dall'01/11.
    """
    inizializza_store(percorso, _griglia(), _giorni(primo, ultimo))
    generatore = np.random.default_rng(0)
    forma = (LATITUDINI.size, LONGITUDINI.size)
    for giorno in _giorni(PRIMO_GIORNO, ultimo):
        sereno = generatore.uniform(0.0, 1.0, forma).astype(np.float32)
        neve = (sereno * generatore.uniform(0.0, 1.0, forma)).astype(np.float32)
        if giorno < primo or giorno == NON_SCRITTO:
            continue
        sereno[CELLA_VECCHIA] = 1.0 if giorno == GIORNO_VECCHIO else 0.0
        neve[CELLA_VECCHIA] = 0.7 if giorno == GIORNO_VECCHIO else 0.0
        neve[0, 0] = np.nan  # solo mare nel CMG
        if giorno == SENZA_CELLE:
            neve[:] = np.nan
        if giorno in NEVE_CELLA:
            neve[CELLA], sereno[CELLA] = NEVE_CELLA[giorno], 1.0
        scrivi_giorno(percorso, (giorno - primo).days, neve, sereno, fonte)


def _scrivi_era5(config: Config, layout: InputLayout) -> None:
    istanti = np.datetime64(PRIMO_SLOT, "ns") + np.arange(N_SLOT) * np.timedelta64(6, "h")
    generatore = np.random.default_rng(1)
    forma = (N_SLOT, LATITUDINI.size, LONGITUDINI.size)
    variabili = {
        nome: (
            ("slot", "latitude", "longitude"),
            np.abs(generatore.normal(0.0, 1e-3, forma)).astype(np.float32),
        )
        for nome in layout.dynamic_variables
        if nome != WIND_SPEED
    }
    asse = {"slot": np.arange(N_SLOT, dtype=np.int32), "valid_time": ("slot", istanti)}
    xr.Dataset(variabili, coords={**asse, **GRIGLIA}).to_zarr(
        config.zarr_path, consolidated=True, zarr_format=2
    )
    statici = {
        nome: (("latitude", "longitude"), TERRA if nome == "lsm" else np.zeros_like(TERRA))
        for nome in layout.static_variables
    }
    xr.Dataset(statici, coords=GRIGLIA).to_zarr(
        config.static_path, consolidated=True, zarr_format=2
    )


def _ambiente(cartella: Path, ultimo_giorno_neve: date) -> tuple[Config, InputLayout]:
    """Config di riferimento con la neve accesa e slot a 0/6/12/18 UTC, piu' i tre store."""
    dati = Config.load(CONFIG_PATH, project_root=cartella).model_dump()
    dati["features"]["include_neve_satellite"] = True
    dati["time"].update(
        slot_hours=[0, 6, 12, 18], accum_window_hours=6, accum_alignment="precedente"
    )
    config = Config.model_validate(dati)
    layout = InputLayout.from_config(config)
    config.data_root.mkdir(parents=True)
    _scrivi_era5(config, layout)
    _scrivi_neve(config.neve_path, ultimo_giorno_neve)
    return config, layout


def _statistiche_neutre(layout: InputLayout) -> NormStats:
    nomi = list(layout.normalized_variables)
    return NormStats(
        mean=dict.fromkeys(nomi, 0.0),
        std=dict.fromkeys(nomi, 1.0),
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


def _dal_dataset(config: Config, layout: InputLayout, inizi: list[int]) -> list[np.ndarray]:
    """Canali della neve nel tensore d'ingresso di valutazione (ritagli deterministici)."""
    dataset = WeatherWindowDataset(
        config,
        layout,
        _statistiche_neutre(layout),
        inizi,
        build_reader(config, layout),
        deterministic_crops=True,
    )
    indici = [layout.index_of(nome) for nome in NEVE_CANALI]
    return [dataset[posizione][KEY_FEATURES].numpy()[indici] for posizione in range(len(inizi))]


def _emissione(config: Config, inizio: int) -> datetime:
    """Ultimo slot d'ingresso della finestra che parte dallo slot `inizio`."""
    return PRIMO_SLOT + timedelta(hours=6 * (inizio + config.windows.input_slots - 1))


def _in_esercizio(config: Config, emissione: datetime, ritardo: int | None = None) -> np.ndarray:
    ritardo = config.features.neve_ritardo_valutazione if ritardo is None else ritardo
    with xr.open_zarr(config.neve_path, consolidated=True, chunks=None) as neve:
        return canali_neve(neve, TERRA, emissione, ritardo)


def test_gli_stessi_canali_del_dataset(tmp_path: Path) -> None:
    config, layout = _ambiente(tmp_path, date(2026, 11, 20))
    # Emissioni del 10/11 (asse della neve che parte l'01/11), 12/11, 14/11 alle 00 e alle 18
    # (ultimo giorno letto non scritto), 17/11 (senza celle valide), 20/11 alle 00 e alle 12.
    inizi = [0, 8, 16, 19, 28, 40, 42]
    attesi = _dal_dataset(config, layout, inizi)
    for inizio, atteso in zip(inizi, attesi, strict=True):
        canali = _in_esercizio(config, _emissione(config, inizio))
        assert canali.shape == (len(NEVE_CANALI), LATITUDINI.size, LONGITUDINI.size)
        np.testing.assert_array_equal(canali, atteso, err_msg=f"inizio {inizio}")
    # Il 12/11 manca: il 14/11 l'ultimo giorno utile e' di almeno tre giorni prima.
    eta = _in_esercizio(config, datetime(2026, 11, 14))[1]
    assert np.all((eta >= 3 / SCALA_ETA_GIORNI - 1e-6) | (eta == 1.0))


def test_i_giorni_letti_sono_quelli_del_ritardo_e_dei_dieci_prima(tmp_path: Path) -> None:
    config, _ = _ambiente(tmp_path, date(2026, 11, 20))

    def cella(
        emissione: datetime, ritardo: int | None = None, posto: tuple[int, int] = CELLA
    ) -> tuple[float, float]:
        neve, eta = _in_esercizio(config, emissione, ritardo)[:, posto[0], posto[1]]
        return float(neve), float(eta) * SCALA_ETA_GIORNI

    # Ritardo 2 in valutazione: il 19/11 resta fuori anche se e' gia' nello store.
    assert cella(datetime(2026, 11, 20)) == pytest.approx((0.9, 2.0))
    assert cella(datetime(2026, 11, 20), ritardo=1) == pytest.approx((0.1, 1.0))
    # Conta la data UTC dell'ultimo slot, non l'ora: il 19/11 alle 18 si ferma al 17/11.
    assert cella(datetime(2026, 11, 19, 18)) == pytest.approx((0.5, 2.0))
    np.testing.assert_array_equal(
        _in_esercizio(config, datetime(2026, 11, 19, 18)),
        _in_esercizio(config, datetime(2026, 11, 19)),
    )
    # Il giorno piu' vecchio letto e' il primo di `giorni_letti`; quello prima non conta.
    assert giorni_letti(datetime(2026, 11, 17), 2)[0] == GIORNO_VECCHIO
    assert cella(datetime(2026, 11, 17), posto=CELLA_VECCHIA) == pytest.approx((0.7, 11.0))
    assert cella(datetime(2026, 11, 18), posto=CELLA_VECCHIA) == (0.0, SCALA_ETA_GIORNI)


def test_un_asse_corto_vale_come_giorni_non_ancora_pubblicati(tmp_path: Path) -> None:
    config, layout = _ambiente(tmp_path, date(2026, 11, 16))
    emissione = _emissione(config, 40)
    assert emissione == datetime(2026, 11, 20)
    canali = _in_esercizio(config, emissione)
    # Il dataset non legge oltre la fine dell'asse.
    with pytest.raises(DatasetError, match="finisce prima"):
        build_reader(config, layout).neve_composita(emissione.date(), 2)
    # Il lavoro giornaliero allunga l'asse con giorni senza dati: stessi canali.
    inizializza_store(config.neve_path, _griglia(), _giorni(PRIMO_GIORNO, date(2026, 11, 18)))
    np.testing.assert_array_equal(canali, _dal_dataset(config, layout, [40])[0])


def test_giorni_mancanti_col_motivo(tmp_path: Path) -> None:
    config, _ = _ambiente(tmp_path, date(2026, 11, 20))
    dopo_la_fine = dict.fromkeys(
        _giorni(date(2026, 11, 21), date(2026, 11, 23)), "dopo la fine dello store"
    )
    with xr.open_zarr(config.neve_path, consolidated=True, chunks=None) as neve:
        assert giorni_mancanti(neve, datetime(2026, 11, 17), 2) == {
            NON_SCRITTO: "non scritto (fonte 0)",
            SENZA_CELLE: "nessuna cella valida",
        }
        assert giorni_mancanti(neve, datetime(2026, 11, 3, 6), 2) == dict.fromkeys(
            _giorni(date(2026, 10, 23), date(2026, 10, 31)), "prima dell'inizio dello store"
        )
        assert giorni_mancanti(neve, datetime(2026, 11, 25), 2) == {
            SENZA_CELLE: "nessuna cella valida",
            **dopo_la_fine,
        }
        assert giorni_mancanti(neve, datetime(2026, 11, 12), 2) == {}


def test_giorni_letti_dalla_data_utc_dell_emissione() -> None:
    attesi = _giorni(date(2026, 11, 20), date(2026, 11, 29))
    assert giorni_letti(datetime(2026, 12, 1), 2) == attesi
    assert len(giorni_letti(datetime(2026, 12, 1, 18), 1)) == GIORNI_INDIETRO
    # 00:30 a Roma d'inverno sono le 23:30 UTC del giorno prima.
    roma = timezone(timedelta(hours=1))
    assert giorno_di_riferimento(datetime(2026, 12, 1, 0, 30, tzinfo=roma)) == date(2026, 11, 30)
    assert giorno_di_riferimento(datetime(2026, 12, 1, 0, 30)) == date(2026, 12, 1)


def test_lo_store_operativo_continua_lo_storico_senza_differenze(tmp_path: Path) -> None:
    intero = tmp_path / "intero" / "neve_satellite.zarr"
    storico = tmp_path / "diviso" / "neve_satellite.zarr"
    operativo = percorso_operativo(storico)
    assert operativo == storico.with_name("neve_satellite_recente.zarr")
    _scrivi_neve(intero, date(2026, 11, 20))
    # Gli stessi giorni: lo storico fino al 12/11, il resto nello store operativo (VJ110C1).
    _scrivi_neve(storico, date(2026, 11, 12))
    _scrivi_neve(operativo, date(2026, 11, 20), primo=date(2026, 11, 13), fonte=3)
    # Emissioni con giorni letti prima dell'inizio, solo storici, a cavallo e dopo la fine.
    emissioni = [
        (datetime(2026, 11, 10), 2),
        (datetime(2026, 11, 14), 2),
        (datetime(2026, 11, 17), 2),
        (datetime(2026, 11, 17), 1),
        (datetime(2026, 11, 20, 12), 2),
        (datetime(2026, 11, 25), 2),
    ]
    with (
        xr.open_zarr(intero, consolidated=True, chunks=None) as uno,
        xr.open_zarr(storico, consolidated=True, chunks=None) as due,
    ):
        for emissione, ritardo in emissioni:
            np.testing.assert_array_equal(
                canali_neve(due, TERRA, emissione, ritardo),
                canali_neve(uno, TERRA, emissione, ritardo),
                err_msg=f"{emissione} ritardo {ritardo}",
            )
            assert giorni_mancanti(due, emissione, ritardo) == giorni_mancanti(
                uno, emissione, ritardo
            )
        # Il 17/11 si leggono anche 13-15/11 dello store operativo, non dati per mancanti.
        assert giorni_mancanti(due, datetime(2026, 11, 17), 2) == {
            NON_SCRITTO: "non scritto (fonte 0)",
            SENZA_CELLE: "nessuna cella valida",
        }


def test_uno_store_operativo_che_non_continua_lo_storico_e_un_errore(tmp_path: Path) -> None:
    storico = tmp_path / "neve_satellite.zarr"
    _scrivi_neve(storico, date(2026, 11, 12))
    # Manca il 13/11 fra i due assi.
    _scrivi_neve(percorso_operativo(storico), date(2026, 11, 20), primo=date(2026, 11, 14))
    with xr.open_zarr(storico, consolidated=True, chunks=None) as neve:
        with pytest.raises(NeveOperativaError, match="2026-11-13"):
            canali_neve(neve, TERRA, datetime(2026, 11, 20), 2)
        with pytest.raises(NeveOperativaError, match="2026-11-13"):
            giorni_mancanti(neve, datetime(2026, 11, 20), 2)
