"""Test del dataset e della costruzione dei bersagli.

Il lettore reale legge da Zarr; qui viene sostituito da uno finto in memoria che
espone la stessa interfaccia, cosi' i test girano senza dati scaricati e restano
veloci. Le proprieta' verificate sono quelle che, se sbagliate, non farebbero fallire
nulla: allineamento fra finestra di input e bersagli, maschere che escludono davvero,
e frazione di neve confinata in [0, 1] nonostante il rumore dei GRIB.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from dwf.config import Config
from dwf.data.dataset import (
    KEY_FEATURES,
    KEY_SLOT,
    ChiaveCampione,
    DatasetError,
    WeatherWindowDataset,
    WindowBatchSampler,
    build_targets,
    target_specs,
)
from dwf.data.features import (
    STAZIONE_DESCRITTORI,
    STAZIONE_GEOMETRIA,
    WIND_SPEED,
    InputLayout,
    NormStats,
)
from dwf.train import avanza_campionatore

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config.load(CONFIG_PATH, project_root=tmp_path)


@pytest.fixture
def layout(config: Config) -> InputLayout:
    return InputLayout.from_config(config)


def stats_neutre(layout: InputLayout) -> NormStats:
    nomi = list(layout.normalized_variables)
    return NormStats(
        mean=dict.fromkeys(nomi, 0.0),
        std=dict.fromkeys(nomi, 1.0),
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


class LettoreFinto:
    """Lettore in memoria con la stessa interfaccia di `ZarrWindowReader`."""

    def __init__(
        self,
        layout: InputLayout,
        n_slots: int = 60,
        altezza: int = 12,
        larghezza: int = 14,
    ) -> None:
        self._altezza = altezza
        self._larghezza = larghezza
        self.letture = 0
        self.richieste: list[tuple[int, int]] = []
        generatore = np.random.default_rng(0)
        # Gradiente spaziale nullo nell'origine: i test che leggono [0, 0] restano
        # leggibili, ma ritagli in posizioni diverse contengono valori diversi.
        gradiente = (
            np.arange(altezza, dtype=np.float32).reshape(-1, 1) * 0.01
            + np.arange(larghezza, dtype=np.float32).reshape(1, -1) * 0.001
        )
        self._dati = {}
        for indice, nome in enumerate(layout.dynamic_variables):
            base = np.arange(n_slots, dtype=np.float32).reshape(-1, 1, 1) + indice
            self._dati[nome] = (base + gradiente).astype(np.float32)
        # Precipitazione e neve con struttura realistica: molti zeri, code positive.
        pioggia = generatore.exponential(0.0005, size=(n_slots, altezza, larghezza))
        pioggia[pioggia < 0.0002] = 0.0
        self._dati["tp"] = pioggia.astype(np.float32)
        self._dati["sf"] = (pioggia * generatore.uniform(0.0, 1.05, pioggia.shape)).astype(
            np.float32
        )
        self.static = {
            nome: np.zeros((altezza, larghezza), dtype=np.float32)
            for nome in layout.static_variables
        }

    @property
    def shape(self) -> tuple[int, int]:
        return self._altezza, self._larghezza

    @property
    def latitudes(self) -> np.ndarray:
        return np.linspace(75.0, 10.0, self._altezza).astype(np.float32)

    @property
    def longitudes(self) -> np.ndarray:
        return np.linspace(-40.0, 60.0, self._larghezza).astype(np.float32)

    def valid_time(self, slot_index: int) -> datetime:
        return datetime(2024, 1, 1, 6, tzinfo=UTC) + timedelta(hours=6 * int(slot_index))

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        self.letture += 1
        self.richieste.append((start, length))
        return {nome: valori[start : start + length] for nome, valori in self._dati.items()}


def dataset_finto(config: Config, layout: InputLayout, **kwargs) -> WeatherWindowDataset:
    lettore = LettoreFinto(layout)
    parametri = {"crop_size": None, "crops_per_window": 1, "seed": 0}
    parametri.update(kwargs)
    return WeatherWindowDataset(
        config, layout, stats_neutre(layout), [0, 1, 2], lettore, **parametri
    )


# --------------------------------------------------------------------------- #
# Bersagli
# --------------------------------------------------------------------------- #


def test_i_bersagli_coprono_tutte_le_teste(config: Config, layout: InputLayout) -> None:
    finestra = {
        "t2m": np.zeros((3, 2, 2), dtype=np.float32),
        "tp": np.zeros((3, 2, 2), dtype=np.float32),
        "sf": np.zeros((3, 2, 2), dtype=np.float32),
    }
    bersagli = build_targets(target_specs(config), finestra, stats_neutre(layout))
    assert set(bersagli) == {
        "target_t2m",
        "target_tp_occurrence",
        "target_tp_amount",
        "mask_tp_amount",
        "target_sf_fraction",
        "mask_sf_fraction",
    }


def test_l_occorrenza_segue_la_soglia(config: Config, layout: InputLayout) -> None:
    soglia = next(spec.threshold for spec in target_specs(config) if spec.name == "tp")
    assert soglia is not None
    pioggia = np.array([[[0.0, soglia * 0.5, soglia * 2]]], dtype=np.float32)
    finestra = {
        "t2m": np.zeros_like(pioggia),
        "tp": pioggia,
        "sf": np.zeros_like(pioggia),
    }
    bersagli = build_targets(target_specs(config), finestra, stats_neutre(layout))
    assert bersagli["target_tp_occurrence"].flatten().tolist() == [0.0, 0.0, 1.0]


def test_la_maschera_della_quantita_coincide_con_l_occorrenza(
    config: Config, layout: InputLayout
) -> None:
    """Addestrare la quantita' dove non piove spingerebbe il modello verso lo zero."""
    pioggia = np.array([[[0.0, 0.01]]], dtype=np.float32)
    finestra = {"t2m": np.zeros_like(pioggia), "tp": pioggia, "sf": np.zeros_like(pioggia)}
    bersagli = build_targets(target_specs(config), finestra, stats_neutre(layout))
    assert torch.equal(bersagli["mask_tp_amount"], bersagli["target_tp_occurrence"])


def test_la_frazione_di_neve_resta_in_zero_uno(config: Config, layout: InputLayout) -> None:
    """I GRIB impacchettano `tp` e `sf` su griglie diverse e il rapporto puo' superare 1."""
    pioggia = np.array([[[0.001, 0.001]]], dtype=np.float32)
    neve = np.array([[[0.00104, 0.0005]]], dtype=np.float32)  # il primo eccede tp
    finestra = {"t2m": np.zeros_like(pioggia), "tp": pioggia, "sf": neve}
    bersagli = build_targets(target_specs(config), finestra, stats_neutre(layout))
    frazione = bersagli["target_sf_fraction"]
    assert float(frazione.max()) <= 1.0
    assert float(frazione.min()) >= 0.0
    assert float(frazione.flatten()[0]) == 1.0


def test_la_frazione_e_definita_solo_sopra_la_soglia(config: Config, layout: InputLayout) -> None:
    """Sotto la soglia il rapporto sarebbe dominato dal rumore di quantizzazione."""
    pioggia = np.array([[[1e-8, 0.01]]], dtype=np.float32)
    neve = np.array([[[1e-8, 0.005]]], dtype=np.float32)
    finestra = {"t2m": np.zeros_like(pioggia), "tp": pioggia, "sf": neve}
    bersagli = build_targets(target_specs(config), finestra, stats_neutre(layout))
    assert bersagli["mask_sf_fraction"].flatten().tolist() == [0.0, 1.0]
    # Dove la maschera e' nulla il valore non deve essere NaN o infinito.
    assert torch.isfinite(bersagli["target_sf_fraction"]).all()


def test_una_variabile_target_mancante_e_segnalata(config: Config, layout: InputLayout) -> None:
    with pytest.raises(DatasetError, match="Manca la variabile target"):
        build_targets(target_specs(config), {"t2m": np.zeros((1, 1, 1))}, stats_neutre(layout))


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


def test_il_campione_ha_le_forme_dichiarate(config: Config, layout: InputLayout) -> None:
    dataset = dataset_finto(config, layout)
    campione = dataset[0]
    altezza, larghezza = dataset.reader.shape
    assert campione[KEY_FEATURES].shape == (layout.n_channels, altezza, larghezza)
    assert campione["target_t2m"].shape == (config.windows.output_slots, altezza, larghezza)


def test_il_campione_e_finito(config: Config, layout: InputLayout) -> None:
    campione = dataset_finto(config, layout)[0]
    for nome, valore in campione.items():
        if nome != KEY_SLOT:
            assert torch.isfinite(valore).all(), nome


@pytest.mark.parametrize("slot_rotto", ["ingresso", "uscita"])
def test_un_buco_nello_store_ferma_il_campione_con_slot_e_tensore(
    config: Config, layout: InputLayout, slot_rotto: str
) -> None:
    """Uno store in quota non ancora riempito e' NaN: si ferma al campione, non a fine epoca."""
    dataset = dataset_finto(config, layout)
    slot = 1 if slot_rotto == "ingresso" else 1 + config.windows.input_slots
    dataset.reader._dati["t2m"][slot, 3, 4] = np.nan
    with pytest.raises(DatasetError, match=r"slot 1 .*non finiti") as errore:
        dataset[1]
    atteso = KEY_FEATURES if slot_rotto == "ingresso" else "target_t2m"
    assert atteso in str(errore.value)


def test_statistiche_con_deviazione_nulla_fermano_il_campione(
    config: Config, layout: InputLayout
) -> None:
    stats = stats_neutre(layout)
    stats.std["t2m"] = 0.0
    dataset = WeatherWindowDataset(
        config, layout, stats, [0, 1, 2], LettoreFinto(layout),
        crop_size=None, crops_per_window=1, seed=0,
    )
    with pytest.raises(DatasetError, match="non finiti"):
        dataset[0]


def test_input_e_bersagli_non_si_sovrappongono(config: Config, layout: InputLayout) -> None:
    """Se i bersagli entrassero nell'input il modello leggerebbe la risposta."""
    dataset = dataset_finto(config, layout)
    campione = dataset[0]
    prima = layout.dynamic_variables[0]
    # I dati finti valgono `slot + indice_variabile`, quindi il canale piu' recente
    # deve valere l'ultimo slot di input, non il primo bersaglio.
    recente = float(campione[KEY_FEATURES][layout.index_of(f"{prima}_t-0")][0, 0])
    assert recente == pytest.approx(config.windows.input_slots - 1)


def test_il_ritaglio_riduce_le_dimensioni(config: Config, layout: InputLayout) -> None:
    dataset = dataset_finto(config, layout, crop_size=8)
    campione = dataset[0]
    assert campione[KEY_FEATURES].shape[-2:] == (8, 8)
    assert campione["target_t2m"].shape[-2:] == (8, 8)


def test_un_ritaglio_piu_grande_del_dominio_e_rifiutato(
    config: Config, layout: InputLayout
) -> None:
    with pytest.raises(DatasetError, match="eccede il dominio"):
        dataset_finto(config, layout, crop_size=64)


def test_senza_finestre_ammesse_il_dataset_non_si_costruisce(
    config: Config, layout: InputLayout
) -> None:
    with pytest.raises(DatasetError, match="Nessuna finestra ammessa"):
        WeatherWindowDataset(config, layout, stats_neutre(layout), [], LettoreFinto(layout))


def test_piu_ritagli_chiedono_la_stessa_finestra(config: Config, layout: InputLayout) -> None:
    """E' cio' che rende efficace la cache del lettore, e quindi ammortizza la
    lettura, che la misura indica come costo dominante."""
    dataset = dataset_finto(config, layout, crop_size=8, crops_per_window=4)
    for indice in range(4):
        dataset[indice]
    assert len(set(dataset.reader.richieste)) == 1


def test_finestre_diverse_chiedono_letture_diverse(config: Config, layout: InputLayout) -> None:
    dataset = dataset_finto(config, layout, crop_size=8, crops_per_window=2)
    dataset[0]
    dataset[2]
    assert len(set(dataset.reader.richieste)) == 2


def test_i_ritagli_della_stessa_finestra_sono_in_posizioni_diverse(
    config: Config, layout: InputLayout
) -> None:
    """Ritagli identici renderebbero il batch quattro copie dello stesso campione."""
    dataset = dataset_finto(config, layout, crop_size=8, crops_per_window=4)
    primi = [float(dataset[indice][KEY_FEATURES][0].mean()) for indice in range(4)]
    assert len(set(primi)) > 1


def test_la_lunghezza_tiene_conto_dei_ritagli(config: Config, layout: InputLayout) -> None:
    dataset = dataset_finto(config, layout, crop_size=8, crops_per_window=3)
    assert len(dataset) == 3 * 3


def test_un_indice_fuori_intervallo_solleva(config: Config, layout: InputLayout) -> None:
    dataset = dataset_finto(config, layout)
    with pytest.raises(IndexError):
        dataset[len(dataset) + 5]


# --------------------------------------------------------------------------- #
# Campionatore
# --------------------------------------------------------------------------- #


def test_ogni_batch_resta_dentro_una_finestra() -> None:
    campionatore = WindowBatchSampler(n_windows=5, crops_per_window=4, batch_size=4)
    for lotto in campionatore:
        finestre = {indice // 4 for indice in lotto}
        assert len(finestre) == 1


def test_il_campionatore_copre_tutte_le_finestre() -> None:
    campionatore = WindowBatchSampler(n_windows=5, crops_per_window=2, batch_size=2)
    visti = {indice // 2 for lotto in campionatore for indice in lotto}
    assert visti == set(range(5))


def test_il_limite_di_batch_e_rispettato() -> None:
    campionatore = WindowBatchSampler(
        n_windows=100, crops_per_window=4, batch_size=4, max_batches=7
    )
    assert len(list(campionatore)) == 7
    assert len(campionatore) == 7


def test_una_ripresa_continua_la_sequenza_delle_finestre() -> None:
    def nuovo() -> WindowBatchSampler:
        return WindowBatchSampler(
            n_windows=100, crops_per_window=1, batch_size=1, max_batches=5, seed=3
        )

    continua = nuovo()
    epoche = [list(continua) for _ in range(4)]
    ripresa = nuovo()

    avanza_campionatore(ripresa, 3)

    assert list(ripresa) == epoche[3]
    assert epoche[3] != epoche[0]


def test_senza_mescolamento_l_ordine_e_deterministico() -> None:
    primo = list(WindowBatchSampler(n_windows=4, crops_per_window=2, batch_size=2, shuffle=False))
    secondo = list(WindowBatchSampler(n_windows=4, crops_per_window=2, batch_size=2, shuffle=False))
    assert primo == secondo


def test_semi_diversi_danno_ordini_diversi() -> None:
    primo = list(WindowBatchSampler(n_windows=30, crops_per_window=1, batch_size=1, seed=1))
    secondo = list(WindowBatchSampler(n_windows=30, crops_per_window=1, batch_size=1, seed=2))
    assert primo != secondo


def test_le_chiavi_portano_epoca_ed_estrazione_anche_in_ripresa() -> None:
    """Con `chiavi` ogni indice esce con l'epoca contata dai giri, quelli di
    `avanza_campionatore` compresi: una ripresa ritrova le chiavi della corsa continua, nello
    stesso ordine del campionatore senza chiavi."""

    def nuovo(**argomenti) -> WindowBatchSampler:
        return WindowBatchSampler(
            n_windows=10, crops_per_window=2, batch_size=2, max_batches=4, seed=3, **argomenti
        )

    continuo = nuovo(chiavi=True)
    epoche = [list(continuo) for _ in range(3)]
    semplice = nuovo()
    for epoca, lotti in enumerate(epoche):
        assert all(
            chiave == ChiaveCampione(chiave.indice, epoca, 0) for lotto in lotti for chiave in lotto
        )
        assert [[chiave.indice for chiave in lotto] for lotto in lotti] == list(semplice)
    ripresa = nuovo(chiavi=True)
    avanza_campionatore(ripresa, 2)
    assert list(ripresa) == epoche[2]


# --------------------------------------------------------------------------- #
# Inizi di campione contro slot realmente presenti
# --------------------------------------------------------------------------- #


def _scrivi_catalogo(config: Config, utilizzabili: list[bool]) -> None:
    """Catalogo minimo con la sola colonna che conta per l'ammissibilita'."""
    import polars as pl

    from dwf.tables import FOLDS, SLOTS, cast_to_schema, write_table

    n = len(utilizzabili)
    istante = datetime(2024, 1, 1, tzinfo=UTC)
    slots = pl.DataFrame(
        {
            "slot_index": list(range(n)),
            "valid_time": [istante + timedelta(hours=6 * i) for i in range(n)],
            "year": [2024] * n,
            "month": [1] * n,
            "day": [1] * n,
            "hour": [6] * n,
            "slot_of_day": [0] * n,
            "day_of_year": [1] * n,
            "source_month": ["2024-01"] * n,
            "split": ["train"] * n,
            "usable": utilizzabili,
        }
    )
    write_table(cast_to_schema(slots, SLOTS), SLOTS, config.tables_dir)

    folds = pl.DataFrame(
        {
            "fold": [0] * n,
            "split": ["train"] * n,
            "slot_index": list(range(n)),
            "is_sample_start": [True] * n,
        }
    )
    write_table(cast_to_schema(folds, FOLDS), FOLDS, config.tables_dir)


def test_gli_inizi_escludono_le_finestre_che_toccano_slot_mancanti(config: Config) -> None:
    """Il difetto reale: `folds.parquet` congela la finestra di quando e' stato scritto.

    Allungando la finestra dopo l'ingestione, gli inizi marcati validi restano validi
    nel file ma le loro finestre sporgono su slot mai scaricati. Non arriva alcun
    errore: arrivano NaN, che attraversano normalizzazione e perdita e si manifestano
    molto piu' tardi come un checkpoint mancante.
    """
    from dwf.data.dataset import sample_starts

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    # Venti slot presenti, poi il vuoto: e' la forma reale dello store, che copre due
    # intervalli di mesi non adiacenti.
    _scrivi_catalogo(config, [True] * 20 + [False] * 10)

    corta = config.model_copy(
        update={"windows": config.windows.model_copy(update={"input_slots": 3, "output_slots": 2})}
    )
    lunga = config.model_copy(
        update={"windows": config.windows.model_copy(update={"input_slots": 12, "output_slots": 2})}
    )

    inizi_corti = sample_starts(corta, 0, "train")
    inizi_lunghi = sample_starts(lunga, 0, "train")

    # Con finestra 5 l'ultimo inizio ammesso e' 15, perche' 15+5 = 20.
    assert max(inizi_corti) == 15
    # Con finestra 14 l'ultimo e' 6. Se il filtro non ci fosse, resterebbe 15 anche qui.
    assert max(inizi_lunghi) == 6
    assert 15 not in inizi_lunghi


def test_nessun_inizio_ammesso_se_la_finestra_supera_i_dati(config: Config) -> None:
    from dwf.data.dataset import sample_starts

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_catalogo(config, [True] * 8)
    enorme = config.model_copy(
        update={"windows": config.windows.model_copy(update={"input_slots": 40, "output_slots": 9})}
    )
    assert sample_starts(enorme, 0, "train") == []


def test_il_lettore_sopravvive_alla_serializzazione(config: Config) -> None:
    """Difetto reale: con `num_workers > 0` su Windows nessun processo partiva.

    I figli nascono per `spawn` e ricevono il dataset per pickle, ma il lettore conteneva
    uno store aperto e un lock, e la serializzazione moriva con "cannot pickle
    '_thread.lock' object". Il messaggio non menzionava ne' il lettore ne' i dati, quindi
    sembrava un difetto di PyTorch. Dopo il giro completo il lettore deve leggere gli
    stessi valori di prima.
    """
    import pickle

    import xarray as xr

    from dwf.data.dataset import ZarrWindowReader

    n_slot, altezza, larghezza = 6, 4, 5
    istanti = [datetime(2024, 1, 1, 6, tzinfo=UTC) + timedelta(hours=6 * i) for i in range(n_slot)]
    store = xr.Dataset(
        {
            "t2m": (
                ("slot", "latitude", "longitude"),
                np.arange(n_slot * altezza * larghezza, dtype=np.float32).reshape(
                    n_slot, altezza, larghezza
                )
                + 250.0,
            )
        },
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "latitude": np.linspace(50.0, 47.0, altezza).astype(np.float32),
            "longitude": np.linspace(5.0, 9.0, larghezza).astype(np.float32),
            "valid_time": (
                "slot",
                np.array(
                    [istante.replace(tzinfo=None) for istante in istanti], dtype="datetime64[ns]"
                ),
            ),
        },
    )
    percorso = config.zarr_path
    percorso.parent.mkdir(parents=True, exist_ok=True)
    store.to_zarr(percorso, mode="w", consolidated=True, zarr_format=2)

    lettore = ZarrWindowReader(percorso, ["t2m"])
    prima = lettore.read_window(0, 3)

    rinato = pickle.loads(pickle.dumps(lettore))
    dopo = rinato.read_window(0, 3)

    assert set(dopo) == set(prima)
    for nome, valori in prima.items():
        assert np.array_equal(dopo[nome], valori), nome
    assert rinato.shape == lettore.shape
    assert rinato.valid_time(0) == lettore.valid_time(0)


def test_il_lettore_legge_nuvole_e_neve_da_satellite(tmp_path: Path) -> None:
    """Store finti con la forma di quelli veri: nuvole per slot, neve per giorno in centesimi."""
    import pickle

    import xarray as xr

    from dwf.data.dataset import ZarrWindowReader

    n_slot, altezza, larghezza = 8, 3, 4
    tempi = np.array("2024-01-01T00", dtype="datetime64[ns]") + np.arange(n_slot) * np.timedelta64(
        6, "h"
    )
    griglia = {
        "latitude": np.linspace(50.0, 49.5, altezza).astype(np.float32),
        "longitude": np.linspace(5.0, 5.75, larghezza).astype(np.float32),
    }
    xr.Dataset(
        {
            "t2m": (
                ("slot", "latitude", "longitude"),
                np.full((n_slot, altezza, larghezza), 270.0, dtype=np.float32),
            )
        },
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "valid_time": ("slot", tempi),
            **griglia,
        },
    ).to_zarr(tmp_path / "era5.zarr", consolidated=True, zarr_format=2)
    xr.Dataset(
        {"lsm": (("latitude", "longitude"), np.ones((altezza, larghezza), dtype=np.float32))},
        coords=griglia,
    ).to_zarr(tmp_path / "statico.zarr", consolidated=True, zarr_format=2)

    frazioni = np.zeros((n_slot, 4, altezza, larghezza), dtype=np.uint8)
    frazioni[:, 1], frazioni[:, 2] = 153, 102  # 60% sereno su terra, 40% nuvola
    frazioni[:, :, 0, 0] = (0, 0, 55, 200)  # cella quasi tutta fuori disco: ignota
    osservato = np.ones(n_slot, dtype=np.uint8)
    osservato[2] = 0
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
            "osservato": (("slot",), osservato),
        },
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "valid_time": ("slot", tempi),
            "classe": np.array(
                ["sereno_acqua", "sereno_terra", "nuvola", "senza_dato"], dtype=object
            ),
            **griglia,
        },
    ).to_zarr(tmp_path / "nuvole.zarr", consolidated=True, zarr_format=2)

    giorni = np.array("2023-12-25", dtype="datetime64[ns]") + np.arange(10) * np.timedelta64(1, "D")
    neve = np.full((10, altezza, larghezza), 255, dtype=np.uint8)
    sereno = np.full((10, altezza, larghezza), 255, dtype=np.uint8)
    neve[4], sereno[4] = 60, 80  # 29/12 sereno
    neve[5], sereno[5] = 5, 20  # 30/12 nuvoloso
    xr.Dataset(
        {
            "neve": (("giorno", "latitude", "longitude"), neve),
            "sereno": (("giorno", "latitude", "longitude"), sereno),
        },
        coords={"giorno": giorni, **griglia},
    ).to_zarr(
        tmp_path / "neve.zarr",
        consolidated=True,
        zarr_format=2,
        encoding={"neve": {"_FillValue": 255}, "sereno": {"_FillValue": 255}},
    )

    lettore = ZarrWindowReader(
        tmp_path / "era5.zarr",
        ["t2m"],
        static_path=tmp_path / "statico.zarr",
        static_variables=["lsm"],
        nuvole_path=tmp_path / "nuvole.zarr",
        neve_path=tmp_path / "neve.zarr",
    )
    nuvole = pickle.loads(pickle.dumps(lettore)).read_window(0, 4)["nuvole_sat"]
    assert nuvole.shape == (4, altezza, larghezza)
    assert np.isnan(nuvole[2]).all() and np.isnan(nuvole[:, 0, 0]).all()
    assert nuvole[0, 1, 1] == pytest.approx(0.4, abs=0.01)

    # Riferimento 01/01, ritardo 2: utile fino al 30/12 (nuvoloso), quindi il 29/12.
    canali = lettore.neve_composita(datetime(2024, 1, 1).date(), 2)
    assert canali.shape == (2, altezza, larghezza)
    assert canali[0, 1, 1] == pytest.approx(0.75)
    assert canali[1, 1, 1] == pytest.approx(3 / 12)


def test_lettore_con_le_stazioni(tmp_path: Path) -> None:
    import pickle

    import pandas as pd
    import xarray as xr

    from dwf.data.dataset import DatasetError, ZarrWindowReader
    from dwf.data.features import STAZIONI_T2M, STAZIONI_TP
    from dwf.data.stazioni_ingresso import assegna_celle, scrivi_store
    from dwf.osservazioni import Stazione

    n_slot, altezza, larghezza = 8, 3, 4
    passo = np.timedelta64(6, "h")
    tempi = np.array("2024-01-01T00", dtype="datetime64[ns]") + np.arange(n_slot) * passo
    latitudini = np.linspace(50.0, 49.5, altezza).astype(np.float32)
    longitudini = np.linspace(5.0, 5.75, larghezza).astype(np.float32)
    temperatura_era5 = np.full((n_slot, altezza, larghezza), 270.0, dtype=np.float32)
    xr.Dataset(
        {"t2m": (("slot", "latitude", "longitude"), temperatura_era5)},
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "valid_time": ("slot", tempi),
            "latitude": latitudini,
            "longitude": longitudini,
        },
    ).to_zarr(tmp_path / "era5.zarr", consolidated=True, zarr_format=2)
    celle = assegna_celle(
        [Stazione("rete", "1", "uno", 49.75, 5.25, 500.0)],
        latitudini,
        longitudini,
        np.zeros((altezza, larghezza)),
    )
    istanti = list(pd.DatetimeIndex(tempi).to_pydatetime())
    valori = {"t2m": np.arange(n_slot, dtype=np.float32)[:, None], "tp6": np.full((n_slot, 1), 4.0)}
    valori["t2m"][3] = np.nan
    scrivi_store(tmp_path / "stazioni.zarr", istanti, valori, celle, primo_slot=0)

    lettore = ZarrWindowReader(
        tmp_path / "era5.zarr", ["t2m"], stazioni_path=tmp_path / "stazioni.zarr"
    )
    finestra = pickle.loads(pickle.dumps(lettore)).read_window(2, 4)
    temperatura, pioggia = finestra[STAZIONI_T2M], finestra[STAZIONI_TP]
    assert temperatura.shape == pioggia.shape == (4, altezza, larghezza)
    assert temperatura[0, 1, 1] == 2.0 and np.isnan(temperatura[1, 1, 1])
    assert pioggia[0, 1, 1] == pytest.approx(4e-3)
    assert int(np.isfinite(temperatura[0]).sum()) == 1
    with pytest.raises(DatasetError, match="stazioni finisce"):
        lettore.read_window(6, 4)

    spostati = {nome: serie[1:] for nome, serie in valori.items()}
    scrivi_store(tmp_path / "spostato.zarr", istanti[1:], spostati, celle, primo_slot=1)
    with pytest.raises(DatasetError, match="non e' allineato"):
        ZarrWindowReader(tmp_path / "era5.zarr", ["t2m"], stazioni_path=tmp_path / "spostato.zarr")


CELLE_STAZIONI = [(2, 3), (5, 7), (9, 1), (11, 13)]


def _con_stazioni(config: Config, spente: float) -> tuple[Config, InputLayout]:
    dati = config.model_dump()
    dati["features"]["include_stazioni"] = True
    dati["features"]["stazioni_spente_addestramento"] = spente
    acceso = Config.model_validate(dati)
    return acceso, InputLayout.from_config(acceso)


def _dataset_con_stazioni(config: Config, layout: InputLayout, **kwargs) -> WeatherWindowDataset:
    from dwf.data.features import STAZIONI_T2M, STAZIONI_TP

    lettore = LettoreFinto(layout)
    for nome in (STAZIONI_T2M, STAZIONI_TP):
        campo = np.full((60, 12, 14), np.nan, dtype=np.float32)
        for riga, colonna in CELLE_STAZIONI:
            campo[:, riga, colonna] = 0.001
        lettore._dati[nome] = campo
    parametri = {"crop_size": None, "crops_per_window": 1, "seed": 0}
    parametri.update(kwargs)
    # Come `dataset_finto`: niente inizi con l'ultimo slot d'ingresso alle 00, ora non configurata.
    inizi = [inizio for inizio in range(28) if inizio % 4 != 3]
    return WeatherWindowDataset(config, layout, stats_neutre(layout), inizi, lettore, **parametri)


def test_le_stazioni_si_spengono_a_caso_per_cella_solo_in_addestramento(config: Config) -> None:
    """Spente su tutti gli slot e per entrambe le variabili, solo nelle celle con stazioni e
    solo nei canali delle stazioni; validazione, cache del lettore e IMERG/neve intatti."""
    from dwf.data.features import GROUP_STAZIONI, GROUP_STAZIONI_DISPONIBILE

    acceso, layout = _con_stazioni(config, 1.0)
    _, layout_spento = _con_stazioni(config, 0.0)
    assert layout.describe() == layout_spento.describe()
    canali_stazioni = {
        canale.index
        for canale in layout.channels
        if canale.group in (GROUP_STAZIONI, GROUP_STAZIONI_DISPONIBILE)
    }
    disponibili = sorted(
        canale.index for canale in layout.channels if canale.group == GROUP_STAZIONI_DISPONIBILE
    )
    senza = _dataset_con_stazioni(_con_stazioni(config, 0.0)[0], layout)
    con = _dataset_con_stazioni(acceso, layout)
    letti = {nome: valori.copy() for nome, valori in con.reader._dati.items()}

    spente_viste = set()
    for indice in range(len(con)):
        prima, dopo = senza[indice][KEY_FEATURES], con[indice][KEY_FEATURES]
        diverse = torch.nonzero(prima != dopo)
        assert {int(canale) for canale in diverse[:, 0]} <= canali_stazioni
        assert {(int(riga), int(colonna)) for riga, colonna in diverse[:, 1:]} <= set(
            CELLE_STAZIONI
        )
        for riga, colonna in CELLE_STAZIONI:
            disponibilita = dopo[disponibili, riga, colonna]
            # Una cella e' accesa o spenta per tutta la finestra e per entrambe le variabili.
            assert disponibilita.min() == disponibilita.max()
            if disponibilita.max() == 0:
                spente_viste.add((indice, riga, colonna))
    accese_viste = len(con) * len(CELLE_STAZIONI) - len(spente_viste)
    assert spente_viste and accese_viste > 0
    assert all(
        np.array_equal(con.reader._dati[nome], valori, equal_nan=True)
        for nome, valori in letti.items()
    )

    validazione = _dataset_con_stazioni(acceso, layout, deterministic_crops=True)
    riferimento = _dataset_con_stazioni(
        _con_stazioni(config, 0.0)[0], layout, deterministic_crops=True
    )
    for indice in range(len(validazione)):
        assert torch.equal(validazione[indice][KEY_FEATURES], riferimento[indice][KEY_FEATURES])


def test_gli_aumenti_seguono_la_chiave_non_l_operaio_ne_la_ripresa(config: Config) -> None:
    """Stazioni spente e ritagli dalla chiave del campionatore: uguali comunque i campioni si
    dividano fra operai (copie del dataset, ognuna col suo ordine) e dopo una ripresa (dataset
    nuovo), diversi fra un'epoca e l'altra."""
    import pickle

    acceso, layout = _con_stazioni(config, 1.0)

    def dataset() -> WeatherWindowDataset:
        return _dataset_con_stazioni(acceso, layout, crop_size=8, crops_per_window=2)

    campionatore = WindowBatchSampler(
        n_windows=len(dataset().starts), crops_per_window=2, batch_size=2, seed=1, chiavi=True
    )
    epoche = [[chiave for lotto in campionatore for chiave in lotto] for _ in range(2)]
    continuo = dataset()
    attesi = [[continuo[chiave][KEY_FEATURES] for chiave in chiavi] for chiavi in epoche]
    operai = [pickle.loads(pickle.dumps(dataset())) for _ in range(2)]
    for chiavi, campioni in zip(epoche, attesi, strict=True):
        for posizione, (chiave, atteso) in enumerate(zip(chiavi, campioni, strict=True)):
            # Lotti di due campioni, a turno fra i due operai.
            assert torch.equal(operai[(posizione // 2) % 2][chiave][KEY_FEATURES], atteso)
    ripreso = dataset()
    for chiave, atteso in zip(epoche[1], attesi[1], strict=True):
        assert torch.equal(ripreso[chiave][KEY_FEATURES], atteso)
    prima = {chiave.indice: campione for chiave, campione in zip(epoche[0], attesi[0], strict=True)}
    assert any(
        not torch.equal(campione, prima[chiave.indice])
        for chiave, campione in zip(epoche[1], attesi[1], strict=True)
    )


def test_gli_aumenti_hanno_generatori_distinti_e_quelli_accesi_estraggono_come_prima(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    """Col generatore del campione celle e stazioni puntuali, che hanno lo stesso seme, estraevano
    la stessa sequenza: le celle hanno ora un'etichetta. Gli altri aumenti estraggono come prima,
    dal generatore di (seme del dataset, aumento, epoca, finestra, ritaglio, estrazione); per
    indice non cambia nulla, e le celle spente non sono accese in nessuna configurazione."""
    from dwf.data import dataset as modulo
    from dwf.data.corse_ifs import SEME_CORSE_SPENTE

    dataset = dataset_finto(config, layout, crops_per_window=2, seed=7)
    dataset._chiave = ChiaveCampione(indice=5, epoca=3, estrazione=1)
    semi = (
        modulo.SEME_RITAGLIO,
        modulo.SEME_IMERG_NASCOSTI,
        modulo.SEME_DIFFERENZE_IFS,
        modulo.SEME_STAZIONI_SPENTE,
        modulo.SEME_INCA_SPENTA,
        modulo.SEME_RITARDO_NEVE,
        SEME_CORSE_SPENTE,
    )
    estrazioni = set()
    for seme in semi:
        # L'indice 5 con due ritagli e' la finestra 2, ritaglio 1.
        attese = np.random.default_rng((7, seme, 3, 2, 1, 1)).random(4)
        for generatore in (dataset._generatore_dell_operaio({}, seme), dataset._casuale(seme)):
            assert np.array_equal(generatore.random(4), attese)
        estrazioni.add(tuple(attese))
    celle = dataset._generatore_dell_operaio(
        {}, modulo.SEME_STAZIONI_SPENTE, modulo.ETICHETTA_CELLE_SPENTE
    )
    estrazioni.add(tuple(celle.random(4)))
    assert len(estrazioni) == len(semi) + 1

    dataset._chiave = None
    generatori: dict[int, np.random.Generator] = {}
    comune = dataset._generatore_dell_operaio(generatori, modulo.SEME_STAZIONI_SPENTE)
    assert comune is dataset._generatore_dell_operaio(
        generatori, modulo.SEME_STAZIONI_SPENTE, modulo.ETICHETTA_CELLE_SPENTE
    )
    configurazioni = sorted(CONFIG_PATH.parent.glob("*.yaml"))
    accese = []
    for percorso in configurazioni:
        caratteristiche = Config.load(percorso, project_root=tmp_path).features
        if caratteristiche.include_stazioni and caratteristiche.stazioni_spente_addestramento > 0:
            accese.append(percorso.name)
    assert len(configurazioni) > 40 and accese == []


class LettoreConPunti(LettoreFinto):
    """`LettoreFinto` con lo store per stazione: 5 stazioni, valori diversi per slot."""

    def __init__(self, layout: InputLayout) -> None:
        super().__init__(layout)
        n_stazioni = 5
        temperatura = np.arange(60 * n_stazioni, dtype=np.float32).reshape(60, n_stazioni)
        self.punti = {"staz_t2m": temperatura, "staz_tp": temperatura * 1e-4}
        self.metadati_stazioni_punti = np.zeros(
            (n_stazioni, len(STAZIONE_GEOMETRIA) + len(STAZIONE_DESCRITTORI)), dtype=np.float32
        )
        self.metadati_stazioni_punti[:, 0] = np.arange(n_stazioni) * 2.0
        self.metadati_stazioni_punti[:, 1] = 3.0

    def stazioni_punti(self, start: int, length: int) -> dict[str, np.ndarray]:
        return {nome: valori[start : start + length] for nome, valori in self.punti.items()}


def test_le_stazioni_puntuali_viaggiano_come_token_e_si_spengono_solo_in_addestramento(
    config: Config,
) -> None:
    from dwf.data.dataset import KEY_STAZIONI, ingressi_rete, split_baselines
    from dwf.data.features import n_caratteristiche_stazione, token_stazioni

    dati = config.model_dump()
    dati["features"]["include_stazioni_puntuali"] = True
    dati["features"]["stazioni_spente_addestramento"] = 1.0
    acceso = Config.model_validate(dati)
    layout = InputLayout.from_config(acceso)
    assert layout.describe() == InputLayout.from_config(config).describe()
    inizi = [inizio for inizio in range(28) if inizio % 4 != 3]

    def dataset(**kwargs) -> WeatherWindowDataset:
        parametri = {"crop_size": None, "crops_per_window": 1, "seed": 0, **kwargs}
        return WeatherWindowDataset(
            acceso, layout, stats_neutre(layout), inizi, LettoreConPunti(layout), **parametri
        )

    forma = (5, n_caratteristiche_stazione(acceso.windows.input_slots))
    disponibilita = slice(forma[1] - 2 * acceso.windows.input_slots, forma[1])
    addestramento, validazione = dataset(), dataset(deterministic_crops=True)
    spente = accese = 0
    for indice in range(len(addestramento)):
        campione = addestramento[indice]
        token = campione[KEY_STAZIONI].numpy()
        assert token.shape == forma
        presenti = token[:, disponibilita].max(axis=1)
        spente += int((presenti == 0).sum())
        accese += int((presenti == 1).sum())
        assert KEY_STAZIONI not in split_baselines(campione)[0]
        atteso = validazione[indice][KEY_STAZIONI].numpy()
        assert np.array_equal(token[presenti == 1], atteso[presenti == 1])
    assert spente and accese

    lettore = LettoreConPunti(layout)
    valori = lettore.stazioni_punti(inizi[2], acceso.windows.input_slots)
    atteso = token_stazioni(
        valori["staz_t2m"],
        valori["staz_tp"],
        lettore.metadati_stazioni_punti,
        stats_neutre(layout),
    )
    campione = validazione[2]
    assert np.array_equal(campione[KEY_STAZIONI].numpy(), atteso)
    caratteristiche, stazioni = ingressi_rete(campione, aggiungi_lotto=True)
    assert caratteristiche.shape[0] == stazioni.shape[0] == 1
    assert len(ingressi_rete({KEY_FEATURES: caratteristiche[0]})) == 1

    ritagliato = dataset(crop_size=4, deterministic_crops=True)[0][KEY_STAZIONI].numpy()
    assert (ritagliato[:, :2] <= lettore.metadati_stazioni_punti[:, :2]).all()


# --------------------------------------------------------------------------- #
# Aumento con le differenze IFS - ERA5 (prova B)
# --------------------------------------------------------------------------- #


def motivo_finto(altezza: int = 12, larghezza: int = 14) -> np.ndarray:
    """Motivo spaziale irregolare in righe e colonne: un ritaglio spostato non lo riproduce."""
    righe, colonne = np.indices((altezza, larghezza))
    return (((3 * righe + 5 * colonne) % 7) / 8.0).astype(np.float32)


def differenze_finte(percorso: Path, n_istanti: int = 120, lunghezza: int = 21):
    """Differenze ogni 6 ore dal 21/11/2025 00 UTC sul reticolo di `LettoreFinto`: in t2m
    l'istante k vale k piu' il motivo, in u10 l'opposto, in v10 la meta'."""
    import xarray as xr

    from dwf.data.ingressi_ifs import VARIABILE_SCRITTO, LettoreDifferenzeIfs

    campo = np.arange(n_istanti, dtype=np.float32)[:, None, None] + motivo_finto()
    tempi = np.datetime64("2025-11-21T00", "ns") + np.arange(n_istanti) * np.timedelta64(6, "h")
    dimensioni = ("istante", "latitude", "longitude")
    xr.Dataset(
        {
            "t2m": (dimensioni, campo),
            "u10": (dimensioni, -campo),
            "v10": (dimensioni, 0.5 * campo),
            VARIABILE_SCRITTO: ("istante", np.ones(n_istanti, dtype=np.uint8)),
        },
        coords={
            "valid_time": ("istante", tempi),
            "slot": ("istante", np.arange(n_istanti, dtype=np.int32)),
            "latitude": np.linspace(75.0, 10.0, 12),
            "longitude": np.linspace(-40.0, 60.0, 14),
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return LettoreDifferenzeIfs(percorso, lunghezza=lunghezza, forma=(12, 14), ore=(0, 6, 12, 18))


def test_le_differenze_ifs_toccano_solo_gli_ingressi_di_addestramento(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    """Cambiano solo stato e tendenze di t2m, u10, v10, la velocita' del vento e
    l'ancoraggio di t2m; bersagli, ritagli e cache del lettore restano quelli di prima."""
    import pickle

    differenze = differenze_finte(tmp_path / "differenze.zarr")
    senza = dataset_finto(config, layout, crop_size=4, crops_per_window=2)
    con = dataset_finto(config, layout, crop_size=4, crops_per_window=2, differenze_ifs=differenze)
    letti = {nome: valori.copy() for nome, valori in con.reader._dati.items()}
    attesi = {
        canale.index
        for canale in layout.channels
        if canale.source_variable in ("t2m", "u10", "v10", WIND_SPEED)
    }

    # Stesso seme: i ritagli coincidono solo se l'aumento non consuma il generatore `_rng`.
    for indice in range(len(con)):
        prima, dopo = senza[indice], con[indice]
        assert set(prima) == set(dopo)
        cambiati = {
            canale
            for canale in range(layout.n_channels)
            if not torch.equal(prima[KEY_FEATURES][canale], dopo[KEY_FEATURES][canale])
        }
        assert cambiati == attesi
        assert not torch.equal(prima["baseline_t2m"], dopo["baseline_t2m"])
        for chiave in prima.keys() - {KEY_FEATURES, "baseline_t2m"}:
            assert torch.equal(prima[chiave], dopo[chiave]), chiave

    assert all(np.array_equal(con.reader._dati[nome], valori) for nome, valori in letti.items())
    copia = pickle.loads(pickle.dumps(con))
    assert copia.differenze_ifs.sequenze_per_ora == differenze.sequenze_per_ora
    assert not torch.equal(copia[0][KEY_FEATURES], senza[0][KEY_FEATURES])


def test_le_differenze_ifs_non_toccano_la_validazione(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    differenze = differenze_finte(tmp_path / "differenze.zarr")
    senza = dataset_finto(config, layout, deterministic_crops=True)
    con = dataset_finto(config, layout, deterministic_crops=True, differenze_ifs=differenze)
    for indice in range(len(con)):
        prima, dopo = senza[indice], con[indice]
        assert all(torch.equal(prima[chiave], dopo[chiave]) for chiave in prima)


def test_le_differenze_ifs_sono_consecutive_e_partono_alla_stessa_ora(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    dataset = dataset_finto(
        config, layout, differenze_ifs=differenze_finte(tmp_path / "differenze.zarr")
    )
    origine = datetime(2025, 11, 21, tzinfo=UTC)
    totale = dataset.input_slots + dataset.output_slots
    for inizio in dataset.starts:
        finestra = dataset.reader.read_window(inizio, totale)
        for _ in range(10):
            aumentata, _ = dataset._con_differenze_ifs(finestra, inizio, 0, 0)
            aggiunte = aumentata["t2m"] - finestra["t2m"]
            # Il motivo vale 0 nella prima cella: li' resta il solo istante.
            istanti = np.rint(aggiunte[: dataset.input_slots, 0, 0]).astype(int)
            assert np.array_equal(np.diff(istanti), np.ones(dataset.input_slots - 1))
            primo = origine + timedelta(hours=6 * int(istanti[0]))
            assert primo.hour == dataset.reader.valid_time(inizio).hour
            assert not aggiunte[dataset.input_slots :].any()


def test_le_differenze_ifs_usano_il_giorno_del_primo_slot_e_la_sigma_della_config(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    """Ora e giorno dell'anno del primo slot d'ingresso, sigma della config: 0 di default,
    cioe' l'estrazione uniforme di prima."""
    differenze = differenze_finte(tmp_path / "differenze.zarr")
    originale = differenze.sequenza
    chiamate: list[tuple[int, dict[str, float]]] = []

    def spia(ora, generatore, **stagione):
        chiamate.append((ora, stagione))
        return originale(ora, generatore, **stagione)

    differenze.sequenza = spia
    stagionale = config.model_copy(
        update={
            "training": config.training.model_copy(update={"differenze_ifs_stagione_giorni": 30.0})
        }
    )
    for configurazione, sigma in ((config, 0.0), (stagionale, 30.0)):
        dataset = dataset_finto(configurazione, layout, differenze_ifs=differenze)
        totale = dataset.input_slots + dataset.output_slots
        chiamate.clear()
        for inizio in (0, 3, 9):
            dataset._con_differenze_ifs(dataset.reader.read_window(inizio, totale), inizio, 0, 0)
        # Slot 0, 3 e 9: 01/01/2024 alle 06, 02/01 alle 00, 03/01 alle 12 UTC.
        assert chiamate == [
            (6, {"giorno_dell_anno": 1, "sigma_giorni": sigma}),
            (0, {"giorno_dell_anno": 2, "sigma_giorni": sigma}),
            (12, {"giorno_dell_anno": 3, "sigma_giorni": sigma}),
        ]


def test_le_differenze_ifs_si_ritagliano_come_la_finestra(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    dataset = dataset_finto(
        config, layout, crop_size=8, differenze_ifs=differenze_finte(tmp_path / "differenze.zarr")
    )
    riga, colonna = 2, 3
    totale = dataset.input_slots + dataset.output_slots
    ritagliata = dataset._crop(dataset.reader.read_window(0, totale), riga, colonna)
    aumentata, _ = dataset._con_differenze_ifs(ritagliata, 0, riga, colonna)
    # u10 riceve l'opposto di istante + motivo: tolto il motivo del ritaglio resta l'istante.
    resto = -(aumentata["u10"] - ritagliata["u10"])[: dataset.input_slots]
    resto -= motivo_finto()[riga : riga + 8, colonna : colonna + 8]
    assert np.allclose(resto, np.rint(resto[:, :1, :1]), atol=1e-4)


def test_le_differenze_ifs_devono_coprire_gli_slot_d_ingresso(
    config: Config, layout: InputLayout, tmp_path: Path
) -> None:
    corte = differenze_finte(tmp_path / "differenze.zarr", lunghezza=10)
    with pytest.raises(DatasetError, match="10 istanti per 21"):
        dataset_finto(config, layout, differenze_ifs=corte)


class TestPeriodoEscluso:
    """Un anno tenuto fuori serve solo se non entra da nessuna porta secondaria.

    Il rischio non e' teorico: i blocchi sono cronologici sul magazzino, quindi ingerire
    anni nuovi li trasforma in addestramento, statistiche di normalizzazione comprese. Il
    modello verrebbe poi misurato su dati che ha visto e il numero risultante sembrerebbe
    buono. Questi test fissano il confine.

    Con il catalogo di prova gli slot distano 6 ore da 2024-01-01 00:00, quindi il periodo
    5-6 gennaio occupa gli slot 16..23, e la finestra di prova vale 5 slot.
    """

    def _config(self, config: Config, inizio: str | None, fine: str | None) -> Config:
        return config.model_copy(
            update={
                "windows": config.windows.model_copy(update={"input_slots": 3, "output_slots": 2}),
                "split": config.split.model_copy(
                    update={"holdout_start": inizio, "holdout_end": fine}
                ),
            }
        )

    def test_senza_periodo_dichiarato_nulla_cambia(self, config: Config) -> None:
        from dwf.data.dataset import sample_starts

        config.tables_dir.mkdir(parents=True, exist_ok=True)
        _scrivi_catalogo(config, [True] * 30)

        assert sample_starts(self._config(config, None, None), 0, "train") == list(range(26))

    def test_le_finestre_che_sfiorano_il_periodo_sono_rifiutate(self, config: Config) -> None:
        from dwf.data.dataset import sample_starts

        config.tables_dir.mkdir(parents=True, exist_ok=True)
        _scrivi_catalogo(config, [True] * 30)

        inizi = sample_starts(self._config(config, "2024-01-05", "2024-01-06"), 0, "train")

        # Ammessi solo prima (finestra che finisce entro lo slot 15) e dopo (dallo slot 24).
        assert inizi == list(range(12)) + list(range(24, 26))
        # Il caso che conta: la finestra 12..16 tocca il periodo con un solo slot, il 16,
        # e va comunque esclusa.
        assert 12 not in inizi

    def test_lo_split_escluso_contiene_solo_finestre_interne(self, config: Config) -> None:
        from dwf.data.dataset import HOLDOUT_SPLIT, sample_starts

        config.tables_dir.mkdir(parents=True, exist_ok=True)
        _scrivi_catalogo(config, [True] * 30)

        inizi = sample_starts(self._config(config, "2024-01-05", "2024-01-06"), 0, HOLDOUT_SPLIT)

        # Dentro 16..23 stanno per intero solo le finestre che partono da 16 a 19.
        assert inizi == [16, 17, 18, 19]

    def test_nessuna_sovrapposizione_fra_addestramento_e_periodo_escluso(
        self, config: Config
    ) -> None:
        """La garanzia vera, espressa una volta sola: gli insiemi sono disgiunti."""
        from dwf.data.dataset import HOLDOUT_SPLIT, sample_starts

        config.tables_dir.mkdir(parents=True, exist_ok=True)
        _scrivi_catalogo(config, [True] * 30)
        configurazione = self._config(config, "2024-01-05", "2024-01-06")
        finestra = 5

        slot_di_train = {
            slot
            for inizio in sample_starts(configurazione, 0, "train")
            for slot in range(inizio, inizio + finestra)
        }
        slot_esclusi = {
            slot
            for inizio in sample_starts(configurazione, 0, HOLDOUT_SPLIT)
            for slot in range(inizio, inizio + finestra)
        }

        assert not slot_di_train & slot_esclusi

    def test_chiedere_il_periodo_senza_dichiararlo_e_un_errore(self, config: Config) -> None:
        """Restituire una lista vuota farebbe apparire il difetto come "nessun dato"."""
        from dwf.data.dataset import HOLDOUT_SPLIT, DatasetError, sample_starts

        config.tables_dir.mkdir(parents=True, exist_ok=True)
        _scrivi_catalogo(config, [True] * 30)

        with pytest.raises(DatasetError, match="holdout_start"):
            sample_starts(self._config(config, None, None), 0, HOLDOUT_SPLIT)


def _scrivi_blocchi(config: Config, blocchi: dict[str, tuple[int, int]], n: int) -> None:
    """Catalogo tutto utilizzabile e tabella dei fold con blocchi separati.

    ``is_sample_start`` viene scritto **falso ovunque** di proposito: gli inizi non
    devono piu' dipendere da quella colonna, e un test che la lasciasse vera non
    saprebbe distinguere il comportamento nuovo da quello vecchio.
    """
    import polars as pl

    from dwf.tables import FOLDS, cast_to_schema, write_table

    _scrivi_catalogo(config, [True] * n)
    righe: list[dict] = []
    for nome, (inizio, fine) in blocchi.items():
        righe += [
            {"fold": 0, "split": nome, "slot_index": i, "is_sample_start": False}
            for i in range(inizio, fine)
        ]
    write_table(cast_to_schema(pl.DataFrame(righe), FOLDS), FOLDS, config.tables_dir)


def _con_finestra(config: Config, ingresso: int, uscita: int) -> Config:
    return config.model_copy(
        update={
            "windows": config.windows.model_copy(
                update={"input_slots": ingresso, "output_slots": uscita}
            )
        }
    )


def test_una_finestra_corta_ottiene_piu_inizi_di_una_lunga(config: Config) -> None:
    """Il difetto misurato sul progetto vero: tutte le lunghezze davano 961 inizi.

    La colonna congelata elencava gli inizi di una sola finestra, quindi accorciarla
    non restituiva gli inizi guadagnati e allungarla non toglieva quelli persi.
    """
    from dwf.data.dataset import sample_starts

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_blocchi(config, {"train": (0, 100)}, n=100)

    corta = sample_starts(_con_finestra(config, 6, 3), 0, "train")
    lunga = sample_starts(_con_finestra(config, 30, 3), 0, "train")

    assert len(corta) == 100 - 9 + 1
    assert len(lunga) == 100 - 33 + 1
    assert len(corta) > len(lunga)


def test_nessuna_finestra_esce_dal_proprio_blocco(config: Config) -> None:
    """Con la finestra piu' lunga i bersagli finivano nel cuscinetto fra i blocchi.

    Il cuscinetto esiste per separare addestramento e validazione: campioni che lo
    invadono avvicinano i bersagli al blocco successivo proprio dove servirebbe
    distanza.
    """
    from dwf.data.dataset import sample_starts

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_blocchi(config, {"train": (0, 60), "val": (70, 100)}, n=100)

    for ingresso in (6, 15, 30):
        finestra = ingresso + 3
        inizi = sample_starts(_con_finestra(config, ingresso, 3), 0, "train")
        assert inizi, f"nessun inizio con ingresso {ingresso}"
        assert max(inizi) + finestra <= 60, (
            f"con ingresso {ingresso} la finestra arriva a {max(inizi) + finestra}, "
            "oltre la fine del blocco di addestramento"
        )


def test_gli_inizi_non_dipendono_dalla_colonna_congelata(config: Config) -> None:
    """Se dipendessero ancora da `is_sample_start`, qui non tornerebbe nulla."""
    from dwf.data.dataset import sample_starts

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_blocchi(config, {"train": (0, 50)}, n=50)
    assert sample_starts(_con_finestra(config, 6, 3), 0, "train") == list(range(0, 42))


def test_i_confini_del_blocco_sono_semiaperti(config: Config) -> None:
    from dwf.data.dataset import split_bounds

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_blocchi(config, {"train": (0, 60), "val": (70, 100)}, n=100)
    assert split_bounds(config, 0, "train") == (0, 60)
    assert split_bounds(config, 0, "val") == (70, 100)
    assert split_bounds(config, 0, "test") is None


# --------------------------------------------------------------------------- #
# Ancoraggio dell'occorrenza
# --------------------------------------------------------------------------- #


def _finestra_pioggia(config: Config, piove_ieri: bool) -> dict[str, np.ndarray]:
    """Finestra sintetica in cui la pioggia di ieri e' accesa o spenta ovunque."""
    totale = config.windows.input_slots + config.windows.output_slots
    valore = 1.0 if piove_ieri else 0.0
    return {
        "t2m": np.zeros((totale, 4, 4), dtype=np.float32),
        "tp": np.full((totale, 4, 4), valore, dtype=np.float32),
        "sf": np.zeros((totale, 4, 4), dtype=np.float32),
    }


def _con_ampiezza(config: Config, ampiezza: float) -> Config:
    return config.model_copy(
        update={"model": config.model.model_copy(update={"occurrence_anchor_logit": ampiezza})}
    )


def test_senza_ampiezza_la_pioggia_non_riceve_riferimento(
    config: Config, layout: InputLayout
) -> None:
    """Il default deve lasciare il comportamento identico a prima della modifica."""
    from dwf.data.dataset import diurnal_baselines

    riferimenti = diurnal_baselines(
        _con_ampiezza(config, 0.0), stats_neutre(layout), _finestra_pioggia(config, True)
    )
    assert "tp" not in riferimenti
    assert "t2m" in riferimenti


@pytest.mark.parametrize(("piove_ieri", "segno"), [(True, +1.0), (False, -1.0)])
def test_il_riferimento_di_pioggia_e_un_logit_con_segno(
    config: Config, layout: InputLayout, piove_ieri: bool, segno: float
) -> None:
    from dwf.data.dataset import diurnal_baselines

    ampiezza = 1.1
    riferimenti = diurnal_baselines(
        _con_ampiezza(config, ampiezza),
        stats_neutre(layout),
        _finestra_pioggia(config, piove_ieri),
    )
    atteso = segno * ampiezza
    assert riferimenti["tp"].shape[0] == config.windows.output_slots
    assert torch.allclose(riferimenti["tp"], torch.full_like(riferimenti["tp"], atteso))


def test_l_ancoraggio_tocca_il_logit_di_occorrenza_e_non_la_quantita(config: Config) -> None:
    """Sommare alla quantita' invece che al logit sposterebbe i millimetri previsti."""
    from dwf.models.heads import OutputLayout

    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    previsione = torch.zeros(1, uscita.total_channels, 3, 3)
    occorrenza = uscita.block("tp", "occurrence_logit")
    quantita = uscita.block("tp", "amount")

    ancorata = uscita.apply_anchor(
        previsione, {"tp": torch.full((1, config.windows.output_slots, 3, 3), 1.1)}
    )

    assert torch.allclose(
        ancorata[:, occorrenza.start : occorrenza.stop],
        torch.full((1, occorrenza.n_channels, 3, 3), 1.1),
    )
    assert torch.all(ancorata[:, quantita.start : quantita.stop] == 0.0)


def test_una_testa_senza_componente_ancorabile_viene_rifiutata(config: Config) -> None:
    """`sf` e' una frazione: ancorarla come le altre non avrebbe lo stesso significato."""
    from dwf.models.heads import OutputLayout

    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    previsione = torch.zeros(1, uscita.total_channels, 3, 3)
    with pytest.raises(ValueError, match="ancorabil"):
        uscita.apply_anchor(previsione, {"sf": torch.zeros(1, config.windows.output_slots, 3, 3)})


# --------------------------------------------------------------------------- #
# Ancoraggio dei soli ingressi
# --------------------------------------------------------------------------- #

ESCLUSE_DAGLI_INGRESSI = ("tp", "sf", "tcc", "sd")


def _come_le_prove_satellite(config: Config, solo_ingressi: bool) -> Config:
    """Come le prove A e B: `tcc` resta bersaglio gaussiano ma esce dagli ingressi."""
    dati = config.model_dump()
    dati["targets"] += [{"name": nome, "head": "gaussian"} for nome in ("tcc", "u10", "v10")]
    dati["features"]["exclude_input_variables"] = list(ESCLUSE_DAGLI_INGRESSI)
    dati["model"].update(ancora_solo_ingressi=solo_ingressi, occurrence_anchor_logit=1.1)
    return Config.model_validate(dati)


def _finestra_senza(config: Config, *assenti: str) -> dict[str, np.ndarray]:
    totale = config.windows.input_slots + config.windows.output_slots
    return {
        nome: np.ones((totale, 4, 5), dtype=np.float32)
        for nome in ("t2m", "tp", "sf", "tcc", "u10", "v10")
        if nome not in assenti
    }


def test_l_ancora_dei_soli_ingressi_azzera_solo_le_escluse(config: Config) -> None:
    campioni = {}
    for solo_ingressi in (False, True):
        variante = _come_le_prove_satellite(config, solo_ingressi)
        campioni[solo_ingressi] = dataset_finto(variante, InputLayout.from_config(variante))[0]
    prima, dopo = campioni[False], campioni[True]

    for chiave in ("baseline_tcc", "baseline_tp"):
        assert torch.count_nonzero(prima[chiave]) > 0
        assert torch.count_nonzero(dopo[chiave]) == 0
        assert dopo[chiave].shape == prima[chiave].shape
        assert dopo[chiave].dtype == prima[chiave].dtype
    assert {"baseline_t2m", "baseline_u10", "baseline_v10"} <= prima.keys()
    for chiave in prima.keys() - {"baseline_tcc", "baseline_tp"}:
        assert torch.equal(dopo[chiave], prima[chiave]), chiave


def test_con_l_ancora_dei_soli_ingressi_le_escluse_possono_mancare(
    config: Config, layout: InputLayout
) -> None:
    """In esercizio `tcc` non arriva dagli ingressi: non deve servire per ancorare."""
    from dwf.data.dataset import diurnal_baselines

    riferimenti = diurnal_baselines(
        _come_le_prove_satellite(config, True),
        stats_neutre(layout),
        _finestra_senza(config, *ESCLUSE_DAGLI_INGRESSI),
    )
    for nome in ("tcc", "tp"):
        assert riferimenti[nome].shape == (config.windows.output_slots, 4, 5)
        assert torch.count_nonzero(riferimenti[nome]) == 0


def test_senza_l_ancora_dei_soli_ingressi_una_gaussiana_mancante_e_segnalata(
    config: Config, layout: InputLayout
) -> None:
    from dwf.data.dataset import diurnal_baselines

    with pytest.raises(DatasetError, match="Manca la variabile 'tcc'"):
        diurnal_baselines(
            _come_le_prove_satellite(config, False),
            stats_neutre(layout),
            _finestra_senza(config, "tcc"),
        )


# --------------------------------------------------------------------------- #
# Impronta dei dati
# --------------------------------------------------------------------------- #


def test_ingerire_altri_mesi_viene_rilevato(config: Config) -> None:
    """Il caso concreto da evitare: valutare un modello vecchio su fold nuovi.

    Ingerire altri mesi riscrive il catalogo e sposta i confini. Il checkpoint continua
    a caricarsi, la valutazione gira senza errori, e gira su finestre che
    all'addestramento stavano nel blocco di train. Il risultato sarebbe falso e
    migliore del vero, cioe' il tipo di errore che nessuno va a cercare.
    """
    from dwf.data.dataset import confronta_impronte, data_fingerprint

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_catalogo(config, [True] * 20)
    prima = data_fingerprint(config, 0)

    # Arrivano altri mesi: piu' slot, confini diversi.
    _scrivi_catalogo(config, [True] * 40)
    dopo = data_fingerprint(config, 0)

    differenze = confronta_impronte(prima, dopo)
    assert differenze, "una riscrittura del catalogo deve essere segnalata"
    assert any("slot" in d for d in differenze)


def test_dati_immutati_non_generano_segnalazioni(config: Config) -> None:
    from dwf.data.dataset import confronta_impronte, data_fingerprint

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_catalogo(config, [True] * 20)
    impronta = data_fingerprint(config, 0)
    assert confronta_impronte(impronta, data_fingerprint(config, 0)) == []


def test_un_checkpoint_senza_impronta_viene_dichiarato_non_verificabile(
    config: Config,
) -> None:
    """L'assenza dell'impronta non e' assenza di differenze.

    I checkpoint salvati prima di questa modifica non dichiarano la propria origine:
    dirlo esplicitamente e' l'unica risposta onesta, tacere equivarrebbe a dichiararli
    coerenti.
    """
    from dwf.data.dataset import confronta_impronte, data_fingerprint

    config.tables_dir.mkdir(parents=True, exist_ok=True)
    _scrivi_catalogo(config, [True] * 20)
    for mancante in (None, {}):
        avvisi = confronta_impronte(mancante, data_fingerprint(config, 0))
        assert len(avvisi) == 1
        assert "non dichiara" in avvisi[0]


def test_i_ritagli_deterministici_non_cambiano_fra_due_percorrenze(
    config: Config, layout: InputLayout
) -> None:
    """La validazione decide quale epoca conservare: un ritaglio diverso a ogni epoca
    mette il caso dentro quella decisione."""
    dataset = dataset_finto(
        config, layout, crop_size=4, crops_per_window=2, deterministic_crops=True
    )

    prima = [dataset._crop_origin(i) for i in range(4)]
    seconda = [dataset._crop_origin(i) for i in range(4)]

    assert prima == seconda


def test_i_ritagli_casuali_cambiano_fra_due_percorrenze(
    config: Config, layout: InputLayout
) -> None:
    """In addestramento la variazione serve: e' l'aumento dei dati."""
    dataset = dataset_finto(
        config, layout, crop_size=4, crops_per_window=2, deterministic_crops=False
    )

    prima = [dataset._crop_origin(i) for i in range(8)]
    seconda = [dataset._crop_origin(i) for i in range(8)]

    assert prima != seconda


def test_indici_diversi_danno_ritagli_diversi_anche_da_deterministici(
    config: Config, layout: InputLayout
) -> None:
    """Fissare il ritaglio non deve voler dire guardare sempre lo stesso angolo."""
    dataset = dataset_finto(
        config, layout, crop_size=4, crops_per_window=8, deterministic_crops=True
    )

    origini = {dataset._crop_origin(i) for i in range(8)}

    assert len(origini) > 1


def test_un_lotto_puo_attingere_da_piu_finestre() -> None:
    """Con una sola finestra per lotto il gradiente di ogni passo descrive un solo
    giorno, e le peculiarita' di quel giorno pesano come se fossero regola."""
    campionatore = WindowBatchSampler(
        n_windows=4, crops_per_window=4, batch_size=4, shuffle=False, windows_per_batch=2
    )

    lotti = list(campionatore)

    assert len(lotti) == len(campionatore)
    for lotto in lotti:
        finestre = {indice // 4 for indice in lotto}
        assert len(finestre) == 2
        assert len(lotto) == 4


def test_una_sola_finestra_per_lotto_resta_il_comportamento_predefinito() -> None:
    campionatore = WindowBatchSampler(n_windows=3, crops_per_window=4, batch_size=4, shuffle=False)

    for lotto in campionatore:
        assert len({indice // 4 for indice in lotto}) == 1


def test_ogni_ritaglio_compare_una_volta_sola_nel_giro() -> None:
    """Un indice ripetuto significherebbe addestrare due volte sullo stesso ritaglio e
    non vederne un altro."""
    campionatore = WindowBatchSampler(
        n_windows=6, crops_per_window=4, batch_size=4, shuffle=False, windows_per_batch=2
    )

    visti = [indice for lotto in campionatore for indice in lotto]

    assert sorted(visti) == list(range(24))


def test_il_tetto_ai_lotti_vale_anche_con_piu_finestre_per_lotto() -> None:
    campionatore = WindowBatchSampler(
        n_windows=6,
        crops_per_window=4,
        batch_size=4,
        shuffle=False,
        windows_per_batch=2,
        max_batches=3,
    )

    assert len(list(campionatore)) == 3
    assert len(campionatore) == 3


def test_piu_finestre_per_lotto_del_lotto_stesso_e_rifiutato(config: Config) -> None:
    """Meglio fallire caricando la configurazione che scoprire lotti sbilanciati dopo
    un'ora di addestramento."""
    dati = config.training.model_dump()
    dati.update({"batch_size": 4, "windows_per_batch": 8})
    with pytest.raises(ValueError, match="supera batch_size"):
        type(config.training).model_validate(dati)

    dati.update({"batch_size": 4, "windows_per_batch": 3})
    with pytest.raises(ValueError, match="non e' divisibile"):
        type(config.training).model_validate(dati)
