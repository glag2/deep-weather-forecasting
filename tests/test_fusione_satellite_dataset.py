"""Test del dataset del prototipo di fusione con il satellite su store sintetici minuscoli.

Non servono i dati veri: cio' che va dimostrato e' che le finestre siano tagliate dove
devono, che la contaminazione fra blocchi venga rifiutata e che l'assenza di satellite
resti distinguibile dallo zero.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
xr = pytest.importorskip("xarray")

from dwf.fusione_satellite.dataset import (  # noqa: E402
    Normalizzazione,
    SatelliteFusionDataset,
    inizi_campione,
    verifica_finestre,
)

VARIABILI = ("t2m", "tp")
ALTEZZA, LARGHEZZA = 6, 7
INGRESSO, USCITA = 3, 2
FINESTRA = INGRESSO + USCITA


def crea_era5(percorso, n_slot: int):
    dati = {
        nome: (
            ("slot", "latitude", "longitude"),
            np.arange(n_slot * ALTEZZA * LARGHEZZA, dtype=np.float32).reshape(
                n_slot, ALTEZZA, LARGHEZZA
            )
            + indice * 1000.0,
        )
        for indice, nome in enumerate(VARIABILI)
    }
    xr.Dataset(
        dati,
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "latitude": np.linspace(75.0, 70.0, ALTEZZA),
            "longitude": np.linspace(-40.0, -35.0, LARGHEZZA),
            "valid_time": (("slot",), np.arange(n_slot).astype("datetime64[h]")),
        },
    ).to_zarr(percorso, mode="w", consolidated=True, zarr_format=2)


def crea_maschere(percorso, n_slot: int, osservati_da: int = 0):
    generatore = np.random.default_rng(0)
    frazioni = generatore.integers(0, 64, size=(n_slot, 4, ALTEZZA, LARGHEZZA), dtype=np.uint8)
    osservato = np.zeros(n_slot, dtype=np.uint8)
    osservato[osservati_da:] = 1
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
            "osservato": (("slot",), osservato),
            "eta_minuti": (("slot",), np.full(n_slot, 30, dtype=np.int16)),
            "pixel_per_cella": (
                ("latitude", "longitude"),
                np.full((ALTEZZA, LARGHEZZA), 25, dtype=np.int32),
            ),
        },
        coords={
            "slot": np.arange(n_slot, dtype=np.int32),
            "classe": np.array(["a", "b", "c", "d"], dtype=object),
            "latitude": np.linspace(75.0, 70.0, ALTEZZA),
            "longitude": np.linspace(-40.0, -35.0, LARGHEZZA),
        },
    ).to_zarr(percorso, mode="w", consolidated=True, zarr_format=2)


def crea_tabelle(cartella, n_slot: int, confine: int):
    """Un fold con addestramento fino a ``confine`` e validazione dopo."""
    cartella.mkdir(parents=True, exist_ok=True)
    righe = []
    for slot in range(n_slot):
        split = "train" if slot < confine else "val"
        limite = confine if split == "train" else n_slot
        righe.append(
            {
                "fold": 0,
                "split": split,
                "slot_index": slot,
                "is_sample_start": slot + FINESTRA <= limite,
            }
        )
    pl.DataFrame(righe).with_columns(
        pl.col("fold").cast(pl.Int16),
        pl.col("split").cast(pl.Enum(["train", "val", "test", "gap"])),
        pl.col("slot_index").cast(pl.Int32),
    ).write_parquet(cartella / "folds.parquet")

    pl.DataFrame(
        {"slot_index": np.arange(n_slot, dtype=np.int32), "usable": [True] * n_slot}
    ).write_parquet(cartella / "slots.parquet")


@pytest.fixture
def ambiente(tmp_path):
    n_slot, confine = 40, 25
    crea_era5(tmp_path / "era5.zarr", n_slot)
    crea_maschere(tmp_path / "maschere.zarr", n_slot, osservati_da=20)
    crea_tabelle(tmp_path / "tabelle", n_slot, confine)
    return tmp_path


def normalizzazione_neutra() -> Normalizzazione:
    return Normalizzazione(VARIABILI, np.zeros(2, np.float32), np.ones(2, np.float32))


def dataset(ambiente, split="train", **extra):
    return SatelliteFusionDataset(
        era5=ambiente / "era5.zarr",
        tabelle=ambiente / "tabelle",
        fold=0,
        split=split,
        variabili=VARIABILI,
        slot_ingresso=INGRESSO,
        slot_uscita=USCITA,
        normalizzazione=normalizzazione_neutra(),
        **extra,
    )


def test_forme_e_numero_di_campioni(ambiente):
    insieme = dataset(ambiente)
    assert len(insieme) == 25 - FINESTRA + 1
    elemento = insieme[0]
    assert elemento["state"].shape == (INGRESSO, len(VARIABILI), ALTEZZA, LARGHEZZA)
    assert elemento["target"].shape == (USCITA, len(VARIABILI), ALTEZZA, LARGHEZZA)


def test_ingressi_e_uscite_non_si_sovrappongono(ambiente):
    """Il controllo che conta: il primo slot di uscita segue l'ultimo di ingresso.

    I dati sintetici sono progressivi, quindi il confronto e' esatto e non statistico.
    """
    insieme = dataset(ambiente)
    elemento = insieme[4]
    passo = ALTEZZA * LARGHEZZA
    ultimo_ingresso = float(elemento["state"][-1, 0, 0, 0])
    primo_uscita = float(elemento["target"][0, 0, 0, 0])
    assert primo_uscita == pytest.approx(ultimo_ingresso + passo)

    valori_ingresso = {float(v) for v in elemento["state"][:, 0, 0, 0]}
    valori_uscita = {float(v) for v in elemento["target"][:, 0, 0, 0]}
    assert valori_ingresso.isdisjoint(valori_uscita)


def test_finestra_che_sconfina_viene_rifiutata(ambiente):
    inizi = np.array([25 - FINESTRA + 1])  # sfora nel blocco di validazione
    with pytest.raises(ValueError, match="esce dallo split"):
        verifica_finestre(
            ambiente / "tabelle" / "folds.parquet",
            0,
            "train",
            inizi,
            INGRESSO,
            USCITA,
            set(range(40)),
        )


def test_slot_non_utilizzabile_viene_rifiutato(ambiente):
    inizi = inizi_campione(ambiente / "tabelle" / "folds.parquet", 0, "train")
    with pytest.raises(ValueError, match="non utilizzabili"):
        verifica_finestre(
            ambiente / "tabelle" / "folds.parquet",
            0,
            "train",
            inizi[:1],
            INGRESSO,
            USCITA,
            set(range(40)) - {2},
        )


def test_normalizzazione_applicata(ambiente):
    normalizzazione = Normalizzazione(
        VARIABILI, np.array([10.0, 20.0], np.float32), np.array([2.0, 4.0], np.float32)
    )
    insieme = SatelliteFusionDataset(
        era5=ambiente / "era5.zarr",
        tabelle=ambiente / "tabelle",
        fold=0,
        split="train",
        variabili=VARIABILI,
        slot_ingresso=INGRESSO,
        slot_uscita=USCITA,
        normalizzazione=normalizzazione,
    )
    grezzo = xr.open_zarr(ambiente / "era5.zarr", consolidated=True)["t2m"].isel(slot=0).values
    atteso = (grezzo[0, 0] - 10.0) / 2.0
    assert float(insieme[0]["state"][0, 0, 0, 0]) == pytest.approx(atteso)


def test_satellite_allineato_alla_fine_degli_ingressi(ambiente):
    insieme = dataset(ambiente, maschere=ambiente / "maschere.zarr", slot_satellite=2)
    elemento = insieme[0]
    assert elemento["satellite"].shape == (2, 4, ALTEZZA, LARGHEZZA)
    assert elemento["satellite_available"].shape == (2, ALTEZZA, LARGHEZZA)
    assert float(elemento["satellite"].max()) <= 1.0


def test_assenza_di_satellite_resta_distinguibile_dallo_zero(ambiente):
    """Prima dello slot 20 non ci sono osservazioni: la disponibilita' deve essere nulla."""
    insieme = dataset(ambiente, maschere=ambiente / "maschere.zarr", slot_satellite=2)
    primo = insieme[0]
    assert float(primo["satellite_available"].max()) == 0.0

    tardivo = insieme[len(insieme) - 1]
    assert float(tardivo["satellite_available"].max()) == 1.0


def test_statiche_normalizzate_e_condivise(ambiente):
    percorso = ambiente / "statiche.zarr"
    xr.Dataset(
        {
            "lsm": (
                ("latitude", "longitude"),
                np.random.default_rng(1).random((ALTEZZA, LARGHEZZA)),
            ),
        },
        coords={
            "latitude": np.linspace(75.0, 70.0, ALTEZZA),
            "longitude": np.linspace(-40.0, -35.0, LARGHEZZA),
        },
    ).to_zarr(percorso, mode="w", consolidated=True, zarr_format=2)

    insieme = dataset(ambiente, statiche=percorso, variabili_statiche=("lsm",))
    statiche = insieme[0]["static"]
    assert statiche.shape == (1, ALTEZZA, LARGHEZZA)
    assert float(statiche.mean()) == pytest.approx(0.0, abs=1e-5)
    assert insieme[1]["static"].data_ptr() == statiche.data_ptr()


def test_il_dataloader_di_torch_assembla_i_batch(ambiente):
    from torch.utils.data import DataLoader

    insieme = dataset(ambiente, maschere=ambiente / "maschere.zarr", slot_satellite=2)
    lotto = next(iter(DataLoader(insieme, batch_size=4)))
    assert lotto["state"].shape == (4, INGRESSO, len(VARIABILI), ALTEZZA, LARGHEZZA)
    assert lotto["satellite"].shape == (4, 2, 4, ALTEZZA, LARGHEZZA)
