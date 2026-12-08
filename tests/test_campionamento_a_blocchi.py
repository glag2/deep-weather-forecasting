"""Lettura a campata: meno byte letti, campioni identici."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from test_dataset import LettoreFinto, stats_neutre

from dwf.config import Config
from dwf.data.dataset import WeatherWindowDataset, WindowBatchSampler
from dwf.data.features import InputLayout

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    base = Config.load(CONFIG_PATH, project_root=tmp_path)
    return base.model_copy(
        update={
            # Il lettore finto avanza di sei ore per slot: servono quattro slot al giorno.
            "time": base.time.model_copy(update={"slot_hours": [0, 6, 12, 18]}),
            # L'ancora diurna guarda indietro di un giorno intero: servono almeno
            # quattro slot osservati.
            "windows": base.windows.model_copy(
                update={"input_slots": 5, "output_slots": 2}
            ),
            "features": base.features.model_copy(update={"tendency_lags": [1]}),
        }
    )


@pytest.fixture
def layout(config: Config) -> InputLayout:
    return InputLayout.from_config(config)


def _dataset(
    config: Config, layout: InputLayout, starts: list[int], blocco: int
) -> tuple[WeatherWindowDataset, LettoreFinto]:
    lettore = LettoreFinto(layout)
    dataset = WeatherWindowDataset(
        config,
        layout,
        stats_neutre(layout),
        starts,
        lettore,
        crop_size=None,
        crops_per_window=1,
        seed=0,
        deterministic_crops=True,
        window_block=blocco,
    )
    return dataset, lettore


def _campioni_uguali(primo: dict[str, torch.Tensor], secondo: dict[str, torch.Tensor]) -> None:
    assert set(primo) == set(secondo)
    for chiave in primo:
        torch.testing.assert_close(primo[chiave], secondo[chiave])


def test_la_campata_non_cambia_i_campioni(config: Config, layout: InputLayout) -> None:
    starts = list(range(12))
    per_finestra, _ = _dataset(config, layout, starts, blocco=1)
    a_blocchi, _ = _dataset(config, layout, starts, blocco=4)

    for indice in range(len(starts)):
        _campioni_uguali(per_finestra[indice], a_blocchi[indice])


def test_la_campata_riduce_gli_slot_letti(config: Config, layout: InputLayout) -> None:
    starts = list(range(12))
    totale = config.windows.input_slots + config.windows.output_slots

    dataset_singolo, lettore_singolo = _dataset(config, layout, starts, blocco=1)
    for indice in range(len(starts)):
        dataset_singolo[indice]

    dataset_blocchi, lettore_blocchi = _dataset(config, layout, starts, blocco=4)
    for indice in range(len(starts)):
        dataset_blocchi[indice]

    # Richieste distinte: il lettore finto non ha cache, quello vero serve dalla sua
    # le ripetizioni della stessa campata.
    def slot_scaricati(richieste: list[tuple[int, int]]) -> int:
        return sum(lunghezza for _, lunghezza in set(richieste))

    singolo = slot_scaricati(lettore_singolo.richieste)
    a_blocchi = slot_scaricati(lettore_blocchi.richieste)

    assert singolo == len(starts) * totale
    # Tre blocchi da quattro finestre: ogni campata copre 3 slot in piu' della finestra.
    assert a_blocchi == 3 * (3 + totale)
    assert a_blocchi < singolo / 2


def test_slot_non_contigui_tornano_alla_lettura_singola(
    config: Config, layout: InputLayout
) -> None:
    # Il salto fra 3 e 7 imita gli slot esclusi dal controllo qualita'.
    starts = [0, 1, 2, 3, 7, 8, 9, 10]
    totale = config.windows.input_slots + config.windows.output_slots

    per_finestra, _ = _dataset(config, layout, starts, blocco=1)
    a_blocchi, lettore = _dataset(config, layout, starts, blocco=3)

    for indice in range(len(starts)):
        _campioni_uguali(per_finestra[indice], a_blocchi[indice])

    # Nessuna campata deve attraversare il salto: ogni finestra che contiene deve
    # partire da un inizio ammesso.
    ammessi = set(starts)
    for avvio, lunghezza in lettore.richieste:
        assert set(range(avvio, avvio + lunghezza - totale + 1)) <= ammessi


def test_il_campionatore_tiene_uniti_i_blocchi() -> None:
    campionatore = WindowBatchSampler(
        n_windows=12, crops_per_window=1, batch_size=1, shuffle=True, seed=3, window_block=4
    )
    ordine = [lotto[0] for lotto in campionatore]

    assert sorted(ordine) == list(range(12))
    for avvio in range(0, 12, 4):
        blocco = ordine[avvio : avvio + 4]
        assert blocco == list(range(blocco[0], blocco[0] + 4))


def test_senza_blocco_il_campionatore_resta_quello_di_prima() -> None:
    atteso = [
        lotto[0]
        for lotto in WindowBatchSampler(
            n_windows=10, crops_per_window=1, batch_size=1, shuffle=True, seed=7
        )
    ]
    ottenuto = [
        lotto[0]
        for lotto in WindowBatchSampler(
            n_windows=10, crops_per_window=1, batch_size=1, shuffle=True, seed=7, window_block=1
        )
    ]

    assert ottenuto == atteso
    assert np.array_equal(sorted(ottenuto), np.arange(10))
