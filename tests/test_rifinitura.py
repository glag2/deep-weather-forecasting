"""Rifinitura: miscela dei campioni e scelta delle finestre IFS (todo A11)."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from dwf import rifinitura
from dwf.rifinitura import CampioniMisti, inizi_rifinitura
from dwf.train import TrainingError


class _Finto:
    def __init__(self, etichetta: str, quanti: int) -> None:
        self.etichetta = etichetta
        self.quanti = quanti

    def __len__(self) -> int:
        return self.quanti

    def __getitem__(self, indice: int) -> tuple[str, int]:
        return self.etichetta, indice


def test_la_quota_ifs_decide_quanti_indici_era5() -> None:
    misti = CampioniMisti(_Finto("ifs", 10), _Finto("era5", 1000), 0.5, seed=1)
    assert len(misti) == 20 and misti.starts == list(range(20))
    assert [misti[indice][0] for indice in range(10)] == ["ifs"] * 10
    assert {misti[indice][0] for indice in range(10, 20)} == {"era5"}
    assert len({misti[15][1] for _ in range(20)}) > 1  # pescate ERA5 diverse a ogni chiamata


def test_quota_fuori_intervallo_rifiutata() -> None:
    with pytest.raises(TrainingError):
        CampioniMisti(_Finto("ifs", 10), _Finto("era5", 10), 0.0, seed=1)


def test_inizi_lontani_dalla_validazione_e_inverni_ripetuti(monkeypatch) -> None:
    # 40 slot ERA5 tutti utilizzabili, validazione negli slot [20, 24), distacco 2.
    monkeypatch.setattr(rifinitura, "usable_mask", lambda config: np.ones(40, dtype=bool))
    monkeypatch.setattr(rifinitura, "split_bounds", lambda config, fold, split: (20, 24))
    monkeypatch.setattr(rifinitura, "sample_starts", lambda config, fold, split: [20, 21])
    config = SimpleNamespace(
        windows=SimpleNamespace(input_slots=2, output_slots=2),
        split=SimpleNamespace(gap_slots=2),
    )
    inizio = datetime(2026, 3, 31)  # gli slot dal 4 in poi cadono in aprile, dal 5 in maggio

    class _Lettore:
        def valid_time(self, slot: int) -> datetime:
            return inizio + timedelta(days=slot * 6)

        def inizi_coperti(self, inizi):
            return [valore for valore in inizi if valore >= 5 or valore in (20, 21)]

    addestramento, validazione = inizi_rifinitura(config, 94, _Lettore(), peso_inverno=2)
    # Finestre di 4 slot: devono finire entro lo slot 18 o iniziare dallo 26.
    assert set(addestramento) == set(range(5, 15)) | set(range(26, 37))
    mesi = {slot: _Lettore().valid_time(slot + 1).month for slot in set(addestramento)}
    for slot, mese in mesi.items():
        atteso = 2 if mese in rifinitura.MESI_INVERNALI else 1
        assert addestramento.count(slot) == atteso
    assert validazione == [20, 21]
