from __future__ import annotations

import pytest

from dwf.train import TrainingError
from scripts.preflight_addestramento import _check_split_integrity


def test_preflight_rejects_overlapping_split_windows() -> None:
    with pytest.raises(TrainingError, match="Information leakage"):
        _check_split_integrity(
            [0],
            [5],
            [20],
            total_window=10,
            usable_slots=set(range(40)),
            gap_slots=0,
        )
