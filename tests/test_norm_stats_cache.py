from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl
import pytest

from dwf.config import Config
from dwf.data.features import InputLayout, NormStats, transform_of
from dwf.tables import NORM_STATS, write_table
from dwf.train import (
    TrainingError,
    _cache_stats_match,
    _load_cached_norm_stats,
    _statistiche_della_sorgente,
    _stats_cache_key,
    _store_identity,
    _write_cached_norm_stats,
    train_fold,
    training_slots,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config.load(CONFIG_PATH, project_root=tmp_path)


def _stats(layout: InputLayout) -> NormStats:
    names = list(layout.normalized_variables)
    transforms = {name: transform_of(name) for name in names}
    return NormStats(
        mean=dict.fromkeys(names, 2.0),
        std=dict.fromkeys(names, 3.0),
        transform={name: pair[0] for name, pair in transforms.items()},
        scale={name: pair[1] for name, pair in transforms.items()},
        computed_on_split="train",
    )


def test_training_slots_uses_only_slots_touched_by_train_windows() -> None:
    assert training_slots([2, 5], 3) == [2, 3, 4, 5, 6, 7]


def test_norm_stats_cache_round_trip_and_invalidates_exact_key(config: Config) -> None:
    layout = InputLayout.from_config(config)
    stats = _stats(layout)
    slots = training_slots([2, 5], 3)
    key = _stats_cache_key(config, layout, slots, fold=None)
    cache_dir = config.artifacts_dir / "norm_stats_cache" / "round-trip"

    _write_cached_norm_stats(cache_dir, key, stats, layout)
    loaded = _load_cached_norm_stats(cache_dir, key, layout)

    assert loaded is not None
    assert loaded.to_table().equals(stats.to_table())
    assert _cache_stats_match(loaded, key, layout)

    changed_slots = _stats_cache_key(config, layout, [*slots, 8], fold=None)
    changed_transform = json.loads(json.dumps(key))
    changed_transform["transforms"][layout.normalized_variables[0]]["scale"] = 2.0
    changed_layout = json.loads(json.dumps(key))
    changed_layout["layout"]["tendency_lags"] = [99]
    assert changed_slots != key
    assert changed_transform != key
    assert changed_layout != key
    assert _load_cached_norm_stats(cache_dir, changed_slots, layout) is None
    assert _load_cached_norm_stats(cache_dir, changed_transform, layout) is None
    assert _load_cached_norm_stats(cache_dir, changed_layout, layout) is None


def test_store_identity_ignores_mtime_and_hashes_metadata_content(tmp_path: Path) -> None:
    store = tmp_path / "store.zarr"
    store.mkdir()
    data_file = store / "0"
    metadata_file = store / ".zmetadata"
    data_file.write_bytes(b"abc")
    metadata_file.write_text('{"version":1}', encoding="utf-8")

    first = _store_identity(store)
    os.utime(data_file, ns=(1, 1))
    os.utime(metadata_file, ns=(2, 2))

    assert _store_identity(store) == first

    metadata_file.write_text('{"version":2}', encoding="utf-8")
    assert _store_identity(store)["digest"] != first["digest"]


def test_store_identity_invalidates_when_file_size_changes(tmp_path: Path) -> None:
    store = tmp_path / "store.zarr"
    store.mkdir()
    data_file = store / "0"
    data_file.write_bytes(b"abc")

    first = _store_identity(store)
    data_file.write_bytes(b"abcd")

    assert _store_identity(store)["digest"] != first["digest"]


def test_norm_stats_cache_rejects_corrupt_sidecar(
    config: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = InputLayout.from_config(config)
    stats = _stats(layout)
    key = _stats_cache_key(config, layout, [1, 2], fold=None)
    cache_dir = config.artifacts_dir / "norm_stats_cache" / "corrupt"
    _write_cached_norm_stats(cache_dir, key, stats, layout)
    (cache_dir / "metadata.json").write_text("{not-json", encoding="utf-8")

    assert _load_cached_norm_stats(cache_dir, key, layout, verbose=True) is None
    assert "cache miss" in capsys.readouterr().out


def test_norm_stats_cache_propagates_unexpected_errors(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = InputLayout.from_config(config)
    stats = _stats(layout)
    key = _stats_cache_key(config, layout, [1, 2], fold=None)
    cache_dir = config.tables_dir / "norm_stats_cache" / "unexpected"
    _write_cached_norm_stats(cache_dir, key, stats, layout)

    def fail_read_table(*args: object, **kwargs: object) -> object:
        raise RuntimeError("unexpected cache failure")

    monkeypatch.setattr("dwf.train.read_table", fail_read_table)
    with pytest.raises(RuntimeError, match="unexpected cache failure"):
        _load_cached_norm_stats(cache_dir, key, layout)


def test_norm_stats_cache_is_shared_by_g_and_h_layout_contract(config: Config) -> None:
    layout = InputLayout.from_config(config)
    slots = training_slots([1, 4], 3)
    global_config = Config.model_validate(
        {**config.model_dump(), "model": {**config.model_dump()["model"], "architecture": "global"}}
    )
    window_config = Config.model_validate(
        {
            **config.model_dump(),
            "model": {**config.model_dump()["model"], "architecture": "window_gist"},
        }
    )

    assert _stats_cache_key(global_config, layout, slots, fold=None) == _stats_cache_key(
        window_config, layout, slots, fold=None
    )


def _write_source_stats(folder: Path, stats: NormStats) -> Path:
    folder.mkdir(parents=True)
    write_table(stats.to_table(), NORM_STATS, folder)
    return folder


class _Stop(Exception):
    """Ends train_fold right after the point under test."""


def test_extension_reads_the_stats_stored_by_the_source_run(config: Config, tmp_path: Path) -> None:
    layout = InputLayout.from_config(config)
    stats = _stats(layout)
    source = _write_source_stats(tmp_path / "source", stats)

    loaded = _statistiche_della_sorgente(source, layout)

    assert loaded.to_table().equals(stats.to_table())


def test_extension_rejects_missing_source_stats(config: Config, tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="non leggibili"):
        _statistiche_della_sorgente(tmp_path / "nowhere", InputLayout.from_config(config))


def test_extension_rejects_stats_that_do_not_fit_the_layout(config: Config, tmp_path: Path) -> None:
    layout = InputLayout.from_config(config)
    incomplete = _stats(layout).to_table().filter(
        pl.col("variable") != layout.normalized_variables[0]
    )
    source = tmp_path / "source"
    source.mkdir()
    write_table(incomplete, NORM_STATS, source)

    with pytest.raises(TrainingError, match="non corrispondono"):
        _statistiche_della_sorgente(source, layout)


def test_extension_does_not_recompute_the_stats(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_source_stats(tmp_path / "source", _stats(InputLayout.from_config(config)))

    def fail_recompute(*args: object, **kwargs: object) -> NormStats:
        raise AssertionError("the stats were recomputed for an extension")

    def stop(*args: object, **kwargs: object) -> object:
        raise _Stop

    monkeypatch.setattr("dwf.train.sample_starts", lambda config, fold, split: [0, 1])
    monkeypatch.setattr("dwf.train.compute_fold_stats", fail_recompute)
    monkeypatch.setattr("dwf.train.build_reader", stop)

    with pytest.raises(_Stop):
        train_fold(config, 0, device="cpu", extend_from=source, verbose=False)


def test_a_normal_run_still_computes_the_stats(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop(*args: object, **kwargs: object) -> object:
        raise _Stop

    monkeypatch.setattr("dwf.train.sample_starts", lambda config, fold, split: [0, 1])
    monkeypatch.setattr("dwf.train.compute_fold_stats", stop)

    with pytest.raises(_Stop):
        train_fold(config, 0, device="cpu", verbose=False)


def test_extension_refuses_to_recalculate_the_stats(config: Config, tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="si escludono"):
        train_fold(
            config, 0, device="cpu", extend_from=tmp_path / "source", recalculate_stats=True
        )
