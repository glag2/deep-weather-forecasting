"""Run a non-destructive preflight for a long training configuration."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import xarray as xr

from dwf.config import Config
from dwf.data.dataset import WeatherWindowDataset, build_reader, sample_starts
from dwf.data.features import InputLayout
from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss
from dwf.optim import build_optimizer
from dwf.registro import registra_esecuzione
from dwf.tables import FOLDS, SLOTS, read_table
from dwf.train import (
    NORM_STATS_CACHE_DIR,
    NORM_STATS_METADATA_NAME,
    TrainingError,
    _json_bytes,
    _stats_cache_key,
    build_network,
    compute_fold_stats,
    frequenze_soglie,
    make_loader,
    run_epoch,
    terra_per_soglie,
    train_fold,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SLOTS = 35_956
EXPECTED_USABLE_SLOTS = 35_912
EXPECTED_EXCLUDED_SLOTS = EXPECTED_SLOTS - EXPECTED_USABLE_SLOTS
EXPECTED_INPUT_CHANNELS = 406
EXPECTED_OUTPUT_CHANNELS = 99
EXPECTED_VALIDATION_WINDOWS = 211
# Per cartella dei modelli, non per architettura: G2 e' `global` con i parametri di H.
EXPECTED_PARAMETERS = {"g_lungo": 2_017_443, "g2_lungo": 7_287_771, "h_lungo": 7_316_016}


def _temporary_config(config: Config, root: Path) -> Config:
    payload = config.model_dump()
    payload["paths"]["models_dir"] = str(root / "models")
    payload["paths"]["models_subdir"] = "resume"
    payload["training"].update(
        {
            "crop_size": 32,
            "samples_per_epoch": 20,
            "num_workers": 0,
            "early_stopping_patience": 0,
        }
    )
    return Config.model_validate(payload)


def _touched_slots(starts: list[int], total_window: int) -> set[int]:
    return {
        start + offset
        for start in starts
        for offset in range(total_window)
    }


def _check_split_integrity(
    train_starts: list[int],
    validation_starts: list[int],
    test_starts: list[int],
    *,
    total_window: int,
    usable_slots: set[int],
    gap_slots: int,
) -> None:
    split_slots = {
        "train": _touched_slots(train_starts, total_window),
        "validation": _touched_slots(validation_starts, total_window),
        "test": _touched_slots(test_starts, total_window),
    }
    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = split_slots[left_name] & split_slots[right_name]
        if overlap:
            examples = sorted(overlap)[:5]
            raise TrainingError(
                f"Information leakage: {left_name}/{right_name} share "
                f"{len(overlap)} slots, examples={examples}"
            )
    invalid = sorted(
        slot
        for slots in split_slots.values()
        for slot in slots
        if slot not in usable_slots
    )
    if invalid:
        raise TrainingError(
            f"A window contains {len(set(invalid))} unusable slots, examples={invalid[:5]}"
        )
    for left_name, right_name in (("train", "validation"), ("validation", "test")):
        left_slots = split_slots[left_name]
        right_slots = split_slots[right_name]
        actual_gap = min(right_slots) - max(left_slots) - 1
        if actual_gap < gap_slots:
            raise TrainingError(
                f"Gap {left_name}/{right_name} is {actual_gap} slots, "
                f"required at least {gap_slots}"
            )


def _check_data(
    config: Config, fold: int
) -> tuple[InputLayout, list[int], list[int], list[int], set[int]]:
    if not config.zarr_path.is_dir() or not config.static_path.is_dir():
        raise TrainingError(
            f"Missing Zarr store: dynamic={config.zarr_path}, static={config.static_path}"
        )
    slots = read_table(SLOTS, config.tables_dir)
    read_table(FOLDS, config.tables_dir)
    usable = int(slots.get_column("usable").sum())
    usable_slots = {
        int(slot)
        for slot, is_usable in zip(
            slots.get_column("slot_index"), slots.get_column("usable"), strict=True
        )
        if is_usable
    }
    if slots.height != EXPECTED_SLOTS:
        raise TrainingError(f"Expected {EXPECTED_SLOTS} catalogued slots, found {slots.height}")
    if usable != EXPECTED_USABLE_SLOTS:
        raise TrainingError(f"Expected {EXPECTED_USABLE_SLOTS} usable slots, found {usable}")
    if slots.height - usable != EXPECTED_EXCLUDED_SLOTS:
        raise TrainingError("Excluded-slot count is inconsistent with the store contract")

    with xr.open_zarr(config.zarr_path, consolidated=True) as dynamic_store:
        expected_dynamic = {"slot": EXPECTED_SLOTS, "latitude": 261, "longitude": 401}
        if dict(dynamic_store.sizes) != expected_dynamic:
            raise TrainingError(f"Dynamic Zarr dimensions differ: {dict(dynamic_store.sizes)}")
    with xr.open_zarr(config.static_path, consolidated=True) as static_store:
        expected_static = {"latitude": 261, "longitude": 401}
        if dict(static_store.sizes) != expected_static:
            raise TrainingError(f"Static Zarr dimensions differ: {dict(static_store.sizes)}")

    train_starts = sample_starts(config, fold, "train")
    validation_starts = sample_starts(config, fold, "val")
    test_starts = sample_starts(config, fold, "test")
    if len(validation_starts) != EXPECTED_VALIDATION_WINDOWS:
        raise TrainingError(
            f"Expected {EXPECTED_VALIDATION_WINDOWS} validation windows, "
            f"found {len(validation_starts)}"
        )
    if fold == 94 and (len(train_starts), len(test_starts)) != (35_131, 331):
        raise TrainingError(
            f"Fold 94 window contract differs: train={len(train_starts)}, test={len(test_starts)}"
        )
    return (
        InputLayout.from_config(config),
        train_starts,
        validation_starts,
        test_starts,
        usable_slots,
    )


def _check_model(config: Config, input_layout: InputLayout) -> tuple[OutputLayout, torch.nn.Module]:
    output_layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    if input_layout.n_channels != EXPECTED_INPUT_CHANNELS:
        raise TrainingError(
            f"Expected {EXPECTED_INPUT_CHANNELS} input channels, found {input_layout.n_channels}"
        )
    if output_layout.total_channels != EXPECTED_OUTPUT_CHANNELS:
        raise TrainingError(
            f"Expected {EXPECTED_OUTPUT_CHANNELS} output channels, "
            f"found {output_layout.total_channels}"
        )
    network = build_network(
        config, output_layout, input_layout.n_channels, input_layout=input_layout
    )
    expected_parameters = EXPECTED_PARAMETERS.get(config.paths.models_subdir)
    if expected_parameters is not None and network.n_parameters != expected_parameters:
        raise TrainingError(
            f"Expected {expected_parameters:,} parameters for {config.paths.models_subdir}, "
            f"found {network.n_parameters:,}"
        )
    return output_layout, network


def _check_cache_for_fold(
    config: Config,
    input_layout: InputLayout,
    train_starts: list[int],
    *,
    fold: int,
    measure_cold: bool,
) -> tuple[Any, float | None, float, str]:
    key = _stats_cache_key(config, input_layout, _training_slots(train_starts, config), fold=fold)
    digest = hashlib.sha256(_json_bytes(key)).hexdigest()
    cache_dir = config.tables_dir / NORM_STATS_CACHE_DIR / digest
    has_cache = (cache_dir / NORM_STATS_METADATA_NAME).exists()
    cold_seconds: float | None = None
    route = "cold-miss"
    if measure_cold or not has_cache:
        started = time.perf_counter()
        cold_stats = compute_fold_stats(
            config, input_layout, train_starts, fold=fold, recalculate=True, verbose=True
        )
        cold_seconds = time.perf_counter() - started
        route = "cold-forced" if measure_cold else "cold-miss"
    else:
        cold_stats = None
        route = "warm-hit"
    started = time.perf_counter()
    warm_stats = compute_fold_stats(
        config, input_layout, train_starts, fold=fold, recalculate=False, verbose=True
    )
    warm_seconds = time.perf_counter() - started
    if cold_stats is not None and not cold_stats.to_table().equals(warm_stats.to_table()):
        raise TrainingError("Cold and warm normalization statistics differ")
    print(
        f"  cache_route={route} digest={digest} path={cache_dir} "
        f"cold_seconds={cold_seconds} warm_seconds={warm_seconds:.3f}"
    )
    return warm_stats, cold_seconds, warm_seconds, route


def _training_slots(starts: list[int], config: Config) -> list[int]:
    total_window = config.windows.input_slots + config.windows.output_slots
    return sorted(_touched_slots(starts, total_window))




def _make_validation_loader(
    config: Config,
    input_layout: InputLayout,
    stats: Any,
    starts: list[int],
    workers: int,
    max_batches: int | None,
    fold: int,
) -> torch.utils.data.DataLoader:
    reader = build_reader(config, input_layout)
    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        starts,
        reader,
        crop_size=config.training.crop_size,
        crops_per_window=max(config.training.batch_size, 1),
        seed=config.training.seed + 1000 + fold,
        deterministic_crops=True,
    )
    return make_loader(
        dataset,
        config.training.batch_size,
        shuffle=False,
        seed=config.training.seed,
        max_batches=max_batches,
        num_workers=workers,
        windows_per_batch=config.training.windows_per_batch,
    )


def _check_workers(
    config: Config,
    input_layout: InputLayout,
    stats: Any,
    starts: list[int],
    fold: int,
) -> dict[int, tuple[float, float]]:
    timings: dict[int, tuple[float, float]] = {}
    for workers in (0, 2, 4):
        loader = _make_validation_loader(config, input_layout, stats, starts, workers, 2, fold)
        iterator = iter(loader)
        started = time.perf_counter()
        next(iterator)
        first_seconds = time.perf_counter() - started
        started = time.perf_counter()
        next(iterator)
        steady_seconds = time.perf_counter() - started
        timings[workers] = (first_seconds, steady_seconds)
        del iterator
        del loader
        print(
            f"  workers={workers}: first_batch={first_seconds:.3f}s "
            f"steady_batch={steady_seconds:.3f}s"
        )
    return timings


def _check_validation(
    config: Config,
    input_layout: InputLayout,
    output_layout: OutputLayout,
    network: torch.nn.Module,
    stats: Any,
    starts: list[int],
    fold: int,
) -> float:
    loader = _make_validation_loader(
        config, input_layout, stats, starts, config.training.num_workers, len(starts), fold
    )
    criterion = CompositeLoss(
        output_layout,
        config.training.loss_weights,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    started = time.perf_counter()
    loss, components = run_epoch(
        network,
        loader,
        criterion,
        None,
        None,
        output_layout,
        channels_last=config.training.channels_last,
        readable_stats=stats,
        terra=terra_per_soglie(config, input_layout, stats),
    )
    seconds = time.perf_counter() - started
    if not torch.isfinite(torch.tensor(loss)) or not components:
        raise TrainingError("Full validation did not produce finite metrics")
    print(f"  validation_windows={len(starts)} loss={loss:.6f} seconds={seconds:.3f}")
    return seconds


def _check_training_budget(
    config: Config,
    input_layout: InputLayout,
    output_layout: OutputLayout,
    stats: Any,
    starts: list[int],
    fold: int,
) -> float:
    reader = build_reader(config, input_layout)
    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        starts,
        reader,
        crop_size=config.training.crop_size,
        crops_per_window=max(config.training.batch_size, 1),
        seed=config.training.seed + fold,
    )
    loader = make_loader(
        dataset,
        config.training.batch_size,
        shuffle=True,
        seed=config.training.seed + fold,
        max_batches=20,
        num_workers=config.training.num_workers,
        windows_per_batch=config.training.windows_per_batch,
    )
    network = build_network(
        config, output_layout, input_layout.n_channels, input_layout=input_layout
    )
    criterion = CompositeLoss(
        output_layout,
        config.training.loss_weights,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    optimizer = build_optimizer(
        network,
        kind=config.training.optimizer,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    started = time.perf_counter()
    run_epoch(
        network,
        loader,
        criterion,
        optimizer,
        config.training.grad_clip_norm,
        output_layout,
        channels_last=config.training.channels_last,
        terra=terra_per_soglie(config, input_layout, stats),
    )
    seconds = time.perf_counter() - started
    print(f"  training_batches=20 seconds={seconds:.3f} seconds_per_batch={seconds / 20:.3f}")
    return seconds


def _check_environment() -> None:
    package_names = ("torch", "numpy", "xarray", "zarr", "polars", "pydantic", "psutil")
    versions = {
        name: importlib.metadata.version(name.replace("-", "_")) for name in package_names
    }
    memory = __import__("psutil").virtual_memory()
    disk = shutil.disk_usage(Path("C:/"))
    print(f"  python={sys.executable} version={platform.python_version()}")
    print(f"  packages={versions}")
    print(
        f"  cpu_cores={os.cpu_count()} torch_threads={torch.get_num_threads()} "
        f"torch_interop_threads={torch.get_num_interop_threads()}"
    )
    print(f"  ram_total={memory.total} ram_available={memory.available} c_free={disk.free}")


def _cache_descriptor(
    config: Config, input_layout: InputLayout, train_starts: list[int], fold: int
) -> tuple[str, Path]:
    key = _stats_cache_key(config, input_layout, _training_slots(train_starts, config), fold=fold)
    digest = hashlib.sha256(_json_bytes(key)).hexdigest()
    return digest, config.tables_dir / NORM_STATS_CACHE_DIR / digest


def _check_comparability(config_path: Path, fold: int) -> None:
    g_path = config_path.parent / "g_lungo.yaml"
    h_path = config_path.parent / "h_lungo.yaml"
    if not g_path.exists() or not h_path.exists():
        raise TrainingError(f"Missing comparison configurations: {g_path}, {h_path}")
    global_config = Config.load(g_path, project_root=PROJECT_ROOT)
    window_config = Config.load(h_path, project_root=PROJECT_ROOT)
    global_payload = global_config.model_dump(mode="json")
    window_payload = window_config.model_dump(mode="json")
    for payload in (global_payload, window_payload):
        payload["model"] = None
        payload["paths"]["artifacts_subdir"] = None
        payload["paths"]["models_subdir"] = None
    if global_payload != window_payload:
        raise TrainingError("G/H differ outside model and output-folder settings")

    global_input = InputLayout.from_config(global_config)
    window_input = InputLayout.from_config(window_config)
    global_output = OutputLayout.from_targets(
        global_config.targets, global_config.windows.output_slots
    )
    window_output = OutputLayout.from_targets(
        window_config.targets, window_config.windows.output_slots
    )
    if global_input.channels != window_input.channels:
        raise TrainingError("G/H input channel order differs")
    if global_output.describe() != window_output.describe():
        raise TrainingError("G/H output layout differs")
    global_starts = sample_starts(global_config, fold, "train")
    window_starts = sample_starts(window_config, fold, "train")
    if global_starts != window_starts:
        raise TrainingError("G/H training windows differ")
    global_identity = _cache_descriptor(global_config, global_input, global_starts, fold)
    window_identity = _cache_descriptor(window_config, window_input, window_starts, fold)
    if global_identity != window_identity:
        raise TrainingError(f"G/H cache identity differs: {global_identity} vs {window_identity}")
    print(f"  shared_cache_digest={global_identity[0]} shared_cache_path={global_identity[1]}")


def _resume_child(config_path: Path, fold: int, temporary_root: Path) -> None:
    config = Config.load(config_path, project_root=PROJECT_ROOT)
    train_fold(_temporary_config(config, temporary_root), fold, epochs=20, verbose=False)


def _check_resume(config_path: Path, config: Config, fold: int) -> None:
    with tempfile.TemporaryDirectory(prefix="dwf-preflight-resume-") as name:
        temporary_root = Path(name)
        temporary_config = _temporary_config(config, temporary_root)
        latest = temporary_config.fold_dir(fold) / "latest"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--resume-child",
            "--config",
            str(config_path),
            "--fold",
            str(fold),
            "--temporary-root",
            str(temporary_root),
        ]
        process = subprocess.Popen(command)
        deadline = time.monotonic() + 900.0
        interrupted = False
        while time.monotonic() < deadline and process.poll() is None:
            state_path = latest / "training_state.json"
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                time.sleep(0.1)
                continue
            if state.get("epoch", -1) >= 0 and not state.get("completed", True):
                process.terminate()
                interrupted = True
                break
            time.sleep(0.1)
        if not interrupted:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
            raise TrainingError("Could not interrupt a disposable run at a resumable snapshot")
        process.wait(timeout=30)
        result = train_fold(temporary_config, fold, epochs=2, verbose=False, resume=True)
        if not result.history or not result.checkpoint.exists():
            raise TrainingError("Disposable resume did not produce a completed checkpoint")
        print(f"  resumed_epoch={result.history[-1].epoch} checkpoint={result.checkpoint}")


def _run_check(name: str, check: Callable[[], None], failures: list[str]) -> None:
    try:
        check()
    except Exception as error:
        failures.append(f"{name}: {type(error).__name__}: {error}")
        print(f"[FAIL] {name}: {type(error).__name__}: {error}")
    else:
        print(f"[PASS] {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--misura-cache-fredda",
        action="store_true",
        help="Force and time one cold cache calculation before the warm read.",
    )
    parser.add_argument("--resume-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--temporary-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = Config.load(config_path, project_root=PROJECT_ROOT)
    if args.resume_child:
        if args.temporary_root is None:
            raise SystemExit("--temporary-root is required with --resume-child")
        _resume_child(config_path, args.fold, args.temporary_root.resolve())
        return 0

    print(f"Preflight: config={config_path.name} fold={args.fold}")
    failures: list[str] = []
    context: dict[str, Any] = {}

    _run_check(
        "data and catalog contract",
        lambda: context.update(
            zip(
                (
                    "input_layout",
                    "train_starts",
                    "validation_starts",
                    "test_starts",
                    "usable_slots",
                ),
                _check_data(config, args.fold),
                strict=True,
            )
        ),
        failures,
    )
    _run_check(
        "information leakage, gaps and usable windows",
        lambda: _check_split_integrity(
            context["train_starts"],
            context["validation_starts"],
            context["test_starts"],
            total_window=config.windows.input_slots + config.windows.output_slots,
            usable_slots=context["usable_slots"],
            gap_slots=config.split.gap_slots,
        ),
        failures,
    )
    if failures:
        print("PREFLIGHT FAIL")
        for failure in failures:
            print(f"  {failure}")
        return 1
    _run_check("runtime environment", _check_environment, failures)
    _run_check(
        "G/H comparability",
        lambda: _check_comparability(config_path, args.fold),
        failures,
    )
    _run_check(
        "model contract",
        lambda: context.update(
            zip(
                ("output_layout", "network"),
                _check_model(config, context["input_layout"]),
                strict=True,
            )
        ),
        failures,
    )
    _run_check(
        "normalization cache",
        lambda: context.update(
            zip(
                ("stats", "cold_seconds", "warm_seconds", "cache_route"),
                _check_cache_for_fold(
                    config,
                    context["input_layout"],
                    context["train_starts"],
                    fold=args.fold,
                    measure_cold=args.misura_cache_fredda,
                ),
                strict=True,
            )
        ),
        failures,
    )
    _run_check(
        "worker startup",
        lambda: _check_workers(
            config,
            context["input_layout"],
            context["stats"],
            context["validation_starts"],
            args.fold,
        ),
        failures,
    )
    _run_check(
        "full validation",
        lambda: context.update(
            {
                "validation_seconds": _check_validation(
                    config,
                    context["input_layout"],
                    context["output_layout"],
                    context["network"],
                    context["stats"],
                    context["validation_starts"],
                    args.fold,
                )
            }
        ),
        failures,
    )
    _run_check(
        "training budget",
        lambda: context.update(
            {
                "training_seconds": _check_training_budget(
                    config,
                    context["input_layout"],
                    context["output_layout"],
                    context["stats"],
                    context["train_starts"],
                    args.fold,
                )
            }
        ),
        failures,
    )

    if "training_seconds" in context and "validation_seconds" in context:
        projected_epoch = (
            context["training_seconds"] * config.training.samples_per_epoch / 20
            + context["validation_seconds"]
        )
        print(
            f"  measured_training_20={context['training_seconds']:.3f}s "
            f"measured_validation={context['validation_seconds']:.3f}s "
            f"projected_epoch={projected_epoch:.3f}s "
            f"projected_{config.training.epochs}_epochs="
            f"{projected_epoch * config.training.epochs:.3f}s"
        )
    _run_check(
        "disposable interruption and resume",
        lambda: _check_resume(config_path, config, args.fold),
        failures,
    )

    if failures:
        print("PREFLIGHT FAIL")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("PREFLIGHT PASS: no long training was launched")
    return 0


if __name__ == "__main__":
    with registra_esecuzione("preflight_addestramento"):
        raise SystemExit(main())
