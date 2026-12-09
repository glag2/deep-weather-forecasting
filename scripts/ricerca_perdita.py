"""Automatic search of the loss term and weight for trial C (todo A14), and the chain around it.

The author's rule (27/10): the share of the guide gradient given to a physical loss term is not
fixed by hand. The code measures it, tries a grid on the validation loss and decides.

Chain (`--catena`): wait for the satellite queue (trials A and B) -> IFS-input evaluation of each
satellite trial against T0 on the CPU, one after the other (during a training the RAM is not
enough) -> measure the gradient norms of the five terms on the XPU (`misura_norme_perdita.py`,
skipped if the measurement exists) -> successive-halving search -> if a term wins, write
`configs/h_6h_prova_loss40.yaml` and start the queue that runs trial C
(`coda_prove.ps1 -Elenco scripts\\coda_loss.txt`) -> wait for that queue to end with C finished
or abandoned -> IFS-input evaluation of C against T0 (the rule for C asks it not to be worse
than T0 with IFS inputs).

Search. Weight = target quota / quota measured at weight 1, for the quotas 3%, 10%, 30% of the
guide gradient and the four terms (12 candidates), plus two controls at weight 0 (the second one
with another data-order seed: their gap is the noise floor). Every run extends T0 by ONE epoch
(`train_model.py --estendi-da`): weights, optimizer and data order of T0, constant learning rate
3e-5, EMA off (validation keeps the better of raw and EMA weights, a re-created EMA would hide the
differences), no early stop. One-epoch steps keep every unit of work restartable without
`--resume` (which recomputes the normalization statistics). Round 1: one epoch for all 14 runs.
Round 2: the best 4 and the controls get 2 more epochs, each from its own run; a term whose best
candidate sits on the grid edge and beats control_a gets the step beyond (1% / 100%), which
needs 3 epochs. The cap `--ore-massime` cuts round-2 entrants, never the controls.

Score at the last epoch common to the controls and the finalist: validation loss WITHOUT the
added term (`val_components` are unweighted: val_loss - weight * sum of the term components)
against control_a, which has the seed and the data of every candidate (a paired comparison);
control_b only measures the noise |a - b| / |a|. Changes are relative to |control_a| (the loss
can be negative). A candidate wins only if it improves by more than max(noise, 0.1%) and no
readable metric worsens by more than 1% or is missing. Within 0.1% of the best improvement the
smallest quota wins, then the smallest weight. A finished run folder counts only if its
configuration fingerprint is the one of the run config the search writes now.

State and results: `logs/ricerca_perdita_h.json` (rewritten at every step: a restart skips the
finished runs), summary in `agent/research/`, log in `%TEMP%\\dwf_bench\\ricerca_perdita.log`.
`water_budget` is measured but not searched (see `TERMS`); old files may still list it.

Failures. A run gets two attempts. A fall for lack of memory (MemoryError, Windows error 1455, a
process killed by the system: the PC's committed memory, not the run) does not use one: the run
starts again once the committed memory is below 85%, up to 6 times. `--riprova-fallite` gives
every failed run new attempts and resumes a search that ended without a winner; a round-1 run
finished after round 2 was planned joins it if it reaches the weakest grid entrant, otherwise it
is dropped.

Usage (interpreter `.venv-local`; the training runs use `.venv-xpu`):
    python scripts/ricerca_perdita.py --a-secco                  # plan and estimate, nothing runs
    python scripts/ricerca_perdita.py --catena                   # the whole chain
    python scripts/ricerca_perdita.py --catena --riprova-fallite # retry the failed runs
    python scripts/ricerca_perdita.py                            # search only, no queue wait
    python scripts/ricerca_perdita.py --a-secco --misura logs/norme_perdita_h_t0.json
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import Any

import psutil

from dwf.config import Config
from dwf.persistence import rimuovi_cartella
from dwf.provenienza import CHIAVE_PROVENIENZA, impronta_configurazione

ROOT = Path(__file__).resolve().parents[1]
FOLD = 94
BASE_NAME = "h_6h_prova_base40"
WINNER_NAME = "h_6h_prova_loss40"
RUNS_SUBDIR = "ricerca_perdita_h"
SATELLITE_TRIALS = ("h_6h_prova_sat40", "h_6h_prova_sat_aum40")
SATELLITE_QUEUE_LIST = "coda_sat"
TRIAL_C_QUEUE_LIST = "scripts\\coda_loss.txt"
TRIAL_C_QUEUE_NAME = "coda_loss"

# water_budget tolto (27/10): si soddisfa a vuoto sulle celle asciutte (quantita' non addestrata).
TERMS = ("spectral", "gradient", "tendency", "elevation_bias")
TARGET_QUOTAS = (0.03, 0.10, 0.30)
EDGE_STEP = {0.03: 0.01, 0.30: 1.0}
CONTINUATION_LEARNING_RATE = 3e-5
ROUND_ONE_SURVIVORS = 4
ROUND_TWO_EXTRA_EPOCHS = 2
EDGE_EPOCHS = 1 + ROUND_TWO_EXTRA_EPOCHS
NOISE_FLOOR = 0.001
METRIC_TOLERANCE = 0.01
MAX_FAILURES = 2
# Falls for lack of memory (the PC's commit, not the run) are retried apart from the attempts.
MAX_MEMORY_RETRIES = 6
MEMORY_RESUME_PERCENT = 85.0
MEMORY_WAIT_SECONDS = 3600.0
MEMORY_LOG_BYTES = 200_000
DEFAULT_MAX_HOURS = 24.0
DEFAULT_OVERHEAD_SECONDS = 180.0
FALLBACK_EPOCH_SECONDS = 2700.0
CONTROL_NAMES = ("control_a", "control_b")
# Same seed and data as every candidate: the paired reference; control_b only gives the noise.
REFERENCE_CONTROL = CONTROL_NAMES[0]
# A queue between two trials can look idle once: the end of a wait is confirmed after this.
QUEUE_CONFIRM_SECONDS = 60.0

# Jobs that must not overlap with an XPU launch of the search.
XPU_SCRIPTS = (
    "train_model.py",
    "rifinisci_modello.py",
    "valuta_per_quota.py",
    "misura_norme_perdita.py",
    "media_pesi_epoche.py",
)

# Readable metrics that may not worsen by more than METRIC_TOLERANCE (lower is better). The
# controls must have all of them; a candidate without one (missing, NaN, zero points) cannot win.
READABLE_METRICS = (
    "t2m_mae_celsius",
    "wind_speed_mae_m_s",
    "tcc_mae_percentage_points",
    "tp_brier",
    "tp_amount_mae_mm",
    "sf_fraction_mae",
    "sf_soglia_0",
    "sf_soglia_1",
    "sf_soglia_2",
)

MEASURE_RELATIVE_OUTPUT = Path("logs") / "norme_perdita_h_t0.json"
STATE_RELATIVE_PATH = Path("logs") / "ricerca_perdita_h.json"
STATE_VERSION = 1

_KEY_LINE = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z_][A-Za-z0-9_]*):(?P<rest>.*)$")
_CONFIG_ARGUMENT = re.compile(r'--config\s+(?P<path>"[^"]+"|\S+)')
# What the runs killed by the committed memory of the PC printed (27-31/10).
_MEMORY_SIGNATURE = re.compile(
    r"MemoryError|bad allocation|error code: <1455>|not enough memory|Unable to allocate"
    r"|Error allocating memory|Level Zero error occurred: 0x7000000[23]",
    re.IGNORECASE,
)
# Windows status codes (0xC0000005 and the like) are the exit codes of a process the system killed.
_SYSTEM_STATUS_CODE = 0xC0000000


class SearchError(RuntimeError):
    """The search cannot continue and needs the author."""


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    """Paths and numbers of one search. Defaults are the real project; tests override them."""

    root: Path = ROOT
    max_hours: float = DEFAULT_MAX_HOURS
    epoch_seconds: float | None = None
    measure_path: Path | None = None
    state_path: Path | None = None
    log_path: Path | None = None
    flags_dir: Path | None = None
    work_priority: str = "normal"
    poll_seconds: float = 60.0
    # 2 e non 4: il 27/10 con 4 worker la memoria impegnata e' arrivata al limite (A caduta due volte).
    workers: int = 2
    fold: int = FOLD
    python_xpu: Path | None = None
    python_cpu: Path | None = None
    # --riprova-fallite: failed runs get new attempts, a search ended without a winner resumes.
    riprova_fallite: bool = False

    def __post_init__(self) -> None:
        bench = Path(tempfile.gettempdir()) / "dwf_bench"
        if self.state_path is None:
            self.state_path = self.root / STATE_RELATIVE_PATH
        if self.log_path is None:
            self.log_path = bench / "ricerca_perdita.log"
        if self.flags_dir is None:
            self.flags_dir = bench / "supervisore"
        if self.python_xpu is None:
            self.python_xpu = self.root / ".venv-xpu" / "Scripts" / "python.exe"
        if self.python_cpu is None:
            self.python_cpu = self.root / ".venv-local" / "Scripts" / "python.exe"

    @property
    def explicit_measure(self) -> bool:
        return self.measure_path is not None

    @property
    def measure_file(self) -> Path:
        return self.measure_path or self.root / MEASURE_RELATIVE_OUTPUT

    @property
    def base_config(self) -> Path:
        return self.root / "configs" / f"{BASE_NAME}.yaml"

    @property
    def winner_config(self) -> Path:
        return self.root / "configs" / f"{WINNER_NAME}.yaml"

    @property
    def runs_dir(self) -> Path:
        return self.root / "models" / RUNS_SUBDIR

    @property
    def report_dir(self) -> Path:
        return self.root / "agent" / "research"

    @property
    def board_path(self) -> Path:
        """Small summary of the state for the status board (the full state grows with the runs)."""
        assert self.state_path is not None
        return self.state_path.with_name(f"{self.state_path.stem}_quadro.json")

    def fold_dir_of(self, model_name: str) -> Path:
        return self.root / "models" / model_name / f"fold_{self.fold:02d}"


# --------------------------------------------------------------------------- planning


@dataclass
class Candidate:
    """One arm of the search: a loss term at a weight, or a control (weight 0)."""

    name: str
    term: str | None
    quota: float | None
    weight: float
    seed_offset: int = 0
    origin: str = "grid"  # grid | edge | control
    parent: str | None = None
    target_epoch: int = 0
    status: str = "active"  # active | dropped | failed
    reason: str | None = None

    @property
    def is_control(self) -> bool:
        return self.origin == "control"


@dataclass(frozen=True)
class RunResult:
    epoch: int
    val_loss: float
    val_components: dict[str, float]
    seconds: float


@dataclass
class Score:
    name: str
    epoch: int
    val_loss: float
    contribution: float
    base_loss: float
    improvement: float
    metric_changes: dict[str, float] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    note: str | None = None


@dataclass
class Evaluation:
    epoch: int
    control_base: dict[str, float]
    reference: float
    noise: float
    threshold: float
    scores: dict[str, Score]


def quota_percent_label(quota: float) -> str:
    return f"q{round(quota * 100):03d}"


def round_weight(weight: float) -> float:
    return float(f"{weight:.4g}")


def median_quotas(measure: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Median over the measurement points of each term's quota of the guide gradient.

    Terms without a finite positive value are returned in the second mapping with the reason:
    their weight would be undefined.
    """
    points = measure.get("misure") or []
    quotas: dict[str, float] = {}
    skipped: dict[str, str] = {}
    for term in TERMS:
        values = []
        for point in points:
            value = (point.get("quote") or {}).get(term)
            if isinstance(value, int | float) and math.isfinite(value) and value > 0.0:
                values.append(float(value))
        if values:
            quotas[term] = statistics.median(values)
        else:
            skipped[term] = "no finite positive quota in the measurement"
    return quotas, skipped


def control_candidates() -> list[Candidate]:
    return [
        Candidate(name="control_a", term=None, quota=None, weight=0.0, origin="control"),
        Candidate(
            name="control_b", term=None, quota=None, weight=0.0, seed_offset=1, origin="control"
        ),
    ]


def make_candidate(
    term: str,
    quota: float,
    measured: float | None,
    *,
    origin: str = "grid",
    parent: str | None = None,
) -> Candidate:
    weight = round_weight(quota / measured) if measured else math.nan
    return Candidate(
        name=f"{term}_{quota_percent_label(quota)}",
        term=term,
        quota=quota,
        weight=weight,
        origin=origin,
        parent=parent,
    )


def plan_grid(quotas: Mapping[str, float | None]) -> list[Candidate]:
    """The 12 grid candidates; weights are NaN for terms without a measured quota."""
    return [
        make_candidate(term, quota, quotas.get(term))
        for term in TERMS
        if term in quotas
        for quota in TARGET_QUOTAS
    ]


def run_name(candidate: Candidate, epoch: int) -> str:
    return f"{candidate.name}_e{epoch}"


def yaml_number(value: float) -> str:
    """A float as a YAML 1.1 scalar PyYAML reads as a number (`3e-05` would stay a string)."""
    return format(Decimal(repr(float(value))), "f")


def set_yaml_scalars(text: str, edits: Mapping[tuple[str, ...], str]) -> str:
    """Replace scalar values addressed by nested mapping keys, leaving every other byte alone."""
    lines = text.splitlines(keepends=True)
    stack: list[tuple[int, str]] = []
    pending = dict(edits)
    for position, line in enumerate(lines):
        body = line.rstrip("\r\n")
        match = _KEY_LINE.match(body)
        if match is None:
            continue
        indent = len(match["indent"])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = (*(key for _, key in stack), match["key"])
        stack.append((indent, match["key"]))
        if path in pending:
            ending = line[len(body) :]
            lines[position] = f"{match['indent']}{match['key']}: {pending.pop(path)}{ending}"
    if pending:
        raise SearchError(f"keys not found in the base configuration: {sorted(pending)}")
    return "".join(lines)


def replace_header_comment(text: str, comment: str) -> str:
    """Replace the first comment line (or add one) keeping the file's line ending."""
    first, separator, rest = text.partition("\n")
    ending = "\r\n" if first.endswith("\r") else "\n"
    new_line = f"# {comment}{ending}"
    if first.startswith("#"):
        return new_line + rest if separator else new_line
    return new_line + text


def render_config(
    base_text: str,
    *,
    comment: str,
    models_subdir: str,
    artifacts_subdir: str,
    term: str | None = None,
    weight: float | None = None,
    continuation_epochs: int | None = None,
    seed: int | None = None,
) -> str:
    """Base configuration text with the search's edits.

    Without `continuation_epochs` only the weight, the output folders and the header change
    (trial C); with it the text becomes an extension of T0 (constant rate, EMA off, no early
    stop, `continuation_epochs` epochs in total).
    """
    edits: dict[tuple[str, ...], str] = {
        ("paths", "artifacts_subdir"): artifacts_subdir,
        ("paths", "models_subdir"): models_subdir,
    }
    if term is not None and weight is not None:
        edits[("training", "loss_weights", term)] = yaml_number(weight)
    if continuation_epochs is not None:
        edits[("training", "epochs")] = str(continuation_epochs)
        edits[("training", "learning_rate")] = yaml_number(CONTINUATION_LEARNING_RATE)
        edits[("training", "lr_schedule")] = "constant"
        edits[("training", "ema_decay")] = "0.0"
        edits[("training", "early_stopping_patience")] = "0"
    if seed is not None:
        edits[("training", "seed")] = str(seed)
    return replace_header_comment(set_yaml_scalars(base_text, edits), comment)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        flat: dict[str, Any] = {}
        for key, inner in value.items():
            flat.update(_flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def config_differences(first: Config, second: Config) -> dict[str, tuple[Any, Any]]:
    """Dotted paths whose value differs between two configurations (project root excluded)."""
    flat_first = _flatten(first.model_dump(mode="json", exclude={"project_root"}))
    flat_second = _flatten(second.model_dump(mode="json", exclude={"project_root"}))
    return {
        key: (flat_first.get(key), flat_second.get(key))
        for key in sorted(set(flat_first) | set(flat_second))
        if flat_first.get(key) != flat_second.get(key)
    }


# --------------------------------------------------------------------------- scoring


def term_contribution(components: Mapping[str, float], term: str | None, weight: float) -> float:
    """Part of the validation loss owed to the added term.

    `val_components` are unweighted per-variable components; the loss adds
    `weight * component` for each of them.
    """
    if term is None or not weight:
        return 0.0
    suffix = f"_{term}"
    return weight * sum(value for name, value in components.items() if name.endswith(suffix))


def _metric_value(components: Mapping[str, float], name: str) -> float | None:
    value = components.get(name)
    if value is None or not math.isfinite(value):
        return None
    count = components.get(f"{name}_count")
    if count is not None and count <= 0:
        return None
    return float(value)


def evaluate_epoch(
    results: Mapping[str, RunResult], candidates: Iterable[Candidate], epoch: int
) -> Evaluation | None:
    """Score every candidate with a result at `epoch` against control_a, its paired control.

    `results` maps candidate name to its result at `epoch`. control_a shares seed and data with
    every candidate; control_b (seed + 1) only gives the noise |a - b| / |a|. Returns None when a
    control is missing or unusable; a control without a readable metric is a SearchError.
    """
    candidates = list(candidates)
    controls = sorted(candidate.name for candidate in candidates if candidate.is_control)
    if controls != sorted(CONTROL_NAMES) or any(name not in results for name in CONTROL_NAMES):
        return None
    control_base = {name: results[name].val_loss for name in CONTROL_NAMES}
    reference = control_base[REFERENCE_CONTROL]
    if not all(math.isfinite(value) for value in control_base.values()) or reference == 0.0:
        return None
    # The loss can be negative (Gaussian NLL): relative changes are taken on its magnitude.
    scale = abs(reference)
    noise = abs(control_base[CONTROL_NAMES[0]] - control_base[CONTROL_NAMES[1]]) / scale
    reference_metrics: dict[str, float] = {}
    for name in CONTROL_NAMES:
        values = {
            metric: _metric_value(results[name].val_components, metric)
            for metric in READABLE_METRICS
        }
        missing = [metric for metric, value in values.items() if value is None]
        if missing:
            raise SearchError(
                f"{name} has no usable {', '.join(missing)} at epoch {epoch}: the metric gate "
                "needs every readable metric of the controls"
            )
        if name == REFERENCE_CONTROL:
            reference_metrics = {
                metric: value for metric, value in values.items() if value is not None
            }

    scores: dict[str, Score] = {}
    for candidate in candidates:
        result = results.get(candidate.name)
        if result is None or candidate.is_control:
            continue
        contribution = term_contribution(result.val_components, candidate.term, candidate.weight)
        note = None
        if candidate.weight and contribution == 0.0:
            note = "the term does not appear in the validation components"
        base_loss = result.val_loss - contribution
        score = Score(
            name=candidate.name,
            epoch=epoch,
            val_loss=result.val_loss,
            contribution=contribution,
            base_loss=base_loss,
            improvement=(reference - base_loss) / scale,
            note=note,
        )
        for metric, expected in reference_metrics.items():
            value = _metric_value(result.val_components, metric)
            if value is None:
                score.violations.append(f"{metric} not available")
                continue
            if abs(expected) < 1e-12:
                continue
            change = (value - expected) / abs(expected)
            score.metric_changes[metric] = change
            if change > METRIC_TOLERANCE:
                score.violations.append(f"{metric} +{change * 100:.2f}%")
        scores[candidate.name] = score
    for name in CONTROL_NAMES:
        scores[name] = Score(
            name=name,
            epoch=epoch,
            val_loss=results[name].val_loss,
            contribution=0.0,
            base_loss=control_base[name],
            improvement=(reference - control_base[name]) / scale,
        )
    return Evaluation(
        epoch=epoch,
        control_base=control_base,
        reference=reference,
        noise=noise,
        threshold=max(noise, NOISE_FLOOR),
        scores=scores,
    )


def rank_scores(evaluation: Evaluation, candidates: Mapping[str, Candidate]) -> list[Score]:
    """Non-control scores, best improvement first (smaller quota, then weight, on ties)."""
    ranked = [
        score
        for name, score in evaluation.scores.items()
        if not candidates[name].is_control and math.isfinite(score.improvement)
    ]
    return sorted(
        ranked,
        key=lambda score: (
            -score.improvement,
            candidates[score.name].quota or 0.0,
            candidates[score.name].weight,
            score.name,
        ),
    )


def choose_winner(
    evaluation: Evaluation, candidates: Mapping[str, Candidate], finalists: Iterable[str]
) -> tuple[str | None, str]:
    """Winner among `finalists` by the rule of the author (todo A14), with the reason."""
    allowed = set(finalists)
    ranked = [score for score in rank_scores(evaluation, candidates) if score.name in allowed]
    if not ranked:
        return None, "no candidate reached the last common epoch"
    best = ranked[0]
    clean = [score for score in ranked if not score.violations]
    wins = [score for score in clean if score.improvement > evaluation.threshold]
    if not wins:
        if best.improvement <= evaluation.threshold:
            return None, (
                f"best improvement over {REFERENCE_CONTROL} {best.improvement * 100:.3f}% "
                f"({best.name}) does not exceed the threshold {evaluation.threshold * 100:.3f}% "
                f"(noise |a - b| / |a| {evaluation.noise * 100:.3f}%, "
                f"floor {NOISE_FLOOR * 100:.1f}%)"
            )
        blocked = ", ".join(f"{score.name}: {'; '.join(score.violations)}" for score in ranked[:3])
        return None, (
            f"the candidates above the threshold worsen or lack a readable metric ({blocked})"
        )
    top = wins[0].improvement
    tied = [score for score in wins if top - score.improvement <= NOISE_FLOOR]
    chosen = min(
        tied,
        key=lambda score: (
            candidates[score.name].quota or 0.0,
            candidates[score.name].weight,
            score.name,
        ),
    )
    reason = (
        f"{chosen.name} improves the validation loss without the term by "
        f"{chosen.improvement * 100:.3f}% over {REFERENCE_CONTROL} "
        f"(threshold {evaluation.threshold * 100:.3f}%)"
    )
    if len(tied) > 1:
        reason += (
            f"; tie within {NOISE_FLOOR * 100:.1f}% with {len(tied) - 1} other(s), smallest quota"
        )
    return chosen.name, reason


def edge_candidates(
    evaluation: Evaluation, candidates: Mapping[str, Candidate], quotas: Mapping[str, float]
) -> list[tuple[Candidate, float]]:
    """Step beyond the grid for each term whose best candidate is on an edge and beats control_a.

    Returns the new candidates with the improvement of their parent, the priority they get.
    """
    found = []
    for term in TERMS:
        scores = [
            score
            for score in rank_scores(evaluation, candidates)
            if candidates[score.name].term == term and candidates[score.name].origin == "grid"
        ]
        if not scores or term not in quotas:
            continue
        best = scores[0]
        parent = candidates[best.name]
        beyond = EDGE_STEP.get(parent.quota) if parent.quota is not None else None
        if beyond is None or best.improvement <= 0.0:
            continue
        found.append(
            (
                make_candidate(term, beyond, quotas[term], origin="edge", parent=parent.name),
                best.improvement,
            )
        )
    return found


def select_round_two(
    survivors: list[tuple[Candidate, float]],
    edges: list[tuple[Candidate, float]],
    run_budget: int,
) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """Entrants of round 2 within `run_budget` runs (controls already reserved by the caller).

    A survivor costs its 2 extra epochs, an edge candidate 3 epochs (it starts from T0).
    Highest merit first, survivors before edges on ties; an arm that does not fit is skipped
    in favour of a cheaper one that does.
    """
    arms = [(candidate, merit, ROUND_TWO_EXTRA_EPOCHS, 0) for candidate, merit in survivors]
    arms += [(candidate, merit, EDGE_EPOCHS, 1) for candidate, merit in edges]
    arms.sort(key=lambda arm: (-arm[1], arm[3], arm[0].quota or 0.0, arm[0].name))
    chosen: list[Candidate] = []
    left: list[tuple[Candidate, str]] = []
    remaining = run_budget
    for candidate, _merit, cost, _kind in arms:
        if cost <= remaining:
            chosen.append(candidate)
            remaining -= cost
        else:
            left.append((candidate, "does not fit in the time cap"))
    return chosen, left


# --------------------------------------------------------------------------- processes


def list_processes() -> list[tuple[int, str]]:
    found = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        command = process.info.get("cmdline") or []
        found.append((int(process.info["pid"]), " ".join(command)))
    return found


def xpu_jobs(processes: Iterable[tuple[int, str]], ignore_pid: int) -> list[tuple[int, str]]:
    """Python processes running a script that needs the XPU (or the CPU evaluation of a run)."""
    jobs = []
    for pid, command in processes:
        lowered = command.lower()
        if pid != ignore_pid and "python" in lowered and any(s in lowered for s in XPU_SCRIPTS):
            jobs.append((pid, command))
    return jobs


def queue_alive(processes: Iterable[tuple[int, str]], list_name: str) -> bool:
    """A `coda_prove.ps1` serving the list `list_name`, or a helper that starts it with it."""
    for _pid, command in processes:
        lowered = command.lower()
        if "coda_prove.ps1" in lowered and list_name in lowered:
            return True
    return False


def satellite_queue_alive(processes: Iterable[tuple[int, str]]) -> bool:
    """The satellite queue, or the helper that evaluates the final and then starts it."""
    return queue_alive(processes, SATELLITE_QUEUE_LIST)


def run_training_alive(processes: Iterable[tuple[int, str]], config: Path) -> bool:
    """A `train_model.py` with `config` as `--config` (an `--estendi-da` source does not count)."""
    wanted = config.name.lower()
    for _pid, command in processes:
        lowered = command.lower()
        if "python" not in lowered or "train_model.py" not in lowered:
            continue
        for match in _CONFIG_ARGUMENT.finditer(lowered):
            if PureWindowsPath(match["path"].strip('"')).name == wanted:
                return True
    return False


def training_alive(processes: Iterable[tuple[int, str]], config_name: str) -> bool:
    for _pid, command in processes:
        lowered = command.lower()
        runs_training = "train_model.py" in lowered or "rifinisci_modello.py" in lowered
        if "python" in lowered and f"{config_name}.yaml" in lowered and runs_training:
            return True
    return False


def satellite_trials(settings: Settings) -> list[str]:
    """Trials served by the satellite queue, in order (`scripts/coda_sat.txt`)."""
    path = settings.root / "scripts" / f"{SATELLITE_QUEUE_LIST}.txt"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return list(SATELLITE_TRIALS)
    names = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    return names or list(SATELLITE_TRIALS)


def trial_status(settings: Settings, name: str) -> str:
    """done | stopped | abandoned | pending | missing, as the queue and the board see a trial.

    `stopped` is a run the author stopped on purpose: `fermata_<name>.txt` in the flags folder
    (`Fermata` in supervisore.ps1); the board counts it as done.
    """
    if not (settings.root / "configs" / f"{name}.yaml").exists():
        return "missing"
    latest = settings.fold_dir_of(name) / "latest" / "metadata.json"
    try:
        if latest.exists() and json.loads(latest.read_text(encoding="utf-8")).get("completed"):
            return "done"
    except (OSError, ValueError):
        pass
    assert settings.flags_dir is not None
    if (settings.flags_dir / f"fermata_{name}.txt").exists():
        return "stopped"
    failures_file = settings.flags_dir / f"coda_{name}.fallimenti"
    try:
        failures = int(failures_file.read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        failures = 0
    return "abandoned" if failures >= MAX_FAILURES else "pending"


def wait_blockers(
    settings: Settings,
    processes: list[tuple[int, str]],
    names: Iterable[str] | None = None,
    list_name: str = SATELLITE_QUEUE_LIST,
    label: str = "the satellite queue",
) -> list[str]:
    """Reasons the chain must keep waiting; empty when the queue and its trials are over.

    By default the satellite queue and its trials; trial C passes its name and its list.
    """
    reasons = []
    alive = queue_alive(processes, list_name)
    if alive:
        reasons.append(f"{label} is alive")
    for name in satellite_trials(settings) if names is None else names:
        status = trial_status(settings, name)
        if training_alive(processes, name):
            reasons.append(f"{name} is training")
        elif status == "pending":
            reasons.append(
                f"{name} is waiting in the queue"
                if alive
                else f"{name} is not finished and the queue is not alive"
            )
    return reasons


def _retry_while_locked(action: Callable[[], object]) -> None:
    """Run `action`, retrying for ~3 s: OneDrive or an antivirus can hold a file for a moment."""
    for attempt in range(6):
        try:
            action()
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.5)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    _retry_while_locked(lambda: os.replace(temporary, path))


def _clean(value: Any) -> Any:
    """JSON without NaN/inf: a missing weight or metric becomes null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(inner) for key, inner in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(inner) for inner in value]
    return value


def launch_process(
    argv: list[str], log_path: Path, cwd: Path, heartbeat: Callable[[], None]
) -> int:
    """Run a child to completion, appending its output to `log_path`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with log_path.open("ab") as log:
        process = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ticks = 0
            while True:
                try:
                    return process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    ticks += 1
                    # Every 5 minutes: the state file lives in a OneDrive folder.
                    if ticks % 10 == 0:
                        try:
                            heartbeat()
                        except OSError as error:
                            # A state file held by OneDrive must not kill the child.
                            with contextlib.suppress(OSError, ValueError):
                                print(f"WARNING: heartbeat not written: {error}", file=sys.stderr)
        except BaseException:
            kill_tree(process.pid)
            raise


def _is_search_process(pid: int) -> bool:
    """True when `pid` is alive and runs this script (a stale lock may hold a reused pid)."""
    try:
        return "ricerca_perdita" in " ".join(psutil.Process(pid).cmdline())
    except psutil.Error:
        return False


def kill_tree(pid: int) -> None:
    """Kill a process and its children: the venv `python.exe` is a launcher of the real one."""
    try:
        parent = psutil.Process(pid)
        victims = [*parent.children(recursive=True), parent]
    except psutil.Error:
        return
    for victim in victims:
        with contextlib.suppress(psutil.Error):
            victim.kill()


class _PerformanceInformation(ctypes.Structure):
    """PERFORMANCE_INFORMATION of psapi `GetPerformanceInfo` (sizes in pages)."""

    _fields_ = (
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    )


def committed_memory_percent() -> float:
    """Committed memory in percent of the commit limit (error 1455); the RAM in use elsewhere."""
    if os.name == "nt":
        info = _PerformanceInformation()
        info.cb = ctypes.sizeof(info)
        with contextlib.suppress(OSError, AttributeError):
            psapi = ctypes.WinDLL("psapi")
            if psapi.GetPerformanceInfo(ctypes.byref(info), info.cb) and info.CommitLimit:
                return 100.0 * info.CommitTotal / info.CommitLimit
    return float(psutil.virtual_memory().percent)


def read_log_since(path: Path, offset: int, limit: int = MEMORY_LOG_BYTES) -> str:
    """What was appended to `path` after `offset`, at most its last `limit` bytes."""
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            start = offset if offset <= size else 0
            handle.seek(max(start, size - limit))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def is_memory_failure(code: int, output: str) -> bool:
    """A child that fell for lack of memory or was killed by the system, not for a defect."""
    killed = code < 0 or code >= _SYSTEM_STATUS_CODE
    return killed or _MEMORY_SIGNATURE.search(output) is not None


# --------------------------------------------------------------------------- the search


class Search:
    """State machine of the search. Every transition is written to the state file."""

    def __init__(
        self,
        settings: Settings,
        *,
        chain: bool = False,
        launch: Callable[[list[str], Path], int] | None = None,
        processes: Callable[[], list[tuple[int, str]]] = list_processes,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = datetime.now,
        verify: Callable[[Path], tuple[bool, str]] | None = None,
        start_queue: Callable[[], None] | None = None,
        memory: Callable[[], float] = committed_memory_percent,
    ) -> None:
        self.settings = settings
        self.chain = chain
        self._launch = launch or (
            lambda argv, log: launch_process(argv, log, settings.root, self._heartbeat)
        )
        self._processes = processes
        self._sleep = sleep
        self._now = now
        self._verify = verify or self._verify_winner_config
        self._start_queue = start_queue or self._start_trial_c_queue
        self._memory = memory
        self._priority_raised = False
        self.state: dict[str, Any] = {}
        self.candidates: dict[str, Candidate] = {}
        self._results: dict[tuple[str, int], RunResult] = {}
        self._fingerprints: dict[tuple[str, int], str] = {}
        self._base_config_cache: Config | None = None
        self.first_epoch = 0
        self.base_seed = 0
        self.base_epoch_seconds = settings.epoch_seconds or FALLBACK_EPOCH_SECONDS
        self._last_log_line = ""

    # ---- logging and state

    def log(self, message: str) -> None:
        line = f"{self._now():%Y-%m-%d %H:%M:%S}  {message}"
        # A hidden process may have no usable console: the log file is what counts.
        with contextlib.suppress(UnicodeEncodeError, OSError, ValueError):
            print(line, flush=True)
        assert self.settings.log_path is not None
        self.settings.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.settings.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def save(self) -> None:
        status = self.state["status"]
        status["updated"] = self._now().isoformat(timespec="seconds")
        remaining = self._remaining_seconds()
        status["remaining_seconds"] = remaining
        # While waiting for the queue the end depends on when the queue finishes: the board adds it.
        status["estimated_end"] = (
            None
            if remaining is None or status.get("phase") == "waiting"
            else (self._now() + timedelta(seconds=remaining)).isoformat(timespec="seconds")
        )
        self.state["candidates"] = [asdict(candidate) for candidate in self.candidates.values()]
        assert self.settings.state_path is not None
        write_json_atomic(self.settings.state_path, _clean(self.state))
        write_json_atomic(self.settings.board_path, _clean(self._board_summary()))

    def _board_summary(self) -> dict[str, Any]:
        decision = self.state.get("decision") or {}
        measurement = self.state.get("measurement") or {}
        round_two = self.state.get("round_two") or {}
        return {
            "status": self.state["status"],
            "ifs_evaluations": {
                name: record.get("status")
                for name, record in (self.state.get("ifs_evaluations") or {}).items()
            },
            "quotas": measurement.get("quotas"),
            "round_two": {
                "final_epoch": round_two.get("final_epoch"),
                "entrants": round_two.get("entrants"),
            },
            "decision": {
                key: decision.get(key)
                for key in ("winner", "reason", "epoch", "noise", "threshold", "report")
            },
        }

    def _heartbeat(self) -> None:
        if self.state:
            self._save_or_warn()

    def _save_or_warn(self) -> None:
        """Write the state; a file OneDrive keeps held is logged, not raised (a child may run)."""
        try:
            self.save()
        except OSError as error:
            self.log(f"WARNING: state not written ({error})")

    def set_status(self, **changes: Any) -> None:
        self.state["status"].update(changes)
        self.save()

    def _load_or_create_state(self) -> None:
        path = self.settings.state_path
        assert path is not None
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise SearchError(f"unreadable state file {path}: {error}") from error
            if loaded.get("version") != STATE_VERSION:
                raise SearchError(f"state file {path} has another version")
            self.state = loaded
            self.candidates = {item["name"]: Candidate(**item) for item in loaded["candidates"]}
            if self.settings.riprova_fallite:
                self._retry_all_failures()
            if self.state["status"].get("phase") == "error":
                self.state["status"].update(phase="starting", outcome=None, error=None)
            if not self._outcome_known():
                self._retry_failed_runs()
            return
        self.state = {
            "version": STATE_VERSION,
            "created": self._now().isoformat(timespec="seconds"),
            "settings": {
                "max_hours": self.settings.max_hours,
                "fold": self.settings.fold,
                "continuation_learning_rate": CONTINUATION_LEARNING_RATE,
                "target_quotas": list(TARGET_QUOTAS),
                "base_config": BASE_NAME,
            },
            "status": {
                "phase": "starting",
                "detail": "",
                "round": 0,
                "current_run": None,
                "run_index": 0,
                "run_total": 0,
                "estimated_end": None,
                "remaining_seconds": None,
                "outcome": None,
                "failed_runs": [],
                "warnings": [],
                "error": None,
                "updated": None,
            },
            "ifs_evaluations": {},
            "measurement": None,
            "runs": {},
            "round_two": None,
            "evaluations": {},
            "decision": None,
            "candidates": [],
        }

    # ---- base run

    def _retry_failed_runs(self) -> None:
        """A restart is the author's decision: failed runs that can still count are retried."""
        round_two = self.state.get("round_two")
        # Once round 2 is planned, a candidate that failed in round 1 cannot reach the decision.
        final_epoch = None if round_two is None else round_two["final_epoch"]
        retried = {
            candidate.name
            for candidate in self.candidates.values()
            if candidate.status == "failed"
            and (final_epoch is None or candidate.target_epoch >= final_epoch)
        }
        for name in retried:
            self.candidates[name].status, self.candidates[name].reason = "active", None
        for record in self.state["runs"].values():
            if record.get("status") == "failed" and record.get("candidate") in retried:
                record.update(status="pending", failures=0, memory_retries=0)
        self.state["status"]["failed_runs"] = [
            name
            for name in self.state["status"]["failed_runs"]
            if self.state["runs"].get(name, {}).get("candidate") not in retried
        ]

    def _retry_all_failures(self) -> None:
        """`--riprova-fallite`: every failed run starts again and an ended search resumes.

        Round-1 failures too once round 2 is planned: they join it as late entrants. Refused
        after a winner, since trial C may already be running.
        """
        status = self.state["status"]
        if status.get("outcome") == "winner":
            message = "--riprova-fallite refused: the search has a winner (trial C may be running)"
            self.log(f"ERROR: {message}")
            raise SearchError(message)
        runs = sorted(
            name
            for name, record in self.state["runs"].items()
            if record.get("status") == "failed"
            or (record.get("status") != "done" and record.get("failures", 0) >= MAX_FAILURES)
        )
        candidates = sorted(
            name for name, candidate in self.candidates.items() if candidate.status == "failed"
        )
        if not runs and not candidates:
            self.log("--riprova-fallite: no failed run or candidate, nothing to reset")
            return
        for name in runs:
            self.state["runs"][name].update(status="pending", failures=0, memory_retries=0)
        for name in candidates:
            self.candidates[name].status, self.candidates[name].reason = "active", None
        status["failed_runs"] = []
        ended = status.get("outcome") == "no_winner" or status.get("phase") == "error"
        if ended:
            status.update(phase="starting", outcome=None, error=None, detail="")
            self.state["decision"] = None
        self.log(
            f"--riprova-fallite: reset run(s) {', '.join(runs) or '-'}; candidate(s) "
            f"{', '.join(candidates) or '-'}" + ("; the ended search resumes" if ended else "")
        )

    def _read_base(self) -> None:
        base_state_path = self.settings.fold_dir_of(BASE_NAME) / "latest" / "training_state.json"
        try:
            base = json.loads(base_state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SearchError(f"cannot read the T0 snapshot {base_state_path}: {error}") from error
        if not base.get("completed"):
            raise SearchError("T0 is not completed: extensions need its final snapshot")
        self.first_epoch = int(base["epoch"]) + 1
        seconds = [
            float(record["seconds"]) for record in base.get("history", []) if record.get("seconds")
        ]
        if self.settings.epoch_seconds is None and seconds:
            self.base_epoch_seconds = statistics.median(seconds)
        self.base_seed = self._base_config().training.seed

    def _base_config(self) -> Config:
        if self._base_config_cache is None:
            self._base_config_cache = Config.load(
                self.settings.base_config, project_root=self.settings.root
            )
        return self._base_config_cache

    # ---- run bookkeeping

    def config_path(self, candidate: Candidate, epoch: int) -> Path:
        return self.settings.runs_dir / f"{run_name(candidate, epoch)}.yaml"

    def fold_dir_of_run(self, candidate: Candidate, epoch: int) -> Path:
        return (
            self.settings.runs_dir / run_name(candidate, epoch) / f"fold_{self.settings.fold:02d}"
        )

    def source_config(self, candidate: Candidate, epoch: int) -> Path:
        if epoch == self.first_epoch:
            return self.settings.base_config
        return self.config_path(candidate, epoch - 1)

    def _record(self, candidate: Candidate, epoch: int) -> dict[str, Any]:
        runs = self.state["runs"]
        return runs.setdefault(
            run_name(candidate, epoch),
            {
                "candidate": candidate.name,
                "epoch": epoch,
                "status": "pending",
                "failures": 0,
                "memory_retries": 0,
                "wall_seconds": None,
                "result": None,
            },
        )

    def _run_config_text(self, candidate: Candidate, epoch: int) -> str:
        base_text = self.settings.base_config.read_bytes().decode("utf-8")
        name = run_name(candidate, epoch)
        term_text = (
            f"{candidate.term} {candidate.weight:g}" if candidate.term else "no term (control)"
        )
        return render_config(
            base_text,
            comment=(
                f"Loss-term search (todo A14), run {name}: T0 extended to epoch {epoch}, "
                f"{term_text}; generated by scripts/ricerca_perdita.py."
            ),
            models_subdir=f"{RUNS_SUBDIR}/{name}",
            artifacts_subdir=f"artifacts_{RUNS_SUBDIR}_{name}",
            term=candidate.term,
            weight=candidate.weight if candidate.term else None,
            continuation_epochs=epoch + 1,
            seed=self.base_seed + candidate.seed_offset if candidate.seed_offset else None,
        )

    def expected_fingerprint(self, candidate: Candidate, epoch: int) -> str:
        """Fingerprint `train_model.py` records for the run config the search writes now."""
        key = (candidate.name, epoch)
        if key not in self._fingerprints:
            # Through a file and `Config.load`, as `train_model.py` reads it.
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"{run_name(candidate, epoch)}.yaml"
                path.write_bytes(self._run_config_text(candidate, epoch).encode("utf-8"))
                config = Config.load(path, project_root=self.settings.root)
            self._fingerprints[key] = impronta_configurazione(config)
        return self._fingerprints[key]

    def write_run_config(self, candidate: Candidate, epoch: int) -> Path:
        text = self._run_config_text(candidate, epoch)
        path = self.config_path(candidate, epoch)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        expected = {
            "paths.artifacts_subdir",
            "paths.models_subdir",
            "training.epochs",
            "training.learning_rate",
            "training.lr_schedule",
            "training.ema_decay",
            "training.early_stopping_patience",
        }
        if candidate.term and candidate.weight:
            expected.add(f"training.loss_weights.{candidate.term}")
        if candidate.seed_offset:
            expected.add("training.seed")
        written = Config.load(path, project_root=self.settings.root)
        found = set(config_differences(self._base_config(), written))
        if found != expected:
            raise SearchError(
                f"{path.name} differs from T0 in unexpected ways: "
                f"{sorted(found ^ expected)} (expected {sorted(expected)})"
            )
        self._fingerprints.setdefault(
            (candidate.name, epoch), impronta_configurazione(written)
        )
        return path

    def _finished_run(
        self, candidate: Candidate, epoch: int
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Metadata and history record of a run folder finished at `epoch`, any configuration."""
        folder = self.fold_dir_of_run(candidate, epoch) / "latest"
        try:
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            snapshot = json.loads((folder / "training_state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not metadata.get("completed") or metadata.get("epoch") != epoch:
            return None
        if snapshot.get("epoch") != epoch:
            return None
        record = next(
            (item for item in snapshot.get("history", []) if item.get("epoch") == epoch), None
        )
        return None if record is None else (metadata, record)

    def read_result(self, candidate: Candidate, epoch: int) -> RunResult | None:
        """Result of a finished run, from its own folder (the disk is the source of truth).

        A run finished with another configuration (an older search, another weight) is stale:
        its fingerprint differs from the run config the search writes now.
        """
        cache_key = (candidate.name, epoch)
        if cache_key in self._results:
            return self._results[cache_key]
        finished = self._finished_run(candidate, epoch)
        if finished is None:
            return None
        metadata, record = finished
        provenance = metadata.get(CHIAVE_PROVENIENZA)
        fingerprint = (
            provenance.get("impronta_configurazione") if isinstance(provenance, dict) else None
        )
        if fingerprint != self.expected_fingerprint(candidate, epoch):
            return None
        result = RunResult(
            epoch=epoch,
            val_loss=float(record["val_loss"]),
            val_components={name: float(value) for name, value in record["val_components"].items()},
            seconds=float(record["seconds"]),
        )
        self._results[cache_key] = result
        return result

    def prune_weights(self, candidate: Candidate, epoch: int) -> None:
        """Delete the heavy files of a run, keeping its history and metrics (best effort)."""
        folder = self.fold_dir_of_run(candidate, epoch)
        if not folder.exists():
            return
        for target in (
            folder / "weights.npz",
            folder / "latest" / "weights.npz",
            folder / "latest" / "training_state.npz",
            folder / "epoche",
        ):
            if target.exists():
                self._delete_best_effort(target)

    def _delete_best_effort(self, path: Path) -> None:
        try:
            _retry_while_locked(
                lambda: rimuovi_cartella(path) if path.is_dir() else _remove_file(path)
            )
        except OSError as error:
            # Pruning only saves disk: a file OneDrive keeps held must not stop the chain.
            self.log(f"WARNING: could not delete {path}: {error}")

    def _clear_partial(self, candidate: Candidate, epoch: int) -> None:
        """Free the folder of a run about to start, once no process uses it.

        What an interrupted attempt left is removed; a run finished with another configuration
        is moved aside (`train_model.py` would refuse the folder, its results stay readable).
        """
        folder = self.fold_dir_of_run(candidate, epoch)
        if not folder.exists() or self.read_result(candidate, epoch) is not None:
            return
        name = run_name(candidate, epoch)
        try:
            if self._finished_run(candidate, epoch) is None:
                self.log(f"removing the partial folder of {name}")
                _retry_while_locked(lambda: rimuovi_cartella(folder))
            else:
                aside = folder.with_name(f"{folder.name}_superata_{self._now():%Y%m%d_%H%M%S}")
                self.log(f"{name} was finished with another configuration: moved to {aside}")
                _retry_while_locked(lambda: folder.rename(aside))
        except OSError as error:
            raise SearchError(f"cannot free the folder of {name}: {error}") from error

    # ---- XPU launches

    def _raise_priority(self) -> None:
        if self._priority_raised or self.settings.work_priority != "normal":
            return
        self._priority_raised = True
        try:
            process = psutil.Process()
            if process.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS:
                process.nice(psutil.NORMAL_PRIORITY_CLASS)
                self.log("priority raised to Normal for the XPU phases (children inherit it)")
        except (psutil.Error, AttributeError, ValueError) as error:
            self.log(f"could not change the priority: {error}")

    def _wait_for_xpu(self) -> None:
        announced = False
        waited = 0.0
        while True:
            jobs = xpu_jobs(self._processes(), os.getpid())
            if not jobs:
                return
            summary = ", ".join(f"{pid}" for pid, _command in jobs)
            if not announced or waited >= 1800:
                self.log(f"waiting for the XPU: busy with process(es) {summary}")
                announced, waited = True, 0.0
            self.state["status"]["detail"] = f"waiting for the XPU (processes {summary})"
            self._save_or_warn()
            self._sleep(self.settings.poll_seconds)
            waited += self.settings.poll_seconds

    def _train_command(self, candidate: Candidate, epoch: int) -> list[str]:
        root = self.settings.root
        config = os.path.relpath(self.config_path(candidate, epoch), root)
        source = os.path.relpath(self.source_config(candidate, epoch), root)
        return [
            str(self.settings.python_xpu),
            "-u",
            str(Path("scripts") / "train_model.py"),
            "--config",
            config,
            "--fold",
            str(self.settings.fold),
            "--device",
            "xpu",
            "--num-workers",
            str(self.settings.workers),
            "--estendi-da",
            source,
        ]

    def ensure_run(self, candidate: Candidate, epoch: int) -> bool:
        """Make sure the run for `candidate` at `epoch` is finished; False if it gave up."""
        name = run_name(candidate, epoch)
        record = self._record(candidate, epoch)
        while True:
            result = self.read_result(candidate, epoch)
            if result is not None:
                record.update(status="done", result=asdict(result))
                self.save()
                return True
            if record["failures"] >= MAX_FAILURES:
                record["status"] = "failed"
                if name not in self.state["status"]["failed_runs"]:
                    self.state["status"]["failed_runs"].append(name)
                self.save()
                return False
            if epoch > self.first_epoch and self.read_result(candidate, epoch - 1) is None:
                raise SearchError(
                    f"{name} needs {run_name(candidate, epoch - 1)}, which is missing"
                )
            # After a restart the training of an earlier chain may still own the folder: wait
            # for the XPU and look again before touching anything.
            self._wait_for_xpu()
            if self.read_result(candidate, epoch) is not None:
                continue
            if run_training_alive(self._processes(), self.config_path(candidate, epoch)):
                self._sleep(self.settings.poll_seconds)
                continue
            self.write_run_config(candidate, epoch)
            self._clear_partial(candidate, epoch)
            self._raise_priority()
            self.set_status(current_run=name, detail="training")
            self.log(f"launching {name}")
            started = time.monotonic()
            code, lack_of_memory = self._attempt(
                self._train_command(candidate, epoch), self._run_log(name)
            )
            wall = time.monotonic() - started
            result = self.read_result(candidate, epoch)
            if code == 0 and result is not None:
                record.update(status="done", result=asdict(result), wall_seconds=wall)
                self.log(
                    f"{name} finished in {wall / 60:.1f} min, validation {result.val_loss:.4f}"
                )
                if epoch > self.first_epoch:
                    self.prune_weights(candidate, epoch - 1)
                self.save()
                return True
            retries = record.get("memory_retries", 0)
            if lack_of_memory and retries < MAX_MEMORY_RETRIES:
                record["memory_retries"] = retries + 1
                self._wait_for_memory(name, code, retries + 1)
                continue
            record["failures"] += 1
            self.log(f"{name} failed (exit {code}), failure {record['failures']} of {MAX_FAILURES}")
            self.save()

    def _attempt(self, argv: list[str], log_path: Path) -> tuple[int, bool]:
        """Launch a child once: its exit code and whether it fell for lack of memory.

        Only what this attempt appends to the log is read: earlier attempts share the file.
        """
        try:
            offset = log_path.stat().st_size
        except OSError:
            offset = 0
        code = self._launch(argv, log_path)
        return code, code != 0 and is_memory_failure(code, read_log_since(log_path, offset))

    def _wait_for_memory(self, name: str, code: int, retry: int) -> None:
        """Before a retry, wait (an hour at most) for the committed memory to come down."""
        self.log(
            f"{name} fell for lack of memory (exit {code}), retry {retry} of "
            f"{MAX_MEMORY_RETRIES}: waiting for committed memory below {MEMORY_RESUME_PERCENT:g}%"
        )
        self.state["status"]["detail"] = (
            f"waiting for committed memory below {MEMORY_RESUME_PERCENT:g}% to retry {name}"
        )
        self._save_or_warn()
        waited = 0.0
        percent = self._memory()
        while percent >= MEMORY_RESUME_PERCENT and waited < MEMORY_WAIT_SECONDS:
            self._sleep(self.settings.poll_seconds)
            waited += self.settings.poll_seconds
            percent = self._memory()
        anyway = " anyway" if percent >= MEMORY_RESUME_PERCENT else ""
        self.log(
            f"committed memory {percent:.0f}% after {waited / 60:.0f} min: retrying {name}{anyway}"
        )

    def _run_log(self, name: str) -> Path:
        assert self.settings.log_path is not None
        return self.settings.log_path.parent / "ricerca_perdita" / f"{name}.log"

    # ---- time estimates

    def seconds_per_run(self) -> float:
        walls = [
            record["wall_seconds"]
            for record in self.state["runs"].values()
            if record.get("status") == "done" and record.get("wall_seconds")
        ]
        if len(walls) >= 2:
            return float(statistics.median(walls))
        return self.base_epoch_seconds + DEFAULT_OVERHEAD_SECONDS

    def _used_seconds(self) -> float:
        return float(
            sum(
                record["wall_seconds"]
                for record in self.state["runs"].values()
                if record.get("status") == "done" and record.get("wall_seconds")
            )
        )

    def _pending_runs(self) -> int:
        projected_round_two = (ROUND_ONE_SURVIVORS + len(CONTROL_NAMES)) * ROUND_TWO_EXTRA_EPOCHS
        if not self.candidates:
            return len(CONTROL_NAMES) + len(TERMS) * len(TARGET_QUOTAS) + projected_round_two
        pending = 0
        for candidate in self.candidates.values():
            if candidate.status != "active":
                continue
            for epoch in range(self.first_epoch, candidate.target_epoch + 1):
                record = self.state["runs"].get(run_name(candidate, epoch))
                if record is None or record.get("status") != "done":
                    pending += 1
        if self.state.get("round_two") is None:
            pending += projected_round_two
        return pending

    def _remaining_seconds(self) -> float | None:
        """Estimated time still needed by the search itself (not the measurement or the queue)."""
        if self.state["status"].get("outcome") or self.state["status"].get("phase") == "done":
            return None
        return self._pending_runs() * self.seconds_per_run()

    # ---- phases

    def run(self) -> int:
        """Run the chain or the search; exit code 0 when the search ended (winner or not)."""
        with self._exclusive():
            self._load_or_create_state()
            try:
                self._read_base()
                if self.chain and not self._outcome_known():
                    self._wait_for_queue()
                    self._ifs_evaluations()
                if not self._outcome_known():
                    self._ensure_measurement()
                    self._plan()
                    self._run_round_one()
                    self._plan_round_two()
                    self._run_round_two()
                    self._decide()
                    self._finalize()
                if self.chain:
                    self._trial_c()
            except SearchError as error:
                self.log(f"ERROR: {error}")
                self.state["status"].update(phase="error", outcome="error", error=str(error))
                self.save()
                return 1
        return 0

    def _outcome_known(self) -> bool:
        """The search has ended, with a winner or not (the trial C phases may follow)."""
        return self.state["status"].get("outcome") in ("winner", "no_winner")

    @contextmanager
    def _exclusive(self) -> Any:
        assert self.settings.state_path is not None
        lock = self.settings.state_path.with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            text = lock.read_text(encoding="utf-8").strip()
            # After a reboot the stale pid may belong to an unrelated process: check the script.
            if text.isdigit() and int(text) != os.getpid() and _is_search_process(int(text)):
                raise SearchError(f"another search (pid {text}) is already running")
        lock.write_text(str(os.getpid()), encoding="utf-8")
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)

    def _wait_for_queue(
        self,
        blockers: Callable[[list[tuple[int, str]]], list[str]] | None = None,
        *,
        phase: str = "waiting",
        over: str = "the satellite phase is over: starting the chain",
    ) -> None:
        """Wait until `blockers` (default: the satellite queue) is empty on two checks in a row.

        The two checks are at least QUEUE_CONFIRM_SECONDS apart: a queue between two trials or
        restarted by the supervisor can look idle for a moment.
        """
        if blockers is None:
            blockers = partial(wait_blockers, self.settings)
        last_reasons: list[str] | None = None
        since_log = 0.0
        since_save = 0.0
        clear_once = False
        while True:
            reasons = blockers(self._processes())
            if not reasons:
                if clear_once:
                    self.log(over)
                    return
                clear_once = True
                self._sleep(max(self.settings.poll_seconds, QUEUE_CONFIRM_SECONDS))
                continue
            clear_once = False
            changed = reasons != last_reasons
            if changed or since_log >= 1800:
                self.log("waiting: " + "; ".join(reasons))
                last_reasons, since_log = reasons, 0.0
            self.state["status"].update(phase=phase, detail="; ".join(reasons))
            # The state file lives in a OneDrive folder: write when it changes or every 10 minutes.
            if changed or since_save >= 600:
                self._save_or_warn()
                since_save = 0.0
            self._sleep(self.settings.poll_seconds)
            since_log += self.settings.poll_seconds
            since_save += self.settings.poll_seconds

    def ifs_evaluation_command(self, name: str) -> list[str]:
        return [
            str(self.settings.python_cpu),
            "-u",
            str(Path("scripts") / "valuta_per_quota.py"),
            "--config",
            str(Path("configs") / f"{BASE_NAME}.yaml"),
            "--config",
            str(Path("configs") / f"{name}.yaml"),
            "--ingressi-ifs",
            "--threads",
            "4",
        ]

    def ifs_evaluation_flag(self, name: str) -> Path:
        assert self.settings.flags_dir is not None
        return self.settings.flags_dir / f"valuta_ifs_{name}.ok"

    def _ifs_evaluations(
        self, names: list[str] | None = None, phase: str = "ifs_evaluation"
    ) -> None:
        """IFS-input evaluation of each trial against T0, one after the other on the CPU.

        By default the satellite trials, here after their queue: during a training the RAM is not
        enough. A failure is a warning on the board, not a stop: the loss search does not depend
        on it. Every start of the chain gives a failed evaluation two new attempts.
        """
        records = self.state.setdefault("ifs_evaluations", {})
        names = satellite_trials(self.settings) if names is None else names
        warnings = self.state["status"]["warnings"]
        assert self.settings.log_path is not None
        for index, name in enumerate(names, start=1):
            record = records.setdefault(name, {"status": "pending", "failures": 0})
            status = trial_status(self.settings, name)
            log_path = self.settings.log_path.parent / f"valuta_ifs_{name}.log"
            warning = f"IFS-input evaluation of {name} failed twice (log {log_path})"
            if self.ifs_evaluation_flag(name).exists():
                record["status"] = "done"
                if warning in warnings:
                    warnings.remove(warning)
                continue
            if status not in ("done", "stopped"):
                record.update(status="skipped", reason=f"trial {status}")
                continue
            if not (self.settings.fold_dir_of(name) / "weights.npz").exists():
                record.update(status="skipped", reason="no weights")
                continue
            record.update(status="pending", failures=0)
            while record["status"] == "pending":
                self.set_status(
                    phase=phase,
                    current_run=f"valuta_ifs_{name}",
                    run_index=index,
                    run_total=len(names),
                    detail="",
                )
                self._wait_for_xpu()
                self._raise_priority()
                self.log(f"launching the IFS-input evaluation of {name}")
                code = self._launch(self.ifs_evaluation_command(name), log_path)
                if code == 0:
                    flag = self.ifs_evaluation_flag(name)
                    flag.parent.mkdir(parents=True, exist_ok=True)
                    flag.write_text(self._now().isoformat(timespec="seconds"), encoding="utf-8")
                    record["status"] = "done"
                    if warning in warnings:
                        warnings.remove(warning)
                    self.log(f"IFS-input evaluation of {name} finished")
                    continue
                record["failures"] += 1
                self.log(f"IFS-input evaluation of {name} failed (exit {code})")
                if record["failures"] >= MAX_FAILURES:
                    record["status"] = "failed"
                    if warning not in warnings:
                        warnings.append(warning)
                self.save()
            self.save()

    def _measure_command(self) -> list[str]:
        return [
            str(self.settings.python_xpu),
            "-u",
            str(Path("scripts") / "misura_norme_perdita.py"),
            "--config",
            os.path.relpath(self.settings.base_config, self.settings.root),
            "--device",
            "xpu",
            "--da-pesi",
            "--passo",
            "1.5e-5",
            "--passi",
            "150",
            "--ogni",
            "25",
            "--uscita",
            str(MEASURE_RELATIVE_OUTPUT),
        ]

    def _ensure_measurement(self) -> None:
        path = self.settings.measure_file
        if not path.exists():
            if self.settings.explicit_measure:
                raise SearchError(f"measurement file {path} not found")
            failures = 0
            memory_retries = 0
            while not path.exists():
                if failures >= MAX_FAILURES:
                    raise SearchError("the norm measurement failed twice: see its log")
                self.set_status(phase="measuring", current_run="misura_norme_perdita", detail="")
                self._wait_for_xpu()
                # A measurement left running by an earlier chain may have written it meanwhile.
                if path.exists():
                    break
                self._raise_priority()
                self.log("launching the norm measurement")
                code, lack_of_memory = self._attempt(
                    self._measure_command(), self._run_log("misura_norme_perdita")
                )
                if code != 0 or not path.exists():
                    if lack_of_memory and memory_retries < MAX_MEMORY_RETRIES:
                        memory_retries += 1
                        self._wait_for_memory("the norm measurement", code, memory_retries)
                        continue
                    failures += 1
                    self.log(f"measurement failed (exit {code})")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SearchError(f"unreadable measurement {path}: {error}") from error
        quotas, skipped = median_quotas(data)
        if not quotas:
            raise SearchError(f"{path} has no usable quota for any term")
        self.state["measurement"] = {
            "file": str(path),
            "points": len(data.get("misure") or []),
            "quotas": quotas,
            "skipped_terms": skipped,
        }
        self.log(
            "measured quotas at weight 1: "
            + ", ".join(f"{t} {q * 100:.2f}%" for t, q in quotas.items())
        )
        self.save()

    def _plan(self) -> None:
        if self.candidates:
            return
        quotas = self.state["measurement"]["quotas"]
        for candidate in control_candidates() + plan_grid(quotas):
            candidate.target_epoch = self.first_epoch
            self.candidates[candidate.name] = candidate
        self.log(f"plan: {len(self.candidates)} runs in round 1, one epoch each from T0")
        estimate = len(self.candidates) * self.seconds_per_run()
        if estimate > self.settings.max_hours * 3600:
            raise SearchError(
                f"round 1 alone needs {estimate / 3600:.1f} h, "
                f"above the cap of {self.settings.max_hours:g} h"
            )
        self.save()

    def _round_one_plan(self) -> list[tuple[Candidate, int]]:
        return [
            (candidate, self.first_epoch)
            for candidate in self.candidates.values()
            if candidate.origin != "edge"
        ]

    def _run_round_one(self) -> None:
        plan = self._round_one_plan()
        self._run_plan(plan, round_number=1)

    def _run_plan(self, plan: list[tuple[Candidate, int]], *, round_number: int) -> None:
        total = len(plan)
        for index, (candidate, epoch) in enumerate(plan, start=1):
            if candidate.status != "active":
                continue
            self.set_status(
                phase=f"round_{round_number}",
                round=round_number,
                run_index=index,
                run_total=total,
                current_run=run_name(candidate, epoch),
                detail="",
            )
            if self.ensure_run(candidate, epoch):
                continue
            candidate.status = "failed"
            candidate.reason = f"{run_name(candidate, epoch)} failed twice"
            self.save()
            if candidate.is_control:
                raise SearchError(
                    f"{candidate.name} failed: without both controls there is no reference"
                )

    def _results_at(self, epoch: int) -> dict[str, RunResult]:
        results = {}
        for candidate in self.candidates.values():
            result = self.read_result(candidate, epoch)
            if result is not None:
                results[candidate.name] = result
        return results

    def _plan_round_two(self) -> None:
        if self.state.get("round_two") is not None:
            self._plan_late_entrants()
            return
        evaluation = evaluate_epoch(
            self._results_at(self.first_epoch), self.candidates.values(), self.first_epoch
        )
        if evaluation is None:
            raise SearchError("round 1 has no usable controls")
        self.state["evaluations"][str(self.first_epoch)] = _evaluation_to_dict(evaluation)
        quotas = self.state["measurement"]["quotas"]
        ranked = [
            score
            for score in rank_scores(evaluation, self.candidates)
            if self.candidates[score.name].origin == "grid"
        ]
        survivors = [
            (self.candidates[score.name], score.improvement)
            for score in ranked[:ROUND_ONE_SURVIVORS]
        ]
        edges = [
            (candidate, merit)
            for candidate, merit in edge_candidates(evaluation, self.candidates, quotas)
            if candidate.name not in self.candidates
        ]
        controls_cost = len(CONTROL_NAMES) * ROUND_TWO_EXTRA_EPOCHS
        available = self.settings.max_hours * 3600 - self._used_seconds()
        run_budget = int(available // self.seconds_per_run()) - controls_cost
        if not survivors or run_budget < 2:
            chosen, left = (
                [],
                [(candidate, "no time left in the cap") for candidate, _ in survivors + edges],
            )
        else:
            chosen, left = select_round_two(survivors, edges, run_budget)
        chosen_names = {candidate.name for candidate in chosen}
        final_epoch = self.first_epoch + (ROUND_TWO_EXTRA_EPOCHS if chosen else 0)
        for candidate in chosen:
            if candidate.name not in self.candidates:
                self.candidates[candidate.name] = candidate
            self.candidates[candidate.name].target_epoch = final_epoch
        if chosen:
            for control in CONTROL_NAMES:
                self.candidates[control].target_epoch = final_epoch
        for candidate, reason in left:
            if candidate.name in self.candidates:
                self.candidates[candidate.name].reason = reason
        # With no round 2 the decision is taken on round 1: every candidate stays a finalist.
        for candidate in list(self.candidates.values()) if chosen else []:
            is_active_grid = candidate.origin == "grid" and candidate.status == "active"
            if is_active_grid and candidate.name not in chosen_names:
                candidate.status = "dropped"
                candidate.reason = candidate.reason or "not promoted to round 2"
                self.prune_weights(candidate, self.first_epoch)
        self.state["round_two"] = {
            "final_epoch": final_epoch,
            "entrants": sorted(chosen_names),
            "left_out": [{"name": candidate.name, "reason": reason} for candidate, reason in left],
            "run_budget": run_budget,
            "seconds_per_run": self.seconds_per_run(),
        }
        self.log(
            f"round 2: {len(chosen)} entrant(s) {sorted(chosen_names)}, final epoch {final_epoch}, "
            f"budget {run_budget} runs after the controls"
        )
        self.save()

    def _plan_late_entrants(self) -> None:
        """Round-1 runs finished after round 2 was planned (`--riprova-fallite`) join it or drop.

        A late candidate enters if its round-1 improvement reaches the weakest original grid
        entrant, outside the hour cap: the author asked to complete the search.
        """
        round_two = self.state["round_two"]
        key = str(self.first_epoch)
        scored = (self.state["evaluations"].get(key) or {}).get("scores") or {}
        late = [
            candidate
            for candidate in self.candidates.values()
            if candidate.origin == "grid"
            and candidate.status == "active"
            and candidate.target_epoch == self.first_epoch
            and candidate.name not in scored
            and self.read_result(candidate, self.first_epoch) is not None
        ]
        if not late:
            return
        evaluation = evaluate_epoch(
            self._results_at(self.first_epoch), self.candidates.values(), self.first_epoch
        )
        if evaluation is None:
            raise SearchError("round 1 has no usable controls")
        self.state["evaluations"][key] = _evaluation_to_dict(evaluation)
        final_epoch = round_two["final_epoch"]
        merits = [
            evaluation.scores[name].improvement
            for name in round_two["entrants"]
            if name in evaluation.scores and self.candidates[name].origin == "grid"
        ]
        bar = min(merits) if merits and final_epoch > self.first_epoch else None
        entries: list[dict[str, Any]] = []
        summary: list[str] = []
        for candidate in late:
            improvement = evaluation.scores[candidate.name].improvement
            promoted = bar is not None and improvement >= bar
            if promoted:
                candidate.target_epoch = final_epoch
                outcome = f"to epoch {final_epoch}"
            elif bar is None:
                outcome = "round-1 finalist"
            else:
                candidate.status, candidate.reason = "dropped", "not promoted to round 2 (late)"
                self.prune_weights(candidate, self.first_epoch)
                outcome = "dropped"
            entries.append(
                {"name": candidate.name, "improvement": improvement, "promoted": promoted}
            )
            summary.append(f"{candidate.name} {improvement * 100:+.3f}% {outcome}")
        round_two["late_entrants"] = [*round_two.get("late_entrants", []), *entries]
        reference = "no round 2" if bar is None else f"weakest grid entrant {bar * 100:+.3f}%"
        self.log(f"late round-1 entrant(s), {reference}: " + ", ".join(summary))
        self.save()

    def _run_round_two(self) -> None:
        final_epoch = self.state["round_two"]["final_epoch"]
        plan: list[tuple[Candidate, int]] = []
        for epoch in range(self.first_epoch, final_epoch + 1):
            for candidate in self.candidates.values():
                needs_run = epoch > self.first_epoch or candidate.origin == "edge"
                if candidate.status == "active" and candidate.target_epoch >= epoch and needs_run:
                    plan.append((candidate, epoch))
        self._run_plan(plan, round_number=2)

    def _final_epoch(self) -> int | None:
        """Last epoch at which both controls and at least one candidate have a result."""
        best = None
        for epoch in range(self.first_epoch, self.state["round_two"]["final_epoch"] + 1):
            results = self._results_at(epoch)
            if all(name in results for name in CONTROL_NAMES) and any(
                name in results and not self.candidates[name].is_control for name in self.candidates
            ):
                best = epoch
        return best

    def _decide(self) -> None:
        self.set_status(phase="deciding", detail="")
        epoch = self._final_epoch()
        if epoch is None:
            self.state["decision"] = {
                "winner": None,
                "reason": "no epoch with controls and candidates",
            }
            return
        results = self._results_at(epoch)
        evaluation = evaluate_epoch(results, self.candidates.values(), epoch)
        if evaluation is None:
            raise SearchError("the controls have no usable result at the decision epoch")
        self.state["evaluations"][str(epoch)] = _evaluation_to_dict(evaluation)
        finalists = [
            name
            for name, candidate in self.candidates.items()
            if not candidate.is_control and candidate.status == "active" and name in results
        ]
        winner_name, reason = choose_winner(evaluation, self.candidates, finalists)
        winner = None
        if winner_name is not None:
            candidate = self.candidates[winner_name]
            score = evaluation.scores[winner_name]
            winner = {
                "name": candidate.name,
                "term": candidate.term,
                "weight": candidate.weight,
                "quota": candidate.quota,
                "improvement": score.improvement,
            }
        self.state["decision"] = {
            "epoch": epoch,
            "winner": winner,
            "reason": reason,
            "reference_run": REFERENCE_CONTROL,
            "reference": evaluation.reference,
            "noise": evaluation.noise,
            "threshold": evaluation.threshold,
            "finalists": finalists,
        }
        self.log(("winner: " + winner_name if winner_name else "no winner") + f" ({reason})")
        self.save()

    def _finalize(self) -> None:
        decision = self.state["decision"]
        winner = decision["winner"]
        if winner is not None:
            self._write_winner_config(winner)
        self._write_report()
        self._prune_everything(keep=winner["name"] if winner else None, epoch=decision.get("epoch"))
        outcome = "winner" if winner else "no_winner"
        self.state["status"].update(
            phase="done", outcome=outcome, current_run=None, detail=decision["reason"]
        )
        self.log(f"search finished: {outcome}")
        self.save()

    def _prune_everything(self, keep: str | None, epoch: int | None) -> None:
        for candidate in self.candidates.values():
            for step in range(self.first_epoch, candidate.target_epoch + 1):
                if candidate.name == keep and step == epoch:
                    continue
                self.prune_weights(candidate, step)

    # ---- outputs

    def _write_winner_config(self, winner: Mapping[str, Any]) -> None:
        base_text = self.settings.base_config.read_bytes().decode("utf-8")
        percent = winner["quota"] * 100
        text = render_config(
            base_text,
            comment=(
                f"Trial C (todo A14): T0 plus {winner['term']} at weight {winner['weight']:g} "
                f"({percent:g}% of the guide gradient at weight 1), chosen by the automatic search "
                f"(logs/ricerca_perdita_h.json)."
            ),
            models_subdir=WINNER_NAME,
            artifacts_subdir=f"artifacts_{WINNER_NAME}",
            term=winner["term"],
            weight=winner["weight"],
        )
        target = self.settings.winner_config
        if target.exists() and target.read_bytes().decode("utf-8") == text:
            self.log(f"{target.name} already up to date")
        else:
            if self.settings.fold_dir_of(WINNER_NAME).exists() and target.exists():
                raise SearchError(f"{target.name} would change while trial C already has a folder")
            target.write_bytes(text.encode("utf-8"))
            self.log(f"wrote {target}")
        expected = {
            f"training.loss_weights.{winner['term']}",
            "paths.models_subdir",
            "paths.artifacts_subdir",
        }
        found = set(
            config_differences(
                self._base_config(),
                Config.load(target, project_root=self.settings.root),
            )
        )
        if found != expected:
            raise SearchError(
                f"{target.name} differs from T0 in unexpected ways: {sorted(found ^ expected)}"
            )
        launchable, output = self._verify(target)
        self.state["decision"]["verification"] = {
            "launchable": launchable,
            "output": output[-1500:],
        }
        if not launchable:
            raise SearchError(
                f"verifica_campagna says {target.name} is not launchable: {output[-300:]}"
            )

    def _verify_winner_config(self, config: Path) -> tuple[bool, str]:
        result = subprocess.run(
            [
                str(self.settings.python_cpu),
                str(Path("scripts") / "verifica_campagna.py"),
                "--config",
                str(config),
                "--fold",
                str(self.settings.fold),
            ],
            cwd=self.settings.root,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (result.stdout or "") + (result.stderr or "")
        return (
            result.returncode == 0 and "lanciabile" in output and "non e' lanciabile" not in output,
            output,
        )

    def _write_report(self) -> None:
        decision = self.state["decision"]
        date = self._now().strftime("%Y-%m-%d")
        path = self.settings.report_dir / f"{date}_ricerca_perdita_h.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            render_report(self.state, self.candidates, self.first_epoch, date), encoding="utf-8"
        )
        decision["report"] = os.path.relpath(path, self.settings.root)
        self.log(f"wrote {path}")

    # ---- trial C

    def _trial_c(self) -> None:
        """Start trial C if a term won, wait for its queue, then evaluate C with IFS inputs.

        The rule for C (todo A14) asks it not to be worse than T0 with IFS inputs.
        """
        decision = self.state.get("decision") or {}
        if not decision.get("winner"):
            self.log("no winner: trial C is not launched")
            return
        self.set_status(phase="trial_c", current_run=WINNER_NAME, detail="")
        self._launch_trial_c()
        self._wait_for_queue(
            partial(
                wait_blockers,
                self.settings,
                names=[WINNER_NAME],
                list_name=TRIAL_C_QUEUE_NAME,
                label="the trial C queue",
            ),
            phase="trial_c",
            over="the trial C queue is over: evaluating C with IFS inputs",
        )
        self._ifs_evaluations([WINNER_NAME], phase="trial_c_ifs_evaluation")
        self.set_status(phase="done", current_run=None, detail=decision.get("reason") or "")

    def _launch_trial_c(self) -> None:
        """Start the trial C queue unless C is over or already running."""
        status = trial_status(self.settings, WINNER_NAME)
        if status != "pending":
            self.log(f"trial C is {status}: its queue is not started")
            return
        if queue_alive(self._processes(), TRIAL_C_QUEUE_NAME):
            self.log("the trial C queue is already alive")
            return
        self._wait_for_xpu()
        # The XPU may have been busy with C itself, left by a queue that died: look again.
        processes = self._processes()
        status = trial_status(self.settings, WINNER_NAME)
        if (
            status != "pending"
            or queue_alive(processes, TRIAL_C_QUEUE_NAME)
            or training_alive(processes, WINNER_NAME)
        ):
            self.log(f"trial C is {status} or already running: its queue is not started")
            return
        self._start_queue()

    def _start_trial_c_queue(self) -> None:
        self._raise_priority()
        flags = 0
        if os.name == "nt":
            # Not DETACHED_PROCESS: without a console PowerShell exits silently and does nothing.
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        argv = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(Path("scripts") / "coda_prove.ps1"),
            "-Elenco",
            TRIAL_C_QUEUE_LIST,
            "-Worker",
            str(self.settings.workers),
        ]
        process = subprocess.Popen(
            argv,
            cwd=self.settings.root,
            creationflags=flags,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        self.log(
            f"trial C queue started (pid {process.pid}), log in %TEMP%\\dwf_bench\\coda_loss.log"
        )
        self.state["status"]["trial_c_queue_pid"] = process.pid
        self.save()


def _remove_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        os.chmod(path, 0o600)
        path.unlink(missing_ok=True)


def _evaluation_to_dict(evaluation: Evaluation) -> dict[str, Any]:
    return {
        "epoch": evaluation.epoch,
        "control_base": evaluation.control_base,
        "reference_run": REFERENCE_CONTROL,
        "reference": evaluation.reference,
        "noise": evaluation.noise,
        "threshold": evaluation.threshold,
        "scores": {name: asdict(score) for name, score in evaluation.scores.items()},
    }


# --------------------------------------------------------------------------- report


def _percent(value: float | None, digits: int = 2) -> str:
    return "n/d" if value is None or not math.isfinite(value) else f"{value * 100:+.{digits}f}%"


def render_report(
    state: Mapping[str, Any], candidates: Mapping[str, Candidate], first_epoch: int, date: str
) -> str:
    """Short summary in Italian (the language of the project notes)."""
    decision = state["decision"]
    winner = decision.get("winner")
    lines = [
        f"# Ricerca del termine di perdita per la prova C ({date})",
        "",
        "Generato da `scripts/ricerca_perdita.py`; i dati completi sono in "
        "`logs/ricerca_perdita_h.json`.",
        "",
        "## Esito",
        "",
    ]
    if winner:
        lines.append(
            f"**Vince `{winner['term']}` con peso {winner['weight']:g}** "
            f"(quota {winner['quota'] * 100:g}% del gradiente guida a peso 1): "
            f"{_percent(winner['improvement'], 3)} sulla perdita di validazione senza il termine, "
            f"alla soglia {decision['threshold'] * 100:.3f}% "
            f"(rumore {decision['noise'] * 100:.3f}%). "
            f"Scritto `configs/{WINNER_NAME}.yaml`: la prova C si lancia con "
            f"`scripts\\coda_loss.txt`."
        )
        if winner["term"] == "water_budget":
            lines += [
                "",
                "Unita' di `water_budget`: somma dei valori `log1p` normalizzati della "
                "precipitazione, non millimetri.",
            ]
    else:
        lines.append(
            "**Nessun vincitore: la prova C non si fa** "
            "(loss fisica scartata con prova, ~30 h risparmiate)."
        )
    lines += ["", f"Motivo: {decision['reason']}.", ""]
    measurement = state.get("measurement") or {}
    lines += [
        "## Quote misurate a peso 1",
        "",
        "| Termine | Quota del gradiente guida |",
        "|---|---|",
    ]
    for term, quota in (measurement.get("quotas") or {}).items():
        lines.append(f"| `{term}` | {quota * 100:.2f}% |")
    for term, reason in (measurement.get("skipped_terms") or {}).items():
        lines.append(f"| `{term}` | escluso: {reason} |")
    for key, evaluation in sorted(
        state.get("evaluations", {}).items(), key=lambda item: int(item[0])
    ):
        lines += [
            "",
            f"## Epoca {key}",
            "",
            f"Riferimento `{evaluation.get('reference_run', REFERENCE_CONTROL)}` (stesso seme e "
            f"stessi dati dei candidati): {evaluation['reference']:.4f}; "
            f"rumore |a - b| / |a| {evaluation['noise'] * 100:.3f}%; "
            f"soglia {evaluation['threshold'] * 100:.3f}%.",
            "",
            "| Corsa | Peso | Quota | Val senza termine | Miglioramento | Vincoli |",
            "|---|---|---|---|---|---|",
        ]
        for name, score in sorted(
            evaluation["scores"].items(), key=lambda item: -item[1]["improvement"]
        ):
            candidate = candidates.get(name)
            weight = f"{candidate.weight:g}" if candidate is not None and candidate.term else "0"
            quota = (
                f"{candidate.quota * 100:g}%" if candidate is not None and candidate.quota else "-"
            )
            violations = "; ".join(score["violations"]) or "ok"
            lines.append(
                f"| `{name}` | {weight} | {quota} | {score['base_loss']:.4f} | "
                f"{_percent(score['improvement'], 3)} | {violations} |"
            )
    left_out = (state.get("round_two") or {}).get("left_out") or []
    if left_out:
        lines += ["", "## Non portati al secondo giro", ""]
        lines += [f"- `{item['name']}`: {item['reason']}" for item in left_out]
    late = (state.get("round_two") or {}).get("late_entrants") or []
    if late:
        lines += ["", "## Finiti dopo il piano del secondo giro (`--riprova-fallite`)", ""]
        for item in late:
            candidate = candidates.get(item["name"])
            if item["promoted"]:
                verdict = "portato al secondo giro"
            elif candidate is not None and candidate.status == "dropped":
                verdict = "sotto il piu' debole degli entrati, scartato"
            else:
                verdict = "finalista del primo giro"
            lines.append(
                f"- `{item['name']}`: {_percent(item['improvement'], 3)} al primo giro, {verdict}"
            )
    lines += [
        "",
        "## Note",
        "",
        "- Punteggio: perdita di validazione meno `peso x somma delle componenti del termine`, "
        "contro `control_a` (peso 0, stesso seme e stesso ordine dei dati di ogni candidato: "
        "confronto appaiato), in proporzione a |control_a|; `control_b` (seme + 1) stima solo "
        "il rumore |a - b| / |a|. Una metrica leggibile mancante blocca il candidato.",
        "- A pari merito (entro 0,1%) vince la quota minore, poi il peso minore: i pesi di termini "
        "diversi non sono confrontabili, le quote si'.",
        f"- Ogni corsa estende T0 di una epoca (da {first_epoch}), passo costante 3e-5, "
        "EMA spenta.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- dry run


def dry_run(settings: Settings, out: Callable[[str], None] = print) -> int:
    """Print the chain, the plan, the weights and the estimated hours; run and write nothing."""
    search = Search(settings)
    search.state = {"runs": {}, "status": {"phase": "dry"}}
    try:
        search._read_base()
    except SearchError as error:
        out(f"ERROR: {error}")
        return 1
    out("Loss-term search for trial C - dry run (nothing is launched, nothing is written)")
    out(
        f"T0 {BASE_NAME}: epochs 0-{search.first_epoch - 1}, epoch time "
        f"{search.base_epoch_seconds / 60:.1f} min (median), extensions start at epoch "
        f"{search.first_epoch}, seed {search.base_seed}"
    )
    out("chain:")
    trials = satellite_trials(settings)
    out(
        "  1. wait for the satellite queue and its trials: "
        + ", ".join(f"{name} [{trial_status(settings, name)}]" for name in trials)
    )
    out("  2. IFS-input evaluation against T0 on the CPU, one trial after the other:")
    for name in trials:
        flag = "done" if search.ifs_evaluation_flag(name).exists() else "to do"
        out(f"       [{flag}] " + " ".join(search.ifs_evaluation_command(name)))
    measure_file = settings.measure_file
    if measure_file.exists():
        data = json.loads(measure_file.read_text(encoding="utf-8"))
        quotas, skipped = median_quotas(data)
        out(f"  3. norm measurement: {measure_file} is present, not repeated")
        for term, reason in skipped.items():
            out(f"       term {term} skipped: {reason}")
    else:
        quotas = {}
        out(f"  3. norm measurement: {measure_file} is missing, it would be launched first:")
        out("       " + " ".join(search._measure_command()))
    out("  4. successive-halving search (below)")
    out(
        f"  5. winner: write {settings.winner_config.name} and start {TRIAL_C_QUEUE_LIST}; "
        "no winner: stop"
    )
    out(
        "  6. winner: wait for that queue to end (C finished or abandoned), then the IFS-input "
        "evaluation of C against T0 on the CPU:"
    )
    out("       " + " ".join(search.ifs_evaluation_command(WINNER_NAME)))
    grid = plan_grid(quotas if quotas else dict.fromkeys(TERMS))
    out("candidates (target quota of the guide gradient -> weight = quota / measured quota):")
    for term in TERMS:
        measured = quotas.get(term)
        if quotas and measured is None:
            continue
        label = f"{measured * 100:.2f}%" if measured else "not measured yet"
        weights = ", ".join(
            f"{quota * 100:g}% -> " + (f"{round_weight(quota / measured):g}" if measured else "?")
            for quota in TARGET_QUOTAS
        )
        out(f"  {term:<15} measured {label:<17} {weights}")
    out(
        "  controls: control_a (T0 seed, paired reference of every candidate), "
        "control_b (seed + 1, noise |a - b| / |a|), weight 0"
    )
    seconds = search.seconds_per_run()
    runs_round_one = len(CONTROL_NAMES) + len(grid)
    runs_round_two = (ROUND_ONE_SURVIVORS + len(CONTROL_NAMES)) * ROUND_TWO_EXTRA_EPOCHS
    cap = settings.max_hours
    hours_one = runs_round_one * seconds / 3600
    hours_two = runs_round_two * seconds / 3600
    spare_runs = max(0, int((cap * 3600 - (runs_round_one + runs_round_two) * seconds) // seconds))
    out(
        f"time per run: {seconds / 60:.1f} min (epoch {search.base_epoch_seconds / 60:.1f} min + "
        f"{DEFAULT_OVERHEAD_SECONDS / 60:.0f} min start/save overhead, each run is ONE epoch)"
    )
    out(
        f"round 1: {runs_round_one} runs ({len(grid)} candidates + {len(CONTROL_NAMES)} controls), "
        f"epoch {search.first_epoch} from T0: {hours_one:.1f} h"
    )
    out(
        f"round 2: best {ROUND_ONE_SURVIVORS} + the controls, {ROUND_TWO_EXTRA_EPOCHS} more epochs "
        f"(to epoch {search.first_epoch + ROUND_TWO_EXTRA_EPOCHS}), "
        f"{runs_round_two} runs: {hours_two:.1f} h"
    )
    out(
        f"edge candidates ({EDGE_STEP[0.03] * 100:g}% / {EDGE_STEP[0.30] * 100:g}% quota, "
        f"{EDGE_EPOCHS} epochs each) join round 2 only if their term's best candidate sits on "
        f"the grid edge and beats the controls; free room under the cap: "
        f"{spare_runs // EDGE_EPOCHS}, beyond it an edge takes the place of the weakest survivors"
    )
    out(f"total: {hours_one + hours_two:.1f} h of the {cap:g} h cap (without edge candidates)")
    if hours_one > cap:
        out("WARNING: round 1 alone exceeds the cap")
    sample = next((candidate for candidate in grid if candidate.term), None)
    if sample is not None:
        out("run command (config and source change per run):")
        out("  " + " ".join(search._train_command(sample, search.first_epoch)))
    out(f"output: {settings.state_path}; summary in {settings.report_dir}; log {settings.log_path}")
    return 0


# --------------------------------------------------------------------------- command line


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--a-secco", action="store_true", help="print the plan and the estimates, run nothing"
    )
    parser.add_argument(
        "--catena",
        action="store_true",
        help="wait for the satellite queue first and launch trial C at the end",
    )
    parser.add_argument(
        "--misura", type=Path, default=None, help="measurement JSON to use (never launched)"
    )
    parser.add_argument(
        "--ore-massime", type=float, default=DEFAULT_MAX_HOURS, help="cap on the search, hours"
    )
    parser.add_argument(
        "--secondi-epoca",
        type=float,
        default=None,
        help="epoch time for the estimates (default: median of T0)",
    )
    parser.add_argument("--stato", type=Path, default=None, help="state/results JSON")
    parser.add_argument("--log", type=Path, default=None, help="log file")
    parser.add_argument(
        "--priorita-lavoro",
        choices=("normal", "low"),
        default="normal",
        help=(
            "the chain waits at BelowNormal priority; normal: it goes back to Normal for the "
            "XPU phases (like the queue runs), low: it stays at BelowNormal"
        ),
    )
    parser.add_argument(
        "--riprova-fallite",
        action="store_true",
        help=(
            "give every failed run new attempts and resume a search ended without a winner "
            "(refused after a winner)"
        ),
    )
    return parser.parse_args(argv)


def lower_priority() -> None:
    """BelowNormal for the waiting chain; children inherit it unless the chain raises it."""
    with contextlib.suppress(psutil.Error, AttributeError, ValueError):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    settings = Settings(
        max_hours=arguments.ore_massime,
        epoch_seconds=arguments.secondi_epoca,
        measure_path=arguments.misura,
        state_path=arguments.stato,
        log_path=arguments.log,
        work_priority=arguments.priorita_lavoro,
        riprova_fallite=arguments.riprova_fallite,
    )
    if arguments.a_secco:
        return dry_run(settings)
    if arguments.catena:
        lower_priority()
    try:
        return Search(settings, chain=arguments.catena).run()
    except SearchError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
