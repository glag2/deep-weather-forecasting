"""Loss-term search for trial C (todo A14): weights, scoring rule, configs, resume and chain."""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from dwf.config import Config
from dwf.provenienza import impronta_configurazione
from scripts import ricerca_perdita as rp

REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG_TEXT = (REPO / "configs" / "h_6h_prova_base40.yaml").read_bytes().decode("utf-8")
SPECTRAL_VARIABLES = ("t2m", "tcc", "u10", "v10")
SATELLITE_TRIALS = ("h_6h_prova_sat40", "h_6h_prova_sat_aum40")
MEASURED = {
    "spectral": 0.5,
    "gradient": 0.04,
    "tendency": 0.01,
    "water_budget": 0.4,
    "elevation_bias": 0.25,
}
# The scenarios use two terms: 6 candidates + 2 controls keep the fake runs few.
SCENARIO_MEASURED = {"spectral": 0.5, "gradient": 0.04}
QUOTA_LABELS = ("q003", "q010", "q030")
GRID_ORDER = {
    f"{term}_{quota}": index
    for index, (term, quota) in enumerate(itertools.product(rp.TERMS, QUOTA_LABELS))
}
BASE_METRICS = {
    "t2m_mae_celsius": 1.0,
    "wind_speed_mae_m_s": 0.8,
    "tcc_mae_percentage_points": 10.0,
    "tp_brier": 0.05,
    "tp_brier_count": 1000.0,
    "tp_amount_mae_mm": 0.5,
    "tp_amount_mae_mm_count": 400.0,
    "sf_fraction_mae": 0.1,
    "sf_fraction_mae_count": 100.0,
    "sf_soglia_0": 0.2,
    "sf_soglia_1": 0.1,
    "sf_soglia_2": 0.05,
}
CHAIN_QUEUE = (
    "powershell.exe -File valuta_finale_poi_coda.ps1 -Coda scripts\\coda_prove.ps1 "
    "-Elenco scripts\\coda_sat.txt -Worker 4"
)
TRIAL_C_QUEUE = (
    "powershell.exe -File scripts\\coda_prove.ps1 -Elenco scripts\\coda_loss.txt -Worker 4"
)


# ------------------------------------------------------------------ pure planning and scoring


def test_quotas_are_medians_and_unusable_terms_are_skipped() -> None:
    measure = {
        "misure": [
            {"quote": {"spectral": 0.5, "gradient": 0.03, "tendency": 0.0, "water_budget": 0.4}},
            {"quote": {"spectral": 0.7, "gradient": 0.05, "elevation_bias": float("nan")}},
            {"quote": {"spectral": 0.6}},
        ]
    }

    quotas, skipped = rp.median_quotas(measure)

    # water_budget is still measured but no longer searched: ignored, not skipped.
    assert quotas == pytest.approx({"spectral": 0.6, "gradient": 0.04})
    assert set(skipped) == {"tendency", "elevation_bias"}


def test_weights_are_target_quota_over_measured_quota() -> None:
    grid = rp.plan_grid(MEASURED)

    assert len(grid) == 12
    assert "water_budget" not in {candidate.term for candidate in grid}
    by_name = {candidate.name: candidate for candidate in grid}
    assert by_name["spectral_q003"].weight == pytest.approx(0.06)
    assert by_name["spectral_q010"].weight == pytest.approx(0.2)
    assert by_name["spectral_q030"].weight == pytest.approx(0.6)
    assert by_name["tendency_q030"].weight == pytest.approx(30.0)
    assert rp.round_weight(0.123456789) == 0.1235


def test_controls_have_weight_zero_and_a_different_seed_offset() -> None:
    first, second = rp.control_candidates()

    assert (first.weight, second.weight) == (0.0, 0.0)
    assert (first.seed_offset, second.seed_offset) == (0, 1)
    assert first.is_control and second.is_control


def test_term_contribution_sums_the_components_of_the_term_only() -> None:
    components = {
        "t2m_spectral": 0.1,
        "tcc_spectral": 0.2,
        "t2m_nll": 1.0,
        "tp_water_budget": 0.5,
    }

    assert rp.term_contribution(components, "spectral", 2.0) == pytest.approx(0.6)
    assert rp.term_contribution(components, "water_budget", 3.0) == pytest.approx(1.5)
    assert rp.term_contribution(components, "gradient", 3.0) == 0.0
    assert rp.term_contribution(components, "spectral", 0.0) == 0.0
    assert rp.term_contribution(components, None, 1.0) == 0.0


def _candidate(term: str, quota: float, weight: float) -> rp.Candidate:
    return rp.Candidate(
        name=f"{term}_{rp.quota_percent_label(quota)}", term=term, quota=quota, weight=weight
    )


def _result(
    base_loss: float,
    candidate: rp.Candidate | None = None,
    *,
    metrics: dict[str, float] | None = None,
    epoch: int = 40,
) -> rp.RunResult:
    """A result whose loss includes `weight x term components`, as the real validation does."""
    components = dict(BASE_METRICS)
    components.update(metrics or {})
    loss = base_loss
    if candidate is not None and candidate.term is not None:
        for variable in SPECTRAL_VARIABLES:
            components[f"{variable}_{candidate.term}"] = 0.25
        loss += candidate.weight * 0.25 * len(SPECTRAL_VARIABLES)
    return rp.RunResult(epoch=epoch, val_loss=loss, val_components=components, seconds=2700.0)


def _evaluate(
    candidates: list[rp.Candidate],
    losses: dict[str, float],
    *,
    controls: tuple[float, float] = (3.0, 3.0),
    metrics: dict[str, dict[str, float]] | None = None,
) -> tuple[rp.Evaluation, dict[str, rp.Candidate]]:
    control_a, control_b = rp.control_candidates()
    everyone = [control_a, control_b, *candidates]
    results = {control_a.name: _result(controls[0]), control_b.name: _result(controls[1])}
    for candidate in candidates:
        results[candidate.name] = _result(
            losses[candidate.name], candidate, metrics=(metrics or {}).get(candidate.name)
        )
    evaluation = rp.evaluate_epoch(results, everyone, 40)
    assert evaluation is not None
    return evaluation, {candidate.name: candidate for candidate in everyone}


def test_score_removes_the_added_term_before_comparing_with_control_a() -> None:
    candidate = _candidate("spectral", 0.10, 0.5)

    evaluation, _ = _evaluate([candidate], {candidate.name: 2.97}, controls=(3.0, 3.003))

    score = evaluation.scores[candidate.name]
    assert score.contribution == pytest.approx(0.5 * 0.25 * 4)
    assert score.base_loss == pytest.approx(2.97)
    assert evaluation.reference == pytest.approx(3.0)
    assert score.improvement == pytest.approx((3.0 - 2.97) / 3.0)
    assert evaluation.noise == pytest.approx(0.003 / 3.0)
    assert evaluation.threshold == pytest.approx(0.001)


def test_the_reference_is_control_a_and_control_b_only_measures_the_noise() -> None:
    candidate = _candidate("gradient", 0.10, 2.0)
    # 0.127% better than control_a (same seed and data), only 0.077% better than the mean.
    losses = {candidate.name: 2.9962}

    evaluation, candidates = _evaluate([candidate], losses, controls=(3.0, 2.997))

    assert evaluation.reference == pytest.approx(3.0)
    assert evaluation.noise == pytest.approx(0.001)
    assert evaluation.scores[candidate.name].improvement == pytest.approx(0.0038 / 3.0)
    assert evaluation.scores["control_a"].improvement == 0.0
    assert evaluation.scores["control_b"].improvement == pytest.approx(0.003 / 3.0)
    name, reason = rp.choose_winner(evaluation, candidates, [candidate.name])
    assert name == candidate.name
    assert "control_a" in reason


def test_readable_metrics_are_compared_with_control_a() -> None:
    control_a, control_b = rp.control_candidates()
    candidate = _candidate("spectral", 0.10, 0.5)
    results = {
        control_a.name: _result(3.0),
        control_b.name: _result(3.0, metrics={"t2m_mae_celsius": 1.05}),
        candidate.name: _result(2.9, candidate, metrics={"t2m_mae_celsius": 1.012}),
    }

    evaluation = rp.evaluate_epoch(results, [control_a, control_b, candidate], 40)

    assert evaluation is not None
    assert evaluation.scores[candidate.name].violations == ["t2m_mae_celsius +1.20%"]


def test_a_negative_reference_is_scored_on_its_magnitude() -> None:
    candidate = _candidate("spectral", 0.10, 0.5)
    losses = {candidate.name: -3.03}  # the Gaussian NLL can be negative: lower is still better

    evaluation, candidates = _evaluate([candidate], losses, controls=(-3.0, -3.0015))

    assert evaluation.reference == pytest.approx(-3.0)
    assert evaluation.scores[candidate.name].improvement == pytest.approx(0.01)
    assert evaluation.scores["control_b"].improvement == pytest.approx(0.0005)
    assert evaluation.noise == pytest.approx(0.0005)
    assert rp.choose_winner(evaluation, candidates, [candidate.name])[0] == candidate.name


def test_a_zero_reference_makes_the_evaluation_impossible() -> None:
    control_a, control_b = rp.control_candidates()
    results = {control_a.name: _result(0.0), control_b.name: _result(0.1)}

    assert rp.evaluate_epoch(results, [control_a, control_b], 40) is None


def test_a_control_without_a_readable_metric_stops_the_scoring() -> None:
    control_a, control_b = rp.control_candidates()
    candidate = _candidate("spectral", 0.10, 0.5)
    results = {
        control_a.name: _result(3.0),
        control_b.name: _result(3.0),
        candidate.name: _result(2.9, candidate),
    }
    del results[control_b.name].val_components["sf_soglia_1"]

    with pytest.raises(rp.SearchError, match="control_b has no usable sf_soglia_1"):
        rp.evaluate_epoch(results, [control_a, control_b, candidate], 40)


@pytest.mark.parametrize("defect", ["missing", "nan", "zero points"])
def test_a_candidate_without_a_readable_metric_cannot_win(defect: str) -> None:
    control_a, control_b = rp.control_candidates()
    candidate = _candidate("spectral", 0.10, 0.5)
    result = _result(2.9, candidate)  # 3.3% better than control_a
    if defect == "missing":
        del result.val_components["tp_amount_mae_mm"]
    elif defect == "nan":
        result.val_components["tp_amount_mae_mm"] = math.nan
    else:
        result.val_components["tp_amount_mae_mm_count"] = 0.0
    results = {control_a.name: _result(3.0), control_b.name: _result(3.0), candidate.name: result}
    everyone = {item.name: item for item in (control_a, control_b, candidate)}

    evaluation = rp.evaluate_epoch(results, everyone.values(), 40)

    assert evaluation is not None
    assert evaluation.scores[candidate.name].violations == ["tp_amount_mae_mm not available"]
    name, reason = rp.choose_winner(evaluation, everyone, [candidate.name])
    assert name is None
    assert "lack a readable metric" in reason


def test_wins_only_beyond_the_noise_between_the_controls() -> None:
    candidate = _candidate("gradient", 0.10, 2.0)
    losses = {candidate.name: 3.0 - 0.012}  # 0.4% better than the controls' mean

    quiet, candidates = _evaluate([candidate], losses, controls=(3.0, 3.0))
    noisy, _ = _evaluate([candidate], losses, controls=(2.99, 3.01))  # 0.67% apart

    assert rp.choose_winner(quiet, candidates, [candidate.name])[0] == candidate.name
    name, reason = rp.choose_winner(noisy, candidates, [candidate.name])
    assert name is None
    assert "threshold" in reason


def test_an_improvement_below_the_floor_is_not_a_win() -> None:
    candidate = _candidate("gradient", 0.10, 2.0)

    evaluation, candidates = _evaluate([candidate], {candidate.name: 3.0 - 0.0015})  # 0.05%

    assert rp.choose_winner(evaluation, candidates, [candidate.name])[0] is None


def test_a_readable_metric_worse_than_one_percent_blocks_the_win() -> None:
    blocked = _candidate("spectral", 0.10, 0.5)
    allowed = _candidate("spectral", 0.30, 1.5)
    losses = {blocked.name: 2.90, allowed.name: 2.95}
    metrics = {
        blocked.name: {"t2m_mae_celsius": 1.0 * 1.012},
        allowed.name: {"t2m_mae_celsius": 1.0 * 1.009},
    }

    evaluation, candidates = _evaluate([blocked, allowed], losses, metrics=metrics)

    assert evaluation.scores[blocked.name].violations
    assert not evaluation.scores[allowed.name].violations
    name, _ = rp.choose_winner(evaluation, candidates, [blocked.name, allowed.name])
    assert name == allowed.name


def test_a_tie_within_a_tenth_of_a_percent_goes_to_the_smaller_quota() -> None:
    small = _candidate("spectral", 0.03, 0.1)
    large = _candidate("spectral", 0.10, 0.3)
    losses = {small.name: 2.9715, large.name: 2.97}  # 0.05% apart, the large one slightly better

    evaluation, candidates = _evaluate([small, large], losses)

    assert rp.choose_winner(evaluation, candidates, [small.name, large.name])[0] == small.name


def test_a_clear_gap_beats_the_smaller_quota() -> None:
    small = _candidate("spectral", 0.03, 0.1)
    large = _candidate("spectral", 0.10, 0.3)
    losses = {small.name: 2.97, large.name: 2.90}

    evaluation, candidates = _evaluate([small, large], losses)

    assert rp.choose_winner(evaluation, candidates, [small.name, large.name])[0] == large.name


def test_equal_quotas_tie_on_the_smaller_weight() -> None:
    heavy = _candidate("tendency", 0.10, 14.0)
    light = _candidate("spectral", 0.10, 0.2)
    losses = {heavy.name: 2.90, light.name: 2.9005}

    evaluation, candidates = _evaluate([heavy, light], losses)

    assert rp.choose_winner(evaluation, candidates, [heavy.name, light.name])[0] == light.name


def test_only_finalists_can_win() -> None:
    finalist = _candidate("spectral", 0.10, 0.2)
    eliminated = _candidate("gradient", 0.10, 3.0)
    losses = {finalist.name: 2.95, eliminated.name: 2.80}

    evaluation, candidates = _evaluate([finalist, eliminated], losses)

    assert rp.choose_winner(evaluation, candidates, [finalist.name])[0] == finalist.name
    assert rp.choose_winner(evaluation, candidates, [])[0] is None


def test_missing_control_makes_the_evaluation_impossible() -> None:
    candidate = _candidate("spectral", 0.10, 0.2)
    control_a, control_b = rp.control_candidates()
    results = {control_a.name: _result(3.0), candidate.name: _result(2.9, candidate)}

    assert rp.evaluate_epoch(results, [control_a, control_b, candidate], 40) is None


def test_edge_candidates_follow_the_best_candidate_of_each_term() -> None:
    low = _candidate("spectral", 0.03, 0.06)
    middle = _candidate("spectral", 0.10, 0.2)
    high = _candidate("spectral", 0.30, 0.6)
    harmful = _candidate("gradient", 0.03, 0.75)
    mid_best = _candidate("tendency", 0.10, 10.0)
    mid_low = _candidate("tendency", 0.03, 3.0)
    losses = {
        low.name: 2.99,
        middle.name: 2.98,
        high.name: 2.95,  # best of spectral, on the upper edge
        harmful.name: 3.05,  # best of gradient is worse than the controls
        mid_best.name: 2.96,  # best of tendency is in the middle
        mid_low.name: 2.99,
    }

    evaluation, by_name = _evaluate([low, middle, high, harmful, mid_best, mid_low], losses)
    edges = rp.edge_candidates(evaluation, by_name, MEASURED)

    assert [candidate.name for candidate, _ in edges] == ["spectral_q100"]
    edge, merit = edges[0]
    assert edge.weight == pytest.approx(1.0 / MEASURED["spectral"])
    assert edge.parent == high.name and edge.origin == "edge"
    assert merit > 0.0


def test_an_edge_below_the_grid_is_added_when_the_lowest_quota_is_best() -> None:
    low = _candidate("spectral", 0.03, 0.06)
    middle = _candidate("spectral", 0.10, 0.2)
    losses = {low.name: 2.95, middle.name: 2.99}

    evaluation, by_name = _evaluate([low, middle], losses)
    edges = rp.edge_candidates(evaluation, by_name, MEASURED)

    assert [candidate.name for candidate, _ in edges] == ["spectral_q001"]


def test_round_two_fills_the_budget_by_merit_and_never_exceeds_it() -> None:
    survivors = [
        (rp.Candidate(name=f"s{index}", term="spectral", quota=0.1, weight=1.0), merit)
        for index, merit in enumerate((0.010, 0.008, 0.006, 0.004), start=1)
    ]
    edge = rp.Candidate(name="e1", term="spectral", quota=1.0, weight=2.0, origin="edge")

    chosen, left = rp.select_round_two(survivors, [(edge, 0.009)], run_budget=9)
    assert [candidate.name for candidate in chosen] == ["s1", "e1", "s2", "s3"]
    assert [candidate.name for candidate, _ in left] == ["s4"]

    chosen, _ = rp.select_round_two(survivors, [(edge, 0.009)], run_budget=5)
    assert [candidate.name for candidate in chosen] == ["s1", "e1"]

    chosen, left = rp.select_round_two(survivors, [(edge, 0.009)], run_budget=1)
    assert chosen == [] and len(left) == 5


# ------------------------------------------------------------------ configuration text


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def test_yaml_numbers_are_read_back_as_numbers() -> None:
    assert rp.yaml_number(3e-5) == "0.00003"
    assert rp.yaml_number(42.39) == "42.39"
    assert rp.yaml_number(0.0) == "0.0"
    assert yaml.safe_load("x: " + rp.yaml_number(3e-5))["x"] == 3e-5


def test_missing_key_in_the_base_text_is_an_error() -> None:
    with pytest.raises(rp.SearchError, match="not found"):
        rp.set_yaml_scalars("training:\n  epochs: 40\n", {("training", "nope"): "1"})


def test_run_config_differs_from_t0_only_where_expected(tmp_path: Path) -> None:
    text = rp.render_config(
        BASE_CONFIG_TEXT,
        comment="run",
        models_subdir="ricerca_perdita_h/x_e40",
        artifacts_subdir="artifacts_x_e40",
        term="spectral",
        weight=0.5,
        continuation_epochs=41,
        seed=1235,
    )
    base = Config.load(_write(tmp_path, "base.yaml", BASE_CONFIG_TEXT), project_root=tmp_path)
    new = Config.load(_write(tmp_path, "new.yaml", text), project_root=tmp_path)

    differences = rp.config_differences(base, new)

    assert set(differences) == {
        "paths.artifacts_subdir",
        "paths.models_subdir",
        "training.epochs",
        "training.learning_rate",
        "training.lr_schedule",
        "training.ema_decay",
        "training.early_stopping_patience",
        "training.loss_weights.spectral",
        "training.seed",
    }
    assert new.training.epochs == 41
    assert new.training.learning_rate == pytest.approx(3e-5)
    assert new.training.lr_schedule == "constant"
    assert new.training.ema_decay == 0.0
    assert new.training.early_stopping_patience == 0
    assert new.training.loss_weights.spectral == 0.5
    assert new.training.seed == 1235
    # Same file, same line endings: only the touched lines change.
    assert text.count("\r\n") == BASE_CONFIG_TEXT.count("\r\n")
    assert text.count("\n") == BASE_CONFIG_TEXT.count("\n")
    changed = [
        pair
        for pair in zip(BASE_CONFIG_TEXT.splitlines(), text.splitlines(), strict=True)
        if pair[0] != pair[1]
    ]
    assert len(changed) == 10  # the header and the nine edited values


def test_winner_config_changes_only_the_weight_and_the_folders(tmp_path: Path) -> None:
    text = rp.render_config(
        BASE_CONFIG_TEXT,
        comment="trial C",
        models_subdir=rp.WINNER_NAME,
        artifacts_subdir=f"artifacts_{rp.WINNER_NAME}",
        term="water_budget",
        weight=0.66,
    )
    base = Config.load(_write(tmp_path, "base.yaml", BASE_CONFIG_TEXT), project_root=tmp_path)
    winner = Config.load(_write(tmp_path, "winner.yaml", text), project_root=tmp_path)

    assert set(rp.config_differences(base, winner)) == {
        "training.loss_weights.water_budget",
        "paths.models_subdir",
        "paths.artifacts_subdir",
    }
    assert winner.training.epochs == base.training.epochs
    assert winner.training.lr_schedule == "cosine"


def test_header_comment_keeps_the_line_ending() -> None:
    assert rp.replace_header_comment("# old\r\nregion:\r\n", "new") == "# new\r\nregion:\r\n"
    assert rp.replace_header_comment("region:\n", "new") == "# new\nregion:\n"


# ------------------------------------------------------------------ a fake project


def _nothing_wins(name: str) -> float:
    """Controls at 3.0; every candidate is slightly worse, each by a distinct amount."""
    if name == "control_a":
        return 3.0
    if name == "control_b":
        return 3.0005
    return 3.01 + 0.001 * GRID_ORDER.get(name, 99)


def _spectral_wins(name: str) -> float:
    """spectral at 30% of the guide gradient improves 0.8%; every other candidate is worse."""
    return 3.0 * (1 - 0.008) if name == "spectral_q030" else _nothing_wins(name)


class Project:
    """A throwaway project tree with T0, two finished satellite trials and a fake trainer."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bench = root / "bench"
        self.launches: list[tuple[str, str]] = []
        self.queue_started = 0
        self.verified: list[Path] = []
        self.fail: dict[str, int] = {}
        self.exit_codes: dict[str, int] = {}
        self.interrupt_after: int | None = None
        self.busy_calls = 0
        self.sleeps: list[float] = []
        self.sleep_limit: int | None = None
        self.queue_effect: Callable[[], None] = lambda: None
        self.ifs_phases: list[tuple[str, str]] = []
        self.quotas = dict(SCENARIO_MEASURED)
        self.loss_of: Callable[[str], float] = _nothing_wins
        self.metrics_of: Callable[[str], dict[str, float]] = lambda name: {}
        # Per run name (or "measure"): exit code and output of each scripted crash, in order.
        self.crashes: dict[str, list[tuple[int, str]]] = {}
        self.memory_readings: list[float] = []
        (root / "configs").mkdir(parents=True)
        (root / "configs" / f"{rp.BASE_NAME}.yaml").write_bytes(BASE_CONFIG_TEXT.encode("utf-8"))
        self._write_base_run()
        (root / "scripts").mkdir()
        (root / "scripts" / "coda_sat.txt").write_text(
            "# trials\n" + "\n".join(SATELLITE_TRIALS) + "\n", encoding="utf-8"
        )
        for trial in SATELLITE_TRIALS:
            (root / "configs" / f"{trial}.yaml").write_text("x: 1\n", encoding="utf-8")
            self.finish_trial(trial)
        self.measure = root / "logs" / "norme_perdita_h_t0.json"
        self.write_measure()
        self.settings = rp.Settings(
            root=root,
            max_hours=1000.0,
            state_path=root / "logs" / "ricerca_perdita_h.json",
            log_path=self.bench / "ricerca_perdita.log",
            flags_dir=self.bench / "supervisore",
            work_priority="inherit",
            poll_seconds=0.0,
        )

    def _write_base_run(self) -> None:
        latest = self.root / "models" / rp.BASE_NAME / "fold_94" / "latest"
        latest.mkdir(parents=True)
        (latest / "metadata.json").write_text(
            json.dumps({"epoch": 39, "completed": True}), encoding="utf-8"
        )
        history = [{"epoch": index, "seconds": 2700.0 + index} for index in range(40)]
        (latest / "training_state.json").write_text(
            json.dumps({"epoch": 39, "completed": True, "history": history}), encoding="utf-8"
        )

    def finish_trial(self, name: str) -> None:
        fold = self.root / "models" / name / "fold_94"
        (fold / "latest").mkdir(parents=True, exist_ok=True)
        (fold / "latest" / "metadata.json").write_text(
            json.dumps({"epoch": 39, "completed": True}), encoding="utf-8"
        )
        (fold / "weights.npz").write_bytes(b"w")

    def write_measure(self) -> None:
        self.measure.parent.mkdir(parents=True, exist_ok=True)
        points = [{"quote": dict(self.quotas)}, {"quote": dict(self.quotas)}]
        self.measure.write_text(json.dumps({"misure": points}), encoding="utf-8")

    def write_finished_state(self, winner: dict[str, Any] | None) -> None:
        """The state file of a search that already ended, to test the chain after it."""
        if winner is not None:
            winner_config = self.root / "configs" / f"{rp.WINNER_NAME}.yaml"
            winner_config.write_text("x: 1\n", encoding="utf-8")
        state = {
            "version": rp.STATE_VERSION,
            "status": {
                "phase": "done",
                "outcome": "winner" if winner else "no_winner",
                "failed_runs": [],
                "warnings": [],
            },
            "decision": {"winner": winner},
            "candidates": [],
            "runs": {},
            "ifs_evaluations": {},
            "evaluations": {},
            "measurement": None,
            "round_two": None,
        }
        self.settings.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.state_path.write_text(json.dumps(state), encoding="utf-8")

    # -- injected collaborators

    def processes(self) -> list[tuple[int, str]]:
        if self.busy_calls > 0:
            self.busy_calls -= 1
            return [(4242, "python.exe -u scripts\\train_model.py --config x.yaml")]
        return []

    def sleep(self, seconds: float) -> None:
        self.launches.append(("sleep", ""))
        self.sleeps.append(seconds)
        if self.sleep_limit is not None and len(self.sleeps) > self.sleep_limit:
            raise RuntimeError("power cut")

    def launch(self, argv: list[str], log_path: Path) -> int:
        scripts = ("train_model.py", "misura_norme_perdita.py", "valuta_per_quota.py")
        script = next((part for part in argv if part.endswith(scripts)), "?")
        if script.endswith("valuta_per_quota.py"):
            name = Path(argv[argv.index("--ingressi-ifs") - 1]).stem
            self.launches.append(("ifs", name))
            board = json.loads(self.settings.board_path.read_text(encoding="utf-8"))
            self.ifs_phases.append((name, board["status"]["phase"]))
            return self.exit_codes.get(f"ifs:{name}", 0)
        if script.endswith("misura_norme_perdita.py"):
            self.launches.append(("measure", ""))
            if self.crashes.get("measure"):
                return self._crash("measure", log_path)
            self.write_measure()
            return 0
        config_path = self.root / argv[argv.index("--config") + 1]
        name = config_path.stem
        self.launches.append(("train", name))
        started = sum(1 for kind, _ in self.launches if kind == "train")
        if self.interrupt_after is not None and started > self.interrupt_after:
            fold = self.settings.runs_dir / name / "fold_94"
            (fold / "latest").mkdir(parents=True, exist_ok=True)
            (fold / "norm_stats.parquet").write_bytes(b"partial")
            raise RuntimeError("power cut")
        if self.crashes.get(name):
            return self._crash(name, log_path)
        if self.fail.get(name, 0) > 0:
            self.fail[name] -= 1
            return 1
        self._write_run(name, config_path)
        return 0

    def _crash(self, key: str, log_path: Path) -> int:
        code, output = self.crashes[key].pop(0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(output)
        return code

    def memory(self) -> float:
        return self.memory_readings.pop(0) if self.memory_readings else 50.0

    def _write_run(self, name: str, config_path: Path) -> None:
        candidate_name, _, epoch_text = name.rpartition("_e")
        epoch = int(epoch_text)
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        # One more epoch than the source and no early stop, or the run would not reach `epoch`.
        assert payload["training"]["epochs"] == epoch + 1
        assert payload["training"]["early_stopping_patience"] == 0
        # What train.py records in latest/metadata.json for the config it was given.
        fingerprint = impronta_configurazione(Config.load(config_path, project_root=self.root))
        weights = payload["training"]["loss_weights"]
        term = next((key for key in rp.TERMS if weights[key] > 0), None)
        candidate = (
            rp.Candidate(name=candidate_name, term=term, quota=None, weight=weights[term])
            if term
            else None
        )
        result = _result(
            self.loss_of(candidate_name),
            candidate,
            metrics=self.metrics_of(candidate_name),
            epoch=epoch,
        )
        fold = self.settings.runs_dir / name / "fold_94"
        latest = fold / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / "metadata.json").write_text(
            json.dumps(
                {
                    "epoch": epoch,
                    "completed": True,
                    "provenienza": {"impronta_configurazione": fingerprint},
                }
            ),
            encoding="utf-8",
        )
        record = {
            "epoch": epoch,
            "val_loss": result.val_loss,
            "val_components": result.val_components,
            "seconds": 2700.0,
        }
        (latest / "training_state.json").write_text(
            json.dumps({"epoch": epoch, "completed": True, "history": [record]}),
            encoding="utf-8",
        )
        for heavy in (fold / "weights.npz", latest / "weights.npz", latest / "training_state.npz"):
            heavy.write_bytes(b"w")
        saved = fold / "epoche" / f"epoca_{epoch:03d}"
        saved.mkdir(parents=True, exist_ok=True)
        (saved / "weights.npz").write_bytes(b"w")

    def start_queue(self) -> None:
        self.queue_started += 1
        self.launches.append(("queue", ""))
        self.queue_effect()

    def verify(self, config: Path) -> tuple[bool, str]:
        self.verified.append(config)
        return True, "  lanciabile"

    def search(self, *, chain: bool = False) -> rp.Search:
        return rp.Search(
            self.settings,
            chain=chain,
            launch=self.launch,
            processes=self.processes,
            sleep=self.sleep,
            verify=self.verify,
            start_queue=self.start_queue,
            memory=self.memory,
        )

    def prepared_search(self, *, chain: bool = True) -> rp.Search:
        """A search with its state loaded and T0 read, to call one stage on its own."""
        search = self.search(chain=chain)
        search._load_or_create_state()
        search._read_base()
        return search

    def state(self) -> dict[str, Any]:
        return json.loads(self.settings.state_path.read_text(encoding="utf-8"))

    def trains(self) -> list[str]:
        return [name for kind, name in self.launches if kind == "train"]


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


@pytest.fixture(scope="module")
def winner_run(tmp_path_factory: pytest.TempPathFactory) -> Project:
    """One complete search in which spectral at 30% wins, shared by the read-only checks."""
    finished = Project(tmp_path_factory.mktemp("winner"))
    finished.loss_of = _spectral_wins
    assert finished.search().run() == 0
    return finished


# ------------------------------------------------------------------ the search end to end


def test_a_full_search_finds_the_winner_and_writes_everything(winner_run: Project) -> None:
    state = winner_run.state()
    assert state["status"]["phase"] == "done"
    assert state["status"]["outcome"] == "winner"
    decision = state["decision"]
    assert decision["winner"]["name"] == "spectral_q030"
    assert decision["winner"]["weight"] == pytest.approx(0.6)
    assert decision["epoch"] == 42
    assert state["round_two"]["final_epoch"] == 42
    trains = winner_run.trains()
    grid = [f"{term}_{label}_e40" for term in SCENARIO_MEASURED for label in QUOTA_LABELS]
    assert trains[:8] == ["control_a_e40", "control_b_e40", *grid]
    # Round 2: the edge candidate starts from T0 and needs 3 epochs, the others 2 more.
    entrants = {"spectral_q030", "spectral_q003", "spectral_q010", "gradient_q003", "spectral_q100"}
    assert set(state["round_two"]["entrants"]) == entrants
    assert trains[8] == "spectral_q100_e40"
    assert set(trains[9:16]) == {f"{name}_e41" for name in entrants | set(rp.CONTROL_NAMES)}
    assert set(trains[16:]) == {f"{name}_e42" for name in entrants | set(rp.CONTROL_NAMES)}
    assert len(trains) == 23


def test_the_winner_config_is_t0_plus_the_weight_and_was_verified(winner_run: Project) -> None:
    root = winner_run.root
    winner_path = root / "configs" / f"{rp.WINNER_NAME}.yaml"

    assert winner_path.exists() and winner_run.verified == [winner_path]
    winner = Config.load(winner_path, project_root=root)
    base = Config.load(root / "configs" / f"{rp.BASE_NAME}.yaml", project_root=root)
    assert winner.training.loss_weights.spectral == pytest.approx(0.6)
    assert set(rp.config_differences(base, winner)) == {
        "training.loss_weights.spectral",
        "paths.models_subdir",
        "paths.artifacts_subdir",
    }
    reports = list((root / "agent" / "research").glob("*_ricerca_perdita_h.md"))
    assert len(reports) == 1
    text = reports[0].read_text(encoding="utf-8")
    assert "spectral_q030" in text and "Vince" in text


def test_weights_of_discarded_runs_are_deleted_but_histories_stay(winner_run: Project) -> None:
    runs = winner_run.settings.runs_dir
    discarded = runs / "gradient_q030_e40" / "fold_94"

    assert not (discarded / "weights.npz").exists()
    assert not (discarded / "latest" / "training_state.npz").exists()
    assert not (discarded / "epoche").exists()
    assert (discarded / "latest" / "training_state.json").exists()
    assert (discarded / "latest" / "metadata.json").exists()
    # The winner's last step is kept for inspection; its earlier steps are pruned.
    assert (runs / "spectral_q030_e42" / "fold_94" / "weights.npz").exists()
    assert not (runs / "spectral_q030_e41" / "fold_94" / "weights.npz").exists()
    assert not (runs / "spectral_q030_e40" / "fold_94" / "weights.npz").exists()


def test_a_second_run_after_the_end_changes_nothing(winner_run: Project) -> None:
    launches = list(winner_run.launches)

    assert winner_run.search().run() == 0

    assert winner_run.launches == launches


def test_the_board_summary_is_small_and_complete(winner_run: Project) -> None:
    path = winner_run.settings.board_path
    board = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "ricerca_perdita_h_quadro.json"
    assert board["status"]["phase"] == "done"
    assert board["status"]["outcome"] == "winner"
    assert board["decision"]["winner"]["name"] == "spectral_q030"
    assert board["round_two"]["final_epoch"] == 42
    assert set(board["quotas"]) == set(SCENARIO_MEASURED)
    assert path.stat().st_size < 5_000


def test_without_a_winner_no_config_is_written(project: Project) -> None:
    assert project.search().run() == 0

    state = project.state()
    assert state["status"]["outcome"] == "no_winner"
    assert state["decision"]["winner"] is None
    assert not (project.root / "configs" / f"{rp.WINNER_NAME}.yaml").exists()
    assert project.verified == []
    report = next((project.root / "agent" / "research").glob("*_ricerca_perdita_h.md"))
    assert "Nessun vincitore" in report.read_text(encoding="utf-8")


def test_a_term_that_hurts_a_readable_metric_cannot_win(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.metrics_of = lambda name: (
        {"tcc_mae_percentage_points": 10.0 * 1.02} if name.startswith("spectral") else {}
    )

    project.search().run()

    decision = project.state()["decision"]
    assert decision["winner"] is None
    assert "worsen" in decision["reason"]


def test_an_interrupted_search_resumes_without_repeating_finished_runs(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.interrupt_after = 5

    with pytest.raises(RuntimeError, match="power cut"):
        project.search().run()

    started = project.trains()
    assert len(started) == 6  # five finished, the sixth was cut
    assert (project.settings.runs_dir / started[5] / "fold_94").exists()
    assert not project.settings.state_path.with_suffix(".lock").exists()

    project.interrupt_after = None
    project.launches.clear()
    assert project.search().run() == 0

    relaunched = project.trains()
    assert relaunched[0] == started[5]
    assert not set(started[:5]) & set(relaunched)
    assert project.state()["decision"]["winner"]["name"] == "spectral_q030"


def test_a_run_gets_two_attempts_then_its_candidate_is_dropped(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.fail = {"gradient_q010_e40": 2, "gradient_q030_e40": 1}

    assert project.search().run() == 0

    state = project.state()
    assert state["status"]["failed_runs"] == ["gradient_q010_e40"]
    candidates = {item["name"]: item for item in state["candidates"]}
    assert candidates["gradient_q010"]["status"] == "failed"
    assert candidates["gradient_q030"]["status"] != "failed"
    assert state["status"]["outcome"] == "winner"
    assert project.trains().count("gradient_q010_e40") == 2
    assert project.trains().count("gradient_q030_e40") == 2


def test_a_failed_control_stops_the_search_with_an_error(project: Project) -> None:
    project.fail = {"control_b_e40": 2}

    assert project.search().run() == 1

    status = project.state()["status"]
    assert status["phase"] == "error" and status["outcome"] == "error"
    assert "control_b" in status["error"]


def test_a_restart_gives_the_failed_runs_new_attempts(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.fail = {"control_b_e40": 2}
    assert project.search().run() == 1

    project.fail = {}
    assert project.search().run() == 0

    state = project.state()
    assert state["status"]["outcome"] == "winner"
    assert state["status"]["failed_runs"] == []
    assert project.trains().count("control_b_e40") == 3  # two failures, then the retry


def test_a_restart_in_round_two_does_not_retry_a_round_one_failure(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.fail = {"gradient_q010_e40": 2}
    project.interrupt_after = 10  # round 1 took 9 launches: the second launch of round 2 is cut

    with pytest.raises(RuntimeError, match="power cut"):
        project.search().run()
    assert project.state()["round_two"] is not None

    project.interrupt_after = None
    project.launches.clear()
    assert project.search().run() == 0

    assert "gradient_q010_e40" not in project.trains()
    state = project.state()
    assert state["status"]["failed_runs"] == ["gradient_q010_e40"]
    assert state["decision"]["winner"]["name"] == "spectral_q030"


def _pin_time(search: rp.Search, *, per_run: float, used: float) -> None:
    search.seconds_per_run = lambda: per_run  # type: ignore[method-assign]
    search._used_seconds = lambda: used  # type: ignore[method-assign]


def test_the_cap_cuts_round_two_but_never_the_controls(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.settings.max_hours = 14.0
    search = project.search()
    _pin_time(search, per_run=3600.0, used=8 * 3600.0)  # 6 runs left: 4 for the controls

    assert search.run() == 0

    round_two = project.state()["round_two"]
    assert round_two["final_epoch"] == 42
    assert round_two["entrants"] == ["spectral_q030"]
    assert len(round_two["left_out"]) == 4  # three survivors and the edge candidate
    assert {"control_a_e42", "control_b_e42", "spectral_q030_e42"} <= set(project.trains())
    assert project.state()["decision"]["winner"]["name"] == "spectral_q030"


def test_no_room_in_the_cap_decides_on_round_one(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.settings.max_hours = 8.5
    search = project.search()
    _pin_time(search, per_run=3600.0, used=8 * 3600.0)

    assert search.run() == 0

    state = project.state()
    assert state["round_two"]["final_epoch"] == 40
    assert state["decision"]["epoch"] == 40
    assert state["decision"]["winner"]["name"] == "spectral_q030"
    assert all(not name.endswith(("_e41", "_e42")) for name in project.trains())


def test_round_one_that_does_not_fit_the_cap_is_refused(project: Project) -> None:
    project.settings.max_hours = 5.0

    assert project.search().run() == 1

    assert "cap" in project.state()["status"]["error"]
    assert project.trains() == []


def test_the_search_waits_while_the_xpu_is_busy(project: Project) -> None:
    project.busy_calls = 2
    project.interrupt_after = 0  # the first training ends the test

    with pytest.raises(RuntimeError, match="power cut"):
        project.search().run()

    assert project.launches == [("sleep", ""), ("sleep", ""), ("train", "control_a_e40")]


def test_each_run_extends_the_previous_one(project: Project) -> None:
    search = project.prepared_search(chain=False)
    candidate = rp.Candidate(name="spectral_q030", term="spectral", quota=0.3, weight=0.6)

    first = search._train_command(candidate, 40)
    second = search._train_command(candidate, 41)

    assert first[first.index("--estendi-da") + 1] == str(Path("configs") / f"{rp.BASE_NAME}.yaml")
    assert second[second.index("--estendi-da") + 1] == str(
        Path("models") / "ricerca_perdita_h" / "spectral_q030_e40.yaml"
    )
    for flag, value in (("--fold", "94"), ("--device", "xpu"), ("--num-workers", "2")):
        assert first[first.index(flag) + 1] == value
    assert "--resume" not in first


def test_run_folders_match_what_train_model_will_use(project: Project) -> None:
    search = project.prepared_search(chain=False)
    candidate = rp.Candidate(name="spectral_q030", term="spectral", quota=0.3, weight=0.6)

    path = search.write_run_config(candidate, 41)

    config = Config.load(path, project_root=project.root)
    assert config.fold_dir(94) == search.fold_dir_of_run(candidate, 41).resolve()
    assert config.training.epochs == 42


# ------------------------------------------------------------------ falls for lack of memory

MEMORY_ERROR = 'Traceback (most recent call last):\n  File "train_model.py"\nMemoryError\n'


def _gradient_q010() -> rp.Candidate:
    return rp.Candidate(name="gradient_q010", term="gradient", quota=0.1, weight=2.5)


def _search_log(project: Project) -> str:
    return (project.bench / "ricerca_perdita.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "line",
    [
        "Couldn't open shared file mapping: <00000216F7C3E7C2>, error code: <1455>",
        "MemoryError",
        "numpy._core._exceptions._ArrayMemoryError: Unable to allocate 8.38 MiB for an array",
        "RuntimeError: bad allocation",
        "RuntimeError: A Level Zero error occurred: 0x70000003",
        "Error allocating memory!",
    ],
)
def test_the_memory_errors_of_the_failed_runs_are_recognised(line: str) -> None:
    assert rp.is_memory_failure(1, f"epoch 40\n{line}\n")


def test_other_failures_are_not_taken_for_lack_of_memory() -> None:
    assert not rp.is_memory_failure(1, "KeyError: 'tp'\n")
    assert not rp.is_memory_failure(1, "RuntimeError: A Level Zero error occurred: 0x70000001\n")
    assert rp.is_memory_failure(-9, "") and rp.is_memory_failure(0xC0000005, "")


def test_only_what_the_attempt_appended_to_the_log_is_read(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"MemoryError\n")
    offset = log.stat().st_size
    with log.open("ab") as handle:
        handle.write(b"x" * 50 + b"KeyError\n")

    assert rp.read_log_since(log, offset) == "x" * 50 + "KeyError\n"
    assert rp.read_log_since(log, offset, limit=9) == "KeyError\n"
    assert rp.read_log_since(tmp_path / "missing.log", 0) == ""


@pytest.mark.skipif(os.name != "nt", reason="the commit charge is read through psapi on Windows")
def test_committed_memory_comes_from_the_commit_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_fallback() -> None:
        raise AssertionError("the RAM in use was read instead of the commit charge")

    monkeypatch.setattr(rp.psutil, "virtual_memory", no_fallback)

    assert 0.0 < rp.committed_memory_percent() <= 100.0


def test_a_fall_for_lack_of_memory_waits_for_memory_and_keeps_the_attempts(
    project: Project,
) -> None:
    project.loss_of = _spectral_wins
    run = "gradient_q010_e40"
    run_log = project.bench / "ricerca_perdita" / f"{run}.log"
    run_log.parent.mkdir(parents=True)
    run_log.write_text("an earlier chain\n" + MEMORY_ERROR, encoding="utf-8")
    project.crashes = {
        run: [
            (1, "ValueError: shapes do not match\n"),  # a defect: the old MemoryError is not read
            (1, MEMORY_ERROR),
            (1, "RuntimeError: bad allocation\n"),
            (1, "Couldn't open shared file mapping: <0A>, error code: <1455>\n"),
        ]
    }
    project.memory_readings = [97.0, 91.0, 60.0]

    assert project.search().run() == 0

    state = project.state()
    record = state["runs"][run]
    assert (record["status"], record["failures"], record["memory_retries"]) == ("done", 1, 3)
    assert project.trains().count(run) == 5
    assert project.sleeps == [0.0, 0.0]  # 97% and 91% wait, 60% relaunches
    log = _search_log(project)
    assert f"{run} failed (exit 1), failure 1 of 2" in log
    assert f"{run} fell for lack of memory (exit 1), retry 1 of 6" in log
    assert "retry 3 of 6: waiting for committed memory below 85%" in log
    assert f"committed memory 60% after 0 min: retrying {run}\n" in log
    assert state["status"]["outcome"] == "winner"


@pytest.mark.parametrize("code", [-9, 0xC0000005])
def test_a_child_killed_by_the_system_counts_as_a_fall_for_lack_of_memory(
    project: Project, code: int
) -> None:
    search = project.prepared_search(chain=False)
    candidate = _gradient_q010()
    run = rp.run_name(candidate, 40)
    project.crashes = {run: [(code, "")]}

    assert search.ensure_run(candidate, 40)

    record = search.state["runs"][run]
    assert (record["failures"], record["memory_retries"]) == (0, 1)
    assert project.trains().count(run) == 2


def test_falls_beyond_the_memory_retries_count_as_failures(project: Project) -> None:
    search = project.prepared_search(chain=False)
    candidate = _gradient_q010()
    run = rp.run_name(candidate, 40)
    attempts = rp.MAX_MEMORY_RETRIES + rp.MAX_FAILURES
    project.crashes = {run: [(1, MEMORY_ERROR)] * attempts}

    assert not search.ensure_run(candidate, 40)

    record = search.state["runs"][run]
    assert (record["status"], record["memory_retries"], record["failures"]) == (
        "failed",
        rp.MAX_MEMORY_RETRIES,
        rp.MAX_FAILURES,
    )
    assert project.trains().count(run) == attempts
    assert search.state["status"]["failed_runs"] == [run]


def test_a_failure_without_a_memory_error_uses_an_attempt(project: Project) -> None:
    search = project.prepared_search(chain=False)
    candidate = _gradient_q010()
    run = rp.run_name(candidate, 40)
    project.crashes = {run: [(1, "KeyError: 'tp'\n")] * rp.MAX_FAILURES}

    assert not search.ensure_run(candidate, 40)

    record = search.state["runs"][run]
    assert (record["failures"], record["memory_retries"]) == (rp.MAX_FAILURES, 0)
    assert project.trains().count(run) == rp.MAX_FAILURES
    assert project.sleeps == []


def test_the_wait_for_memory_gives_up_after_an_hour(project: Project) -> None:
    project.settings.poll_seconds = 600.0
    project.memory_readings = [99.0] * 10
    search = project.prepared_search(chain=False)
    candidate = _gradient_q010()
    project.crashes = {rp.run_name(candidate, 40): [(1, MEMORY_ERROR)]}

    assert search.ensure_run(candidate, 40)

    assert project.sleeps == [600.0] * 6
    log = _search_log(project)
    assert "committed memory 99% after 60 min: retrying gradient_q010_e40 anyway" in log


def test_a_measurement_that_falls_for_lack_of_memory_is_retried(project: Project) -> None:
    project.measure.unlink()
    project.crashes = {"measure": [(1, MEMORY_ERROR)] * 3}  # more falls than attempts
    project.interrupt_after = 0  # the first training ends the test

    with pytest.raises(RuntimeError, match="power cut"):
        project.search().run()

    assert [kind for kind, _ in project.launches if kind != "sleep"] == ["measure"] * 4 + ["train"]


# ------------------------------------------------------------------ retrying the failures


def _fail_the_winner_in_round_one(project: Project) -> list[str]:
    """End a search without a winner (the would-be winner fails in round 1); its entrants."""
    project.loss_of = _spectral_wins
    project.fail = {"spectral_q030_e40": 2}
    assert project.search().run() == 0
    state = project.state()
    assert state["status"]["outcome"] == "no_winner"
    assert state["status"]["failed_runs"] == ["spectral_q030_e40"]
    project.launches.clear()
    project.settings.riprova_fallite = True
    return state["round_two"]["entrants"]


def test_retrying_the_failures_resets_them_and_reopens_the_search(project: Project) -> None:
    _fail_the_winner_in_round_one(project)

    search = project.prepared_search(chain=False)

    record = search.state["runs"]["spectral_q030_e40"]
    assert (record["status"], record["failures"], record["memory_retries"]) == ("pending", 0, 0)
    candidate = search.candidates["spectral_q030"]
    assert (candidate.status, candidate.reason) == ("active", None)
    status = search.state["status"]
    assert (status["phase"], status["outcome"], status["failed_runs"]) == ("starting", None, [])
    assert search.state["decision"] is None
    assert not search._outcome_known()
    assert "reset run(s) spectral_q030_e40; candidate(s) spectral_q030" in _search_log(project)


def test_a_late_entrant_joins_round_two_and_the_decision(project: Project) -> None:
    entrants = _fail_the_winner_in_round_one(project)

    assert project.search().run() == 0

    # Only the reset run and its round-2 epochs: nothing finished is repeated.
    assert project.trains() == ["spectral_q030_e40", "spectral_q030_e41", "spectral_q030_e42"]
    state = project.state()
    late = state["round_two"]["late_entrants"]
    assert [(item["name"], item["promoted"]) for item in late] == [("spectral_q030", True)]
    assert late[0]["improvement"] == pytest.approx(0.008)
    assert state["round_two"]["entrants"] == entrants
    decision = state["decision"]
    assert decision["epoch"] == 42
    assert sorted(decision["finalists"]) == sorted([*entrants, "spectral_q030"])
    assert decision["winner"]["name"] == "spectral_q030"
    assert state["status"]["outcome"] == "winner"
    assert state["status"]["failed_runs"] == []
    report = next((project.root / "agent" / "research").glob("*_ricerca_perdita_h.md"))
    text = report.read_text(encoding="utf-8")
    assert "`spectral_q030`: +0.800% al primo giro, portato al secondo giro" in text


def test_a_late_entrant_below_the_weakest_entrant_is_dropped(project: Project) -> None:
    project.fail = {"gradient_q030_e40": 2}  # the weakest candidate: nobody wins anyway
    assert project.search().run() == 0
    assert project.state()["status"]["outcome"] == "no_winner"
    project.launches.clear()
    project.settings.riprova_fallite = True

    assert project.search().run() == 0

    assert project.trains() == ["gradient_q030_e40"]
    state = project.state()
    candidate = next(item for item in state["candidates"] if item["name"] == "gradient_q030")
    assert (candidate["status"], candidate["reason"]) == (
        "dropped",
        "not promoted to round 2 (late)",
    )
    late = state["round_two"]["late_entrants"]
    assert [(item["name"], item["promoted"]) for item in late] == [("gradient_q030", False)]
    assert late[0]["improvement"] < min(
        state["evaluations"]["40"]["scores"][name]["improvement"]
        for name in state["round_two"]["entrants"]
    )
    assert "gradient_q030" not in state["decision"]["finalists"]
    assert state["status"]["outcome"] == "no_winner"
    fold = project.settings.runs_dir / "gradient_q030_e40" / "fold_94"
    assert not (fold / "weights.npz").exists()
    assert (fold / "latest" / "training_state.json").exists()


def test_without_round_two_a_late_entrant_stays_a_round_one_finalist(project: Project) -> None:
    project.loss_of = _spectral_wins
    project.fail = {"spectral_q030_e40": 2}
    project.settings.max_hours = 8.5
    search = project.search()
    _pin_time(search, per_run=3600.0, used=8 * 3600.0)
    assert search.run() == 0
    assert project.state()["round_two"]["final_epoch"] == 40
    project.launches.clear()
    project.settings.riprova_fallite = True

    assert project.search().run() == 0

    assert project.trains() == ["spectral_q030_e40"]
    state = project.state()
    late = state["round_two"]["late_entrants"]
    assert [(item["name"], item["promoted"]) for item in late] == [("spectral_q030", False)]
    assert state["decision"]["epoch"] == 40
    assert state["decision"]["winner"]["name"] == "spectral_q030"


def test_retrying_the_failures_is_refused_after_a_winner(project: Project) -> None:
    project.write_finished_state(WINNER)
    before = project.settings.state_path.read_bytes()
    project.settings.riprova_fallite = True

    with pytest.raises(rp.SearchError, match="has a winner"):
        project.search(chain=True).run()

    assert project.settings.state_path.read_bytes() == before
    assert project.launches == [] and project.queue_started == 0


def test_retrying_without_failures_changes_nothing(project: Project) -> None:
    assert project.search().run() == 0
    before = project.settings.state_path.read_bytes()
    project.launches.clear()
    project.settings.riprova_fallite = True

    assert project.search().run() == 0

    assert project.launches == []
    assert project.settings.state_path.read_bytes() == before
    assert "--riprova-fallite: no failed run or candidate, nothing to reset" in _search_log(project)


# ------------------------------------------------------------------ the chain


def test_the_chain_waits_then_evaluates_with_ifs_inputs_before_measuring(project: Project) -> None:
    project.measure.unlink()
    project.interrupt_after = 0  # the first training ends the test: only the order matters
    polls = {"count": 0}

    def processes() -> list[tuple[int, str]]:
        polls["count"] += 1
        return [(100, CHAIN_QUEUE)] if polls["count"] <= 3 else []

    search = project.search(chain=True)
    search._processes = processes

    with pytest.raises(RuntimeError, match="power cut"):
        search.run()

    steps = [(kind, name) for kind, name in project.launches if kind != "sleep"]
    assert steps == [
        ("ifs", SATELLITE_TRIALS[0]),
        ("ifs", SATELLITE_TRIALS[1]),
        ("measure", ""),
        ("train", "control_a_e40"),
    ]
    assert polls["count"] > 3
    flags = project.settings.flags_dir
    assert all((flags / f"valuta_ifs_{name}.ok").exists() for name in SATELLITE_TRIALS)


def test_the_ifs_evaluation_command_is_the_one_the_author_asked_for(project: Project) -> None:
    command = project.search().ifs_evaluation_command(SATELLITE_TRIALS[1])

    assert command[0] == str(project.root / ".venv-local" / "Scripts" / "python.exe")
    assert command[1:] == [
        "-u",
        str(Path("scripts") / "valuta_per_quota.py"),
        "--config",
        str(Path("configs") / f"{rp.BASE_NAME}.yaml"),
        "--config",
        str(Path("configs") / f"{SATELLITE_TRIALS[1]}.yaml"),
        "--ingressi-ifs",
        "--threads",
        "4",
    ]


def test_ifs_evaluations_run_one_after_the_other_and_leave_a_flag(project: Project) -> None:
    search = project.prepared_search()

    search._ifs_evaluations()

    assert [name for kind, name in project.launches if kind == "ifs"] == list(SATELLITE_TRIALS)
    flags = project.settings.flags_dir
    assert all((flags / f"valuta_ifs_{name}.ok").exists() for name in SATELLITE_TRIALS)
    assert {key: value["status"] for key, value in search.state["ifs_evaluations"].items()} == {
        name: "done" for name in SATELLITE_TRIALS
    }


def test_finished_ifs_evaluations_are_not_repeated(project: Project) -> None:
    flags = project.settings.flags_dir
    flags.mkdir(parents=True)
    (flags / f"valuta_ifs_{SATELLITE_TRIALS[0]}.ok").write_text("done", encoding="utf-8")
    search = project.prepared_search()

    search._ifs_evaluations()

    assert [name for kind, name in project.launches if kind == "ifs"] == [SATELLITE_TRIALS[1]]


def test_a_stopped_trial_is_evaluated_like_a_finished_one(project: Project) -> None:
    stopped = SATELLITE_TRIALS[0]
    shutil.rmtree(project.root / "models" / stopped / "fold_94" / "latest")
    flags = project.settings.flags_dir
    flags.mkdir(parents=True)
    (flags / f"fermata_{stopped}.txt").write_text("stopped on purpose", encoding="utf-8")
    search = project.prepared_search()

    search._ifs_evaluations()

    assert [name for kind, name in project.launches if kind == "ifs"] == list(SATELLITE_TRIALS)


def test_an_abandoned_trial_is_not_evaluated(project: Project) -> None:
    abandoned = SATELLITE_TRIALS[1]
    shutil.rmtree(project.root / "models" / abandoned / "fold_94")
    flags = project.settings.flags_dir
    flags.mkdir(parents=True)
    (flags / f"coda_{abandoned}.fallimenti").write_text("2", encoding="utf-8")
    search = project.prepared_search()

    search._ifs_evaluations()

    assert [name for kind, name in project.launches if kind == "ifs"] == [SATELLITE_TRIALS[0]]
    assert search.state["ifs_evaluations"][abandoned]["status"] == "skipped"


def test_a_failed_ifs_evaluation_is_a_warning_not_a_stop(project: Project) -> None:
    project.exit_codes = {f"ifs:{SATELLITE_TRIALS[0]}": 1}
    search = project.prepared_search()

    search._ifs_evaluations()

    records = search.state["ifs_evaluations"]
    assert records[SATELLITE_TRIALS[0]]["status"] == "failed"
    assert records[SATELLITE_TRIALS[1]]["status"] == "done"
    assert any(SATELLITE_TRIALS[0] in text for text in search.state["status"]["warnings"])
    evaluated = [name for kind, name in project.launches if kind == "ifs"]
    assert evaluated.count(SATELLITE_TRIALS[0]) == rp.MAX_FAILURES


def test_each_start_gives_a_failed_ifs_evaluation_two_attempts_and_one_warning(
    project: Project,
) -> None:
    failing = SATELLITE_TRIALS[0]
    project.exit_codes = {f"ifs:{failing}": 1}

    for _start in range(2):
        project.prepared_search()._ifs_evaluations()

    state = project.state()
    evaluated = [name for kind, name in project.launches if kind == "ifs"]
    assert evaluated.count(failing) == 2 * rp.MAX_FAILURES
    assert evaluated.count(SATELLITE_TRIALS[1]) == 1
    assert state["ifs_evaluations"][failing]["status"] == "failed"
    assert len([text for text in state["status"]["warnings"] if failing in text]) == 1

    project.exit_codes = {}
    project.prepared_search()._ifs_evaluations()

    state = project.state()
    assert state["ifs_evaluations"][failing]["status"] == "done"
    assert not [text for text in state["status"]["warnings"] if failing in text]


WINNER = {"name": "spectral_q030", "term": "spectral", "weight": 0.6, "quota": 0.3}


def test_the_chain_does_not_start_trial_c_without_a_winner(project: Project) -> None:
    project.write_finished_state(None)

    project.search(chain=True).run()

    assert project.queue_started == 0


def test_the_chain_restarts_the_trial_c_queue_after_a_reboot(project: Project) -> None:
    project.write_finished_state(WINNER)
    project.sleep_limit = 3  # the PC reboots while C is still training
    with pytest.raises(RuntimeError, match="power cut"):
        project.search(chain=True).run()
    assert project.queue_started == 1
    assert project.state()["status"]["phase"] == "trial_c"

    project.sleep_limit = None
    project.queue_effect = lambda: project.finish_trial(rp.WINNER_NAME)
    assert project.search(chain=True).run() == 0  # same command after the reboot

    assert project.queue_started == 2
    assert project.trains() == []
    assert project.state()["ifs_evaluations"][rp.WINNER_NAME]["status"] == "done"


def test_the_chain_does_not_start_a_second_trial_c_queue(project: Project) -> None:
    project.write_finished_state(WINNER)
    polls = {"count": 0}

    def processes() -> list[tuple[int, str]]:
        polls["count"] += 1
        if polls["count"] == 3:
            project.finish_trial(rp.WINNER_NAME)
        return [(7, TRIAL_C_QUEUE)] if polls["count"] <= 3 else []

    search = project.search(chain=True)
    search._processes = processes

    assert search.run() == 0

    assert project.queue_started == 0
    assert [name for kind, name in project.launches if kind == "ifs"] == [rp.WINNER_NAME]


def test_the_chain_waits_for_trial_c_then_evaluates_it_with_ifs_inputs(project: Project) -> None:
    project.write_finished_state(WINNER)
    polls = {"count": 0}

    def processes() -> list[tuple[int, str]]:
        if not project.queue_started:
            return []
        polls["count"] += 1
        if polls["count"] == 3:
            project.finish_trial(rp.WINNER_NAME)  # C completes, then its queue ends
        return [(7, TRIAL_C_QUEUE)] if polls["count"] <= 3 else []

    search = project.search(chain=True)
    search._processes = processes
    phases: list[str] = []
    save = search.save

    def recording_save() -> None:
        phases.append(search.state["status"]["phase"])
        save()

    search.save = recording_save  # type: ignore[method-assign]

    assert search.run() == 0

    assert project.queue_started == 1
    assert polls["count"] > 3
    assert project.ifs_phases == [(rp.WINNER_NAME, "trial_c_ifs_evaluation")]
    command = search.ifs_evaluation_command(rp.WINNER_NAME)
    assert command[command.index("--ingressi-ifs") - 3 :] == [
        str(Path("configs") / f"{rp.BASE_NAME}.yaml"),
        "--config",
        str(Path("configs") / f"{rp.WINNER_NAME}.yaml"),
        "--ingressi-ifs",
        "--threads",
        "4",
    ]
    changes = [phase for index, phase in enumerate(phases) if phases[index - 1 : index] != [phase]]
    assert changes == ["trial_c", "trial_c_ifs_evaluation", "done"]
    assert (project.settings.flags_dir / f"valuta_ifs_{rp.WINNER_NAME}.ok").exists()
    board = json.loads(project.settings.board_path.read_text(encoding="utf-8"))
    assert board["status"]["phase"] == "done"
    assert board["status"]["outcome"] == "winner"
    assert board["ifs_evaluations"][rp.WINNER_NAME] == "done"


def test_an_abandoned_trial_c_is_not_evaluated(project: Project) -> None:
    project.write_finished_state(WINNER)
    flags = project.settings.flags_dir

    def abandon() -> None:
        flags.mkdir(parents=True, exist_ok=True)
        (flags / f"coda_{rp.WINNER_NAME}.fallimenti").write_text("2", encoding="utf-8")

    project.queue_effect = abandon

    assert project.search(chain=True).run() == 0

    state = project.state()
    assert project.queue_started == 1
    assert not [name for kind, name in project.launches if kind == "ifs"]
    assert state["ifs_evaluations"][rp.WINNER_NAME]["status"] == "skipped"
    assert state["status"]["phase"] == "done"


def test_trial_c_starts_only_when_the_xpu_is_free(project: Project) -> None:
    project.write_finished_state(WINNER)
    project.queue_effect = lambda: project.finish_trial(rp.WINNER_NAME)
    evaluation = (5, "python.exe -u scripts\\valuta_per_quota.py --config x.yaml")

    def processes() -> list[tuple[int, str]]:
        return [evaluation] if len(project.sleeps) < 2 else []

    search = project.search(chain=True)
    search._processes = processes

    assert search.run() == 0

    assert [kind for kind, _ in project.launches][:3] == ["sleep", "sleep", "queue"]


def test_trial_c_that_ends_while_waiting_for_the_xpu_is_not_started_again(
    project: Project,
) -> None:
    project.write_finished_state(WINNER)
    training = (9, f"python.exe -u scripts\\train_model.py --config configs\\{rp.WINNER_NAME}.yaml")

    def processes() -> list[tuple[int, str]]:
        if len(project.sleeps) < 2:
            return [training]  # C left running by a queue that died
        project.finish_trial(rp.WINNER_NAME)
        return []

    search = project.search(chain=True)
    search._processes = processes

    assert search.run() == 0

    assert project.queue_started == 0
    assert [name for kind, name in project.launches if kind == "ifs"] == [rp.WINNER_NAME]


def test_the_chain_leaves_trial_c_alone_when_it_is_already_finished(project: Project) -> None:
    project.write_finished_state(WINNER)
    latest = project.root / "models" / rp.WINNER_NAME / "fold_94" / "latest"
    latest.mkdir(parents=True)
    (latest / "metadata.json").write_text(json.dumps({"completed": True}), encoding="utf-8")

    project.search(chain=True).run()

    assert project.queue_started == 0


def test_the_search_alone_never_starts_trial_c(project: Project) -> None:
    project.write_finished_state(WINNER)

    project.search(chain=False).run()

    assert project.queue_started == 0


# ------------------------------------------------------------------ process and trial probes


def test_xpu_jobs_match_the_scripts_that_need_the_xpu() -> None:
    processes = [
        (1, "python.exe -u scripts\\train_model.py --config a.yaml"),
        (2, "python.exe scripts\\rifinisci_modello.py"),
        (3, "python.exe scripts\\valuta_per_quota.py --config a"),
        (4, "python.exe scripts\\misura_norme_perdita.py"),
        (5, "python.exe scripts\\raccogli_operativo.py"),
        (6, "powershell.exe -File scripts\\supervisore.ps1"),
        (7, "python.exe scripts\\train_model.py"),
    ]

    jobs = rp.xpu_jobs(processes, ignore_pid=7)

    assert [pid for pid, _ in jobs] == [1, 2, 3, 4]


def test_the_satellite_queue_is_recognised_in_both_launch_forms() -> None:
    direct = "powershell.exe -File scripts\\coda_prove.ps1 -Elenco scripts\\coda_sat.txt -Worker 4"

    assert rp.satellite_queue_alive([(1, direct)])
    assert rp.satellite_queue_alive([(1, CHAIN_QUEUE)])
    assert not rp.satellite_queue_alive([(1, TRIAL_C_QUEUE)])
    assert not rp.satellite_queue_alive([])


def test_trial_status_follows_the_queue_and_the_stop_marker(project: Project) -> None:
    settings = project.settings
    name = SATELLITE_TRIALS[0]
    assert rp.trial_status(settings, name) == "done"
    assert rp.trial_status(settings, "no_such_trial") == "missing"

    shutil.rmtree(project.root / "models" / name / "fold_94" / "latest")
    assert rp.trial_status(settings, name) == "pending"

    flags = settings.flags_dir
    flags.mkdir(parents=True)
    (flags / f"coda_{name}.fallimenti").write_text("1", encoding="utf-8")
    assert rp.trial_status(settings, name) == "pending"
    (flags / f"coda_{name}.fallimenti").write_text("2", encoding="utf-8")
    assert rp.trial_status(settings, name) == "abandoned"
    (flags / f"fermata_{name}.txt").write_text("stopped on purpose", encoding="utf-8")
    assert rp.trial_status(settings, name) == "stopped"


def test_wait_blockers_ignore_finished_stopped_and_abandoned_trials(project: Project) -> None:
    settings = project.settings
    first, second = SATELLITE_TRIALS
    assert rp.wait_blockers(settings, []) == []

    shutil.rmtree(project.root / "models" / first / "fold_94" / "latest")
    assert any(first in reason for reason in rp.wait_blockers(settings, []))

    flags = settings.flags_dir
    flags.mkdir(parents=True)
    (flags / f"fermata_{first}.txt").write_text("x", encoding="utf-8")
    assert rp.wait_blockers(settings, []) == []

    training = [(9, f"python.exe -u scripts\\train_model.py --config configs\\{second}.yaml")]
    assert any("is training" in reason for reason in rp.wait_blockers(settings, training))


def test_satellite_trials_come_from_the_queue_list(project: Project) -> None:
    assert rp.satellite_trials(project.settings) == list(SATELLITE_TRIALS)
    (project.root / "scripts" / "coda_sat.txt").write_text("# only\nh_a\n\n", encoding="utf-8")
    assert rp.satellite_trials(project.settings) == ["h_a"]
    (project.root / "scripts" / "coda_sat.txt").unlink()
    assert rp.satellite_trials(project.settings) == list(rp.SATELLITE_TRIALS)


# ------------------------------------------------------------------ dry run and estimates


def test_launch_process_returns_the_exit_code_and_appends_to_the_log(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "run.log"

    ok = rp.launch_process([sys.executable, "-c", "print('hello')"], log, tmp_path, lambda: None)
    failed = rp.launch_process(
        [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"],
        log,
        tmp_path,
        lambda: None,
    )

    assert (ok, failed) == (0, 3)
    text = log.read_text(encoding="utf-8")
    assert "hello" in text and "boom" in text


def test_the_process_list_includes_this_process() -> None:
    found = {pid: command for pid, command in rp.list_processes()}

    assert os.getpid() in found
    assert "python" in found[os.getpid()].lower()


# ------------------------------------------------------------------ dry run and estimates


def test_dry_run_prints_the_plan_and_writes_nothing(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(path.relative_to(project.root) for path in project.root.rglob("*"))

    assert rp.dry_run(project.settings) == 0

    output = capsys.readouterr().out
    assert sorted(path.relative_to(project.root) for path in project.root.rglob("*")) == before
    assert "dry run" in output
    assert "3% -> 0.06" in output and "30% -> 0.6" in output
    assert "--ingressi-ifs" in output
    assert "round 1: 8 runs (6 candidates + 2 controls)" in output
    assert f"round 2: best {rp.ROUND_ONE_SURVIVORS}" in output
    assert project.launches == []


def test_dry_run_without_a_measurement_shows_unknown_weights(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.measure.unlink()

    assert rp.dry_run(project.settings) == 0

    output = capsys.readouterr().out
    assert "is missing" in output and "misura_norme_perdita.py" in output
    assert "3% -> ?" in output
    assert "round 1: 14 runs (12 candidates + 2 controls)" in output


def test_dry_run_reports_a_missing_t0_snapshot(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(project.root / "models" / rp.BASE_NAME)

    assert rp.dry_run(project.settings) == 1

    assert "ERROR" in capsys.readouterr().out


def test_estimates_use_the_median_epoch_of_t0_plus_overhead(project: Project) -> None:
    search = project.prepared_search(chain=False)

    assert search.base_epoch_seconds == pytest.approx(2719.5)
    assert search.seconds_per_run() == pytest.approx(2719.5 + rp.DEFAULT_OVERHEAD_SECONDS)
    assert not math.isnan(search.seconds_per_run())
