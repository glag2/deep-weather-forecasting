"""Test delle primitive dell'archivio operativo ECMWF."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from dwf.data.operational import (
    OperationalRun,
    alternative_fields_used,
    byte_range,
    cumulative_increment,
    forecast_steps,
    has_hourly_forecast_steps,
    missing_analysis_fields,
    read_index,
    selected_analysis_bytes,
    selected_analysis_entries,
    stream_for_run,
)


def record(parameter: str, level_type: str = "sfc", step: int = 0, level: int | None = None) -> str:
    value = {
        "param": parameter,
        "levtype": level_type,
        "step": str(step),
        "_offset": 0,
        "_length": 10,
    }
    if level is not None:
        value["levelist"] = str(level)
    return json.dumps(value)


def complete_analysis_records() -> list[str]:
    fields = [
        ("2d", "sfc", None),
        ("msl", "sfc", None),
        ("q", "pl", 700),
        ("sd", "sfc", None),
        ("sf", "sfc", None),
        ("sp", "sfc", None),
        ("2t", "sfc", None),
        ("t", "pl", 500),
        ("t", "pl", 850),
        ("tcc", "sfc", None),
        ("tcwv", "sfc", None),
        ("tp", "sfc", None),
        ("10u", "sfc", None),
        ("10v", "sfc", None),
        ("z", "pl", 500),
    ]
    return [record(parameter, level_type, 0, level) for parameter, level_type, level in fields]


def test_operational_run_uses_real_aws_path() -> None:
    run = OperationalRun(date(2026, 9, 20), 0, 0)
    assert run.index_url.endswith("20260920/00z/ifs/0p25/oper/20260920000000-0h-oper-fc.index")


def test_operational_run_can_select_only_the_official_alternative() -> None:
    run = OperationalRun(date(2026, 9, 20), 0, 0, source="ecmwf")
    assert run.index_url.startswith("https://data.ecmwf.int/forecasts/")
    with pytest.raises(ValueError, match="Sorgente"):
        OperationalRun(date(2026, 9, 20), 0, 0, source="http://localhost")


def test_stream_switches_scda_to_oper_for_cutoff_runs() -> None:
    assert stream_for_run(date(2025, 9, 20), 6) == "scda"
    assert stream_for_run(date(2026, 5, 11), 18) == "scda"
    assert stream_for_run(date(2026, 5, 12), 6) == "oper"


def test_index_reports_all_current_analysis_fields(tmp_path: Path) -> None:
    path = tmp_path / "run.index"
    path.write_text("\n".join(complete_analysis_records()) + "\n", encoding="utf-8")
    entries = read_index(path)
    assert missing_analysis_fields(entries) == ()
    assert len(selected_analysis_entries(entries)) == 15
    assert selected_analysis_bytes(entries) == 150


def test_index_reports_missing_pressure_field(tmp_path: Path) -> None:
    path = tmp_path / "run.index"
    path.write_text("\n".join(complete_analysis_records()[:-1]) + "\n", encoding="utf-8")
    assert missing_analysis_fields(read_index(path)) == ("z500",)


def test_a_subset_of_fields_ignores_the_others(tmp_path: Path) -> None:
    path = tmp_path / "run.index"
    path.write_text("\n".join(complete_analysis_records()[:-1]) + "\n", encoding="utf-8")
    entries = read_index(path)
    campi = ("t2m", "tp")
    assert missing_analysis_fields(entries, 0, campi) == ()
    assert len(selected_analysis_entries(entries, 0, campi)) == 2
    assert selected_analysis_bytes(entries, 0, campi) == 20


def test_geopotential_height_replaces_z500_before_50r1(tmp_path: Path) -> None:
    path = tmp_path / "run.index"
    records = [*complete_analysis_records()[:-1], record("gh", "pl", 0, 500)]
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    entries = read_index(path)
    assert missing_analysis_fields(entries) == ()
    assert alternative_fields_used(entries) == ("z500",)
    assert len(selected_analysis_entries(entries)) == 15


def test_z_is_preferred_when_both_are_published(tmp_path: Path) -> None:
    path = tmp_path / "run.index"
    records = [*complete_analysis_records(), record("gh", "pl", 0, 500)]
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    entries = read_index(path)
    assert alternative_fields_used(entries) == ()
    assert len(selected_analysis_entries(entries)) == 15


def global_records(geopotential: str = "z") -> list[str]:
    return [
        record("u", "pl", 0, 250),
        record("v", "pl", 0, 250),
        record(geopotential, "pl", 0, 250),
        record("u", "pl", 0, 500),
        record("v", "pl", 0, 500),
        record(geopotential, "pl", 0, 850),
    ]


def test_global_fields_only_when_requested_with_gh_before_50r1() -> None:
    fields = ("u250", "v250", "z250", "u500", "v500", "z850")
    entries = read_index_from_records([*complete_analysis_records(), *global_records("gh")])
    # The 15 channels by default: neither the global messages nor their alternatives.
    assert len(selected_analysis_entries(entries)) == 15
    assert alternative_fields_used(entries) == ()
    assert missing_analysis_fields(entries, 0, fields) == ()
    selected = selected_analysis_entries(entries, 0, fields)
    assert [(entry.parameter, entry.level_hpa) for entry in selected] == [
        ("u", 250), ("v", 250), ("gh", 250), ("u", 500), ("v", 500), ("gh", 850)
    ]
    assert selected_analysis_bytes(entries, 0, fields) == 60
    assert alternative_fields_used(entries, 0, fields) == ("z250", "z850")
    both = read_index_from_records(
        [*complete_analysis_records(), *global_records(), *global_records("gh")]
    )
    assert alternative_fields_used(both, 0, fields) == ()
    only_15 = read_index_from_records(complete_analysis_records())
    assert missing_analysis_fields(only_15, 0, fields) == fields


def test_three_hour_steps_do_not_claim_hourly_accumulation() -> None:
    entries = tuple(
        item
        for item in read_index_from_records(
            [record("tp", step=step) for step in (0, 3, 6)]
        )
    )
    assert forecast_steps(entries, "tp") == (0, 3, 6)
    assert not has_hourly_forecast_steps(entries, "tp")


def test_cumulative_increment_is_difference_without_rescaling() -> None:
    assert cumulative_increment(0.2, 0.7) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="non monotono"):
        cumulative_increment(0.7, 0.2)


def test_byte_range_uses_inclusive_grib_offsets() -> None:
    entries = read_index_from_records([record("tp")])
    assert byte_range(entries[0]) == (0, 9)


def read_index_from_records(records: list[str]):
    from dwf.data.operational import IndexEntry

    return tuple(IndexEntry.from_record(json.loads(item)) for item in records)
