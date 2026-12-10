"""Verifica la ripresa e i limiti della raccolta operativa senza accedere alla rete."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from dwf.data.operational import ARCHIVED_SOURCE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from raccogli_operativo import (
    RunNotPublished,
    SourceThrottled,
    collect_cycle,
    complete_record,
    download_run,
    load_rate_limits,
    pending_runs,
    start_date,
)


def _write_fake_run(root: Path, run) -> None:
    directory = root / run.date_token / f"{run.run_hour:02d}z"
    directory.mkdir(parents=True, exist_ok=True)
    record = {}
    for field, filename in (
        ("index", f"{run.stem}.index"),
        ("grib", f"{run.stem}.selected.grib2"),
    ):
        payload = f"{run.date_token}-{run.run_hour}-{field}".encode()
        (directory / filename).write_bytes(payload)
        record[f"{field}_bytes"] = len(payload)
        record[f"{field}_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[f"{run.date_token}/{run.run_hour:02d}z/0h"] = record
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_data_iniziale_persiste_anche_dopo_un_riavvio(tmp_path: Path) -> None:
    first = datetime(2026, 9, 25, 14, tzinfo=UTC)
    assert start_date(tmp_path, first) == date(2026, 9, 19)
    assert start_date(tmp_path, first + timedelta(days=10)) == date(2026, 9, 19)
    assert start_date(tmp_path, first, date(2026, 9, 18)) == date(2026, 9, 18)


def test_non_chiede_corse_future_e_distingue_mirror_storico() -> None:
    now = datetime(2026, 9, 25, 15, tzinfo=UTC)
    runs = pending_runs(date(2026, 9, 22), now)
    assert (runs[0].run_date, runs[0].run_hour, runs[0].source) == (
        date(2026, 9, 25), 12, "ecmwf"
    )
    assert not any(run.run_date == now.date() and run.run_hour == 18 for run in runs)
    assert runs[-1].source == ARCHIVED_SOURCE
    with pytest.raises(ValueError, match="fuso"):
        pending_runs(date(2026, 9, 22), datetime(2026, 9, 25, 15))


def test_gli_step_di_previsione_sono_corse_distinte() -> None:
    now = datetime(2026, 9, 25, 15, tzinfo=UTC)
    runs = pending_runs(date(2026, 9, 25), now, hours=(0, 12), steps=(6, 12))
    assert [(run.run_hour, run.step_hours) for run in runs] == [
        (12, 6), (12, 12), (0, 6), (0, 12)
    ]


def test_giro_riprova_un_errore_e_non_riscarica_file_verificati(tmp_path: Path) -> None:
    now = datetime(2026, 9, 25, 15, tzinfo=UTC)
    calls = []

    def download(run, root):
        calls.append(run)
        if len(calls) == 1:
            raise RuntimeError("HTTP 503")
        _write_fake_run(root, run)

    verified: set[str] = set()
    attempts, failures = collect_cycle(tmp_path, now.date(), now, 2, verified, download)
    assert (attempts, failures) == (2, 1)
    assert len(calls) == 2
    attempts, failures = collect_cycle(tmp_path, now.date(), now, 2, verified, download)
    assert (attempts, failures) == (2, 0)
    assert len(calls) == 4
    attempts, failures = collect_cycle(tmp_path, now.date(), now, 2, verified, download)
    assert (attempts, failures) == (0, 0)


def test_corsa_non_pubblicata_non_e_un_errore_del_giro(tmp_path: Path) -> None:
    def download(run, root):
        raise RunNotPublished("non ancora")

    attempts, failures = collect_cycle(
        tmp_path,
        date(2026, 9, 25),
        datetime(2026, 9, 25, 15, tzinfo=UTC),
        1,
        set(),
        download,
    )
    assert (attempts, failures) == (1, 0)


@pytest.mark.parametrize(("code", "source"), [(429, "ecmwf"), (503, ARCHIVED_SOURCE)])
def test_rate_limit_rimane_distinto_da_un_errore_generico(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, source: str
) -> None:
    run = pending_runs(date(2026, 9, 23), datetime(2026, 9, 25, 15, tzinfo=UTC))[-1]
    run = type(run)(run.run_date, run.run_hour, 0, run.stream, source)
    monkeypatch.setattr(
        "raccogli_operativo.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="", stderr=f"urllib.error.HTTPError: HTTP Error {code}: limit", returncode=1
        ),
    )
    with pytest.raises(SourceThrottled) as raised:
        download_run(run, tmp_path)
    assert (raised.value.source, raised.value.status) == (source, code)


def test_rate_limit_sospende_una_sorgente_e_riprende_dopo_il_riavvio(tmp_path: Path) -> None:
    now = datetime(2026, 9, 25, 15, tzinfo=UTC)
    calls = []

    def download(run, root):
        calls.append(run.source)
        if run.source == "ecmwf":
            raise SourceThrottled("ecmwf", 429)
        _write_fake_run(root, run)

    attempts, failures = collect_cycle(tmp_path, date(2026, 9, 22), now, 2, set(), download)
    assert (attempts, failures) == (2, 1)
    assert calls == ["ecmwf", ARCHIVED_SOURCE]
    rate_limits = load_rate_limits(tmp_path)
    assert rate_limits["ecmwf"]["failures"] == 1
    assert datetime.fromisoformat(rate_limits["ecmwf"]["until"]) == now + timedelta(hours=2)
    calls.clear()
    collect_cycle(tmp_path, date(2026, 9, 22), now + timedelta(hours=1), 1, set(), download)
    assert calls == [ARCHIVED_SOURCE]
    calls.clear()
    collect_cycle(tmp_path, date(2026, 9, 22), now + timedelta(hours=2), 1, set(), download)
    assert calls == ["ecmwf"]
    assert load_rate_limits(tmp_path)["ecmwf"]["failures"] == 2


def test_file_corrotto_non_diventa_completo_solo_per_la_dimensione(tmp_path: Path) -> None:
    run = pending_runs(date(2026, 9, 25), datetime(2026, 9, 25, 15, tzinfo=UTC))[0]
    _write_fake_run(tmp_path, run)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    file = tmp_path / run.date_token / f"{run.run_hour:02d}z" / f"{run.stem}.selected.grib2"
    file.write_bytes(b"X" * file.stat().st_size)
    with pytest.raises(ValueError, match="corrotto"):
        complete_record(run, tmp_path, manifest, set())
