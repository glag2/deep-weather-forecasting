"""Archivia in continuo le analisi IFS disponibili, con ripresa dopo le interruzioni.

Conserva solo GRIB e provenienza: la conversione negli ingressi di H e' separata.
La cronologia inizia sei giorni prima del primo avvio; al riavvio riprende dalla
stessa data anche se il PC e' rimasto spento piu' giorni.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

from archivio_operativo import DEFAULT_ROOT, load_manifest, sha256_file

from dwf.data.operational import ARCHIVED_SOURCE, SOURCE_ROOTS, OperationalRun, stream_for_run
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_NAME = "collector_state.json"
HOURS = (0, 6, 12, 18)
RATE_LIMITS_NAME = "collector_rate_limits.json"
RunAction = Callable[[OperationalRun, Path], None]


class RunNotPublished(RuntimeError):
    """La corsa non e' ancora pubblicata e va riprovata al giro successivo."""


class SourceThrottled(RuntimeError):
    """Il server ha chiesto di rallentare: gli altri mirror restano utilizzabili."""

    def __init__(self, source: str, status: int) -> None:
        self.source = source
        self.status = status
        super().__init__(f"{source}: HTTP {status}")


def load_rate_limits(root: Path) -> dict[str, dict[str, str | int]]:
    path = root / RATE_LIMITS_NAME
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    for source, entry in state.items():
        if source not in SOURCE_ROOTS or not isinstance(entry, dict):
            raise ValueError(f"Sorgente di rate limiting non valida: {source!r}")
        until = datetime.fromisoformat(entry["until"])
        if until.tzinfo is None or until.utcoffset() is None:
            raise ValueError(f"Rate limiting senza fuso orario: {source!r}")
    return state


def save_rate_limits(root: Path, state: dict[str, dict[str, str | int]]) -> None:
    path = root / RATE_LIMITS_NAME
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def postpone_source(
    root: Path, state: dict[str, dict[str, str | int]], source: str, now: datetime
) -> datetime:
    failures = min(int(state.get(source, {}).get("failures", 0)) + 1, 3)
    until = now.astimezone(UTC) + timedelta(hours=2**failures)
    state[source] = {"failures": failures, "until": until.isoformat()}
    save_rate_limits(root, state)
    return until


def start_date(root: Path, now: datetime, requested: date | None = None) -> date:
    """Data iniziale persistente: riavviare il processo non salta i giorni spenti."""
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / STATE_NAME
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        first_date = date.fromisoformat(state["first_date"])
        if requested is not None and requested < first_date:
            first_date = requested
    else:
        first_date = requested or (now.date() - timedelta(days=6))
    if first_date < date(2026, 5, 12) or first_date > now.date():
        raise ValueError("La raccolta richiede una data fra il 12/05/2026 e oggi UTC")
    payload = json.dumps({"first_date": first_date.isoformat()}, indent=2) + "\n"
    temporary = state_path.with_suffix(".json.part")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(state_path)
    return first_date


def pending_runs(
    first_date: date,
    now: datetime,
    hours: tuple[int, ...] = HOURS,
    steps: tuple[int, ...] = (0,),
) -> list[OperationalRun]:
    """Prima le corse recenti, poi i buchi piu' vecchi; nessuna corsa futura."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("L'orologio della raccolta deve avere un fuso orario")
    today = now.astimezone(UTC).date()
    candidates: list[OperationalRun] = []
    for days_ago in range((today - first_date).days + 1):
        run_date = today - timedelta(days=days_ago)
        for hour in sorted(hours, reverse=True):
            run_time = datetime.combine(run_date, clock_time(hour), tzinfo=UTC)
            if run_time + timedelta(hours=3) > now.astimezone(UTC):
                continue
            age = now.astimezone(UTC) - run_time
            source = "ecmwf" if age < timedelta(days=2) else ARCHIVED_SOURCE
            candidates.extend(
                OperationalRun(run_date, hour, step, stream_for_run(run_date, hour), source)
                for step in steps
            )
    return candidates


def complete_record(
    run: OperationalRun, root: Path, manifest: dict, verified: set[str]
) -> bool:
    """Controlla size e, almeno una volta per processo, i due SHA-256 salvati."""
    key = f"{run.date_token}/{run.run_hour:02d}z/{run.step_hours}h"
    record = manifest.get(key)
    if not isinstance(record, dict):
        return False
    directory = root / run.date_token / f"{run.run_hour:02d}z"
    for field, path in (
        ("index", directory / f"{run.stem}.index"),
        ("grib", directory / f"{run.stem}.selected.grib2"),
    ):
        if not path.is_file() or path.stat().st_size != record.get(f"{field}_bytes"):
            return False
        if key not in verified and sha256_file(path) != record.get(f"{field}_sha256"):
            raise ValueError(f"Archivio corrotto: {path}. Conservare e controllare il file")
    verified.add(key)
    return True


def download_run(
    run: OperationalRun, root: Path, fields: tuple[str, ...] | None = None
) -> None:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "archivio_operativo.py"),
        "--date", run.run_date.isoformat(),
        "--hours", str(run.run_hour),
        "--steps", str(run.step_hours),
        "--source", run.source,
        "--root", str(root),
        *(["--fields", *fields] if fields else []),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=1800, check=False
    )
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
    if result.returncode:
        if "HTTP Error 404" in result.stderr:
            raise RunNotPublished(
                f"Corsa non ancora pubblicata: {run.date_token} {run.run_hour:02d}z"
            )
        status = re.search(r"HTTP Error (429|503)\b", result.stderr)
        if status:
            raise SourceThrottled(run.source, int(status.group(1)))
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr, flush=True)
        raise RuntimeError(
            f"Download {run.date_token} {run.run_hour:02d}z: uscita {result.returncode}"
        )


def collect_cycle(
    root: Path,
    first_date: date,
    now: datetime,
    max_attempts: int,
    verified: set[str],
    download: RunAction = download_run,
    rate_limits: dict[str, dict[str, str | int]] | None = None,
    hours: tuple[int, ...] = HOURS,
    steps: tuple[int, ...] = (0,),
) -> tuple[int, int]:
    """Un giro limitato: errori e corse non pubblicate non fermano i giri successivi."""
    manifest_path = root / "manifest.json"
    if rate_limits is None:
        rate_limits = load_rate_limits(root)
    attempts = failures = 0
    paused_sources: set[str] = set()
    for run in pending_runs(first_date, now, hours, steps):
        key = f"{run.date_token}/{run.run_hour:02d}z/{run.step_hours}h"
        try:
            if complete_record(run, root, load_manifest(manifest_path), verified):
                continue
            limit = rate_limits.get(run.source)
            if limit and datetime.fromisoformat(str(limit["until"])) > now.astimezone(UTC):
                if run.source not in paused_sources:
                    print(f"pausa {run.source} fino a {limit['until']}", flush=True)
                    paused_sources.add(run.source)
                continue
            if attempts >= max_attempts:
                break
            attempts += 1
            print(f"raccolta {key} da {run.source}", flush=True)
            download(run, root)
            if not complete_record(run, root, load_manifest(manifest_path), verified):
                raise RuntimeError(f"Manifest o file incompleti dopo il download: {key}")
            if run.source in rate_limits:
                del rate_limits[run.source]
                save_rate_limits(root, rate_limits)
            print(f"completa {key}", flush=True)
        except RunNotPublished as error:
            print(f"in attesa {key}: {error}", flush=True)
        except SourceThrottled as error:
            failures += 1
            until = postpone_source(root, rate_limits, error.source, now)
            print(
                f"rallentamento {key}: HTTP {error.status}, "
                f"pausa {error.source} fino a {until.isoformat()}",
                flush=True,
            )
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            failures += 1
            print(f"da riprovare {key}: {type(error).__name__}: {error}", flush=True)
    return attempts, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=date.fromisoformat, help="Includi questa data UTC")
    parser.add_argument("--interval-minutes", type=int, default=60)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--once", action="store_true", help="Un giro e termina")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--hours", type=int, nargs="+", default=list(HOURS))
    parser.add_argument("--steps", type=int, nargs="+", default=[0])
    parser.add_argument("--fields", nargs="+", help="Solo questi canali (default: i 15 di H)")
    args = parser.parse_args()
    if args.interval_minutes < 15 or not 1 <= args.max_attempts <= 4:
        parser.error("Servono almeno 15 minuti fra i giri e da 1 a 4 tentativi per giro")
    if any(hour not in HOURS for hour in args.hours) or any(step < 0 for step in args.steps):
        parser.error("Ore di corsa fra 0, 6, 12, 18 e step non negativi")
    root = args.root
    hours, steps = tuple(args.hours), tuple(sorted(set(args.steps)))
    fields = tuple(args.fields) if args.fields else None
    first_date = start_date(root, datetime.now(UTC), args.since)
    verified: set[str] = set()
    rate_limits = load_rate_limits(root)
    print(f"Archivio: {root}; ricerca dal {first_date}; CTRL+C ferma la raccolta", flush=True)
    print(
        "I GRIB di step 0 non sono ancora ingressi compatibili con H: "
        "tp/sf vanno ricostruiti su 6 ore.",
        flush=True,
    )
    while True:
        now = datetime.now(UTC)
        attempts, failures = collect_cycle(
            root, first_date, now, args.max_attempts, verified, rate_limits=rate_limits,
            download=lambda run, cartella: download_run(run, cartella, fields),
            hours=hours, steps=steps,
        )
        print(
            f"giro UTC {now.isoformat(timespec='seconds')}: "
            f"{attempts} tentativi, {failures} errori",
            flush=True,
        )
        if args.once:
            if failures:
                raise SystemExit(1)
            return
        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    with registra_esecuzione("raccogli_operativo"):
        main()
