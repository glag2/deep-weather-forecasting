"""Primitive per l'archivio operativo ECMWF Open Data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

OPERATIONAL_AWS_ROOT = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
OPERATIONAL_ECMWF_ROOT = "https://data.ecmwf.int/forecasts"
# Copia di Open Data sul Microsoft Planetary Computer, stessi percorsi; vuole un token SAS
# anonimo in coda all'URL (`scripts/archivio_operativo.firma_pc`).
OPERATIONAL_PC_ROOT = "https://ai4edataeuwest.blob.core.windows.net/ecmwf"
SOURCE_ROOTS = {
    "aws": OPERATIONAL_AWS_ROOT,
    "ecmwf": OPERATIONAL_ECMWF_ROOT,
    "pc": OPERATIONAL_PC_ROOT,
}
# Sorgente delle corse oltre la finestra di data.ecmwf.int: dal 09/12/2026 il mirror AWS
# risponde 503 SlowDown a ogni GET, la copia del Planetary Computer no.
ARCHIVED_SOURCE = "pc"
# Modelli deterministici di Open Data a 0,25 gradi: stessa struttura di cartelle e di indici. AIFS
# Single ha sempre lo stream `oper`, a tutte le ore.
OPEN_DATA_MODELS = ("ifs", "aifs-single")
SCDA_TO_OPER_DATE = date(2026, 5, 12)

ANALYSIS_FIELDS: dict[str, tuple[str, str, int | None]] = {
    "d2m": ("2d", "sfc", None),
    "msl": ("msl", "sfc", None),
    "q700": ("q", "pl", 700),
    "sd": ("sd", "sfc", None),
    "sf": ("sf", "sfc", None),
    "sp": ("sp", "sfc", None),
    "t2m": ("2t", "sfc", None),
    "t500": ("t", "pl", 500),
    "t850": ("t", "pl", 850),
    "tcc": ("tcc", "sfc", None),
    "tcwv": ("tcwv", "sfc", None),
    "tp": ("tp", "sfc", None),
    "u10": ("10u", "sfc", None),
    "v10": ("10v", "sfc", None),
    "z500": ("z", "pl", 500),
}

# Campi in quota fuori dai 15 del contratto (decisione dell'autore 03/11): si selezionano solo
# se chiesti per nome e vivono in un archivio a parte (`scripts/scarica_campi_quota_ifs.py`).
EXTENSION_FIELDS: dict[str, tuple[str, str, int | None]] = {
    "u850": ("u", "pl", 850),
    "v850": ("v", "pl", 850),
    "q850": ("q", "pl", 850),
    "u700": ("u", "pl", 700),
    "v700": ("v", "pl", 700),
}

# Prima del ciclo 50r1 (13/05/2026) Open Data pubblicava a 500 hPa solo l'altezza
# geopotenziale `gh`: z = gh * 9,80665 e' esatto per definizione. Lo stesso a 250 e 850 hPa per
# i campi della griglia globale.
ALTERNATIVE_FIELDS: dict[str, tuple[str, str, int | None]] = {
    "z500": ("gh", "pl", 500),
    "z250": ("gh", "pl", 250),
    "z850": ("gh", "pl", 850),
}
GRAVITY_M_S2 = 9.80665

# Campi della griglia globale (todo A27) che i 15 canali e l'estensione non hanno: come
# l'estensione si selezionano solo se chiesti per nome e vivono in un archivio a parte
# (`operational_archive_globale`, letto da `scripts/costruisci_ifs_globale.py`).
GLOBAL_FIELDS: dict[str, tuple[str, str, int | None]] = {
    "u250": ("u", "pl", 250),
    "v250": ("v", "pl", 250),
    "z250": ("z", "pl", 250),
    "u500": ("u", "pl", 500),
    "v500": ("v", "pl", 500),
    "z850": ("z", "pl", 850),
}


@dataclass(frozen=True, slots=True)
class OperationalRun:
    """Identita' di una run operativa di Open Data, IFS o AIFS Single."""

    run_date: date
    run_hour: int
    step_hours: int
    stream: str = "oper"
    source: str = "aws"
    model: str = "ifs"

    def __post_init__(self) -> None:
        if self.run_hour not in (0, 6, 12, 18):
            raise ValueError(f"Ora run non supportata: {self.run_hour}")
        if self.step_hours < 0:
            raise ValueError(f"Step negativo: {self.step_hours}")
        if self.stream not in ("oper", "scda"):
            raise ValueError(f"Stream non supportato: {self.stream}")
        if self.source not in SOURCE_ROOTS:
            raise ValueError(f"Sorgente non supportata: {self.source}")
        if self.model not in OPEN_DATA_MODELS:
            raise ValueError(f"Modello non supportato: {self.model}")

    @property
    def date_token(self) -> str:
        return self.run_date.strftime("%Y%m%d")

    @property
    def timestamp_token(self) -> str:
        return f"{self.date_token}{self.run_hour:02d}0000"

    @property
    def directory_token(self) -> str:
        return f"{self.date_token}/{self.run_hour:02d}z/{self.model}/0p25/{self.stream}"

    @property
    def stem(self) -> str:
        return f"{self.timestamp_token}-{self.step_hours}h-{self.stream}-fc"

    @property
    def index_url(self) -> str:
        return f"{SOURCE_ROOTS[self.source]}/{self.directory_token}/{self.stem}.index"

    @property
    def grib_url(self) -> str:
        return f"{SOURCE_ROOTS[self.source]}/{self.directory_token}/{self.stem}.grib2"


@dataclass(frozen=True, slots=True)
class IndexEntry:
    """Messaggio GRIB indicizzato dal mirror ECMWF."""

    parameter: str
    level_type: str
    step_hours: int
    level_hpa: int | None
    offset: int
    length: int

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> IndexEntry:
        level = record.get("levelist")
        return cls(
            parameter=str(record["param"]),
            level_type=str(record["levtype"]),
            step_hours=int(record.get("step", 0)),
            level_hpa=int(level) if level is not None else None,
            offset=int(record["_offset"]),
            length=int(record["_length"]),
        )


def read_index(path: Path) -> tuple[IndexEntry, ...]:
    """Legge un indice JSON Lines e controlla i campi strutturali."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return parse_index(path.read_text(encoding="utf-8"), str(path))


def parse_index(text: str, origin: str) -> tuple[IndexEntry, ...]:
    """Le voci di un indice JSON Lines; `origin` (file o URL) serve ai messaggi d'errore."""
    entries: list[IndexEntry] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            entries.append(IndexEntry.from_record(record))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"Indice {origin}, riga {line_number} non valida: {error}") from error
    if not entries:
        raise ValueError(f"Indice vuoto: {origin}")
    return tuple(entries)


def find_entry(
    entries: tuple[IndexEntry, ...],
    *,
    parameter: str,
    level_type: str,
    step_hours: int,
    level_hpa: int | None = None,
) -> IndexEntry | None:
    """Trova un messaggio con chiavi GRIB esatte."""
    for entry in entries:
        if (
            entry.parameter == parameter
            and entry.level_type == level_type
            and entry.step_hours == step_hours
            and entry.level_hpa == level_hpa
        ):
            return entry
    return None


def stream_for_run(run_date: date, run_hour: int) -> str:
    """Restituisce lo stream pubblicato per una run e una data note."""
    if run_hour in (6, 18) and run_date < SCDA_TO_OPER_DATE:
        return "scda"
    return "oper"


def _primary_field(field_name: str) -> tuple[str, str, int | None]:
    """Il messaggio principale di un canale: dei 15, dell'estensione o della griglia globale."""
    for table in (ANALYSIS_FIELDS, EXTENSION_FIELDS, GLOBAL_FIELDS):
        if field_name in table:
            return table[field_name]
    raise KeyError(field_name)


def analysis_entry(
    entries: tuple[IndexEntry, ...], field_name: str, step_hours: int = 0
) -> IndexEntry | None:
    """Messaggio del canale (anche in quota), o della sua alternativa esatta se il primo manca."""
    for parameter, level_type, level_hpa in (
        _primary_field(field_name),
        *([ALTERNATIVE_FIELDS[field_name]] if field_name in ALTERNATIVE_FIELDS else []),
    ):
        entry = find_entry(
            entries,
            parameter=parameter,
            level_type=level_type,
            step_hours=step_hours,
            level_hpa=level_hpa,
        )
        if entry is not None:
            return entry
    return None


def alternative_fields_used(
    entries: tuple[IndexEntry, ...],
    step_hours: int = 0,
    fields: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Canali chiesti (di default i 15) presi dall'alternativa (per esempio z500 da gh), da
    convertire in ingresso."""
    used = []
    for field_name in fields or tuple(ANALYSIS_FIELDS):
        if field_name not in ALTERNATIVE_FIELDS:
            continue
        entry = analysis_entry(entries, field_name, step_hours)
        if entry is not None and entry.parameter != _primary_field(field_name)[0]:
            used.append(field_name)
    return tuple(used)


def missing_analysis_fields(
    entries: tuple[IndexEntry, ...],
    step_hours: int = 0,
    fields: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Restituisce i canali dinamici mancanti a uno step specifico."""
    return tuple(
        field_name
        for field_name in (fields or tuple(ANALYSIS_FIELDS))
        if analysis_entry(entries, field_name, step_hours) is None
    )


def selected_analysis_entries(
    entries: tuple[IndexEntry, ...],
    step_hours: int = 0,
    fields: tuple[str, ...] | None = None,
) -> tuple[IndexEntry, ...]:
    """Restituisce i messaggi dei canali richiesti (di default i 15), nell'ordine dell'indice."""
    selected = [
        entry
        for field_name in (fields or tuple(ANALYSIS_FIELDS))
        if (entry := analysis_entry(entries, field_name, step_hours)) is not None
    ]
    return tuple(sorted(selected, key=lambda entry: entry.offset))


def selected_analysis_bytes(
    entries: tuple[IndexEntry, ...],
    step_hours: int = 0,
    fields: tuple[str, ...] | None = None,
) -> int:
    """Somma i byte dei messaggi richiesti a uno step."""
    campi = fields or tuple(ANALYSIS_FIELDS)
    selected = selected_analysis_entries(entries, step_hours, campi)
    missing = missing_analysis_fields(entries, step_hours, campi)
    if missing or len(selected) != len(campi):
        raise ValueError(
            f"Canali mancanti o duplicati a step {step_hours}: {', '.join(missing)}"
        )
    return sum(entry.length for entry in selected)


def byte_range(entry: IndexEntry) -> tuple[int, int]:
    """Restituisce gli estremi inclusivi della richiesta HTTP Range."""
    if entry.offset < 0 or entry.length <= 0:
        raise ValueError(
            f"Intervallo GRIB non valido: offset={entry.offset}, length={entry.length}"
        )
    return entry.offset, entry.offset + entry.length - 1


def forecast_steps(entries: tuple[IndexEntry, ...], parameter: str) -> tuple[int, ...]:
    """Restituisce gli step disponibili per un parametro cumulato."""
    return tuple(
        sorted(
            {
                entry.step_hours
                for entry in entries
                if entry.parameter == parameter and entry.level_type == "sfc"
            }
        )
    )


def cumulative_increment(previous: float, current: float) -> float:
    """Converte due cumulati IFS nell'incremento dell'intervallo."""
    increment = current - previous
    if increment < 0.0:
        raise ValueError(
            f"Cumulato non monotono: precedente={previous}, corrente={current}"
        )
    return increment


def cumulata_monotona(cumulata: np.ndarray) -> np.ndarray:
    """Cumulata dall'inizio della corsa (step sul primo asse) resa non decrescente col minimo a
    ritroso, che conserva il totale della corsa; i valori mancanti restano mancanti."""
    # Dal 21/10/2026 l'open data IFS quantizza le cumulate a 0,06-0,12 mm: i passi +q, -q
    # tagliati a zero aggiungevano pioggia che la corsa non ha.
    valori = np.asarray(cumulata, dtype=np.float64)
    monotona = np.fmin.accumulate(valori[::-1], axis=0)[::-1]
    return np.where(np.isnan(valori), np.nan, monotona)


def has_hourly_forecast_steps(entries: tuple[IndexEntry, ...], parameter: str) -> bool:
    """Verifica se un cumulato ha passi consecutivi di un'ora."""
    steps = forecast_steps(entries, parameter)
    return any(current - previous == 1 for previous, current in pairwise(steps))


__all__ = [
    "ALTERNATIVE_FIELDS",
    "ANALYSIS_FIELDS",
    "EXTENSION_FIELDS",
    "GLOBAL_FIELDS",
    "GRAVITY_M_S2",
    "OPEN_DATA_MODELS",
    "OPERATIONAL_AWS_ROOT",
    "OPERATIONAL_ECMWF_ROOT",
    "SCDA_TO_OPER_DATE",
    "IndexEntry",
    "OperationalRun",
    "alternative_fields_used",
    "analysis_entry",
    "byte_range",
    "cumulata_monotona",
    "cumulative_increment",
    "find_entry",
    "forecast_steps",
    "has_hourly_forecast_steps",
    "missing_analysis_fields",
    "parse_index",
    "read_index",
    "selected_analysis_bytes",
    "selected_analysis_entries",
    "stream_for_run",
]
