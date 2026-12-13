"""Scarico dei dati ERA5 dal Climate Data Store.

Differenze rispetto a ``Data/era5-request.py``, che scaricava un solo mese con
parametri fissi:

- una richiesta per mese e per **famiglia di variabili**, non una richiesta unica.
  Mescolare campi di analisi e campi *mean rate* in un solo GRIB e' cio' che
  provocava il ``DatasetBuildError: key present and new value is different:
  key='time'`` visibile negli output di ``EDA.ipynb``: le due famiglie hanno assi
  temporali diversi e cfgrib non puo' unirle;
- le variabili istantanee sono richieste solo agli slot previsti, quelle cumulate a
  cadenza oraria perche' vanno aggregate sulla finestra;
- ritaglio all'area configurata, invece del globo intero;
- ripresa dopo interruzione: un file gia' presente e non vuoto non viene riscaricato;
- ``retrieve(..., target=...)`` senza concatenare ``.download()``, come indicato dalla
  documentazione CDS corrente e compatibile con entrambi i client restituiti da
  ``cdsapi.Client`` (legacy e ``ecmwf.datastores``).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from dwf.config import NATIVE_GRID_DEG, Config
from dwf.credentials import require_credentials

DATASET = "reanalysis-era5-single-levels"

# Collection distinta per i campi su livelli di pressione: stessa griglia e stessa area,
# ma la richiesta deve dichiarare `pressure_level`.
PRESSURE_DATASET = "reanalysis-era5-pressure-levels"

# Anno, mese, giorno e ora usati per i campi invarianti nel tempo: un solo istante
# basta, e questo e' arbitrario ma fissato per rendere il file riproducibile.
STATIC_REFERENCE = (2024, 1, 1, 0)


class RetrieveClient(Protocol):
    """Sottoinsieme di ``cdsapi.Client`` effettivamente usato.

    Dichiararlo come protocollo permette di collaudare la pipeline con un client
    finto, senza credenziali e senza traffico di rete.
    """

    def retrieve(self, name: str, request: dict[str, Any], target: str | None = ...) -> Any: ...


@dataclass(frozen=True, slots=True)
class DownloadTask:
    """Una singola richiesta al CDS e il file che deve produrre."""

    kind: str
    variables: tuple[str, ...]
    hours: tuple[int, ...]
    year: int | None
    month: int | None
    target: Path
    # I giorni fanno parte del task e non vengono ricalcolati al momento della
    # richiesta: un mese puo' essere parziale perche' tagliato dal periodo
    # configurato oppure perche' ERA5 non lo ha ancora pubblicato tutto, e chi
    # ispeziona il manifest deve poter sapere quanti giorni copre davvero il file.
    days: tuple[int, ...] = ()
    # Livello in hPa per i task su livelli di pressione; None per tutti gli altri.
    # E' anche cio' che seleziona la collection CDS da interrogare.
    pressure_level: int | None = None

    @property
    def label(self) -> str:
        if self.year is None or self.month is None:
            return f"{self.kind}"
        return f"{self.kind} {self.year:04d}-{self.month:02d}"


def _hour_strings(hours: Sequence[int]) -> list[str]:
    return [f"{hour:02d}:00" for hour in sorted(hours)]


def pressure_kind(level: int) -> str:
    """Famiglia dei file di un livello di pressione.

    Compare nel nome del file, nel manifest e nei controlli di freschezza, che
    ricostruiscono il percorso come ``{kind}_{anno}-{mese}.grib``.
    """
    return f"pressure{level}"


def dataset_for(task: DownloadTask) -> str:
    """Collection CDS da interrogare per un task."""
    return PRESSURE_DATASET if task.pressure_level is not None else DATASET


def days_to_request(
    config: Config, year: int, month: int, until: date | None = None
) -> tuple[int, ...]:
    """Giorni da chiedere per quel mese, dentro il periodo e dentro il pubblicato.

    Il primo e l'ultimo mese del periodo sono in genere parziali: chiedere il mese
    intero scaricherebbe dati fuori intervallo. `until` taglia ulteriormente in coda,
    perche' ERA5 pubblica con alcuni giorni di ritardo e chiedere giorni non ancora
    esistenti fa rifiutare l'intera richiesta.
    """
    giorni = config.time.days_in_month(year, month)
    if until is not None:
        giorni = [giorno for giorno in giorni if date(year, month, giorno) <= until]
    return tuple(giorni)


def build_tasks(config: Config, *, until: date | None = None) -> list[DownloadTask]:
    """Elenca tutte le richieste necessarie a coprire il periodo configurato.

    L'ordine e' deliberato: prima i campi statici (una sola richiesta, veloce, e se
    fallisce non vale la pena accodare decine di mesi), poi mese per mese.

    Con `until` i mesi interamente successivi alla frontiera di pubblicazione vengono
    omessi invece di essere richiesti e rifiutati.
    """
    raw_dir = config.raw_dir
    tasks: list[DownloadTask] = []

    if config.variables.static:
        tasks.append(
            DownloadTask(
                kind="static",
                variables=tuple(config.variables.static),
                hours=(STATIC_REFERENCE[3],),
                year=None,
                month=None,
                target=raw_dir / "static.grib",
            )
        )

    slot_hours = tuple(config.time.slot_hours)
    hourly_hours = tuple(config.time.hourly_hours)

    if config.variables.accumulated and config.time.accum_alignment == "precedente":
        # La finestra dello slot delle 00 del primo giorno include ore del giorno prima.
        vigilia = config.time.start_date - timedelta(days=1)
        if until is None or vigilia <= until:
            tasks.append(
                DownloadTask(
                    kind="accumulated",
                    variables=tuple(config.variables.accumulated),
                    hours=hourly_hours,
                    year=vigilia.year,
                    month=vigilia.month,
                    target=raw_dir / f"accumulated_{vigilia.year:04d}-{vigilia.month:02d}.grib",
                    days=(vigilia.day,),
                )
            )

    for year, month in config.time.months():
        giorni = days_to_request(config, year, month, until)
        if not giorni:
            # Mese interamente oltre la frontiera di pubblicazione: non esiste ancora.
            continue
        if config.variables.instantaneous:
            tasks.append(
                DownloadTask(
                    kind="instantaneous",
                    variables=tuple(config.variables.instantaneous),
                    hours=slot_hours,
                    year=year,
                    month=month,
                    target=raw_dir / f"instantaneous_{year:04d}-{month:02d}.grib",
                    days=giorni,
                )
            )
        if config.variables.accumulated:
            tasks.append(
                DownloadTask(
                    kind="accumulated",
                    variables=tuple(config.variables.accumulated),
                    hours=hourly_hours,
                    year=year,
                    month=month,
                    target=raw_dir / f"accumulated_{year:04d}-{month:02d}.grib",
                    days=giorni,
                )
            )
        for livello, variabili in config.variables.pressure_by_level().items():
            kind = pressure_kind(livello)
            tasks.append(
                DownloadTask(
                    kind=kind,
                    variables=variabili,
                    hours=slot_hours,
                    year=year,
                    month=month,
                    target=raw_dir / f"{kind}_{year:04d}-{month:02d}.grib",
                    days=giorni,
                    pressure_level=livello,
                )
            )
    return tasks


def build_payload(task: DownloadTask, config: Config) -> dict[str, Any]:
    """Costruisce il dizionario di richiesta CDS per un task."""
    if task.kind == "static":
        year, month, day, _ = STATIC_REFERENCE
        years = [f"{year:04d}"]
        months = [f"{month:02d}"]
        days = [f"{day:02d}"]
    else:
        if task.year is None or task.month is None:
            raise ValueError(f"Task {task.kind!r} senza anno o mese")
        years = [f"{task.year:04d}"]
        months = [f"{task.month:02d}"]
        if not task.days:
            raise ValueError(
                f"Nessun giorno da richiedere per {task.year}-{task.month:02d}: "
                "task incoerente con il periodo configurato"
            )
        days = [f"{giorno:02d}" for giorno in task.days]

    payload: dict[str, Any] = {
        "product_type": ["reanalysis"],
        "variable": list(task.variables),
        "year": years,
        "month": months,
        "day": days,
        "time": _hour_strings(task.hours),
        "data_format": "grib",
        "download_format": "unarchived",
        "area": config.region.cds_area,
    }

    if task.pressure_level is not None:
        payload["pressure_level"] = [f"{task.pressure_level}"]

    # `grid` chiede a MARS di regrigliare lato server. Non e' fra i campi del form
    # web e alcune installazioni del CDS lo rifiutano, quindi lo si invia solo
    # quando serve davvero, cioe' quando la risoluzione richiesta non e' la nativa.
    step = config.region.grid_step
    if abs(step - NATIVE_GRID_DEG) > 1e-9:
        payload["grid"] = [f"{step}", f"{step}"]

    return payload


def _needs_download(target: Path, *, overwrite: bool) -> bool:
    if overwrite:
        return True
    if not target.exists():
        return True
    # Un file vuoto o troncato e' il residuo di un download interrotto.
    return target.stat().st_size == 0


def make_client(env_file: Path | None = None) -> RetrieveClient:
    """Crea il client CDS dopo aver verificato le credenziali.

    ``cdsapi.Client`` risolve le credenziali dentro ``__new__`` e solleva un errore
    generico se mancano: il controllo esplicito a monte produce un messaggio con la
    procedura da seguire. ``debug`` resta ``False`` perche' a quel livello il client
    registrerebbe la chiave nei log.
    """
    require_credentials(env_file)
    import cdsapi

    return cdsapi.Client(quiet=False, debug=False, wait_until_complete=True)


BLOCCO_SCRITTURA = 1 << 20


def scarica_con_ripresa(
    url: str,
    dimensione: int,
    parziale: Path,
    *,
    sessione: Any = None,
    pausa_s: float = 60.0,
    pausa_massima_s: float = 1800.0,
    timeout_s: float = 300.0,
    dormi: Any = time.sleep,
) -> None:
    """Scarica `url` (`dimensione` byte) in `parziale`, riprendendo con Range dal punto in cui
    una connessione caduta l'ha lasciato, finche' il file e' completo.

    Il client CDS cancella il file e riparte da zero a ogni errore: su un risultato di 11 GB e una
    linea che cade ogni ora non finisce mai. Accanto a `parziale` un `.json` lega i byte scritti
    a quel risultato (impronta dell'URL e dimensione): se cambia, si ricomincia da zero.
    """
    import hashlib
    import json

    import requests

    sessione = sessione or requests.Session()
    descrittore = parziale.with_name(parziale.name + ".json")
    impronta = {"url_sha256": hashlib.sha256(url.encode()).hexdigest(), "dimensione": dimensione}
    try:
        stesso = json.loads(descrittore.read_text(encoding="utf-8")) == impronta
    except (OSError, ValueError):
        stesso = False
    if not stesso:
        parziale.unlink(missing_ok=True)
        parziale.parent.mkdir(parents=True, exist_ok=True)
        descrittore.write_text(json.dumps(impronta), encoding="utf-8")
    errori_di_fila = 0
    while True:
        scritti = parziale.stat().st_size if parziale.exists() else 0
        if scritti == dimensione:
            break
        if scritti > dimensione:
            parziale.unlink()
            continue
        try:
            with sessione.get(
                url, headers={"Range": f"bytes={scritti}-"}, stream=True, timeout=timeout_s
            ) as risposta:
                risposta.raise_for_status()
                if risposta.status_code != 206:
                    # Il server ignora Range: si riscrive dall'inizio.
                    scritti = 0
                with parziale.open("r+b" if scritti else "wb") as file:
                    file.seek(scritti)
                    file.truncate()
                    for pezzo in risposta.iter_content(BLOCCO_SCRITTURA):
                        file.write(pezzo)
                        errori_di_fila = 0
        except (requests.RequestException, OSError) as errore:
            codice = getattr(getattr(errore, "response", None), "status_code", None)
            if isinstance(codice, int) and 400 <= codice < 500 and codice not in (408, 416, 429):
                raise
            errori_di_fila += 1
            attesa = min(pausa_s * 2 ** (errori_di_fila - 1), pausa_massima_s)
            arrivati = parziale.stat().st_size if parziale.exists() else 0
            print(
                f"download interrotto a {arrivati / 1e9:.2f}/{dimensione / 1e9:.2f} GB "
                f"({type(errore).__name__}), riprendo fra {attesa:.0f} s",
                flush=True,
            )
            dormi(attesa)
    descrittore.unlink(missing_ok=True)


def recupera_con_ripresa(
    client: Any, dataset: str, richiesta: dict[str, Any], parziale: Path
) -> None:
    """Come ``client.retrieve(dataset, richiesta, parziale)``, ma il download riprende dopo una
    connessione caduta invece di ripartire da zero (`scarica_con_ripresa`).

    Anche l'attesa riprende: l'ID della richiesta resta accanto a `parziale`, e se l'attesa cade
    il tentativo successivo aspetta la stessa richiesta invece di inviarne una nuova. Il CDS non
    riconosce i duplicati: ogni invio rientra in coda e occupa l'account.
    """
    import hashlib
    import json

    import requests

    cds = client.client
    registro = parziale.with_name(parziale.name + ".richiesta.json")
    impronta = hashlib.sha256(
        json.dumps([dataset, richiesta], sort_keys=True).encode()
    ).hexdigest()
    remoto = None
    try:
        salvato = json.loads(registro.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        salvato = None
    if isinstance(salvato, dict) and salvato.get("impronta") == impronta and salvato.get("id"):
        try:
            remoto = cds.get_remote(salvato["id"])
        except requests.HTTPError as errore:
            # Richiesta cancellata o scaduta sul CDS: se ne invia una nuova.
            if getattr(errore.response, "status_code", None) != 404:
                raise
        if remoto is not None and remoto.status not in ("accepted", "running", "successful"):
            remoto = None
    if remoto is None:
        remoto = cds.submit(dataset, richiesta)
        parziale.parent.mkdir(parents=True, exist_ok=True)
        registro.write_text(
            json.dumps({"id": remoto.request_id, "impronta": impronta}), encoding="utf-8"
        )
    risultati = remoto.get_results()
    scarica_con_ripresa(risultati.location, int(risultati.content_length), parziale)
    registro.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class DownloadOutcome:
    """Esito di un singolo task, per il manifest e per il resoconto a schermo."""

    task: DownloadTask
    status: str
    size_bytes: int
    seconds: float
    message: str = ""


def run_task(
    task: DownloadTask,
    config: Config,
    client: RetrieveClient,
    *,
    overwrite: bool = False,
) -> DownloadOutcome:
    """Esegue una richiesta, con tentativi ripetuti e scrittura atomica."""
    if not _needs_download(task.target, overwrite=overwrite):
        return DownloadOutcome(
            task=task,
            status="skipped",
            size_bytes=task.target.stat().st_size,
            seconds=0.0,
            message="file gia' presente",
        )

    task.target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_payload(task, config)
    # Si scrive su un file temporaneo e si rinomina solo a download completato, cosi'
    # un'interruzione non lascia un GRIB troncato che sembrerebbe valido.
    staging = task.target.with_suffix(task.target.suffix + ".partial")

    started = time.perf_counter()
    last_error: Exception | None = None
    for attempt in range(1, config.download.max_retries + 1):
        try:
            client.retrieve(dataset_for(task), payload, str(staging))
            if not staging.exists() or staging.stat().st_size == 0:
                raise RuntimeError("il CDS ha restituito un file vuoto")
            staging.replace(task.target)
            return DownloadOutcome(
                task=task,
                status="downloaded",
                size_bytes=task.target.stat().st_size,
                seconds=time.perf_counter() - started,
            )
        except Exception as exc:  # il client CDS solleva Exception generiche
            last_error = exc
            staging.unlink(missing_ok=True)
            if attempt < config.download.max_retries:
                time.sleep(config.download.retry_backoff_seconds * attempt)

    return DownloadOutcome(
        task=task,
        status="failed",
        size_bytes=0,
        seconds=time.perf_counter() - started,
        message=f"{type(last_error).__name__}: {last_error}",
    )


def run_tasks(
    tasks: Iterable[DownloadTask],
    config: Config,
    client: RetrieveClient,
    *,
    overwrite: bool = False,
    stop_on_error: bool = False,
) -> list[DownloadOutcome]:
    """Esegue i task in sequenza, raccogliendo gli esiti.

    Sequenziale e non parallelo: il CDS limita le richieste concorrenti per utente e
    accodarne molte insieme peggiora i tempi invece di migliorarli.
    """
    outcomes: list[DownloadOutcome] = []
    for task in tasks:
        outcome = run_task(task, config, client, overwrite=overwrite)
        outcomes.append(outcome)
        if outcome.status == "failed" and stop_on_error:
            break
    return outcomes


def outcomes_to_records(outcomes: Sequence[DownloadOutcome]) -> list[dict[str, Any]]:
    """Trasforma gli esiti in record per la tabella Parquet del manifest."""
    now = datetime.now(UTC)
    return [
        {
            "kind": outcome.task.kind,
            "year": outcome.task.year,
            "month": outcome.task.month,
            "filename": outcome.task.target.name,
            "n_variables": len(outcome.task.variables),
            "n_hours": len(outcome.task.hours),
            "n_days": len(outcome.task.days),
            # L'ultimo giorno coperto e' cio' che distingue un mese parziale gia'
            # completo da uno che va riscaricato perche' nel frattempo ERA5 ha
            # pubblicato altri giorni.
            "last_day": max(outcome.task.days) if outcome.task.days else None,
            "status": outcome.status,
            "size_bytes": outcome.size_bytes,
            "seconds": outcome.seconds,
            "message": outcome.message,
            "recorded_at": now,
        }
        for outcome in outcomes
    ]
