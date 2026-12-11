"""Scarica dal mirror AWS i soli campi in quota (u/v a 850 e 700 hPa, q a 850) delle analisi IFS.

Per ogni analisi a step 0 gia' negli archivi dei 15 canali (storico e operativo) chiede con
richieste HTTP Range i soli 5 messaggi di `EXTENSION_FIELDS` e li salva in un archivio parallelo
con lo stesso layout (`<data>/<ora>z/<stem>.index`, `<stem>.selected.grib2`, `manifest.json`),
tramite `archivio_operativo.archive_date`. Gli archivi dei 15 canali, la raccolta e i controlli
non cambiano. L'indice si copia da quello gia' archiviato (stesso file del mirror): ogni messaggio
scaricato si verifica poi su intestazione GRIB2, lunghezza e chiusura `7777`. Riprende da dove si
e' fermato: le corse complete si saltano. Il bucket S3 risponde spesso 503 SlowDown: ogni
richiesta si ripete con attese crescenti e fra una corsa e l'altra resta una pausa. Come la
raccolta, le corse con meno di 2 giorni vengono da data.ecmwf.int, le altre dal mirror AWS.

Con `--incrementale` (giornata di P) prende cio' che manca fino ad adesso dalla analisi piu'
recente all'indietro, e si ferma da solo dopo `--ore-massime` (default 0,4 h): le analisi della
prossima finestra di previsione arrivano per prime, le altre nei giorni dopo.

Uso:
    python scripts/scarica_campi_quota_ifs.py --prova
    python scripts/scarica_campi_quota_ifs.py --min-libero-gb 20
    python scripts/scarica_campi_quota_ifs.py --incrementale
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, install_opener

import archivio_operativo
from archivio_operativo import archive_date, load_manifest, write_manifest

from dwf.data.operational import (
    ARCHIVED_SOURCE,
    EXTENSION_FIELDS,
    OperationalRun,
    read_index,
    selected_analysis_entries,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVI_ANALISI = (
    PROJECT_ROOT / "datasets" / "operational_archive_storico",
    PROJECT_ROOT / "datasets" / "operational_archive",
)
ARCHIVIO_QUOTA = PROJECT_ROOT / "datasets" / "operational_archive_quota"
CAMPI_QUOTA = tuple(EXTENSION_FIELDS)
HOST_AMMESSI = (
    "ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "data.ecmwf.int",
    archivio_operativo.HOST_PC,
    # Il token SAS della copia PC passa da open_with_retry, che main sostituisce con
    # apri_con_pazienza: senza questo host nessuna corsa vecchia si firma.
    urlsplit(archivio_operativo.TOKEN_PC).hostname,
)
CODICI_RALLENTAMENTO = (429, 500, 502, 503, 504)
# Il 503 SlowDown del bucket arriva a caso e a tratti (03/11 sera: 4-5 richieste su 6, anche a una
# ogni 3 s): si riprova a passo costante e si allungano le attese solo se dura.
TENTATIVI_RICHIESTA = 40
TENTATIVI_RAPIDI = 30
ATTESA_RICHIESTA_S = 2.0
ATTESA_RICHIESTA_MASSIMA_S = 60.0
ATTESA_CORSA_INIZIALE_S = 120.0
ATTESA_CORSA_MASSIMA_S = 1800.0
# Come raccogli_operativo.py: data.ecmwf.int tiene circa 4 giorni.
ETA_MASSIMA_ECMWF = timedelta(days=2)
ORE_MASSIME_INCREMENTALE = 0.4
_APRI_ORIGINALE = archivio_operativo.open_with_retry


class SpazioInsufficiente(RuntimeError):
    """Disco sotto la soglia: si ferma prima di riempirlo."""


def controlla_url(url: str) -> str:
    """Solo https verso gli host di HOST_AMMESSI, senza credenziali o porte."""
    parti = urlsplit(url)
    if (
        parti.scheme != "https"
        or parti.hostname not in HOST_AMMESSI
        or parti.username is not None
        or parti.port not in (None, 443)
    ):
        raise ValueError(f"URL non ammessa: {url}")
    return url


class RedirectControllato(HTTPRedirectHandler):
    """Segue un redirect solo verso gli host ammessi."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        controlla_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def apri_con_pazienza(
    request: Request,
    *,
    apri: Callable[[Request], Any] | None = None,
    attendi: Callable[[float], None] = time.sleep,
    tentativi: int = TENTATIVI_RICHIESTA,
):
    """`open_with_retry` di archivio_operativo ripetuta sui rallentamenti, a passo costante e poi
    con attese che raddoppiano."""
    apri = apri or _APRI_ORIGINALE
    controlla_url(request.full_url)
    # Anche qui, non solo in open_with_retry: la griglia globale apre con urlopen diretto.
    request.full_url = archivio_operativo.firma_pc(request.full_url)
    token_rinnovato = False
    for tentativo in range(tentativi):
        try:
            risposta = apri(request)
        except HTTPError as errore:
            if errore.code == 403 and urlsplit(request.full_url).hostname == (
                archivio_operativo.HOST_PC
            ):
                if token_rinnovato:
                    raise
                errore.close()
                request.full_url = archivio_operativo.firma_pc(request.full_url, rinnova=True)
                token_rinnovato = True
                continue
            if errore.code not in CODICI_RALLENTAMENTO or tentativo == tentativi - 1:
                raise
            errore.close()
            raddoppi = max(0, tentativo - TENTATIVI_RAPIDI + 1)
            attesa = min(ATTESA_RICHIESTA_MASSIMA_S, ATTESA_RICHIESTA_S * 2**raddoppi)
            attendi(attesa * random.uniform(0.75, 1.25))
            continue
        try:
            controlla_url(risposta.geturl())
        except ValueError:
            risposta.close()
            raise
        return risposta
    raise RuntimeError("Risposta HTTP assente dopo i tentativi consentiti")


def analisi_archiviate(archivi: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Corse a step 0 complete negli archivi dei 15 canali, per chiave; gli ultimi prevalgono.

    Ogni voce porta anche `_archivio`, la cartella da cui viene.
    """
    analisi: dict[str, dict[str, Any]] = {}
    for archivio in archivi:
        for chiave, voce in load_manifest(archivio / "manifest.json").items():
            if int(voce.get("step_hours", -1)) == 0 and not voce.get("analysis_fields_missing"):
                analisi[chiave] = {**voce, "_archivio": str(archivio)}
    return dict(
        sorted(analisi.items(), key=lambda item: (str(item[1]["date"]), int(item[1]["hour"])))
    )


def corsa_di(voce: dict[str, Any], adesso: datetime | None = None) -> OperationalRun:
    """La corsa archiviata, dallo stesso stream: da data.ecmwf.int se ha meno di 2 giorni
    (`adesso` UTC senza fuso, default ora), altrimenti dal mirror AWS."""
    istante = datetime.fromisoformat(str(voce["date"])) + timedelta(hours=int(voce["hour"]))
    adesso = adesso or datetime.now(UTC).replace(tzinfo=None)
    sorgente = "ecmwf" if adesso - istante < ETA_MASSIMA_ECMWF else ARCHIVED_SOURCE
    return OperationalRun(istante.date(), istante.hour, 0, str(voce["stream"]), sorgente)


def _cartella(radice: Path, corsa: OperationalRun) -> Path:
    return radice / corsa.date_token / f"{corsa.run_hour:02d}z"


def corsa_completa(radice: Path, corsa: OperationalRun, voce: Any) -> bool:
    """Voce con i 5 campi in quota e file indice e GRIB presenti con i byte registrati."""
    if not isinstance(voce, dict) or voce.get("analysis_fields_missing"):
        return False
    if sorted(voce.get("selected_fields", [])) != sorted(CAMPI_QUOTA):
        return False
    cartella = _cartella(radice, corsa)
    for campo, nome in (("index", f"{corsa.stem}.index"), ("grib", f"{corsa.stem}.selected.grib2")):
        percorso = cartella / nome
        if not percorso.is_file() or percorso.stat().st_size != voce.get(f"{campo}_bytes"):
            return False
    return True


def corse_da_scaricare(
    analisi: dict[str, dict[str, Any]], radice: Path
) -> list[tuple[str, dict[str, Any]]]:
    """Le analisi archiviate senza i campi in quota completi nell'archivio parallelo."""
    manifest = load_manifest(radice / "manifest.json")
    return [
        (chiave, voce)
        for chiave, voce in analisi.items()
        if not corsa_completa(radice, corsa_di(voce), manifest.get(chiave))
    ]


def indice_archiviato(voce: dict[str, Any]) -> Path:
    """L'indice della corsa nell'archivio dei 15 canali (layout `<data>/<ora>z/<file>`)."""
    return Path(voce["_archivio"]).joinpath(*Path(str(voce["index"])).parts[-3:])


def copia_indice(voce: dict[str, Any], radice: Path) -> Path | None:
    """Copia l'indice gia' archiviato, cosi' `archive_date` non lo richiede al mirror."""
    corsa = corsa_di(voce)
    destinazione = _cartella(radice, corsa) / f"{corsa.stem}.index"
    if destinazione.is_file() and destinazione.stat().st_size > 0:
        return destinazione
    sorgente = indice_archiviato(voce)
    if not sorgente.is_file():
        return None
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    temporaneo = destinazione.with_name(destinazione.name + ".part")
    shutil.copyfile(sorgente, temporaneo)
    temporaneo.replace(destinazione)
    return destinazione


def lunghezze_selezionate(indice: Path) -> list[int]:
    """Byte dei 5 messaggi in quota, nell'ordine in cui stanno nel GRIB selettivo."""
    selezionati = selected_analysis_entries(read_index(indice), 0, CAMPI_QUOTA)
    if len(selezionati) != len(CAMPI_QUOTA):
        raise RuntimeError(
            f"Indice {indice}: {len(selezionati)} campi in quota su {len(CAMPI_QUOTA)}"
        )
    return [voce.length for voce in selezionati]


def controlla_messaggi(grib: Path, lunghezze: Sequence[int]) -> None:
    """Ogni messaggio inizia con `GRIB`, edizione 2, lunghezza attesa, e finisce con `7777`."""
    if grib.stat().st_size != sum(lunghezze):
        raise RuntimeError(f"{grib}: {grib.stat().st_size} byte, attesi {sum(lunghezze)}")
    with grib.open("rb") as file:
        for numero, lunghezza in enumerate(lunghezze):
            messaggio = file.read(lunghezza)
            if (
                messaggio[:4] != b"GRIB"
                or messaggio[7] != 2
                or int.from_bytes(messaggio[8:16], "big") != lunghezza
                or messaggio[-4:] != b"7777"
            ):
                raise RuntimeError(f"{grib}: messaggio {numero} non e' un GRIB2 di {lunghezza} B")


def scarica_corsa(chiave: str, voce: dict[str, Any], radice: Path) -> None:
    """Scarica i 5 campi di una corsa e li verifica; se la verifica fallisce non resta nulla."""
    corsa = corsa_di(voce)
    controlla_url(corsa.index_url)
    controlla_url(corsa.grib_url)
    copia_indice(voce, radice)
    archive_date(
        argparse.Namespace(
            root=radice, fields=CAMPI_QUOTA, stream=corsa.stream, source=corsa.source,
            dry_run=False,
        ),
        corsa.run_date,
        [corsa.run_hour],
        [0],
    )
    cartella = _cartella(radice, corsa)
    grib = cartella / f"{corsa.stem}.selected.grib2"
    try:
        controlla_messaggi(grib, lunghezze_selezionate(cartella / f"{corsa.stem}.index"))
    except RuntimeError:
        grib.unlink(missing_ok=True)
        manifest = load_manifest(radice / "manifest.json")
        if manifest.pop(chiave, None) is not None:
            write_manifest(radice / "manifest.json", manifest)
        raise


def libero_gb(cartella: Path) -> float:
    esistente = cartella if cartella.exists() else cartella.parent
    return shutil.disk_usage(esistente).free / 1e9


def scarica(
    corse: Sequence[tuple[str, dict[str, Any]]],
    radice: Path,
    *,
    pausa_s: float = 1.0,
    min_libero_gb: float = 20.0,
    scadenza: float | None = None,
    file_stop: Path | None = None,
    scarica_una: Callable[[str, dict[str, Any], Path], None] = scarica_corsa,
    attendi: Callable[[float], None] = time.sleep,
    spazio: Callable[[Path], float] = libero_gb,
) -> tuple[int, list[str]]:
    """Scarica le corse in ordine; i rallentamenti e la rete assente si riprovano con attese.

    Restituisce le corse scaricate e gli errori (404, campi mancanti, verifica fallita).
    `scadenza` (time.monotonic) ferma il giro fra una corsa e l'altra e prima di un'attesa che
    la supererebbe; `file_stop`, se esiste, fra una corsa e l'altra.
    """
    scaricate = 0
    errori: list[str] = []
    inizio = time.monotonic()
    for numero, (chiave, voce) in enumerate(corse, 1):
        if scadenza is not None and time.monotonic() > scadenza:
            print(f"tempo massimo raggiunto dopo {numero - 1} corse", flush=True)
            break
        if file_stop is not None and file_stop.exists():
            print(f"file di stop {file_stop}: fermo dopo {numero - 1} corse", flush=True)
            break
        if spazio(radice) < min_libero_gb:
            raise SpazioInsufficiente(
                f"disco libero {spazio(radice):.1f} GB < {min_libero_gb:.0f} GB, "
                f"fermo prima di {chiave}"
            )
        attesa = ATTESA_CORSA_INIZIALE_S
        while True:
            try:
                scarica_una(chiave, voce, radice)
                scaricate += 1
                break
            except HTTPError as errore:
                if errore.code not in CODICI_RALLENTAMENTO:
                    errori.append(f"{chiave}: HTTP {errore.code}")
                    print(f"errore {chiave}: HTTP {errore.code}", flush=True)
                    break
                motivo = f"HTTP {errore.code}"
            except (URLError, TimeoutError, ConnectionError, HTTPException) as errore:
                motivo = f"{type(errore).__name__}: {errore}"
            except (RuntimeError, ValueError, OSError) as errore:
                errori.append(f"{chiave}: {type(errore).__name__}: {errore}")
                print(f"errore {chiave}: {type(errore).__name__}: {errore}", flush=True)
                break
            if (scadenza is not None and time.monotonic() + attesa > scadenza) or (
                file_stop is not None and file_stop.exists()
            ):
                print(f"tempo massimo o file di stop: fermo su {chiave} ({motivo})", flush=True)
                return scaricate, errori
            print(f"rallentamento {chiave}: {motivo}, nuova prova fra {attesa:.0f} s", flush=True)
            attendi(attesa)
            attesa = min(2 * attesa, ATTESA_CORSA_MASSIMA_S)
        if numero % 25 == 0 or numero == len(corse):
            trascorso = time.monotonic() - inizio
            restanti = (len(corse) - numero) * trascorso / numero
            print(
                f"{numero}/{len(corse)} corse in {trascorso / 60:.0f} min, scaricate {scaricate}, "
                f"errori {len(errori)}, mancano ~{restanti / 60:.0f} min",
                flush=True,
            )
        attendi(pausa_s)
    return scaricate, errori


def stampa_prova(corse: Sequence[tuple[str, dict[str, Any]]]) -> None:
    """Corse, URL e byte attesi dagli indici archiviati, senza rete."""
    totale = 0
    for _chiave, voce in corse:
        indice = indice_archiviato(voce)
        if indice.is_file():
            totale += sum(lunghezze_selezionate(indice))
    for chiave, voce in [*corse[:3], *corse[3:][-3:]]:
        corsa = corsa_di(voce)
        print(f"  {chiave} {corsa.stream}: {controlla_url(corsa.grib_url)}")
    print(f"{len(corse)} corse da scaricare, {totale / 1e9:.2f} GB attesi")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ARCHIVIO_QUOTA)
    parser.add_argument("--da", type=date.fromisoformat, help="prima data inclusa")
    parser.add_argument("--fino", type=date.fromisoformat, help="ultima data inclusa")
    parser.add_argument("--pausa", type=float, default=1.0, help="secondi fra due corse")
    parser.add_argument("--min-libero-gb", type=float, default=20.0)
    parser.add_argument(
        "--ore-massime", type=float,
        help=f"default 72, {ORE_MASSIME_INCREMENTALE} con --incrementale",
    )
    parser.add_argument(
        "--incrementale", action="store_true",
        help="cio' che manca fino ad adesso, dall'analisi piu' recente all'indietro",
    )
    parser.add_argument(
        "--file-stop", type=Path, help="se il file esiste si ferma fra una corsa e l'altra"
    )
    parser.add_argument("--prova", action="store_true", help="elenca senza scaricare")
    args = parser.parse_args()
    radice = args.root.resolve()
    if radice in {archivio.resolve() for archivio in ARCHIVI_ANALISI}:
        parser.error("--root non puo' essere un archivio dei 15 canali")
    if args.incrementale and (args.da or args.fino):
        parser.error("con --incrementale le date le sceglie lo script: niente --da o --fino")
    ore_massime = args.ore_massime
    if ore_massime is None:
        ore_massime = ORE_MASSIME_INCREMENTALE if args.incrementale else 72.0

    analisi = {
        chiave: voce
        for chiave, voce in analisi_archiviate(ARCHIVI_ANALISI).items()
        if (args.da is None or date.fromisoformat(str(voce["date"])) >= args.da)
        and (args.fino is None or date.fromisoformat(str(voce["date"])) <= args.fino)
    }
    corse = corse_da_scaricare(analisi, radice)
    if args.incrementale:
        corse.reverse()
    print(
        f"analisi archiviate {len(analisi)}, gia' complete {len(analisi) - len(corse)}, "
        f"da scaricare {len(corse)}; archivio {radice}; disco libero {libero_gb(radice):.1f} GB",
        flush=True,
    )
    if args.prova:
        stampa_prova(corse)
        return

    install_opener(build_opener(RedirectControllato()))
    archivio_operativo.open_with_retry = apri_con_pazienza
    try:
        scaricate, errori = scarica(
            corse,
            radice,
            pausa_s=args.pausa,
            min_libero_gb=args.min_libero_gb,
            scadenza=time.monotonic() + 3600 * ore_massime,
            file_stop=args.file_stop,
        )
    except SpazioInsufficiente as errore:
        print(f"FERMO: {errore}", flush=True)
        raise SystemExit(3) from None
    restano = len(corse_da_scaricare(analisi, radice))
    print(f"completato: scaricate {scaricate}, errori {len(errori)}, ancora da scaricare {restano}")
    for errore in errori[:50]:
        print(f"  {errore}")
    if restano:
        raise SystemExit(1)


if __name__ == "__main__":
    with registra_esecuzione("scarica_campi_quota_ifs"):
        main()
