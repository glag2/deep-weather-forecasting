"""Scarica le maschere nuvole MSG a 0 gradi (CLM) degli slot 2004-2008, che mancano allo storico.

`msg_clm_griglia.zarr` ha nuvole solo dal 2009, ma la collezione `EO:EUM:DAT:MSG:CLM` del Data
Store EUMETSAT parte dal 29/01/2004. Per ogni slot a 6 ore da `--da` ad `--a` lo script scarica il
prodotto scelto con la regola di `download_meteosat_cloud_masks_direct.py` (il piu' vicino entro
45 minuti, altrimenti l'ultimo delle 6 ore prima), con il client REST di
`aggiorna_nuvole_meteosat.py` (credenziali `EUMETSAT_CONSUMER_KEY`/`EUMETSAT_CONSUMER_SECRET` da
`.env`, mai stampate). Gli zip vanno in `--archivi`/AAAA/MM come quelli dal 2009, i record in un
manifest JSONL a parte: il `manifest.jsonl` storico non si tocca.

Ripartibile: salta gli slot gia' risolti (zip presente con la dimensione registrata, o nessun
prodotto); alla fine ritenta una volta i falliti e chiude il giro con una riga `fine`, che
`costruisci_nuvole_2004.py` aspetta. Si ferma senza `fine` se il disco libero scende sotto
`--disco-minimo-gb` o se compare il file `<manifest>.ferma`.

Uso (dalla radice del progetto; con `OPENBLAS_NUM_THREADS=1`, altrimenti il solo `import numpy`
impegna ~0,7 GB su questa macchina):
    python scripts/scarica_nuvole_2004.py --prova
    python scripts/scarica_nuvole_2004.py
    python scripts/scarica_nuvole_2004.py --istanti 2004-07-15T12 --archivi X --manifest X/m.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from aggiorna_nuvole_meteosat import (
    RIEMPIMENTO_MASSIMO,
    SCARTO_MASSIMO,
    VARIABILE_CHIAVE,
    VARIABILE_SEGRETO,
    CollezioneDataStore,
    SessioneDataStore,
    istante_slot,
)
from download_meteosat_cloud_masks_direct import COLLECTION, download_target, target_key

from dwf.credentials import load_env_file
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARTELLA_ARCHIVI = PROJECT_ROOT / "datasets" / "raw_meteosat_clm_full"
MANIFEST = CARTELLA_ARCHIVI / "manifest_2004_2008.jsonl"
# Primo giorno della collezione CLM a 0 gradi; l'ultimo slot e' quello prima dello storico.
INIZIO = datetime(2004, 1, 29, 0)
FINE = datetime(2008, 12, 31, 18)
PASSO_SLOT = timedelta(hours=6)
MB_PER_PRODOTTO = 0.56
DISCO_MINIMO_GB = 25.0
RIEPILOGO_OGNI = 100


def slot_tra(da: datetime, a: datetime) -> list[datetime]:
    """Gli slot a 6 ore da `da` ad `a` compresi."""
    if a < da:
        raise ValueError(f"{a} precede {da}")
    return [da + PASSO_SLOT * passo for passo in range((a - da) // PASSO_SLOT + 1)]


def leggi_manifest(percorso: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """L'ultimo record di ogni slot e la riga `fine` del giro piu' recente, se c'e'.

    Una riga `avvio` annulla la `fine` precedente: e' ripartito un giro che puo' ancora
    cambiare i record. Le righe illeggibili (scrittura interrotta) si ignorano.
    """
    record: dict[str, dict[str, Any]] = {}
    fine = None
    if not percorso.exists():
        return record, fine
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        try:
            voce = json.loads(riga)
        except json.JSONDecodeError:
            continue
        if "avvio" in voce:
            fine = None
        elif "fine" in voce:
            fine = voce
        elif voce.get("target_utc"):
            record[voce["target_utc"]] = voce
    return record, fine


def zip_presente(record: dict[str, Any] | None) -> bool:
    """Lo zip del record scaricato esiste e ha la dimensione registrata."""
    if not record or record.get("status") != "downloaded":
        return False
    percorso = Path(str(record.get("path", "")))
    return percorso.is_file() and percorso.stat().st_size == record.get("size_bytes")


def risolto(record: dict[str, Any] | None) -> bool:
    """Lo slot non va piu' cercato: zip presente, o nessun prodotto nella finestra storica."""
    return bool(record) and (record.get("status") == "unavailable" or zip_presente(record))


def processo_vivo(pid: int) -> bool:
    """Il PID e' di un processo Python ancora in vita."""
    import psutil

    try:
        return "python" in psutil.Process(pid).name().lower()
    except psutil.Error:
        return False


def file_blocco(manifest: Path) -> Path:
    return manifest.with_name(manifest.name + ".lock")


def file_ferma(manifest: Path) -> Path:
    return manifest.with_name(manifest.name + ".ferma")


@contextmanager
def blocco_processo(percorso: Path) -> Iterator[None]:
    """Un solo scaricamento per manifest; il blocco lasciato da un processo morto si riprende."""
    if percorso.exists():
        try:
            pid = int(percorso.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            pid = 0
        if pid and pid != os.getpid() and processo_vivo(pid):
            raise SystemExit(f"Scaricamento gia' in corso (PID {pid}, {percorso})")
        percorso.unlink(missing_ok=True)
    descrittore = os.open(percorso, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descrittore, f"{os.getpid()} {adesso_utc()}\n".encode())
    finally:
        os.close(descrittore)
    try:
        yield
    finally:
        percorso.unlink(missing_ok=True)


def adesso_utc() -> str:
    return f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"


def disco_libero_gb(cartella: Path) -> float:
    return shutil.disk_usage(cartella).free / 2**30


def aggiungi_riga(percorso: Path, voce: dict[str, Any]) -> None:
    with percorso.open("a", encoding="utf-8") as uscita:
        uscita.write(json.dumps(voce, sort_keys=True) + "\n")


def priorita_bassa() -> None:
    """Priorita' sotto la normale: l'addestramento sulla stessa macchina viene prima."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)


def credenziali(env_file: Path) -> tuple[str, str]:
    """Chiave e segreto del Data Store da ambiente o `.env`; mai stampati."""
    load_env_file(env_file)
    chiave, segreto = os.environ.get(VARIABILE_CHIAVE), os.environ.get(VARIABILE_SEGRETO)
    if not chiave or not segreto:
        raise SystemExit(f"Mancano {VARIABILE_CHIAVE} e {VARIABILE_SEGRETO} (file .env)")
    radici = Path(os.environ.get("TEMP", "")) / "dwf_bench" / "windows_roots.pem"
    if radici.is_file():
        # Proxy che ricifra il TLS, come negli altri script di download.
        os.environ.setdefault("REQUESTS_CA_BUNDLE", str(radici))
    return chiave, segreto


def scarica_giro(
    obiettivi: list[datetime],
    accesso: tuple[str, str],
    argomenti: argparse.Namespace,
    scrivi: Callable[[dict[str, Any]], None],
) -> str | None:
    """Scarica gli slot con `--thread` thread; restituisce il motivo se il giro si e' fermato."""
    locale = threading.local()
    ferma = threading.Event()
    motivi: list[str] = []

    def collezione() -> CollezioneDataStore:
        if getattr(locale, "collezione", None) is None:
            locale.collezione = CollezioneDataStore(SessioneDataStore(*accesso), COLLECTION)
        return locale.collezione

    def lavora(obiettivo: datetime) -> dict[str, Any] | None:
        if ferma.is_set():
            return None
        if file_ferma(argomenti.manifest).exists():
            motivi.append(f"trovato {file_ferma(argomenti.manifest).name}")
        elif disco_libero_gb(argomenti.archivi) < argomenti.disco_minimo_gb:
            motivi.append(f"disco libero sotto {argomenti.disco_minimo_gb:g} GB")
        if motivi:
            ferma.set()
            return None
        try:
            return download_target(
                collezione(), obiettivo.replace(tzinfo=UTC), argomenti.archivi,
                argomenti.tentativi, SCARTO_MASSIMO, RIEMPIMENTO_MASSIMO,
            )
        except Exception as errore:  # uno slot fallito non ferma gli altri
            return {"status": "failed", "target_utc": target_key(obiettivo),
                    "error": str(errore)[:300]}

    avvio = time.monotonic()
    fatti = scaricati_mb = 0
    with ThreadPoolExecutor(max_workers=argomenti.thread) as esecutore:
        futuri = [esecutore.submit(lavora, obiettivo) for obiettivo in obiettivi]
        for futuro in as_completed(futuri):
            record = futuro.result()
            if record is None:
                continue
            record["controllato_utc"] = adesso_utc()
            scrivi(record)
            fatti += 1
            if record["status"] == "downloaded":
                scaricati_mb += record["size_bytes"] / 1e6
                dettaglio = (
                    f"{record['product_id']} scarto {record['source_offset_minutes']} min "
                    f"{record['size_bytes'] // 1000} kB"
                )
            elif record["status"] == "unavailable":
                dettaglio = "nessun prodotto da -6 h a +45 min"
            else:
                dettaglio = f"FALLITO {record.get('error', '')}"
            print(f"[{fatti}/{len(obiettivi)}] {record['target_utc']} {dettaglio}", flush=True)
            if fatti % RIEPILOGO_OGNI == 0:
                minuti = (time.monotonic() - avvio) / 60
                ritmo = fatti / max(minuti, 1e-6)
                print(
                    f"  -- {fatti} slot in {minuti:.0f} min ({ritmo:.1f}/min, "
                    f"{scaricati_mb:.0f} MB), mancano ~{(len(obiettivi) - fatti) / ritmo:.0f} "
                    f"min, disco libero {disco_libero_gb(argomenti.archivi):.1f} GB",
                    flush=True,
                )
    return motivi[0] if motivi else None


def esegui(argomenti: argparse.Namespace) -> int:
    obiettivi = argomenti.istanti or slot_tra(argomenti.da, argomenti.a)
    record, _ = leggi_manifest(argomenti.manifest)
    da_fare = [ob for ob in obiettivi if not risolto(record.get(target_key(ob)))]
    argomenti.archivi.mkdir(parents=True, exist_ok=True)
    print(
        f"nuvole MSG CLM {target_key(obiettivi[0])} -> {target_key(obiettivi[-1])}: "
        f"{len(obiettivi)} slot, {len(obiettivi) - len(da_fare)} gia' risolti, "
        f"{len(da_fare)} da scaricare (~{len(da_fare) * MB_PER_PRODOTTO / 1000:.1f} GB), "
        f"disco libero {disco_libero_gb(argomenti.archivi):.1f} GB\n"
        f"  zip in {argomenti.archivi}, manifest {argomenti.manifest}",
        flush=True,
    )
    if argomenti.prova:
        return 0
    accesso = credenziali(argomenti.env_file)
    priorita_bassa()

    def scrivi(voce: dict[str, Any]) -> None:
        aggiungi_riga(argomenti.manifest, voce)

    with blocco_processo(file_blocco(argomenti.manifest)):
        scrivi({"avvio": adesso_utc(), "pid": os.getpid(), "slot": len(obiettivi),
                "da_fare": len(da_fare)})
        motivo = scarica_giro(da_fare, accesso, argomenti, scrivi)
        if motivo is None:
            record, _ = leggi_manifest(argomenti.manifest)
            falliti = [
                ob for ob in obiettivi
                if (record.get(target_key(ob)) or {}).get("status") == "failed"
            ]
            if falliti:
                print(f"secondo giro sui {len(falliti)} falliti", flush=True)
                motivo = scarica_giro(falliti, accesso, argomenti, scrivi)
        if motivo is not None:
            print(f"FERMATO: {motivo}; si riprende rilanciando lo script", flush=True)
            return 2
        record, _ = leggi_manifest(argomenti.manifest)
        finali = [record.get(target_key(ob)) for ob in obiettivi]
        scaricati = sum(zip_presente(voce) for voce in finali)
        senza = sum((voce or {}).get("status") == "unavailable" for voce in finali)
        conteggi = {
            "scaricati": scaricati,
            "non_disponibili": senza,
            "falliti": len(obiettivi) - scaricati - senza,
        }
        scrivi({"fine": adesso_utc(), "slot": len(obiettivi), **conteggi})
    print(
        f"FINE: {conteggi['scaricati']} scaricati, {conteggi['non_disponibili']} senza prodotto, "
        f"{conteggi['falliti']} falliti", flush=True,
    )
    return 1 if conteggi["falliti"] else 0


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--da", type=istante_slot, default=INIZIO, help="AAAA-MM-GGTHH UTC")
    parser.add_argument("--a", type=istante_slot, default=FINE, help="AAAA-MM-GGTHH UTC")
    parser.add_argument("--istanti", type=istante_slot, nargs="+", help="slot espliciti")
    parser.add_argument("--archivi", type=Path, default=CARTELLA_ARCHIVI)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--thread", type=int, default=3)
    parser.add_argument("--tentativi", type=int, default=3)
    parser.add_argument("--disco-minimo-gb", type=float, default=DISCO_MINIMO_GB)
    parser.add_argument("--prova", action="store_true", help="conta e stima, non scarica")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    argomenti = parser.parse_args(argv)
    if argomenti.a < argomenti.da:
        parser.error("--a precede --da")
    if not 1 <= argomenti.thread <= 8 or argomenti.tentativi < 1:
        parser.error("--thread fra 1 e 8, --tentativi almeno 1")
    if argomenti.disco_minimo_gb < 0:
        parser.error("--disco-minimo-gb non negativo")
    if argomenti.manifest.resolve() == (argomenti.archivi / "manifest.jsonl").resolve():
        parser.error("il manifest storico manifest.jsonl non si scrive: serve un altro --manifest")
    return argomenti


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    if argomenti.prova:
        return esegui(argomenti)
    with registra_esecuzione("scarica_nuvole_2004"):
        return esegui(argomenti)


if __name__ == "__main__":
    raise SystemExit(main())
