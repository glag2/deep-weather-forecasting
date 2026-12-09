"""Registro delle esecuzioni: ogni script lascia un log completo e una copia del codice.

Il motivo. Fino a ora l'uscita di un addestramento esisteva solo se chi lo lanciava si
ricordava di redirigerla, e `metadata.json` registrava il commit anche quando l'albero era
sporco, cioe' quando quel commit non descriveva il codice che aveva girato. Qui ogni
esecuzione scrive, sotto `registro/`, un log con comando, stato di git e tutto l'output,
e se richiesto un archivio zip dei sorgenti esattamente come erano all'avvio.

Uso::

    from dwf.registro import registra_esecuzione

    if __name__ == "__main__":
        with registra_esecuzione("train_model", archivia_codice=True):
            main()
"""

from __future__ import annotations

import os
import shutil
import sys
import traceback
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import TextIO

from dwf.provenienza import VARIABILE_REGISTRO, _git

__all__ = [
    "CARTELLA_REGISTRO",
    "VARIABILE_REGISTRO",
    "conserva_precedente",
    "registra_esecuzione",
]

RADICE_PROGETTO = Path(__file__).resolve().parents[2]
CARTELLA_REGISTRO = RADICE_PROGETTO / "registro"
CARTELLE_DI_CODICE = ("src", "scripts", "configs", "tests")
ESTENSIONI_DI_CODICE = frozenset({".py", ".yaml", ".yml", ".ps1", ".toml"})


class _Sdoppiato:
    """Flusso che scrive sia sul terminale sia sul file di log."""

    def __init__(self, originale: TextIO, file: TextIO) -> None:
        self._originale = originale
        self._file = file

    def write(self, testo: str) -> int:
        self._originale.write(testo)
        self._file.write(testo)
        return len(testo)

    def flush(self) -> None:
        self._originale.flush()
        self._file.flush()

    def __getattr__(self, nome: str):
        return getattr(self._originale, nome)


def _archivia_codice(destinazione: Path) -> str:
    """Zip dei sorgenti del progetto; restituisce lo SHA-256 dell'archivio."""
    with zipfile.ZipFile(destinazione, "w", compression=zipfile.ZIP_DEFLATED) as archivio:
        for cartella in CARTELLE_DI_CODICE:
            base = RADICE_PROGETTO / cartella
            if not base.is_dir():
                continue
            for file in sorted(base.rglob("*")):
                if (
                    file.is_file()
                    and file.suffix in ESTENSIONI_DI_CODICE
                    and "__pycache__" not in file.parts
                ):
                    archivio.write(file, file.relative_to(RADICE_PROGETTO).as_posix())
    return sha256(destinazione.read_bytes()).hexdigest()


def _intestazione(nome: str, archivio: Path | None, impronta: str | None) -> str:
    modifiche = _git("status", "--porcelain")
    righe = [
        f"esecuzione   {nome}",
        f"inizio       {datetime.now().isoformat(timespec='seconds')}",
        f"comando      {' '.join([sys.executable, *sys.argv])}",
        f"cartella     {Path.cwd()}",
        f"git          {_git('rev-parse', '--abbrev-ref', 'HEAD')} "
        f"{_git('rev-parse', 'HEAD')}",
        "albero       "
        + ("?" if modifiche is None else f"{len(modifiche.splitlines())} file modificati"),
        f"python       {sys.version.split()[0]}",
    ]
    if archivio is not None:
        righe.append(f"codice       {archivio.name} sha256 {impronta}")
    return "\n".join(righe) + "\n" + "-" * 78 + "\n"


@contextmanager
def registra_esecuzione(
    nome: str, *, archivia_codice: bool = False, cartella: Path | None = None
) -> Iterator[Path]:
    """Duplica stdout e stderr in un log e, se richiesto, archivia il codice.

    Il log registra anche la conclusione, riuscita o fallita con il traceback, cosi' che
    un'esecuzione interrotta sia distinguibile da una finita. Restituisce il percorso del log.
    """
    radice = cartella or CARTELLA_REGISTRO
    radice.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Il PID separa avvii paralleli nello stesso secondo, che condividerebbero il log.
    base = radice / f"{marca}_{os.getpid()}_{Path(nome).stem}"
    copia = 1
    while base.with_suffix(".log").exists():
        copia += 1
        base = radice / f"{marca}_{os.getpid()}_{copia}_{Path(nome).stem}"
    percorso_log = base.with_suffix(".log")

    archivio = impronta = None
    if archivia_codice:
        archivio = base.with_name(base.name + "_codice.zip")
        impronta = _archivia_codice(archivio)

    precedente = os.environ.get(VARIABILE_REGISTRO)
    os.environ[VARIABILE_REGISTRO] = str(percorso_log)
    inizio = datetime.now()
    with percorso_log.open("w", encoding="utf-8", buffering=1) as file:
        file.write(_intestazione(nome, archivio, impronta))
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout = _Sdoppiato(stdout, file)
        sys.stderr = _Sdoppiato(stderr, file)
        esito = "riuscita"
        try:
            yield percorso_log
        except BaseException as errore:
            # Anche Ctrl+C e SystemExit vanno registrati: sono proprio i casi che si perdono.
            if isinstance(errore, SystemExit) and errore.code in (None, 0):
                raise
            esito = f"fallita: {type(errore).__name__}"
            file.write(traceback.format_exc())
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr
            durata = (datetime.now() - inizio).total_seconds()
            file.write(
                f"{'-' * 78}\nfine         {datetime.now().isoformat(timespec='seconds')}"
                f"\ndurata       {durata:.1f} s\nesito        {esito}\n"
            )
            if precedente is None:
                os.environ.pop(VARIABILE_REGISTRO, None)
            else:
                os.environ[VARIABILE_REGISTRO] = precedente


def conserva_precedente(percorso: Path) -> Path | None:
    """Sposta un file esistente in `storico/` accanto, invece di lasciarlo sovrascrivere."""
    if not percorso.exists():
        return None
    storico = percorso.parent / "storico"
    storico.mkdir(exist_ok=True)
    marca = datetime.fromtimestamp(percorso.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    destinazione = storico / f"{marca}_{percorso.name}"
    shutil.move(percorso, destinazione)
    return destinazione
