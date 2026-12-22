"""Addestra uno o piu' fold della validazione a finestra mobile.

I fold vanno addestrati separatamente: ognuno ha le proprie statistiche e il proprio
checkpoint. Con `--fold` se ne sceglie uno, senza vengono addestrati tutti quelli che
hanno abbastanza dati ingeriti.

Uso:
    python scripts/train_model.py --fold 0 --epochs 5
    python scripts/train_model.py --list
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

# Prima di importare torch. Sulla iGPU Windows (Level Zero) `expandable_segments:True` provoca
# thrashing dei segmenti virtuali e `UR_RESULT_ERROR_DEVICE_LOST`; `max_split_size_mb:128` limita
# la frammentazione senza mappature virtuali dinamiche. Un valore gia' dato resta.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128")

import psutil

from dwf.config import Config
from dwf.data.dataset import sample_starts
from dwf.registro import registra_esecuzione
from dwf.ripiego_xpu import RipiegoConversioni, disattiva_foreach_xpu, xpu_senza_fp64
from dwf.train import LATEST_NAME, TrainingError, fold_dir, resolve_device, train_fold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOME_BLOCCO = ".addestramento_in_corso"
# Scarto ammesso fra l'istante di creazione scritto nel blocco e quello del processo col suo PID.
TOLLERANZA_AVVIO_SECONDI = 1e-3


def pid_del_blocco(blocco: Path) -> int | None:
    """PID vivo dell'addestramento che tiene `blocco`; None se il blocco manca o e' orfano.

    Il blocco registra "pid avvio", con l'istante di creazione del processo: e' orfano se quel PID
    ora e' di un processo nato in un altro istante (riusato dopo un arresto forzato) o non Python.
    Il formato di prima, solo "pid", vale finche' il PID esiste, come prima.
    """
    try:
        parti = blocco.read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return None
    if len(parti) not in (1, 2) or not parti[0].isdigit():
        return None
    pid = int(parti[0])
    if not psutil.pid_exists(pid):
        return None
    if len(parti) == 1:
        return pid
    try:
        avvio = float(parti[1])
        processo = psutil.Process(pid)
        stesso = abs(processo.create_time() - avvio) < TOLLERANZA_AVVIO_SECONDI
        python = processo.name().lower().startswith("python")
    except (ValueError, psutil.NoSuchProcess):
        return None
    except psutil.AccessDenied:
        # Non si puo' verificare: vale come prima, finche' il PID esiste.
        return pid
    return pid if stesso and python else None


@contextmanager
def blocca_destinazione(cartella: Path) -> Iterator[None]:
    """Impedisce due addestramenti sulla stessa cartella; un blocco orfano si sostituisce."""
    cartella.mkdir(parents=True, exist_ok=True)
    blocco = cartella / NOME_BLOCCO
    try:
        descrittore = os.open(blocco, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = pid_del_blocco(blocco)
        if pid is not None:
            raise TrainingError(
                f"un altro addestramento (pid {pid}) usa gia' {cartella}: fermarlo prima"
            ) from None
        blocco.unlink()
        descrittore = os.open(blocco, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descrittore, "w", encoding="utf-8") as file:
        file.write(f"{os.getpid()} {psutil.Process().create_time()!r}")
    try:
        yield
    finally:
        blocco.unlink(missing_ok=True)


def snapshot_da_riprendere(cartella: Path) -> int | None:
    """Epoca dello snapshot `latest` di una corsa non conclusa, se c'e'."""
    stato = cartella / LATEST_NAME / "training_state.json"
    if not stato.exists():
        return None
    contenuto = json.loads(stato.read_text(encoding="utf-8"))
    return None if contenuto.get("completed") else int(contenuto["epoch"])


def override_training(config: Config, **valori: object) -> Config:
    """Applica override alla sezione di addestramento, rivalidando la configurazione.

    La configurazione e' immutabile per scelta, cosi' nessun modulo puo' cambiarla di
    nascosto a meta' esecuzione: gli override passano da qui e vengono rivalidati.
    """
    filtrati = {chiave: valore for chiave, valore in valori.items() if valore is not None}
    if not filtrati:
        return config
    dati = config.model_dump()
    dati["training"].update(filtrati)
    # `project_root` e' un campo della configurazione, quindi il dump lo conserva e i
    # percorsi restano ancorati alla stessa radice.
    return Config.model_validate(dati)


def fold_availability(config: Config) -> list[tuple[int, int, int, int]]:
    """Per ogni fold, quante finestre sono ammesse in train, validazione e test."""
    righe = []
    for indice in range(len(config.build_folds())):
        righe.append(
            (
                indice,
                len(sample_starts(config, indice, "train")),
                len(sample_starts(config, indice, "val")),
                len(sample_starts(config, indice, "test")),
            )
        )
    return righe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--fold", type=int, action="append", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--resume", action="store_true", help="Riprende dall'ultimo snapshot latest."
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "xpu"],
        default="auto",
        help="auto: XPU Intel se disponibile, altrimenti CPU.",
    )
    parser.add_argument(
        "--estendi-da",
        type=Path,
        default=None,
        help="Config della corsa da proseguire dal suo latest, in output nuovi.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Processi di lettura dati; non entra nell'impronta della config.",
    )
    parser.add_argument(
        "--solo-pesi-medi",
        action="store_true",
        help="Valida solo la media dei pesi, non anche i grezzi; non entra nell'impronta.",
    )
    parser.add_argument(
        "--ricalcola-statistiche",
        action="store_true",
        help="Ignora la cache delle statistiche di normalizzazione.",
    )
    parser.add_argument(
        "--list", action="store_true", help="Mostra i fold e le finestre disponibili."
    )
    args = parser.parse_args()

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    config = override_training(
        config,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        learning_rate=args.learning_rate,
    )

    disponibilita = fold_availability(config)
    if args.list:
        print(f"{'fold':>5} {'train':>8} {'val':>8} {'test':>8}  addestrabile")
        for indice, n_train, n_val, n_test in disponibilita:
            pronto = "si" if n_train and n_val else "no"
            print(f"{indice:5d} {n_train:8d} {n_val:8d} {n_test:8d}  {pronto}")
        return

    if args.fold is not None:
        richiesti = args.fold
    else:
        richiesti = [
            indice for indice, n_train, n_val, _ in disponibilita if n_train and n_val
        ]
        if not richiesti:
            print(
                "Nessun fold ha insieme finestre di train e di validazione. "
                "Ingerire piu' mesi, oppure usare --list per vedere lo stato."
            )
            raise SystemExit(1)

    print(
        f"addestramento di {len(richiesti)} fold, {config.training.epochs} epoche, "
        f"{config.training.samples_per_epoch} campioni per epoca, "
        f"crop {config.training.crop_size}"
    )

    # Sulla iGPU senza FP64 il driver rifiuta le conversioni di tipo e sbaglia le `_foreach_*`:
    # quelle operazioni vanno su CPU (agent/research/2026-12-09_igpu_iris_xe.md).
    ripiego = resolve_device(args.device).type == "xpu" and xpu_senza_fp64()
    if ripiego:
        disattiva_foreach_xpu()
        print("XPU senza FP64: operazioni rifiutate dal driver eseguite su CPU (dwf.ripiego_xpu)")

    sorgente = (
        Config.load(args.estendi_da, project_root=PROJECT_ROOT)
        if args.estendi_da is not None
        else None
    )
    esiti = []
    for indice in richiesti:
        cartella = fold_dir(config, indice)
        epoca_salvata = snapshot_da_riprendere(cartella)
        if epoca_salvata is not None and not args.resume and sorgente is None:
            print(
                f"fold {indice}: {cartella} ha uno snapshot all'epoca {epoca_salvata} di una "
                "corsa non conclusa; usare --resume (ripartire da zero lo cancellerebbe)"
            )
            continue
        try:
            with (
                blocca_destinazione(cartella),
                RipiegoConversioni() if ripiego else nullcontext(),
            ):
                esiti.append(
                    train_fold(
                        config,
                        indice,
                        resume=args.resume,
                        recalculate_stats=args.ricalcola_statistiche,
                        device=args.device,
                        extend_from=(
                            fold_dir(sorgente, indice) if sorgente is not None else None
                        ),
                        num_workers=args.num_workers,
                        solo_pesi_medi=args.solo_pesi_medi,
                    )
                )
        except TrainingError as errore:
            print(f"fold {indice}: {errore}")
            continue

    if not esiti:
        raise SystemExit(1)

    print("\nriepilogo:")
    for esito in esiti:
        print(
            f"  fold {esito.fold}: migliore all'epoca {esito.best_epoch}, "
            f"validazione {esito.best_val_loss:.4f} -> {esito.checkpoint}"
        )


if __name__ == "__main__":
    with registra_esecuzione("train_model", archivia_codice=True):
        main()
