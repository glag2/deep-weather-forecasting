"""Lettura anticipata dei lotti sulla iGPU, solo lato CPU, senza toccare dwf.

Sulla iGPU `run_epoch` legge il lotto successivo solo a passo finito (`batch_anticipati` e' escluso
per la memoria condivisa): la iGPU resta ferma per tutta la lettura. Qui un thread legge il lotto
successivo (zarr, aumenti, collate: tutto su CPU) mentre la iGPU calcola il corrente; la copia sul
device resta nel thread che addestra, come in `_sul_device`. Al piu' un lotto in anticipo: circa
0,35 GB di RAM in piu'. L'ordine dei lotti e gli aumenti non cambiano (generatori con chiave per
lotto nel dataset, campionatore letto da un solo thread).

Si sostituisce `dwf.train.run_epoch` con un involucro che passa un loader anticipato; il resto
(riprese fini comprese) vede lo stesso loader: `len`, `batch_sampler` e `salta_lotti` passano al
vero. Ogni `OGNI` lotti scrive sullo stderr il tempo medio di lettura e di attesa.
"""

from __future__ import annotations

import inspect
import queue
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import dwf.train as addestramento

OGNI = 64
DISPOSITIVI = {"xpu"}  # le prove su CPU aggiungono "cpu"
if addestramento.run_epoch.__module__ != "dwf.train":
    raise RuntimeError("anticipo_xpu va importato prima di sostituire run_epoch")
_FIRMA = inspect.signature(addestramento.run_epoch)


def scrivi(testo: str) -> None:
    print(f"[anticipo {time.strftime('%H:%M:%S')}] {testo}", file=sys.stderr, flush=True)


class _Fine:
    pass


def anticipa(iterabile: Any, nome: str) -> Iterator[Any]:
    """I lotti di `iterabile`, letti in un thread con uno in anticipo."""
    pronti: queue.Queue[Any] = queue.Queue()
    posto = threading.Semaphore(1)
    fermo = threading.Event()
    lettura = {"secondi": 0.0}

    def prepara() -> None:
        try:
            iteratore = iter(iterabile)
            while True:
                # Il posto si prende prima di leggere: in RAM al piu' il lotto che si calcola e
                # quello che si legge.
                posto.acquire()
                if fermo.is_set():
                    break
                inizio = time.perf_counter()
                try:
                    lotto = next(iteratore)
                except StopIteration:
                    break
                lettura["secondi"] += time.perf_counter() - inizio
                pronti.put(lotto)
                del lotto
        except BaseException as errore:
            pronti.put(errore)
        finally:
            pronti.put(_Fine)

    threading.Thread(target=prepara, name=f"anticipo_{nome}", daemon=True).start()
    attesa = 0.0
    lotti = 0
    try:
        while True:
            inizio = time.perf_counter()
            scatola = [pronti.get()]
            attesa += time.perf_counter() - inizio
            if scatola[0] is _Fine:
                break
            if isinstance(scatola[0], BaseException):
                raise scatola.pop()
            posto.release()
            lotti += 1
            if lotti % OGNI == 0:
                scrivi(
                    f"{nome}: {lotti} lotti, lettura media {lettura['secondi'] / lotti:.2f} s, "
                    f"attesa media {attesa / lotti:.2f} s"
                )
            # Ceduto senza restare nel frame: run_epoch lo sostituisce con la copia sul device.
            yield scatola.pop()
    finally:
        fermo.set()
        posto.release()
        if lotti:
            scrivi(
                f"{nome} finita: {lotti} lotti, lettura media {lettura['secondi'] / lotti:.2f} s, "
                f"attesa media {attesa / lotti:.2f} s"
            )


class LoaderAnticipato:
    """Il loader vero, ma iterato con `anticipa`."""

    def __init__(self, vero: Any, nome: str) -> None:
        self._vero = vero
        self._nome = nome

    def __iter__(self) -> Iterator[Any]:
        return anticipa(self._vero, self._nome)

    def __len__(self) -> int:
        return len(self._vero)

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._vero, nome)


def attiva() -> None:
    precedente = addestramento.run_epoch

    def run_epoch(*posizionali: Any, **nominali: Any) -> Any:
        legati = _FIRMA.bind(*posizionali, **nominali)
        legati.apply_defaults()
        argomenti = dict(legati.arguments)
        dispositivo = argomenti["device"]
        if (
            dispositivo is not None
            and dispositivo.type in DISPOSITIVI
            and argomenti["loader"] is not None
        ):
            fase = "addestramento" if argomenti["optimizer"] is not None else "validazione"
            argomenti["loader"] = LoaderAnticipato(argomenti["loader"], fase)
        return precedente(**argomenti)

    addestramento.run_epoch = run_epoch
    scrivi("lettura anticipata dei lotti attiva (un lotto, solo CPU)")
