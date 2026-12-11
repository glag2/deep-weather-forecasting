"""Rallenta le letture di rete del processo secondo la quota decisa da `precedenza_rete.py`.

Si installa all'avvio (vedi `sitecustomize.py` accanto) solo se la variabile d'ambiente
DWF_PRECEDENZA_RETE indica il file di stato del controllore. Leggere piu' piano riempie il
buffer del socket, la finestra TCP si chiude e il server rallenta: la banda resta libera per il
browser senza che il download si fermi mai. Se il controllore tace, nessun limite.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import ssl
import threading
import time
import weakref
from pathlib import Path

VARIABILE = "DWF_PRECEDENZA_RETE"
STATO_SCADUTO_S = 5.0
RILETTURA_S = 0.5
BATTITO_S = 0.5
# Credito massimo accumulabile: evita raffiche dopo una pausa del download.
RAFFICA_S = 0.25


def file_battito(stato: Path, pid: int) -> Path:
    """Percorso del battito con cui il processo `pid` segnala al controllore la sua velocita'."""
    return stato.parent / f"battito_{pid}.json"


def scrivi_json_atomico(
    percorso: Path, contenuto: dict, tentativi: int = 20, dormi=time.sleep
) -> bool:
    """Scrive `contenuto` in `percorso` senza che un lettore veda mai un file a meta'.

    Su Windows la sostituzione fallisce con accesso negato mentre un altro processo ha il file
    aperto in lettura: si riprova per poco, poi si rinuncia (vero se scritto). Lo stato si
    riscrive al giro dopo, quindi saltarne uno non ferma ne' il controllore ne' il download.
    """
    provvisorio = percorso.with_name(f"{percorso.name}.{os.getpid()}.tmp")
    try:
        provvisorio.write_text(json.dumps(contenuto), encoding="utf-8")
        for _ in range(tentativi):
            try:
                os.replace(provvisorio, percorso)
                return True
            except PermissionError:
                dormi(0.01)
    except OSError:
        pass
    with contextlib.suppress(OSError):
        provvisorio.unlink()
    return False


def quota_da_stato(contenuto: dict, pid: int, adesso: float) -> float | None:
    """Byte al secondo concessi a `pid`; None se non c'e' limite o lo stato e' scaduto."""
    istante = contenuto.get("istante")
    if not isinstance(istante, (int, float)) or adesso - istante > STATO_SCADUTO_S:
        return None
    if contenuto.get("totale") is None:
        return None
    quote = contenuto.get("quote") or {}
    quota = quote.get(str(pid), contenuto.get("predefinita"))
    if not isinstance(quota, (int, float)) or quota <= 0:
        return None
    return float(quota)


class Ritmo:
    """Token bucket per processo con quota letta periodicamente dal file di stato."""

    def __init__(self, stato: Path, pid: int | None = None, orologio=time.monotonic,
                 orologio_muro=time.time, dormi=time.sleep) -> None:
        self._stato = stato
        self._pid = os.getpid() if pid is None else pid
        self._orologio = orologio
        self._orologio_muro = orologio_muro
        self._dormi = dormi
        self._lucchetto = threading.Lock()
        self._quota: float | None = None
        self._prossimo = orologio()
        self._ultima_lettura = float("-inf")
        self._ultimo_battito = orologio()
        self._byte_finestra = 0
        self._byte_totali = 0

    @property
    def quota(self) -> float | None:
        return self._quota

    def _aggiorna_quota(self, adesso: float) -> None:
        self._ultima_lettura = adesso
        try:
            contenuto = json.loads(self._stato.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._quota = None
            return
        self._quota = quota_da_stato(contenuto, self._pid, self._orologio_muro()) \
            if isinstance(contenuto, dict) else None

    def _batti(self, adesso: float) -> None:
        durata = adesso - self._ultimo_battito
        velocita = self._byte_finestra / durata if durata > 0 else 0.0
        self._ultimo_battito = adesso
        self._byte_finestra = 0
        with contextlib.suppress(OSError):
            scrivi_json_atomico(file_battito(self._stato, self._pid), {
                "pid": self._pid, "istante": self._orologio_muro(), "byte_al_secondo": velocita,
                "byte_totali": self._byte_totali})

    def consuma(self, byte: int) -> None:
        """Registra `byte` ricevuti e attende quanto serve per restare nella quota."""
        if byte <= 0:
            return
        with self._lucchetto:
            adesso = self._orologio()
            self._byte_finestra += byte
            self._byte_totali += byte
            if adesso - self._ultima_lettura >= RILETTURA_S:
                self._aggiorna_quota(adesso)
            if adesso - self._ultimo_battito >= BATTITO_S:
                self._batti(adesso)
            if self._quota is None:
                self._prossimo = adesso
                return
            partenza = max(self._prossimo, adesso - RAFFICA_S)
            self._prossimo = partenza + byte / self._quota
            attesa = self._prossimo - adesso
        if attesa > 0:
            self._dormi(attesa)


_controllati: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_dentro = threading.local()


def _da_controllare(sock: socket.socket) -> bool:
    """Solo TCP bloccante verso host non locali: niente loopback ne' socket asincroni."""
    if sock.gettimeout() == 0.0:
        return False
    try:
        return _controllati[sock]
    except (KeyError, TypeError):
        pass
    esito = False
    try:
        if sock.family in (socket.AF_INET, socket.AF_INET6) and sock.type == socket.SOCK_STREAM:
            host = sock.getpeername()[0]
            esito = not (host.startswith("127.") or host in ("::1", "localhost"))
    except OSError:
        esito = False
    with contextlib.suppress(TypeError):
        _controllati[sock] = esito
    return esito


def _avvolgi(originale, ritmo: Ritmo, misura):
    def avvolto(self, *argomenti, **opzioni):
        if getattr(_dentro, "attivo", False):
            return originale(self, *argomenti, **opzioni)
        _dentro.attivo = True
        try:
            risultato = originale(self, *argomenti, **opzioni)
        finally:
            _dentro.attivo = False
        if _da_controllare(self):
            ritmo.consuma(misura(risultato))
        return risultato

    avvolto.__wrapped__ = originale
    return avvolto


def installa(stato: Path) -> Ritmo:
    """Avvolge recv/recv_into dei socket TCP e TLS con un unico `Ritmo` per il processo."""
    ritmo = Ritmo(stato)
    for classe in (socket.socket, ssl.SSLSocket):
        classe.recv = _avvolgi(classe.recv, ritmo, len)
        classe.recv_into = _avvolgi(classe.recv_into, ritmo, int)
    return ritmo


def installa_da_ambiente() -> Ritmo | None:
    valore = os.environ.get(VARIABILE, "").strip()
    if not valore:
        return None
    return installa(Path(valore))
