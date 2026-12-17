"""Cede dinamicamente la banda al browser senza mai fermare i download Python.

Ogni mezzo secondo misura il traffico ricevuto dalla macchina, quello dei download Python
(dichiarato dai loro battiti) e il ritardo verso il primo router del provider. La differenza fra
i due traffici e' il traffico prioritario: Chrome e ogni altro programma che non passa dall'hook.
I contatori di I/O per processo di Windows non contano in modo affidabile le letture dai socket,
quindi il browser non si misura direttamente.

Mentre il traffico prioritario e' presente calcola un budget complessivo per i download con una
regola AIMD alla LEDBAT: se la coda cresce il budget scende (x0,7), se la coda e' vuota risale a
piccoli passi; quando il traffico prioritario tace da qualche secondo il limite sparisce. Il
budget non scende mai sotto un minimo, cosi' i download non si fermano.

Il budget, diviso fra i processi in base alla velocita' di ciascuno, finisce in un file di stato
letto dall'hook `scripts/avvio_rete/dwf_ritmo_rete.py`, attivo nei processi lanciati con
PYTHONPATH=scripts/avvio_rete e DWF_PRECEDENZA_RETE=<file di stato>
(vedi `scripts/avvia_precedenza_rete.ps1`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import socket
import sys
import time
from collections import deque
from ctypes import wintypes
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts" / "avvio_rete"))

from dwf_ritmo_rete import scrivi_json_atomico  # noqa: E402

KB = 1024
STATO_PREDEFINITO = RADICE / "ztemp" / "rete" / "stato.json"
LOG_PREDEFINITO = RADICE / "ztemp" / "log" / "precedenza_rete.log"
LOG_BYTE_MASSIMI = 5 * 1024 * 1024
LOG_COPIE = 2
BATTITO_VIVO_S = 3.0
BATTITO_ORFANO_S = 60.0


@dataclass
class Parametri:
    soglia_attivo: float = 40 * KB
    # Intestazioni TCP/IP e TLS: il traffico di linea supera di qualche percento quello letto.
    fattore_intestazioni: float = 1.05
    quota_rumore: float = 0.05
    # I battiti arrivano fino a mezzo secondo in ritardo: si leviga su circa due secondi.
    levigatura: float = 0.25
    riposo_s: float = 5.0
    obiettivo_ms: float = 50.0
    minimo_totale: float = 64 * KB
    minimo_processo: float = 8 * KB
    fattore_calo: float = 0.7
    pausa_calo_s: float = 1.0
    passo_minimo: float = 16 * KB
    passo_frazione: float = 0.02
    finestra_base_s: float = 300.0
    capacita_iniziale: float = 1024 * KB
    decadimento_capacita: float = 0.9995


@dataclass
class Controllore:
    """Decide il budget totale dei download; non fa I/O, quindi si prova con valori finti."""

    parametri: Parametri = field(default_factory=Parametri)
    budget: float | None = None
    capacita: float = 0.0
    prioritario: float = 0.0
    ultimo_attivo: float = float("-inf")
    ultimo_calo: float = float("-inf")
    perdite: int = 0
    _campioni_rtt: deque = field(default_factory=deque)
    _ultimo_rtt: float | None = None

    def __post_init__(self) -> None:
        self.capacita = max(self.capacita, self.parametri.capacita_iniziale)

    def ritardo_coda(self, adesso: float, rtt_ms: float | None) -> float | None:
        """Ritardo di coda stimato in ms (rtt filtrato meno minimo recente); None se ignoto."""
        if rtt_ms is None:
            self.perdite += 1
            return float("inf") if self.perdite >= 2 else None
        self.perdite = 0
        finestra = self._campioni_rtt
        finestra.append((adesso, rtt_ms))
        while finestra and adesso - finestra[0][0] > self.parametri.finestra_base_s:
            finestra.popleft()
        base = min(valore for _, valore in finestra)
        # Il minimo di due campioni consecutivi scarta i picchi isolati.
        filtrato = rtt_ms if self._ultimo_rtt is None else min(rtt_ms, self._ultimo_rtt)
        self._ultimo_rtt = rtt_ms
        return filtrato - base

    def stima_prioritario(self, totale: float, download: float) -> bool:
        """Aggiorna la stima del traffico non Python; True se e' abbastanza da contare."""
        regole = self.parametri
        # Differenza con segno: i battiti sfasati danno errori in entrambi i versi e la media li
        # annulla; tagliare a zero prima di levigare darebbe una stima sempre positiva.
        grezzo = totale - regole.fattore_intestazioni * download
        self.prioritario += regole.levigatura * (grezzo - self.prioritario)
        return self.prioritario >= max(regole.soglia_attivo, regole.quota_rumore * download)

    def passo(self, adesso: float, totale: float, download: float,
              rtt_ms: float | None) -> float | None:
        """Aggiorna e restituisce il budget in byte/s per i download (None = nessun limite)."""
        regole = self.parametri
        self.capacita = max(self.capacita * regole.decadimento_capacita, totale)
        ritardo = self.ritardo_coda(adesso, rtt_ms)
        if self.stima_prioritario(totale, download):
            self.ultimo_attivo = adesso
        if adesso - self.ultimo_attivo > regole.riposo_s:
            self.budget = None
            return None
        if self.budget is None:
            # Appena arriva traffico prioritario cede subito meta' di quanto i download usano.
            self.budget = max(regole.minimo_totale, download * 0.5)
            self.ultimo_calo = adesso
        elif ritardo is not None and ritardo > regole.obiettivo_ms:
            if adesso - self.ultimo_calo >= regole.pausa_calo_s:
                self.budget *= regole.fattore_calo
                self.ultimo_calo = adesso
        elif ritardo is not None and ritardo <= regole.obiettivo_ms / 2:
            self.budget += max(regole.passo_minimo, self.capacita * regole.passo_frazione)
        self.budget = min(max(self.budget, regole.minimo_totale), self.capacita)
        return self.budget


def ripartisci(totale: float, velocita: dict[int, float], minimo: float) -> dict[int, float]:
    """Divide `totale` fra i processi: chi usa poco riceve poco di piu', il resto va agli altri.

    La domanda di ciascuno e' la sua velocita' attuale aumentata del 30%, cosi' un processo
    frenato puo' sempre crescere; l'avanzo finale si divide in parti uguali e la somma resta
    `totale`. Nessuno scende sotto `minimo`.
    """
    if not velocita:
        return {}
    domande = {pid: max(valore * 1.3, minimo) for pid, valore in velocita.items()}
    quote: dict[int, float] = {}
    residuo = totale
    in_attesa = sorted(domande, key=domande.get)
    while in_attesa:
        parte = residuo / len(in_attesa)
        pid = in_attesa[0]
        if domande[pid] > parte:
            for altro in in_attesa:
                quote[altro] = parte
            residuo = 0.0
            break
        quote[pid] = domande[pid]
        residuo -= domande[pid]
        in_attesa.pop(0)
    if residuo > 0:
        for pid in quote:
            quote[pid] += residuo / len(quote)
    return {pid: max(quota, minimo) for pid, quota in quote.items()}


@dataclass(frozen=True)
class Battito:
    velocita: float
    byte_totali: int


def leggi_battiti(cartella: Path, adesso_muro: float) -> dict[int, Battito]:
    """Battiti dei processi vivi; elimina quelli abbandonati da tempo."""
    battiti: dict[int, Battito] = {}
    for percorso in cartella.glob("battito_*.json"):
        try:
            contenuto = json.loads(percorso.read_text(encoding="utf-8"))
            eta = adesso_muro - float(contenuto["istante"])
            pid = int(contenuto["pid"])
            battito = Battito(max(float(contenuto["byte_al_secondo"]), 0.0),
                              int(contenuto.get("byte_totali", 0)))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if eta <= BATTITO_VIVO_S:
            battiti[pid] = battito
        elif eta > BATTITO_ORFANO_S:
            percorso.unlink(missing_ok=True)
    return battiti


class ContaDownload:
    """Byte ricevuti dai download fra due letture, dai contatori cumulativi dei battiti."""

    def __init__(self) -> None:
        self._precedenti: dict[int, int] = {}

    def nuovi_byte(self, battiti: dict[int, Battito]) -> int:
        nuovi = 0
        for pid, battito in battiti.items():
            precedente = self._precedenti.get(pid)
            if precedente is not None and battito.byte_totali >= precedente:
                nuovi += battito.byte_totali - precedente
            self._precedenti[pid] = battito.byte_totali
        for pid in set(self._precedenti) - set(battiti):
            del self._precedenti[pid]
        return nuovi


def contenuto_stato(budget: float | None, velocita: dict[int, float], parametri: Parametri,
                    adesso_muro: float) -> dict:
    if budget is None:
        return {"istante": adesso_muro, "totale": None, "quote": {}, "predefinita": None}
    quote = ripartisci(budget, velocita, parametri.minimo_processo)
    return {"istante": adesso_muro, "totale": budget,
            "quote": {str(pid): quota for pid, quota in quote.items()},
            "predefinita": parametri.minimo_processo}


class _OpzioniIp(ctypes.Structure):
    _fields_ = [("Ttl", ctypes.c_ubyte), ("Tos", ctypes.c_ubyte), ("Flags", ctypes.c_ubyte),
                ("OptionsSize", ctypes.c_ubyte), ("OptionsData", ctypes.c_void_p)]


class _RispostaEco(ctypes.Structure):
    _fields_ = [("Address", wintypes.ULONG), ("Status", wintypes.ULONG),
                ("RoundTripTime", wintypes.ULONG), ("DataSize", wintypes.USHORT),
                ("Reserved", wintypes.USHORT), ("Data", ctypes.c_void_p), ("Options", _OpzioniIp)]


ESITO_OK = 0
ESITO_TTL_SCADUTO = 11013


class Eco:
    """Ping ICMP tramite IcmpSendEcho di iphlpapi: nessun processo esterno, nessun parsing."""

    def __init__(self) -> None:
        self._iphlpapi = ctypes.WinDLL("iphlpapi")
        self._iphlpapi.IcmpCreateFile.restype = wintypes.HANDLE
        self._iphlpapi.IcmpSendEcho.argtypes = [
            wintypes.HANDLE, wintypes.ULONG, ctypes.c_void_p, wintypes.WORD, ctypes.c_void_p,
            ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD]
        self._iphlpapi.IcmpSendEcho.restype = wintypes.DWORD
        self._maniglia = self._iphlpapi.IcmpCreateFile()
        self._dati = ctypes.create_string_buffer(b"dwf" * 8)
        self._risposta = ctypes.create_string_buffer(ctypes.sizeof(_RispostaEco) + 64 + 64)

    def invia(self, indirizzo: str, timeout_ms: int = 1000,
              ttl: int = 64) -> tuple[int, str, float] | None:
        """(esito, indirizzo che ha risposto, rtt in ms) oppure None se nessuna risposta."""
        destinazione = int.from_bytes(socket.inet_aton(indirizzo), "little")
        opzioni = _OpzioniIp(Ttl=ttl)
        ctypes.memset(self._risposta, 0, len(self._risposta))
        self._iphlpapi.IcmpSendEcho(
            self._maniglia, destinazione, self._dati, len(self._dati) - 1, ctypes.byref(opzioni),
            self._risposta, len(self._risposta), timeout_ms)
        risposta = _RispostaEco.from_buffer(self._risposta)
        if risposta.Address == 0:
            return None
        mittente = socket.inet_ntoa(int(risposta.Address).to_bytes(4, "little"))
        return int(risposta.Status), mittente, float(risposta.RoundTripTime)

    def rtt(self, indirizzo: str, timeout_ms: int = 1000) -> float | None:
        esito = self.invia(indirizzo, timeout_ms)
        if esito is None or esito[0] != ESITO_OK:
            return None
        return esito[2]

    def router_provider(self, verso: str = "1.1.1.1") -> str | None:
        """Primo router oltre quello di casa che risponde ai ping: li' si forma la coda.

        Se nessuno risponde ripiega sul router di casa (ttl 1). Con la linea satura le risposte
        arrivano tardi o si perdono: piu' giri e attesa lunga.
        """
        for _ in range(5):
            for ttl in (2, 3, 1):
                esito = self.invia(verso, 3000, ttl)
                if esito is None or esito[0] != ESITO_TTL_SCADUTO:
                    continue
                if self.rtt(esito[1], 3000) is not None:
                    return esito[1]
        return None


def istanza_unica(nome: str) -> object | None:
    """Mutex di sistema: None se un altro controllore e' gia' in esecuzione."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    maniglia = kernel32.CreateMutexW(None, False, nome)
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return None
    return maniglia


def configura_log(
    percorso: Path, byte_massimi: int = LOG_BYTE_MASSIMI, copie: int = LOG_COPIE
) -> logging.Logger:
    """Configura il log con rotazione per evitare crescita illimitata su disco."""
    percorso.parent.mkdir(parents=True, exist_ok=True)
    registro = logging.getLogger("precedenza_rete")
    for gestore in list(registro.handlers):
        registro.removeHandler(gestore)
        gestore.close()
    gestore = RotatingFileHandler(
        percorso, maxBytes=byte_massimi, backupCount=copie, encoding="utf-8"
    )
    gestore.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    registro.setLevel(logging.INFO)
    registro.propagate = False
    registro.addHandler(gestore)
    return registro


def principale(argomenti: list[str] | None = None) -> int:
    lettore = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lettore.add_argument("--stato", type=Path, default=STATO_PREDEFINITO)
    lettore.add_argument("--log", type=Path, default=LOG_PREDEFINITO)
    lettore.add_argument("--intervallo", type=float, default=0.5)
    lettore.add_argument("--bersaglio",
                         help="indirizzo IPv4 da pingare (predefinito: router del provider)")
    lettore.add_argument("--obiettivo-ms", type=float, default=Parametri.obiettivo_ms)
    lettore.add_argument("--minimo-kb-s", type=float, default=Parametri.minimo_totale / KB)
    opzioni = lettore.parse_args(argomenti)
    if opzioni.intervallo <= 0 or opzioni.obiettivo_ms <= 0 or opzioni.minimo_kb_s <= 0:
        lettore.error("intervallo, obiettivo e minimo devono essere positivi")

    opzioni.stato.parent.mkdir(parents=True, exist_ok=True)
    registro = configura_log(opzioni.log)
    mutex = istanza_unica("Local\\dwf_precedenza_rete")
    if mutex is None:
        registro.info("altro controllore gia' attivo: esco")
        return 1

    eco = Eco()
    bersaglio = opzioni.bersaglio or eco.router_provider()
    parametri = Parametri(obiettivo_ms=opzioni.obiettivo_ms, minimo_totale=opzioni.minimo_kb_s * KB)
    controllore = Controllore(parametri)
    conta = ContaDownload()
    registro.info("avvio: bersaglio ping %s, stato %s", bersaglio, opzioni.stato)

    precedente = time.monotonic()
    ricevuti = psutil.net_io_counters().bytes_recv
    conta.nuovi_byte(leggi_battiti(opzioni.stato.parent, time.time()))
    ultimo_rapporto = float("-inf")
    try:
        while True:
            rtt = eco.rtt(bersaglio, 1000) if bersaglio else None
            attesa = opzioni.intervallo - (time.monotonic() - precedente)
            if attesa > 0:
                time.sleep(attesa)
            adesso = time.monotonic()
            durata = max(adesso - precedente, 1e-3)
            precedente = adesso
            ora_ricevuti = psutil.net_io_counters().bytes_recv
            totale = (ora_ricevuti - ricevuti) / durata
            ricevuti = ora_ricevuti
            adesso_muro = time.time()
            battiti = leggi_battiti(opzioni.stato.parent, adesso_muro)
            download = conta.nuovi_byte(battiti) / durata
            budget = controllore.passo(adesso, totale, download, rtt)
            velocita = {pid: battito.velocita for pid, battito in battiti.items()}
            scrivi_json_atomico(opzioni.stato,
                                contenuto_stato(budget, velocita, parametri, adesso_muro))
            if adesso - ultimo_rapporto >= 5.0:
                ultimo_rapporto = adesso
                registro.info(
                    "linea %.0f KB/s, download %.0f KB/s (%d proc), altri %.0f KB/s, "
                    "rtt %s ms, budget %s",
                    totale / KB, download / KB, len(battiti), max(controllore.prioritario, 0) / KB,
                    "-" if rtt is None else f"{rtt:.0f}",
                    "libero" if budget is None else f"{budget / KB:.0f} KB/s")
    except KeyboardInterrupt:
        pass
    finally:
        # Senza controllore nessun limite: lo stato scade da solo, ma lo liberiamo subito.
        scrivi_json_atomico(opzioni.stato, contenuto_stato(None, {}, parametri, time.time()))
        registro.info("arresto")
    return 0


if __name__ == "__main__":
    raise SystemExit(principale())
