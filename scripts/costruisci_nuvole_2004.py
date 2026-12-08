"""Costruisce `msg_clm_griglia_2004.zarr`: lo store storico delle nuvole piu' gli slot 2004-2008.

`msg_clm_griglia.zarr` (frazioni delle classi CLM per cella sull'asse ERA5) ha nuvole solo dal 2009
e non si scrive mai: lo leggono addestramenti e valutazioni. Lo script lo copia file per file in
`<destinazione>.part` (SHA-256 di ogni file, ricontrollato sulla copia), riempie gli slot da `--da`
ad `--a` con i prodotti di `scarica_nuvole_2004.py` convertiti con il codice storico
(`ConvertitoreStorico`: la mappa pixel-cella storica o, per un prodotto di un'altra geometria come
un'altra longitudine sub-satellite, una mappa propria), un chunk di slot alla volta con `osservato`
scritto per ultimo; poi verifica che tutto il resto sia identico allo storico e rinomina la copia.

Prima di ogni passo pesante aspetta che la memoria impegnata scenda sotto `--soglia-memoria`, gira
a priorita' bassa ed e' ripartibile (manifest JSONL per slot e per blocco). Puo' seguire uno
scaricamento in corso: un blocco si converte quando tutti i suoi slot sono risolti.

Uso (dalla radice del progetto; con `OPENBLAS_NUM_THREADS=1`, altrimenti il solo `import numpy`
impegna ~0,7 GB su questa macchina):
    python scripts/costruisci_nuvole_2004.py
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from aggiorna_nuvole_meteosat import (
    ARCHIVIO_RIFERIMENTO,
    INDICE_STORICO,
    STORE_STORICO,
    istante_slot,
)
from download_meteosat_cloud_masks_direct import target_key
from scarica_nuvole_2004 import (
    CARTELLA_ARCHIVI,
    FINE,
    INIZIO,
    MANIFEST,
    adesso_utc,
    aggiungi_riga,
    file_blocco,
    leggi_manifest,
    priorita_bassa,
    processo_vivo,
    risolto,
    zip_presente,
)

from dwf.data.nuvole_operative import ConvertitoreStorico, costruttore_storico
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINAZIONE = PROJECT_ROOT / "datasets" / "msg_clm_griglia_2004.zarr"
SOGLIA_MEMORIA = 92.0
PAUSA_MEMORIA_S = 60
PAUSA_SCARICAMENTO_S = 120
AVVISO_ATTESA_S = 1800
CAMPIONI_VERIFICA = 64
RITORNI_VERIFICA = 8
VARIABILI_SLOT = ("frazioni", "eta_minuti", "osservato")


# --------------------------------------------------------------------------- #
# Memoria, file, righe JSONL
# --------------------------------------------------------------------------- #


class _InformazioniPrestazioni(ctypes.Structure):
    """PERFORMANCE_INFORMATION di psapi `GetPerformanceInfo` (dimensioni in pagine)."""

    _fields_ = (
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    )


def memoria_impegnata() -> float:
    """Memoria impegnata in percentuale del limite: oltre il limite l'addestramento cade (1455)."""
    if os.name == "nt":
        informazioni = _InformazioniPrestazioni()
        informazioni.cb = ctypes.sizeof(informazioni)
        psapi = ctypes.WinDLL("psapi")
        if psapi.GetPerformanceInfo(ctypes.byref(informazioni), informazioni.cb):
            return 100.0 * informazioni.CommitTotal / max(informazioni.CommitLimit, 1)
    import psutil

    return float(psutil.virtual_memory().percent)


def aspetta_memoria(soglia: float, passo: str) -> None:
    """Aspetta finche' la memoria impegnata supera la soglia."""
    inizio = None
    while (impegnata := memoria_impegnata()) > soglia:
        if inizio is None:
            inizio = time.monotonic()
            print(
                f"  [{adesso_utc()}] {passo}: memoria impegnata {impegnata:.1f}% oltre "
                f"{soglia:g}%, attendo", flush=True,
            )
        time.sleep(PAUSA_MEMORIA_S)
    if inizio is not None:
        print(
            f"  [{adesso_utc()}] {passo}: riparto dopo {(time.monotonic() - inizio) / 60:.0f} min "
            f"(memoria {impegnata:.1f}%)", flush=True,
        )


def impronta_memoria() -> str:
    """Memoria del processo: insieme di lavoro e impegno privato, attuali e di picco."""
    import psutil

    info = psutil.Process().memory_info()
    privata = getattr(info, "private", info.vms)
    return (
        f"memoria del processo: lavoro {info.rss / 2**20:.0f} MB "
        f"(picco {getattr(info, 'peak_wset', info.rss) / 2**20:.0f}), impegnata "
        f"{privata / 2**20:.0f} MB (picco {getattr(info, 'peak_pagefile', privata) / 2**20:.0f})"
    )


def con_ripetizioni[T](azione: Callable[[], T], descrizione: str) -> T:
    """Su Windows un lettore esterno (antivirus, indicizzatore) blocca a volte un file un attimo."""
    for attesa_s in (1, 5, 15, 60, None):
        try:
            return azione()
        except PermissionError as errore:
            if attesa_s is None:
                raise
            print(f"  {descrizione}: {errore}; riprovo fra {attesa_s} s", flush=True)
            time.sleep(attesa_s)
    raise AssertionError("irraggiungibile")


def sha256_file(percorso: Path) -> str:
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def file_relativi(radice: Path) -> list[str]:
    return sorted(p.relative_to(radice).as_posix() for p in radice.rglob("*") if p.is_file())


def scrivi_json(percorso: Path, contenuto: dict[str, Any]) -> None:
    temporaneo = percorso.with_name(percorso.name + ".part")
    temporaneo.write_text(json.dumps(contenuto, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    con_ripetizioni(lambda: temporaneo.replace(percorso), percorso.name)


def leggi_righe(percorso: Path) -> list[dict[str, Any]]:
    """Le righe JSONL leggibili (una scrittura interrotta lascia al piu' l'ultima a meta')."""
    if not percorso.exists():
        return []
    righe = []
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        try:
            righe.append(json.loads(riga))
        except json.JSONDecodeError:
            continue
    return righe


# --------------------------------------------------------------------------- #
# Copia dello storico
# --------------------------------------------------------------------------- #


def copia_store(
    sorgente: Path, parziale: Path, percorso_copia: Path, soglia: float
) -> dict[str, Any]:
    """Copia lo store file per file con lo SHA-256 della sorgente e ricontrolla la copia.

    Ripartibile: un file gia' copiato e integro non si riscrive. Restituisce il registro della
    copia (`file`: percorso relativo -> byte e SHA-256 nella sorgente).
    """
    if percorso_copia.exists() and parziale.exists():
        registro = json.loads(percorso_copia.read_text(encoding="utf-8"))
        if registro.get("verificata"):
            print(f"copia gia' fatta e verificata ({len(registro['file'])} file)", flush=True)
            return registro
    elenco = file_relativi(sorgente)
    file: dict[str, dict[str, Any]] = {}
    avvio = time.monotonic()
    for numero, relativo in enumerate(elenco):
        if numero % 100 == 0:
            aspetta_memoria(soglia, "copia")
        dati = (sorgente / relativo).read_bytes()
        impronta = hashlib.sha256(dati).hexdigest()
        bersaglio = parziale / relativo
        integro = (
            bersaglio.is_file()
            and bersaglio.stat().st_size == len(dati)
            and sha256_file(bersaglio) == impronta
        )
        if not integro:
            bersaglio.parent.mkdir(parents=True, exist_ok=True)
            con_ripetizioni(lambda b=bersaglio, d=dati: b.write_bytes(d), relativo)
        file[relativo] = {"byte": len(dati), "sha256": impronta}
    totale = sum(voce["byte"] for voce in file.values())
    print(
        f"copiati {len(file)} file ({totale / 1e9:.2f} GB) in {time.monotonic() - avvio:.0f} s; "
        "ricontrollo la copia", flush=True,
    )
    diversi = [rel for rel, voce in file.items() if sha256_file(parziale / rel) != voce["sha256"]]
    estranei = sorted(set(file_relativi(parziale)) - set(file))
    if diversi or estranei:
        raise SystemExit(
            f"Copia non identica: {len(diversi)} file diversi {diversi[:5]}, "
            f"{len(estranei)} file estranei {estranei[:5]}"
        )
    registro = {
        "sorgente": str(sorgente), "copiato_utc": adesso_utc(), "byte": totale,
        "verificata": True, "file": file,
    }
    scrivi_json(percorso_copia, registro)
    print(f"copia verificata: {len(file)} file identici alla sorgente", flush=True)
    return registro


# --------------------------------------------------------------------------- #
# Asse, chunk e prodotti
# --------------------------------------------------------------------------- #


def asse(store: Path) -> np.ndarray:
    """`valid_time` dello store, controllato a 6 ore senza buchi."""
    import xarray as xr

    with xr.open_zarr(store, consolidated=True, chunks=None) as dati:
        tempi = np.asarray(dati["valid_time"].values).astype("datetime64[ns]")
    if tempi.size < 2 or (np.diff(tempi) != np.timedelta64(6, "h")).any():
        raise SystemExit(f"{store}: asse non a 6 ore o con buchi")
    return tempi


def intervallo(tempi: np.ndarray, da: datetime, a: datetime) -> tuple[int, int]:
    """Primo e ultimo slot dell'asse fra `da` e `a` compresi."""
    dentro = np.flatnonzero(
        (tempi >= np.datetime64(da, "ns")) & (tempi <= np.datetime64(a, "ns"))
    )
    if not dentro.size:
        raise SystemExit(f"Nessuno slot dell'asse fra {da} e {a}")
    return int(dentro[0]), int(dentro[-1])


def istante(tempi: np.ndarray, slot: int) -> datetime:
    return tempi[slot].astype("datetime64[s]").item()


def chunk_toccati(store: Path, nome: str, primo: int, ultimo: int) -> set[str]:
    """I file dei chunk di `nome` che contengono gli slot da `primo` a `ultimo`."""
    meta = json.loads((store / nome / ".zarray").read_text(encoding="utf-8"))
    separatore = meta.get("dimension_separator") or "."
    coda = "".join(separatore + "0" for _ in meta["chunks"][1:])
    lunghezza = int(meta["chunks"][0])
    return {
        f"{nome}/{indice}{coda}" for indice in range(primo // lunghezza, ultimo // lunghezza + 1)
    }


def apri(store: Path, nome: str, modo: str):
    import zarr

    return zarr.open_array(store=str(store), path=nome, mode=modo, zarr_format=2)


def scaricamento_vivo(manifest: Path) -> bool:
    try:
        pid = int(file_blocco(manifest).read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return False
    return processo_vivo(pid)


class AttesaScaricamento:
    """Quando nessun blocco e' pronto: finche' lo scaricamento e' vivo si aspetta; fermo senza
    riga `fine` e senza progressi da piu' di `--attesa-scaricamento-min` minuti e' un errore."""

    def __init__(self, argomenti: argparse.Namespace) -> None:
        self._argomenti = argomenti
        self._assente_da: float | None = None
        self._avvisato = -float("inf")

    def progresso(self) -> None:
        self._assente_da = None

    def aspetta(self, primo: str) -> None:
        manifest = self._argomenti.scaricati
        if scaricamento_vivo(manifest):
            self._assente_da = None
        elif self._assente_da is None:
            self._assente_da = time.monotonic()
        elif time.monotonic() - self._assente_da > self._argomenti.attesa_scaricamento_min * 60:
            raise SystemExit(
                f"Scaricamento fermo senza riga `fine` in {manifest}: rilanciare "
                "scarica_nuvole_2004.py e poi questo script, che riprende da dove era"
            )
        if time.monotonic() - self._avvisato > AVVISO_ATTESA_S:
            print(f"  [{adesso_utc()}] attendo lo scaricamento da {primo}", flush=True)
            self._avvisato = time.monotonic()
        time.sleep(PAUSA_SCARICAMENTO_S)


def relativo(percorso: Path) -> str:
    try:
        return percorso.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(percorso)


def converti_slot(
    voce: dict[str, Any] | None, riga: dict[str, Any], convertitore: ConvertitoreStorico
) -> tuple[dict[str, Any], np.ndarray | None, int]:
    """Riga del manifest, frazioni `(classe, lat, lon)` ed eta' in minuti di uno slot da riempire.

    Le frazioni sono None (slot non osservato) senza prodotto nella finestra storica, con lo
    scaricamento fallito, con lo zip diverso da quello registrato o se la conversione fallisce.
    """
    if voce is None or voce.get("status") not in ("downloaded", "unavailable"):
        errore = (voce or {}).get("error", "nessun record di scaricamento")
        return {**riga, "stato": "scaricamento_fallito", "errore": errore}, None, 0
    if voce["status"] == "unavailable":
        return {**riga, "stato": "senza_prodotto"}, None, 0
    prodotto = str(voce.get("product_id", ""))
    riga = {
        **riga,
        **{chiave: voce.get(chiave) for chiave in (
            "product_id", "source_utc", "source_offset_minutes", "source_kind", "sha256",
        )},
        "satellite": prodotto.split("-")[0],
    }
    archivio = Path(str(voce.get("path", "")))
    if not zip_presente(voce) or sha256_file(archivio) != voce.get("sha256"):
        return {**riga, "stato": "zip_alterato"}, None, 0
    try:
        frazioni, geometria = convertitore.frazioni(archivio)
    except Exception as errore:  # un prodotto illeggibile lascia lo slot non osservato
        return {**riga, "stato": "conversione_fallita", "errore": str(errore)[:300]}, None, 0
    eta = costruttore_storico().eta_minuti(voce)
    riga = {**riga, "stato": "osservato", "geometria": geometria, "eta_minuti": eta,
            "zip": relativo(archivio)}
    return riga, frazioni, eta


# --------------------------------------------------------------------------- #
# Riempimento
# --------------------------------------------------------------------------- #


def blocchi_fatti(percorso_manifest: Path) -> dict[int, list[int]]:
    """Per ogni blocco gia' scritto, gli slot che avevano uno zip disponibile."""
    return {
        int(voce["blocco"]): voce.get("disponibili", [])
        for voce in leggi_righe(percorso_manifest)
        if "blocco" in voce
    }


def nuovo_convertitore(argomenti: argparse.Namespace) -> ConvertitoreStorico:
    return ConvertitoreStorico(argomenti.riferimento, argomenti.indice, argomenti.cartella_indici)


def riempi(argomenti: argparse.Namespace, parziale: Path, percorso_manifest: Path) -> None:
    """Scrive gli slot da `--da` ad `--a` nella copia, un chunk di slot alla volta.

    Un blocco si scrive quando tutti i suoi slot sono risolti; uno con uno slot fallito aspetta la
    fine dello scaricamento (che ritenta i falliti) mentre i successivi vanno avanti.
    """
    tempi = asse(parziale)
    prima, ultima = intervallo(tempi, argomenti.da, argomenti.a)
    if np.asarray(apri(argomenti.storico, "osservato", "r")[prima : ultima + 1]).any():
        raise SystemExit("Lo storico ha gia' slot osservati nell'intervallo da riempire: fermo")
    array = {nome: apri(parziale, nome, "r+") for nome in VARIABILI_SLOT}
    lunghezza = int(array["frazioni"].chunks[0])
    blocchi = range(prima // lunghezza, ultima // lunghezza + 1)
    fatti = blocchi_fatti(percorso_manifest)
    convertitore = nuovo_convertitore(argomenti)
    print(
        f"riempimento slot {prima}-{ultima} ({istante(tempi, prima)} -> {istante(tempi, ultima)}): "
        f"{len(blocchi)} blocchi da {lunghezza}, {sum(b in fatti for b in blocchi)} gia' scritti",
        flush=True,
    )
    avvio = time.monotonic()
    scritti = osservati = 0
    attesa = AttesaScaricamento(argomenti)
    in_sospeso = list(blocchi)
    while in_sospeso:
        record, finito = leggi_manifest(argomenti.scaricati)
        rinviati = []
        for blocco in in_sospeso:
            inizio, termine = blocco * lunghezza, min((blocco + 1) * lunghezza, tempi.size)
            slot = [s for s in range(inizio, termine) if prima <= s <= ultima]
            chiavi = {s: target_key(istante(tempi, s)) for s in slot}
            voci = {s: record.get(chiavi[s]) for s in slot}
            if finito is None and not all(risolto(voce) for voce in voci.values()):
                rinviati.append(blocco)
                continue
            disponibili = sorted(s for s in slot if zip_presente(voci[s]))
            if fatti.get(blocco) == disponibili:
                continue
            aspetta_memoria(argomenti.soglia_memoria, f"blocco {blocco}")
            frazioni = np.array(array["frazioni"][inizio:termine])
            eta = np.array(array["eta_minuti"][inizio:termine])
            visti = np.array(array["osservato"][inizio:termine])
            righe = []
            for s in slot:
                posizione = s - inizio
                riga, quote, minuti = converti_slot(
                    voci[s], {"target_utc": chiavi[s], "slot": s}, convertitore
                )
                frazioni[posizione] = 0 if quote is None else quote
                eta[posizione] = minuti
                visti[posizione] = quote is not None
                righe.append(riga)
            # `osservato` per ultimo: un blocco interrotto resta non osservato e si rifa'.
            regione = slice(inizio, termine)
            for nome, valori in (
                ("frazioni", frazioni), ("eta_minuti", eta), ("osservato", visti)
            ):
                con_ripetizioni(
                    lambda n=nome, v=valori, r=regione: array[n].__setitem__(r, v),
                    f"{nome} blocco {blocco}",
                )
            for riga in righe:
                aggiungi_riga(percorso_manifest, riga)
            aggiungi_riga(percorso_manifest, {
                "blocco": blocco, "slot": [inizio, termine - 1], "disponibili": disponibili,
                "osservati": [r["slot"] for r in righe if r["stato"] == "osservato"],
                "scritto_utc": adesso_utc(),
            })
            scritti += 1
            osservati += sum(r["stato"] == "osservato" for r in righe)
            if scritti % 25 == 1:
                print(
                    f"  [{adesso_utc()}] blocco {blocco} ({istante(tempi, inizio):%Y-%m-%d}): "
                    f"{scritti} blocchi, {osservati} slot osservati in "
                    f"{(time.monotonic() - avvio) / 60:.0f} min; {impronta_memoria()}",
                    flush=True,
                )
        if rinviati and len(rinviati) == len(in_sospeso):
            attesa.aspetta(target_key(istante(tempi, max(prima, rinviati[0] * lunghezza))))
        else:
            attesa.progresso()
        in_sospeso = rinviati
    print(f"riempimento finito: {scritti} blocchi scritti ora, {osservati} slot osservati",
          flush=True)


# --------------------------------------------------------------------------- #
# Verifica e chiusura
# --------------------------------------------------------------------------- #


def ultime_righe_slot(percorso_manifest: Path) -> dict[int, dict[str, Any]]:
    return {
        int(voce["slot"]): voce
        for voce in leggi_righe(percorso_manifest)
        if "target_utc" in voce and "slot" in voce
    }


def verifica_finale(
    store: Path, argomenti: argparse.Namespace, registro: dict[str, Any], percorso_manifest: Path
) -> dict[str, Any]:
    """Tutto cio' che non e' nell'intervallo riempito deve essere identico allo storico.

    File non toccati: SHA-256 uguale a quello della sorgente al momento della copia. Chunk
    riscritti: valori decodificati uguali fuori dall'intervallo. Dentro: `osservato` ed
    `eta_minuti` coerenti con il manifest e, su un campione, frazioni uguali a una riconversione.
    """
    aspetta_memoria(argomenti.soglia_memoria, "verifica")
    tempi = asse(store)
    prima, ultima = intervallo(tempi, argomenti.da, argomenti.a)
    lunghezza = int(apri(store, "frazioni", "r").chunks[0])
    inizio_blocchi = prima // lunghezza * lunghezza
    fine_blocchi = min((ultima // lunghezza + 1) * lunghezza, tempi.size) - 1
    riscritti = set().union(*(
        chunk_toccati(store, nome, inizio_blocchi, fine_blocchi) for nome in VARIABILI_SLOT
    ))
    esiti: dict[str, Any] = {"asse_uguale": bool(np.array_equal(tempi, asse(argomenti.storico)))}

    presenti = set(file_relativi(store))
    copiati = registro["file"]
    mancanti = sorted(set(copiati) - presenti - riscritti)
    estranei = sorted(presenti - set(copiati) - riscritti)
    diversi = sorted(
        rel for rel in (set(copiati) & presenti) - riscritti
        if sha256_file(store / rel) != copiati[rel]["sha256"]
    )
    esiti.update(
        file_controllati=len((set(copiati) & presenti) - riscritti), file_diversi=diversi[:20],
        file_mancanti=mancanti[:20], file_estranei=estranei[:20],
    )

    aspetta_memoria(argomenti.soglia_memoria, "verifica")
    nuovo = {nome: apri(store, nome, "r") for nome in VARIABILI_SLOT}
    vecchio = {nome: apri(argomenti.storico, nome, "r") for nome in VARIABILI_SLOT}
    fuori = np.ones(tempi.size, dtype=bool)
    fuori[prima : ultima + 1] = False
    visti = np.asarray(nuovo["osservato"][:])
    visti_storico = np.asarray(vecchio["osservato"][:])
    esiti["osservato_fuori_uguale"] = bool(np.array_equal(visti[fuori], visti_storico[fuori]))
    esiti["eta_fuori_uguale"] = bool(np.array_equal(
        np.asarray(nuovo["eta_minuti"][:])[fuori], np.asarray(vecchio["eta_minuti"][:])[fuori]
    ))
    bordo = [s for s in range(inizio_blocchi, fine_blocchi + 1) if fuori[s]]
    esiti["slot_di_bordo_uguali"] = all(
        np.array_equal(nuovo["frazioni"][s], vecchio["frazioni"][s]) for s in bordo
    )
    generatore = np.random.default_rng(argomenti.seme)
    candidati = np.flatnonzero(fuori & (visti_storico > 0))
    campione = generatore.choice(
        candidati, size=min(CAMPIONI_VERIFICA, candidati.size), replace=False
    )
    esiti["campione_storico"] = int(campione.size)
    esiti["campione_storico_uguale"] = all(
        hashlib.sha256(np.ascontiguousarray(nuovo["frazioni"][int(s)])).hexdigest()
        == hashlib.sha256(np.ascontiguousarray(vecchio["frazioni"][int(s)])).hexdigest()
        for s in campione
    )

    righe = ultime_righe_slot(percorso_manifest)
    da_manifest = {s for s, riga in righe.items() if riga.get("stato") == "osservato"}
    dentro = range(prima, ultima + 1)
    eta = np.asarray(nuovo["eta_minuti"][:])
    esiti["slot_senza_riga"] = sum(s not in righe for s in dentro)
    esiti["osservato_come_manifest"] = (
        {s for s in dentro if visti[s]} == {s for s in da_manifest if prima <= s <= ultima}
    )
    esiti["eta_come_manifest"] = all(
        int(eta[s]) == int(righe[s].get("eta_minuti", 0)) for s in dentro if s in righe
    )
    pieni = sorted(s for s in da_manifest if prima <= s <= ultima)
    ritorni = generatore.choice(pieni, size=min(RITORNI_VERIFICA, len(pieni)), replace=False)
    convertitore = nuovo_convertitore(argomenti)
    esiti["riconversioni"] = len(ritorni)
    esiti["riconversioni_uguali"] = all(
        np.array_equal(
            convertitore.frazioni(PROJECT_ROOT / righe[int(s)]["zip"])[0],
            nuovo["frazioni"][int(s)],
        )
        for s in ritorni
    )
    esiti["slot_riempiti_osservati"] = len(pieni)
    esiti["slot_da_riempire"] = ultima - prima + 1
    controlli = [valore for chiave, valore in esiti.items() if isinstance(valore, bool)]
    esiti["ok"] = (
        all(controlli) and not diversi and not mancanti and not estranei
        and esiti["slot_senza_riga"] == 0
    )
    for chiave, valore in esiti.items():
        print(f"  verifica {chiave}: {valore}", flush=True)
    return esiti


def rinomina(parziale: Path, destinazione: Path) -> None:
    """`os.rename` non sovrascrive mai: se la destinazione esiste e' un errore.

    OneDrive tiene aperti per un po' i file appena scritti mentre li carica: si ritenta per
    circa un'ora.
    """
    for attesa_s in (5, 15, 30, 60, 120, 300, 600, 900, 1200, None):
        try:
            os.rename(parziale, destinazione)
            return
        except PermissionError as errore:
            if attesa_s is None:
                raise
            print(f"  rinomina: {errore}; riprovo fra {attesa_s} s", flush=True)
            time.sleep(attesa_s)


def esegui(argomenti: argparse.Namespace) -> int:
    priorita_bassa()
    destinazione = argomenti.destinazione
    parziale = destinazione.with_name(destinazione.name + ".part")
    percorso_manifest = destinazione.with_name(destinazione.stem + "_manifest.jsonl")
    percorso_copia = destinazione.with_name(destinazione.stem + "_copia.json")
    print(
        f"store {destinazione} da {argomenti.storico}, slot {argomenti.da} -> {argomenti.a}, "
        f"zip da {argomenti.scaricati}, soglia memoria {argomenti.soglia_memoria:g}%", flush=True,
    )
    if destinazione.exists():
        print("store gia' costruito: rifaccio solo la verifica", flush=True)
        registro = json.loads(percorso_copia.read_text(encoding="utf-8"))
        esiti = verifica_finale(destinazione, argomenti, registro, percorso_manifest)
        print(impronta_memoria(), flush=True)
        return 0 if esiti["ok"] else 1
    registro = copia_store(argomenti.storico, parziale, percorso_copia, argomenti.soglia_memoria)
    riempi(argomenti, parziale, percorso_manifest)
    esiti = verifica_finale(parziale, argomenti, registro, percorso_manifest)
    aggiungi_riga(percorso_manifest, {"verifica": esiti, "utc": adesso_utc()})
    print(impronta_memoria(), flush=True)
    if not esiti["ok"]:
        print(f"VERIFICA FALLITA: lo store resta in {parziale}", flush=True)
        return 1
    rinomina(parziale, destinazione)
    print(f"FATTO: {destinazione}", flush=True)
    return 0


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--storico", type=Path, default=STORE_STORICO)
    parser.add_argument("--destinazione", type=Path, default=DESTINAZIONE)
    parser.add_argument("--scaricati", type=Path, default=MANIFEST, help="manifest dei download")
    parser.add_argument("--da", type=istante_slot, default=INIZIO, help="AAAA-MM-GGTHH UTC")
    parser.add_argument("--a", type=istante_slot, default=FINE, help="AAAA-MM-GGTHH UTC")
    parser.add_argument("--riferimento", type=Path, default=ARCHIVIO_RIFERIMENTO)
    parser.add_argument("--indice", type=Path, default=INDICE_STORICO)
    parser.add_argument("--cartella-indici", type=Path, default=CARTELLA_ARCHIVI / "indici")
    parser.add_argument("--soglia-memoria", type=float, default=SOGLIA_MEMORIA)
    parser.add_argument("--attesa-scaricamento-min", type=float, default=30.0)
    parser.add_argument("--seme", type=int, default=0)
    argomenti = parser.parse_args(argv)
    storico, destinazione = argomenti.storico.resolve(), argomenti.destinazione.resolve()
    if (
        storico == destinazione
        or storico in destinazione.parents
        or destinazione in storico.parents
    ):
        parser.error("--destinazione deve stare fuori dallo store storico, che non si scrive")
    if argomenti.a < argomenti.da or not 0 < argomenti.soglia_memoria <= 100:
        parser.error("--a prima di --da, o --soglia-memoria fuori da (0, 100]")
    return argomenti


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    with registra_esecuzione("costruisci_nuvole_2004"):
        return esegui(argomenti)


if __name__ == "__main__":
    raise SystemExit(main())
