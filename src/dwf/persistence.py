"""Salvataggio e caricamento dei modelli in un formato che non puo' eseguire codice.

Il formato predefinito di PyTorch, usato da `torch.save` e `torch.load`, si appoggia a
**pickle**. Pickle non e' un formato dati: e' un linguaggio di serializzazione che
include l'opcode `REDUCE`, il quale invoca un chiamabile arbitrario indicato nel file
stesso. Caricare un checkpoint di provenienza ignota equivale quindi a eseguirne il
codice, con i permessi dell'utente. Non e' un difetto di PyTorch ma di pickle, e per
questo lo stesso rischio riguarda ogni formato che vi si appoggia.

Qui il rischio viene rimosso alla radice invece che mitigato:

- **i pesi** stanno in un archivio `.npz`, che e' uno zip di array `.npy`, e vengono
  letti con ``allow_pickle=False``. Con quel flag NumPy rifiuta gli array di tipo
  ``object``, che sono l'unico canale attraverso cui pickle potrebbe entrare. Nessun
  opcode viene mai interpretato;
- **i metadati** stanno in un file JSON. JSON descrive solo dati: non ha costrutti per
  riferirsi a funzioni o classi, quindi non esiste un payload eseguibile esprimibile.

La differenza rispetto a ``torch.load(weights_only=True)`` e' che quella opzione usa
comunque un unpickler, seppure ristretto a una lista di tipi ammessi: la sicurezza
dipende dalla tenuta di quella lista. Qui non c'e' nessun unpickler da aggirare.

Il modulo lavora deliberatamente con soli array NumPy e non importa torch: cio' che
attraversa il confine di fiducia sono numeri, mai oggetti.

Ogni salvataggio e' una **generazione** (`salva_generazione`): i file si scrivono completi in
una cartella di preparazione, si rileggono, e un manifesto con identificativo, byte e SHA-256
di ciascuno li dichiara pronti; solo dopo si spostano al loro posto. Pesi, metadati e stato di
una ripresa salvati insieme risultano cosi' tutti nuovi o tutti vecchi anche se la scrittura si
interrompe a meta'. Chi legge prende tutti i file da un manifesto solo e, se un salvataggio lo
cambia mentre legge, rilegge (`contenuti_della_generazione`). Le cartelle senza manifesto,
scritte prima, si leggono come prima.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from dwf.data.features import ritenta_se_bloccato

WEIGHTS_NAME = "weights.npz"
METADATA_NAME = "metadata.json"
# Manifesto della generazione: identificativo comune, byte e SHA-256 dei suoi file.
GENERAZIONE_NAME = "generazione.json"
# Generazione in preparazione, dentro la cartella del checkpoint.
NUOVA_GENERAZIONE = ".generazione_nuova"
VERSIONE_GENERAZIONE = 1
# Chi legge mentre un salvataggio pubblica puo' trovare manifesto e file di due generazioni:
# rilegge tutto dopo queste pause (secondi), poi l'errore e' vero.
PAUSE_DI_RILETTURA = (0.05, 0.1, 0.2, 0.4, 0.8)

# Tipi ammessi per i pesi: reale, intero con e senza segno, booleano e **complesso**.
# Il criterio non e' "numerico" ma "rappresentazione binaria a dimensione fissa": sono
# esattamente i tipi che NumPy scrive senza toccare pickle. Il complesso rientra a
# pieno titolo, ed escluderlo rendeva impossibile salvare la variante spettrale, che
# apprende pesi complessi.
#
# L'esclusione che conta resta ``object``, l'unico canale attraverso cui pickle
# potrebbe rientrare.
ALLOWED_KINDS = frozenset({"f", "i", "u", "b", "c"})


class PersistenceError(RuntimeError):
    """Errore di salvataggio o caricamento di un modello."""


def _check_array(name: str, array: np.ndarray) -> np.ndarray:
    valori = np.asarray(array)
    if valori.dtype.kind not in ALLOWED_KINDS:
        raise PersistenceError(
            f"Il tensore {name!r} ha tipo {valori.dtype!r}, che NumPy serializzerebbe "
            f"con pickle. Sono ammessi solo tipi numerici o booleani."
        )
    if valori.dtype.hasobject:  # pragma: no cover - gia' escluso da ALLOWED_KINDS
        raise PersistenceError(f"Il tensore {name!r} contiene oggetti Python.")
    return valori


def _togli_sola_lettura(funzione: Any, percorso: str, errore: BaseException) -> None:
    if not isinstance(errore, PermissionError):
        raise errore
    os.chmod(percorso, stat.S_IWRITE)
    funzione(percorso)


def rimuovi_cartella(percorso: Path) -> None:
    """Cancella una cartella col suo contenuto, anche se marcata in sola lettura."""
    # OneDrive mette la sola lettura su ogni cartella e Windows rifiuta allora rmdir (WinError 5).
    shutil.rmtree(percorso, onexc=_togli_sola_lettura)


# I file appena scritti restano bloccati per qualche istante (OneDrive, scansioni): WinError 5.
_rinomina = ritenta_se_bloccato(os.replace)


def _impronta(contenuto: bytes) -> str:
    return hashlib.sha256(contenuto).hexdigest()


def _scrivi(percorso: Path, contenuto: bytes) -> None:
    """Scrive e porta su disco: il manifesto non deve arrivare prima dei file che dichiara."""
    with percorso.open("wb") as file:
        file.write(contenuto)
        file.flush()
        os.fsync(file.fileno())


def _manifesto(percorso: Path) -> dict[str, Any] | None:
    """Il manifesto in `percorso`; None se non c'e' (o e' appena stato spostato)."""
    if not percorso.is_file():
        return None
    try:
        manifesto = json.loads(percorso.read_text(encoding="utf-8"))
        if not isinstance(manifesto["id"], str) or not all(
            isinstance(voce["byte"], int) and isinstance(voce["sha256"], str)
            for voce in manifesto["file"].values()
        ):
            raise TypeError("voci di tipo inatteso")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as errore:
        raise PersistenceError(f"Manifesto illeggibile in {percorso}: {errore}") from errore
    return manifesto


def _pubblica(directory: Path) -> None:
    """Sposta al loro posto i file della generazione preparata, per ultimo il manifesto."""
    nuova = directory / NUOVA_GENERAZIONE
    manifesto = _manifesto(nuova / GENERAZIONE_NAME)
    if manifesto is None:
        raise PersistenceError(f"Nessuna generazione da pubblicare in {nuova}")
    for nome in manifesto["file"]:
        if (nuova / nome).exists():
            _rinomina(nuova / nome, directory / nome)
    _rinomina(nuova / GENERAZIONE_NAME, directory / GENERAZIONE_NAME)
    # Senza manifesto non conta piu': se resta bloccata la riusa il salvataggio dopo.
    with contextlib.suppress(OSError):
        rimuovi_cartella(nuova)


def salva_generazione(directory: Path, contenuti: Mapping[str, bytes]) -> str:
    """Pubblica `contenuti` (nome del file -> byte) in `directory` come una generazione sola.

    I file si scrivono in `NUOVA_GENERAZIONE` e si rileggono; il loro manifesto
    (`GENERAZIONE_NAME`), scritto per ultimo, decide: finche' non c'e', chi legge trova la
    generazione precedente intera; dopo, la nuova, anche se lo spostamento dei file al loro
    posto si ferma a meta' (`contenuto_della_generazione`). Prima di scriverne una nuova si
    completa quella interrotta dopo il manifesto. Restituisce l'identificativo.
    """
    if not contenuti or GENERAZIONE_NAME in contenuti:
        raise PersistenceError(f"Generazione vuota o con un file chiamato {GENERAZIONE_NAME}")
    nuova = directory / NUOVA_GENERAZIONE
    if (nuova / GENERAZIONE_NAME).is_file():
        _pubblica(directory)
    nuova.mkdir(parents=True, exist_ok=True)
    voci = {}
    for nome, contenuto in contenuti.items():
        _scrivi(nuova / nome, contenuto)
        voci[nome] = {"byte": len(contenuto), "sha256": _impronta(contenuto)}
    for nome, voce in voci.items():
        riletto = (nuova / nome).read_bytes()
        if len(riletto) != voce["byte"] or _impronta(riletto) != voce["sha256"]:
            raise PersistenceError(f"{nuova / nome}: il file scritto non e' quello voluto")
    identificativo = uuid.uuid4().hex
    manifesto = {"versione": VERSIONE_GENERAZIONE, "id": identificativo, "file": voci}
    temporaneo = nuova / f"{GENERAZIONE_NAME}.tmp"
    _scrivi(temporaneo, json.dumps(manifesto, indent=2).encode("utf-8"))
    _rinomina(temporaneo, nuova / GENERAZIONE_NAME)
    _pubblica(directory)
    return identificativo


def _file_verificato(cartelle: list[Path], nome: str, manifesto: dict[str, Any]) -> bytes:
    """`nome` dalla prima delle `cartelle` che lo ha, con byte e SHA-256 di `manifesto`."""
    for cartella in cartelle:
        percorso = cartella / nome
        try:
            contenuto = percorso.read_bytes()
            break
        except FileNotFoundError:
            continue
        except OSError as errore:
            raise PersistenceError(f"{percorso} illeggibile: {errore}") from errore
    else:
        raise PersistenceError(f"Manca {nome} della generazione {manifesto['id']} in {cartella}")
    voce = manifesto["file"][nome]
    if len(contenuto) != voce["byte"] or _impronta(contenuto) != voce["sha256"]:
        raise PersistenceError(
            f"{percorso} non e' il file della generazione {manifesto['id']}: byte o SHA-256 "
            "diversi da quelli del manifesto"
        )
    return contenuto


def _istantanea(directory: Path, nomi: tuple[str, ...]) -> dict[str, bytes]:
    """Un tentativo di `contenuti_della_generazione`: un manifesto solo, poi i suoi file."""
    nuova = directory / NUOVA_GENERAZIONE
    manifesto = _manifesto(nuova / GENERAZIONE_NAME)
    # Se un file sparisce dalla preparazione mentre si legge, e' stato appena spostato al suo posto.
    cartelle = [nuova, directory]
    if manifesto is None:
        manifesto = _manifesto(directory / GENERAZIONE_NAME)
        cartelle = [directory]
    if manifesto is None:
        return {}
    return {
        nome: _file_verificato(cartelle, nome, manifesto)
        for nome in nomi
        if nome in manifesto["file"]
    }


def contenuti_della_generazione(directory: Path, nomi: Iterable[str]) -> dict[str, bytes]:
    """I file `nomi` dell'ultima generazione completa di `directory`, verificati con un manifesto
    solo, quindi tutti della stessa generazione; mancano quelli che nessun manifesto copre
    (cartelle scritte prima delle generazioni, da leggere come prima).

    Col manifesto nella cartella di preparazione la pubblicazione si e' fermata a generazione
    completa: ogni file e' ancora li' o gia' al suo posto. Un salvataggio che pubblica mentre si
    legge fa trovare manifesto e file di generazioni diverse: si rilegge tutto, manifesto
    compreso, dopo ciascuna pausa di `PAUSE_DI_RILETTURA`; se non torna nemmeno allora, l'errore
    e' vero.
    """
    nomi = tuple(nomi)
    for pausa in PAUSE_DI_RILETTURA:
        try:
            return _istantanea(directory, nomi)
        except PersistenceError:
            time.sleep(pausa)
    return _istantanea(directory, nomi)


def contenuto_della_generazione(directory: Path, nome: str) -> bytes | None:
    """`nome` dell'ultima generazione completa di `directory`, verificato col manifesto
    (`contenuti_della_generazione`); None se nessun manifesto lo copre."""
    return contenuti_della_generazione(directory, (nome,)).get(nome)


def leggi_file(directory: Path, nome: str) -> bytes:
    """`nome` della generazione corrente, verificato; com'e' se nessun manifesto lo copre."""
    verificato = contenuto_della_generazione(directory, nome)
    return (directory / nome).read_bytes() if verificato is None else verificato


def pesi_in_byte(arrays: Mapping[str, np.ndarray]) -> bytes:
    """I pesi come archivio `.npz`, rifiutando qualunque array non numerico."""
    if not arrays:
        raise PersistenceError("Nessun tensore da salvare")
    controllati = {nome: _check_array(nome, valori) for nome, valori in arrays.items()}
    archivio = io.BytesIO()
    # `savez` senza compressione: i pesi sono float densi, comprimerli costerebbe
    # tempo a ogni salvataggio per un guadagno trascurabile.
    np.savez(archivio, **controllati)
    return archivio.getvalue()


def save_weights(directory: Path, arrays: dict[str, np.ndarray]) -> Path:
    """Scrive i pesi in `.npz`, rifiutando qualunque array non numerico."""
    salva_generazione(directory, {WEIGHTS_NAME: pesi_in_byte(arrays)})
    return directory / WEIGHTS_NAME


def load_weights(directory: Path) -> dict[str, np.ndarray]:
    """Legge i pesi con `allow_pickle=False`: nessun codice puo' essere eseguito."""
    return _pesi(directory / WEIGHTS_NAME, contenuto_della_generazione(directory, WEIGHTS_NAME))


def _pesi(percorso: Path, verificato: bytes | None) -> dict[str, np.ndarray]:
    """I pesi in `percorso`: `verificato` se una generazione li copre, se no il file com'e'."""
    if verificato is None and not percorso.exists():
        raise PersistenceError(f"Pesi assenti: {percorso}")
    sorgente = percorso if verificato is None else io.BytesIO(verificato)
    try:
        with np.load(sorgente, allow_pickle=False) as archivio:
            return {nome: np.asarray(archivio[nome]) for nome in archivio.files}
    except ValueError as errore:
        # NumPy segnala cosi' il tentativo di leggere un array `object` con il flag
        # disattivato: e' esattamente il caso di un file manomesso.
        raise PersistenceError(
            f"Il file {percorso} contiene dati che richiederebbero pickle e non e' "
            f"stato caricato: {errore}"
        ) from errore


def metadati_in_byte(metadata: dict[str, Any]) -> bytes:
    """I metadati in JSON, verificando che siano davvero serializzabili."""
    try:
        testo = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as errore:
        raise PersistenceError(
            f"I metadati non sono rappresentabili in JSON: {errore}"
        ) from errore
    return testo.encode("utf-8")


def save_metadata(directory: Path, metadata: dict[str, Any]) -> Path:
    """Scrive i metadati in JSON, verificando che siano davvero serializzabili."""
    salva_generazione(directory, {METADATA_NAME: metadati_in_byte(metadata)})
    return directory / METADATA_NAME


def load_metadata(directory: Path) -> dict[str, Any]:
    """Legge i metadati JSON."""
    return _metadati(
        directory / METADATA_NAME, contenuto_della_generazione(directory, METADATA_NAME)
    )


def _metadati(percorso: Path, verificato: bytes | None) -> dict[str, Any]:
    """I metadati in `percorso`: `verificato` se una generazione li copre, se no il file com'e'."""
    if verificato is None and not percorso.exists():
        raise PersistenceError(f"Metadati assenti: {percorso}")
    try:
        contenuto = json.loads(
            percorso.read_text(encoding="utf-8") if verificato is None else verificato
        )
    except json.JSONDecodeError as errore:
        raise PersistenceError(f"Metadati illeggibili in {percorso}: {errore}") from errore
    if not isinstance(contenuto, dict):
        raise PersistenceError(
            f"I metadati in {percorso} non sono un oggetto JSON ma {type(contenuto).__name__}"
        )
    return contenuto


def save_model(
    directory: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]
) -> Path:
    """Salva pesi e metadati nella cartella indicata, in una generazione sola."""
    salva_generazione(
        directory, {WEIGHTS_NAME: pesi_in_byte(arrays), METADATA_NAME: metadati_in_byte(metadata)}
    )
    return directory


def load_model(directory: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Carica pesi e metadati senza mai interpretare codice serializzato, dalla stessa
    generazione: un salvataggio concorrente non accoppia pesi e metadati di due salvataggi."""
    verificati = contenuti_della_generazione(directory, (WEIGHTS_NAME, METADATA_NAME))
    return (
        _pesi(directory / WEIGHTS_NAME, verificati.get(WEIGHTS_NAME)),
        _metadati(directory / METADATA_NAME, verificati.get(METADATA_NAME)),
    )


__all__ = [
    "GENERAZIONE_NAME",
    "METADATA_NAME",
    "NUOVA_GENERAZIONE",
    "WEIGHTS_NAME",
    "PersistenceError",
    "contenuti_della_generazione",
    "contenuto_della_generazione",
    "leggi_file",
    "load_metadata",
    "load_model",
    "load_weights",
    "metadati_in_byte",
    "pesi_in_byte",
    "salva_generazione",
    "save_metadata",
    "save_model",
    "save_weights",
]
