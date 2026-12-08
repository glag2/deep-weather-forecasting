"""Nuvole Meteosat per le finestre di P: slot richiesti e mancanti, conversione, scrittura, lettura.

Il canale `nuvole_sat` di H e la sua disponibilita' vengono da `msg_clm_griglia.zarr`, costruito
da `scripts/costruisci_maschere_griglia.py` sull'asse degli slot ERA5, che finisce l'11/08/2026
alle 18 UTC. Gli slot successivi vanno in uno store operativo a parte (`msg_clm_recente.zarr`):
lo store di addestramento non si tocca, i worker di una corsa lo riaprono a ogni ripresa. Lo
store operativo ha la stessa codifica (`frazioni` delle quattro classi CLM in 255-esimi,
`osservato`, `eta_minuti`, `pixel_per_cella`), un asse a 6 ore che continua quello storico anche
negli indici di `slot` e si allunga solo in coda; `osservato` si scrive per ultimo, cosi' uno
slot interrotto resta mancante.

La conversione e' quella storica, importata dallo script (`frazioni_slot` con la mappa
pixel-cella `indice_seviri.npz`); un prodotto con un'altra geometria riceve una mappa propria,
calcolata con lo stesso metodo. La lettura usa `dataset.frazione_nuvolosa`, come l'addestramento.

Uso:
    istanti = slot_finestra(datetime(2026, 12, 1), 21)
    campo, disponibile = nuvole_per_istanti(istanti, [store_storico, store_operativo])
    # `campo` (NaN dove manca) va in `aggiunti[NUVOLE_VARIABLE]` di `LettoreFinestra.da_analisi`
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

RADICE_PROGETTO = Path(__file__).resolve().parents[3]
COSTRUTTORE_STORICO = RADICE_PROGETTO / "scripts" / "costruisci_maschere_griglia.py"
PASSO_SLOT = timedelta(hours=6)
DIMENSIONI_FRAZIONI = ("slot", "classe", "latitude", "longitude")
# Nome della geometria dei prodotti che usano la mappa pixel-cella dello store storico.
GEOMETRIA_STORICA = "storica"


class NuvoleError(RuntimeError):
    """Istanti, store o prodotti delle nuvole incoerenti."""


@cache
def costruttore_storico() -> ModuleType:
    """Lo script che ha costruito `msg_clm_griglia.zarr`: griglia e conversione vengono da li'."""
    nome = COSTRUTTORE_STORICO.stem
    modulo = sys.modules.get(nome)
    if modulo is not None and Path(modulo.__file__).resolve() == COSTRUTTORE_STORICO:
        return modulo
    specifica = importlib.util.spec_from_file_location(nome, COSTRUTTORE_STORICO)
    if specifica is None or specifica.loader is None:
        raise NuvoleError(f"Convertitore storico assente: {COSTRUTTORE_STORICO}")
    modulo = importlib.util.module_from_spec(specifica)
    sys.modules[nome] = modulo
    try:
        specifica.loader.exec_module(modulo)
    except BaseException:
        sys.modules.pop(nome, None)
        raise
    return modulo


# --------------------------------------------------------------------------- #
# Istanti
# --------------------------------------------------------------------------- #


def utc_ingenuo(istante: datetime) -> datetime:
    """Gli store salvano istanti UTC senza fuso: un istante con fuso si porta in UTC."""
    if istante.tzinfo is None:
        return istante
    return istante.astimezone(UTC).replace(tzinfo=None)


def controlla_slot(istante: datetime) -> datetime:
    """L'istante in UTC senza fuso, se e' uno slot (00, 06, 12, 18 UTC esatte)."""
    istante = utc_ingenuo(istante)
    if istante.hour % 6 or istante.minute or istante.second or istante.microsecond:
        raise NuvoleError(f"{istante:%Y-%m-%d %H:%M}: gli slot sono alle 00, 06, 12 e 18 UTC")
    return istante


def slot_finestra(fine: datetime, n_slot: int) -> list[datetime]:
    """Gli `n_slot` istanti a 6 ore che finiscono a `fine` (l'ultima analisi), dal piu' vecchio."""
    fine = controlla_slot(fine)
    if n_slot < 1:
        raise NuvoleError(f"Finestra di {n_slot} slot")
    return [fine - PASSO_SLOT * passo for passo in range(n_slot - 1, -1, -1)]


def slot_richiesti(fino_a: datetime, giorni: int, n_slot: int) -> list[datetime]:
    """Gli slot delle finestre con emissione ogni 24 ore da `fino_a` meno `giorni` a `fino_a`.

    Finestre di giorni consecutivi si sovrappongono, quindi l'unione e' un tratto continuo.
    """
    if giorni < 0:
        raise NuvoleError(f"giorni negativi: {giorni}")
    primo = slot_finestra(fino_a, n_slot)[0] - timedelta(days=giorni)
    quanti = n_slot + giorni * (timedelta(days=1) // PASSO_SLOT)
    return [primo + PASSO_SLOT * passo for passo in range(quanti)]


def _posizioni(tempi: np.ndarray) -> dict[np.datetime64, int]:
    return {tempo: posizione for posizione, tempo in enumerate(tempi.astype("datetime64[ns]"))}


def _chiave(istante: datetime) -> np.datetime64:
    return np.datetime64(utc_ingenuo(istante), "ns")


# --------------------------------------------------------------------------- #
# Stato degli store
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class StatoStore:
    """Asse del tempo e slot osservati di uno store delle nuvole."""

    percorso: Path
    tempi: np.ndarray
    osservato: np.ndarray
    slot: np.ndarray

    @property
    def ultimo_istante(self) -> datetime:
        return np.datetime64(self.tempi[-1], "us").item()


def leggi_stato(percorso: Path) -> StatoStore | None:
    """Asse e `osservato` di uno store, senza leggere i campi; None se lo store non c'e'."""
    import xarray as xr

    if not Path(percorso).exists():
        return None
    with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
        tempi = np.asarray(dati["valid_time"].values).astype("datetime64[ns]")
        osservato = np.asarray(dati["osservato"].values) > 0
        slot = np.asarray(dati["slot"].values)
    if not tempi.size or osservato.shape != tempi.shape or slot.shape != tempi.shape:
        raise NuvoleError(f"{percorso}: asse vuoto o variabili di lunghezze diverse")
    return StatoStore(Path(percorso), tempi, osservato, slot)


def fonte_degli_istanti(
    istanti: Sequence[datetime], stati: Sequence[StatoStore | None]
) -> list[int | None]:
    """Per ogni istante l'indice del primo store che lo ha osservato; None se nessuno."""
    posizioni = [None if stato is None else _posizioni(stato.tempi) for stato in stati]
    fonti: list[int | None] = []
    for istante in istanti:
        chiave = _chiave(istante)
        fonte = None
        for numero, (stato, indice) in enumerate(zip(stati, posizioni, strict=True)):
            posizione = None if indice is None else indice.get(chiave)
            if posizione is not None and stato.osservato[posizione]:
                fonte = numero
                break
        fonti.append(fonte)
    return fonti


def slot_mancanti(
    istanti: Sequence[datetime], stati: Sequence[StatoStore | None]
) -> list[datetime]:
    """Gli istanti che nessuno store ha osservato, nell'ordine dato."""
    fonti = fonte_degli_istanti(istanti, stati)
    return [
        utc_ingenuo(istante)
        for istante, fonte in zip(istanti, fonti, strict=True)
        if fonte is None
    ]


# --------------------------------------------------------------------------- #
# Lettura, come in addestramento
# --------------------------------------------------------------------------- #


def nuvole_per_istanti(
    istanti: Sequence[datetime], archivi: Sequence[Path]
) -> tuple[np.ndarray, np.ndarray]:
    """`nuvole_sat` `(istante, lat, lon)` e la sua disponibilita' per cella, come in addestramento.

    Il campo e' quello di `ZarrWindowReader.read_window` (NaN dove lo slot non e' osservato o la
    cella e' vista per meno della meta'), la disponibilita' quella di `build_input_tensor`
    (`isfinite`). Per ogni istante vale il primo store che lo ha osservato; uno store che non
    esiste non conta.
    """
    import xarray as xr

    # `dataset` importa torch: lo si carica solo quando serve davvero leggere.
    from dwf.data.dataset import CLASSI_OSSERVATE, frazione_nuvolosa

    aperti = [
        xr.open_zarr(percorso, consolidated=True, chunks=None)
        for percorso in archivi
        if Path(percorso).exists()
    ]
    try:
        if not aperti:
            raise NuvoleError(f"Nessuno store delle nuvole fra {[str(p) for p in archivi]}")
        primo = aperti[0]
        for dati in aperti[1:]:
            if not (
                np.array_equal(dati.latitude.values, primo.latitude.values)
                and np.array_equal(dati.longitude.values, primo.longitude.values)
            ):
                raise NuvoleError("Gli store delle nuvole hanno griglie diverse")
        letti = []
        for dati in aperti:
            classi = [str(nome) for nome in dati.classe.values]
            letti.append(
                (
                    dati,
                    _posizioni(np.asarray(dati["valid_time"].values)),
                    [classi.index(nome) for nome in CLASSI_OSSERVATE],
                    np.asarray(dati["osservato"].values),
                )
            )
        forma = (primo.sizes["latitude"], primo.sizes["longitude"])
        campi = []
        for istante in istanti:
            chiave = _chiave(istante)
            campo = np.full(forma, np.nan, dtype=np.float32)
            for dati, posizioni, classi, osservato in letti:
                posizione = posizioni.get(chiave)
                if posizione is None or not osservato[posizione]:
                    continue
                quote = np.asarray(dati["frazioni"].isel(slot=posizione).values)[np.newaxis]
                campo = frazione_nuvolosa(quote[:, classi], osservato[posizione : posizione + 1])[0]
                break
            campi.append(campo)
    finally:
        for dati in aperti:
            dati.close()
    campo = np.stack(campi)
    return campo, np.isfinite(campo)


# --------------------------------------------------------------------------- #
# Store operativo
# --------------------------------------------------------------------------- #


def _store_vuoto(
    tempi: np.ndarray, primo_slot: int, latitudini: np.ndarray, longitudini: np.ndarray,
    classi: np.ndarray,
):
    import dask.array as da
    import xarray as xr

    forma = (tempi.size, classi.size, latitudini.size, longitudini.size)
    return xr.Dataset(
        {
            # Pigro: i blocchi di slot mai osservati non si scrivono.
            "frazioni": (
                DIMENSIONI_FRAZIONI,
                da.zeros(forma, dtype=np.uint8, chunks=(1, *forma[1:])),
            ),
            "osservato": (("slot",), np.zeros(tempi.size, dtype=np.uint8)),
            "eta_minuti": (("slot",), np.zeros(tempi.size, dtype=np.int16)),
        },
        coords={
            "slot": np.arange(primo_slot, primo_slot + tempi.size, dtype=np.int32),
            "classe": classi,
            "latitude": latitudini,
            "longitude": longitudini,
            "valid_time": (("slot",), tempi),
        },
    )


def _riferimenti_storici(storico: Path) -> dict[str, Any]:
    import xarray as xr

    with xr.open_zarr(storico, consolidated=True, chunks=None) as dati:
        return {
            "fine": np.asarray(dati["valid_time"].values[-1]).astype("datetime64[ns]"),
            "ultimo_slot": int(dati["slot"].values[-1]),
            "latitudini": np.asarray(dati["latitude"].values),
            "longitudini": np.asarray(dati["longitude"].values),
            "classi": np.asarray(dati["classe"].values),
            "pixel_per_cella": np.asarray(dati["pixel_per_cella"].values),
        }


def controlla_store_operativo(percorso: Path, storico: Path) -> StatoStore:
    """Lo store operativo deve continuare lo storico: stessa griglia e classi, asse a 6 ore senza
    buchi ne' doppioni dallo slot dopo l'ultimo storico, indici di `slot` consecutivi."""
    import xarray as xr

    riferimenti = _riferimenti_storici(storico)
    stato = leggi_stato(percorso)
    if stato is None:
        raise NuvoleError(f"Store operativo assente: {percorso}")
    with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
        stessa_griglia = (
            np.array_equal(dati["latitude"].values, riferimenti["latitudini"])
            and np.array_equal(dati["longitude"].values, riferimenti["longitudini"])
            and [str(c) for c in dati["classe"].values] == [str(c) for c in riferimenti["classi"]]
        )
        lunghezze = {int(dati[nome].shape[0]) for nome in ("frazioni", "eta_minuti", "osservato")}
    primo_atteso = riferimenti["fine"] + np.timedelta64(PASSO_SLOT)
    passi = np.diff(stato.tempi)
    if not stessa_griglia:
        raise NuvoleError(f"{percorso}: griglia o classi diverse dallo store storico")
    if lunghezze != {stato.tempi.size}:
        raise NuvoleError(f"{percorso}: variabili di lunghezze diverse {sorted(lunghezze)}")
    if stato.tempi[0] != primo_atteso or (passi != np.timedelta64(PASSO_SLOT)).any():
        raise NuvoleError(
            f"{percorso}: l'asse deve partire da {primo_atteso} con passo di 6 ore, senza buchi"
        )
    primo_slot = riferimenti["ultimo_slot"] + 1
    if not np.array_equal(stato.slot, np.arange(primo_slot, primo_slot + stato.slot.size)):
        raise NuvoleError(f"{percorso}: indici di slot che non continuano lo storico")
    return stato


def attributi_store_operativo(storico: Path) -> dict[str, str]:
    """Attributi globali dello store operativo che continua `storico`."""
    return {
        "descrizione": (
            "Continuazione operativa di msg_clm_griglia.zarr con la stessa codifica: "
            "frazioni delle classi CLM in 255-esimi per cella, osservato = 1 solo per "
            "gli slot completi, eta_minuti = |istante del prodotto - slot|"
        ),
        "store_storico": Path(storico).name,
        "pixel_per_cella": "della geometria storica (MSG a 0 gradi)",
    }


def prepara_store_operativo(percorso: Path, storico: Path, fino_a: datetime) -> StatoStore:
    """Crea lo store operativo o ne allunga l'asse fino a `fino_a` compreso.

    L'asse parte dallo slot dopo l'ultimo dello storico e si allunga solo in coda, come quello di
    IMERG: gli slot gia' scritti non cambiano posto. Griglia, classi e `pixel_per_cella` (della
    geometria storica) vengono dallo storico, che non viene mai scritto.
    """
    fino_a = controlla_slot(fino_a)
    riferimenti = _riferimenti_storici(storico)
    primo = riferimenti["fine"] + np.timedelta64(PASSO_SLOT)
    fine = np.datetime64(fino_a, "ns")
    if fine < primo:
        raise NuvoleError(f"{fino_a}: e' dentro l'asse dello store storico, che non si scrive")
    asse = np.arange(primo, fine + np.timedelta64(PASSO_SLOT), np.timedelta64(PASSO_SLOT))
    percorso = Path(percorso)
    if not percorso.exists():
        nuovo = _store_vuoto(
            asse, riferimenti["ultimo_slot"] + 1, riferimenti["latitudini"],
            riferimenti["longitudini"], riferimenti["classi"],
        )
        nuovo["pixel_per_cella"] = (("latitude", "longitude"), riferimenti["pixel_per_cella"])
        nuovo.attrs.update(attributi_store_operativo(storico))
        percorso.parent.mkdir(parents=True, exist_ok=True)
        nuovo.to_zarr(
            percorso, mode="w-", consolidated=True, zarr_format=2, write_empty_chunks=False
        )
        return controlla_store_operativo(percorso, storico)
    stato = controlla_store_operativo(percorso, storico)
    if stato.tempi.size < asse.size:
        nuovi = asse[stato.tempi.size :]
        # Con `append_dim` gli attributi globali diventano quelli del dataset scritto.
        _store_vuoto(
            nuovi, int(stato.slot[-1]) + 1, riferimenti["latitudini"],
            riferimenti["longitudini"], riferimenti["classi"],
        ).assign_attrs(attributi_store_operativo(storico)).to_zarr(
            percorso, append_dim="slot", consolidated=True, write_empty_chunks=False
        )
        stato = controlla_store_operativo(percorso, storico)
    return stato


def posizione_nello_store(stato: StatoStore, istante: datetime) -> int:
    """Posizione dell'istante sull'asse dello store; errore se non c'e'."""
    trovate = np.flatnonzero(stato.tempi == np.datetime64(controlla_slot(istante), "ns"))
    if trovate.size != 1:
        raise NuvoleError(f"{istante:%Y-%m-%d %H} UTC non e' sull'asse di {stato.percorso}")
    return int(trovate[0])


def scrivi_frazioni(
    percorso: Path, posizione: int, frazioni: np.ndarray, eta_minuti: int
) -> None:
    """Frazioni `(classe, lat, lon)` ed eta' di uno slot; resta non osservato fino a
    `segna_osservato`."""
    import xarray as xr

    if frazioni.dtype != np.uint8 or frazioni.ndim != 3:
        raise NuvoleError(
            f"Frazioni attese uint8 (classe, lat, lon), non {frazioni.dtype} {frazioni.shape}"
        )
    regione = {"slot": slice(posizione, posizione + 1)}
    xr.Dataset({"frazioni": (DIMENSIONI_FRAZIONI, frazioni[np.newaxis])}).to_zarr(
        percorso, mode="r+", region=regione, consolidated=False
    )
    xr.Dataset({"eta_minuti": (("slot",), np.array([eta_minuti], dtype=np.int16))}).to_zarr(
        percorso, mode="r+", region=regione, consolidated=False
    )


def segna_osservato(percorso: Path, posizione: int) -> None:
    """Rende lo slot visibile ai lettori: va chiamato dopo `scrivi_frazioni`."""
    import xarray as xr

    xr.Dataset({"osservato": (("slot",), np.ones(1, dtype=np.uint8))}).to_zarr(
        percorso, mode="r+", region={"slot": slice(posizione, posizione + 1)}, consolidated=False
    )


# --------------------------------------------------------------------------- #
# Conversione di un prodotto CLM, con il codice storico
# --------------------------------------------------------------------------- #


def chiavi_geometria(archivio: Path) -> dict[str, Any]:
    """Chiavi di geometria del GRIB nell'archivio del Data Store, senza decodificarne i valori."""
    import eccodes

    from dwf.fusione_satellite.cloudmask import GEOMETRY_KEYS, _grib_bytes

    messaggio = eccodes.codes_new_from_message(_grib_bytes(archivio))
    try:
        return {
            nome: eccodes.codes_get(messaggio, nome)
            for nome in GEOMETRY_KEYS
            if eccodes.codes_is_defined(messaggio, nome)
        }
    finally:
        eccodes.codes_release(messaggio)


def firma_geometria(chiavi: dict[str, Any]) -> str:
    """Impronta della proiezione come la usa la mappa pixel-cella storica (passo nominale).

    `dx`/`dy` del GRIB cambiano fra le epoche (3568 nel 2009, 3610 dal 2013) ma con il passo
    nominale non entrano nella mappa: la firma dipende solo da cio' che la determina.
    """
    from dwf.fusione_satellite.geostationary import geometry_from_grib

    geometria = geometry_from_grib(chiavi, step_source="nominal")
    return hashlib.sha256(repr(dataclasses.astuple(geometria)).encode()).hexdigest()[:12]


class ConvertitoreStorico:
    """Conversione di `costruisci_maschere_griglia.py` con la mappa pixel-cella dello storico.

    `riferimento` e' l'archivio da cui e' stata calcolata `indice_storico` (il primo del
    manifest storico): un prodotto con la stessa geometria usa quella mappa, quindi la stessa
    codifica dello store di addestramento. Un prodotto con un'altra geometria (altro satellite o
    servizio) riceve una mappa calcolata con `prepara_indice` dello script, in `cartella_indici`.
    """

    def __init__(self, riferimento: Path, indice_storico: Path, cartella_indici: Path) -> None:
        if not Path(indice_storico).exists():
            # `prepara_indice` la ricreerebbe fra le tabelle di addestramento: meglio fermarsi.
            raise NuvoleError(f"Mappa pixel-cella storica assente: {indice_storico}")
        self._riferimento = Path(riferimento)
        self._indice_storico = Path(indice_storico)
        self._cartella_indici = Path(cartella_indici)
        self._firma_storica = firma_geometria(chiavi_geometria(self._riferimento))
        self._mappe: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def mappa(self, archivio: Path) -> tuple[np.ndarray, np.ndarray, str]:
        """Indice di cella e maschera del dominio per i pixel del prodotto, e la sua geometria."""
        firma = firma_geometria(chiavi_geometria(archivio))
        storica = firma == self._firma_storica
        if firma not in self._mappe:
            costruttore = costruttore_storico()
            if storica:
                indice, dentro, _ = costruttore.prepara_indice(
                    self._riferimento, self._indice_storico
                )
            else:
                self._cartella_indici.mkdir(parents=True, exist_ok=True)
                indice, dentro, _ = costruttore.prepara_indice(
                    Path(archivio), self._cartella_indici / f"indice_seviri_{firma}.npz"
                )
            self._mappe[firma] = (indice, dentro)
        indice, dentro = self._mappe[firma]
        return indice, dentro, GEOMETRIA_STORICA if storica else firma

    def frazioni(self, archivio: Path) -> tuple[np.ndarray, str]:
        """Frazioni `(classe, lat, lon)` in 255-esimi come nello store storico, e la geometria."""
        indice, dentro, geometria = self.mappa(archivio)
        frazioni = costruttore_storico().frazioni_slot(Path(archivio), indice, dentro)
        return np.ascontiguousarray(frazioni), geometria


__all__ = [
    "GEOMETRIA_STORICA",
    "PASSO_SLOT",
    "ConvertitoreStorico",
    "NuvoleError",
    "StatoStore",
    "attributi_store_operativo",
    "chiavi_geometria",
    "controlla_slot",
    "controlla_store_operativo",
    "costruttore_storico",
    "firma_geometria",
    "fonte_degli_istanti",
    "leggi_stato",
    "nuvole_per_istanti",
    "posizione_nello_store",
    "prepara_store_operativo",
    "scrivi_frazioni",
    "segna_osservato",
    "slot_finestra",
    "slot_mancanti",
    "slot_richiesti",
    "utc_ingenuo",
]
