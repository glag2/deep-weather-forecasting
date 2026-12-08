"""Canali della neve da satellite per un'emissione operativa, calcolati dal codice del dataset.

In addestramento e in valutazione `WeatherWindowDataset` chiede a
`ZarrWindowReader.neve_composita` i due canali di `NEVE_CANALI` per la data (UTC) dell'ultimo
slot d'ingresso e un ritardo in giorni, in valutazione `features.neve_ritardo_valutazione`.
Qui lo stesso metodo gira sui giorni letti dagli store della neve e sulla quota di terra `lsm`,
senza lo store ERA5: in esercizio la finestra finisce all'emissione (l'ultima analisi IFS).

Lo store storico (`neve_satellite.zarr`, letto dalle corse) in esercizio non si scrive: i giorni
dopo la sua fine li scrive `scarica_neve_satellite.py --incrementale` nello store operativo
accanto (`percorso_operativo`: `neve_satellite_recente.zarr`), con la stessa codifica e un asse
che continua quello storico. Le funzioni ricevono lo store storico aperto e leggono da sole lo
store operativo, se c'e'. I giorni dopo la fine dell'ultimo asse valgono come quelli che lo
scaricatore aggiunge all'asse prima che escano: senza dati.

Uso:
    neve = xr.open_zarr(config.neve_path, consolidated=True, chunks=None)
    ritardo = config.features.neve_ritardo_valutazione
    mancanti = giorni_mancanti(neve, emissione, ritardo)
    canali = canali_neve(neve, lettore.static["lsm"], emissione, ritardo)
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.data.features import LAND_SEA_VARIABLE
from dwf.data.neve_satellite import GIORNI_INDIETRO

SUFFISSO_OPERATIVO = "_recente"


class NeveOperativaError(RuntimeError):
    """Store operativo della neve che non continua lo store storico."""


def percorso_operativo(storico: Path | str) -> Path:
    """Lo store dei giorni dopo la fine dello storico: `<nome>_recente.zarr` accanto a lui."""
    storico = Path(storico)
    return storico.with_name(f"{storico.stem}{SUFFISSO_OPERATIVO}{storico.suffix}")


def _asse(neve: xr.Dataset) -> list[date]:
    return neve.giorno.values.astype("datetime64[D]").tolist()


def controlla_continuita(storico: xr.Dataset, operativo: xr.Dataset) -> None:
    """Errore se lo store operativo non continua lo storico: stessa griglia, primo giorno subito
    dopo l'ultimo storico, giorni consecutivi."""
    if not (
        np.array_equal(storico.latitude.values, operativo.latitude.values)
        and np.array_equal(storico.longitude.values, operativo.longitude.values)
    ):
        raise NeveOperativaError("Store operativo della neve con una griglia diversa dallo storico")
    atteso = _asse(storico)[-1] + timedelta(days=1)
    asse = _asse(operativo)
    salti = [(dopo - prima).days for prima, dopo in pairwise(asse)]
    if not asse or asse[0] != atteso or any(salto != 1 for salto in salti):
        inizio = asse[0] if asse else "nessun giorno"
        raise NeveOperativaError(
            f"Lo store operativo della neve deve partire dal {atteso} con un giorno dopo l'altro "
            f"(inizia: {inizio})"
        )


@contextmanager
def _con_store_operativo(neve: xr.Dataset) -> Iterator[list[xr.Dataset]]:
    """Lo store dato e, se e' aperto da disco e accanto c'e' lo store operativo, anche quello."""
    sorgente = neve.encoding.get("source")
    operativo = percorso_operativo(sorgente) if sorgente else None
    if operativo is None or not operativo.exists():
        yield [neve]
        return
    with xr.open_zarr(operativo, consolidated=True, chunks=None) as recente:
        controlla_continuita(neve, recente)
        yield [neve, recente]


def giorno_di_riferimento(emissione: datetime) -> date:
    """Data UTC dell'ultimo slot della finestra; un istante con fuso va prima in UTC."""
    if emissione.tzinfo is not None:
        emissione = emissione.astimezone(UTC)
    return emissione.date()


def _giorni_fino_a(ultimo: date) -> list[date]:
    return [ultimo - timedelta(days=passo) for passo in reversed(range(GIORNI_INDIETRO))]


def giorni_letti(emissione: datetime, ritardo: int) -> list[date]:
    """I `GIORNI_INDIETRO` giorni fra cui `neve_composita` cerca l'ultimo sereno, dal primo."""
    return _giorni_fino_a(giorno_di_riferimento(emissione) - timedelta(days=ritardo))


def _finestra(archivi: list[xr.Dataset], ultimo: date) -> xr.Dataset:
    """`neve` e `sereno` dei giorni letti fino a `ultimo`, presi dallo store che li ha.

    I giorni prima dell'inizio del primo store restano fuori, come nel lettore del dataset;
    quelli dopo la fine dell'ultimo sono NaN.
    """
    inizio = _asse(archivi[0])[0]
    giorni = [giorno for giorno in _giorni_fino_a(ultimo) if giorno >= inizio]
    if not giorni:
        raise NeveOperativaError(f"Nessun giorno letto dall'inizio dello store ({inizio})")
    primo = archivi[0]
    forma = (len(giorni), primo.sizes["latitude"], primo.sizes["longitude"])
    campi = {nome: np.full(forma, np.nan, dtype=np.float32) for nome in ("neve", "sereno")}
    for dati in archivi:
        posizioni = {giorno: indice for indice, giorno in enumerate(_asse(dati))}
        righe = [riga for riga, giorno in enumerate(giorni) if giorno in posizioni]
        if righe:
            indici = [posizioni[giorni[riga]] for riga in righe]
            for nome, campo in campi.items():
                campo[righe] = dati[nome].isel(giorno=indici).values
    return xr.Dataset(
        {nome: (("giorno", "latitude", "longitude"), campo) for nome, campo in campi.items()},
        coords={
            "giorno": np.array(giorni, dtype="datetime64[ns]"),
            "latitude": primo.latitude.values,
            "longitude": primo.longitude.values,
        },
    )


def _composita(finestra: xr.Dataset, terra: np.ndarray, giorno: date, ritardo: int) -> np.ndarray:
    """`ZarrWindowReader.neve_composita` sui giorni letti: lo stesso codice del dataset."""
    # Il modulo del dataset importa torch: lo carica solo chi calcola i canali.
    from dwf.data.dataset import ZarrWindowReader

    # Senza `__init__` (niente store ERA5): solo cio' che `_apri_store` prepara per la neve.
    lettore = ZarrWindowReader.__new__(ZarrWindowReader)
    lettore._neve = finestra
    lettore._neve_primo = pd.Timestamp(finestra.giorno.values[0]).date()
    lettore._neve_cache = {}
    lettore._lock = threading.Lock()
    lettore.static = {LAND_SEA_VARIABLE: np.asarray(terra, dtype=np.float32)}
    return lettore.neve_composita(giorno, ritardo)


def canali_neve(
    neve: xr.Dataset, terra: np.ndarray, emissione: datetime, ritardo: int
) -> np.ndarray:
    """Canali `(2, H, W)` di `NEVE_CANALI` della finestra che finisce all'`emissione`.

    `neve` e' lo store aperto come lo apre il lettore del dataset (`xr.open_zarr(percorso,
    consolidated=True, chunks=None)`: 255 diventa NaN), `terra` la `lsm` dello store statico.
    I giorni dopo la fine dello store si leggono dallo store operativo accanto, se c'e'.
    """
    giorno = giorno_di_riferimento(emissione)
    with _con_store_operativo(neve) as archivi:
        finestra = _finestra(archivi, giorno - timedelta(days=ritardo))
    return _composita(finestra, terra, giorno, ritardo)


def giorni_mancanti(neve: xr.Dataset, emissione: datetime, ritardo: int) -> dict[date, str]:
    """Giorni letti per l'`emissione` senza osservazioni nello store, col motivo.

    Manca un giorno fuori dall'asse, uno mai scritto (`fonte` 0: non ancora pubblicato, mai
    pubblicato o non ancora scaricato) e uno scritto senza alcuna cella di neve valida. L'asse
    e' quello dello store seguito, se c'e', da quello dello store operativo accanto.
    """
    mancanti: dict[date, str] = {}
    with _con_store_operativo(neve) as archivi:
        dove = {
            giorno: (numero, indice)
            for numero, dati in enumerate(archivi)
            for indice, giorno in enumerate(_asse(dati))
        }
        inizio = _asse(archivi[0])[0]
        fonti = [np.asarray(dati["fonte"].values) for dati in archivi]
        scritti: list[list[tuple[date, int]]] = [[] for _ in archivi]
        for giorno in giorni_letti(emissione, ritardo):
            if giorno not in dove:
                prima = giorno < inizio
                mancanti[giorno] = (
                    "prima dell'inizio dello store" if prima else "dopo la fine dello store"
                )
                continue
            numero, indice = dove[giorno]
            if fonti[numero][indice] == 0:
                mancanti[giorno] = "non scritto (fonte 0)"
            else:
                scritti[numero].append((giorno, indice))
        for dati, elenco in zip(archivi, scritti, strict=True):
            if not elenco:
                continue
            indici = [indice for _, indice in elenco]
            valide = np.isfinite(dati["neve"].isel(giorno=indici).values).any(axis=(1, 2))
            for (giorno, _), valida in zip(elenco, valide, strict=True):
                if not valida:
                    mancanti[giorno] = "nessuna cella valida"
    return dict(sorted(mancanti.items()))


__all__ = [
    "SUFFISSO_OPERATIVO",
    "NeveOperativaError",
    "canali_neve",
    "controlla_continuita",
    "giorni_letti",
    "giorni_mancanti",
    "giorno_di_riferimento",
    "percorso_operativo",
]
