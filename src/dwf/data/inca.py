"""INCA di GeoSphere (analisi oraria a 1 km) nel modello: lettura, raccordo v2 -> v1, innesto.

Il modello si addestra su INCA-v1 (2011-2026); dal 2027 il tempo reale viene solo da INCA-v2,
con orografia e metodi nuovi. Il raccordo riporta ogni campo della v2 nel clima della v1, per
variabile, cella del riquadro e ora del giorno: uno scarto da sommare o un fattore da
moltiplicare, stimati da `scripts/stima_raccordo_inca.py` sui mesi in cui GeoSphere pubblica
entrambe le versioni. Gli store restano grezzi: il raccordo si applica in lettura e la sua impronta
entra nella provenienza.

L'innesto (`features.include_inca`) e' una seconda griglia di token sul riquadro INCA dentro
WindowGist: riceve i pixel a 1 km (`ingresso_inca`) e prevede alcune variabili a 1 km
(`bersagli_inca`, ancorate come le teste gaussiane della griglia grossa). `LettoreInca` legge
la v1 e, negli slot in cui manca, la v2 raccordata.

Uso:
    raccordo = carica_raccordo(Path("datasets/raccordo_inca_v2_v1.npz"))
    raccordo.controlla_griglia(store["y"].values, store["x"].values)
    t2m_v1 = raccordo.applica("t2m", t2m_v2, ore=[0, 6, 12, 18])
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dwf.data.solar import SOLAR_CONSTANT_W_M2
from dwf.data.stazioni import salva_atomico

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from dwf.data.features import NormStats

# Variabili degli store INCA a 6 ore (`scripts/scarica_inca.py`), con le stesse unita'.
VARIABILI_INCA = ("t2m", "td2m", "u10", "v10", "tp6", "gl")
ORE_RACCORDO = (0, 6, 12, 18)
METODI_RACCORDO = ("nessuno", "scarto", "fattore")
# Variabile ERA5 di cui una variabile INCA usa statistiche e trasformazione, e fattore che porta
# l'unita' dello store a quella di lavoro (pioggia: mm -> m). `gl` non ha un campo ERA5.
NORMALIZZAZIONE_INCA = {
    "t2m": ("t2m", 1.0),
    "td2m": ("d2m", 1.0),
    "u10": ("u10", 1.0),
    "v10": ("v10", 1.0),
    "tp6": ("tp", 1e-3),
}
# Le uscite a 1 km sono gaussiane: la pioggia e la radiazione INCA non si prevedono.
BERSAGLI_INCA_AMMESSI = ("t2m", "td2m", "u10", "v10")
QUOTA_RIFERIMENTO_M = 1000.0
GRAVITA = 9.80665
ORIGINE_SLOT = np.datetime64("2002-01-01T00:00", "ns")
PASSO_SLOT = np.timedelta64(6, "h")
# Chiavi del campione: l'ingresso a 1 km e, per variabile prevista, bersaglio, maschera e ancora.
KEY_INCA = "inca"
PREFISSO_INCA = "inca_"


def chiave_inca(tipo: str, nome: str) -> str:
    """Chiave di `tipo` ("bersaglio", "maschera", "ancora") della variabile fine `nome`."""
    return f"{PREFISSO_INCA}{tipo}_{nome}"


class RaccordoIncaError(RuntimeError):
    """Raccordo assente, incompleto o stimato su un altro riquadro."""


@dataclass(frozen=True)
class RaccordoInca:
    """Per ogni variabile il metodo e, se non e' "nessuno", i parametri `(ora, y, x)`."""

    metodi: Mapping[str, str]
    parametri: Mapping[str, np.ndarray]
    y: np.ndarray
    x: np.ndarray
    descrizione: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.metodi) != set(VARIABILI_INCA):
            raise RaccordoIncaError(
                f"Il raccordo deve coprire {VARIABILI_INCA}, copre {sorted(self.metodi)}"
            )
        forma = (len(ORE_RACCORDO), len(self.y), len(self.x))
        for nome, metodo in self.metodi.items():
            if metodo not in METODI_RACCORDO:
                raise RaccordoIncaError(f"{nome}: metodo {metodo!r} fuori da {METODI_RACCORDO}")
            if metodo == "nessuno":
                if nome in self.parametri:
                    raise RaccordoIncaError(f"{nome}: il metodo 'nessuno' non ha parametri")
                continue
            valori = self.parametri.get(nome)
            if valori is None or valori.shape != forma:
                raise RaccordoIncaError(
                    f"{nome}: parametri {None if valori is None else valori.shape}, attesi {forma}"
                )
            if not np.isfinite(valori).all():
                raise RaccordoIncaError(f"{nome}: parametri non finiti")
            if metodo == "fattore" and (valori < 0).any():
                raise RaccordoIncaError(f"{nome}: fattori negativi")

    def controlla_griglia(self, y: np.ndarray, x: np.ndarray) -> None:
        """Errore se il riquadro dello store non e' quello su cui il raccordo e' stato stimato."""
        if not (np.array_equal(np.asarray(y), self.y) and np.array_equal(np.asarray(x), self.x)):
            raise RaccordoIncaError("Il raccordo e' stato stimato su un altro riquadro INCA")

    def applica(self, nome: str, valori: np.ndarray, ore: Sequence[int]) -> np.ndarray:
        """Campi v2 `(slot, y, x)` nelle unita' dello store riportati alla v1; ore UTC per slot."""
        return applica_metodo(self.metodi[nome], self.parametri.get(nome), valori, ore)


def applica_metodo(
    metodo: str, parametri: np.ndarray | None, valori: np.ndarray, ore: Sequence[int]
) -> np.ndarray:
    """Un metodo del raccordo con i suoi parametri `(ora, y, x)` su campi `(slot, y, x)`."""
    if metodo == "nessuno":
        return valori
    if metodo not in METODI_RACCORDO or parametri is None:
        raise RaccordoIncaError(f"Metodo {metodo!r} senza parametri o sconosciuto")
    if len(ore) != valori.shape[0]:
        raise RaccordoIncaError(f"{len(ore)} ore per {valori.shape[0]} slot")
    fuori = sorted(set(ore) - set(ORE_RACCORDO))
    if fuori:
        raise RaccordoIncaError(f"Ore {fuori} fuori da {ORE_RACCORDO}")
    per_slot = parametri[[ORE_RACCORDO.index(ora) for ora in ore]]
    return valori + per_slot if metodo == "scarto" else valori * per_slot


def impronta_file(percorso: Path) -> str:
    return hashlib.sha256(Path(percorso).read_bytes()).hexdigest()


def salva_raccordo(raccordo: RaccordoInca, percorso: Path) -> str:
    """Scrive il raccordo in `percorso` (.npz) in modo atomico; restituisce l'impronta sha256."""
    contenuto = io.BytesIO()
    np.savez_compressed(
        contenuto,
        y=np.asarray(raccordo.y),
        x=np.asarray(raccordo.x),
        metodi=np.array(json.dumps(dict(raccordo.metodi), sort_keys=True)),
        descrizione=np.array(json.dumps(dict(raccordo.descrizione), sort_keys=True)),
        **{
            f"parametri_{nome}": np.asarray(valori, dtype=np.float32)
            for nome, valori in raccordo.parametri.items()
        },
    )
    salva_atomico(Path(percorso), contenuto.getvalue())
    return impronta_file(percorso)


def carica_raccordo(percorso: Path) -> RaccordoInca:
    percorso = Path(percorso)
    if not percorso.exists():
        raise RaccordoIncaError(
            f"Raccordo INCA assente: {percorso} (scripts/stima_raccordo_inca.py)"
        )
    with np.load(percorso) as dati:
        metodi = json.loads(str(dati["metodi"]))
        return RaccordoInca(
            metodi=metodi,
            parametri={
                nome: dati[f"parametri_{nome}"]
                for nome, metodo in metodi.items()
                if metodo != "nessuno"
            },
            y=dati["y"],
            x=dati["x"],
            descrizione=json.loads(str(dati["descrizione"])),
        )


class LettoreInca:
    """Finestre dello store INCA a 6 ore sull'asse degli slot ERA5, v2 raccordata dove manca la v1.

    Lo store v1 deve avere la `quota` del modello INCA-v1 (`scripts/scarica_inca.py --orografia`).
    Slot oltre la fine di uno store o senza dati restano NaN.
    """

    def __init__(
        self, store: Any, *, store_v2: Any | None = None, raccordo: Path | None = None
    ) -> None:
        if (store_v2 is None) != (raccordo is None):
            raise RaccordoIncaError("La v2 si legge solo con il suo raccordo, e viceversa")
        # Percorsi o store zarr gia' aperti (in memoria nei test).
        self._percorsi = (
            _come_percorso(store),
            _come_percorso(store_v2),
            None if raccordo is None else Path(raccordo),
        )
        self._apri()

    def _apri(self) -> None:
        import xarray as xr

        store, store_v2, raccordo = self._percorsi
        self._v1 = xr.open_zarr(store, consolidated=True, chunks=None)
        _controlla_asse(self._v1, store)
        if "quota" not in self._v1:
            raise RaccordoIncaError(
                f"{store} non ha la quota INCA: scripts/scarica_inca.py --orografia"
            )
        self.y = np.asarray(self._v1["y"].values)
        self.x = np.asarray(self._v1["x"].values)
        self.lat = np.asarray(self._v1["lat"].values, dtype=np.float64)
        self.lon = np.asarray(self._v1["lon"].values, dtype=np.float64)
        self.quota = np.asarray(self._v1["quota"].values, dtype=np.float32)
        self._v2 = None
        self._raccordo = None
        self.impronta_raccordo: str | None = None
        if store_v2 is not None and raccordo is not None:
            self._v2 = xr.open_zarr(store_v2, consolidated=True, chunks=None)
            _controlla_asse(self._v2, store_v2)
            if not (
                np.array_equal(self._v2["y"].values, self.y)
                and np.array_equal(self._v2["x"].values, self.x)
            ):
                raise RaccordoIncaError(f"{store_v2} ha un riquadro diverso da {store}")
            self._raccordo = carica_raccordo(raccordo)
            self._raccordo.controlla_griglia(self.y, self.x)
            self.impronta_raccordo = impronta_file(raccordo)

    def __getstate__(self) -> dict[str, Any]:
        return {"_percorsi": self._percorsi}

    def __setstate__(self, stato: dict[str, Any]) -> None:
        self.__dict__.update(stato)
        self._apri()

    @property
    def forma(self) -> tuple[int, int]:
        return len(self.y), len(self.x)

    def finestra(self, start: int, length: int, variabili: Sequence[str]) -> dict[str, np.ndarray]:
        """`(slot, y, x)` float32 nelle unita' dello store per gli slot `[start, start+length)`."""
        uscita = {}
        for nome in variabili:
            valori = _leggi(self._v1, nome, start, length)
            if self._v2 is not None and self._raccordo is not None:
                vuoti = ~np.isfinite(valori).any(axis=(1, 2))
                if vuoti.any():
                    v2 = _leggi(self._v2, nome, start, length)
                    ore = [int((start + passo) % 4) * 6 for passo in range(length)]
                    corretti = self._raccordo.applica(nome, v2, ore)
                    valori = np.where(vuoti[:, None, None], corretti, valori).astype(np.float32)
            uscita[nome] = valori
        return uscita


def _come_percorso(store: Any) -> Any:
    return Path(store) if isinstance(store, str) else store


def _controlla_asse(store: Any, percorso: Path) -> None:
    tempi = store["valid_time"].values
    if len(tempi) < 2 or tempi[0] != ORIGINE_SLOT or tempi[1] - tempi[0] != PASSO_SLOT:
        raise RaccordoIncaError(f"{percorso} non e' sull'asse degli slot ERA5")


def _leggi(store: Any, nome: str, start: int, length: int) -> np.ndarray:
    forma = (length, store.sizes["y"], store.sizes["x"])
    valori = np.full(forma, np.nan, dtype=np.float32)
    fine = min(start + length, store.sizes["slot"])
    if fine > start:
        valori[: fine - start] = store[nome].isel(slot=slice(start, fine)).values
    return valori


@dataclass(frozen=True)
class GeometriaInnesto:
    """Posizione di ogni pixel INCA sulla griglia del modello, in celle (riga, colonna)."""

    righe: np.ndarray
    colonne: np.ndarray

    @property
    def forma(self) -> tuple[int, int]:
        return tuple(self.righe.shape)

    def cella_vicina(self) -> tuple[np.ndarray, np.ndarray]:
        return np.rint(self.righe).astype(np.int64), np.rint(self.colonne).astype(np.int64)


def geometria_innesto(
    lat: np.ndarray, lon: np.ndarray, *, north: float, west: float, grid: float
) -> GeometriaInnesto:
    """Righe e colonne frazionarie dei pixel sulla griglia regolare della regione del modello."""
    return GeometriaInnesto(
        righe=((north - np.asarray(lat, dtype=np.float64)) / grid).astype(np.float32),
        colonne=((np.asarray(lon, dtype=np.float64) - west) / grid).astype(np.float32),
    )


def statici_inca(
    quota: np.ndarray, geometria: GeometriaInnesto, geopotenziale: np.ndarray
) -> np.ndarray:
    """`(2, y, x)`: quota INCA e suo scarto dalla quota della cella del modello, in km."""
    righe, colonne = geometria.cella_vicina()
    quota_cella = np.asarray(geopotenziale, dtype=np.float32)[righe, colonne] / GRAVITA
    return np.stack(
        [(quota - QUOTA_RIFERIMENTO_M) / 1000.0, (quota - quota_cella) / 1000.0]
    ).astype(np.float32)


def normalizza_inca(nome: str, valori: np.ndarray, stats: NormStats) -> np.ndarray:
    """Una variabile INCA nelle unita' normalizzate della corrispondente ERA5; NaN resta NaN."""
    if nome == "gl":
        return (valori / SOLAR_CONSTANT_W_M2).astype(np.float32)
    variabile, fattore = NORMALIZZAZIONE_INCA[nome]
    return np.asarray(stats.normalize(variabile, valori * np.float32(fattore)), dtype=np.float32)


def denormalizza_inca(nome: str, valori: np.ndarray, stats: NormStats) -> np.ndarray:
    variabile, fattore = NORMALIZZAZIONE_INCA[nome]
    return np.asarray(stats.denormalize(variabile, valori), dtype=np.float32) / np.float32(fattore)


def n_canali_inca(variabili: Sequence[str], input_slots: int) -> int:
    """Canali dell'ingresso a 1 km: valori e disponibilita' per variabile e slot, piu' 2 statici."""
    return 2 * len(variabili) * input_slots + 2


def ingresso_inca(
    valori: Mapping[str, np.ndarray],
    variabili: Sequence[str],
    stats: NormStats,
    statici: np.ndarray,
) -> np.ndarray:
    """`(C, y, x)`: per variabile gli slot normalizzati (0 dove manca), poi le disponibilita',
    poi i due statici di `statici_inca`."""
    normalizzati, disponibili = [], []
    for nome in variabili:
        campo = normalizza_inca(nome, valori[nome], stats)
        presente = np.isfinite(campo)
        normalizzati.append(np.where(presente, campo, 0.0))
        disponibili.append(presente)
    return np.concatenate([*normalizzati, *disponibili, statici]).astype(np.float32)


def bersagli_inca(
    valori: Mapping[str, np.ndarray], variabili: Sequence[str], stats: NormStats
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per variabile, bersaglio normalizzato `(scadenza, y, x)` (0 dove manca) e maschera."""
    uscita = {}
    for nome in variabili:
        campo = normalizza_inca(nome, valori[nome], stats)
        presente = np.isfinite(campo)
        uscita[nome] = (
            np.where(presente, campo, 0.0).astype(np.float32),
            presente.astype(np.float32),
        )
    return uscita


def ancore_inca(
    valori: Mapping[str, np.ndarray],
    variabili: Sequence[str],
    stats: NormStats,
    indici: Sequence[int],
) -> dict[str, np.ndarray]:
    """Riferimento diurno normalizzato per scadenza (gli slot d'ingresso `indici`), 0 dove manca:
    come per la griglia grossa, la rete impara solo lo scarto."""
    uscita = {}
    for nome in variabili:
        campo = normalizza_inca(nome, valori[nome][list(indici)], stats)
        uscita[nome] = np.where(np.isfinite(campo), campo, 0.0).astype(np.float32)
    return uscita


__all__ = [
    "BERSAGLI_INCA_AMMESSI",
    "KEY_INCA",
    "METODI_RACCORDO",
    "NORMALIZZAZIONE_INCA",
    "ORE_RACCORDO",
    "PREFISSO_INCA",
    "VARIABILI_INCA",
    "GeometriaInnesto",
    "LettoreInca",
    "RaccordoInca",
    "RaccordoIncaError",
    "ancore_inca",
    "applica_metodo",
    "bersagli_inca",
    "carica_raccordo",
    "chiave_inca",
    "denormalizza_inca",
    "geometria_innesto",
    "impronta_file",
    "ingresso_inca",
    "n_canali_inca",
    "normalizza_inca",
    "salva_raccordo",
    "statici_inca",
]
