"""ERA5 globale a 2 gradi come terza griglia di token (todo A27): lettura e ingresso della rete.

Lo store di `scripts/scarica_era5_globale.py` ha 16 campi a 6 ore sugli slot dello store
regionale (91 latitudini da 90 a -90, 180 longitudini da -180 a 178), `scritto` = 1 negli slot
gia' scritti e la maschera `riquadro_h` del dominio di H, dove i campi che lo store regionale ha
gia' valgono 0. Una finestra con uno slot non scritto o oltre la fine dello store non si legge:
lo scarico va per anni e uno slot vuoto si leggerebbe come un campo di zeri.

L'ingresso della rete (`ingresso_era5_globale`) ha per campo gli slot normalizzati con
statistiche proprie (`statistiche_era5_globale`: sugli slot d'addestramento e, per i campi
azzerati nel riquadro, fuori dal riquadro), 0 nel riquadro per quei campi, poi la maschera del
riquadro e seno e coseno della latitudine. Le statistiche stanno in `NormStats` accanto alle
regionali, col prefisso `globale_`, e viaggiano col checkpoint.

Uso:
    lettore = LettoreEra5Globale(Path("datasets/era5_globale_2p0.zarr"), tempi_regionali=tempi)
    stats = unisci_statistiche(stats, statistiche_era5_globale(lettore, slot_di_addestramento))
    ingresso = ingresso_era5_globale(lettore.finestra(inizio, 21), stats, lettore.riquadro)

Lo stesso lettore legge lo store delle analisi IFS a 2 gradi (`Config.ifs_globale_path`, stesso
formato e stessi slot), che con ingressi IFS sostituisce l'ERA5 globale (`LettoreIngressiIfs`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dwf.data.features import NormStats, compute_norm_stats, ritenta_se_bloccato
from dwf.data.inca import geometria_innesto
from dwf.data.ingressi_ifs import VARIABILE_SCRITTO

# Campi dello store, nell'ordine di `scripts/scarica_era5_globale.py`.
CAMPI_ERA5_GLOBALE = (
    "u250",
    "v250",
    "z250",
    "u500",
    "v500",
    "z500",
    "t500",
    "u850",
    "v850",
    "z850",
    "t850",
    "msl",
    "t2m",
    "tcwv",
    "u10",
    "v10",
)
# Quelli che lo store regionale ha gia': dentro il riquadro di H valgono 0.
CAMPI_AZZERATI_NEL_RIQUADRO = (
    "z500",
    "t500",
    "u850",
    "v850",
    "t850",
    "msl",
    "t2m",
    "tcwv",
    "u10",
    "v10",
)
VARIABILE_RIQUADRO = "riquadro_h"
LATITUDINI_ERA5_GLOBALE = np.linspace(90.0, -90.0, 91)
LONGITUDINI_ERA5_GLOBALE = np.arange(-180.0, 180.0, 2.0)
STATICI_ERA5_GLOBALE = ("riquadro_h", "seno_latitudine", "coseno_latitudine")
PREFISSO_STATISTICHE = "globale_"
# Chiave del campione: l'ingresso `(canali, lat, lon)` della griglia globale.
KEY_ERA5_GLOBALE = "era5_globale"


class Era5GlobaleError(RuntimeError):
    """Store globale assente, incompleto per le finestre chieste o non allineato."""


def nome_statistica(campo: str) -> str:
    """Nome di un campo globale in `NormStats`, distinto dalla variabile regionale omonima."""
    return f"{PREFISSO_STATISTICHE}{campo}"


def n_canali_era5_globale(input_slots: int) -> int:
    """Canali dell'ingresso globale: i campi per slot d'ingresso, poi gli statici."""
    return len(CAMPI_ERA5_GLOBALE) * input_slots + len(STATICI_ERA5_GLOBALE)


def geometria_era5_globale(
    *, north: float, west: float, grid: float
) -> tuple[np.ndarray, np.ndarray]:
    """Righe e colonne `(lat, lon)` delle celle globali sulla griglia regolare della regione."""
    latitudini, longitudini = np.meshgrid(
        LATITUDINI_ERA5_GLOBALE, LONGITUDINI_ERA5_GLOBALE, indexing="ij"
    )
    geometria = geometria_innesto(latitudini, longitudini, north=north, west=west, grid=grid)
    return geometria.righe, geometria.colonne


class LettoreEra5Globale:
    """Finestre di uno store globale a 2 gradi (ERA5, o analisi IFS nello stesso formato) sugli
    slot dello store regionale.

    Con `tempi_regionali` (i `valid_time` dello store regionale) controlla che gli slot comuni
    coincidano: lo store globale nasce con l'asse di quello regionale, che poi puo' allungarsi;
    `tempi` e' l'asse dello store. `scritto` si legge all'apertura: uno slot scritto dopo resta
    non scritto per questo lettore.
    """

    def __init__(self, store: Any, *, tempi_regionali: np.ndarray | None = None) -> None:
        # Percorso o store zarr gia' aperto (in memoria nei test).
        self._store_origine = Path(store) if isinstance(store, str) else store
        self._tempi_regionali = (
            None if tempi_regionali is None else np.asarray(tempi_regionali, "datetime64[ns]")
        )
        self._apri()

    def _apri(self) -> None:
        import xarray as xr

        origine = self._store_origine
        if isinstance(origine, Path) and not origine.exists():
            raise Era5GlobaleError(f"Store globale a 2 gradi assente: {origine}")
        self._store = xr.open_zarr(origine, consolidated=True, chunks=None)
        richieste = (*CAMPI_ERA5_GLOBALE, VARIABILE_SCRITTO, VARIABILE_RIQUADRO, "valid_time")
        mancanti = [nome for nome in richieste if nome not in self._store]
        if mancanti:
            raise Era5GlobaleError(f"Mancano nello store ERA5 globale: {mancanti}")
        latitudini = np.asarray(self._store["latitude"].values, dtype=np.float64)
        longitudini = np.asarray(self._store["longitude"].values, dtype=np.float64)
        if latitudini.shape != LATITUDINI_ERA5_GLOBALE.shape or longitudini.shape != (
            LONGITUDINI_ERA5_GLOBALE.shape
        ):
            raise Era5GlobaleError(
                f"Reticolo ERA5 globale {latitudini.size} x {longitudini.size}, atteso 91 x 180"
            )
        if not (
            np.allclose(latitudini, LATITUDINI_ERA5_GLOBALE)
            and np.allclose(longitudini, LONGITUDINI_ERA5_GLOBALE)
        ):
            raise Era5GlobaleError("Reticolo ERA5 globale diverso da quello a 2 gradi atteso")
        tempi = np.asarray(self._store["valid_time"].values, "datetime64[ns]")
        if self._tempi_regionali is not None:
            comuni = min(tempi.size, self._tempi_regionali.size)
            if not comuni or not np.array_equal(tempi[:comuni], self._tempi_regionali[:comuni]):
                raise Era5GlobaleError(
                    "Lo store globale a 2 gradi non e' sugli slot di quello regionale"
                )
        self.tempi = tempi
        self.scritti = np.asarray(self._store[VARIABILE_SCRITTO].values) == 1
        self.riquadro = np.asarray(self._store[VARIABILE_RIQUADRO].values) == 1

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_store_origine": self._store_origine,
            "_tempi_regionali": self._tempi_regionali,
        }

    def __setstate__(self, stato: dict[str, Any]) -> None:
        self.__dict__.update(stato)
        self._apri()

    def inizi_non_scritti(self, inizi: Sequence[int], lunghezza: int) -> list[int]:
        """Gli inizi di finestre di `lunghezza` slot con uno slot non scritto o oltre lo store."""
        inizi_array = np.asarray(inizi, dtype=np.int64)
        fine = inizi_array + int(lunghezza)
        dentro = (inizi_array >= 0) & (fine <= self.scritti.size)
        cumulati = np.concatenate([[0], np.cumsum(self.scritti, dtype=np.int64)])
        complete = np.zeros(inizi_array.shape, dtype=bool)
        complete[dentro] = cumulati[fine[dentro]] - cumulati[inizi_array[dentro]] == int(lunghezza)
        return [int(inizio) for inizio in inizi_array[~complete]]

    @ritenta_se_bloccato
    def finestra(self, inizio: int, lunghezza: int) -> dict[str, np.ndarray]:
        """`(slot, lat, lon)` float32 nelle unita' dello store per gli slot
        `[inizio, inizio + lunghezza)`; errore se uno non e' scritto."""
        if self.inizi_non_scritti([inizio], lunghezza):
            raise Era5GlobaleError(
                f"Slot ERA5 globali non scritti fra {inizio} e {inizio + lunghezza - 1}: "
                "lo store e' incompleto per questa finestra"
            )
        fetta = slice(inizio, inizio + lunghezza)
        valori = {
            campo: np.asarray(self._store[campo].isel(slot=fetta).values, dtype=np.float32)
            for campo in CAMPI_ERA5_GLOBALE
        }
        for campo, campo_valori in valori.items():
            if not np.isfinite(campo_valori).all():
                raise Era5GlobaleError(f"{campo}: valori non finiti dallo slot {inizio}")
        return valori

    @ritenta_se_bloccato
    def read_slots(
        self, slot_indices: Sequence[int], variables: Iterable[str]
    ) -> dict[str, np.ndarray]:
        """Interfaccia di `SlotReader` per `compute_norm_stats`: per nome di statistica i campi
        negli slot dati, NaN nel riquadro per quelli che li' valgono 0."""
        indici = np.asarray(slot_indices, dtype=np.int64)
        if indici.size and self.inizi_non_scritti(indici.tolist(), 1):
            raise Era5GlobaleError("Statistiche ERA5 globali chieste su slot non scritti")
        letti = {}
        for nome in variables:
            campo = nome.removeprefix(PREFISSO_STATISTICHE)
            if campo == nome or campo not in CAMPI_ERA5_GLOBALE:
                raise Era5GlobaleError(f"Statistica ERA5 globale sconosciuta: {nome!r}")
            valori = np.asarray(self._store[campo].isel(slot=indici).values, dtype=np.float32)
            if campo in CAMPI_AZZERATI_NEL_RIQUADRO:
                valori[:, self.riquadro] = np.nan
            letti[nome] = valori
        return letti


def statistiche_era5_globale(lettore: LettoreEra5Globale, slot: Sequence[int]) -> NormStats:
    """Media e deviazione dei campi globali sugli slot dati (di addestramento), per nome di
    statistica; i campi azzerati nel riquadro contano solo fuori. Il lettore fa da `SlotReader`."""
    return compute_norm_stats(
        lettore,  # type: ignore[arg-type]
        [nome_statistica(campo) for campo in CAMPI_ERA5_GLOBALE],
        list(slot),
        split_name="train",
    )


def unisci_statistiche(regionali: NormStats, globali: NormStats) -> NormStats:
    """Statistiche regionali e globali in un solo `NormStats`, come le salva il checkpoint."""
    doppie = sorted(set(regionali.mean) & set(globali.mean))
    if doppie:
        raise Era5GlobaleError(f"Statistiche presenti due volte: {doppie}")
    return NormStats(
        mean={**regionali.mean, **globali.mean},
        std={**regionali.std, **globali.std},
        transform={**regionali.transform, **globali.transform},
        scale={**regionali.scale, **globali.scale},
        computed_on_split=regionali.computed_on_split,
    )


def statici_era5_globale(riquadro: np.ndarray) -> np.ndarray:
    """`(3, lat, lon)` in quest'ordine: `STATICI_ERA5_GLOBALE`."""
    latitudini = np.radians(LATITUDINI_ERA5_GLOBALE)[:, None]
    forma = np.shape(riquadro)
    return np.stack(
        [
            np.asarray(riquadro, dtype=np.float32),
            np.broadcast_to(np.sin(latitudini), forma),
            np.broadcast_to(np.cos(latitudini), forma),
        ]
    ).astype(np.float32)


def ingresso_era5_globale(
    valori: Mapping[str, np.ndarray], stats: NormStats, riquadro: np.ndarray
) -> np.ndarray:
    """`(n_canali_era5_globale, lat, lon)`: per campo gli slot normalizzati, 0 nel riquadro per i
    campi che li' valgono 0, poi `statici_era5_globale`."""
    canali = []
    for campo in CAMPI_ERA5_GLOBALE:
        normalizzato = np.asarray(stats.normalize(nome_statistica(campo), valori[campo]))
        if campo in CAMPI_AZZERATI_NEL_RIQUADRO:
            normalizzato = np.where(riquadro, 0.0, normalizzato)
        canali.append(normalizzato.astype(np.float32, copy=False))
    canali.append(statici_era5_globale(riquadro))
    return np.concatenate(canali).astype(np.float32, copy=False)


__all__ = [
    "CAMPI_AZZERATI_NEL_RIQUADRO",
    "CAMPI_ERA5_GLOBALE",
    "KEY_ERA5_GLOBALE",
    "LATITUDINI_ERA5_GLOBALE",
    "LONGITUDINI_ERA5_GLOBALE",
    "PREFISSO_STATISTICHE",
    "STATICI_ERA5_GLOBALE",
    "VARIABILE_RIQUADRO",
    "Era5GlobaleError",
    "LettoreEra5Globale",
    "geometria_era5_globale",
    "ingresso_era5_globale",
    "n_canali_era5_globale",
    "nome_statistica",
    "statici_era5_globale",
    "statistiche_era5_globale",
    "unisci_statistiche",
]
