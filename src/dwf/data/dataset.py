"""Dataset torch che serve finestre di input e target dallo store Zarr.

Il campionamento e' guidato da `folds.parquet`, che e' l'unica fonte autorevole di
quali finestre siano ammesse in ciascun fold e split: una finestra e' ammessa solo se
tutti i suoi slot sono stati ingeriti e non contengono valori non finiti.

Una misura ha guidato il disegno. Leggere un ritaglio da Zarr costa quanto leggere il
dominio intero (0,215 s contro 0,230 s per 30 slot), perche' i chunk coprono tutto lo
spazio e vanno comunque decompressi; suddividerli spazialmente peggiora le cose,
perche' l'overhead per chunk supera i byte risparmiati. La conseguenza e' che il costo
di lettura va **ammortizzato**: una finestra letta una volta serve piu' ritagli, e la
cache tiene le finestre usate di recente.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, Sampler, get_worker_info

from dwf.data.era5_globale import KEY_ERA5_GLOBALE, LettoreEra5Globale, ingresso_era5_globale
from dwf.data.features import (
    ELEVATION_VARIABLE,
    GROUP_COAST,
    GROUP_STATE,
    IMERG_VARIABLE,
    LAND_SEA_VARIABLE,
    NUVOLE_VARIABLE,
    STAZIONI_T2M,
    STAZIONI_TP,
    WIND_SPEED,
    FeatureError,
    InputLayout,
    NormStats,
    build_input_tensor,
    coast_distance_channel,
    ritenta_se_bloccato,
    to_working_units,
    token_stazioni,
)
from dwf.data.inca import (
    KEY_INCA,
    PREFISSO_INCA,
    GeometriaInnesto,
    LettoreInca,
    ancore_inca,
    bersagli_inca,
    chiave_inca,
    geometria_innesto,
    ingresso_inca,
    statici_inca,
)
from dwf.data.neve_satellite import GIORNI_INDIETRO, ultimo_sereno
from dwf.data.stazioni_ingresso import (
    VARIABILI_STORE,
    campi_densi,
    celle_dello_store,
    metadati_stazioni,
)
from dwf.data.topography import descrittori
from dwf.models.heads import PREFISSO_SOGLIA
from dwf.models.losses import KEY_SPATIAL_WEIGHT
from dwf.slots import diurnal_reference_index
from dwf.tables import FOLDS, SLOTS, read_table
from dwf.weighting import spatial_weight

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from dwf.config import Config
    from dwf.data.ingressi_ifs import CorrezioneMensileIfs, LettoreDifferenzeIfs

# Chiavi dei tensori restituiti, cosi' che loss e valutazione non usino stringhe libere.
KEY_FEATURES = "features"
KEY_SLOT = "start_slot"
# Token delle stazioni puntuali `(stazione, caratteristica)`, secondo ingresso della rete.
KEY_STAZIONI = "stazioni_punti"
# Prefisso delle chiavi che portano il riferimento diurno usato per l'ancoraggio.
KEY_BASELINE_PREFIX = "baseline_"

# Separa il generatore dell'aumento con le differenze IFS da `_rng`, seminato col solo seme.
SEME_DIFFERENZE_IFS = 7
# Idem per lo spegnimento casuale delle stazioni.
SEME_STAZIONI_SPENTE = 11
# Celle di stazione e stazioni puntuali si spengono col seme qui sopra (per indice con lo stesso
# generatore, che avanza); col generatore del campione questa etichetta separa le celle.
ETICHETTA_CELLE_SPENTE = 1
# Generatore proprio dello spegnimento di INCA, per non spostare le estrazioni delle stazioni.
SEME_INCA_SPENTA = 13
# Con la chiave del campionatore (`ChiaveCampione`) anche ritaglio, slot IMERG nascosti e ritardo
# della neve hanno un generatore per campione; letti per indice vengono da `_rng`.
SEME_RITAGLIO = 3
SEME_IMERG_NASCOSTI = 5
SEME_RITARDO_NEVE = 19

# Nome dello split che raccoglie il periodo tenuto fuori dall'addestramento. Non compare
# in `folds.parquet` perche' non appartiene ad alcun fold: e' lo stesso per tutti.
HOLDOUT_SPLIT = "holdout"


class DatasetError(RuntimeError):
    """Errore nella costruzione dei campioni."""


# Nelle maschere Meteosat il bordo del disco e i dati assenti sono una classe a parte: sotto
# questa quota di pixel osservati la nuvolosita' della cella e' ignota.
OSSERVATE_MINIME = 0.5
CLASSI_OSSERVATE = ("sereno_acqua", "sereno_terra", "nuvola")


def frazione_nuvolosa(quote: np.ndarray, osservato: np.ndarray) -> np.ndarray:
    """Frazione nuvolosa `(slot, H, W)` da quote `(slot, 3, H, W)` in 255-esimi, nell'ordine
    di `CLASSI_OSSERVATE`; NaN negli slot non scaricati e nelle celle poco osservate."""
    quote = quote.astype(np.float32)
    quote /= 255.0
    osservate = quote.sum(axis=1)
    nota = (np.asarray(osservato)[:, None, None] > 0) & (osservate >= OSSERVATE_MINIME)
    return np.where(nota, quote[:, 2] / np.maximum(osservate, 1e-6), np.nan).astype(
        np.float32, copy=False
    )


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Come si costruisce il target di una variabile a partire dai valori grezzi."""

    name: str
    head: str
    threshold: float | None
    reference: str | None
    soglie_24h_mm: tuple[float, ...] = ()
    slot_per_giorno: int = 4


def target_specs(config: Config) -> tuple[TargetSpec, ...]:
    return tuple(
        TargetSpec(
            name=target.name,
            head=target.head,
            threshold=target.threshold,
            reference=target.reference,
            soglie_24h_mm=tuple(target.soglie_24h_mm or ()),
            slot_per_giorno=config.time.slots_per_day,
        )
        for target in config.targets
    )


# --------------------------------------------------------------------------- #
# Lettura dallo store
# --------------------------------------------------------------------------- #


class ZarrWindowReader:
    """Legge finestre di slot dallo store, tenendo in cache le piu' recenti.

    La cache e' indispensabile: senza, ogni ritaglio pagherebbe per intero la
    decompressione dell'intera finestra spaziale.
    """

    def __init__(
        self,
        zarr_path: Any,
        variables: Sequence[str],
        *,
        cache_size: int = 2,
        static_path: Any | None = None,
        static_variables: Sequence[str] = (),
        imerg_path: Any | None = None,
        nuvole_path: Any | None = None,
        neve_path: Any | None = None,
        stazioni_path: Any | None = None,
        stazioni_punti_path: Any | None = None,
        inca_path: Any | None = None,
        inca_v2_path: Any | None = None,
        inca_raccordo_path: Any | None = None,
        era5_globale_path: Any | None = None,
    ) -> None:
        # Conservati per poter riaprire lo store dopo la serializzazione: senza di questi
        # il lettore non e' ricostruibile e i processi di caricamento non partono.
        self._zarr_path = zarr_path
        self._static_path = static_path
        self._static_variables = tuple(static_variables)
        self._imerg_path = imerg_path
        self._nuvole_path = nuvole_path
        self._neve_path = neve_path
        self._stazioni_path = stazioni_path
        self._stazioni_punti_path = stazioni_punti_path
        self._inca_paths = (inca_path, inca_v2_path, inca_raccordo_path)
        self._era5_globale_path = era5_globale_path
        self._variables = tuple(variables)
        self._apri_store()
        self._cache_size = max(1, cache_size)

    def _apri_store(self) -> None:
        """Apre lo store e ricostruisce cache, lock e istanti.

        Vive in un metodo a parte perche' serve due volte: alla costruzione e dopo la
        deserializzazione in un processo di caricamento.
        """
        import pandas as pd
        import xarray as xr

        # `chunks=None` esclude dask: le finestre sono piccole e il grafo di task, la coda
        # e il pool di thread costavano piu' della decompressione. Misurato su finestre da
        # 30 slot con ordine di lettura alternato: 0,526 s contro 0,272 s, valori identici.
        self._store = xr.open_zarr(self._zarr_path, consolidated=True, chunks=None)
        self._cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        self._order: list[tuple[int, int]] = []
        self._lock = threading.Lock()

        # Gli istanti si caricano una volta sola: leggerli dallo store a ogni campione
        # attraversa dask e costava 0,42 s per campione, cioe' quasi tutto il tempo di
        # costruzione del campione stesso.
        self._valid_time = pd.to_datetime(self._store.valid_time.values).to_pydatetime()

        self.static: dict[str, np.ndarray] = {}
        if self._static_path is not None and self._static_variables:
            statico = xr.open_zarr(self._static_path, consolidated=True, chunks=None)
            for nome in self._static_variables:
                if nome not in statico:
                    raise DatasetError(
                        f"Campo statico assente dallo store: {nome!r}. "
                        f"Disponibili: {sorted(statico.data_vars)}"
                    )
                self.static[nome] = np.asarray(statico[nome].values, dtype=np.float32)

        mancanti = [nome for nome in self._variables if nome not in self._store]
        if mancanti:
            raise DatasetError(
                f"Variabili assenti dallo store: {mancanti}. "
                f"Disponibili: {sorted(self._store.data_vars)}"
            )

        self._imerg = None
        if self._imerg_path is not None:
            imerg = xr.open_zarr(self._imerg_path, consolidated=True, chunks=None)
            tempi = pd.to_datetime(imerg.time.values)
            # Stesso passo di 6 ore e stessa origine: l'indice di slot vale per entrambi.
            if (
                len(tempi) < 2
                or tempi[0] != self._valid_time[0]
                or (tempi[1] - tempi[0] != pd.Timedelta(hours=6))
            ):
                raise DatasetError(
                    f"Lo store IMERG non e' allineato agli slot ERA5: inizia {tempi[0]}, "
                    f"ERA5 {self._valid_time[0]}"
                )
            self._imerg = imerg[IMERG_VARIABLE]

        self._nuvole = None
        if self._nuvole_path is not None:
            nuvole = xr.open_zarr(self._nuvole_path, consolidated=True, chunks=None)
            tempi = pd.to_datetime(nuvole.valid_time.values)
            if (
                len(tempi) < 2
                or tempi[0] != self._valid_time[0]
                or (tempi[1] - tempi[0] != pd.Timedelta(hours=6))
            ):
                raise DatasetError(
                    f"Lo store delle nuvole non e' allineato agli slot ERA5: inizia {tempi[0]}, "
                    f"ERA5 {self._valid_time[0]}"
                )
            classi = [str(nome) for nome in nuvole.classe.values]
            self._classi_nuvole = [classi.index(nome) for nome in CLASSI_OSSERVATE]
            self._nuvole = nuvole

        self._neve = None
        if self._neve_path is not None:
            if LAND_SEA_VARIABLE not in self.static:
                raise DatasetError(
                    f"La neve da satellite richiede il campo statico {LAND_SEA_VARIABLE!r}"
                )
            neve = xr.open_zarr(self._neve_path, consolidated=True, chunks=None)
            self._neve_primo = pd.Timestamp(neve.giorno.values[0]).date()
            self._neve_cache: dict[tuple[date, int], np.ndarray] = {}
            self._neve = neve

        self._stazioni = None
        if self._stazioni_path is not None:
            with xr.open_zarr(self._stazioni_path, consolidated=True, chunks=None) as stazioni:
                tempi = pd.to_datetime(stazioni.valid_time.values)
                if (
                    len(tempi) < 2
                    or tempi[0] != self._valid_time[0]
                    or (tempi[1] - tempi[0] != pd.Timedelta(hours=6))
                ):
                    raise DatasetError(
                        f"Lo store delle stazioni non e' allineato agli slot ERA5: inizia "
                        f"{tempi[0]}, ERA5 {self._valid_time[0]}"
                    )
                # Qualche decina di MB (slot x celle con stazioni): in memoria, gia' nelle unita'
                # di lavoro; i campi interi si costruiscono per finestra.
                self._stazioni = {
                    nome: np.asarray(stazioni[variabile].values, dtype=np.float32)
                    * np.float32(fattore)
                    for nome, (variabile, fattore) in VARIABILI_STORE.items()
                }
                self._stazioni_celle = (
                    np.asarray(stazioni["riga"].values),
                    np.asarray(stazioni["colonna"].values),
                )

        self._stazioni_punti = None
        if self._stazioni_punti_path is not None:
            with xr.open_zarr(self._stazioni_punti_path, consolidated=True, chunks=None) as punti:
                tempi = pd.to_datetime(punti.valid_time.values)
                if (
                    len(tempi) < 2
                    or tempi[0] != self._valid_time[0]
                    or (tempi[1] - tempi[0] != pd.Timedelta(hours=6))
                ):
                    raise DatasetError(
                        f"Lo store delle stazioni puntuali non e' allineato agli slot ERA5: "
                        f"inizia {tempi[0]}, ERA5 {self._valid_time[0]}"
                    )
                self._stazioni_punti = {
                    nome: np.asarray(punti[variabile].values, dtype=np.float32)
                    * np.float32(fattore)
                    for nome, (variabile, fattore) in VARIABILI_STORE.items()
                }
            self._metadati_punti = metadati_stazioni(
                celle_dello_store(self._stazioni_punti_path),
                self._store.latitude.values,
                self._store.longitude.values,
            )

        self._inca = None
        self._statici_inca: np.ndarray | None = None
        inca_path, inca_v2_path, inca_raccordo_path = self._inca_paths
        if inca_path is not None:
            self._inca = LettoreInca(inca_path, store_v2=inca_v2_path, raccordo=inca_raccordo_path)

        self._era5_globale = None
        if self._era5_globale_path is not None:
            self._era5_globale = LettoreEra5Globale(
                self._era5_globale_path, tempi_regionali=self._store.valid_time.values
            )

    def __getstate__(self) -> dict[str, Any]:
        """Cosa viaggia verso un processo di caricamento.

        Lo store aperto, il lock e la cache non sono serializzabili o non hanno senso
        altrove: su Windows i figli nascono per `spawn` e ricevono il lettore per pickle,
        quindi finche' questi campi partivano insieme al resto `num_workers > 0` non
        avviava alcun processo e falliva con "cannot pickle '_thread.lock' object".
        """
        stato = self.__dict__.copy()
        for campo in (
            "_store",
            "_lock",
            "_cache",
            "_order",
            "_valid_time",
            "static",
            "_imerg",
            "_nuvole",
            "_neve",
            "_neve_cache",
            "_stazioni",
            "_stazioni_celle",
            "_stazioni_punti",
            "_metadati_punti",
            "_inca",
            "_statici_inca",
            "_era5_globale",
        ):
            stato.pop(campo, None)
        return stato

    def __setstate__(self, stato: dict[str, Any]) -> None:
        self.__dict__.update(stato)
        self._apri_store()

    @property
    def latitudes(self) -> np.ndarray:
        return np.asarray(self._store.latitude.values, dtype=np.float32)

    @property
    def longitudes(self) -> np.ndarray:
        return np.asarray(self._store.longitude.values, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self._store.sizes["latitude"]), int(self._store.sizes["longitude"])

    def valid_time(self, slot_index: int) -> datetime:
        return self._valid_time[slot_index]

    @property
    def n_slots(self) -> int:
        return len(self._valid_time)

    def stazioni_punti(self, start: int, length: int) -> dict[str, np.ndarray]:
        """`STAZIONI_T2M` e `STAZIONI_TP` `(slot, stazione)` nelle unita' di lavoro; viste in sola
        lettura sull'array in memoria."""
        if self._stazioni_punti is None:
            raise DatasetError("Il lettore non ha lo store delle stazioni puntuali")
        if start + length > next(iter(self._stazioni_punti.values())).shape[0]:
            raise DatasetError(
                f"Lo store delle stazioni puntuali finisce prima della finestra "
                f"{start}-{start + length}"
            )
        return {
            nome: valori[start : start + length] for nome, valori in self._stazioni_punti.items()
        }

    @property
    def metadati_stazioni_punti(self) -> np.ndarray:
        """`(stazione, geometria + descrittori)` dei token (`metadati_stazioni`)."""
        if self._stazioni_punti is None:
            raise DatasetError("Il lettore non ha lo store delle stazioni puntuali")
        return self._metadati_punti

    def _lettore_inca(self) -> LettoreInca:
        if self._inca is None:
            raise DatasetError("Il lettore non ha lo store INCA")
        return self._inca

    @ritenta_se_bloccato
    def inca(self, start: int, length: int, variabili: Sequence[str]) -> dict[str, np.ndarray]:
        """Campi INCA `(slot, y, x)` nelle unita' dello store, NaN dove mancano."""
        return self._lettore_inca().finestra(start, length, variabili)

    @property
    def geometria_inca(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Righe e colonne dei pixel INCA su questa griglia e coseno della latitudine media."""
        lettore = self._lettore_inca()
        latitudini, longitudini = self.latitudes, self.longitudes
        geometria = geometria_innesto(
            lettore.lat,
            lettore.lon,
            north=float(latitudini[0]),
            west=float(longitudini[0]),
            grid=float(latitudini[0] - latitudini[1]),
        )
        return geometria.righe, geometria.colonne, float(np.cos(np.radians(lettore.lat.mean())))

    @property
    def statici_inca(self) -> np.ndarray:
        """`(2, y, x)` di `dwf.data.inca.statici_inca`, calcolati una volta."""
        if self._statici_inca is None:
            if ELEVATION_VARIABLE not in self.static:
                raise DatasetError(f"INCA richiede il campo statico {ELEVATION_VARIABLE!r}")
            righe, colonne, _ = self.geometria_inca
            self._statici_inca = statici_inca(
                self._lettore_inca().quota,
                GeometriaInnesto(righe, colonne),
                self.static[ELEVATION_VARIABLE],
            )
        return self._statici_inca

    @property
    def lettore_globale(self) -> LettoreEra5Globale:
        if self._era5_globale is None:
            raise DatasetError("Il lettore non ha lo store ERA5 globale")
        return self._era5_globale

    def campi_globali(self, start: int, length: int) -> dict[str, np.ndarray]:
        """Campi ERA5 globali `(slot, lat, lon)` nelle unita' dello store; errore se uno slot
        della finestra non e' ancora scritto."""
        return self.lettore_globale.finestra(start, length)

    @property
    def riquadro_globale(self) -> np.ndarray:
        """Celle globali `(lat, lon)` dentro il riquadro di H."""
        return self.lettore_globale.riquadro

    @ritenta_se_bloccato
    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        """Tutte le variabili sugli slot `[start, start + length)`, dominio intero."""
        chiave = (start, length)
        with self._lock:
            if chiave in self._cache:
                self._order.remove(chiave)
                self._order.append(chiave)
                return self._cache[chiave]

        finestra = {
            nome: to_working_units(
                nome,
                np.asarray(
                    self._store[nome].isel(slot=slice(start, start + length)).values,
                    dtype=np.float32,
                ),
            )
            for nome in self._variables
        }
        if self._imerg is not None:
            if start + length > self._imerg.sizes["time"]:
                raise DatasetError(
                    f"Lo store IMERG finisce prima della finestra {start}-{start + length}"
                )
            finestra[IMERG_VARIABLE] = np.asarray(
                self._imerg.isel(time=slice(start, start + length)).values, dtype=np.float32
            )
        if self._nuvole is not None:
            if start + length > self._nuvole.sizes["slot"]:
                raise DatasetError(
                    f"Lo store delle nuvole finisce prima della finestra {start}-{start + length}"
                )
            fetta = slice(start, start + length)
            finestra[NUVOLE_VARIABLE] = frazione_nuvolosa(
                np.asarray(self._nuvole["frazioni"].isel(slot=fetta).values)[
                    :, self._classi_nuvole
                ],
                self._nuvole["osservato"].isel(slot=fetta).values,
            )
        if self._stazioni is not None:
            righe, colonne = self._stazioni_celle
            for nome, valori in self._stazioni.items():
                if start + length > valori.shape[0]:
                    raise DatasetError(
                        "Lo store delle stazioni finisce prima della finestra "
                        f"{start}-{start + length}"
                    )
                finestra[nome] = campi_densi(
                    valori[start : start + length], righe, colonne, self.shape
                )

        with self._lock:
            self._cache[chiave] = finestra
            self._order.append(chiave)
            while len(self._order) > self._cache_size:
                vecchia = self._order.pop(0)
                self._cache.pop(vecchia, None)
        return finestra

    @ritenta_se_bloccato
    def neve_composita(self, giorno: date, ritardo: int) -> np.ndarray:
        """Canali della neve `(2, H, W)` per una finestra che finisce nel `giorno`, con l'ultimo
        giorno satellitare `ritardo` giorni prima (`neve_satellite.ultimo_sereno`)."""
        if self._neve is None:
            raise DatasetError("Il lettore non ha lo store della neve da satellite")
        chiave = (giorno, ritardo)
        with self._lock:
            if chiave in self._neve_cache:
                return self._neve_cache[chiave]
        fine = (giorno - self._neve_primo).days - ritardo + 1
        if fine > self._neve.sizes["giorno"]:
            raise DatasetError(
                f"Lo store della neve finisce prima del {giorno} (ritardo {ritardo})"
            )
        fetta = slice(max(0, fine - GIORNI_INDIETRO), fine)
        neve = np.asarray(self._neve["neve"].isel(giorno=fetta).values, dtype=np.float32) / 100.0
        sereno = (
            np.asarray(self._neve["sereno"].isel(giorno=fetta).values, dtype=np.float32) / 100.0
        )
        composita = ultimo_sereno(neve, sereno, self.static[LAND_SEA_VARIABLE], ritardo)
        with self._lock:
            self._neve_cache[chiave] = composita
            # Le finestre vicine condividono il giorno: bastano poche voci.
            while len(self._neve_cache) > 16:
                self._neve_cache.pop(next(iter(self._neve_cache)))
        return composita


# --------------------------------------------------------------------------- #
# Costruzione dei target
# --------------------------------------------------------------------------- #


def build_targets(
    specs: Sequence[TargetSpec],
    window: dict[str, np.ndarray],
    stats: NormStats,
) -> dict[str, torch.Tensor]:
    """Target e maschere per ciascuna testa, dai valori grezzi degli slot previsti.

    Le maschere esistono perche' non tutti i punti contribuiscono a tutte le loss: la
    quantita' di pioggia si addestra solo dove piove, e la frazione di neve solo dove
    c'e' precipitazione misurabile.
    """
    uscite: dict[str, torch.Tensor] = {}

    for spec in specs:
        if spec.name not in window:
            raise DatasetError(f"Manca la variabile target {spec.name!r} nella finestra")
        grezzi = window[spec.name]

        if spec.head == "gaussian":
            # Normalizzato: la NLL gaussiana su kelvin grezzi avrebbe gradienti
            # sbilanciati rispetto alle altre teste.
            uscite[f"target_{spec.name}"] = torch.from_numpy(
                np.ascontiguousarray(stats.normalize(spec.name, grezzi))
            )

        elif spec.head == "hurdle":
            if spec.threshold is None:
                raise DatasetError(f"target {spec.name!r}: soglia mancante")
            occorrenza = (grezzi > spec.threshold).astype(np.float32)
            uscite[f"target_{spec.name}_occurrence"] = torch.from_numpy(
                np.ascontiguousarray(occorrenza)
            )
            uscite[f"target_{spec.name}_amount"] = torch.from_numpy(
                np.ascontiguousarray(stats.normalize(spec.name, grezzi))
            )
            uscite[f"mask_{spec.name}_amount"] = torch.from_numpy(np.ascontiguousarray(occorrenza))

        elif spec.head == "fraction_of":
            if spec.reference is None:
                raise DatasetError(f"target {spec.name!r}: riferimento mancante")
            riferimento = window[spec.reference]
            soglia = _reference_threshold(specs, spec.reference)
            valido = riferimento > soglia
            # Il rapporto e' definito solo dove il riferimento e' misurabile; altrove
            # dividerebbe per un valore dominato dal rumore di quantizzazione.
            frazione = np.zeros_like(riferimento, dtype=np.float32)
            np.divide(grezzi, riferimento, out=frazione, where=valido)
            # I GRIB impacchettano `tp` e `sf` su griglie di quantizzazione diverse,
            # quindi il rapporto puo' superare 1 di un passo di quantizzazione. Il
            # clip non altera i dati archiviati: vincola solo il bersaglio a restare
            # una frazione.
            np.clip(frazione, 0.0, 1.0, out=frazione)
            uscite[f"target_{spec.name}_fraction"] = torch.from_numpy(
                np.ascontiguousarray(frazione)
            )
            uscite[f"mask_{spec.name}_fraction"] = torch.from_numpy(
                np.ascontiguousarray(valido.astype(np.float32))
            )
            if spec.soglie_24h_mm:
                uscite.update(_bersagli_soglie_24h(spec, riferimento * frazione))
        else:  # pragma: no cover - le teste ammesse sono validate in configurazione
            raise DatasetError(f"Testa non supportata: {spec.head!r}")

    return uscite


def _bersagli_soglie_24h(spec: TargetSpec, swe_m: np.ndarray) -> dict[str, torch.Tensor]:
    """Superamento delle soglie di SWE fresca sulle 24 h che finiscono a ogni scadenza.

    `swe_m` e' (scadenza, lat, lon) in metri per slot, definita come in valutazione
    (`tp` x frazione di neve). Le prime `slot_per_giorno - 1` scadenze non hanno 24 h
    previste alle spalle e restano fuori dalla maschera.
    """
    giorno = spec.slot_per_giorno
    somme_mm = np.zeros_like(swe_m, dtype=np.float32)
    for scadenza in range(giorno - 1, swe_m.shape[0]):
        somme_mm[scadenza] = 1000.0 * swe_m[scadenza - giorno + 1 : scadenza + 1].sum(axis=0)
    maschera = np.zeros_like(somme_mm)
    maschera[giorno - 1 :] = np.isfinite(somme_mm[giorno - 1 :])
    uscite = {f"mask_{spec.name}_soglie": torch.from_numpy(np.ascontiguousarray(maschera))}
    for indice, soglia in enumerate(spec.soglie_24h_mm):
        uscite[f"target_{spec.name}_{PREFISSO_SOGLIA}{indice}"] = torch.from_numpy(
            np.ascontiguousarray((somme_mm >= soglia).astype(np.float32))
        )
    return uscite


def diurnal_baselines(
    config: Config, stats: NormStats, window: dict[str, np.ndarray]
) -> dict[str, torch.Tensor]:
    """Riferimento diurno normalizzato per ogni testa gaussiana, scadenza per scadenza.

    E' l'osservazione piu' recente alla stessa ora del giorno del bersaglio: la rete vi
    somma sopra la propria uscita e impara quindi soltanto lo scarto. Serve la sola
    parte osservata della finestra, quindi la funzione va bene sia in addestramento sia
    in inferenza, dove il futuro non esiste.

    Con `model.ancora_solo_ingressi` i bersagli tolti dagli ingressi hanno riferimento nullo
    (la media di addestramento) e non vengono letti dalla finestra.
    """
    if not config.model.anchor_diurnal:
        return {}
    slot_al_giorno = config.time.slots_per_day
    input_slots = config.windows.input_slots
    indici = [
        diurnal_reference_index(scadenza, input_slots, slot_al_giorno)
        for scadenza in range(config.windows.output_slots)
    ]
    ampiezza_occorrenza = float(getattr(config.model, "occurrence_anchor_logit", 0.0))
    senza_ancora = (
        set(config.features.exclude_input_variables)
        if getattr(config.model, "ancora_solo_ingressi", False)
        else set()
    )
    riferimenti: dict[str, torch.Tensor] = {}
    for spec in target_specs(config):
        occorrenza_ancorata = (
            spec.head == "hurdle" and ampiezza_occorrenza > 0.0 and spec.threshold is not None
        )
        if spec.name in senza_ancora:
            if spec.head == "gaussian" or occorrenza_ancorata:
                # Dalla finestra serve solo la forma spaziale, non il campo escluso.
                forma = next(iter(window.values())).shape[-2:]
                riferimenti[spec.name] = torch.zeros((len(indici), *forma), dtype=torch.float32)
            continue
        if spec.name not in window:
            if spec.head == "gaussian":
                raise DatasetError(f"Manca la variabile {spec.name!r} per l'ancoraggio")
            continue
        if spec.head == "gaussian":
            valori = stats.normalize(spec.name, window[spec.name][indici])
            riferimenti[spec.name] = torch.from_numpy(np.ascontiguousarray(valori))
        elif occorrenza_ancorata:
            # Lo scarto viaggia gia' in logit: chi lo somma non deve sapere come e'
            # stato costruito, e l'ampiezza resta un solo numero in configurazione.
            # +ampiezza dove ieri alla stessa ora pioveva, -ampiezza dove non pioveva.
            occorrenza = (window[spec.name][indici] > spec.threshold).astype(np.float32)
            scarto = ampiezza_occorrenza * (2.0 * occorrenza - 1.0)
            riferimenti[spec.name] = torch.from_numpy(np.ascontiguousarray(scarto))
    return riferimenti


def split_baselines(
    batch: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Separa i bersagli dai riferimenti di ancoraggio dentro un batch.

    I riferimenti viaggiano nel campione perche' dipendono dalla finestra, ma non sono
    bersagli: passarli alla loss la farebbe lamentare di chiavi sconosciute.
    """
    bersagli: dict[str, torch.Tensor] = {}
    riferimenti: dict[str, torch.Tensor] = {}
    for chiave, valore in batch.items():
        if chiave in (KEY_FEATURES, KEY_SLOT, KEY_STAZIONI, KEY_INCA, KEY_ERA5_GLOBALE):
            continue
        # Bersagli e ancore delle uscite a 1 km vanno alla perdita dell'innesto, non a questa.
        if chiave.startswith(PREFISSO_INCA):
            continue
        if chiave.startswith(KEY_BASELINE_PREFIX):
            riferimenti[chiave[len(KEY_BASELINE_PREFIX) :]] = valore
        else:
            bersagli[chiave] = valore
    return bersagli, riferimenti


def _reference_threshold(specs: Sequence[TargetSpec], reference: str) -> float:
    for spec in specs:
        if spec.name == reference and spec.threshold is not None:
            return spec.threshold
    raise DatasetError(
        f"La variabile di riferimento {reference!r} non dichiara una soglia: "
        f"senza soglia il rapporto sarebbe dominato dal rumore vicino allo zero"
    )


# --------------------------------------------------------------------------- #
# Indice dei campioni
# --------------------------------------------------------------------------- #


def usable_mask(config: Config) -> np.ndarray:
    """Quali slot sono davvero nello store, letti dal catalogo."""
    catalogo = read_table(SLOTS, config.tables_dir).sort("slot_index")
    return catalogo.get_column("usable").to_numpy().astype(bool)


def split_bounds(config: Config, fold: int, split: str) -> tuple[int, int] | None:
    """Estremi del blocco, come intervallo semiaperto ``[inizio, fine)``.

    I confini appartengono alla partizione temporale e non dipendono dalla finestra:
    sono l'unico dato di `folds.parquet` che resta valido anche cambiando
    `input_slots`.
    """
    tabella = read_table(FOLDS, config.tables_dir)
    selezione = tabella.filter((pl.col("fold") == fold) & (pl.col("split") == split))
    if not selezione.height:
        return None
    estremi = selezione.select(
        pl.col("slot_index").min().alias("min"), pl.col("slot_index").max().alias("max")
    ).row(0)
    return int(estremi[0]), int(estremi[1]) + 1


def holdout_mask(config: Config) -> np.ndarray | None:
    """Quali slot cadono nel periodo escluso, o None se non e' stato dichiarato.

    Il confronto avviene su `valid_time` e non sugli indici, perche' gli indici cambiano
    significato appena si ingeriscono altri mesi: un periodo espresso in slot indicherebbe
    date diverse dopo ogni ingestione, cioe' proteggerebbe il periodo sbagliato.
    """
    if config.split.holdout_start is None or config.split.holdout_end is None:
        return None

    catalogo = read_table(SLOTS, config.tables_dir).sort("slot_index")
    istanti = catalogo.get_column("valid_time").dt.date().to_numpy()
    inizio = date.fromisoformat(config.split.holdout_start)
    fine = date.fromisoformat(config.split.holdout_end)
    return (istanti >= inizio) & (istanti <= fine)


def sample_starts(config: Config, fold: int, split: str) -> list[int]:
    """Slot iniziali ammessi per un fold e uno split, alla finestra **corrente**.

    Gli inizi non vengono letti da `folds.parquet` ma rienumerati dai confini del
    blocco. La colonna `is_sample_start` e' calcolata una volta sola, con la finestra
    in vigore al momento dell'ingestione, e resta congelata: riusarla con una finestra
    diversa produce due errori opposti e silenziosi.

    Con una finestra piu' **corta** si perdono inizi che il blocco consentirebbe,
    perche' nessuno li ha mai marcati: l'impostazione viene misurata con meno dati di
    quelli che le spettano. Con una finestra piu' **lunga** si tengono inizi la cui
    coda esce dal blocco e finisce nell'intervallo cuscinetto, o oltre: quei campioni
    non dovrebbero esistere, e avvicinano i bersagli di addestramento al blocco
    successivo proprio dove il cuscinetto serviva a separarli.

    Rienumerare costa una scansione e rende il conteggio corretto per costruzione.
    """
    utilizzabili = usable_mask(config)
    finestra = config.windows.input_slots + config.windows.output_slots
    escluso = holdout_mask(config)

    if split == HOLDOUT_SPLIT:
        if escluso is None:
            raise DatasetError(
                "Chiesto lo split del periodo escluso senza aver dichiarato "
                "split.holdout_start e split.holdout_end"
            )
        # Il periodo escluso non appartiene a un fold: e' lo stesso per tutti, e si
        # pretende che la finestra vi stia dentro per intero, altrimenti il modello
        # verrebbe giudicato anche su istanti che ha visto in addestramento.
        return [
            inizio
            for inizio in range(0, utilizzabili.size - finestra + 1)
            if bool(utilizzabili[inizio : inizio + finestra].all())
            and bool(escluso[inizio : inizio + finestra].all())
        ]

    confini = split_bounds(config, fold, split)
    if confini is None:
        return []
    inizio_blocco, fine_blocco = confini

    ultimo_inizio = min(fine_blocco, utilizzabili.size) - finestra
    return [
        inizio
        for inizio in range(inizio_blocco, ultimo_inizio + 1)
        if bool(utilizzabili[inizio : inizio + finestra].all())
        # Basta *sfiorare* il periodo escluso perche' la finestra sia inammissibile: se
        # ne toccasse anche un solo slot, quell'istante entrerebbe nell'addestramento e
        # nelle statistiche di normalizzazione, e la misura sul periodo non sarebbe piu'
        # una misura su dati mai visti.
        and (escluso is None or not bool(escluso[inizio : inizio + finestra].any()))
    ]


def data_fingerprint(config: Config, fold: int) -> dict[str, object]:
    """Su quali dati e' stato addestrato un modello, in forma confrontabile.

    Ingerire altri mesi riscrive `slots.parquet` e `folds.parquet`: gli stessi indici
    numerici passano a indicare istanti diversi e i confini fra addestramento,
    validazione e test si spostano. Un checkpoint precedente continuerebbe a caricarsi
    senza lamentarsi, e la sua valutazione girerebbe su finestre che al momento
    dell'addestramento stavano dall'altra parte del confine. Nessun errore visibile, un
    risultato falso e ottimista.

    Registrare qui la forma dei dati permette di accorgersene dopo, confrontando questa
    impronta con quella del momento.
    """
    utilizzabili = usable_mask(config)
    impronta: dict[str, object] = {
        "input_slots": int(config.windows.input_slots),
        "output_slots": int(config.windows.output_slots),
        "slot_utilizzabili": int(utilizzabili.sum()),
        "slot_catalogati": int(utilizzabili.size),
    }
    for split in ("train", "val", "test"):
        inizi = sample_starts(config, fold, split)
        impronta[split] = {
            "finestre": len(inizi),
            "primo": int(inizi[0]) if inizi else None,
            "ultimo": int(inizi[-1]) if inizi else None,
        }
    return impronta


def confronta_impronte(
    registrata: dict[str, object] | None, corrente: dict[str, object]
) -> list[str]:
    """Differenze fra i dati di addestramento e quelli attuali.

    Un elenco vuoto significa che i due insiemi coincidono. L'assenza dell'impronta non
    e' assenza di differenze: viene detta a parte, perche' un checkpoint che non
    dichiara la propria origine resta non verificato.
    """
    if not registrata:
        return [
            "Il checkpoint non dichiara su quali dati e' stato addestrato: e' stato "
            "salvato prima che l'impronta venisse registrata. Non si puo' verificare "
            "che i confini dei fold siano ancora quelli."
        ]

    differenze: list[str] = []
    for chiave, etichetta in (
        ("input_slots", "slot in ingresso"),
        ("output_slots", "slot in uscita"),
        ("slot_utilizzabili", "slot utilizzabili nello store"),
        ("slot_catalogati", "slot catalogati"),
    ):
        prima, adesso = registrata.get(chiave), corrente.get(chiave)
        if prima != adesso:
            differenze.append(f"{etichetta}: {prima} all'addestramento, {adesso} adesso")

    for split in ("train", "val", "test"):
        prima = registrata.get(split) or {}
        adesso = corrente.get(split) or {}
        if not isinstance(prima, dict) or not isinstance(adesso, dict):
            continue
        if prima.get("primo") != adesso.get("primo") or prima.get("ultimo") != adesso.get("ultimo"):
            differenze.append(
                f"confini di {split}: {prima.get('primo')}-{prima.get('ultimo')} "
                f"all'addestramento, {adesso.get('primo')}-{adesso.get('ultimo')} adesso"
            )
        elif prima.get("finestre") != adesso.get("finestre"):
            differenze.append(
                f"finestre di {split}: {prima.get('finestre')} all'addestramento, "
                f"{adesso.get('finestre')} adesso"
            )
    return differenze


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


def _richiedi_finiti(tensori: dict[str, torch.Tensor], inizio: int, istante: datetime) -> None:
    """Errore che nomina i tensori del campione con valori non finiti, e il loro numero."""
    rotti = {
        nome: int((~torch.isfinite(valori)).sum())
        for nome, valori in tensori.items()
        if valori.is_floating_point() and not bool(torch.isfinite(valori).all())
    }
    if rotti:
        raise DatasetError(
            f"Campione della finestra che inizia allo slot {inizio} ({istante:%Y-%m-%d %H} UTC) "
            f"con valori non finiti: {rotti}. Store incompleto in questi slot o statistiche di "
            "normalizzazione non valide"
        )


class ChiaveCampione(NamedTuple):
    """Indice di un campione con l'epoca del campionatore e l'estrazione (le volte che l'indice e'
    gia' uscito nell'epoca). Gli aumenti del campione ne derivano i generatori: non dipendono
    dall'operaio che lo prepara, dal prefetch ne' da una ripresa (`WindowBatchSampler`)."""

    indice: int
    epoca: int
    estrazione: int = 0


class WeatherWindowDataset(Dataset):
    """Un campione e' una finestra di input piu' i target degli slot successivi."""

    # Chiave del campione in preparazione (`__getitem__`); None se letto per indice.
    _chiave: ChiaveCampione | None = None

    def __init__(
        self,
        config: Config,
        layout: InputLayout,
        stats: NormStats,
        starts: Sequence[int],
        reader: ZarrWindowReader,
        *,
        crop_size: int | None = None,
        crops_per_window: int = 1,
        seed: int = 0,
        deterministic_crops: bool = False,
        window_block: int = 1,
        differenze_ifs: LettoreDifferenzeIfs | None = None,
        correzione_ifs: CorrezioneMensileIfs | None = None,
        ingressi_ifs: bool = False,
    ) -> None:
        if not starts:
            raise DatasetError(
                "Nessuna finestra ammessa: servono mesi ingeriti e slot utilizzabili"
            )
        self.config = config
        self.layout = layout
        self.stats = stats
        self.starts = list(starts)
        self.reader = reader
        self.crop_size = crop_size
        self.crops_per_window = max(1, crops_per_window)
        self.window_block = max(1, window_block)
        self.specs = target_specs(config)
        self.input_slots = config.windows.input_slots
        self.output_slots = config.windows.output_slots
        self.slot_hours = tuple(config.time.slot_hours)
        self.anchor_diurnal = config.model.anchor_diurnal
        self.deterministic_crops = deterministic_crops
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._topografia: dict[str, np.ndarray] | None = None
        self._costa: np.ndarray | None = None
        self._peso_spaziale: np.ndarray | None = None
        # Solo in addestramento: con ritagli deterministici (validazione) non si usa.
        self.differenze_ifs = differenze_ifs
        self._generatori_differenze: dict[int, np.random.Generator] = {}
        # Correzione dei canali accanto agli ingressi grezzi (todo A26); `ingressi_ifs` dice che
        # il lettore da' analisi IFS vere in tutti gli ingressi di stato (validazione).
        self.correzione_ifs = correzione_ifs
        self.ingressi_ifs = ingressi_ifs
        self._variabili_stato = tuple(
            dict.fromkeys(
                canale.source_variable for canale in layout.channels if canale.group == GROUP_STATE
            )
        )
        self._generatori_stazioni: dict[int, np.random.Generator] = {}
        self._generatori_inca: dict[int, np.random.Generator] = {}

        altezza, larghezza = reader.shape
        if crop_size is not None and (crop_size > altezza or crop_size > larghezza):
            raise DatasetError(f"crop_size {crop_size} eccede il dominio {altezza} x {larghezza}")
        if differenze_ifs is not None:
            assenti = [
                nome for nome in differenze_ifs.variabili if nome not in layout.dynamic_variables
            ]
            if assenti or differenze_ifs.lunghezza != self.input_slots:
                raise DatasetError(
                    f"Differenze IFS non applicabili: variabili assenti {assenti}, "
                    f"{differenze_ifs.lunghezza} istanti per {self.input_slots} slot d'ingresso"
                )

    def __len__(self) -> int:
        return len(self.starts) * self.crops_per_window

    def window_of(self, index: int) -> int:
        return index // self.crops_per_window

    def _leggi_finestra(self, posizione: int, inizio: int, totale: int) -> dict[str, np.ndarray]:
        """La finestra del campione, da sola o ritagliata da una campata condivisa.

        Due finestre consecutive condividono `totale - 1` slot su `totale`: leggerle in
        una sola campata riduce i byte letti quasi del numero di finestre del blocco. Il
        prezzo e' statistico, non numerico: i campioni di un blocco descrivono giorni
        vicini, quindi l'epoca vede meno situazioni meteorologiche distinte.
        """
        if self.window_block <= 1:
            return self.reader.read_window(inizio, totale)

        primo = (posizione // self.window_block) * self.window_block
        ultimo = min(primo + self.window_block, len(self.starts)) - 1
        avvio = self.starts[primo]
        # Senza contiguita' la campata conterrebbe slot di finestre non ammesse.
        if self.starts[ultimo] - avvio != ultimo - primo:
            return self.reader.read_window(inizio, totale)

        campata = self.reader.read_window(avvio, self.starts[ultimo] - avvio + totale)
        scarto = inizio - avvio
        return {nome: valori[scarto : scarto + totale] for nome, valori in campata.items()}

    def __getitem__(self, index: int | ChiaveCampione) -> dict[str, torch.Tensor]:
        # Con la chiave gli aumenti hanno i generatori del campione; per indice quelli di prima.
        self._chiave = index if isinstance(index, ChiaveCampione) else None
        try:
            return self._campione(index if self._chiave is None else self._chiave.indice)
        finally:
            self._chiave = None

    def _campione(self, index: int) -> dict[str, torch.Tensor]:
        posizione = self.window_of(index)
        if posizione >= len(self.starts):
            raise IndexError(index)
        inizio = self.starts[posizione]
        totale = self.input_slots + self.output_slots

        finestra = self._leggi_finestra(posizione, inizio, totale)
        if (
            self.layout.include_stazioni
            and not self.deterministic_crops
            and self.config.features.stazioni_spente_addestramento > 0.0
        ):
            finestra = self._spegni_stazioni(finestra)
        riga, colonna = self._crop_origin(index)
        ritagliata = self._crop(finestra, riga, colonna)
        # Variabili con ingressi da analisi IFS, vere o simulate: hanno la correzione accanto.
        da_ifs = self._variabili_stato if self.ingressi_ifs else ()
        if self.differenze_ifs is not None and not self.deterministic_crops:
            ritagliata, da_ifs = self._con_differenze_ifs(ritagliata, inizio, riga, colonna)

        ingresso = {nome: valori[: self.input_slots] for nome, valori in ritagliata.items()}
        uscita = {nome: valori[self.input_slots :] for nome, valori in ritagliata.items()}

        statici = self._crop_static(riga, colonna)
        latitudini = self.reader.latitudes
        longitudini = self.reader.longitudes
        if self.crop_size is not None:
            latitudini = latitudini[riga : riga + self.crop_size]
            longitudini = longitudini[colonna : colonna + self.crop_size]

        # L'istante di riferimento e' l'ultimo slot osservato: e' da li' che il
        # modello estrapola.
        riferimento = self.reader.valid_time(inizio + self.input_slots - 1)

        # Ritagli deterministici = valutazione: IMERG mascherato come in esercizio.
        mascherati = 0
        if self.layout.include_imerg:
            minimo, massimo = self.config.features.imerg_mascherati_addestramento
            mascherati = (
                self.config.features.imerg_mascherati_valutazione
                if self.deterministic_crops
                else int(self._casuale(SEME_IMERG_NASCOSTI).integers(minimo, massimo + 1))
            )
        neve_satellite = None
        if self.layout.include_neve_satellite:
            minimo, massimo = self.config.features.neve_ritardo_addestramento
            ritardo = (
                self.config.features.neve_ritardo_valutazione
                if self.deterministic_crops
                else int(self._casuale(SEME_RITARDO_NEVE).integers(minimo, massimo + 1))
            )
            neve_satellite = self.reader.neve_composita(riferimento.date(), ritardo)
            if self.crop_size is not None:
                neve_satellite = neve_satellite[
                    :, riga : riga + self.crop_size, colonna : colonna + self.crop_size
                ]

        correzioni = None
        if self.layout.include_correzione_ifs and da_ifs:
            correzioni = self._correzioni_ifs(riferimento, da_ifs, riga, colonna)
        caratteristiche = build_input_tensor(
            self.layout,
            ingresso,
            self.stats,
            static_fields=statici,
            latitudes=latitudini,
            longitudes=longitudini,
            reference_time=riferimento,
            slot_hours=self.slot_hours,
            topography=self._descrittori_topografici(statici),
            coast_distance=self._distanza_costa(riga, colonna),
            imerg_masked_slots=mascherati,
            neve_satellite=neve_satellite,
            correzione_ifs=correzioni,
            provenienza_ifs=1.0 if da_ifs else 0.0,
        )

        campione: dict[str, torch.Tensor] = {
            KEY_FEATURES: torch.from_numpy(np.ascontiguousarray(caratteristiche)),
            KEY_SLOT: torch.tensor(inizio, dtype=torch.int32),
        }
        if self.layout.include_stazioni_puntuali:
            campione[KEY_STAZIONI] = torch.from_numpy(self._token_stazioni(inizio, riga, colonna))
        if self.layout.include_inca:
            campione.update(self._campione_inca(inizio))
        if self.layout.include_era5_globale:
            # Dal lettore: ERA5, o analisi IFS a 2 gradi con `LettoreIngressiIfs(globale=...)`.
            campione[KEY_ERA5_GLOBALE] = torch.from_numpy(
                ingresso_era5_globale(
                    self.reader.campi_globali(inizio, self.input_slots),
                    self.stats,
                    self.reader.riquadro_globale,
                )
            )
        bersagli = build_targets(self.specs, uscita, self.stats)
        # Ingressi e bersagli ERA5 sono finiti per costruzione (le fonti con buchi passano gia'
        # da maschere e `nan_to_num`): un non finito qui e' uno store incompleto o statistiche
        # rotte, e va fermato al campione, non scoperto come perdita NaN a fine epoca.
        controllati = {
            nome: campione[nome] for nome in (KEY_FEATURES, KEY_ERA5_GLOBALE) if nome in campione
        }
        _richiedi_finiti({**controllati, **bersagli}, inizio, self.reader.valid_time(inizio))
        campione.update(bersagli)
        campione.update(self._diurnal_baselines(ritagliata))
        campione[KEY_SPATIAL_WEIGHT] = torch.from_numpy(self._spatial_weight(latitudini, colonna))
        return campione

    def _generatore_dell_operaio(
        self, generatori: dict[int, np.random.Generator], seme: int, etichetta: int | None = None
    ) -> np.random.Generator:
        """Generatore proprio di un aumento, uno per operaio: ognuno riceve una copia del
        dataset, e da `_rng` le estrazioni di IMERG e neve cambierebbero. Con la chiave del
        campionatore e' invece quello del campione (`_generatore_del_campione`), con `etichetta`
        per l'aumento che ha lo stesso `seme` di un altro."""
        if self._chiave is not None:
            return self._generatore_del_campione(self._chiave, seme, etichetta)
        operaio = get_worker_info()
        numero = 0 if operaio is None else operaio.id + 1
        generatore = generatori.get(numero)
        if generatore is None:
            generatore = np.random.default_rng((self._seed, seme, numero))
            generatori[numero] = generatore
        return generatore

    def _generatore_del_campione(
        self, chiave: ChiaveCampione, aumento: int, etichetta: int | None = None
    ) -> np.random.Generator:
        """Generatore dell'aumento `aumento` per il campione `chiave`: dipende solo da seme del
        dataset, aumento, epoca, finestra, ritaglio, estrazione e, se c'e', `etichetta`."""
        finestra, ritaglio = divmod(chiave.indice, self.crops_per_window)
        semi = (self._seed, aumento, chiave.epoca, finestra, ritaglio, chiave.estrazione)
        return np.random.default_rng(semi if etichetta is None else (*semi, etichetta))

    def _casuale(self, aumento: int) -> np.random.Generator:
        """`_rng` per gli aumenti che lo usano col campione letto per indice; con la chiave del
        campionatore il generatore del campione."""
        if self._chiave is None:
            return self._rng
        return self._generatore_del_campione(self._chiave, aumento)

    def _token_stazioni(self, inizio: int, riga: int, colonna: int) -> np.ndarray:
        """Token delle stazioni puntuali sugli slot d'ingresso della finestra.

        In addestramento, per finestra p uniforme in [0, `stazioni_spente_addestramento`] e ogni
        stazione spenta su tutta la finestra con probabilita' p, come una stazione che non
        trasmette.
        """
        valori = self.reader.stazioni_punti(inizio, self.input_slots)
        t2m, tp = valori[STAZIONI_T2M], valori[STAZIONI_TP]
        massimo = self.config.features.stazioni_spente_addestramento
        if not self.deterministic_crops and massimo > 0.0:
            generatore = self._generatore_dell_operaio(
                self._generatori_stazioni, SEME_STAZIONI_SPENTE
            )
            quota = generatore.uniform(0.0, massimo)
            spente = generatore.random(t2m.shape[1]) < quota
            t2m = np.where(spente, np.nan, t2m)
            tp = np.where(spente, np.nan, tp)
        metadati = self.reader.metadati_stazioni_punti
        if self.crop_size is not None:
            metadati = metadati.copy()
            metadati[:, 0] -= riga
            metadati[:, 1] -= colonna
        return token_stazioni(t2m, tp, metadati, self.stats)

    def _campione_inca(self, inizio: int) -> dict[str, torch.Tensor]:
        """Ingresso a 1 km degli slot d'ingresso e, per variabile fine, bersaglio, maschera e
        ancora sulle scadenze. In addestramento INCA manca per l'intera finestra con probabilita'
        `inca_spenta_addestramento`: ingressi e ancore a zero, bersagli invariati."""
        impostazioni = self.config.features
        bersagli = tuple(impostazioni.inca_bersagli)
        variabili = tuple(dict.fromkeys([*impostazioni.inca_variabili, *bersagli]))
        valori = self.reader.inca(inizio, self.input_slots + self.output_slots, variabili)
        ingresso = {nome: valori[nome][: self.input_slots] for nome in variabili}
        quota = impostazioni.inca_spenta_addestramento
        if not self.deterministic_crops and quota > 0.0:
            generatore = self._generatore_dell_operaio(self._generatori_inca, SEME_INCA_SPENTA)
            if generatore.random() < quota:
                ingresso = {nome: np.full_like(campo, np.nan) for nome, campo in ingresso.items()}
        campione = {
            KEY_INCA: torch.from_numpy(
                ingresso_inca(
                    ingresso, impostazioni.inca_variabili, self.stats, self.reader.statici_inca
                )
            )
        }
        uscita = {nome: valori[nome][self.input_slots :] for nome in bersagli}
        for nome, (bersaglio, maschera) in bersagli_inca(uscita, bersagli, self.stats).items():
            campione[chiave_inca("bersaglio", nome)] = torch.from_numpy(bersaglio)
            campione[chiave_inca("maschera", nome)] = torch.from_numpy(maschera)
        indici = [
            diurnal_reference_index(scadenza, self.input_slots, self.config.time.slots_per_day)
            for scadenza in range(self.output_slots)
        ]
        for nome, ancora in ancore_inca(ingresso, bersagli, self.stats, indici).items():
            campione[chiave_inca("ancora", nome)] = torch.from_numpy(ancora)
        return campione

    def _spegni_stazioni(self, finestra: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """La finestra con una parte delle celle di stazione spente (NaN) su tutti gli slot.

        Per finestra p uniforme in [0, `stazioni_spente_addestramento`], poi ogni cella con
        almeno un valore si spegne con probabilita' p, per entrambe le variabili: la rete
        impara a lavorare con le stazioni accese e spente, come in esercizio.
        """
        generatore = self._generatore_dell_operaio(
            self._generatori_stazioni, SEME_STAZIONI_SPENTE, ETICHETTA_CELLE_SPENTE
        )
        presenti = np.zeros(self.reader.shape, dtype=bool)
        for nome in VARIABILI_STORE:
            presenti |= np.isfinite(finestra[nome]).any(axis=0)
        righe, colonne = np.nonzero(presenti)
        quota = generatore.uniform(0.0, self.config.features.stazioni_spente_addestramento)
        spente = generatore.random(righe.size) < quota
        if not spente.any():
            return finestra
        # Copia: la finestra e' una vista della cache del lettore.
        spenta = dict(finestra)
        for nome in VARIABILI_STORE:
            valori = finestra[nome].copy()
            valori[:, righe[spente], colonne[spente]] = np.nan
            spenta[nome] = valori
        return spenta

    def _con_differenze_ifs(
        self, ritagliata: dict[str, np.ndarray], inizio: int, riga: int, colonna: int
    ) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
        """La finestra con errori IFS veri sommati agli slot d'ingresso e le variabili che li
        hanno ricevuti; bersagli invariati.

        Precede ingressi e riferimenti diurni: in esercizio anche l'ancoraggio parte dalle
        analisi IFS, quindi deve vedere gli slot perturbati. Con `differenze_ifs_probabilita`
        sotto 1 la finestra li riceve con quella probabilita' e altrimenti resta ERA5; una
        variabile senza differenze nella sequenza (campo che Open Data non pubblicava) resta ERA5.
        """
        assert self.differenze_ifs is not None
        generatore = self._generatore_dell_operaio(self._generatori_differenze, SEME_DIFFERENZE_IFS)
        probabilita = self.config.training.differenze_ifs_probabilita
        # Con probabilita' 1 nessuna estrazione in piu': le sequenze restano quelle di prima.
        if probabilita < 1.0 and generatore.random() >= probabilita:
            return ritagliata, ()
        istante = self.reader.valid_time(inizio)
        sequenza = self.differenze_ifs.sequenza(
            istante.hour,
            generatore,
            giorno_dell_anno=istante.timetuple().tm_yday,
            sigma_giorni=self.config.training.differenze_ifs_stagione_giorni,
        )
        aumentata = dict(ritagliata)
        perturbate: list[str] = []
        for nome, differenze in sequenza.items():
            if self.crop_size is not None:
                taglio = self.crop_size
                differenze = differenze[:, riga : riga + taglio, colonna : colonna + taglio]
            if not np.isfinite(differenze).all():
                continue
            # Copia: la finestra ritagliata e' una vista della cache del lettore.
            valori = ritagliata[nome].copy()
            valori[: self.input_slots] += differenze
            aumentata[nome] = valori
            perturbate.append(nome)
        return aumentata, tuple(perturbate)

    def _correzioni_ifs(
        self, riferimento: datetime, variabili: Sequence[str], riga: int, colonna: int
    ) -> dict[str, np.ndarray]:
        """Correzione IFS -> ERA5 delle variabili con ingressi IFS, ritagliata come la finestra."""
        if self.correzione_ifs is None:
            raise DatasetError(
                "Ingressi IFS con la correzione accanto: manca la correzione mensile"
            )
        correzioni = {}
        for nome in variabili:
            campo = self.correzione_ifs.correzione(nome, riferimento)
            if self.crop_size is not None:
                taglio = self.crop_size
                campo = campo[:, riga : riga + taglio, colonna : colonna + taglio]
            correzioni[nome] = campo
        return correzioni

    def _spatial_weight(self, latitudes: np.ndarray, column: int) -> np.ndarray:
        """Peso per punto del ritaglio corrente.

        Va ricalcolato per ogni ritaglio e non una volta sola: con ritagli casuali sia
        le latitudini sia la posizione del punto di interesse cambiano da un campione
        all'altro, e un peso fisso finirebbe applicato alla porzione sbagliata di
        dominio.
        """
        parametri = self.config.training.spatial_weighting
        if self.crop_size is None:
            # Sul dominio intero latitudini e punto di interesse non cambiano mai, quindi
            # il campo di pesi e' sempre lo stesso.
            if self._peso_spaziale is None:
                self._peso_spaziale = spatial_weight(
                    latitudes,
                    self.reader.longitudes,
                    use_area=parametri.use_area,
                    focus_gain=parametri.focus_gain,
                    focus_radius_deg=parametri.focus_radius_deg,
                    center_lat=parametri.focus_lat,
                    center_lon=parametri.focus_lon,
                )
            return self._peso_spaziale
        longitudini = self.reader.longitudes[column : column + self.crop_size]
        return spatial_weight(
            latitudes,
            longitudini,
            use_area=parametri.use_area,
            focus_gain=parametri.focus_gain,
            focus_radius_deg=parametri.focus_radius_deg,
            center_lat=parametri.focus_lat,
            center_lon=parametri.focus_lon,
        )

    def _diurnal_baselines(self, window: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """Riferimenti di ancoraggio del campione, col prefisso che li distingue dai target."""
        return {
            f"{KEY_BASELINE_PREFIX}{nome}": valore
            for nome, valore in diurnal_baselines(self.config, self.stats, window).items()
        }

    def _crop_origin(self, index: int) -> tuple[int, int]:
        if self.crop_size is None:
            return 0, 0
        altezza, larghezza = self.reader.shape
        if self.deterministic_crops:
            # Il ritaglio dipende solo dall'indice, non da quante volte il dataset e'
            # stato percorso: in validazione un ritaglio diverso a ogni epoca aggiunge
            # rumore proprio alla misura che decide quale epoca conservare.
            generatore = np.random.default_rng((self._seed, index))
        else:
            generatore = self._casuale(SEME_RITAGLIO)
        riga = int(generatore.integers(0, altezza - self.crop_size + 1))
        colonna = int(generatore.integers(0, larghezza - self.crop_size + 1))
        return riga, colonna

    def _crop(
        self, finestra: dict[str, np.ndarray], riga: int, colonna: int
    ) -> dict[str, np.ndarray]:
        if self.crop_size is None:
            return finestra
        taglio = self.crop_size
        return {
            nome: valori[:, riga : riga + taglio, colonna : colonna + taglio]
            for nome, valori in finestra.items()
        }

    def _descrittori_topografici(
        self, statici: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray] | None:
        """Descrittori della quota, calcolati una volta sola quando la griglia non cambia.

        Dipendono dalla sola quota, che e' statica: sul dominio intero il risultato e'
        sempre lo stesso, e ricalcolarlo a ogni campione costava circa un sesto del tempo
        di costruzione. Con i ritagli casuali la finestra scorrevole cade su porzioni
        diverse, quindi non c'e' nulla da riusare.
        """
        if not self.layout.topographic_radii or self.crop_size is not None:
            return None
        if self._topografia is None:
            self._topografia = descrittori(
                statici[ELEVATION_VARIABLE], self.layout.topographic_radii
            )
        return self._topografia

    def _distanza_costa(self, riga: int, colonna: int) -> np.ndarray | None:
        """Distanza dalla costa calcolata una volta sul dominio intero, poi ritagliata."""
        if not self.layout.indices_of_group(GROUP_COAST):
            return None
        if self._costa is None:
            self._costa = coast_distance_channel(
                self.reader.static, self.reader.latitudes, self.reader.longitudes
            )
        if self.crop_size is None:
            return self._costa
        return self._costa[riga : riga + self.crop_size, colonna : colonna + self.crop_size]

    def _crop_static(self, riga: int, colonna: int) -> dict[str, np.ndarray]:
        if self.crop_size is None:
            return self.reader.static
        taglio = self.crop_size
        return {
            nome: campo[riga : riga + taglio, colonna : colonna + taglio]
            for nome, campo in self.reader.static.items()
        }


class WindowBatchSampler(Sampler[list[int]]):
    """Raggruppa in uno stesso batch i ritagli che condividono la finestra letta.

    Senza questo raggruppamento ogni elemento del batch pagherebbe una lettura
    completa da Zarr; con esso la lettura viene ammortizzata su tutto il batch.

    Con ``windows_per_batch`` maggiore di uno il lotto attinge da piu' finestre. Il
    risparmio di letture resta, perche' le finestre del gruppo stanno insieme nella cache
    del lettore, ma il gradiente smette di descrivere una sola situazione
    meteorologica: con una finestra per lotto ogni passo di ottimizzazione vede un solo
    giorno, e le sue peculiarita' pesano come se fossero regola.
    """

    def __init__(
        self,
        n_windows: int,
        crops_per_window: int,
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 0,
        max_batches: int | None = None,
        windows_per_batch: int = 1,
        window_block: int = 1,
        chiavi: bool = False,
    ) -> None:
        self.n_windows = n_windows
        self.crops_per_window = max(1, crops_per_window)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_batches = max_batches
        self.window_block = max(1, window_block)
        self.windows_per_batch = max(1, min(windows_per_batch, max(1, n_windows)))
        self._rng = np.random.default_rng(seed)
        # Con `chiavi` gli indici escono come `ChiaveCampione`, con l'epoca contata dai giri.
        self.chiavi = chiavi
        self._giri = 0
        self._da_saltare = 0

    def salta_lotti(self, lotti: int) -> None:
        """Il prossimo giro non consegna i primi `lotti` lotti, che quindi non si leggono: una
        ripresa a meta' epoca (`dwf.train`) prosegue con gli stessi lotti e le stesse chiavi."""
        if lotti < 0:
            raise ValueError(f"lotti da saltare negativi: {lotti}")
        self._da_saltare = lotti

    @property
    def crops_per_batch_per_window(self) -> int:
        """Quanti ritagli ogni finestra del gruppo contribuisce a un lotto."""
        return max(1, self.batch_size // self.windows_per_batch)

    def __iter__(self) -> Iterator[list[int]]:
        # Contano anche i giri di `avanza_campionatore`: una ripresa ritrova epoche e chiavi.
        epoca = self._giri
        self._giri += 1
        da_saltare, self._da_saltare = self._da_saltare, 0
        estrazioni: dict[int, int] = {}
        ordine = np.arange(self.n_windows)
        # Senza finestre (uno split vuoto) l'epoca e' vuota: `concatenate` di zero blocchi fallisce.
        if self.window_block > 1 and self.n_windows > 0:
            # Si mescolano i blocchi, non le finestre: dentro un blocco l'ordine deve
            # restare consecutivo, altrimenti la campata condivisa non viene riusata.
            avvii = np.arange(0, self.n_windows, self.window_block)
            if self.shuffle:
                self._rng.shuffle(avvii)
            ordine = np.concatenate(
                [
                    np.arange(avvio, min(avvio + self.window_block, self.n_windows))
                    for avvio in avvii
                ]
            )
        elif self.shuffle:
            self._rng.shuffle(ordine)

        per_finestra = self.crops_per_batch_per_window
        prodotti = 0
        for avvio in range(0, len(ordine), self.windows_per_batch):
            gruppo = ordine[avvio : avvio + self.windows_per_batch]
            indici_gruppo = [
                list(
                    range(
                        int(finestra) * self.crops_per_window,
                        int(finestra) * self.crops_per_window + self.crops_per_window,
                    )
                )
                for finestra in gruppo
            ]
            for taglio in range(0, self.crops_per_window, per_finestra):
                lotto = [
                    indice
                    for indici in indici_gruppo
                    for indice in indici[taglio : taglio + per_finestra]
                ]
                if not lotto:
                    continue
                if self.chiavi:
                    lotto = [
                        ChiaveCampione(indice, epoca, estrazioni.get(indice, 0)) for indice in lotto
                    ]
                    estrazioni.update((chiave.indice, chiave.estrazione + 1) for chiave in lotto)
                if prodotti >= da_saltare:
                    yield lotto
                prodotti += 1
                if self.max_batches is not None and prodotti >= self.max_batches:
                    return

    def __len__(self) -> int:
        gruppi = (self.n_windows + self.windows_per_batch - 1) // self.windows_per_batch
        per_gruppo = max(
            1,
            (self.crops_per_window + self.crops_per_batch_per_window - 1)
            // self.crops_per_batch_per_window,
        )
        totale = gruppi * per_gruppo
        if self.max_batches is not None:
            return min(totale, self.max_batches)
        return totale


def build_reader(
    config: Config, layout: InputLayout, *, cache_size: int | None = None
) -> ZarrWindowReader:
    """Lettore configurato con le variabili richieste dal layout."""
    dinamiche = [nome for nome in layout.dynamic_variables]
    for spec in config.targets:
        if spec.name not in dinamiche:
            raise FeatureError(
                f"Il target {spec.name!r} non e' fra le variabili dinamiche scaricate"
            )
    if layout.include_wind_speed and WIND_SPEED in dinamiche:  # pragma: no cover
        dinamiche.remove(WIND_SPEED)
    return ZarrWindowReader(
        config.zarr_path,
        dinamiche,
        # Le finestre che compongono un lotto devono stare tutte in cache insieme,
        # altrimenti attingere da piu' finestre le farebbe rileggere una per elemento e
        # il risparmio del raggruppamento andrebbe perduto.
        cache_size=(
            max(2, config.training.windows_per_batch + 1) if cache_size is None else cache_size
        ),
        static_path=config.static_path if layout.static_variables else None,
        static_variables=layout.static_variables,
        imerg_path=config.imerg_path if layout.include_imerg else None,
        nuvole_path=config.nuvole_path if layout.include_nuvole_satellite else None,
        neve_path=config.neve_path if layout.include_neve_satellite else None,
        stazioni_path=config.stazioni_path if layout.include_stazioni else None,
        stazioni_punti_path=(
            config.stazioni_punti_path if layout.include_stazioni_puntuali else None
        ),
        inca_path=config.inca_path if layout.include_inca else None,
        inca_v2_path=config.inca_v2_path if layout.include_inca else None,
        inca_raccordo_path=config.inca_raccordo_path if layout.include_inca else None,
        era5_globale_path=config.era5_globale_path if layout.include_era5_globale else None,
    )


def chiama_rete(
    rete: torch.nn.Module,
    campione: Mapping[str, torch.Tensor],
    *,
    aggiungi_lotto: bool = False,
    caratteristiche: torch.Tensor | None = None,
) -> Any:
    """Esegue la rete con tutti gli ingressi del campione (caratteristiche, stazioni puntuali,
    INCA, ERA5 globale); `caratteristiche` sostituisce quelle del campione (gia' perturbate o
    riordinate). Restituisce l'uscita della rete: un tensore o `UsciteInnesto`."""

    def lotto(valore: torch.Tensor) -> torch.Tensor:
        return valore.unsqueeze(0) if aggiungi_lotto else valore

    posizionali = [lotto(campione[KEY_FEATURES]) if caratteristiche is None else caratteristiche]
    if KEY_STAZIONI in campione:
        posizionali.append(lotto(campione[KEY_STAZIONI]))
    nominali = {"inca": lotto(campione[KEY_INCA])} if KEY_INCA in campione else {}
    if KEY_ERA5_GLOBALE in campione:
        nominali["globale"] = lotto(campione[KEY_ERA5_GLOBALE])
    return rete(*posizionali, **nominali)


def ingressi_rete(
    campione: Mapping[str, torch.Tensor], *, aggiungi_lotto: bool = False
) -> tuple[torch.Tensor, ...]:
    """Argomenti posizionali della rete: le caratteristiche e, se ci sono, i token delle stazioni
    puntuali; con `aggiungi_lotto` un campione singolo diventa un lotto da uno."""
    if KEY_INCA in campione:
        raise DatasetError("Il campione ha l'ingresso INCA: usare chiama_rete")
    if KEY_ERA5_GLOBALE in campione:
        raise DatasetError("Il campione ha l'ingresso ERA5 globale: usare chiama_rete")
    valori = [campione[KEY_FEATURES]]
    if KEY_STAZIONI in campione:
        valori.append(campione[KEY_STAZIONI])
    return tuple(valore.unsqueeze(0) if aggiungi_lotto else valore for valore in valori)


__all__ = [
    "HOLDOUT_SPLIT",
    "KEY_BASELINE_PREFIX",
    "KEY_FEATURES",
    "KEY_SLOT",
    "KEY_STAZIONI",
    "ChiaveCampione",
    "DatasetError",
    "TargetSpec",
    "WeatherWindowDataset",
    "WindowBatchSampler",
    "ZarrWindowReader",
    "build_reader",
    "build_targets",
    "chiama_rete",
    "diurnal_baselines",
    "holdout_mask",
    "ingressi_rete",
    "sample_starts",
    "split_baselines",
    "target_specs",
]
