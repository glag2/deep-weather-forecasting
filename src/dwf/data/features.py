"""Costruzione dei canali di input del modello.

La rete riceve un solo tensore `(C, H, W)` che impila tutta la finestra di input: lo
stato di ogni variabile a ogni slot, le tendenze, la velocita' del vento, i campi
statici e la codifica del tempo. Sbagliare l'ordine di quei canali non fa fallire
nulla, produce solo un modello che impara associazioni sbagliate, quindi il layout e'
dichiarato esplicitamente qui ed e' l'unica fonte autorevole: modello, dataset,
normalizzazione, valutazione e notebook lo leggono da questo modulo.

La normalizzazione usa statistiche calcolate **solo sugli slot di train del fold**.
Calcolarle su tutti i dati farebbe filtrare nel modello informazione proveniente dal
futuro, e la validazione a finestra mobile perderebbe significato.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from dwf.data.solar import SOLAR_CONSTANT_W_M2, daylight_fraction, solar_geometry
from dwf.data.surface_forcing import signed_coast_distance_km, slope_solar_exposure
from dwf.data.topography import descrittori, nomi_descrittori
from dwf.slots import time_encoding
from dwf.tables import CHANNELS, NORM_STATS, cast_to_schema
from dwf.variables import spec_by_short_name

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from dwf.config import Config

# Nome della velocita' del vento derivata, trattata come una variabile a se' stante
# perche' ha una propria distribuzione e quindi proprie statistiche.
WIND_SPEED = "wspd"

# Gruppi di canali, nell'ordine in cui vengono impilati.
GROUP_STATE = "state"
GROUP_TENDENCY = "tendency"
GROUP_WIND = "wind_speed"
GROUP_STATIC = "static"
GROUP_TOPOGRAPHY = "topography"
GROUP_LATITUDE = "latitude"
GROUP_LONGITUDE = "longitude"
GROUP_TIME = "time"
GROUP_SOLAR = "solar"
GROUP_EXPOSURE = "exposure"
GROUP_COAST = "coast"
GROUP_IMERG = "imerg"
GROUP_IMERG_DISPONIBILE = "imerg_disponibile"
IMERG_VARIABLE = "tp_imerg"
GROUP_NUVOLE = "nuvole_satellite"
GROUP_NUVOLE_DISPONIBILE = "nuvole_disponibile"
# Frazione nuvolosa Meteosat per slot, NaN dove non osservata.
NUVOLE_VARIABLE = "nuvole_sat"
GROUP_NEVE = "neve_satellite"
# Neve sul sereno dell'ultimo giorno utile e sua eta', un valore per finestra.
NEVE_CANALI = ("neve_sat", "neve_sat_eta")
GROUP_STAZIONI = "stazioni"
GROUP_STAZIONI_DISPONIBILE = "stazioni_disponibili"
# Correzione IFS -> ERA5 accanto agli ingressi grezzi e provenienza degli ingressi (todo A26).
GROUP_CORREZIONE_IFS = "correzione_ifs"
GROUP_PROVENIENZA_IFS = "provenienza_ifs"
PROVENIENZA_IFS = "provenienza_ifs"
# Stazioni riportate alle celle della griglia (`dwf.data.stazioni_ingresso`), NaN dove nessuna:
# nome nella finestra e variabile di cui usano statistiche e trasformazione (stessa unita').
STAZIONI_T2M = "staz_t2m"
STAZIONI_TP = "staz_tp"
STAZIONI_CANALI = ((STAZIONI_T2M, "t2m"), (STAZIONI_TP, "tp"))
# Stazioni come punti (`include_stazioni_puntuali`): un token per stazione, nessun canale. Prima
# la posizione in celle della griglia (per la distanza dai patch), poi i descrittori fissi, poi
# per ogni slot d'ingresso t2m e tp normalizzati come i campi ERA5 e le due disponibilita'.
RETI_STAZIONI = ("geosphere", "bolzano", "meteoswiss", "dwd", "arpav")
STAZIONE_GEOMETRIA = ("riga", "colonna", "cos_lat")
STAZIONE_DESCRITTORI = (
    "quota_km",
    "quota_era5_km",
    "scarto_quota_km",
    "lat_norm",
    "lon_norm",
    *(f"rete_{rete}" for rete in RETI_STAZIONI),
)

# Variabile da cui si ricavano i descrittori topografici: il geopotenziale di superficie.
ELEVATION_VARIABLE = "z"
LAND_SEA_VARIABLE = "lsm"
LAKE_VARIABLE = "cl"
# Scala della distanza dalla costa: asinh comprime le migliaia di km dell'interno.
COAST_SCALE_KM = 50.0

# Nomi dei canali temporali, nell'ordine restituito da `slots.time_encoding`.
TIME_CHANNEL_NAMES = ("year_sin", "year_cos", "day_sin", "day_cos")

SOLAR_CHANNEL_NAMES = (
    "solar_declination_rad",
    "solar_zenith_cos",
    # Frazione della costante solare: i canali solari non passano dalla normalizzazione.
    "toa_insolation_ratio",
)

# Vento: la velocita' si costruisce da queste due componenti, se presenti entrambe.
WIND_COMPONENTS = ("u10", "v10")

# Sotto questa deviazione standard la variabile e' costante sullo split di train e
# dividere amplificherebbe solo rumore numerico.
MIN_STD = 1e-6


class FeatureError(RuntimeError):
    """Errore nella costruzione dei canali di input."""


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """Un canale di input, con l'origine che lo ha prodotto."""

    index: int
    name: str
    group: str
    source_variable: str
    # Distanza in slot dall'ultimo slot di input: 0 e' il piu' recente. Vale -1 per i
    # canali che non dipendono dal tempo (statici, latitudine).
    lag: int
    transform: str
    normalized: bool


@dataclass(frozen=True, slots=True)
class InputLayout:
    """Ordine dei canali di input. Contratto condiviso fra dataset e modello."""

    channels: tuple[ChannelSpec, ...]
    dynamic_variables: tuple[str, ...]
    static_variables: tuple[str, ...]
    input_slots: int
    tendency_lags: tuple[int, ...]
    include_wind_speed: bool
    topographic_radii: tuple[int, ...] = ()
    include_imerg: bool = False
    include_nuvole_satellite: bool = False
    include_neve_satellite: bool = False
    include_stazioni: bool = False
    include_stazioni_puntuali: bool = False
    # Innesto INCA: ingresso a 1 km a parte (`dwf.data.inca`), nessun canale qui.
    include_inca: bool = False
    # Correzione IFS -> ERA5 e provenienza degli ingressi come canali (todo A26).
    include_correzione_ifs: bool = False
    # ERA5 globale a 2 gradi: ingresso a parte (`dwf.data.era5_globale`), nessun canale qui.
    include_era5_globale: bool = False

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def indices_of_group(self, group: str) -> list[int]:
        return [channel.index for channel in self.channels if channel.group == group]

    def index_of(self, name: str) -> int:
        for channel in self.channels:
            if channel.name == name:
                return channel.index
        raise KeyError(f"Canale assente dal layout: {name!r}")

    @property
    def normalized_variables(self) -> tuple[str, ...]:
        """Variabili per cui servono statistiche: tutte le dinamiche, anche se escluse
        dagli ingressi, perche' servono ai bersagli."""
        nomi: list[str] = list(self.dynamic_variables)
        for channel in self.channels:
            if channel.normalized and channel.source_variable not in nomi:
                nomi.append(channel.source_variable)
        return tuple(nomi)

    @classmethod
    def from_config(cls, config: Config) -> InputLayout:
        dinamiche = tuple(config.variables.dynamic_short_names)
        statiche = tuple(config.variables.static_short_names)
        input_slots = config.windows.input_slots
        lags = tuple(config.features.tendency_lags)

        if max(lags, default=0) >= input_slots:
            raise FeatureError(
                f"features.tendency_lags contiene {max(lags)}, ma la finestra di input "
                f"ha solo {input_slots} slot: la tendenza uscirebbe dalla finestra"
            )

        vento_disponibile = all(nome in dinamiche for nome in WIND_COMPONENTS)
        if config.features.include_wind_speed and not vento_disponibile:
            raise FeatureError(
                f"include_wind_speed richiede {WIND_COMPONENTS} fra le variabili "
                f"dinamiche, presenti: {dinamiche}"
            )
        escluse = set(config.features.exclude_input_variables)
        sconosciute = escluse - set(dinamiche)
        if sconosciute:
            raise FeatureError(
                f"exclude_input_variables contiene variabili non dinamiche: {sorted(sconosciute)}"
            )
        if config.features.include_wind_speed and escluse & set(WIND_COMPONENTS):
            raise FeatureError("Non si possono escludere u10/v10 con include_wind_speed attivo")
        in_ingresso = [variabile for variabile in dinamiche if variabile not in escluse]

        canali: list[ChannelSpec] = []

        def aggiungi(nome: str, gruppo: str, sorgente: str, lag: int, normalizza: bool) -> None:
            trasformazione = transform_of(sorgente)[0] if normalizza else "identity"
            canali.append(
                ChannelSpec(
                    index=len(canali),
                    name=nome,
                    group=gruppo,
                    source_variable=sorgente,
                    lag=lag,
                    transform=trasformazione,
                    normalized=normalizza,
                )
            )

        # 1. Stato di ogni variabile a ogni slot della finestra, dal piu' vecchio al
        #    piu' recente: l'ordine cronologico rende leggibili i canali di tendenza.
        for variabile in in_ingresso:
            for lag in reversed(range(input_slots)):
                aggiungi(f"{variabile}_t-{lag}", GROUP_STATE, variabile, lag, True)

        # 2. Tendenze: differenza fra l'ultimo slot e quello di `lag` slot prima. La
        #    convoluzione vede solo lo spazio, quindi senza queste differenze dovrebbe
        #    dedurre l'evoluzione temporale confrontando canali distanti fra loro.
        for variabile in in_ingresso:
            for lag in lags:
                aggiungi(f"{variabile}_delta{lag}", GROUP_TENDENCY, variabile, lag, True)

        # 2b. Correzione IFS -> ERA5 accanto agli ingressi grezzi (todo A26): per variabile, la
        #     correzione all'ora UTC dell'ultimo slot e degli slot prima nello stesso giorno;
        #     lo slot di lag k la riceve dal canale k modulo gli slot del giorno. La provenienza
        #     dice se gli ingressi sono analisi IFS (1) o ERA5 (0, correzioni nulle).
        if config.features.correzione_ifs_canali:
            trasformate = [nome for nome in in_ingresso if transform_of(nome)[0] != "identity"]
            if trasformate:
                raise FeatureError(
                    "La correzione IFS accanto agli ingressi vuole variabili di stato senza "
                    f"trasformazione: {trasformate}"
                )
            for variabile in in_ingresso:
                for lag in range(config.time.slots_per_day):
                    aggiungi(
                        f"{variabile}_corr_t-{lag}", GROUP_CORREZIONE_IFS, variabile, lag, False
                    )
            aggiungi(PROVENIENZA_IFS, GROUP_PROVENIENZA_IFS, PROVENIENZA_IFS, 0, False)

        # 3. Velocita' del vento: le componenti u e v da sole rendono l'intensita' una
        #    funzione non lineare che la rete dovrebbe ricostruire da capo.
        if config.features.include_wind_speed:
            for lag in reversed(range(input_slots)):
                aggiungi(f"{WIND_SPEED}_t-{lag}", GROUP_WIND, WIND_SPEED, lag, True)

        # 3b. Pioggia osservata IMERG e la sua disponibilita': senza il secondo canale la
        #     rete non distinguerebbe "non ha piovuto" da "dato non ancora pubblicato".
        if config.features.include_imerg:
            massimo = max(
                config.features.imerg_mascherati_addestramento[1],
                config.features.imerg_mascherati_valutazione,
            )
            if massimo >= input_slots:
                raise FeatureError(f"IMERG: {massimo} slot mascherati su {input_slots} d'ingresso")
            for lag in reversed(range(input_slots)):
                aggiungi(f"{IMERG_VARIABLE}_t-{lag}", GROUP_IMERG, IMERG_VARIABLE, lag, True)
            for lag in reversed(range(input_slots)):
                aggiungi(
                    f"{IMERG_VARIABLE}_disp_t-{lag}",
                    GROUP_IMERG_DISPONIBILE,
                    IMERG_VARIABLE,
                    lag,
                    False,
                )

        # 3c. Nuvole viste da Meteosat, gia' frazioni in [0, 1], con la disponibilita': prima
        #     del 2009 lo store non ha osservazioni.
        if config.features.include_nuvole_satellite:
            for lag in reversed(range(input_slots)):
                aggiungi(f"{NUVOLE_VARIABLE}_t-{lag}", GROUP_NUVOLE, NUVOLE_VARIABLE, lag, False)
            for lag in reversed(range(input_slots)):
                aggiungi(
                    f"{NUVOLE_VARIABLE}_disp_t-{lag}",
                    GROUP_NUVOLE_DISPONIBILE,
                    NUVOLE_VARIABLE,
                    lag,
                    False,
                )

        # 3d. Neve da satellite: cambia in giorni, quindi due canali per l'intera finestra.
        if config.features.include_neve_satellite:
            if LAND_SEA_VARIABLE not in statiche:
                raise FeatureError(
                    f"La neve da satellite richiede {LAND_SEA_VARIABLE!r} fra le variabili "
                    f"statiche: la terra serena e' il sereno diviso la quota di terra"
                )
            for nome in NEVE_CANALI:
                aggiungi(nome, GROUP_NEVE, nome, 0, False)

        # 3e. Stazioni in tempo reale: temperatura e pioggia a 6 ore nelle celle con stazioni,
        #     normalizzate come `t2m` e `tp` perche' la rete le confronti con le analisi, e la
        #     disponibilita' (0 fuori dalle celle con stazioni e dove una rete non ha dati).
        if config.features.include_stazioni or config.features.include_stazioni_puntuali:
            for nome, sorgente in STAZIONI_CANALI:
                if sorgente not in dinamiche:
                    raise FeatureError(
                        f"Le stazioni richiedono {sorgente!r} fra le variabili dinamiche: "
                        f"{nome} usa le sue statistiche"
                    )
        if config.features.include_stazioni:
            for nome, sorgente in STAZIONI_CANALI:
                for lag in reversed(range(input_slots)):
                    aggiungi(f"{nome}_t-{lag}", GROUP_STAZIONI, sorgente, lag, True)
            for nome, sorgente in STAZIONI_CANALI:
                for lag in reversed(range(input_slots)):
                    aggiungi(
                        f"{nome}_disp_t-{lag}", GROUP_STAZIONI_DISPONIBILE, sorgente, lag, False
                    )

        # 4. Campi invarianti: orografia e maschera terra/mare spiegano gran parte
        #    della struttura spaziale persistente.
        if config.features.include_static:
            for variabile in statiche:
                aggiungi(variabile, GROUP_STATIC, variabile, -1, True)

        # 4b. Descrittori topografici di vicinato. La convoluzione locale vede pochi punti
        #     e il ramo globale lavora su token grossi: fra i due, la forma del terreno
        #     attorno al singolo punto non e' rappresentata da nulla. Sono campi statici
        #     ricavati dalla quota, quindi non costano ne' download ne' ingestione.
        raggi = tuple(config.features.topographic_radii)
        if raggi:
            if ELEVATION_VARIABLE not in statiche:
                raise FeatureError(
                    f"I descrittori topografici richiedono {ELEVATION_VARIABLE!r} fra le "
                    f"variabili statiche, presenti: {statiche}"
                )
            for nome in nomi_descrittori(raggi):
                aggiungi(nome, GROUP_TOPOGRAPHY, ELEVATION_VARIABLE, -1, False)

        if config.features.include_coast_distance:
            if LAND_SEA_VARIABLE not in statiche:
                raise FeatureError(
                    f"La distanza dalla costa richiede {LAND_SEA_VARIABLE!r} fra le "
                    f"variabili statiche, presenti: {statiche}"
                )
            aggiungi("coast_distance", GROUP_COAST, LAND_SEA_VARIABLE, -1, False)

        # 5. Latitudine: su un dominio di 65 gradi il comportamento fisico cambia
        #    molto con la latitudine, che una convoluzione invariante per traslazione
        #    non puo' dedurre.
        if config.features.include_latitude_encoding:
            aggiungi("lat_norm", GROUP_LATITUDE, "latitude", -1, False)
            aggiungi("lat_cos", GROUP_LATITUDE, "latitude", -1, False)

        if config.features.include_longitude_encoding:
            aggiungi("lon_norm", GROUP_LONGITUDE, "longitude", -1, False)

        if config.features.include_solar_geometry:
            for lag in range(config.windows.input_slots - 1, -1, -1):
                for nome in SOLAR_CHANNEL_NAMES:
                    etichetta = f"{nome}_t-{lag}" if lag else f"{nome}_t0"
                    aggiungi(etichetta, GROUP_SOLAR, nome, lag, False)
            for anticipo in range(1, config.windows.output_slots + 1):
                for nome in SOLAR_CHANNEL_NAMES:
                    aggiungi(f"{nome}_t+{anticipo}", GROUP_SOLAR, nome, -anticipo, False)

        if config.features.include_slope_exposure:
            if ELEVATION_VARIABLE not in statiche:
                raise FeatureError(
                    f"L'esposizione dei versanti richiede {ELEVATION_VARIABLE!r} fra le "
                    f"variabili statiche, presenti: {statiche}"
                )
            aggiungi("daylight_fraction", GROUP_EXPOSURE, "daylight_fraction", 0, False)
            aggiungi("slope_exposure_t0", GROUP_EXPOSURE, "slope_exposure", 0, False)
            for anticipo in range(1, config.windows.output_slots + 1):
                aggiungi(
                    f"slope_exposure_t+{anticipo}",
                    GROUP_EXPOSURE,
                    "slope_exposure",
                    -anticipo,
                    False,
                )

        # 6. Tempo: stagione e ora del giorno, gia' cicliche.
        if config.features.include_time_encoding:
            for nome in TIME_CHANNEL_NAMES:
                aggiungi(nome, GROUP_TIME, "time", 0, False)

        return cls(
            channels=tuple(canali),
            dynamic_variables=dinamiche,
            static_variables=statiche,
            input_slots=input_slots,
            tendency_lags=lags,
            include_wind_speed=config.features.include_wind_speed,
            topographic_radii=raggi,
            include_imerg=config.features.include_imerg,
            include_nuvole_satellite=config.features.include_nuvole_satellite,
            include_neve_satellite=config.features.include_neve_satellite,
            include_stazioni=config.features.include_stazioni,
            include_stazioni_puntuali=config.features.include_stazioni_puntuali,
            include_inca=config.features.include_inca,
            include_correzione_ifs=config.features.correzione_ifs_canali,
            include_era5_globale=config.features.include_era5_globale,
        )

    def describe(self) -> list[dict[str, object]]:
        return [
            {
                "channel_index": channel.index,
                "name": channel.name,
                "group": channel.group,
                "source_variable": channel.source_variable,
                "lag": channel.lag,
                "transform": channel.transform,
                "normalized": channel.normalized,
            }
            for channel in self.channels
        ]

    def to_table(self) -> pl.DataFrame:
        return cast_to_schema(pl.DataFrame(self.describe()), CHANNELS)


# --------------------------------------------------------------------------- #
# Trasformazioni e normalizzazione
# --------------------------------------------------------------------------- #


def apply_transform(values: np.ndarray, transform: str, scale: float = 1.0) -> np.ndarray:
    """Trasformazione stabilizzante applicata prima della standardizzazione.

    La precipitazione ha una distribuzione fortemente asimmetrica: senza `log1p` la
    media e la deviazione standard sarebbero dominate da pochi eventi estremi e i
    valori ordinari finirebbero schiacciati vicino a zero. `scale` porta la variabile
    nell'unita' in cui `log1p` comprime davvero, vedi `VariableSpec.transform_scale`.
    """
    if transform == "identity":
        return values
    if transform == "log1p":
        # I valori sono non negativi per costruzione, ma il clip protegge dal rumore
        # numerico delle cumulate, che puo' produrre negativi minuscoli.
        ritagliati = np.clip(values, 0.0, None)
        sul_posto = isinstance(ritagliati, np.ndarray) and ritagliati.ndim > 0
        if not sul_posto or ritagliati.dtype.kind != "f":
            return np.log1p(ritagliati * scale)
        ritagliati *= scale
        return np.log1p(ritagliati, out=ritagliati)
    raise FeatureError(f"Trasformazione sconosciuta: {transform!r}")


def invert_transform(values: np.ndarray, transform: str, scale: float = 1.0) -> np.ndarray:
    """Inversa di `apply_transform`, per riportare le previsioni in unita' fisiche."""
    if transform == "identity":
        return values
    if transform == "log1p":
        return np.expm1(values) / scale
    raise FeatureError(f"Trasformazione sconosciuta: {transform!r}")


def transform_of(variable: str) -> tuple[str, float]:
    """Trasformazione e scala dichiarate per una variabile; identita' se non registrata."""
    if variable == WIND_SPEED:
        return "identity", 1.0
    if variable == IMERG_VARIABLE:
        variable = "tp"
    try:
        spec = spec_by_short_name(variable)
    except (KeyError, ValueError):
        return "identity", 1.0
    return spec.transform, spec.transform_scale


def store_offset_of(variable: str) -> float:
    """Scarto dichiarato fra unita' di archiviazione e unita' di lavoro."""
    if variable == WIND_SPEED:
        return 0.0
    try:
        spec = spec_by_short_name(variable)
    except (KeyError, ValueError):
        return 0.0
    return spec.store_offset


def to_working_units(variable: str, values: np.ndarray) -> np.ndarray:
    """Converte i dati grezzi dello store nell'unita' usata dalla pipeline.

    Va applicata **una sola volta**, subito dopo la lettura. Concentrare qui la
    conversione fa si' che normalizzazione, target, metriche e previsioni parlino tutti
    la stessa unita', e che `normalize` e `denormalize` restino l'una l'inversa
    dell'altra: convertire piu' avanti le renderebbe asimmetriche.
    """
    offset = store_offset_of(variable)
    if offset == 0.0:
        return values
    convertiti = np.asarray(values, dtype=np.float32) + np.float32(offset)
    return convertiti.astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class NormStats:
    """Media e deviazione standard per variabile, con la trasformazione usata."""

    mean: dict[str, float]
    std: dict[str, float]
    transform: dict[str, str]
    scale: dict[str, float]
    computed_on_split: str

    def normalize(self, variable: str, values: np.ndarray) -> np.ndarray:
        self._require(variable)
        trasformati = apply_transform(values, self.transform[variable], self.scale[variable])
        if not isinstance(trasformati, np.ndarray) or trasformati.ndim == 0:
            return (trasformati - self.mean[variable]) / self.std[variable]
        # Le stesse due operazioni di (x - media) / dev, senza temporanei da campo intero in piu'.
        risultato = np.subtract(
            trasformati, self.mean[variable], out=None if trasformati is values else trasformati
        )
        return np.divide(risultato, self.std[variable], out=risultato)

    def denormalize(self, variable: str, values: np.ndarray) -> np.ndarray:
        """Riporta valori normalizzati alle unita' fisiche della variabile."""
        self._require(variable)
        trasformati = values * self.std[variable] + self.mean[variable]
        return invert_transform(trasformati, self.transform[variable], self.scale[variable])

    def _require(self, variable: str) -> None:
        if variable not in self.mean:
            raise FeatureError(
                f"Mancano le statistiche di normalizzazione per {variable!r}. "
                f"Disponibili: {sorted(self.mean)}"
            )

    def to_table(self) -> pl.DataFrame:
        righe = [
            {
                "variable": variabile,
                "transform": self.transform[variabile],
                "transform_scale": self.scale[variabile],
                "mean": self.mean[variabile],
                "std": self.std[variabile],
                "minimum": float("nan"),
                "maximum": float("nan"),
                "n_values": 0,
                "computed_on_split": self.computed_on_split,
            }
            for variabile in sorted(self.mean)
        ]
        return cast_to_schema(pl.DataFrame(righe), NORM_STATS)

    @classmethod
    def from_table(cls, table: pl.DataFrame) -> NormStats:
        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        transform: dict[str, str] = {}
        scale: dict[str, float] = {}
        split = ""
        for riga in table.iter_rows(named=True):
            nome = riga["variable"]
            mean[nome] = float(riga["mean"])
            std[nome] = float(riga["std"])
            transform[nome] = riga["transform"]
            scale[nome] = float(riga["transform_scale"])
            split = riga["computed_on_split"]
        return cls(
            mean=mean,
            std=std,
            transform=transform,
            scale=scale,
            computed_on_split=split,
        )


class _Accumulator:
    """Somma e somma dei quadrati, per calcolare media e varianza in un solo passaggio.

    Serve perche' gli slot di train non entrano in memoria tutti insieme: due anni di
    dati a piena risoluzione sono decine di gigabyte.
    """

    __slots__ = ("count", "total", "total_squared")

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.total_squared = 0.0

    def update(self, values: np.ndarray) -> None:
        finiti = values[np.isfinite(values)].astype(np.float64)
        if finiti.size == 0:
            return
        self.count += finiti.size
        self.total += float(finiti.sum())
        self.total_squared += float(np.square(finiti).sum())

    def result(self) -> tuple[float, float]:
        if self.count == 0:
            raise FeatureError("Nessun valore finito per calcolare le statistiche")
        media = self.total / self.count
        varianza = max(self.total_squared / self.count - media * media, 0.0)
        return media, max(varianza**0.5, MIN_STD)


def compute_norm_stats(
    reader: SlotReader,
    variables: Sequence[str],
    slot_indices: Sequence[int],
    *,
    split_name: str = "train",
    batch_slots: int = 64,
) -> NormStats:
    """Statistiche di normalizzazione sugli slot indicati, letti a blocchi.

    `slot_indices` deve contenere **solo** slot di train: e' questa restrizione a
    impedire che informazione del futuro entri nella normalizzazione.
    """
    if not slot_indices:
        raise FeatureError("Servono slot di train per calcolare le statistiche")

    accumulatori = {nome: _Accumulator() for nome in variables}
    dichiarate = {nome: transform_of(nome) for nome in variables}
    trasformazioni = {nome: coppia[0] for nome, coppia in dichiarate.items()}
    scale = {nome: coppia[1] for nome, coppia in dichiarate.items()}
    ordinati = sorted(slot_indices)

    for inizio in range(0, len(ordinati), batch_slots):
        blocco = ordinati[inizio : inizio + batch_slots]
        letti = reader.read_slots(blocco, variables)
        for nome in variables:
            accumulatori[nome].update(
                apply_transform(letti[nome], trasformazioni[nome], scale[nome])
            )

    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for nome in variables:
        media, deviazione = accumulatori[nome].result()
        mean[nome] = media
        std[nome] = deviazione
    return NormStats(
        mean=mean,
        std=std,
        transform=trasformazioni,
        scale=scale,
        computed_on_split=split_name,
    )


# --------------------------------------------------------------------------- #
# Lettore degli slot
# --------------------------------------------------------------------------- #

TENTATIVI_LETTURA = 8


def ritenta_se_bloccato[**P, R](leggi: Callable[P, R]) -> Callable[P, R]:
    """Ripete una lettura dagli store se un file e' bloccato da un altro processo."""

    @functools.wraps(leggi)
    def con_ritentativi(*args: P.args, **kwargs: P.kwargs) -> R:
        # OneDrive blocca per qualche istante i file che sincronizza (05/11: 4 corse cadute).
        for tentativo in range(TENTATIVI_LETTURA - 1):
            try:
                return leggi(*args, **kwargs)
            except PermissionError:
                time.sleep(min(30.0, 0.5 * 2**tentativo))
        return leggi(*args, **kwargs)

    return con_ritentativi


class SlotReader:
    """Accesso alle variabili dello store, con la velocita' del vento derivata.

    Isola il resto del modulo dal formato di archiviazione: le funzioni di feature
    ricevono array e non sanno se provengono da Zarr, da un test o dalla memoria.
    """

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._arrays = arrays

    @property
    def n_slots(self) -> int:
        for array in self._arrays.values():
            if array.ndim == 3:
                return int(array.shape[0])
        raise FeatureError(
            "Nessuna variabile con asse degli istanti: il lettore contiene solo "
            "campi statici e non puo' dire quanti istanti esistano"
        )

    @ritenta_se_bloccato
    def read_slots(
        self, slot_indices: Sequence[int], variables: Iterable[str]
    ) -> dict[str, np.ndarray]:
        indici = np.asarray(slot_indices, dtype=int)
        letti: dict[str, np.ndarray] = {}
        for nome in variables:
            if nome == WIND_SPEED:
                letti[nome] = wind_speed(
                    self._arrays[WIND_COMPONENTS[0]][indici],
                    self._arrays[WIND_COMPONENTS[1]][indici],
                )
                continue
            if nome not in self._arrays:
                raise FeatureError(
                    f"Variabile assente dallo store: {nome!r}. Disponibili: {sorted(self._arrays)}"
                )
            letti[nome] = to_working_units(nome, self._estrai(nome, indici))
        return letti

    def _estrai(self, nome: str, indici: np.ndarray) -> np.ndarray:
        """Riporta la variabile sull'asse degli istanti richiesto.

        Un campo statico e' memorizzato come (lat, lon) e non ha l'asse degli istanti:
        indicizzarlo con uno slot restituirebbe una riga della griglia invece del campo,
        in silenzio finche' l'indice resta sotto il numero di righe. Va replicato, non
        indicizzato, cosi' chi legge ottiene sempre la stessa prima dimensione.
        """
        dato = self._arrays[nome]
        if dato.ndim == 2:
            campo = np.asarray(dato, dtype=np.float32)
            return np.broadcast_to(campo, (len(indici), *campo.shape))
        return np.asarray(dato[indici], dtype=np.float32)


def wind_speed(u_component: np.ndarray, v_component: np.ndarray) -> np.ndarray:
    """Intensita' del vento dalle due componenti."""
    return np.hypot(
        np.asarray(u_component, dtype=np.float32), np.asarray(v_component, dtype=np.float32)
    )


# --------------------------------------------------------------------------- #
# Costruzione del tensore di input
# --------------------------------------------------------------------------- #


def latitude_channels(latitudes: np.ndarray, n_lon: int) -> np.ndarray:
    """Due canali costanti per riga: latitudine normalizzata e suo coseno.

    Il coseno da' il fattore di convergenza dei meridiani, la latitudine normalizzata
    da' il gradiente nord-sud: insieme distinguono emisferi e fascia climatica.
    """
    lat = np.asarray(latitudes, dtype=np.float32).reshape(-1, 1)
    normalizzata = np.broadcast_to(lat / 90.0, (lat.shape[0], n_lon))
    coseno = np.broadcast_to(np.cos(np.deg2rad(lat)), (lat.shape[0], n_lon))
    return np.stack([normalizzata, coseno]).astype(np.float32)


def longitude_channel(longitudes: np.ndarray, n_lat: int) -> np.ndarray:
    """Canale di longitudine normalizzato su [-1, 1], costante per colonna."""
    lon = np.asarray(longitudes, dtype=np.float32).reshape(1, -1)
    return np.broadcast_to(lon / 180.0, (n_lat, lon.shape[1])).astype(np.float32)


def coast_distance_channel(
    static_fields: dict[str, np.ndarray], latitudes: np.ndarray, longitudes: np.ndarray
) -> np.ndarray:
    """Distanza dalla costa marina, terra positiva, come asinh(km / COAST_SCALE_KM).

    Va calcolata sul dominio intero: su un ritaglio la costa fuori bordo sparirebbe.
    """
    distanza = signed_coast_distance_km(
        static_fields[LAND_SEA_VARIABLE],
        latitudes,
        longitudes,
        static_fields.get(LAKE_VARIABLE),
    )
    return np.arcsinh(distanza / COAST_SCALE_KM).astype(np.float32)


def _solar_time_at_lag(reference_time: datetime, slot_hours: Sequence[int], lag: int) -> datetime:
    """Restituisce lo slot calendario posto a ``lag`` passi dal riferimento."""
    ore = sorted({int(ora) for ora in slot_hours})
    if not ore:
        raise FeatureError("Il layout richiede almeno uno slot orario per il sole")
    if reference_time.hour not in ore:
        raise FeatureError(
            f"L ora di riferimento {reference_time.hour} non appartiene agli slot {ore}"
        )

    posizione = ore.index(reference_time.hour)
    giorno = reference_time.date()
    direzione = -1 if lag > 0 else 1
    for _ in range(abs(lag)):
        posizione += direzione
        if posizione < 0:
            posizione = len(ore) - 1
            giorno -= timedelta(days=1)
        elif posizione == len(ore):
            posizione = 0
            giorno += timedelta(days=1)
    return reference_time.replace(
        year=giorno.year, month=giorno.month, day=giorno.day, hour=ore[posizione]
    )


def build_input_tensor(
    layout: InputLayout,
    window: dict[str, np.ndarray],
    stats: NormStats,
    *,
    static_fields: dict[str, np.ndarray] | None = None,
    latitudes: np.ndarray | None = None,
    longitudes: np.ndarray | None = None,
    reference_time: datetime | None = None,
    slot_hours: Sequence[int] | None = None,
    topography: dict[str, np.ndarray] | None = None,
    coast_distance: np.ndarray | None = None,
    imerg_masked_slots: int = 0,
    neve_satellite: np.ndarray | None = None,
    correzione_ifs: dict[str, np.ndarray] | None = None,
    provenienza_ifs: float = 0.0,
) -> np.ndarray:
    """Impila i canali di input per una singola finestra.

    `window` contiene, per ogni variabile dinamica, un array `(input_slots, H, W)` in
    ordine cronologico. L'ordine dei canali prodotti coincide, per costruzione, con
    quello dichiarato da `layout`. Con IMERG nel layout, `imerg_masked_slots` slot piu'
    recenti valgono come non pubblicati: valore 0 e disponibilita' 0, come i NaN.
    Con la neve da satellite, `neve_satellite` e' `(2, H, W)` nell'ordine di `NEVE_CANALI`. Con le
    stazioni, `window` ha anche i campi di `STAZIONI_CANALI` (NaN dove nessuna stazione).
    Con la correzione IFS, `correzione_ifs` da' per variabile `(slot del giorno, H, W)`, la
    correzione da sommare al grezzo all'ora UTC dell'ultimo slot e degli slot prima; le
    variabili assenti valgono 0. `provenienza_ifs` riempie il canale di provenienza.
    """
    attesi = layout.input_slots
    primo = next(iter(window.values()))
    if primo.shape[0] != attesi:
        raise FeatureError(f"La finestra ha {primo.shape[0]} slot, il layout ne richiede {attesi}")
    altezza, larghezza = primo.shape[-2:]

    # Le variabili dinamiche si normalizzano una volta sola e si riusano per stato,
    # tendenze e vento: ricalcolarle per ogni canale triplicherebbe il lavoro.
    normalizzate: dict[str, np.ndarray] = {}
    for variabile in layout.dynamic_variables:
        if variabile not in window:
            raise FeatureError(f"Manca la variabile {variabile!r} nella finestra")
        normalizzate[variabile] = stats.normalize(variabile, window[variabile])
    if layout.include_wind_speed:
        velocita = wind_speed(window[WIND_COMPONENTS[0]], window[WIND_COMPONENTS[1]])
        normalizzate[WIND_SPEED] = stats.normalize(WIND_SPEED, velocita)
    imerg_disponibile: np.ndarray | None = None
    if layout.include_imerg:
        if IMERG_VARIABLE not in window:
            raise FeatureError(f"Manca {IMERG_VARIABLE!r} nella finestra")
        grezzo = window[IMERG_VARIABLE]
        imerg_disponibile = np.isfinite(grezzo)
        if imerg_masked_slots > 0:
            imerg_disponibile[-imerg_masked_slots:] = False
        normalizzate[IMERG_VARIABLE] = np.where(
            imerg_disponibile, stats.normalize(IMERG_VARIABLE, np.nan_to_num(grezzo)), 0.0
        ).astype(np.float32)
    nuvole_disponibili: np.ndarray | None = None
    if layout.include_nuvole_satellite:
        if NUVOLE_VARIABLE not in window:
            raise FeatureError(f"Manca {NUVOLE_VARIABLE!r} nella finestra")
        nuvole_disponibili = np.isfinite(window[NUVOLE_VARIABLE])
        normalizzate[NUVOLE_VARIABLE] = np.nan_to_num(window[NUVOLE_VARIABLE]).astype(np.float32)
    if layout.include_neve_satellite and (
        neve_satellite is None or neve_satellite.shape != (len(NEVE_CANALI), altezza, larghezza)
    ):
        raise FeatureError(
            f"Il layout richiede la neve da satellite {(len(NEVE_CANALI), altezza, larghezza)}"
        )
    stazioni: dict[str, np.ndarray] = {}
    stazioni_disponibili: dict[str, np.ndarray] = {}
    if layout.include_stazioni:
        for nome, sorgente in STAZIONI_CANALI:
            if nome not in window:
                raise FeatureError(f"Manca {nome!r} nella finestra")
            disponibile = np.isfinite(window[nome])
            stazioni[nome] = np.where(
                disponibile, stats.normalize(sorgente, np.nan_to_num(window[nome])), 0.0
            ).astype(np.float32)
            stazioni_disponibili[nome] = disponibile

    canali = np.empty((layout.n_channels, altezza, larghezza), dtype=np.float32)
    tempo: np.ndarray | None = None
    # Gia' pronti se il chiamante li conserva: dipendono dalla sola quota, che e' statica.
    topografia: dict[str, np.ndarray] | None = topography
    solare: dict[int, dict[str, np.ndarray]] = {}
    # Lo store salva istanti UTC senza fuso; la geometria solare li vuole espliciti.
    istante_utc = (
        reference_time.replace(tzinfo=UTC)
        if reference_time is not None and reference_time.tzinfo is None
        else reference_time
    )

    for canale in layout.channels:
        if canale.group in (GROUP_STATE, GROUP_WIND, GROUP_IMERG, GROUP_NUVOLE):
            # lag 0 e' l'ultimo slot della finestra.
            canali[canale.index] = normalizzate[canale.source_variable][attesi - 1 - canale.lag]
        elif canale.group == GROUP_IMERG_DISPONIBILE:
            assert imerg_disponibile is not None
            canali[canale.index] = imerg_disponibile[attesi - 1 - canale.lag]
        elif canale.group == GROUP_NUVOLE_DISPONIBILE:
            assert nuvole_disponibili is not None
            canali[canale.index] = nuvole_disponibili[attesi - 1 - canale.lag]
        elif canale.group == GROUP_NEVE:
            assert neve_satellite is not None
            canali[canale.index] = neve_satellite[NEVE_CANALI.index(canale.name)]
        elif canale.group == GROUP_STAZIONI:
            nome = canale.name.rsplit("_t-", 1)[0]
            canali[canale.index] = stazioni[nome][attesi - 1 - canale.lag]
        elif canale.group == GROUP_STAZIONI_DISPONIBILE:
            nome = canale.name.rsplit("_disp_t-", 1)[0]
            canali[canale.index] = stazioni_disponibili[nome][attesi - 1 - canale.lag]
        elif canale.group == GROUP_TENDENCY:
            serie = normalizzate[canale.source_variable]
            canali[canale.index] = serie[attesi - 1] - serie[attesi - 1 - canale.lag]
        elif canale.group == GROUP_STATIC:
            if static_fields is None or canale.source_variable not in static_fields:
                raise FeatureError(
                    f"Il layout richiede il campo statico {canale.source_variable!r}"
                )
            canali[canale.index] = stats.normalize(
                canale.source_variable, static_fields[canale.source_variable]
            )
        elif canale.group == GROUP_TOPOGRAPHY:
            if static_fields is None or ELEVATION_VARIABLE not in static_fields:
                raise FeatureError(
                    f"I descrittori topografici richiedono il campo statico {ELEVATION_VARIABLE!r}"
                )
            if topografia is None:
                # Calcolati una volta per finestra e non una volta per canale: sono
                # sette descrittori che condividono le stesse finestre scorrevoli.
                topografia = descrittori(
                    static_fields[ELEVATION_VARIABLE], layout.topographic_radii
                )
            canali[canale.index] = topografia[canale.name]
        elif canale.group == GROUP_LATITUDE:
            if latitudes is None:
                raise FeatureError("Il layout richiede le latitudini della griglia")
            coppia = latitude_channels(latitudes, larghezza)
            canali[canale.index] = coppia[0] if canale.name == "lat_norm" else coppia[1]
        elif canale.group == GROUP_LONGITUDE:
            if longitudes is None:
                raise FeatureError("Il layout richiede le longitudini della griglia")
            canali[canale.index] = longitude_channel(longitudes, altezza)
        elif canale.group == GROUP_SOLAR:
            if istante_utc is None or latitudes is None or longitudes is None or slot_hours is None:
                raise FeatureError("Il layout richiede tempo, slot e coordinate per il sole")
            if canale.lag not in solare:
                istante_solare = _solar_time_at_lag(istante_utc, slot_hours, canale.lag)
                declinazione, zenith, toa = solar_geometry(istante_solare, latitudes, longitudes)
                solare[canale.lag] = {
                    "solar_declination_rad": np.full(
                        (altezza, larghezza), declinazione, dtype=np.float32
                    ),
                    "solar_zenith_cos": zenith,
                    "toa_insolation_ratio": toa / SOLAR_CONSTANT_W_M2,
                }
            canali[canale.index] = solare[canale.lag][canale.source_variable]
        elif canale.group == GROUP_EXPOSURE:
            if (
                istante_utc is None
                or latitudes is None
                or longitudes is None
                or slot_hours is None
                or static_fields is None
                or ELEVATION_VARIABLE not in static_fields
            ):
                raise FeatureError(
                    "Il layout richiede tempo, slot, coordinate e quota per i versanti"
                )
            if canale.source_variable == "daylight_fraction":
                durata = daylight_fraction(istante_utc, latitudes)
                canali[canale.index] = np.broadcast_to(durata[:, None], (altezza, larghezza))
            else:
                canali[canale.index] = slope_solar_exposure(
                    _solar_time_at_lag(istante_utc, slot_hours, canale.lag),
                    latitudes,
                    longitudes,
                    static_fields[ELEVATION_VARIABLE],
                )
        elif canale.group == GROUP_COAST:
            if coast_distance is None:
                if static_fields is None or latitudes is None or longitudes is None:
                    raise FeatureError("Il layout richiede campi statici e coordinate per la costa")
                coast_distance = coast_distance_channel(static_fields, latitudes, longitudes)
            canali[canale.index] = coast_distance
        elif canale.group == GROUP_TIME:
            if reference_time is None or slot_hours is None:
                raise FeatureError("Il layout richiede l'istante di riferimento")
            if tempo is None:
                tempo = time_encoding([reference_time], slot_hours)[0]
            posizione = TIME_CHANNEL_NAMES.index(canale.name)
            canali[canale.index] = tempo[posizione]
        elif canale.group == GROUP_CORREZIONE_IFS:
            # Divisa per la deviazione della variabile: grezzo + correzione resta l'analisi
            # corretta anche normalizzata, perche' le variabili di stato non hanno trasformazioni.
            if correzione_ifs is not None and canale.source_variable in correzione_ifs:
                canali[canale.index] = (
                    correzione_ifs[canale.source_variable][canale.lag]
                    / stats.std[canale.source_variable]
                )
            else:
                canali[canale.index] = 0.0
        elif canale.group == GROUP_PROVENIENZA_IFS:
            canali[canale.index] = provenienza_ifs
        else:  # pragma: no cover - il layout non produce altri gruppi
            raise FeatureError(f"Gruppo di canali sconosciuto: {canale.group!r}")

    return canali


def n_caratteristiche_stazione(input_slots: int) -> int:
    """Lunghezza del token di una stazione con `input_slots` slot d'ingresso."""
    return len(STAZIONE_GEOMETRIA) + len(STAZIONE_DESCRITTORI) + 4 * input_slots


def token_stazioni(
    t2m: np.ndarray, tp: np.ndarray, metadati: np.ndarray, stats: NormStats
) -> np.ndarray:
    """Token `(stazione, caratteristica)` di una finestra.

    `t2m` e `tp` sono `(slot, stazione)` nelle unita' di lavoro, alla quota della stazione e NaN
    dove manca il dato; `metadati` e' `(stazione, geometria + descrittori)`. I valori diventano
    0 dove mancano, con la disponibilita' a dirlo.
    """
    disponibile_t2m = np.isfinite(t2m)
    disponibile_tp = np.isfinite(tp)
    t2m_norm = np.where(disponibile_t2m, stats.normalize("t2m", np.nan_to_num(t2m)), 0.0)
    tp_norm = np.where(disponibile_tp, stats.normalize("tp", np.nan_to_num(tp)), 0.0)
    return np.concatenate(
        [metadati, t2m_norm.T, tp_norm.T, disponibile_t2m.T, disponibile_tp.T], axis=1
    ).astype(np.float32)


__all__ = [
    "ELEVATION_VARIABLE",
    "GROUP_CORREZIONE_IFS",
    "GROUP_IMERG",
    "GROUP_IMERG_DISPONIBILE",
    "GROUP_LATITUDE",
    "GROUP_LONGITUDE",
    "GROUP_NEVE",
    "GROUP_NUVOLE",
    "GROUP_NUVOLE_DISPONIBILE",
    "GROUP_PROVENIENZA_IFS",
    "GROUP_SOLAR",
    "GROUP_STATE",
    "GROUP_STATIC",
    "GROUP_STAZIONI",
    "GROUP_STAZIONI_DISPONIBILE",
    "GROUP_TENDENCY",
    "GROUP_TIME",
    "GROUP_TOPOGRAPHY",
    "GROUP_WIND",
    "IMERG_VARIABLE",
    "NEVE_CANALI",
    "NUVOLE_VARIABLE",
    "RETI_STAZIONI",
    "STAZIONE_DESCRITTORI",
    "STAZIONE_GEOMETRIA",
    "STAZIONI_CANALI",
    "STAZIONI_T2M",
    "STAZIONI_TP",
    "WIND_SPEED",
    "ChannelSpec",
    "FeatureError",
    "InputLayout",
    "NormStats",
    "SlotReader",
    "apply_transform",
    "build_input_tensor",
    "compute_norm_stats",
    "latitude_channels",
    "longitude_channel",
    "n_caratteristiche_stazione",
    "store_offset_of",
    "to_working_units",
    "token_stazioni",
    "transform_of",
    "wind_speed",
]
