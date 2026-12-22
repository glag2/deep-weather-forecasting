"""Configurazione validata del progetto.

Un solo oggetto ``Config`` descrive area, periodo, variabili, finestre temporali,
modello e percorsi, cosi' che download, preprocessing, training e inferenza non
possano divergere su parametri condivisi (griglia, slot orari, lista variabili).
"""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from dwf.slots import (
    SplitLayout,
    accumulation_coverage,
    build_rolling_folds,
    build_split_layout,
    days_for_month,
    months_between,
    required_hours,
    shift_layout,
    slot_times_between,
    trailing_required_hours,
    validate_accumulation_fits,
)
from dwf.variables import VariableSpec, pressure_spec, spec_by_cds_name

# Risoluzione nativa di ERA5 single levels: qualunque `grid` richiesto al CDS
# deve esserne un multiplo, altrimenti MARS interpola creando punti non allineati.
NATIVE_GRID_DEG = 0.25


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RegionConfig(_Base):
    """Ritaglio geografico richiesto al CDS."""

    name: str = "euro_atlantic"
    north: Annotated[float, Field(ge=-90.0, le=90.0)]
    west: Annotated[float, Field(ge=-180.0, le=180.0)]
    south: Annotated[float, Field(ge=-90.0, le=90.0)]
    east: Annotated[float, Field(ge=-180.0, le=180.0)]
    grid: Annotated[float, Field(gt=0.0, le=10.0)] | None = NATIVE_GRID_DEG

    @model_validator(mode="after")
    def _check_extent(self) -> Self:
        if self.north <= self.south:
            raise ValueError(f"north ({self.north}) deve essere maggiore di south ({self.south})")
        if self.east <= self.west:
            raise ValueError(f"east ({self.east}) deve essere maggiore di west ({self.west})")
        step = self.grid_step
        # Controllo piu' fondamentale per primo: se il passo non e' un multiplo del
        # nativo, il messaggio sull'allineamento dell'estensione sarebbe fuorviante.
        ratio = step / NATIVE_GRID_DEG
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"grid ({step}) non e' un multiplo della risoluzione nativa "
                f"{NATIVE_GRID_DEG}: MARS interpolerebbe su punti non allineati."
            )
        extents = (
            ("latitudine", self.north - self.south),
            ("longitudine", self.east - self.west),
        )
        for label, span in extents:
            n_steps = span / step
            if abs(n_steps - round(n_steps)) > 1e-6:
                raise ValueError(
                    f"L'estensione in {label} ({span}) non e' un multiplo intero della "
                    f"griglia ({step}): la griglia risultante non sarebbe allineata."
                )
        return self

    @property
    def grid_step(self) -> float:
        return NATIVE_GRID_DEG if self.grid is None else self.grid

    @property
    def n_lat(self) -> int:
        return round((self.north - self.south) / self.grid_step) + 1

    @property
    def n_lon(self) -> int:
        return round((self.east - self.west) / self.grid_step) + 1

    @property
    def cds_area(self) -> list[float]:
        """Area nell'ordine richiesto dal CDS: [North, West, South, East]."""
        return [self.north, self.west, self.south, self.east]

    @property
    def latitudes(self) -> np.ndarray:
        """Latitudini della griglia, **decrescenti** come le fornisce ERA5."""
        return np.linspace(self.north, self.south, self.n_lat)

    @property
    def longitudes(self) -> np.ndarray:
        """Longitudini della griglia, crescenti."""
        return np.linspace(self.west, self.east, self.n_lon)


class TimeConfig(_Base):
    """Periodo storico e cadenza degli slot previsti."""

    start: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    end: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    slot_hours: Annotated[list[Annotated[int, Field(ge=0, le=23)]], Field(min_length=1)]
    accum_window_hours: Annotated[int, Field(ge=1, le=24)] = 8
    # `precedente`: la finestra termina sullo slot, come i cumulati ECMWF (fase 2).
    accum_alignment: Literal["centrata", "precedente"] = "centrata"
    accumulated_download_hours: list[Annotated[int, Field(ge=0, le=23)]] = []

    @model_validator(mode="after")
    def _check_period(self) -> Self:
        # La regex accetta la forma ma non la validita': 2024-02-31 la supererebbe.
        try:
            start_date, end_date = self.start_date, self.end_date
        except ValueError as exc:
            raise ValueError(f"data non valida: {exc}") from None
        if start_date > end_date:
            raise ValueError(f"start ({self.start}) successivo a end ({self.end})")
        if sorted(self.slot_hours) != self.slot_hours:
            raise ValueError("slot_hours deve essere ordinato in modo crescente")
        if len(set(self.slot_hours)) != len(self.slot_hours):
            raise ValueError("slot_hours contiene duplicati")
        if self.accum_alignment == "centrata":
            validate_accumulation_fits(self.slot_hours, self.accum_window_hours)
        return self

    @property
    def accumulation_coverage(self) -> tuple[int, int]:
        """Ore del giorno coperte dalle finestre di accumulo e conteggi ridondanti."""
        if self.accum_alignment == "precedente":
            coperte = len(trailing_required_hours(self.slot_hours, self.accum_window_hours))
            return coperte, len(self.slot_hours) * self.accum_window_hours - coperte
        return accumulation_coverage(self.slot_hours, self.accum_window_hours)

    @property
    def hourly_hours(self) -> list[int]:
        """Ore da richiedere al CDS per le variabili cumulate."""
        if self.accum_alignment == "precedente":
            ore = trailing_required_hours(self.slot_hours, self.accum_window_hours)
        else:
            ore = required_hours(self.slot_hours, self.accum_window_hours)
        return sorted(set(ore) | set(self.accumulated_download_hours))

    @property
    def slots_per_day(self) -> int:
        return len(self.slot_hours)

    @property
    def start_date(self) -> date:
        return date.fromisoformat(self.start)

    @property
    def end_date(self) -> date:
        return date.fromisoformat(self.end)

    def months(self) -> list[tuple[int, int]]:
        """Mesi toccati dal periodo, estremi inclusi. Il primo e l'ultimo sono parziali."""
        return months_between(self.start_date, self.end_date)

    def days_in_month(self, year: int, month: int) -> list[int]:
        """Giorni da richiedere per quel mese, limitati al periodo configurato."""
        return days_for_month(year, month, self.start_date, self.end_date)

    def slot_times(self) -> list[datetime]:
        """Tutti gli istanti di slot attesi nel periodo, in ordine crescente."""
        return slot_times_between(self.start_date, self.end_date, self.slot_hours)

    @property
    def n_slots(self) -> int:
        """Numero di slot attesi se non manca nulla."""
        n_days = (self.end_date - self.start_date).days + 1
        return n_days * self.slots_per_day


class PressureLevelConfig(_Base):
    """Una variabile ERA5 richiesta a un singolo livello di pressione."""

    variable: str
    level: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")
    def _check_registered(self) -> Self:
        # `pressure_spec` segnala nome e livello sconosciuti con KeyError, che pydantic
        # non converte in ValidationError.
        try:
            pressure_spec(self.variable, self.level)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from None
        return self

    @property
    def spec(self) -> VariableSpec:
        """Spec con il nome interno univoco (variabile + livello)."""
        return pressure_spec(self.variable, self.level)


class VariablesConfig(_Base):
    """Variabili richieste al CDS, divise per modalita' di campionamento."""

    instantaneous: Annotated[list[str], Field(min_length=1)]
    accumulated: list[str] = []
    static: list[str] = []
    # Campi su livelli di pressione: collection CDS distinta e parametro `pressure_level`
    # in piu'. Campionati agli slot come gli istantanei di superficie.
    pressure: list[PressureLevelConfig] = []

    @model_validator(mode="after")
    def _check_pressure(self) -> Self:
        coppie = [(entry.variable, entry.level) for entry in self.pressure]
        if len(set(coppie)) != len(coppie):
            raise ValueError("variables.pressure contiene duplicati (variabile, livello)")
        return self

    @model_validator(mode="after")
    def _check_kinds(self) -> Self:
        for field_name in ("instantaneous", "accumulated", "static"):
            names = getattr(self, field_name)
            if len(set(names)) != len(names):
                raise ValueError(f"variables.{field_name} contiene duplicati")
            for name in names:
                # `spec_by_cds_name` segnala un nome sconosciuto con KeyError, che
                # pydantic non converte in ValidationError: solo ValueError e
                # AssertionError vengono catturati. Senza questa conversione un
                # refuso nello YAML produrrebbe un traceback grezzo.
                try:
                    spec = spec_by_cds_name(name)
                except KeyError as exc:
                    raise ValueError(exc.args[0]) from None
                if spec.kind != field_name:
                    raise ValueError(
                        f"{name!r} e' registrata come {spec.kind!r} ma compare in "
                        f"variables.{field_name}"
                    )
        return self

    @property
    def dynamic_cds_names(self) -> list[str]:
        """Nomi CDS dei soli campi di superficie: i livelli di pressione stanno a parte.

        Lo stesso nome CDS puo' comparire a piu' livelli, quindi per quelli non esiste un
        elenco di nomi univoci: usare `pressure_specs`.
        """
        return [*self.instantaneous, *self.accumulated]

    @property
    def pressure_specs(self) -> list[VariableSpec]:
        return [entry.spec for entry in self.pressure]

    def pressure_by_level(self) -> dict[int, tuple[str, ...]]:
        """Nomi CDS raggruppati per livello, in ordine di livello crescente.

        Il CDS restituisce il prodotto cartesiano di `variable` x `pressure_level`:
        raggruppare per livello e' quindi il solo modo di chiedere insiemi diversi di
        variabili a livelli diversi senza scaricare campi non richiesti.
        """
        gruppi: dict[int, list[str]] = {}
        for entry in self.pressure:
            gruppi.setdefault(entry.level, []).append(entry.variable)
        return {livello: tuple(gruppi[livello]) for livello in sorted(gruppi)}

    @property
    def dynamic_specs(self) -> list[VariableSpec]:
        # I livelli di pressione stanno in coda: l'ordine dei canali di input segue
        # questa lista, e anteporli sposterebbe tutti i canali esistenti.
        return [spec_by_cds_name(name) for name in self.dynamic_cds_names] + self.pressure_specs

    @property
    def static_specs(self) -> list[VariableSpec]:
        return [spec_by_cds_name(name) for name in self.static]

    @property
    def dynamic_short_names(self) -> list[str]:
        return [spec.short_name for spec in self.dynamic_specs]

    @property
    def static_short_names(self) -> list[str]:
        return [spec.short_name for spec in self.static_specs]


class TargetConfig(_Base):
    """Una variabile prevista e il tipo di testa probabilistica che la modella.

    - ``gaussian``: media e log-varianza, loss NLL gaussiana. Per variabili continue
      e approssimativamente simmetriche come la temperatura.
    - ``hurdle``: probabilita' di superare ``threshold`` piu' quantita' condizionata.
      Necessaria per la precipitazione, che ha una massa di probabilita' concentrata
      esattamente in zero e che una gaussiana non puo' rappresentare.
    - ``fraction_of``: logit del rapporto rispetto a una variabile di riferimento,
      addestrato solo dove il riferimento supera la propria soglia. Modella "nevica
      invece di piovere" senza dover prevedere due volte la quantita' totale.
    """

    name: str
    head: Literal["gaussian", "hurdle", "fraction_of"]
    # Soglia in unita' fisiche della variabile; obbligatoria per `hurdle`.
    threshold: Annotated[float, Field(ge=0.0)] | None = None
    # Variabile di riferimento; obbligatoria per `fraction_of`.
    reference: str | None = None
    # Solo per `fraction_of` (neve): soglie in mm di SWE fresca su 24 h. Ogni soglia aggiunge
    # un logit di superamento, addestrato sulla somma degli ultimi 4 slot (todo 7.1).
    soglie_24h_mm: list[Annotated[float, Field(gt=0.0)]] | None = None
    # Frequenza climatologica su terra di ogni evento di soglia nel train: la testa k pesa
    # H(p_0) / H(p_k), con H l'entropia binaria (prova E, todo A16).
    soglie_24h_frequenze: list[Annotated[float, Field(gt=0.0, lt=0.5)]] | None = None
    # Solo per `gaussian`: minimo e massimo fisici della variabile. La gaussiana e' censurata ai
    # due estremi (la nuvolosita' vale esattamente 0 o 1 in un terzo dei punti ERA5). Vuole
    # `loss_weights.gaussian_form: crps`.
    limiti: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _check_head_arguments(self) -> Self:
        if self.limiti is not None:
            if self.head != "gaussian":
                raise ValueError(
                    f"target {self.name!r}: 'limiti' e' ammesso solo con la testa 'gaussian'"
                )
            if not self.limiti[0] < self.limiti[1]:
                raise ValueError(f"target {self.name!r}: 'limiti' deve essere [minimo, massimo]")
        if self.head == "hurdle" and self.threshold is None:
            raise ValueError(f"target {self.name!r}: la testa 'hurdle' richiede 'threshold'")
        if self.head == "fraction_of":
            if self.reference is None:
                raise ValueError(
                    f"target {self.name!r}: la testa 'fraction_of' richiede 'reference'"
                )
            if self.reference == self.name:
                raise ValueError(f"target {self.name!r}: 'reference' non puo' essere se stessa")
        if self.head != "hurdle" and self.threshold is not None:
            raise ValueError(
                f"target {self.name!r}: 'threshold' e' ammesso solo con la testa 'hurdle'"
            )
        if self.head != "fraction_of" and self.reference is not None:
            raise ValueError(
                f"target {self.name!r}: 'reference' e' ammesso solo con la testa 'fraction_of'"
            )
        if self.soglie_24h_mm is not None:
            if self.head != "fraction_of":
                raise ValueError(
                    f"target {self.name!r}: 'soglie_24h_mm' e' ammesso solo con 'fraction_of'"
                )
            if not self.soglie_24h_mm or self.soglie_24h_mm != sorted(set(self.soglie_24h_mm)):
                raise ValueError(
                    f"target {self.name!r}: 'soglie_24h_mm' deve essere crescente e senza doppioni"
                )
        if self.soglie_24h_frequenze is not None:
            if self.soglie_24h_mm is None:
                raise ValueError(
                    f"target {self.name!r}: 'soglie_24h_frequenze' richiede 'soglie_24h_mm'"
                )
            if len(self.soglie_24h_frequenze) != len(self.soglie_24h_mm):
                raise ValueError(
                    f"target {self.name!r}: 'soglie_24h_frequenze' vuole una frequenza per soglia"
                )
            if self.soglie_24h_frequenze != sorted(self.soglie_24h_frequenze, reverse=True):
                raise ValueError(
                    f"target {self.name!r}: 'soglie_24h_frequenze' non puo' crescere con la soglia"
                )
        return self

    @property
    def n_output_channels(self) -> int:
        """Canali prodotti per ogni lead time da questa testa."""
        base = {"gaussian": 2, "hurdle": 2, "fraction_of": 1}[self.head]
        return base + len(self.soglie_24h_mm or ())


class FeaturesConfig(_Base):
    """Canali derivati aggiunti allo stack di input."""

    tendency_lags: list[Annotated[int, Field(ge=1)]] = [1, 3, 9]
    include_wind_speed: bool = True
    include_time_encoding: bool = True
    include_static: bool = True
    include_latitude_encoding: bool = True
    include_longitude_encoding: bool = True
    include_solar_geometry: bool = False
    # Insolazione sul versante a t0 e a ogni slot previsto, piu' la durata del giorno.
    include_slope_exposure: bool = False
    # Distanza dalla costa marina con segno (terra positiva), come asinh(km / 50).
    include_coast_distance: bool = False
    # Raggi, in punti di griglia, dei descrittori topografici di vicinato ricavati dalla
    # quota. Vuoto significa disattivati: l'effetto va misurato prima di adottarlo.
    topographic_radii: list[Annotated[int, Field(ge=1)]] = []
    # Variabili dinamiche lette dallo store ma tolte dagli ingressi (restano bersagli):
    # serve a misurare un modello che in esercizio non riceve, per esempio, la pioggia.
    exclude_input_variables: list[str] = []
    # Pioggia osservata IMERG Late (store a 6 ore sotto data_root) come ingresso, con un
    # canale di disponibilita'. In esercizio gli ultimi slot non sono ancora pubblicati: in
    # addestramento se ne nascondono a caso fra [min, max], in valutazione sempre lo stesso
    # numero.
    include_imerg: bool = False
    imerg_store: str = "imerg_late_6h.zarr"
    imerg_mascherati_addestramento: list[Annotated[int, Field(ge=0)]] = [1, 3]
    imerg_mascherati_valutazione: Annotated[int, Field(ge=0)] = 2
    # Nuvole Meteosat (maschera CLM gia' sul reticolo e sull'asse di slot di ERA5, dal 2009):
    # per ogni slot d'ingresso frazione nuvolosa e disponibilita'.
    include_nuvole_satellite: bool = False
    nuvole_store: str = "msg_clm_griglia.zarr"
    # Neve MODIS/VIIRS giornaliera: per la finestra, neve sul sereno dell'ultimo giorno
    # abbastanza sereno e sua eta'. Il giorno prima esce circa un giorno dopo: il ritardo in
    # giorni e' a caso fra [min, max] in addestramento, fisso in valutazione.
    include_neve_satellite: bool = False
    neve_store: str = "neve_satellite.zarr"
    neve_ritardo_addestramento: list[Annotated[int, Field(ge=1)]] = [1, 2]
    neve_ritardo_valutazione: Annotated[int, Field(ge=1)] = 2
    # Stazioni in tempo reale (store sull'asse degli slot ERA5, `dwf.data.stazioni_ingresso`):
    # per ogni slot d'ingresso temperatura e pioggia a 6 ore nelle celle con stazioni, con la
    # disponibilita'.
    include_stazioni: bool = False
    stazioni_store: str = "stazioni_ingresso_una_6h.zarr"
    # Solo in addestramento: per finestra si estrae p uniforme in [0, valore] e ogni cella con
    # stazioni si spegne su tutta la finestra con probabilita' p, come una stazione che non
    # trasmette; 0 = mai. Le reti hanno storie di lunghezza diversa (Bolzano dal 2021).
    stazioni_spente_addestramento: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    # Stazioni come punti (`dwf.data.stazioni_ingresso`, store per stazione): un token per
    # stazione con posizione, quota e valori degli slot d'ingresso, nessun canale sulla griglia.
    # Lo spegnimento casuale qui vale per stazione.
    include_stazioni_puntuali: bool = False
    stazioni_punti_store: str = "stazioni_punti_6h.zarr"
    # Innesto INCA a 1 km (`dwf.data.inca`, `dwf.models.window_gist.innesto`): seconda griglia di
    # token sul riquadro INCA con i pixel a 1 km degli slot d'ingresso e, per `inca_bersagli`,
    # uscite a 1 km addestrate su INCA. Solo `window_gist`, senza ritagli.
    include_inca: bool = False
    inca_store: str = "inca_pdi_6h.zarr"
    # La v2 raccordata alla v1 riempie gli slot che la v1 non ha (dal 2027); None = solo v1.
    inca_store_v2: str | None = "inca_v2_pdi_6h.zarr"
    inca_raccordo: str | None = "raccordo_inca_v2_v1.npz"
    # La pioggia INCA e' esclusa: sul lato italiano il rapporto coi pluviometri ARPAV va da
    # 0,32 a 0,86 fra gli anni (verifica 2012-2026 del 26/11).
    inca_variabili: list[str] = ["t2m", "td2m", "u10", "v10", "gl"]
    inca_bersagli: list[str] = ["t2m", "td2m", "u10", "v10"]
    # Solo in addestramento: probabilita' che INCA manchi per tutta la finestra, come prima del
    # 2011 o in un'interruzione del servizio.
    inca_spenta_addestramento: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    # Ingressi grezzi con la correzione accanto (todo A26): per ogni variabile di stato, la
    # correzione IFS -> ERA5 attesa per cella, ora UTC e periodo dell'anno
    # (`scripts/stima_correzione_mensile.py`) alle ore UTC dell'ultimo slot d'ingresso e dei tre
    # precedenti, e un canale di provenienza: 1 con ingressi da analisi IFS, 0 con ERA5, dove
    # le correzioni valgono 0. Grezzo + correzione = analisi corretta.
    correzione_ifs_canali: bool = False
    correzione_ifs_mensile: str = "correzione_ifs_era5_mensile.npz"
    # ERA5 globale a 2 gradi come terza griglia di token (todo A27, `dwf.data.era5_globale`,
    # `dwf.models.window_gist.griglia_globale`): i 16 campi dello store negli slot d'ingresso,
    # in token che passano dagli stessi blocchi della rete. Solo `window_gist`, senza ritagli.
    include_era5_globale: bool = False
    era5_globale_store: str = "era5_globale_2p0.zarr"

    @model_validator(mode="after")
    def _check_lags(self) -> Self:
        if len(self.imerg_mascherati_addestramento) != 2 or (
            self.imerg_mascherati_addestramento[0] > self.imerg_mascherati_addestramento[1]
        ):
            raise ValueError("features.imerg_mascherati_addestramento deve essere [min, max]")
        if len(self.neve_ritardo_addestramento) != 2 or (
            self.neve_ritardo_addestramento[0] > self.neve_ritardo_addestramento[1]
        ):
            raise ValueError("features.neve_ritardo_addestramento deve essere [min, max]")
        if len(set(self.tendency_lags)) != len(self.tendency_lags):
            raise ValueError("features.tendency_lags contiene duplicati")
        if len(set(self.exclude_input_variables)) != len(self.exclude_input_variables):
            raise ValueError("features.exclude_input_variables contiene duplicati")
        if len(set(self.topographic_radii)) != len(self.topographic_radii):
            raise ValueError("features.topographic_radii contiene duplicati")
        if self.topographic_radii != sorted(self.topographic_radii):
            raise ValueError("features.topographic_radii deve essere crescente")
        if self.topographic_radii and not self.include_static:
            raise ValueError(
                "features.topographic_radii richiede include_static: i descrittori si "
                "ricavano dal campo di quota, che senza i campi statici non viene letto"
            )
        if (self.include_slope_exposure or self.include_coast_distance) and not (
            self.include_static
        ):
            raise ValueError(
                "features.include_slope_exposure e include_coast_distance richiedono "
                "include_static: si ricavano da quota e maschera terra/mare"
            )
        if self.include_stazioni and self.include_stazioni_puntuali:
            raise ValueError(
                "features.include_stazioni e include_stazioni_puntuali si escludono: le stesse "
                "stazioni entrerebbero due volte"
            )
        if self.include_inca:
            from dwf.data.inca import BERSAGLI_INCA_AMMESSI, VARIABILI_INCA

            for nome, valori, ammessi in (
                ("inca_variabili", self.inca_variabili, VARIABILI_INCA),
                ("inca_bersagli", self.inca_bersagli, BERSAGLI_INCA_AMMESSI),
            ):
                if len(set(valori)) != len(valori) or not set(valori) <= set(ammessi):
                    raise ValueError(
                        f"features.{nome} deve essere un sottoinsieme senza doppioni di {ammessi}"
                    )
            if not self.inca_variabili:
                raise ValueError("features.inca_variabili non puo' essere vuoto")
            if (self.inca_store_v2 is None) != (self.inca_raccordo is None):
                raise ValueError(
                    "features.inca_store_v2 e inca_raccordo vanno dati entrambi o nessuno"
                )
        return self


class WindowsConfig(_Base):
    """Lunghezza della finestra di input e dell'orizzonte previsto, in slot."""

    input_slots: Annotated[int, Field(ge=1)] = 21
    output_slots: Annotated[int, Field(ge=1)] = 9


class SplitConfig(_Base):
    """Suddivisione temporale contigua in train / validation / test."""

    mode: Literal["rolling", "chronological"] = "rolling"
    gap_slots: Annotated[int, Field(ge=0)] = 30

    # Usati solo con mode="chronological".
    train_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.7
    val_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.15

    # Usati solo con mode="rolling", espressi in giorni.
    initial_train_days: Annotated[int, Field(ge=1)] = 330
    val_days: Annotated[int, Field(ge=1)] = 60
    test_days: Annotated[int, Field(ge=1)] = 90
    step_days: Annotated[int, Field(ge=1)] = 90
    expanding: bool = True
    n_folds: Annotated[int, Field(ge=1)] | None = None

    # Periodo tenuto fuori da addestramento e validazione, per misurare il modello su un
    # tempo che non ha mai visto. Serve perche' i blocchi sono cronologici sul magazzino:
    # ingerire anni nuovi li fa diventare addestramento, comprese le statistiche di
    # normalizzazione, e il numero che ne risulta sembra buono senza esserlo.
    #
    # Gli estremi sono inclusivi e si esprimono come date ISO (`2022-01-01`). Vengono
    # confrontati con `valid_time`, non con gli indici di slot, perche' gli indici cambiano
    # significato a ogni nuova ingestione.
    holdout_start: str | None = None
    holdout_end: str | None = None

    @model_validator(mode="after")
    def _check_holdout(self) -> Self:
        if (self.holdout_start is None) != (self.holdout_end is None):
            raise ValueError(
                "holdout_start e holdout_end vanno indicati insieme: un periodo con un "
                "solo estremo non definisce niente"
            )
        if self.holdout_start is not None and self.holdout_end is not None:
            inizio = date.fromisoformat(self.holdout_start)
            fine = date.fromisoformat(self.holdout_end)
            if fine < inizio:
                raise ValueError(
                    f"holdout_end ({fine}) precede holdout_start ({inizio}): "
                    "il periodo escluso sarebbe vuoto"
                )
        return self

    @model_validator(mode="after")
    def _check_fractions(self) -> Self:
        if self.train_fraction + self.val_fraction >= 1.0:
            raise ValueError(
                "train_fraction + val_fraction deve essere < 1.0 per lasciare spazio al test"
            )
        # Con passo maggiore del test i blocchi lasciano buchi non valutati; con passo
        # minore si sovrappongono e le metriche pesano due volte gli stessi giorni.
        if self.step_days > self.test_days:
            raise ValueError(
                f"step_days ({self.step_days}) maggiore di test_days ({self.test_days}): "
                "alcuni periodi non verrebbero mai valutati"
            )
        return self


NOMI_STORICI_ARCHITETTURA = {"atlas": "window_gist"}


def nome_architettura(nome: str) -> str:
    """Traduce un nome di architettura storico in quello attuale."""
    return NOMI_STORICI_ARCHITETTURA.get(nome, nome)


class ModelConfig(_Base):
    """Dimensionamento della rete e parametrizzazione della sua uscita."""

    base_channels: Annotated[int, Field(ge=8)] = 48
    depth: Annotated[int, Field(ge=1, le=5)] = 3
    blocks_per_level: Annotated[int, Field(ge=1, le=4)] = 2
    dropout: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    # Se attivo, le teste gaussiane prevedono lo scarto dall'ultima osservazione alla
    # stessa ora del giorno invece del valore assoluto. Resta configurabile perche' il
    # guadagno va misurato, non dato per scontato.
    anchor_diurnal: bool = True
    # Ampiezza, in logit, dell'ancoraggio delle teste di occorrenza alla persistenza
    # diurna. A 0 l'uscita e' identica a prima e nulla cambia. Sopra 0 la rete parte
    # dalla risposta "come ieri alla stessa ora" e impara lo scarto, esattamente come
    # gia' fanno le teste gaussiane. Serve perche' la probabilita' di pioggia misurata
    # varia con la scadenza circa nove volte meno del vero, e alla scadenza piu' breve
    # perde contro la persistenza. Con 1.1 si parte da circa 0,75 dove ieri pioveva e
    # 0,25 dove non pioveva.
    occurrence_anchor_logit: Annotated[float, Field(ge=0.0, le=4.0)] = 0.0
    # Le teste delle variabili in `features.exclude_input_variables` partono dalla media di
    # addestramento invece che dal riferimento diurno: la rete non vede quel campo.
    ancora_solo_ingressi: bool = False
    # Nome della variante di blocco da usare nel corpo della rete.
    variant: str = "conv"
    # Quale architettura costruire. `unet` e' lo scheletro a U convoluzionale, dove
    # `variant` sceglie il blocco; `global` usa attenzione densa su una griglia
    # grossolana; `window_gist` usa finestre locali spostate piu' un riassunto globale
    # compresso (fino al 25/09/2026 si chiamava `atlas`, nome ancora accettato).
    # Convivono perche' il confronto va misurato: il campo recettivo *efficace* della
    # rete a U, misurato sul modello addestrato, concentra meta' dell'influenza su una
    # previsione entro 130 km, mentre a tre giorni l'informazione che conta parte da
    # 1500-3000 km.
    #
    # Il confronto e' stato fatto sul test del fold 0 (241 finestre, 245 canali, entrambe
    # migliori all'epoca 9 su 12). In bravura e' un pareggio: i divari per scadenza stanno
    # fra 0,02 e 0,07 gradi, sotto il rumore fra semi, con una sola eccezione a +12 h dove
    # la rete a U vince di 0,199 gradi. In costo non e' un pareggio: 545 ms per passo
    # contro 2780, cioe' a pari tempo di calcolo `global` vede cinque volte piu' dati, che
    # e' precisamente il limite dominante oggi (0,94 passate sui dati). Per questo e' il
    # default: non perche' sia piu' brava, ma perche' a pari tempo puo' diventarlo.
    architecture: Literal["unet", "global", "window_gist"] = "global"
    # Parametri condivisi dalle architetture a token. Il costo dell'attenzione cresce col
    # quadrato del numero di token, quindi cala con la quarta potenza di `patch`:
    # dimezzare `patch` costa sedici volte tanto.
    patch: Annotated[int, Field(ge=2, le=32)] = 8
    embed_channels: Annotated[int, Field(ge=32, le=1024)] = 192
    global_blocks: Annotated[int, Field(ge=1, le=12)] = 4
    heads: Annotated[int, Field(ge=1, le=16)] = 4
    # Logit appreso nel denominatore del softmax: una testa puo' non attendere nulla.
    attention_sink: bool = False
    # Ramo a contesto compresso: i token vengono ridotti di questo fattore e attesi in
    # modo denso fra loro. 0 spegne il ramo. Spento per default finche' non e' misurato.
    hca_pool: Annotated[int, Field(ge=0, le=16)] = 0
    hca_blocks: Annotated[int, Field(ge=1, le=6)] = 1
    # Profondita' stocastica sui rami residui dei blocchi globali: in addestramento un
    # ramo viene scartato con questa probabilita' e il resto riscalato per 1/(1-p), cosi'
    # il valore atteso dell'uscita non cambia fra addestramento e valutazione. A 0 la rete
    # e' identica a prima. Il ramo scartato non viene calcolato, quindi con lotto 1 la
    # regolarizzazione fa anche *scendere* il tempo per passo, invece di costare.
    drop_path: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    # LayerScale (CaiT, arXiv:2103.17239): vettore per canale che moltiplica l'uscita di
    # ogni ramo residuo, inizializzato a questo valore. 0 spegne la tecnica e non aggiunge
    # parametri; un valore tipico e' 1e-4. E' la generalizzazione per canale
    # dell'inizializzazione a zero gia' usata per `output_conv` e `hca_merge`.
    layer_scale_init: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    # Esperimenti opzionali di H: entrambi sono residui a inizializzazione nulla.
    temporal_mixer: bool = Field(
        default=False, validation_alias=AliasChoices("temporal_mixer", "atlas_temporal_mixer")
    )
    post_refinement: bool = Field(
        default=False,
        validation_alias=AliasChoices("post_refinement", "atlas_post_refinement"),
    )
    variable_embedding: bool = False
    # Porta sigmoide per elemento sull'uscita dell'attenzione; solo `window_gist`.
    gated_attention: bool = False
    # XSA nel ramo locale e miscela densa degli ingressi dei blocchi (Limite 1B); solo
    # `window_gist`.
    exclusive_attention: bool = False
    dense_mixing: bool = False
    # Griglia fine dell'innesto INCA (`features.include_inca`): canali, lato del token in km
    # (pixel INCA) e teste.
    innesto_canali: Annotated[int, Field(ge=16, le=512)] = 128
    innesto_patch: Annotated[int, Field(ge=1, le=16)] = 4
    innesto_teste: Annotated[int, Field(ge=1, le=16)] = 4
    # True: i token INCA attraversano gli stessi blocchi della griglia grossa, larghi
    # `embed_channels` (`dwf.models.window_gist.inca_integrata`); canali e teste dell'innesto
    # non contano.
    innesto_integrato: bool = False
    # Solo con `innesto_integrato`: raggruppamento dei token INCA fra le chiavi del ramo globale
    # dei blocchi; null = la compressione dei blocchi (4), 1 = ogni token INCA e' una chiave. I
    # blocchi grossi e i token grossi attorno al riquadro non cambiano.
    innesto_raggruppamento_chiavi: Annotated[int, Field(ge=1, le=16)] | None = None
    # Griglia ERA5 globale (`features.include_era5_globale`): lato del token in celle da 2 gradi
    # e raggruppamento dei token globali fra le chiavi del ramo globale dei blocchi (1 = ogni
    # token e' una chiave; i blocchi INCA usano la compressione dei blocchi, 4).
    globale_patch: Annotated[int, Field(ge=1, le=8)] = 4
    globale_compressione: Annotated[int, Field(ge=1, le=8)] = 1
    # Solo con la griglia globale: interrogazioni per pezzo dell'attenzione del ramo globale dei
    # blocchi, con checkpoint di ogni pezzo (memoria dell'addestramento); null = tutte insieme.
    globale_interrogazioni_per_pezzo: Annotated[int, Field(ge=1)] | None = None

    @field_validator("architecture", mode="before")
    @classmethod
    def _nome_attuale(cls, valore: object) -> object:
        """Le configurazioni e i checkpoint scritti prima del rinomina dicono `atlas`."""
        return nome_architettura(valore) if isinstance(valore, str) else valore

    @model_validator(mode="after")
    def _nucleo_globale_coerente(self) -> Self:
        """Un valore incoerente fallirebbe altrimenti solo alla costruzione della rete.

        A quel punto dati e finestre sono gia' stati preparati, quindi l'errore arriva
        dopo minuti di lavoro e senza dire quale dei due numeri sia quello sbagliato.
        """
        if self.embed_channels % self.heads:
            raise ValueError(
                f"model.embed_channels ({self.embed_channels}) deve essere divisibile "
                f"per model.heads ({self.heads})"
            )
        if self.patch & (self.patch - 1):
            raise ValueError(f"model.patch deve essere una potenza di due: {self.patch}")
        if self.hca_pool == 1:
            raise ValueError(
                "model.hca_pool 1 non comprime nulla: usare 0 per spegnere il ramo"
            )
        if self.gated_attention and self.architecture != "window_gist":
            raise ValueError("model.gated_attention e' implementato solo per window_gist")
        for nome in ("exclusive_attention", "dense_mixing"):
            if getattr(self, nome) and self.architecture != "window_gist":
                raise ValueError(f"model.{nome} e' implementato solo per window_gist")
        return self

    @field_validator("variant")
    @classmethod
    def _variante_registrata(cls, valore: str) -> str:
        """Un nome non registrato fallirebbe solo alla costruzione della rete.

        Con una configurazione modificabile dall'esterno il ritardo conta: l'errore
        arriverebbe dopo la lettura dei dati e la preparazione delle finestre invece che
        subito, e senza dire quali nomi esistano.
        """
        from dwf.models import variants

        disponibili = variants.available()
        if valore not in disponibili:
            raise ValueError(
                f"Variante sconosciuta: {valore!r}. Disponibili: {sorted(disponibili)}"
            )
        return valore


class LossWeights(_Base):
    gaussian: Annotated[float, Field(ge=0.0)] = 1.0
    # Peso specifico per singola testa gaussiana, dove serve discostarsi da `gaussian`.
    #
    # Perche' esiste: `gaussian` moltiplica *tutte* le teste gaussiane. Con la sola
    # temperatura non fa differenza, ma appena si aggiungono bersagli come il vento e la
    # pressione il peso condiviso li mette sullo stesso piano della temperatura, e misurato
    # all'inizializzazione i loro termini partono piu' grandi del suo (u10 13,33, v10 13,80,
    # msl 11,97 contro t2m 8,58). La temperatura passerebbe da sola padrona della massa
    # gaussiana a circa un quarto di essa, senza che nulla lo segnali.
    #
    # Le chiavi assenti usano `gaussian`. Una chiave che non corrisponde a nessuna testa
    # gaussiana del layout ferma la costruzione: un nome sbagliato ignorato in silenzio
    # darebbe una corsa apparentemente riuscita con i pesi sbagliati.
    gaussian_per_target: dict[str, Annotated[float, Field(ge=0.0)]] = Field(
        default_factory=dict
    )
    # Forma della perdita di tutte le teste gaussiane, uscite a 1 km comprese. `nll` cresce col
    # quadrato dello scarto in unita' di sigma e punisce molto una dispersione troppo stretta;
    # `crps` cresce in modo lineare, ma dipende dalle unita': senza pesi per bersaglio la
    # temperatura, che ha il sigma piu' piccolo, conterebbe meno di vento e nuvole.
    gaussian_form: Literal["nll", "crps"] = "nll"
    precip_occurrence: Annotated[float, Field(ge=0.0)] = 0.5
    precip_amount: Annotated[float, Field(ge=0.0)] = 1.0
    snow_fraction: Annotated[float, Field(ge=0.0)] = 0.5
    # Entropia incrociata delle teste per soglia della neve a 24 h (`soglie_24h_mm`).
    snow_thresholds: Annotated[float, Field(ge=0.0)] = 0.0
    # Termine spettrale contro la doppia penalizzazione. Zero lo disattiva, cosi' il
    # suo effetto si misura invece di darlo per acquisito.
    spectral: Annotated[float, Field(ge=0.0)] = 0.0
    # I quattro termini che seguono guardano la dinamica invece dell'esito puntuale.
    # Tutti a zero: si accendono solo dopo che la loro norma del gradiente e' stata
    # misurata, come e' stato fatto per `spectral`.
    # Errore sul gradiente spaziale della temperatura: la nitidezza e la posizione dei
    # fronti, che un campo sfocato con errore quadratico ottimo non ha.
    gradient: Annotated[float, Field(ge=0.0)] = 0.0
    # Errore sulla variazione fra scadenze consecutive: premia l'evoluzione, non lo stato.
    tendency: Annotated[float, Field(ge=0.0)] = 0.0
    # Errore sulla quantita' di precipitazione integrata sul dominio: punisce la
    # pioggerella diffusa usata per abbassare l'errore puntuale.
    water_budget: Annotated[float, Field(ge=0.0)] = 0.0
    # Bias medio con segno della temperatura per fasce di quota: in orografia complessa
    # l'errore ha una componente sistematica che il solo errore quadratico non distingue.
    elevation_bias: Annotated[float, Field(ge=0.0)] = 0.0
    # Perdita gaussiana (`gaussian_form`) delle uscite a 1 km dell'innesto INCA, media sulle
    # variabili, e pesi per variabile dentro quella media; le chiavi assenti valgono 1.
    innesto: Annotated[float, Field(ge=0.0)] = 1.0
    innesto_per_target: dict[str, Annotated[float, Field(ge=0.0)]] = Field(default_factory=dict)


class SpatialWeighting(_Base):
    """Pesi per punto applicati a tutte le teste della perdita."""

    # Peso di area proporzionale al coseno della latitudine: la griglia e' regolare in
    # gradi, quindi senza correzione l'Artico conterebbe quanto le medie latitudini pur
    # coprendo un terzo dell'area.
    use_area: bool = True
    # Attenzione extra attorno al luogo di interesse. Volutamente contenuta: alzarla
    # troppo trasformerebbe un modello di dominio in un modello locale.
    focus_gain: Annotated[float, Field(ge=0.0, le=5.0)] = 0.5
    focus_radius_deg: Annotated[float, Field(gt=0.0)] = 1.5
    focus_lat: Annotated[float, Field(ge=-90.0, le=90.0)] = 46.5031
    focus_lon: Annotated[float, Field(ge=-180.0, le=180.0)] = 12.5308


class TrainingConfig(_Base):
    """Iperparametri di ottimizzazione."""

    seed: int = 1234
    epochs: Annotated[int, Field(ge=1)] = 20
    batch_size: Annotated[int, Field(ge=1)] = 4
    crop_size: Annotated[int, Field(ge=16)] | None = 96
    samples_per_epoch: Annotated[int, Field(ge=1)] = 512
    # Quante finestre temporali distinte compongono un lotto. Con 1 il gradiente di ogni
    # passo descrive una sola situazione meteorologica.
    windows_per_batch: Annotated[int, Field(ge=1)] = 1
    learning_rate: Annotated[float, Field(gt=0.0)] = 3e-4
    # `cmuon` ortogonalizza l'aggiornamento delle matrici interne (Muon con le matrici
    # fuse spezzate, arXiv:2608.02502) e lascia AdamW su norme, bias e i due estremi della
    # rete. Attacca il collo di bottiglia misurato, cioe' il numero di passi, ma i
    # risultati del paper sono a 675M parametri e lotto 1024: qui resta spento finche' non
    # vince sul banco.
    optimizer: Literal["adamw", "cmuon"] = "adamw"
    # Con `cmuon`, spezza anche query e chiavi per testa (DeepSeek-V4.1, sezione 2.5).
    muon_per_testa: bool = False
    # Media esponenziale dei pesi. 0 la spegne. Non e' una scommessa: a ogni epoca la
    # validazione misura sia i pesi veri sia quelli medi e si conserva il migliore, con il
    # nome di chi ha vinto scritto nei metadati del checkpoint. Costa una passata di
    # validazione in piu' per epoca, cioe' pochi punti percentuali del tempo di un'epoca.
    ema_decay: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    # Epoche consecutive senza miglioramento della validazione dopo le quali la corsa si
    # ferma. 0 la disattiva. Misurato sulla corsa del 18-19 agosto, 357 canali: migliore
    # all'epoca 11 con -3.2448, poi la validazione peggiora a ogni epoca fino a -2.8068
    # mentre l'addestramento continua a scendere. Le 8 epoche successive al minimo sono
    # costate 2.9 ore e non potevano produrre alcun checkpoint, perche' il salvataggio
    # avviene solo quando la validazione migliora. Con pazienza 4 la corsa si sarebbe
    # fermata all'epoca 15, conservando lo stesso checkpoint.
    early_stopping_patience: Annotated[int, Field(ge=0)] = 4
    # Deviazione standard del rumore gaussiano aggiunto alle caratteristiche durante il solo
    # addestramento, in unita' di deviazione standard: le caratteristiche sono standardizzate,
    # quindi 0.05 significa il 5% della variabilita' del canale. 0 lo spegne.
    #
    # Non e' un'euristica ma un risultato dimostrato: addestrare con rumore sull'ingresso
    # equivale, al primo ordine, a una regolarizzazione di Tikhonov che penalizza la
    # sensibilita' della previsione all'ingresso (Bishop, Neural Computation 7(1), 1995,
    # DOI 10.1162/neco.1995.7.1.108). Penalizza cioe' esattamente il modo in cui una rete
    # memorizza un campione piccolo: reagendo a dettagli irripetibili.
    #
    # E' anche l'unica forma di aumento dei dati fisicamente lecita qui. Riflessioni e
    # rotazioni sono escluse perche' invertono l'orientazione del piano e produrrebbero
    # cicloni con rotazione oraria attorno a un minimo di pressione, che nell'emisfero nord
    # non esistono; mixup e' escluso perche' la media di due stati atmosferici non e' uno
    # stato atmosferico e la miscela di due gaussiane non e' una gaussiana.
    #
    # Il rumore raggiunge tutti i canali, invarianti statici compresi. E' voluto: impedisce
    # alla rete di agganciarsi al valore esatto dell'orografia di una cella, che nel periodo
    # di addestramento identifica quella cella in modo univoco. Resta da misurare se
    # escludere i canali statici faccia meglio.
    input_noise_std: Annotated[float, Field(ge=0.0)] = 0.0
    # `dinamici`: solo stato ERA5 degli slot, sue tendenze e velocita' del vento (prova D).
    input_noise_canali: Literal["tutti", "dinamici"] = "tutti"
    # Prova B (todo A13): ai primi `input_slots` slot di ogni finestra di addestramento si somma
    # una sequenza consecutiva di differenze IFS - ERA5 reali di t2m, u10, v10, presa a caso fra
    # quelle che iniziano alla stessa ora UTC (store di `scripts/costruisci_differenze_ifs.py`).
    # Bersagli, validazione e test restano ERA5.
    aumento_differenze_ifs: bool = False
    differenze_ifs_store: str = "differenze_ifs_era5.zarr"
    # Sigma in giorni del peso stagionale exp(-0.5 (d / sigma)^2), d = distanza circolare fra i
    # giorni dell'anno del primo slot della finestra e della sequenza; 0 = estrazione uniforme.
    differenze_ifs_stagione_giorni: Annotated[float, Field(ge=0.0)] = 0.0
    # Variabili a cui si sommano le differenze (prova B: t2m, u10, v10) e probabilita' che una
    # finestra di addestramento le riceva; le altre finestre restano ERA5.
    differenze_ifs_variabili: list[str] = ["t2m", "u10", "v10"]
    differenze_ifs_probabilita: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    # Validazione, e quindi scelta dell'epoca, con le analisi IFS vere negli slot d'ingresso:
    # grezze con `features.correzione_ifs_canali`, corrette con lo scarto medio altrimenti.
    validazione_ingressi_ifs: bool = False
    lr_schedule: Literal["constant", "cosine", "plateau"] = "constant"
    # Frazione dei passi totali spesa a salire dal passo nullo a quello pieno.
    warmup_fraction: Annotated[float, Field(ge=0.0, lt=0.5)] = 0.05
    # Solo con `plateau`: dopo `plateau_pazienza` epoche senza un nuovo minimo della validazione
    # il passo si moltiplica per `plateau_riduzione`, senza scendere sotto `plateau_minimo` volte
    # il passo pieno.
    plateau_pazienza: Annotated[int, Field(ge=1)] = 4
    plateau_riduzione: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.5
    plateau_minimo: Annotated[float, Field(gt=0.0, le=1.0)] = 0.05
    weight_decay: Annotated[float, Field(ge=0.0)] = 1e-5
    grad_clip_norm: Annotated[float, Field(gt=0.0)] | None = 1.0
    num_workers: Annotated[int, Field(ge=0)] = 0
    # Disposizione dei tensori in memoria. Misurata su questa CPU con
    # `tmp/diagnostica/velocita_passo.py`: 2780 -> 2565 ms per passo sulla U-Net e
    # 545 -> 502 ms sulla rete globale, cioe' un 8% gratuito su entrambe. Il collo di
    # bottiglia del progetto sono i passi, quindi vale la pena tenerla accesa.
    # Nella stessa misura bfloat16 e' risultato *dannoso* (2780 -> 5603 ms): questa CPU
    # non lo supporta nativamente e l'autocast lo emula. Per questo non esiste un
    # interruttore per la mezza precisione: sarebbe un modo di peggiorare.
    channels_last: bool = True
    # Teste per soglia della neve mediate sulle sole celle di terra, lsm >= 0,5 (prova E).
    soglie_neve_solo_terra: bool = False
    loss_weights: LossWeights = LossWeights()
    spatial_weighting: SpatialWeighting = SpatialWeighting()

    @model_validator(mode="after")
    def _check_crop(self) -> Self:
        if self.crop_size is not None and self.crop_size % 8 != 0:
            raise ValueError("crop_size deve essere multiplo di 8 per i downsampling della rete")
        if self.windows_per_batch > self.batch_size:
            raise ValueError(
                f"windows_per_batch {self.windows_per_batch} supera batch_size "
                f"{self.batch_size}: ogni finestra del gruppo deve contribuire almeno "
                f"un ritaglio"
            )
        if self.batch_size % self.windows_per_batch != 0:
            raise ValueError(
                f"batch_size {self.batch_size} non e' divisibile per windows_per_batch "
                f"{self.windows_per_batch}: le finestre contribuirebbero un numero "
                f"diverso di ritagli e il lotto sarebbe sbilanciato"
            )
        return self

    @model_validator(mode="after")
    def _check_rumore(self) -> Self:
        if self.input_noise_canali != "tutti" and self.input_noise_std == 0.0:
            raise ValueError(
                f"training.input_noise_canali {self.input_noise_canali!r} richiede "
                "input_noise_std maggiore di zero"
            )
        return self


class PathsConfig(_Base):
    """Percorsi relativi alla radice dei dati."""

    data_root: str = "data"
    raw_subdir: str = "raw"
    zarr_name: str = "era5_slots.zarr"
    static_name: str = "era5_static.zarr"
    tables_subdir: str = "tables"
    artifacts_subdir: str = "artifacts"

    # I modelli addestrati stanno fuori da `data_root`, alla radice del progetto: sono
    # il risultato del lavoro, non dati grezzi rigenerabili con un nuovo download.
    models_dir: str = "models"

    # Ramo sotto `models_dir` in cui isolare i checkpoint di una singola esecuzione.
    # Serve ai banchi di prova: senza di esso ogni prova scriverebbe e rileggerebbe la
    # stessa cartella, e due esecuzioni contemporanee si sovrascriverebbero il
    # checkpoint fra addestramento e valutazione.
    models_subdir: str = ""

    # Slot per blocco Zarr. Compromesso misurabile: blocchi grandi riducono il numero
    # di letture ma per un crop piccolo trasferiscono dati inutili, blocchi piccoli
    # fanno il contrario. Lo spazio resta non suddiviso perche' l'inferenza legge
    # sempre il dominio intero.
    chunk_slots: Annotated[int, Field(ge=1)] = 8


class DownloadConfig(_Base):
    max_retries: Annotated[int, Field(ge=1, le=10)] = 3
    retry_backoff_seconds: Annotated[float, Field(ge=0.0)] = 30.0


# Analisi IFS nel formato di H e scarto medio IFS - ERA5, sotto data_root (todo A1, A11).
IFS_STORE_DEFAULT = "era5_slots_ifs_oper.zarr"
IFS_CORRECTION_DEFAULT = "correzione_ifs_era5.npz"
# Analisi IFS globali a 2 gradi nel formato dello store ERA5 globale (todo A27): con
# `training.validazione_ingressi_ifs` e la griglia globale, la validazione le legge da qui.
IFS_GLOBALE_STORE_DEFAULT = "ifs_globale_2p0.zarr"


class RifinituraConfig(_Base):
    """Rifinitura sugli ingressi IFS veri di una corsa addestrata su ERA5 (todo A11)."""

    # Config della corsa sorgente, relativa alla radice del progetto.
    sorgente: str
    store_ifs: str = IFS_STORE_DEFAULT
    # null = ingressi IFS senza la correzione media.
    correzione: str | None = IFS_CORRECTION_DEFAULT
    quota_ifs: Annotated[float, Field(gt=0.0, le=1.0)] = 0.5
    peso_inverno: Annotated[int, Field(ge=1)] = 2


class Config(_Base):
    """Configurazione completa del progetto."""

    region: RegionConfig
    time: TimeConfig
    variables: VariablesConfig
    targets: Annotated[list[TargetConfig], Field(min_length=1)]
    features: FeaturesConfig = FeaturesConfig()
    windows: WindowsConfig = WindowsConfig()
    split: SplitConfig = SplitConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    paths: PathsConfig = PathsConfig()
    download: DownloadConfig = DownloadConfig()
    rifinitura: RifinituraConfig | None = None

    # Radice usata per risolvere `paths.data_root` quando questo e' relativo.
    project_root: Path = Path.cwd()

    @model_validator(mode="after")
    def _check_targets(self) -> Self:
        available = set(self.variables.dynamic_short_names)
        names = [target.name for target in self.targets]

        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(
                f"targets {missing} non presenti tra le variabili dinamiche scaricate "
                f"({sorted(available)})"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"targets contiene nomi duplicati: {names}")

        # Una testa `fraction_of` divide per il proprio riferimento, che deve quindi
        # essere anch'esso previsto e avere una soglia sotto la quale il rapporto
        # non e' definito.
        by_name = {target.name: target for target in self.targets}
        for target in self.targets:
            if target.reference is None:
                continue
            reference = by_name.get(target.reference)
            if reference is None:
                raise ValueError(
                    f"target {target.name!r}: riferimento {target.reference!r} non e' "
                    f"tra i target previsti ({names})"
                )
            if reference.threshold is None:
                raise ValueError(
                    f"target {target.name!r}: il riferimento {target.reference!r} deve "
                    f"avere una 'threshold' per definire dove il rapporto e' valido"
                )

        max_lag = max(self.features.tendency_lags, default=0)
        if max_lag >= self.windows.input_slots:
            raise ValueError(
                f"tendency_lags contiene un ritardo ({max_lag}) non minore di "
                f"input_slots ({self.windows.input_slots})"
            )
        return self

    @model_validator(mode="after")
    def _check_innesto(self) -> Self:
        if self.model.innesto_integrato and not self.features.include_inca:
            raise ValueError("model.innesto_integrato richiede features.include_inca")
        if self.model.innesto_raggruppamento_chiavi is not None and not (
            self.model.innesto_integrato
        ):
            raise ValueError("model.innesto_raggruppamento_chiavi richiede model.innesto_integrato")
        if not self.features.include_inca:
            return self
        from dwf.data.inca import NORMALIZZAZIONE_INCA

        if self.model.architecture != "window_gist":
            raise ValueError("features.include_inca richiede model.architecture window_gist")
        if self.training.crop_size is not None:
            raise ValueError(
                "features.include_inca vuole il dominio intero (training.crop_size null)"
            )
        usate = set(self.features.inca_variabili) | set(self.features.inca_bersagli)
        mancanti = sorted(
            NORMALIZZAZIONE_INCA[nome][0]
            for nome in usate - {"gl"}
            if NORMALIZZAZIONE_INCA[nome][0] not in self.variables.dynamic_short_names
        )
        if mancanti:
            raise ValueError(
                f"INCA usa le statistiche ERA5 di {mancanti}, assenti fra le variabili dinamiche"
            )
        if self.model.innesto_integrato and self.model.dense_mixing:
            raise ValueError("model.innesto_integrato non e' implementato con dense_mixing")
        if self.model.innesto_canali % self.model.innesto_teste:
            raise ValueError("model.innesto_canali deve essere divisibile per innesto_teste")
        from dwf.data.features import ELEVATION_VARIABLE

        # Lo scarto fra quota INCA e quota della cella del modello e' un ingresso a 1 km.
        if not self.features.include_static or (
            ELEVATION_VARIABLE not in self.variables.static_short_names
        ):
            raise ValueError(
                f"features.include_inca richiede {ELEVATION_VARIABLE!r} fra le variabili "
                "statiche e features.include_static"
            )
        return self

    @model_validator(mode="after")
    def _check_correzione_ifs(self) -> Self:
        stato = [
            nome for nome in self.variables.dynamic_short_names
            if nome not in self.features.exclude_input_variables
        ]
        differenze = self.training.differenze_ifs_variabili
        if len(set(differenze)) != len(differenze):
            raise ValueError("training.differenze_ifs_variabili contiene duplicati")
        if self.training.aumento_differenze_ifs:
            fuori = sorted(set(differenze) - set(stato))
            if fuori:
                raise ValueError(
                    f"training.differenze_ifs_variabili {fuori} non sono ingressi di stato"
                )
        if not self.features.correzione_ifs_canali:
            return self
        if self.time.slots_per_day * 6 != 24:
            raise ValueError("features.correzione_ifs_canali vuole slot ogni 6 ore")
        # Senza errori IFS in addestramento le correzioni varrebbero sempre 0.
        if not self.training.aumento_differenze_ifs or set(differenze) != set(stato):
            raise ValueError(
                "features.correzione_ifs_canali richiede training.aumento_differenze_ifs su "
                f"tutte le variabili di stato {stato}"
            )
        return self

    @model_validator(mode="after")
    def _check_era5_globale(self) -> Self:
        if not self.features.include_era5_globale:
            if self.model.globale_interrogazioni_per_pezzo is not None:
                raise ValueError(
                    "model.globale_interrogazioni_per_pezzo richiede features.include_era5_globale"
                )
            return self
        if self.model.architecture != "window_gist":
            raise ValueError(
                "features.include_era5_globale richiede model.architecture window_gist"
            )
        if self.training.crop_size is not None:
            raise ValueError(
                "features.include_era5_globale vuole il dominio intero (training.crop_size null)"
            )
        if self.model.dense_mixing:
            raise ValueError("features.include_era5_globale non e' implementato con dense_mixing")
        if self.features.include_inca and not self.model.innesto_integrato:
            raise ValueError(
                "features.include_era5_globale con INCA richiede model.innesto_integrato"
            )
        # Lo store globale e' sugli slot dello store regionale a 6 ore.
        if self.time.slots_per_day * 6 != 24:
            raise ValueError("features.include_era5_globale vuole slot ogni 6 ore")
        return self

    @model_validator(mode="after")
    def _check_innesto_per_target(self) -> Self:
        fuori = sorted(
            set(self.training.loss_weights.innesto_per_target) - set(self.features.inca_bersagli)
        )
        if fuori:
            raise ValueError(
                f"loss_weights.innesto_per_target {fuori} non sono in features.inca_bersagli"
            )
        return self

    @model_validator(mode="after")
    def _check_limiti(self) -> Self:
        limitati = [target.name for target in self.targets if target.limiti is not None]
        if limitati and self.training.loss_weights.gaussian_form != "crps":
            raise ValueError(
                f"I bersagli {limitati} con 'limiti' vogliono loss_weights.gaussian_form crps"
            )
        return self

    @model_validator(mode="after")
    def _check_soglie_solo_terra(self) -> Self:
        if not self.training.soglie_neve_solo_terra:
            return self
        from dwf.data.features import LAND_SEA_VARIABLE

        if not any(target.soglie_24h_mm for target in self.targets):
            raise ValueError(
                "training.soglie_neve_solo_terra richiede un bersaglio con 'soglie_24h_mm'"
            )
        # La terra si legge dal canale statico normalizzato dentro `features`.
        if not self.features.include_static or (
            LAND_SEA_VARIABLE not in self.variables.static_short_names
        ):
            raise ValueError(
                f"training.soglie_neve_solo_terra richiede {LAND_SEA_VARIABLE!r} fra le "
                "variabili statiche e features.include_static"
            )
        return self

    @property
    def target_names(self) -> list[str]:
        return [target.name for target in self.targets]

    @property
    def n_output_channels(self) -> int:
        """Canali totali prodotti dalla rete: teste x lead time previsti."""
        per_slot = sum(target.n_output_channels for target in self.targets)
        return per_slot * self.windows.output_slots

    # --- suddivisione temporale ---

    def build_folds(
        self, n_slots: int | None = None, *, first_slot: int = 0
    ) -> list[SplitLayout]:
        """Fold di valutazione, uno solo se ``split.mode`` e' ``chronological``.

        Accetta ``n_slots`` per poter usare il numero di slot effettivamente presenti
        nell'archivio, che per dati mancanti puo' essere inferiore a quello atteso.

        ``first_slot`` esclude dal calcolo la testa dell'archivio. Serve quando i primi
        mesi sono tenuti fuori dall'addestramento: senza di esso il primo fold cadrebbe
        dentro il periodo escluso, tutte le sue finestre verrebbero scartate e la corsa si
        fermerebbe con "nessuna finestra di train ammessa", che non spiega la causa.
        """
        if n_slots is None:
            n_slots = self.time.n_slots
        if first_slot < 0 or first_slot >= n_slots:
            raise ValueError(
                f"first_slot {first_slot} fuori dall'archivio di {n_slots} slot"
            )
        per_day = self.time.slots_per_day
        disponibili = n_slots - first_slot

        if self.split.mode == "chronological":
            return [
                shift_layout(
                    build_split_layout(
                        disponibili,
                        train_fraction=self.split.train_fraction,
                        val_fraction=self.split.val_fraction,
                        gap_slots=self.split.gap_slots,
                        input_slots=self.windows.input_slots,
                        output_slots=self.windows.output_slots,
                    ),
                    first_slot,
                )
            ]

        mobili = build_rolling_folds(
            disponibili,
            initial_train_slots=self.split.initial_train_days * per_day,
            val_slots=self.split.val_days * per_day,
            test_slots=self.split.test_days * per_day,
            gap_slots=self.split.gap_slots,
            step_slots=self.split.step_days * per_day,
            input_slots=self.windows.input_slots,
            output_slots=self.windows.output_slots,
            expanding=self.split.expanding,
            n_folds=self.split.n_folds,
        )
        return [shift_layout(fold, first_slot) for fold in mobili]

    # --- percorsi derivati ---

    @property
    def data_root(self) -> Path:
        root = Path(self.paths.data_root).expanduser()
        if not root.is_absolute():
            root = self.project_root / root
        return root.resolve()

    def _under_data_root(self, *parts: str) -> Path:
        """Risolve un percorso e verifica che non esca da `data_root`."""
        candidate = self.data_root.joinpath(*parts).resolve()
        if candidate != self.data_root and self.data_root not in candidate.parents:
            raise ValueError(f"Percorso fuori da data_root: {candidate}")
        return candidate

    @property
    def raw_dir(self) -> Path:
        return self._under_data_root(self.paths.raw_subdir)

    @property
    def zarr_path(self) -> Path:
        return self._under_data_root(self.paths.zarr_name)

    @property
    def static_path(self) -> Path:
        return self._under_data_root(self.paths.static_name)

    @property
    def imerg_path(self) -> Path:
        return self._under_data_root(self.features.imerg_store)

    @property
    def nuvole_path(self) -> Path:
        return self._under_data_root(self.features.nuvole_store)

    @property
    def neve_path(self) -> Path:
        return self._under_data_root(self.features.neve_store)

    @property
    def stazioni_path(self) -> Path:
        return self._under_data_root(self.features.stazioni_store)

    @property
    def stazioni_punti_path(self) -> Path:
        return self._under_data_root(self.features.stazioni_punti_store)

    @property
    def inca_path(self) -> Path:
        return self._under_data_root(self.features.inca_store)

    @property
    def inca_v2_path(self) -> Path | None:
        nome = self.features.inca_store_v2
        return None if nome is None else self._under_data_root(nome)

    @property
    def inca_raccordo_path(self) -> Path | None:
        nome = self.features.inca_raccordo
        return None if nome is None else self._under_data_root(nome)

    @property
    def differenze_ifs_path(self) -> Path:
        return self._under_data_root(self.training.differenze_ifs_store)

    @property
    def correzione_ifs_mensile_path(self) -> Path:
        return self._under_data_root(self.features.correzione_ifs_mensile)

    @property
    def era5_globale_path(self) -> Path:
        return self._under_data_root(self.features.era5_globale_store)

    @property
    def ifs_store_path(self) -> Path:
        nome = self.rifinitura.store_ifs if self.rifinitura else IFS_STORE_DEFAULT
        return self._under_data_root(nome)

    @property
    def ifs_correction_path(self) -> Path | None:
        nome = self.rifinitura.correzione if self.rifinitura else IFS_CORRECTION_DEFAULT
        return None if nome is None else self._under_data_root(nome)

    @property
    def ifs_globale_path(self) -> Path:
        return self._under_data_root(IFS_GLOBALE_STORE_DEFAULT)

    @property
    def tables_dir(self) -> Path:
        """Directory delle tabelle Polars/Parquet, registro autorevole dei dati puliti."""
        return self._under_data_root(self.paths.tables_subdir)

    @property
    def artifacts_dir(self) -> Path:
        return self._under_data_root(self.paths.artifacts_subdir)

    @property
    def models_dir(self) -> Path:
        """Directory dei modelli addestrati, risolta rispetto alla radice del progetto."""
        root = Path(self.paths.models_dir).expanduser()
        if not root.is_absolute():
            root = self.project_root / root
        return root.resolve()

    def fold_dir(self, fold: int) -> Path:
        """Directory del modello di un fold: unica fonte del percorso per tutto il codice."""
        radice = self.models_dir
        if self.paths.models_subdir:
            radice = (radice / self.paths.models_subdir).resolve()
            # Il ramo arriva da riga di comando: verificare il percorso risolto e' l'unico
            # controllo che regge, perche' `..` e i collegamenti sono gia' stati espansi.
            if radice != self.models_dir and self.models_dir not in radice.parents:
                raise ValueError(
                    f"models_subdir esce dalla cartella dei modelli: {self.paths.models_subdir!r}"
                )
        return radice / f"fold_{fold:02d}"

    # --- costruzione ---

    @classmethod
    def load(cls, path: str | os.PathLike[str], project_root: Path | None = None) -> Config:
        """Carica e valida la configurazione da un file YAML."""
        config_path = Path(path).expanduser().resolve()
        with config_path.open("r", encoding="utf-8") as handle:
            payload: Any = yaml.safe_load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"{config_path} non contiene una mappa YAML valida")
        payload["project_root"] = (project_root or config_path.parent.parent).resolve()
        return cls.model_validate(payload)

    def to_yaml(self) -> str:
        """Serializza la configurazione, utile per registrarla accanto ai checkpoint."""
        payload = self.model_dump(mode="json", exclude={"project_root"})
        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
