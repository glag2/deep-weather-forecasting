"""Inferenza sul dominio intero e conversione in unita' fisiche.

La rete lavora su valori normalizzati e su parametri di distribuzioni; qui vengono
riportati a cio' che un utente legge: gradi Celsius, probabilita' di pioggia,
millimetri attesi, probabilita' che quella precipitazione sia neve.

Nota sulla natura della previsione. ERA5 pubblica con circa sei giorni di ritardo,
quindi l'ultima finestra disponibile non finisce oggi: la previsione prodotta e' una
**hindcast verificabile**, cioe' riguarda giorni gia' trascorsi e confrontabili con
l'osservato. E' un limite della sorgente, non del modello, ed e' anche cio' che rende
la valutazione onesta.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch

from dwf.calibration import ProbabilityCalibrator
from dwf.data.dataset import ZarrWindowReader, diurnal_baselines
from dwf.data.era5_globale import ingresso_era5_globale
from dwf.data.features import (
    GROUP_STATE,
    STAZIONI_T2M,
    STAZIONI_TP,
    InputLayout,
    NormStats,
    build_input_tensor,
    token_stazioni,
)
from dwf.data.inca import NORMALIZZAZIONE_INCA, ancore_inca, denormalizza_inca, ingresso_inca
from dwf.models.heads import OutputLayout
from dwf.models.losses import soft_clamp
from dwf.models.window_gist.innesto import UsciteInnesto, blocco_innesto, uscita_grossa
from dwf.neve24 import SLOT_PER_GIORNO
from dwf.slots import advance_slots, diurnal_reference_index
from dwf.tables import CALIBRATION, FORECAST, cast_to_schema, read_table

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from dwf.config import Config
    from dwf.data.ingressi_ifs import CorrezioneMensileIfs


class PredictionError(RuntimeError):
    """Errore nella produzione di una previsione."""


@dataclass(frozen=True, slots=True)
class Forecast:
    """Previsione sul dominio intero, in unita' fisiche."""

    init_time: datetime
    valid_times: tuple[datetime, ...]
    latitudes: np.ndarray
    longitudes: np.ndarray
    t2m_mean: np.ndarray
    t2m_std: np.ndarray
    precip_probability: np.ndarray
    precip_amount: np.ndarray
    snow_probability: np.ndarray
    # Presenti solo se il modello li prevede: nuvolosita' in percentuale, vento in m/s.
    tcc_percent: np.ndarray | None = None
    u10: np.ndarray | None = None
    v10: np.ndarray | None = None
    # Teste per soglia: soglia in mm -> probabilita' che la neve fresca (SWE) delle 24 h
    # che finiscono a ogni scadenza la superi; NaN prima di +24 h.
    snow_threshold_probability: dict[float, np.ndarray] | None = None
    # Innesto INCA: per variabile media e deviazione standard `(scadenza, y, x)` a 1 km, nelle
    # unita' degli store INCA, sul riquadro INCA.
    campi_fini: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def n_lead(self) -> int:
        return len(self.valid_times)


def latest_usable_start(config: Config, usable: np.ndarray) -> int:
    """Ultima finestra completa di input disponibile nello store.

    Serve la finestra di input **piu' recente** i cui slot siano tutti utilizzabili:
    e' da li' che si estrapola. Gli slot di target possono non esistere ancora, e
    infatti nella previsione operativa non esistono.
    """
    richiesti = config.windows.input_slots
    for inizio in range(len(usable) - richiesti, -1, -1):
        if usable[inizio : inizio + richiesti].all():
            return inizio
    raise PredictionError(
        f"Nessuna finestra di {richiesti} slot consecutivi utilizzabili: "
        f"ingerire piu' mesi prima di prevedere"
    )


def load_calibrator(config: Config, fold: int) -> ProbabilityCalibrator | None:
    """Mappa di calibrazione del fold, se e' stata stimata.

    Assente non e' un errore: un modello appena addestrato non ha ancora una
    calibrazione, e le probabilita' grezze restano utilizzabili, solo meno fedeli.
    """
    percorso = config.fold_dir(fold) / CALIBRATION.filename
    if not percorso.exists():
        return None
    return ProbabilityCalibrator.from_table(read_table(CALIBRATION, percorso.parent))


@torch.no_grad()
def predict_window(
    config: Config,
    network: torch.nn.Module,
    input_layout: InputLayout,
    output_layout: OutputLayout,
    stats: NormStats,
    reader: ZarrWindowReader,
    start: int,
    calibrator: ProbabilityCalibrator | None = None,
    *,
    neve_satellite: np.ndarray | None = None,
    stazioni: np.ndarray | None = None,
    ingressi_ifs: bool = False,
    correzione_ifs: CorrezioneMensileIfs | None = None,
) -> Forecast:
    """Esegue la rete su una finestra e converte l'uscita in unita' fisiche.

    Con le nuvole da satellite nel layout il lettore fornisce `nuvole_sat` (NaN dove manca);
    con la neve da satellite `neve_satellite` porta i canali `(2, H, W)` di `NEVE_CANALI`,
    calcolati come in validazione. Un layout senza neve da satellite la ignora. Con le stazioni
    puntuali `stazioni` e' il loro token `(stazione, caratteristica)`; senza, lo si ricava dallo
    store per stazione del lettore. `ingressi_ifs` dice che il lettore da' analisi IFS in tutti
    gli ingressi di stato: un modello con la correzione IFS accanto agli ingressi le riceve con
    `correzione_ifs` e la provenienza 1, come nel dataset (`WeatherWindowDataset`); senza,
    provenienza 0 e correzioni nulle, come con ERA5. Con la griglia globale il lettore da'
    `campi_globali` e `riquadro_globale` (ERA5, o analisi IFS a 2 gradi con ingressi IFS).
    """
    network.eval()
    n_input = config.windows.input_slots
    finestra = reader.read_window(start, n_input)
    ingressi_stazioni: tuple[torch.Tensor, ...] = ()
    if input_layout.include_stazioni_puntuali:
        if stazioni is None:
            if not hasattr(reader, "stazioni_punti"):
                raise PredictionError("Il modello usa le stazioni puntuali: servono i token")
            valori = reader.stazioni_punti(start, n_input)
            stazioni = token_stazioni(
                valori[STAZIONI_T2M], valori[STAZIONI_TP], reader.metadati_stazioni_punti, stats
            )
        ingressi_stazioni = (torch.from_numpy(stazioni).unsqueeze(0),)
    ingressi_nominali: dict[str, torch.Tensor] = {}
    valori_inca: dict[str, np.ndarray] = {}
    if input_layout.include_inca:
        if not hasattr(reader, "inca"):
            raise PredictionError("Il modello usa l'innesto INCA: serve il lettore INCA")
        impostazioni = config.features
        variabili = tuple(
            dict.fromkeys([*impostazioni.inca_variabili, *impostazioni.inca_bersagli])
        )
        valori_inca = reader.inca(start, n_input, variabili)
        ingressi_nominali = {
            "inca": torch.from_numpy(
                ingresso_inca(valori_inca, impostazioni.inca_variabili, stats, reader.statici_inca)
            ).unsqueeze(0)
        }
    if input_layout.include_era5_globale:
        # Come nel dataset: ERA5 dal lettore di addestramento, analisi IFS a 2 gradi da quelli
        # degli ingressi IFS (`LettoreIngressiIfs`, `previsione_operativa.LettoreConGlobale`).
        if not hasattr(reader, "campi_globali"):
            raise PredictionError("Il modello usa la griglia globale: serve il suo lettore")
        ingressi_nominali["globale"] = torch.from_numpy(
            ingresso_era5_globale(
                reader.campi_globali(start, n_input), stats, reader.riquadro_globale
            )
        ).unsqueeze(0)

    riferimento = reader.valid_time(start + n_input - 1)
    correzioni = None
    if ingressi_ifs and input_layout.include_correzione_ifs:
        if correzione_ifs is None:
            raise PredictionError(
                "Ingressi IFS grezzi con la correzione accanto: manca la correzione mensile"
            )
        stato = dict.fromkeys(
            canale.source_variable
            for canale in input_layout.channels
            if canale.group == GROUP_STATE
        )
        correzioni = {nome: correzione_ifs.correzione(nome, riferimento) for nome in stato}
    caratteristiche = build_input_tensor(
        input_layout,
        finestra,
        stats,
        static_fields=reader.static,
        latitudes=reader.latitudes,
        longitudes=reader.longitudes,
        reference_time=riferimento,
        slot_hours=config.time.slot_hours,
        # Come in validazione: gli ultimi slot IMERG non sono ancora pubblicati.
        imerg_masked_slots=(
            config.features.imerg_mascherati_valutazione if input_layout.include_imerg else 0
        ),
        neve_satellite=neve_satellite,
        correzione_ifs=correzioni,
        provenienza_ifs=1.0 if ingressi_ifs else 0.0,
    )
    uscita = network(
        torch.from_numpy(caratteristiche).unsqueeze(0), *ingressi_stazioni, **ingressi_nominali
    )
    previsione = output_layout.apply_anchor(
        uscita_grossa(uscita),
        {
            nome: valore.unsqueeze(0)
            for nome, valore in diurnal_baselines(config, stats, finestra).items()
        },
    )

    media_norm = output_layout.select(previsione, "t2m", "mean")[0].numpy()
    log_var = output_layout.select(previsione, "t2m", "log_var")
    t2m_mean = stats.denormalize("t2m", media_norm)
    # La deviazione standard e' in unita' normalizzate: basta riscalarla, perche' la
    # trasformazione della temperatura e' l'identita'. Log-varianza limitata come nella loss.
    t2m_std = torch.exp(0.5 * soft_clamp(log_var))[0].numpy() * stats.std["t2m"]

    probabilita = torch.sigmoid(output_layout.select(previsione, "tp", "occurrence_logit"))[
        0
    ].numpy()
    if calibrator is not None:
        # La rete ordina bene ma sbaglia la scala: senza questa correzione un "40 % di
        # pioggia" non corrisponde a piovere nel 40 % dei casi in cui viene dichiarato.
        probabilita = calibrator.apply(probabilita)
    quantita = stats.denormalize("tp", output_layout.select(previsione, "tp", "amount")[0].numpy())
    # La quantita' e' condizionata alla pioggia: il valore atteso la pesa con la
    # probabilita' che piova davvero.
    quantita_attesa = np.clip(quantita, 0.0, None) * probabilita

    frazione = torch.sigmoid(output_layout.select(previsione, "sf", "fraction_logit"))[0].numpy()
    # Probabilita' che nevichi = probabilita' che precipiti, per la quota di neve.
    neve = probabilita * frazione

    def _media_fisica(nome: str) -> np.ndarray | None:
        if nome not in output_layout.variables:
            return None
        media = output_layout.media_prevista(previsione, nome, stats)[0].numpy()
        return stats.denormalize(nome, media).astype(np.float32)

    # Gli istanti previsti sono nel futuro e nello store non ci sono: leggerli da li'
    # funzionava solo finche' si verificava il passato, e falliva sull'ultima finestra
    # disponibile, cioe' l'unico caso in cui una previsione serve davvero.
    istanti = tuple(
        advance_slots(riferimento, passo + 1, config.time.slot_hours)
        for passo in range(config.windows.output_slots)
    )

    soglie_neve = next(
        (
            target.soglie_24h_mm
            for target in config.targets
            if target.name == "sf" and target.soglie_24h_mm
        ),
        None,
    )
    probabilita_soglie = None
    if soglie_neve:
        probabilita_soglie = {}
        for soglia, componente in zip(
            soglie_neve, output_layout.threshold_components("sf"), strict=True
        ):
            valori = torch.sigmoid(output_layout.select(previsione, "sf", componente))[0].numpy()
            valori = valori.astype(np.float32)
            valori[: SLOT_PER_GIORNO - 1] = np.nan
            probabilita_soglie[float(soglia)] = valori

    return Forecast(
        init_time=riferimento,
        valid_times=istanti,
        latitudes=reader.latitudes,
        # Entrambe le coordinate vengono dallo store, non dalla configurazione: sono
        # gli assi dei dati che si stanno prevedendo.
        longitudes=reader.longitudes,
        t2m_mean=t2m_mean.astype(np.float32),
        t2m_std=t2m_std.astype(np.float32),
        precip_probability=probabilita.astype(np.float32),
        # In millimetri: i metri di ERA5 non sono leggibili.
        precip_amount=(quantita_attesa * 1000.0).astype(np.float32),
        snow_probability=neve.astype(np.float32),
        tcc_percent=(
            None
            if (nuvole := _media_fisica("tcc")) is None
            else (np.clip(nuvole, 0.0, 1.0) * 100.0).astype(np.float32)
        ),
        u10=_media_fisica("u10"),
        v10=_media_fisica("v10"),
        snow_threshold_probability=probabilita_soglie,
        campi_fini=(
            _campi_fini(uscita.fine, valori_inca, config, stats)
            if isinstance(uscita, UsciteInnesto)
            else None
        ),
    )


def _campi_fini(
    uscita_fine: torch.Tensor,
    valori_ingresso: dict[str, np.ndarray],
    config: Config,
    stats: NormStats,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Media (sull'ancora diurna, come in addestramento) e deviazione standard a 1 km."""
    variabili = tuple(config.features.inca_bersagli)
    uscite = config.windows.output_slots
    indici = [
        diurnal_reference_index(scadenza, config.windows.input_slots, config.time.slots_per_day)
        for scadenza in range(uscite)
    ]
    ancore = ancore_inca(valori_ingresso, variabili, stats, indici)
    campi = {}
    for nome in variabili:
        media = blocco_innesto(uscita_fine, variabili, uscite, nome, "mean")[0].numpy()
        log_var = blocco_innesto(uscita_fine, variabili, uscite, nome, "log_var")
        sigma = torch.exp(0.5 * soft_clamp(log_var))[0].numpy()
        variabile, fattore = NORMALIZZAZIONE_INCA[nome]
        campi[nome] = (
            denormalizza_inca(nome, media + ancore[nome], stats),
            (sigma * stats.std[variabile] / fattore).astype(np.float32),
        )
    return campi


def forecast_to_table(forecast: Forecast, *, stride: int = 1) -> pl.DataFrame:
    """Previsione in forma lunga, un record per punto e scadenza.

    `stride` sottocampiona la griglia: la tabella completa ha quasi un milione di
    righe per previsione, utile da archiviare ma scomoda da ispezionare.
    """
    latitudini = forecast.latitudes[::stride]
    longitudini = forecast.longitudes[::stride]
    griglia_lat, griglia_lon = np.meshgrid(latitudini, longitudini, indexing="ij")
    piatta_lat = griglia_lat.reshape(-1)
    piatta_lon = griglia_lon.reshape(-1)

    blocchi: list[pl.DataFrame] = []
    for scadenza, istante in enumerate(forecast.valid_times):
        ore = int((istante - forecast.init_time).total_seconds() // 3600)
        sezione = (slice(None, None, stride), slice(None, None, stride))
        blocchi.append(
            pl.DataFrame(
                {
                    "init_time": [forecast.init_time] * piatta_lat.size,
                    "valid_time": [istante] * piatta_lat.size,
                    "lead_slot": np.full(piatta_lat.size, scadenza, dtype=np.int16),
                    "lead_hours": np.full(piatta_lat.size, ore, dtype=np.int16),
                    "latitude": piatta_lat,
                    "longitude": piatta_lon,
                    "t2m_mean": forecast.t2m_mean[scadenza][sezione].reshape(-1),
                    "t2m_std": forecast.t2m_std[scadenza][sezione].reshape(-1),
                    "precip_probability": forecast.precip_probability[scadenza][sezione].reshape(
                        -1
                    ),
                    "precip_amount": forecast.precip_amount[scadenza][sezione].reshape(-1),
                    "snow_probability": forecast.snow_probability[scadenza][sezione].reshape(-1),
                }
            )
        )
    return cast_to_schema(pl.concat(blocchi), FORECAST)


def summarize(forecast: Forecast) -> pl.DataFrame:
    """Riepilogo per scadenza: quanto e' calda, piovosa e nevosa la previsione."""
    righe = []
    for scadenza, istante in enumerate(forecast.valid_times):
        righe.append(
            {
                "lead_slot": scadenza,
                "valid_time": istante,
                "t2m_mean_celsius": float(forecast.t2m_mean[scadenza].mean()),
                "t2m_std_celsius": float(forecast.t2m_std[scadenza].mean()),
                "precip_probability_mean": float(forecast.precip_probability[scadenza].mean()),
                "precip_amount_mm_mean": float(forecast.precip_amount[scadenza].mean()),
                "snow_probability_mean": float(forecast.snow_probability[scadenza].mean()),
            }
        )
    return pl.DataFrame(righe)


__all__ = [
    "Forecast",
    "PredictionError",
    "forecast_to_table",
    "latest_usable_start",
    "load_calibrator",
    "predict_window",
    "summarize",
]
