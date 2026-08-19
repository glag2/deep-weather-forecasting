"""Report PDF di una previsione: mappe, andamenti e focus locale.

Una previsione e' un insieme di array `(scadenza, latitudine, longitudine)`: leggibile
da codice, non da una persona. Questo modulo produce il documento che si guarda, con la
stessa scala di colore su tutte le scadenze di una variabile, perche' una scala per
pannello farebbe sembrare uguali giorni molto diversi.

Due scelte vanno dichiarate. Le mappe sono `imshow` con estensione geografica e nessuna
linea di costa: `cartopy` non e' fra le dipendenze del progetto e aggiungerla per
disegnare contorni non sarebbe giustificato. Le latitudini di ERA5 sono **decrescenti**,
quindi la riga 0 e' il nord: da qui `origin="upper"`, altrimenti le mappe risulterebbero
capovolte senza che nulla segnali l'errore.
"""

from __future__ import annotations

import math
import re
import textwrap
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from dwf.data.features import latitude_channels
from dwf.documentation import (
    PREFISSO_VERBATIM,
    SEZIONI_TECNICHE,
    DocSection,
    measured_section,
    precipitation_section,
)
from dwf.predict import summarize
from dwf.thermo import latent_heat_content
from dwf.variables import spec_by_short_name

if TYPE_CHECKING:  # pragma: no cover - solo per i tipi
    from collections.abc import Sequence

    from dwf.data.features import InputLayout
    from dwf.models.heads import OutputLayout
    from dwf.predict import Forecast

# A4 orizzontale in pollici: le mappe sono piu' larghe che alte, come il dominio.
PAGE_SIZE_INCHES = (11.69, 8.27)

# Pannelli per pagina: una griglia 3 x 3 copre esattamente le 9 scadenze previste.
PANEL_ROWS = 3
PANEL_COLUMNS = 3

# Impaginazione delle pagine di testo. Larghezza e numero di righe sono ricavati dalla
# pagina orizzontale con carattere a larghezza fissa da 9 punti: al di la' di questi
# valori il testo esce dal foglio senza che nulla lo segnali, perche' matplotlib non
# manda a capo e non impagina.
DOC_LINE_WIDTH = 96
DOC_LINES_PER_PAGE = 42

# Coda esclusa dagli estremi della scala di colore. Con gli estremi assoluti un solo
# punto anomalo appiattirebbe tutto il resto della mappa in una sola tinta.
DEFAULT_QUANTILE = 0.02

# Pressione standard al livello del mare, usata solo come ripiego quando il campo di
# pressione non viene fornito: sull'acqua e' quasi esatta, in quota sovrastima.
STANDARD_PRESSURE_PA = 101325.0

# Vigo di Cadore nella griglia a 0.25 gradi con origine a 75 N / 40 W.
VIGO_ROW = 114
VIGO_COLUMN = 210
VIGO_NAME = "Vigo di Cadore"

# Quota della cella di griglia contro quota reale del paese. La cella media l'intero
# Cadore, creste comprese, e risulta 512 m piu' alta del fondovalle abitato.
VIGO_MODEL_ELEVATION_M = 1463.0
VIGO_REAL_ELEVATION_M = 951.0

# Gradiente termico verticale standard dell'atmosfera, in K per metro.
STANDARD_LAPSE_RATE_K_PER_M = 0.0065


class ReportError(RuntimeError):
    """Errore nella costruzione del report."""


@dataclass(frozen=True, slots=True)
class MapFrame:
    """Come collocare un array sulla mappa: estensione e verso delle righe.

    `extent` e' nell'ordine richiesto da matplotlib, `(ovest, est, sud, nord)`, e cade
    sui **bordi** delle celle, non sui centri: con i centri meta' cella resterebbe fuori
    dalla mappa a ogni lato.
    """

    extent: tuple[float, float, float, float]
    origin: str


def map_frame(latitudes: np.ndarray, longitudes: np.ndarray) -> MapFrame:
    """Riquadro geografico dedotto dagli assi, con il verso corretto delle righe."""
    lat = np.asarray(latitudes, dtype=np.float64)
    lon = np.asarray(longitudes, dtype=np.float64)
    if lat.size < 2 or lon.size < 2:
        raise ReportError(
            f"Servono almeno due punti per asse per dedurre il passo della griglia: "
            f"ricevuti {lat.size} in latitudine e {lon.size} in longitudine"
        )

    passo_lat = abs(float(lat[1] - lat[0])) / 2.0
    passo_lon = abs(float(lon[1] - lon[0])) / 2.0
    sud, nord = float(lat.min()) - passo_lat, float(lat.max()) + passo_lat
    ovest, est = float(lon.min()) - passo_lon, float(lon.max()) + passo_lon

    # Riga 0 al nord (latitudini decrescenti, come le fornisce ERA5) significa origine
    # in alto; con latitudini crescenti l'origine va in basso.
    origine = "upper" if lat[0] > lat[-1] else "lower"
    return MapFrame(extent=(ovest, est, sud, nord), origin=origine)


def colour_scale(
    field: np.ndarray, *, quantile: float = DEFAULT_QUANTILE, symmetric: bool = False
) -> tuple[float, float]:
    """Estremi di colore condivisi da tutte le scadenze di una variabile.

    Condividerli e' il punto: e' l'unico modo in cui il confronto fra pannelli dice
    qualcosa sull'evoluzione invece che sulla normalizzazione di ciascuno.
    """
    if not 0.0 <= quantile < 0.5:
        raise ReportError(f"quantile deve stare in [0, 0.5): ricevuto {quantile}")
    valori = np.asarray(field, dtype=np.float64)
    finiti = valori[np.isfinite(valori)]
    if finiti.size == 0:
        raise ReportError("Il campo non contiene valori finiti: nessuna scala calcolabile")

    if symmetric:
        estremo = float(np.quantile(np.abs(finiti), 1.0 - quantile))
        estremo = max(estremo, 1e-6)
        return -estremo, estremo

    minimo = float(np.quantile(finiti, quantile))
    massimo = float(np.quantile(finiti, 1.0 - quantile))
    if massimo <= minimo:
        # Campo costante o quasi: senza un margine matplotlib disegnerebbe una tinta unica
        # e la barra dei colori non avrebbe tacche.
        margine = max(abs(minimo) * 1e-3, 1e-6)
        return minimo - margine, massimo + margine
    return minimo, massimo


def check_grid(forecast: Forecast) -> tuple[int, int, int]:
    """Verifica che i campi combacino con gli assi e restituisce `(scadenze, righe, colonne)`.

    Un campo trasposto o con una scadenza in meno non fa fallire il disegno: produce
    mappe plausibili e sbagliate, quindi va intercettato prima.
    """
    n_lead = len(forecast.valid_times)
    n_lat = int(np.asarray(forecast.latitudes).size)
    n_lon = int(np.asarray(forecast.longitudes).size)
    attesa = (n_lead, n_lat, n_lon)

    campi = {
        "t2m_mean": forecast.t2m_mean,
        "t2m_std": forecast.t2m_std,
        "precip_probability": forecast.precip_probability,
        "precip_amount": forecast.precip_amount,
        "snow_probability": forecast.snow_probability,
    }
    for nome, campo in campi.items():
        forma = tuple(np.asarray(campo).shape)
        if forma != attesa:
            raise ReportError(
                f"Il campo {nome!r} ha forma {forma}, attesa {attesa} "
                f"(scadenze x latitudini x longitudini)"
            )
    return attesa


def elevation_bias_kelvin(
    *,
    model_elevation_m: float = VIGO_MODEL_ELEVATION_M,
    real_elevation_m: float = VIGO_REAL_ELEVATION_M,
    lapse_rate_k_per_m: float = STANDARD_LAPSE_RATE_K_PER_M,
) -> float:
    """Errore sistematico di temperatura dovuto al dislivello fra cella e paese.

    Positivo significa che il modello e' **piu' freddo** del luogo reale, perche' la
    cella sta piu' in alto: e' un errore della rappresentazione del terreno, non della
    rete, e va dichiarato accanto ai numeri locali.
    """
    return (model_elevation_m - real_elevation_m) * lapse_rate_k_per_m


def local_series(
    forecast: Forecast, *, row: int = VIGO_ROW, column: int = VIGO_COLUMN
) -> pl.DataFrame:
    """Previsione in una singola cella di griglia, una riga per scadenza."""
    _, n_lat, n_lon = check_grid(forecast)
    if not 0 <= row < n_lat or not 0 <= column < n_lon:
        raise ReportError(
            f"Cella ({row}, {column}) fuori dalla griglia {n_lat} x {n_lon}: "
            f"la previsione non copre quel punto"
        )

    return pl.DataFrame(
        {
            "lead_slot": np.arange(len(forecast.valid_times), dtype=np.int16),
            "valid_time": list(forecast.valid_times),
            "t2m_mean_celsius": forecast.t2m_mean[:, row, column].astype(np.float64),
            "t2m_std_celsius": forecast.t2m_std[:, row, column].astype(np.float64),
            "precip_probability": forecast.precip_probability[:, row, column].astype(
                np.float64
            ),
            "precip_amount_mm": forecast.precip_amount[:, row, column].astype(np.float64),
            "snow_probability": forecast.snow_probability[:, row, column].astype(np.float64),
        }
    )


def latent_heat_fields(
    forecast: Forecast,
    *,
    dewpoint_celsius: np.ndarray | None = None,
    pressure_pa: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Calore latente per scadenza, con l'ipotesi usata per l'umidita'.

    La rete non prevede il punto di rugiada: senza un campo osservato da persistere,
    l'unica ipotesi difendibile e' l'aria satura, che da' il **massimo** contenuto
    latente compatibile con la temperatura prevista. L'etichetta restituita dichiara
    quale delle due ipotesi e' in uso, cosi' la pagina non presenta come previsione un
    limite superiore.
    """
    n_lead, n_lat, n_lon = check_grid(forecast)
    temperatura = np.asarray(forecast.t2m_mean, dtype=np.float32)

    if dewpoint_celsius is None:
        rugiada = temperatura
        ipotesi = "aria satura (limite superiore: la rugiada non e' prevista)"
    else:
        rugiada = _broadcast_field(
            dewpoint_celsius, (n_lead, n_lat, n_lon), name="dewpoint_celsius"
        )
        ipotesi = "rugiada dell'ultimo istante osservato, persistita sulle scadenze"

    if pressure_pa is None:
        pressione = np.full_like(temperatura, STANDARD_PRESSURE_PA)
    else:
        pressione = _broadcast_field(pressure_pa, (n_lead, n_lat, n_lon), name="pressure_pa")

    return latent_heat_content(temperatura, rugiada, pressione), ipotesi


def _broadcast_field(
    values: np.ndarray, shape: tuple[int, int, int], *, name: str
) -> np.ndarray:
    """Porta un campo bidimensionale o tridimensionale alla forma della previsione."""
    campo = np.asarray(values, dtype=np.float32)
    if campo.shape == shape:
        return campo
    if campo.shape == shape[1:]:
        return np.broadcast_to(campo, shape).astype(np.float32)
    raise ReportError(
        f"{name} ha forma {campo.shape}: attesa {shape} oppure {shape[1:]} "
        f"(un solo istante da replicare sulle scadenze)"
    )


# --------------------------------------------------------------------------- #
# Struttura del documento
# --------------------------------------------------------------------------- #

# Titoli delle pagine grafiche. Sono chiavi e non solo etichette: il piano del documento
# le usa per assegnare a ogni pagina il numero del suo capitolo, quindi cambiarne una qui
# la cambia insieme nell'indice e nell'intestazione della pagina.
TITOLO_RIEPILOGO = "Riepilogo della previsione"
TITOLO_INGRESSO_CANALI = "Canali di ingresso significativi"
TITOLO_INGRESSO_COMPOSIZIONE = "Composizione dei canali di ingresso"
TITOLO_INGRESSO_TEMPO = "Struttura temporale della finestra"
TITOLO_ARCHITETTURA = "Schema a blocchi e ripartizione dei parametri"
TITOLO_USCITA_CANALI = "Canali di uscita"
TITOLO_USCITA_INCERTEZZA = "Media prevista e incertezza dichiarata"
TITOLO_USCITA_PIOGGIA = "Pioggia: probabilita' di occorrenza e quantita'"
TITOLO_USCITA_OSSERVATO = "Previsto e osservato alla stessa scadenza"
TITOLO_MAPPA_T2M = "Temperatura a 2 m prevista"
TITOLO_MAPPA_PROBABILITA = "Probabilita' di precipitazione"
TITOLO_MAPPA_PIOGGIA = "Precipitazione attesa"
TITOLO_MAPPA_NEVE = "Probabilita' di neve"
TITOLO_MAPPA_LATENTE = "Contenuto di calore latente"
TITOLO_ANDAMENTI = "Andamento medio sul dominio e incertezza"
TITOLO_FOCUS = "Focus locale su una cella di griglia"
TITOLO_INDICE = "Indice"

# Capitoli delle sezioni testuali. I titoli arrivano da `documentation.py`, che non
# contiene numeri: la gerarchia sta qui, cosi' aggiungere una sezione la' non sfalsa
# alcuna numerazione.
CAPITOLI_TESTO: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Dai dati alla previsione",
        (
            "Che giro fanno i dati, in breve",
            "L'ingestione passo per passo, e perche' ogni passo esiste",
            "Dalla richiesta ai dati al file di previsione",
        ),
    ),
    (
        "Modello e addestramento",
        (
            "Che cosa vede la rete",
            "Come e' fatto il modello",
            "Che cosa produce la rete, e come si legge",
            "Come si riaddestra, e le manopole che contano",
        ),
    ),
    (
        "Risultati e lettura",
        (
            "Come si leggono questi risultati",
            "I numeri di questo fold",
            "Pioggia e neve",
            "Che cosa vale il modello, e cosa manca",
            "Quanto e' utilizzabile, confrontato con un sito meteo",
            "Dove leggere i risultati degli esperimenti in corso",
        ),
    ),
)

# Capitolo di ripiego per una sezione sconosciuta che non ne segue alcuna.
CAPITOLO_TESTO_RESIDUO = "Altre note tecniche"

# Larghezza della colonna del numero di capitolo nell'indice.
INDEX_NUMBER_WIDTH = 7


@dataclass(frozen=True, slots=True)
class PlannedSection:
    """Un sottocapitolo del piano: numero, titolo e quante pagine occupa."""

    number: str
    title: str
    pages: int


@dataclass(frozen=True, slots=True)
class PlannedChapter:
    """Un capitolo del piano, con i suoi sottocapitoli in ordine di stampa."""

    number: int
    title: str
    sections: tuple[PlannedSection, ...] = ()

    @property
    def pages(self) -> int:
        return sum(sezione.pages for sezione in self.sections)


@dataclass(frozen=True, slots=True)
class IndexEntry:
    """Una riga dell'indice: numero, titolo e pagina reale su cui inizia."""

    number: str
    title: str
    page: int


def text_chapters(
    sections: Sequence[DocSection],
) -> list[tuple[str, list[DocSection]]]:
    """Raggruppa le sezioni testuali in capitoli, conservandone l'ordine relativo.

    Un titolo non elencato in `CAPITOLI_TESTO` entra nel capitolo della sezione che lo
    precede: e' il modo di dichiarare "sottocapitolo del precedente" senza toccare
    `documentation.py`, e fa si' che una sezione aggiunta domani resti accanto a quella
    di cui parla invece di far fallire il documento.
    """
    appartenenza = {
        titolo: capitolo for capitolo, titoli in CAPITOLI_TESTO for titolo in titoli
    }
    gruppi: dict[str, list[DocSection]] = {}
    ordine: list[str] = []
    corrente = CAPITOLO_TESTO_RESIDUO
    for sezione in sections:
        corrente = appartenenza.get(sezione.title, corrente)
        if corrente not in gruppi:
            gruppi[corrente] = []
            ordine.append(corrente)
        gruppi[corrente].append(sezione)
    return [(nome, gruppi[nome]) for nome in ordine]


def section_page_count(section: DocSection) -> int:
    """Pagine occupate da una sezione testuale, senza impaginarla davvero."""
    return len(paginate(wrap_section(section)))


def document_plan(
    graphic_chapters: Sequence[tuple[str, Sequence[str]]],
    text_groups: Sequence[tuple[str, Sequence[DocSection]]],
) -> tuple[PlannedChapter, ...]:
    """Capitoli numerati con il numero di pagine di ciascun sottocapitolo.

    Il piano si costruisce **prima** di disegnare: ogni pagina grafica occupa una pagina
    esatta (anche quando dichiara un dato mancante, che resta una pagina) e le pagine di
    testo sono contabili senza renderizzare nulla. E' per questo che l'indice puo' stare
    all'inizio con numeri di pagina reali e non stimati, senza impaginare due volte.
    """
    capitoli: list[PlannedChapter] = []
    numero = 0
    for titolo, pagine in graphic_chapters:
        if not pagine:
            continue
        numero += 1
        capitoli.append(
            PlannedChapter(
                number=numero,
                title=titolo,
                sections=tuple(
                    PlannedSection(f"{numero}.{indice}", nome, 1)
                    for indice, nome in enumerate(pagine, start=1)
                ),
            )
        )
    for titolo, sezioni in text_groups:
        if not sezioni:
            continue
        numero += 1
        capitoli.append(
            PlannedChapter(
                number=numero,
                title=titolo,
                sections=tuple(
                    PlannedSection(
                        f"{numero}.{indice}", sezione.title, section_page_count(sezione)
                    )
                    for indice, sezione in enumerate(sezioni, start=1)
                ),
            )
        )
    return tuple(capitoli)


def index_lines(entries: Sequence[IndexEntry], width: int = DOC_LINE_WIDTH) -> list[str]:
    """Righe dell'indice, con i sottocapitoli rientrati e la pagina a destra."""
    righe = [f"{'cap.':<{INDEX_NUMBER_WIDTH}}{'titolo':<{width - INDEX_NUMBER_WIDTH - 5}}pag."]
    righe.append("-" * width)
    for voce in entries:
        rientro = "  " if "." in voce.number else ""
        titolo = f"{rientro}{voce.title}"
        larghezza_titolo = width - INDEX_NUMBER_WIDTH - 5
        righe.append(
            f"{voce.number:<{INDEX_NUMBER_WIDTH}}{titolo[:larghezza_titolo]:<{larghezza_titolo}}"
            f"{voce.page:>4}"
        )
    return righe


def index_page_count(plan: Sequence[PlannedChapter]) -> int:
    """Pagine occupate dall'indice, contate sulle sole voci: non dipende dalle pagine."""
    voci = sum(1 + len(capitolo.sections) for capitolo in plan)
    return max(1, math.ceil((voci + 2) / DOC_LINES_PER_PAGE))


def index_entries(
    plan: Sequence[PlannedChapter], *, first_page: int
) -> list[IndexEntry]:
    """Voci dell'indice con il numero di pagina reale su cui ciascuna inizia."""
    voci: list[IndexEntry] = []
    pagina = first_page
    for capitolo in plan:
        voci.append(IndexEntry(str(capitolo.number), capitolo.title, pagina))
        for sezione in capitolo.sections:
            voci.append(IndexEntry(sezione.number, sezione.title, pagina))
            pagina += sezione.pages
    return voci


class _Numerazione:
    """Cerca per titolo il numero di capitolo assegnato dal piano.

    Un titolo assente restituisce una stringa vuota invece di sollevare: una pagina senza
    numero e' un difetto visibile, un report che non nasce e' un danno.
    """

    def __init__(self, plan: Sequence[PlannedChapter]) -> None:
        self._numeri = {
            sezione.title: sezione.number
            for capitolo in plan
            for sezione in capitolo.sections
        }

    def page_title(self, title: str, *, part: int = 1, total: int = 1) -> str:
        numero = self._numeri.get(title, "")
        prefisso = f"{numero}  " if numero else ""
        if total > 1:
            coda = f"(segue, {part} di {total})" if part > 1 else f"(1 di {total})"
            return f"{prefisso}{title} {coda}"
        return f"{prefisso}{title}"


# --------------------------------------------------------------------------- #
# Ingresso e uscita del modello, ricavati dai layout
# --------------------------------------------------------------------------- #

# Un canale in quota si riconosce dal nome: sigla della variabile piu' il livello in hPa
# (z500, t850, q700). E' la convenzione con cui il catalogo li genera.
NOME_LIVELLO_PRESSIONE = re.compile(r"^[a-z]+\d{3}$")

# Scadenza mostrata dalle pagine sull'uscita. La quarta e' a 24 ore dall'inizializzazione
# con gli slot 06/12/18: e' la scadenza su cui il progetto misura l'RMSE dichiarato.
SHOWCASE_LEAD = 3


@dataclass(frozen=True, slots=True)
class ModelContext:
    """Quel che serve alle pagine su ingresso, architettura e uscita.

    Solo i layout sono indispensabili: ogni altro pezzo puo' mancare, e in quel caso la
    pagina corrispondente dichiara che manca invece di disegnare un grafico vuoto.
    `input_fields` contiene l'ultimo istante osservato di alcune variabili dinamiche in
    unita' di lavoro, `observed_t2m` il campo verificante in gradi Celsius.
    """

    input_layout: InputLayout
    output_layout: OutputLayout
    network: object | None = None
    input_fields: dict[str, np.ndarray] | None = None
    static_fields: dict[str, np.ndarray] | None = None
    input_times: tuple[datetime, ...] = ()
    observed_t2m: np.ndarray | None = None


def _famiglia_di_variabile(name: str) -> str:
    """Famiglia di appartenenza di una variabile dinamica, dal catalogo delle variabili."""
    if NOME_LIVELLO_PRESSIONE.match(name):
        return "livelli di pressione"
    try:
        specifica = spec_by_short_name(name)
    except (KeyError, ValueError):
        return "altre variabili dinamiche"
    return (
        "accumulati di superficie"
        if specifica.kind == "accumulated"
        else "istantanei di superficie"
    )


def input_composition(layout: InputLayout) -> pl.DataFrame:
    """Canali di ingresso raggruppati per famiglia, con il dettaglio che li spiega.

    I numeri escono dal layout, l'unica fonte autorevole dell'ordine dei canali: scritti
    a mano si scollerebbero dalla configurazione alla prima variabile aggiunta.
    """
    from dwf.data.features import (
        GROUP_LATITUDE,
        GROUP_STATE,
        GROUP_STATIC,
        GROUP_TENDENCY,
        GROUP_TIME,
        GROUP_TOPOGRAPHY,
        GROUP_WIND,
    )

    etichette_gruppo = {
        GROUP_TENDENCY: "tendenze temporali",
        GROUP_WIND: "velocita' del vento derivata",
        GROUP_STATIC: "invarianti statici",
        GROUP_TOPOGRAPHY: "descrittori topografici",
        GROUP_LATITUDE: "codifica della latitudine",
        GROUP_TIME: "codifica del tempo",
    }

    conteggi: dict[str, int] = {}
    variabili: dict[str, set[str]] = {}
    ritardi: dict[str, set[int]] = {}
    gruppi: dict[str, str] = {}
    ordine: list[str] = []

    def registra(famiglia: str, canale: object) -> None:
        if famiglia not in conteggi:
            conteggi[famiglia] = 0
            variabili[famiglia] = set()
            ritardi[famiglia] = set()
            gruppi[famiglia] = canale.group  # type: ignore[attr-defined]
            ordine.append(famiglia)
        conteggi[famiglia] += 1
        variabili[famiglia].add(canale.source_variable)  # type: ignore[attr-defined]
        ritardi[famiglia].add(int(canale.lag))  # type: ignore[attr-defined]

    for canale in layout.channels:
        if canale.group == GROUP_STATE:
            registra(_famiglia_di_variabile(canale.source_variable), canale)
        else:
            registra(etichette_gruppo.get(canale.group, canale.group), canale)

    righe: list[dict[str, object]] = []
    for famiglia in ordine:
        n_variabili = len(variabili[famiglia])
        n_ritardi = len({lag for lag in ritardi[famiglia] if lag >= 0})
        gruppo = gruppi[famiglia]
        nome_variabili = "variabile" if n_variabili == 1 else "variabili"
        if gruppo == GROUP_STATE:
            dettaglio = f"{n_variabili} {nome_variabili} x {n_ritardi} slot della finestra"
        elif gruppo == GROUP_TENDENCY:
            dettaglio = f"{n_variabili} {nome_variabili} x {n_ritardi} ritardi"
        elif gruppo == GROUP_WIND:
            dettaglio = f"da u10 e v10, {n_ritardi} slot della finestra"
        elif gruppo == GROUP_STATIC:
            dettaglio = f"{conteggi[famiglia]} campi invarianti nel tempo"
        elif gruppo == GROUP_TOPOGRAPHY:
            dettaglio = f"{conteggi[famiglia]} descrittori ricavati dalla quota"
        elif gruppo == GROUP_LATITUDE:
            dettaglio = f"{conteggi[famiglia]} canali costanti per riga"
        elif gruppo == GROUP_TIME:
            dettaglio = f"{conteggi[famiglia]} canali ciclici (anno e giorno)"
        else:  # pragma: no cover - il layout non produce altri gruppi
            dettaglio = f"{conteggi[famiglia]} canali"
        righe.append(
            {
                "famiglia": famiglia,
                "canali": conteggi[famiglia],
                "dettaglio": dettaglio,
            }
        )
    return pl.DataFrame(righe)


def output_composition(layout: OutputLayout) -> pl.DataFrame:
    """Canali di uscita per blocco, come li dichiara `OutputLayout`."""
    return pl.DataFrame(
        [
            {
                "variabile": blocco.variable,
                "testa": blocco.head,
                "componente": blocco.component,
                "canali": blocco.n_channels,
                "intervallo": f"{blocco.start}-{blocco.stop - 1}",
            }
            for blocco in layout.blocks
        ]
    )


def architecture_blocks(
    network: object, *, height: int, width: int
) -> list[dict[str, object]]:
    """Blocchi della rete con parametri, quota sul totale e forma del tensore prodotto.

    I conteggi sono i `numel` dei parametri di ogni figlio diretto del modulo costruito e
    le forme derivano dalla sua `spec`: nessun numero e' scritto a mano, quindi cambiare
    `base_channels` o il numero di blocchi non rende lo schema falso.
    """
    spec = getattr(network, "spec", None)
    layout = getattr(network, "layout", None)
    if spec is None or layout is None:
        raise ReportError(
            "La rete non dichiara `spec` e `layout`: lo schema non e' ricavabile"
        )

    multiplo = max(1, int(getattr(spec, "size_multiple", 1)))
    altezza = -(-int(height) // multiplo) * multiplo
    larghezza = -(-int(width) // multiplo) * multiplo
    patch = max(1, int(getattr(spec, "patch", 1)))
    base = int(spec.base_channels)
    incorporati = int(getattr(spec, "embed_channels", base))

    pieno = (base, altezza, larghezza)
    token = (incorporati, altezza // patch, larghezza // patch)
    forme: dict[str, tuple[int, int, int]] = {
        "stem": pieno,
        "stem_norm": pieno,
        "to_tokens": token,
        "hca": token,
        "hca_merge": token,
        "blocks": token,
        "token_norm": token,
        "from_tokens": pieno,
        "merge": pieno,
        "output_norm": pieno,
        "output_conv": (int(layout.total_channels), int(height), int(width)),
    }

    voci: list[dict[str, object]] = []
    for nome, modulo in network.named_children():  # type: ignore[attr-defined]
        parametri = sum(int(p.numel()) for p in modulo.parameters())
        voci.append({"name": nome, "parameters": parametri, "shape": forme.get(nome)})
    totale = max(1, sum(int(voce["parameters"]) for voce in voci))
    for voce in voci:
        voce["share"] = int(voce["parameters"]) / totale
    return voci


# --------------------------------------------------------------------------- #
# Pagine
# --------------------------------------------------------------------------- #


def _new_page(title: str) -> Figure:
    """Figura di una pagina, costruita senza `pyplot` per non dipendere da un backend."""
    figura = Figure(figsize=PAGE_SIZE_INCHES)
    figura.suptitle(title, fontsize=14)
    return figura


def _lead_label(forecast: Forecast, lead: int) -> str:
    istante = forecast.valid_times[lead]
    ore = int((istante - forecast.init_time).total_seconds() // 3600)
    return f"+{ore} h  {istante:%d/%m %H} UTC"


def _map_page(
    pdf: PdfPages,
    forecast: Forecast,
    field: np.ndarray,
    *,
    title: str,
    colourbar_label: str,
    colourmap: str,
    limits: tuple[float, float],
    caption: str | None = None,
) -> None:
    """Una pagina con un pannello per scadenza e una sola barra dei colori."""
    riquadro = map_frame(forecast.latitudes, forecast.longitudes)
    figura = _new_page(title)
    assi = figura.subplots(PANEL_ROWS, PANEL_COLUMNS).ravel()
    minimo, massimo = limits
    immagine = None

    for lead, asse in enumerate(assi):
        if lead >= field.shape[0]:
            asse.set_visible(False)
            continue
        immagine = asse.imshow(
            field[lead],
            extent=riquadro.extent,
            origin=riquadro.origin,
            cmap=colourmap,
            vmin=minimo,
            vmax=massimo,
            interpolation="nearest",
            aspect="auto",
        )
        asse.set_title(_lead_label(forecast, lead), fontsize=8)
        asse.tick_params(labelsize=6)

    if immagine is not None:
        barra = figura.colorbar(immagine, ax=assi.tolist(), fraction=0.03, pad=0.02)
        barra.set_label(colourbar_label, fontsize=8)
        barra.ax.tick_params(labelsize=7)
    if caption is not None:
        figura.text(0.02, 0.015, caption, fontsize=7, style="italic")
    pdf.savefig(figura)


def _text_page(pdf: PdfPages, title: str, lines: Sequence[str]) -> None:
    """Pagina di sole righe monospaziate, come le pagine di documentazione."""
    figura = _new_page(title)
    figura.text(
        0.045, 0.90, "\n".join(lines),
        fontsize=9, va="top", family="monospace", linespacing=1.35,
    )
    pdf.savefig(figura)


def _message_page(pdf: PdfPages, title: str, message: str) -> None:
    """Pagina che dichiara un dato mancante.

    Esiste come pagina intera di proposito: il piano del documento conta una pagina per
    figura, e un grafico vuoto senza avviso sarebbe peggio di una misura dichiarata assente.
    """
    figura = _new_page(title)
    figura.text(
        0.5, 0.5, "\n".join(textwrap.wrap(f"Figura non prodotta: {message}", width=70)),
        fontsize=11, ha="center", va="center", style="italic", color="firebrick",
    )
    pdf.savefig(figura)


def _index_pages(pdf: PdfPages, entries: Sequence[IndexEntry]) -> int:
    """Scrive l'indice e restituisce quante pagine ha occupato."""
    pagine = paginate(index_lines(entries))
    for numero, pagina in enumerate(pagine, start=1):
        titolo = TITOLO_INDICE if len(pagine) == 1 else f"{TITOLO_INDICE} (segue)"
        _text_page(pdf, TITOLO_INDICE if numero == 1 else titolo, pagina)
    return len(pagine)


# Canali di ingresso mostrati sulla mappa, uno per famiglia. Il fattore converte le unita'
# di lavoro della pipeline in quelle dichiarate accanto alla scala.
CANALI_INGRESSO_MOSTRATI: tuple[tuple[str, str, str, str, float], ...] = (
    ("t2m", "istantaneo di superficie", "gradi Celsius", "RdBu_r", 1.0),
    ("tp", "accumulato sullo slot", "millimetri", "YlGnBu", 1000.0),
    ("z500", "in quota, 500 hPa", "metri geopotenziali", "viridis", 1.0 / 9.80665),
    ("lsm", "invariante statico", "frazione di terra", "YlOrBr", 1.0),
)


def _panel_map(
    asse: object,
    field: np.ndarray,
    frame: MapFrame,
    *,
    title: str,
    colourmap: str,
    label: str,
    figure: Figure,
    limits: tuple[float, float] | None = None,
) -> None:
    """Un pannello di mappa con la propria barra dei colori e le proprie unita'."""
    minimo, massimo = limits if limits is not None else colour_scale(field)
    immagine = asse.imshow(  # type: ignore[attr-defined]
        field,
        extent=frame.extent,
        origin=frame.origin,
        cmap=colourmap,
        vmin=minimo,
        vmax=massimo,
        interpolation="nearest",
        aspect="auto",
    )
    asse.set_title(title, fontsize=8)  # type: ignore[attr-defined]
    asse.tick_params(labelsize=6)  # type: ignore[attr-defined]
    barra = figure.colorbar(immagine, ax=asse, fraction=0.04, pad=0.02)
    barra.set_label(label, fontsize=7)
    barra.ax.tick_params(labelsize=6)


def _input_channels_page(
    pdf: PdfPages, forecast: Forecast, context: ModelContext, *, title: str
) -> None:
    """Mappe di alcuni canali di ingresso veri, una per famiglia di canali."""
    if not context.input_fields and not context.static_fields:
        _message_page(
            pdf, title,
            "nessun campo di ingresso disponibile: lo store dichiarato in configurazione "
            "non e' stato letto",
        )
        return

    dinamici = context.input_fields or {}
    statici = context.static_fields or {}
    riquadro = map_frame(forecast.latitudes, forecast.longitudes)
    figura = _new_page(title)
    assi = figura.subplots(2, 3).ravel()
    # Con lo spazio predefinito la barra dei colori di un pannello finisce sulle tacche
    # del pannello accanto.
    figura.subplots_adjust(wspace=0.4, hspace=0.25)

    pannelli: list[tuple[str, np.ndarray | None, str, str]] = []
    for nome, famiglia, unita, mappa, fattore in CANALI_INGRESSO_MOSTRATI:
        campo = dinamici.get(nome, statici.get(nome))
        pannelli.append(
            (
                f"{nome} - {famiglia}",
                None if campo is None else np.asarray(campo, dtype=np.float32) * fattore,
                unita,
                mappa,
            )
        )

    # Canale derivato: il coseno della latitudine, calcolato dagli stessi assi della
    # previsione con la funzione che lo produce per la rete.
    derivato = latitude_channels(forecast.latitudes, int(np.asarray(forecast.longitudes).size))[1]
    pannelli.append(("lat_cos - canale derivato", derivato, "coseno della latitudine", "cividis"))

    for asse, (etichetta, campo, unita, mappa) in zip(assi, pannelli, strict=False):
        if campo is None:
            asse.set_title(etichetta, fontsize=8)
            asse.text(
                0.5, 0.5, "canale non disponibile", fontsize=8, ha="center", va="center",
                style="italic", color="firebrick", transform=asse.transAxes,
            )
            asse.set_xticks([])
            asse.set_yticks([])
            continue
        _panel_map(
            asse, campo, riquadro, title=etichetta, colourmap=mappa, label=unita,
            figure=figura,
        )
    for asse in assi[len(pannelli):]:
        asse.set_visible(False)

    figura.text(
        0.02, 0.015,
        f"Campi dell'ultimo istante osservato ({forecast.init_time:%Y-%m-%d %H} UTC), nelle "
        f"unita' di lavoro della pipeline e prima della normalizzazione: e' cio' che la rete "
        f"riceve, non una ricostruzione.",
        fontsize=7, style="italic",
    )
    pdf.savefig(figura)


def _input_composition_page(
    pdf: PdfPages, context: ModelContext, *, title: str
) -> None:
    """Tabella della composizione dei canali di ingresso, per famiglia."""
    tabella = input_composition(context.input_layout)
    intestazione = f"{'famiglia':<32}{'canali':>8}   {'dettaglio':<40}"
    righe = [intestazione, "-" * len(intestazione)]
    for riga in tabella.iter_rows(named=True):
        righe.append(
            f"{riga['famiglia']!s:<32}{int(riga['canali']):>8}   {riga['dettaglio']!s:<40}"
        )
    righe.append("-" * len(intestazione))
    righe.append(f"{'totale':<32}{context.input_layout.n_channels:>8}")
    righe.extend(
        [
            "",
            f"Finestra di ingresso: {context.input_layout.input_slots} slot; ritardi delle "
            f"tendenze: {', '.join(str(lag) for lag in context.input_layout.tendency_lags)} slot.",
            "",
            "I numeri vengono da InputLayout, che e' l'unica fonte autorevole dell'ordine",
            "dei canali: modello, dataset e normalizzazione leggono lo stesso layout.",
        ]
    )
    _text_page(pdf, title, righe)


def _temporal_structure_page(
    pdf: PdfPages, forecast: Forecast, context: ModelContext, *, title: str
) -> None:
    """Slot di ingresso e di uscita su un asse temporale, con le distanze reali."""
    figura = _new_page(title)
    asse = figura.subplots()

    istanti_ingresso = list(context.input_times)
    if not istanti_ingresso:
        _message_page(
            pdf, title, "gli istanti della finestra di ingresso non sono stati dichiarati"
        )
        return

    ore_ingresso = [
        (istante - forecast.init_time).total_seconds() / 3600.0 for istante in istanti_ingresso
    ]
    ore_uscita = [
        (istante - forecast.init_time).total_seconds() / 3600.0 for istante in forecast.valid_times
    ]

    asse.scatter(ore_ingresso, [1.0] * len(ore_ingresso), marker="s", color="tab:blue", s=45)
    asse.scatter(ore_uscita, [0.0] * len(ore_uscita), marker="o", color="tab:red", s=45)
    asse.axvline(0.0, color="grey", linewidth=1.0, linestyle="--")
    asse.text(0.0, 1.35, "ultimo istante osservato", fontsize=7, ha="center")

    for ora, istante in zip(ore_ingresso, istanti_ingresso, strict=True):
        asse.text(ora, 1.12, f"{istante:%H}", fontsize=6, ha="center", rotation=90)
    for ora, istante in zip(ore_uscita, forecast.valid_times, strict=True):
        asse.text(ora, -0.18, f"{istante:%d/%m %H}", fontsize=6, ha="center", rotation=90)

    # Le distanze fra scadenze non sono uguali: con slot a 06/12/18 UTC valgono 6, 6 e 12
    # ore, ed e' l'informazione che una figura a passo costante nasconderebbe.
    for precedente, successivo in pairwise(ore_uscita):
        asse.annotate(
            f"{successivo - precedente:.0f} h",
            xy=((precedente + successivo) / 2.0, 0.28),
            fontsize=7, ha="center", color="tab:red",
        )

    asse.set_ylim(-0.6, 1.7)
    asse.set_yticks([0.0, 1.0])
    asse.set_yticklabels(
        [f"uscita: {len(ore_uscita)} slot", f"ingresso: {len(ore_ingresso)} slot"], fontsize=8
    )
    asse.set_xlabel("ore dall'ultimo istante osservato", fontsize=8)
    asse.tick_params(labelsize=7)
    asse.grid(axis="x", alpha=0.3)

    figura.text(
        0.02, 0.02,
        "Gli slot sono tre al giorno (06, 12, 18 UTC): le scadenze distano 6, 6 e 12 ore, "
        "quindi non sono equidistanti e un errore a 24 ore non e' confrontabile con uno a "
        "18 ore senza dirlo.",
        fontsize=7, style="italic",
    )
    pdf.savefig(figura)


def _architecture_page(
    pdf: PdfPages, forecast: Forecast, context: ModelContext, *, title: str
) -> None:
    """Schema a blocchi con le forme dei tensori e la quota di parametri per blocco."""
    if context.network is None:
        _message_page(
            pdf, title, "la rete non e' disponibile (checkpoint assente): forme e "
            "conteggi di parametri sarebbero inventati",
        )
        return
    _, n_lat, n_lon = check_grid(forecast)
    try:
        blocchi = architecture_blocks(context.network, height=n_lat, width=n_lon)
    except ReportError as errore:
        _message_page(pdf, title, str(errore))
        return

    totale = sum(int(voce["parameters"]) for voce in blocchi)
    figura = _new_page(title)
    asse = figura.subplots()
    asse.set_axis_off()
    asse.set_xlim(0.0, 1.0)
    asse.set_ylim(0.0, 1.0)

    ingresso = int(context.network.spec.in_channels)
    voci = [
        {
            "name": f"ingresso ({ingresso} canali)",
            "parameters": 0,
            "share": 0.0,
            "shape": (ingresso, n_lat, n_lon),
        },
        *blocchi,
    ]

    altezza_riga = 0.86 / len(voci)
    altezza_blocco = altezza_riga * 0.62
    for indice, voce in enumerate(voci):
        centro_y = 0.93 - indice * altezza_riga - altezza_blocco / 2.0
        quota = float(voce["share"])
        # La larghezza porta l'informazione piu' utile dello schema: dove stanno i pesi.
        larghezza = 0.14 + 0.40 * quota
        asse.add_patch(
            Rectangle(
                (0.28 - larghezza / 2.0, centro_y - altezza_blocco / 2.0),
                larghezza, altezza_blocco,
                facecolor="tab:blue" if voce["parameters"] else "lightgrey",
                alpha=0.35 + 0.5 * quota, edgecolor="black", linewidth=0.8,
            )
        )
        asse.text(0.28, centro_y, str(voce["name"]), fontsize=8, ha="center", va="center")
        forma = voce["shape"]
        testo_forma = "-" if forma is None else " x ".join(str(valore) for valore in forma)
        asse.text(0.56, centro_y, testo_forma, fontsize=7, va="center", family="monospace")
        if voce["parameters"]:
            asse.text(
                0.74, centro_y,
                f"{int(voce['parameters']):>10,}  {quota * 100:5.1f}%",
                fontsize=7, va="center", family="monospace",
            )
            asse.barh(centro_y, 0.11 * quota, height=altezza_blocco * 0.5, left=0.88,
                      color="tab:orange")
        if indice < len(voci) - 1:
            asse.annotate(
                "", xy=(0.28, centro_y - altezza_riga + altezza_blocco / 2.0),
                xytext=(0.28, centro_y - altezza_blocco / 2.0),
                arrowprops={"arrowstyle": "->", "linewidth": 0.9},
            )

    nomi = [str(voce["name"]) for voce in voci]
    if "stem" in nomi and "merge" in nomi:
        y_stem = 0.93 - nomi.index("stem") * altezza_riga - altezza_blocco / 2.0
        y_merge = 0.93 - nomi.index("merge") * altezza_riga - altezza_blocco / 2.0
        # L'arco si inarca a sinistra dei blocchi: passandoci dentro nasconderebbe le forme.
        asse.annotate(
            "", xy=(0.10, y_merge), xytext=(0.10, y_stem),
            arrowprops={"arrowstyle": "->", "linewidth": 1.0, "color": "tab:green",
                        "connectionstyle": "arc3,rad=0.35"},
        )
        asse.text(0.055, (y_stem + y_merge) / 2.0, "scorciatoia\nlocale", fontsize=7,
                  color="tab:green", ha="center", va="center")

    asse.text(0.56, 0.965, "forma del tensore", fontsize=7, style="italic")
    asse.text(0.74, 0.965, "parametri e quota", fontsize=7, style="italic")

    figura.text(
        0.02, 0.02,
        "\n".join(
            textwrap.wrap(
                f"{type(context.network).__name__}: {totale:,} parametri in totale. Le forme "
                f"sono quelle della griglia intera ({n_lat} x {n_lon}), riempita al multiplo "
                f"richiesto dalla rete; larghezza dei rettangoli e barra a destra sono "
                f"proporzionali alla quota di parametri, quindi si vede subito quale blocco "
                f"pesa. I conteggi sono letti dal modello costruito, non da costanti.",
                width=150,
            )
        ),
        fontsize=7, style="italic",
    )
    pdf.savefig(figura)


def _output_channels_page(pdf: PdfPages, context: ModelContext, *, title: str) -> None:
    """Elenco dei canali di uscita, ricavato da `OutputLayout`."""
    layout = context.output_layout
    tabella = output_composition(layout)
    intestazione = (
        f"{'variabile':<12}{'testa':<14}{'componente':<20}{'canali':>7}   {'indici':<12}"
    )
    righe = [intestazione, "-" * len(intestazione)]
    for riga in tabella.iter_rows(named=True):
        righe.append(
            f"{riga['variabile']!s:<12}{riga['testa']!s:<14}"
            f"{riga['componente']!s:<20}{int(riga['canali']):>7}   "
            f"{riga['intervallo']!s:<12}"
        )
    righe.append("-" * len(intestazione))
    righe.append(f"{'totale':<46}{layout.total_channels:>7}")
    righe.extend(
        [
            "",
            f"Ogni componente vale {layout.output_slots} canali, uno per scadenza: la rete",
            "produce tutte le scadenze in un colpo, non una alla volta.",
            "",
            "Per la temperatura media e logaritmo della varianza: la previsione e' una",
            "distribuzione, quindi dichiara la propria incertezza. Per la pioggia il logit",
            "di occorrenza e la quantita' condizionata sono canali distinti, e la quantita'",
            "ha senso solo dove l'occorrenza e' probabile. Per la neve il logit della",
            "frazione nevosa della precipitazione, non una quantita' a se'.",
        ]
    )
    _text_page(pdf, title, righe)


def _pair_map_page(
    pdf: PdfPages,
    forecast: Forecast,
    *,
    title: str,
    lead: int,
    left: tuple[str, np.ndarray, str, str, tuple[float, float] | None],
    right: tuple[str, np.ndarray, str, str, tuple[float, float] | None],
    caption: str,
) -> None:
    """Due campi affiancati alla stessa scadenza, ognuno con la propria scala."""
    riquadro = map_frame(forecast.latitudes, forecast.longitudes)
    figura = _new_page(f"{title} - {_lead_label(forecast, lead)}")
    sinistra, destra = figura.subplots(1, 2)
    for asse, (etichetta, campo, unita, mappa, limiti) in zip(
        (sinistra, destra), (left, right), strict=True
    ):
        _panel_map(
            asse, campo, riquadro, title=etichetta, colourmap=mappa, label=unita,
            figure=figura, limits=limiti,
        )
    figura.text(0.02, 0.02, caption, fontsize=7, style="italic")
    pdf.savefig(figura)


def _uncertainty_page(pdf: PdfPages, forecast: Forecast, *, title: str, lead: int) -> None:
    _pair_map_page(
        pdf, forecast, title=title, lead=lead,
        left=(
            "media prevista", forecast.t2m_mean[lead], "gradi Celsius", "RdBu_r",
            colour_scale(forecast.t2m_mean),
        ),
        right=(
            "incertezza dichiarata", forecast.t2m_std[lead], "deviazione standard (K)",
            "magma", colour_scale(forecast.t2m_std),
        ),
        caption="Le due mappe escono dalla stessa testa gaussiana: la seconda e' quanto la "
        "rete dichiara di non sapere, e va letta insieme alla prima.",
    )


def _precipitation_pair_page(
    pdf: PdfPages, forecast: Forecast, *, title: str, lead: int
) -> None:
    _pair_map_page(
        pdf, forecast, title=title, lead=lead,
        left=(
            "probabilita' di occorrenza", forecast.precip_probability[lead], "probabilita'",
            "Blues", (0.0, 1.0),
        ),
        right=(
            "quantita' attesa", forecast.precip_amount[lead], "millimetri per slot",
            "YlGnBu", (0.0, max(colour_scale(forecast.precip_amount, quantile=0.001)[1], 1e-3)),
        ),
        caption="Sono due canali distinti della testa a soglia: la quantita' ha senso solo "
        "dove la probabilita' e' alta, quindi le due mappe si leggono insieme.",
    )


def _observed_page(
    pdf: PdfPages, forecast: Forecast, context: ModelContext, *, title: str, lead: int
) -> None:
    """Campo previsto e campo osservato alla stessa scadenza, con scala condivisa."""
    if context.observed_t2m is None:
        _message_page(
            pdf, title,
            "le osservazioni verificanti non sono disponibili: con ERA5 in ritardo di "
            "circa sei giorni la finestra prevista puo' cadere oltre la frontiera dei dati",
        )
        return
    osservato = np.asarray(context.observed_t2m, dtype=np.float32)
    if osservato.ndim != 3 or osservato.shape[0] <= lead:
        _message_page(
            pdf, title,
            f"il campo osservato ha forma {osservato.shape}: non copre la scadenza {lead}",
        )
        return

    previsto = forecast.t2m_mean[lead]
    limiti = colour_scale(np.stack([previsto, osservato[lead]]))
    scarto = float(np.nanmean(previsto - osservato[lead]))
    _pair_map_page(
        pdf, forecast, title=title, lead=lead,
        left=("previsto", previsto, "gradi Celsius", "RdBu_r", limiti),
        right=("osservato (ERA5)", osservato[lead], "gradi Celsius", "RdBu_r", limiti),
        caption=f"Stessa scala di colore sulle due mappe, altrimenti il confronto sarebbe "
        f"fra normalizzazioni. Scarto medio previsto meno osservato: {scarto:+.2f} K.",
    )


def wrap_section(section: DocSection, width: int = DOC_LINE_WIDTH) -> list[str]:
    """Righe pronte da stampare, con i blocchi a larghezza fissa lasciati intatti.

    Un blocco verbatim (tabella o comando) non va mandato a capo: l'allineamento e'
    informazione, e riformattarlo lo distruggerebbe. Se una sua riga eccede la larghezza
    disponibile, e' un difetto del testo e non qualcosa da nascondere tagliando, quindi
    resta e sara' visibilmente troppo lunga.
    """
    righe: list[str] = []
    for blocco in section.body:
        if blocco.startswith(PREFISSO_VERBATIM):
            righe.extend(
                riga[len(PREFISSO_VERBATIM):] for riga in blocco.splitlines()
            )
        else:
            righe.extend(textwrap.wrap(blocco, width=width) or [""])
        righe.append("")
    while righe and not righe[-1]:
        righe.pop()
    return righe


def paginate(righe: Sequence[str], lines_per_page: int = DOC_LINES_PER_PAGE) -> list[list[str]]:
    """Spezza le righe in pagine, senza troncare nulla."""
    if lines_per_page < 1:
        raise ReportError(f"Righe per pagina non valide: {lines_per_page}")
    return [
        list(righe[inizio : inizio + lines_per_page])
        for inizio in range(0, max(len(righe), 1), lines_per_page)
    ]


def _documentation_pages(
    pdf: PdfPages,
    chapters: Sequence[tuple[str, Sequence[DocSection]]],
    numbering: _Numerazione,
) -> int:
    """Aggiunge le pagine di testo tecnico e restituisce quante ne ha scritte.

    L'ordine segue i capitoli, non l'ordine di arrivo delle sezioni: e' lo stesso ordine
    su cui e' costruito l'indice, quindi i numeri di pagina restano veri.
    """
    scritte = 0
    for _, sezioni in chapters:
        for sezione in sezioni:
            pagine = paginate(wrap_section(sezione))
            for numero, pagina in enumerate(pagine, start=1):
                _text_page(
                    pdf,
                    numbering.page_title(sezione.title, part=numero, total=len(pagine)),
                    pagina,
                )
                scritte += 1
    return scritte


def _summary_lines(forecast: Forecast) -> list[str]:
    """Riepilogo per scadenza in colonne a larghezza fissa, leggibile in monospazio."""
    intestazione = (
        f"{'lead':>4}  {'istante (UTC)':<16}  {'T2m C':>7}  {'sigma C':>8}  "
        f"{'P(pioggia)':>11}  {'mm':>7}  {'P(neve)':>8}"
    )
    righe = [intestazione, "-" * len(intestazione)]
    for riga in summarize(forecast).iter_rows(named=True):
        istante: datetime = riga["valid_time"]
        righe.append(
            f"{riga['lead_slot']:>4}  {istante:%d/%m/%Y %H}  "
            f"{riga['t2m_mean_celsius']:>7.2f}  {riga['t2m_std_celsius']:>8.2f}  "
            f"{riga['precip_probability_mean']:>11.3f}  "
            f"{riga['precip_amount_mm_mean']:>7.3f}  "
            f"{riga['snow_probability_mean']:>8.3f}"
        )
    return righe


def _cover_page(
    pdf: PdfPages,
    forecast: Forecast,
    *,
    fold: int | None,
    n_parameters: int | None,
    latent_heat_note: str,
    title: str,
    architecture: str | None = None,
) -> None:
    n_lead, n_lat, n_lon = check_grid(forecast)
    riquadro = map_frame(forecast.latitudes, forecast.longitudes)
    ovest, est, sud, nord = riquadro.extent

    metadati = [
        f"ultimo istante osservato (inizializzazione): {forecast.init_time:%Y-%m-%d %H} UTC",
        f"scadenze previste: {n_lead}, "
        f"da {forecast.valid_times[0]:%Y-%m-%d %H} a {forecast.valid_times[-1]:%Y-%m-%d %H} UTC",
        f"dominio: {n_lat} x {n_lon} punti, "
        f"da {nord:.2f} N a {sud:.2f} N e da {ovest:.2f} E a {est:.2f} E",
        f"fold: {'non dichiarato' if fold is None else fold}",
        f"architettura: {'non dichiarata' if architecture is None else architecture}",
        f"parametri del modello: "
        f"{'non dichiarati' if n_parameters is None else format(n_parameters, ',')}",
        f"calore latente: {latent_heat_note}",
        "natura della previsione: hindcast verificabile, perche' ERA5 pubblica con "
        "circa sei giorni di ritardo",
    ]

    figura = _new_page(title)
    figura.text(0.06, 0.88, "\n".join(metadati), fontsize=9, va="top", family="monospace")
    figura.text(
        0.06,
        0.60,
        "\n".join(_summary_lines(forecast)),
        fontsize=8,
        va="top",
        family="monospace",
    )
    figura.text(
        0.06,
        0.05,
        "Le medie sono sul dominio intero: mescolano Atlantico e Alpi, quindi servono a "
        "confrontare le scadenze fra loro, non a descrivere un luogo.",
        fontsize=7,
        style="italic",
    )
    pdf.savefig(figura)


def _domain_mean(field: np.ndarray) -> np.ndarray:
    return np.asarray(field, dtype=np.float64).mean(axis=(1, 2))


def _trends_page(pdf: PdfPages, forecast: Forecast, *, title: str) -> None:
    scadenze = np.arange(len(forecast.valid_times))
    etichette = [f"{istante:%d/%m %H}" for istante in forecast.valid_times]
    temperatura = _domain_mean(forecast.t2m_mean)
    incertezza = _domain_mean(forecast.t2m_std)

    figura = _new_page(title)
    superiore, centrale, inferiore = figura.subplots(3, 1, sharex=True)

    superiore.plot(scadenze, temperatura, marker="o", color="tab:red")
    superiore.fill_between(
        scadenze,
        temperatura - incertezza,
        temperatura + incertezza,
        color="tab:red",
        alpha=0.2,
        label="+/- 1 deviazione standard prevista",
    )
    superiore.set_ylabel("T2m media (gradi Celsius)", fontsize=8)
    superiore.legend(fontsize=7)

    centrale.plot(
        scadenze, _domain_mean(forecast.precip_probability), marker="o", color="tab:blue"
    )
    centrale.set_ylabel("P(pioggia) media", fontsize=8)
    quantita = centrale.twinx()
    quantita.plot(
        scadenze,
        _domain_mean(forecast.precip_amount),
        marker="s",
        linestyle="--",
        color="tab:cyan",
    )
    quantita.set_ylabel("mm attesi (media)", fontsize=8)
    quantita.tick_params(labelsize=7)

    inferiore.plot(
        scadenze, _domain_mean(forecast.snow_probability), marker="o", color="tab:purple"
    )
    inferiore.set_ylabel("P(neve) media", fontsize=8)
    inferiore.set_xticks(scadenze)
    inferiore.set_xticklabels(etichette, fontsize=7)
    inferiore.set_xlabel("istante previsto (UTC)", fontsize=8)

    for asse in (superiore, centrale, inferiore):
        asse.grid(alpha=0.3)
        asse.tick_params(labelsize=7)

    figura.text(
        0.02,
        0.015,
        "L'incertezza e' quella dichiarata dalla testa gaussiana, mediata sul dominio: "
        "cresce con la scadenza se il modello e' calibrato.",
        fontsize=7,
        style="italic",
    )
    pdf.savefig(figura)


def _local_page(
    pdf: PdfPages,
    forecast: Forecast,
    *,
    row: int,
    column: int,
    place: str,
    title: str,
) -> None:
    serie = local_series(forecast, row=row, column=column)
    latitudine = float(np.asarray(forecast.latitudes)[row])
    longitudine = float(np.asarray(forecast.longitudes)[column])
    scadenze = serie.get_column("lead_slot").to_numpy()
    etichette = [f"{istante:%d/%m %H}" for istante in serie.get_column("valid_time")]
    temperatura = serie.get_column("t2m_mean_celsius").to_numpy()
    incertezza = serie.get_column("t2m_std_celsius").to_numpy()
    scarto = elevation_bias_kelvin()

    figura = _new_page(
        f"{title} - {place}, cella ({row}, {column}) a "
        f"{latitudine:.2f} N / {longitudine:.2f} E"
    )
    superiore, centrale, inferiore = figura.subplots(3, 1, sharex=True)

    superiore.plot(scadenze, temperatura, marker="o", color="tab:red", label="T2m prevista")
    superiore.fill_between(
        scadenze,
        temperatura - incertezza,
        temperatura + incertezza,
        color="tab:red",
        alpha=0.2,
    )
    superiore.plot(
        scadenze,
        temperatura + scarto,
        marker="^",
        linestyle=":",
        color="tab:orange",
        label=f"corretta di +{scarto:.1f} K per il dislivello",
    )
    superiore.axhline(0.0, color="grey", linewidth=0.8)
    superiore.set_ylabel("gradi Celsius", fontsize=8)
    superiore.legend(fontsize=7)

    centrale.bar(
        scadenze,
        serie.get_column("precip_amount_mm").to_numpy(),
        color="tab:cyan",
        width=0.6,
    )
    centrale.set_ylabel("mm attesi", fontsize=8)
    probabilita = centrale.twinx()
    probabilita.plot(
        scadenze,
        serie.get_column("precip_probability").to_numpy(),
        marker="o",
        color="tab:blue",
    )
    probabilita.set_ylabel("P(pioggia)", fontsize=8)
    probabilita.set_ylim(0.0, 1.0)
    probabilita.tick_params(labelsize=7)

    inferiore.plot(
        scadenze,
        serie.get_column("snow_probability").to_numpy(),
        marker="o",
        color="tab:purple",
    )
    inferiore.set_ylabel("P(neve)", fontsize=8)
    inferiore.set_ylim(0.0, 1.0)
    inferiore.set_xticks(scadenze)
    inferiore.set_xticklabels(etichette, fontsize=7)
    inferiore.set_xlabel("istante previsto (UTC)", fontsize=8)

    for asse in (superiore, centrale, inferiore):
        asse.grid(alpha=0.3)
        asse.tick_params(labelsize=7)

    dislivello = VIGO_MODEL_ELEVATION_M - VIGO_REAL_ELEVATION_M
    figura.subplots_adjust(bottom=0.16)
    figura.text(
        0.02,
        0.015,
        f"La cella di griglia ha quota {VIGO_MODEL_ELEVATION_M:.0f} m, il paese sta a "
        f"circa {VIGO_REAL_ELEVATION_M:.0f} m: {dislivello:.0f} m di scarto, perche' a "
        f"0.25 gradi la cella media tutto il Cadore, creste comprese.\n"
        f"Con il gradiente standard di "
        f"{STANDARD_LAPSE_RATE_K_PER_M * 1000:.1f} K/km ne risulta un errore "
        f"sistematico di circa {scarto:.1f} K: la previsione e' piu' fredda del paese. "
        f"La curva punteggiata mostra la temperatura corretta di quel solo scarto; "
        f"resta un errore di rappresentazione del terreno, non una correzione validata.",
        fontsize=7,
        style="italic",
    )
    pdf.savefig(figura)


# --------------------------------------------------------------------------- #
# Documento
# --------------------------------------------------------------------------- #


def write_report(
    forecast: Forecast,
    destination: str | Path,
    *,
    fold: int | None = None,
    n_parameters: int | None = None,
    dewpoint_celsius: np.ndarray | None = None,
    pressure_pa: np.ndarray | None = None,
    focus_row: int = VIGO_ROW,
    focus_column: int = VIGO_COLUMN,
    focus_place: str = VIGO_NAME,
    architecture: str | None = None,
    metrics: pl.DataFrame | None = None,
    documentation: bool = True,
    model: ModelContext | None = None,
    showcase_lead: int = SHOWCASE_LEAD,
) -> Path:
    """Scrive il report PDF della previsione e restituisce il percorso prodotto.

    `dewpoint_celsius` e `pressure_pa` sono facoltativi e servono solo alla pagina del
    calore latente: se mancano si usa l'ipotesi di aria satura, dichiarata nel documento.

    Con `documentation` il file contiene anche com'e' fatto il modello, com'e' fatta la
    pipeline, come si riaddestra e come si leggono i risultati. Sta nello stesso PDF di
    proposito: un documento tecnico separato invecchia da solo, e chi riceve la previsione
    deve poter capire da cosa e' stata prodotta senza cercare altro. `metrics` porta i
    numeri veri dell'ultima valutazione del fold; senza, la pagina corrispondente dichiara
    di non averli invece di mostrare quelli di un'altra corsa.

    `model` aggiunge i capitoli su ingresso, architettura e uscita: sono pagine ricavate
    dai layout, dai dati e dalla rete veri, quindi senza contesto non vengono inventate ma
    semplicemente non esistono. Le figure che al suo interno non sono producibili
    dichiarano il dato mancante, una pagina per figura.
    """
    check_grid(forecast)
    percorso = Path(destination).expanduser()
    percorso.parent.mkdir(parents=True, exist_ok=True)
    n_lead = len(forecast.valid_times)
    scadenza = min(max(0, showcase_lead), n_lead - 1)

    latente, ipotesi_latente = latent_heat_fields(
        forecast, dewpoint_celsius=dewpoint_celsius, pressure_pa=pressure_pa
    )

    capitoli_grafici: list[tuple[str, list[str]]] = [
        ("Sintesi della previsione", [TITOLO_RIEPILOGO])
    ]
    if model is not None:
        capitoli_grafici.append(
            (
                "Che cosa entra nel modello",
                [TITOLO_INGRESSO_CANALI, TITOLO_INGRESSO_COMPOSIZIONE, TITOLO_INGRESSO_TEMPO],
            )
        )
        capitoli_grafici.append(("Architettura della rete", [TITOLO_ARCHITETTURA]))
        capitoli_grafici.append(
            (
                "Che cosa esce dal modello",
                [
                    TITOLO_USCITA_CANALI,
                    TITOLO_USCITA_INCERTEZZA,
                    TITOLO_USCITA_PIOGGIA,
                    TITOLO_USCITA_OSSERVATO,
                ],
            )
        )
    capitoli_grafici.append(
        (
            "Campi previsti sul dominio",
            [
                TITOLO_MAPPA_T2M,
                TITOLO_MAPPA_PROBABILITA,
                TITOLO_MAPPA_PIOGGIA,
                TITOLO_MAPPA_NEVE,
                TITOLO_MAPPA_LATENTE,
            ],
        )
    )
    capitoli_grafici.append(("Andamenti e focus locale", [TITOLO_ANDAMENTI, TITOLO_FOCUS]))

    sezioni_testo = (
        (*SEZIONI_TECNICHE, measured_section(metrics), precipitation_section(metrics))
        if documentation
        else ()
    )
    capitoli_testo = text_chapters(sezioni_testo)
    piano = document_plan(capitoli_grafici, capitoli_testo)
    numerazione = _Numerazione(piano)
    voci = index_entries(piano, first_page=index_page_count(piano) + 1)

    with PdfPages(percorso) as pdf:
        _index_pages(pdf, voci)
        _cover_page(
            pdf,
            forecast,
            fold=fold,
            n_parameters=n_parameters,
            latent_heat_note=ipotesi_latente,
            title=numerazione.page_title(TITOLO_RIEPILOGO),
            architecture=architecture,
        )
        if model is not None:
            _input_channels_page(
                pdf, forecast, model,
                title=numerazione.page_title(TITOLO_INGRESSO_CANALI),
            )
            _input_composition_page(
                pdf, model, title=numerazione.page_title(TITOLO_INGRESSO_COMPOSIZIONE)
            )
            _temporal_structure_page(
                pdf, forecast, model,
                title=numerazione.page_title(TITOLO_INGRESSO_TEMPO),
            )
            _architecture_page(
                pdf, forecast, model, title=numerazione.page_title(TITOLO_ARCHITETTURA)
            )
            _output_channels_page(
                pdf, model, title=numerazione.page_title(TITOLO_USCITA_CANALI)
            )
            _uncertainty_page(
                pdf, forecast,
                title=numerazione.page_title(TITOLO_USCITA_INCERTEZZA), lead=scadenza,
            )
            _precipitation_pair_page(
                pdf, forecast,
                title=numerazione.page_title(TITOLO_USCITA_PIOGGIA), lead=scadenza,
            )
            _observed_page(
                pdf, forecast, model,
                title=numerazione.page_title(TITOLO_USCITA_OSSERVATO), lead=scadenza,
            )
        _map_page(
            pdf,
            forecast,
            forecast.t2m_mean,
            title=numerazione.page_title(TITOLO_MAPPA_T2M),
            colourbar_label="gradi Celsius",
            colourmap="RdBu_r",
            limits=colour_scale(forecast.t2m_mean),
            caption="Scala condivisa fra i pannelli: le differenze visibili sono "
            "differenze di temperatura, non di normalizzazione.",
        )
        _map_page(
            pdf,
            forecast,
            forecast.precip_probability,
            title=numerazione.page_title(TITOLO_MAPPA_PROBABILITA),
            colourbar_label="probabilita'",
            colourmap="Blues",
            limits=(0.0, 1.0),
        )
        _map_page(
            pdf,
            forecast,
            forecast.precip_amount,
            title=numerazione.page_title(TITOLO_MAPPA_PIOGGIA),
            colourbar_label="millimetri per slot",
            colourmap="YlGnBu",
            limits=(0.0, max(colour_scale(forecast.precip_amount, quantile=0.001)[1], 1e-3)),
            caption="Valore atteso: quantita' condizionata pesata dalla probabilita' "
            "che precipiti davvero.",
        )
        _map_page(
            pdf,
            forecast,
            forecast.snow_probability,
            title=numerazione.page_title(TITOLO_MAPPA_NEVE),
            colourbar_label="probabilita'",
            colourmap="BuPu",
            limits=(0.0, 1.0),
            caption="P(neve) = P(precipitazione) x quota nevosa: non puo' superare la "
            "probabilita' di precipitazione.",
        )
        _map_page(
            pdf,
            forecast,
            latente / 1000.0,
            title=numerazione.page_title(TITOLO_MAPPA_LATENTE),
            colourbar_label="kJ per kg d'aria",
            colourmap="magma",
            limits=colour_scale(latente / 1000.0),
            caption=f"Ipotesi sull'umidita': {ipotesi_latente}.",
        )
        _trends_page(pdf, forecast, title=numerazione.page_title(TITOLO_ANDAMENTI))
        _local_page(
            pdf, forecast, row=focus_row, column=focus_column, place=focus_place,
            title=numerazione.page_title(TITOLO_FOCUS),
        )
        if capitoli_testo:
            _documentation_pages(pdf, capitoli_testo, numerazione)

    return percorso


def report_path(directory: str | Path, forecast: Forecast) -> Path:
    """Percorso convenzionale del report, con l'istante di inizializzazione nel nome."""
    return Path(directory) / f"forecast_report_{forecast.init_time:%Y%m%d_%H}.pdf"


def domain_mean_series(forecast: Forecast, fields: Sequence[str]) -> pl.DataFrame:
    """Medie sul dominio per scadenza, le stesse mostrate nella pagina degli andamenti."""
    disponibili = {
        "t2m_mean": forecast.t2m_mean,
        "t2m_std": forecast.t2m_std,
        "precip_probability": forecast.precip_probability,
        "precip_amount": forecast.precip_amount,
        "snow_probability": forecast.snow_probability,
    }
    colonne: dict[str, object] = {
        "lead_slot": np.arange(len(forecast.valid_times), dtype=np.int16)
    }
    for nome in fields:
        if nome not in disponibili:
            raise ReportError(
                f"Campo sconosciuto: {nome!r}. Disponibili: {sorted(disponibili)}"
            )
        colonne[nome] = _domain_mean(disponibili[nome])
    return pl.DataFrame(colonne)


__all__ = [
    "CAPITOLI_TESTO",
    "CAPITOLO_TESTO_RESIDUO",
    "DOC_LINES_PER_PAGE",
    "DOC_LINE_WIDTH",
    "PAGE_SIZE_INCHES",
    "SHOWCASE_LEAD",
    "STANDARD_LAPSE_RATE_K_PER_M",
    "VIGO_COLUMN",
    "VIGO_MODEL_ELEVATION_M",
    "VIGO_NAME",
    "VIGO_REAL_ELEVATION_M",
    "VIGO_ROW",
    "IndexEntry",
    "MapFrame",
    "ModelContext",
    "PlannedChapter",
    "PlannedSection",
    "ReportError",
    "architecture_blocks",
    "check_grid",
    "colour_scale",
    "document_plan",
    "domain_mean_series",
    "elevation_bias_kelvin",
    "index_entries",
    "index_lines",
    "index_page_count",
    "input_composition",
    "latent_heat_fields",
    "local_series",
    "map_frame",
    "output_composition",
    "paginate",
    "report_path",
    "section_page_count",
    "text_chapters",
    "wrap_section",
    "write_report",
]
