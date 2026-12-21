"""Contenuto delle diapositive: un'affermazione per titolo, la prova visiva sotto, poche parole.

Struttura: assertion-evidence (M. Alley, assertion-evidence.com: titolo-frase con il messaggio,
prova visiva al posto degli elenchi) e alternanza fra "com'e'" e "come potrebbe essere"
(N. Duarte, TEDxEast 2011). Ogni diapositiva ha sezione, titolo e prova (GIF, grafico, numeri).
Coordinate in cm su 28 x 15,75 dall'alto a sinistra. Gli oggetti con nome "!!..." passano da una
diapositiva alla successiva con la transizione Morph (stesso nome = stesso oggetto); quelli
"cascata NN" entrano uno dopo l'altro. Il testo completo da dire sta in `note_relatore.py`.
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

from grafica import CARTELLA_MEDIA

LARGHEZZA_CM, ALTEZZA_CM = 28.0, 15.75
MARGINE = 1.4
LARGHEZZA_UTILE = LARGHEZZA_CM - 2 * MARGINE
PIEDE = "Deep Weather Forecasting  \u00b7  WindowGist"


@dataclass(frozen=True)
class Elemento:
    """Un oggetto: `riquadro` = (x, y, larghezza, altezza) in cm; `stile` riga per riga, con |."""

    tipo: str
    riquadro: tuple[float, float, float, float]
    contenuto: str = ""
    stile: str = "corpo"
    alternativo: str = ""
    nome: str = ""


@dataclass(frozen=True)
class Diapositiva:
    nome: str
    elementi: list[Elemento] = field(default_factory=list)
    note_brevi: str = ""
    sezione: str = ""
    titolo: str = ""
    riquadro_sezione: tuple[float, float, float, float] = (MARGINE, 0.85, LARGHEZZA_UTILE, 0.5)
    riquadro_titolo: tuple[float, float, float, float] = (MARGINE, 1.42, LARGHEZZA_UTILE, 2.3)
    piede_sinistro: bool = True
    transizione: str = "morph"
    durata: float = 1.0


def immagine(riquadro, file: str, alternativo: str, nome: str = "") -> Elemento:
    return Elemento("immagine", riquadro, file, alternativo=alternativo, nome=nome)


def testo(riquadro, contenuto: str, stile: str = "corpo", nome: str = "") -> Elemento:
    return Elemento("testo", riquadro, contenuto, stile, nome=nome)


def scheda(
    riquadro,
    contenuto: str,
    stile: str = "scheda_titolo|scheda_testo",
    *,
    accento: bool = False,
    nome: str = "",
) -> Elemento:
    return Elemento(
        "scheda_accento" if accento else "scheda", riquadro, contenuto, stile, nome=nome
    )


def cifra(
    riquadro, valore: str, didascalia: str, stile: str = "numero", nome: str = ""
) -> Elemento:
    return testo(riquadro, f"{valore}\n{didascalia}", f"{stile}|didascalia", nome)


def cascata(numero: int) -> str:
    return f"cascata {numero:02d}"


def percento(valore: float) -> str:
    return f"{valore:+.0f}%".replace("-", "\u2212")


def intervallo(estremi: list[float]) -> str:
    basso, alto = (f"{valore:+.0f}".replace("-", "\u2212") for valore in estremi)
    return f"[{basso}, {alto}]"


def data_breve(iso: str) -> str:
    giorno = date.fromisoformat(iso)
    return f"{giorno.day} {giorno:%b}"


def stile_di(valore: float) -> str:
    """Negativo = errore di WindowGist minore di IFS: colore di WindowGist; positivo: colore di IFS."""
    return "numero" if valore < 0 else "numero_lago"


def estremi_giorno(misura: dict, giorno: int = 0, suffisso: str = "") -> list[float]:
    estremi = misura["H_contro_IFS_ic" + suffisso]
    return [estremi[0][giorno], estremi[1][giorno]]


# Chiavi di confronto_ifs.json con gli intervalli a blocchi di 10 giorni (D44).
SUFFISSO_LUNGHI = "_blocchi_10_giorni"


def piu_largo(misura: dict, giorno: int | None = None) -> list[float]:
    """Estremi con cui si giudica una variazione contro IFS (D44): i piu' larghi fra gli intervalli
    a blocchi di 5 e di 10 giorni, che escludono lo zero solo se lo escludono entrambi; senza
    `giorno`, i giorni 1-5 insieme."""
    if giorno is None:
        intervalli = (misura["complessiva_ic"], misura["complessiva_ic" + SUFFISSO_LUNGHI])
    else:
        intervalli = (
            estremi_giorno(misura, giorno),
            estremi_giorno(misura, giorno, SUFFISSO_LUNGHI),
        )
    return [min(basso for basso, _ in intervalli), max(alto for _, alto in intervalli)]


def intervalli_1_5(misura: dict) -> str:
    """L'intervallo dei giorni 1-5 a blocchi di 5 giorni e, accanto, quello a blocchi di 10 (D44)."""
    corto = intervallo(misura["complessiva_ic"])
    lungo = intervallo(misura["complessiva_ic" + SUFFISSO_LUNGHI])
    if lungo == corto:
        return f"{corto}, also with 10-day blocks"
    return f"{corto}, with 10-day blocks {lungo}"


def giudizio(valore: float, estremi: list[float], pari: str = "") -> str:
    """A parole, dall'intervallo al 95% della variazione contro IFS (negativa = WindowGist meglio)."""
    if estremi[1] < 0:
        return "WindowGist better"
    if estremi[0] > 0:
        return "IFS better"
    return pari or ("IFS" if valore > 0 else "WindowGist") + " ahead, not significant"


def stile_ic(valore: float, estremi: list[float]) -> str:
    """Colore di chi vince se l'intervallo esclude lo zero, altrimenti neutro."""
    return stile_di(valore) if estremi[0] > 0 or estremi[1] < 0 else "numero_tenue"


CONFRONTO = json.loads((CARTELLA_MEDIA / "confronto_ifs.json").read_text(encoding="utf-8"))
_AMPIO_T, _AMPIO_P = CONFRONTO["ampio"]["t2m_mae"], CONFRONTO["ampio"]["pioggia_brier"]
_PERIODO = (
    f"{data_breve(CONFRONTO['periodo'][0])} \u2013 {data_breve(CONFRONTO['periodo'][1])} 2026"
)
# Diapositive del metodo e di INCA: variazioni e intervalli dai JSON di `grafici_decisioni.py`.
DECISIONI = json.loads((CARTELLA_MEDIA / "decisioni.json").read_text(encoding="utf-8"))
ERRORE_1KM = json.loads(
    (CARTELLA_MEDIA / "innesto_errore_per_giorno.json").read_text(encoding="utf-8")
)


def nomi_delle_decisioni(chiave: str, valore) -> str:
    """Nomi delle decisioni con `chiave` uguale a `valore`, in frase (iniziale minuscola salvo sigle
    e cifre: IFS, 28-km)."""
    return ", ".join(
        voce["decisione"][:1].lower() + voce["decisione"][1:]
        if voce["decisione"][1:2].islower()
        else voce["decisione"]
        for voce in DECISIONI["decisioni"]
        if voce[chiave] == valore
    )


def giorni_a_parole(giorni: list[int]) -> str:
    """[1, 2] -> "days 1-2" (con il trattino lungo), [3] -> "day 3"."""
    if len(giorni) == 1:
        return f"day {giorni[0]}"
    if giorni == list(range(giorni[0], giorni[-1] + 1)):
        return f"days {giorni[0]}\u2013{giorni[-1]}"
    return "days " + ", ".join(str(giorno) for giorno in giorni)


_GIORNI_1KM = {
    esito: [
        giorno
        for giorno, esclude in zip(ERRORE_1KM["giorni"], ERRORE_1KM["esclude_zero"], strict=True)
        if esclude == esito
    ]
    for esito in (True, False)
}

# Figure dei dati e schema della rete: disegnate a 25,2 cm di larghezza (testi >= 11 pt a questa
# misura), quindi si posano a tutta larghezza utile senza riduzioni.
ALTEZZA_GRIGLIE, ALTEZZA_FONTI = 9.59, 10.39
ALTEZZA_FINESTRA, ALTEZZA_CANALI, ALTEZZA_SCHEMA = 8.40, 8.19, 13.0

DIAPOSITIVE = [
    Diapositiva(
        "Cover",
        [
            immagine(
                (0.0, 0.0, LARGHEZZA_CM, ALTEZZA_CM),
                "01_titolo_nuvole.gif",
                "Real Meteosat cloud mask moving over Europe, 3 to 12 March 2026",
                nome="!!mappa",
            ),
            Elemento("velo", (0.0, 0.0, 19.0, ALTEZZA_CM)),
            testo(
                (1.6, 3.4, 17.0, 0.55),
                "INDEPENDENT RESEARCH  \u00b7  DECEMBER 2026",
                "sezione",
                "!!sezione",
            ),
            testo((1.6, 4.05, 18.0, 3.8), "Deep Weather\nForecasting", "copertina", "!!titolo"),
            testo((1.6, 7.75, 18.0, 1.9), "WindowGist", "copertina_accento"),
            testo(
                (1.6, 10.0, 15.0, 2.2),
                "A regional deep-learning forecast\nfor snow in the Dolomites",
                "sottotitolo",
            ),
            testo((1.6, 12.55, 15.0, 0.6), "Gabriele Laguna", "autore"),
            testo(
                (1.6, 14.8, 22.0, 0.55),
                "Background: real Meteosat cloud mask over Europe, 3 \u2013 12 March 2026.",
                "nota",
            ),
        ],
        "Welcome. This is WindowGist, a neural network that forecasts the weather five days ahead, built to do one "
        "thing well: snow in the Dolomites. The clouds behind me are real satellite data from ten days of last March.",
        transizione="dissolvenza",
        durata=0.8,
    ),
    Diapositiva(
        "Idea",
        [
            testo((1.4, 4.0, 8.1, 0.5), "LEARN", "etichetta_lago"),
            testo((9.95, 4.0, 8.1, 0.5), "FORECAST", "etichetta_pino"),
            testo((18.5, 4.0, 8.1, 0.5), "RUN", "etichetta_accento"),
            cifra(
                (1.4, 4.6, 8.1, 3.1),
                "24 years",
                "of ERA5 reanalysis, 35,120 training windows from January 2002 to January 2026",
                "numero_lago",
                cascata(1),
            ),
            cifra(
                (9.95, 4.6, 8.1, 3.1),
                "live only",
                "data that exist at forecast time: analyses, satellites, 1,501 stations and INCA at 1\u00a0km",
                "numero",
                cascata(2),
            ),
            cifra(
                (18.5, 4.6, 8.1, 3.1),
                "1 laptop",
                "training and daily forecasts on its built-in GPU: no data centre, no cloud",
                "numero",
                cascata(3),
            ),
            scheda(
                (1.4, 8.6, 12.3, 3.0),
                "Five days, every six hours\ntemperature, rain, snow, cloud and wind for 20 lead times, each with its uncertainty",
                nome=cascata(4),
            ),
            scheda(
                (14.3, 8.6, 12.3, 3.0),
                "Snow first\nthe chance of at least 1, 10 and 20\u00a0mm of fresh snow in 24\u00a0h, and 1-km outputs over the Dolomites",
                accento=True,
                nome=cascata(5),
            ),
            testo(
                (1.4, 12.1, 25.2, 1.0),
                "Forecasts of other models are never an input: ECMWF's IFS is the rival to beat, not a source to copy.",
                "corpo",
                cascata(6),
            ),
        ],
        "The network learns from 24 years of ERA5, the best reconstruction of past weather. Every morning it may "
        "use only data available at forecast time, and everything runs on one ordinary laptop.",
        sezione="01  \u00b7  THE IDEA",
        titolo="WindowGist learns the weather from 24 years of history, then forecasts from live data only",
    ),
    Diapositiva(
        "Data",
        [
            immagine(
                (1.4, 4.0, 17.6, 9.9),
                "04_dati_strati.gif",
                "Eight real data layers of 12 March 2026 stacked over the Alps, the live ones labelled with their measured delays: the six grid layers merge into one 28-km grid input of 760 channels, ERA5 in training and the ECMWF analysis in its place in daily use; the 1,501 stations and INCA stay separate inputs",
            ),
            testo((19.6, 4.0, 7.0, 0.5), "DELIBERATELY LEFT OUT", "etichetta_accento"),
            scheda(
                (19.6, 4.65, 7.0, 2.45),
                "ERA5 in real time\narrives 5 days late: for learning and judging only",
                nome=cascata(1),
            ),
            scheda(
                (19.6, 7.3, 7.0, 2.45),
                "Other models' forecasts\nthe rival, never an input",
                nome=cascata(2),
            ),
            scheda(
                (19.6, 9.95, 7.0, 2.45),
                "Meteotrentino snow fields\nkept apart as the referee for snow",
                nome=cascata(3),
            ),
        ],
        "Eight kinds of public data on the same real day: the live ones arrive 15 minutes to a day late, the terrain "
        "is fixed and ERA5, five days late, only trains the network; the finest is INCA at 1 km. Three sources were "
        "left out on purpose: one is too late, one would make the network a copy, one is the referee.",
        sezione="02  \u00b7  THE DATA",
        titolo="Eight public data layers enter WindowGist as one 28-km grid, 1,501 station points and INCA at 1\u00a0km",
    ),
    Diapositiva(
        "Grids",
        [
            immagine(
                (MARGINE, 4.0, LARGHEZZA_UTILE, ALTEZZA_GRIGLIE),
                "05_dati_griglie.png",
                "Three real maps of 12 March 2026 at 00 UTC: the global 2-degree grid with the wind at 250 hPa and the box of the regional domain; the regional 0.25-degree domain with its relief, the 1,501 stations coloured by network and the box of INCA; INCA's 1-km temperature over the Dolomites",
            ),
            testo(
                (MARGINE, 13.85, LARGHEZZA_UTILE, 0.9),
                "Tokens of 4 \u00d7 4 cells: 23 \u00d7 45 global, 66 \u00d7 101 regional, 43 \u00d7 51 for INCA \u00b7 "
                "stations: DWD, GeoSphere, MeteoSwiss, ARPAV, Bolzano",
                "nota",
            ),
        ],
        "Three grids, read together. The global one at 2 degrees brings the jet stream from beyond the western "
        "edge; the regional one at 0.25 degrees is where the forecast is written; INCA at 1 km gives the Dolomites "
        "their valleys. The stations enter as points.",
        sezione="02  \u00b7  THE DATA",
        titolo="Three grids at three scales: 2\u00b0 for the jet stream, 0.25\u00b0 for the forecast, 1\u00a0km for the Dolomites",
    ),
    Diapositiva(
        "Sources",
        [
            immagine(
                (MARGINE, 4.0, LARGHEZZA_UTILE, ALTEZZA_FONTI),
                "05_dati_fonti.png",
                "Timeline 2002 to 2026 of the periods covered by each source in the project's stores, with the measured live delay of each and the split of the training fold into training, validation and test",
            ),
        ],
        "Each bar runs from the first to the last moment with data. Most sources cover the whole period; ECMWF's "
        "live analyses only the last year, which is why the network learns from ERA5 and is judged with the real "
        "analyses. On the right, how late each source arrives every morning.",
        sezione="02  \u00b7  THE DATA",
        titolo="Up to 24 years of history to learn from; live, the same sources arrive 15 minutes to a day late",
    ),
    Diapositiva(
        "Window",
        [
            immagine(
                (MARGINE, 4.0, LARGHEZZA_UTILE, ALTEZZA_FINESTRA),
                "05_dati_finestra.png",
                "One forecast window: 21 six-hourly input steps per source, with the last two IMERG steps missing and the satellite snow at least two days old, then 20 output lead times from +6 to +120 h",
            ),
            scheda(
                (MARGINE, 12.7, LARGHEZZA_UTILE, 1.95),
                "Training sees the gaps of daily use\nIMERG steps and fresh snow maps are hidden at random, so the network never relies on data that would be late",
                nome=cascata(1),
            ),
        ],
        "Each forecast reads five days and a quarter of the past, 21 steps, and writes five days, 20 steps. At "
        "forecast time some sources are not out yet: the last two IMERG steps are missing and the snow map is the "
        "last clear one, at least two days old. Training hides the same data at random.",
        sezione="02  \u00b7  THE DATA",
        titolo="Each forecast reads 21 six-hourly steps and writes 20; the late sources are masked as in daily use",
    ),
    Diapositiva(
        "Channels",
        [
            immagine(
                (MARGINE, 4.0, LARGHEZZA_UTILE, ALTEZZA_CANALI),
                "05_dati_canali.png",
                "Stacked bars of the input channels by group: 760 per regional cell, 339 per global cell, 212 per INCA pixel, and the station tokens",
            ),
            testo(
                (MARGINE, 12.55, LARGHEZZA_UTILE, 1.9),
                "Weather fields at 21 times, their changes, the correction of the live analyses towards ERA5, observed rain "
                "and clouds with their availability, the sun's position at every input and output time, and the terrain.",
                "corpo",
                cascata(1),
            ),
        ],
        "Every cell of the regional grid carries 760 numbers: the weather at 21 times, how it changes, a correction "
        "that brings the live analyses towards ERA5, what the satellites saw, the sun and the terrain. The global "
        "grid carries 339, INCA 212, and every station is a token of its own.",
        sezione="02  \u00b7  THE DATA",
        titolo="Per forecast: 760 channels per regional cell, 339 per global cell, 212 per INCA pixel, one token per station",
    ),
    Diapositiva(
        "Data problem",
        [
            testo((1.4, 4.0, 8.1, 0.5), "SCARCE", "etichetta_lago"),
            testo((9.95, 4.0, 8.1, 0.5), "IMPRECISE", "etichetta_pino"),
            testo((18.5, 4.0, 8.1, 0.5), "CONTRADICTORY", "etichetta_accento"),
            cifra(
                (1.4, 4.6, 8.1, 3.1),
                "11 days",
                "with 10\u00a0mm of new snow in the two validation months; the rule asks for 15",
                "numero",
                cascata(1),
            ),
            testo(
                (1.4, 7.9, 8.1, 5.4),
                "No open product observes rain and snow apart at 1\u00a0km, and open 1-km forecasts are kept **one day** at most",
                "corpo",
                cascata(2),
            ),
            cifra(
                (9.95, 4.6, 8.1, 3.1),
                "2.05\u00a0\u00b0C",
                "average error of the reanalysis itself at three Dolomites valley thermometers; repeating "
                "yesterday's reading: 1.71\u00a0\u00b0C",
                "numero",
                cascata(3),
            ),
            testo(
                (9.95, 7.9, 8.1, 5.4),
                "On snowy days the reanalysis gives **12\u00a0mm** of new-snow water where Trentino's snow fields "
                "measured 21",
                "corpo",
                cascata(4),
            ),
            cifra(
                (18.5, 4.6, 8.1, 3.1),
                "1.42\u00d7  \u00b7  0.55\u00d7",
                "rain of the radar and of INCA against the same 56 gauges, in one November week",
                "numero",
                cascata(5),
            ),
            testo(
                (18.5, 7.9, 8.1, 5.4),
                "Over the Alps in winter, live and reanalysis snow depths correlated at only **0.08**",
                "corpo",
                cascata(6),
            ),
            testo(
                (1.4, 13.6, 25.2, 0.9),
                "Measured in this project; places and periods in the speaker notes",
                "nota",
            ),
        ],
        "The main limit of this project is the data. Scarce: only 11 snowy days to judge the design. Imprecise: "
        "even the reanalysis misses valley thermometers by 2 \u00b0C. Contradictory: at the same gauges the radar "
        "reads 1.42 times the rain and INCA 0.55 times.",
        sezione="03  \u00b7  THE DATA PROBLEM",
        titolo="The data are the main limit: scarce, imprecise and contradictory; radar and INCA rain are 2.6\u00d7 apart at the same gauges",
    ),
    Diapositiva(
        "Model",
        [
            immagine(
                (MARGINE, 2.6, LARGHEZZA_UTILE, ALTEZZA_SCHEMA),
                "07_schema_rete.gif",
                "Animated schema of WindowGist with real inputs of 12 March 2026: the global, regional and INCA grids become tokens as 4 by 4 averages; a temporal mixer, the patch embedding, the station cross-attention and four attention blocks, each with an 8 by 8 window and a global step, lead to heads for temperature, rain, snow, cloud, wind and the 1-km outputs, filled for 20 lead times",
            ),
        ],
        "Three grids become tokens, squares of 4 by 4 cells. The same four attention blocks read all of them: "
        "each token looks at its 8 by 8 neighbourhood and at a summary of the whole map. The heads then write "
        "every variable for 20 lead times, and at 1 km over the Dolomites.",
        sezione="04  \u00b7  THE MODEL",
        titolo="One network reads all three grids with the same blocks",
        riquadro_titolo=(MARGINE, 1.42, LARGHEZZA_UTILE, 1.1),
        piede_sinistro=False,
    ),
    Diapositiva(
        "Test",
        [
            immagine(
                (1.4, 4.0, 7.2, 7.95),
                "06_decisioni.png",
                f"Forest plot of {len(DECISIONI['decisioni'])} design decisions, each decided by a paired test with IFS inputs: change of the deciding metric in percent, negative is better, "
                f"with its 95% interval by the stricter method adopted on 5 December; kept: {nomi_delle_decisioni('esito', 'tenuta')}; dropped: {nomi_delle_decisioni('esito', 'scartata')}. "
                f"Open dots, whose interval now crosses zero: {nomi_delle_decisioni('esclude_zero', False)}; those decisions were taken before, with the earlier interval",
            ),
            scheda(
                (9.4, 4.0, 17.2, 2.4),
                "1 \u00b7 Rule first, run second\nsince 2 November, the decision rule is written before each run",
                nome=cascata(1),
            ),
            scheda(
                (9.4, 6.6, 17.2, 2.4),
                "2 \u00b7 Paired block intervals\nsame forecasts for both versions; 95% jackknife-t since 5 December, 5-day blocks to decide, 10-day for the live test",
                nome=cascata(2),
            ),
            scheda(
                (9.4, 9.2, 17.2, 2.4),
                "3 \u00b7 Measure the noise\na replica with another seed moves the validation loss by about "
                f"{DECISIONI['rumore_fra_semi']['valore_pct']}%: smaller differences decide nothing",
                nome=cascata(3),
            ),
            testo(
                (1.4, 12.3, 25.2, 1.5),
                "Training data end 7.5 days before the first validation forecast; the test months are opened only once, at the end.",
                "corpo",
                cascata(4),
            ),
        ],
        "Every change trained on the past and was judged on paired validation forecasts from months it never saw, "
        "7.5 days after the last training data; since 2 November the rule is written before each run. Open dots: "
        "intervals that cross zero with the stricter method adopted on 5 December; those decisions stand as taken.",
        sezione="05  \u00b7  THE TEST",
        titolo="Each change had to win a paired test on months the model never saw, under a rule written before the run",
    ),
    Diapositiva(
        "Training",
        [
            cifra(
                (1.4, 4.0, 8.1, 3.1),
                "8 of 200",
                "epochs at most; training stops after 30 epochs without improvement",
                "numero_lago",
                cascata(1),
            ),
            cifra(
                (9.95, 4.0, 8.1, 3.1),
                "3.54",
                "best validation loss so far, at epoch 7: an interim number, not a verdict",
                "numero_tenue",
                cascata(2),
            ),
            cifra(
                (18.5, 4.0, 8.1, 3.1),
                "\u224813.9 M",
                "weights, three grids in the same blocks",
                "numero",
                cascata(3),
            ),
            testo((1.4, 7.75, 25.2, 0.5), "WHAT CHANGED SINCE NOVEMBER", "etichetta_accento"),
            scheda(
                (1.4, 8.35, 8.1, 3.6),
                "Raw live analyses\nECMWF's analyses enter as they are, with the correction towards ERA5 beside them",
                nome=cascata(4),
            ),
            scheda(
                (9.95, 8.35, 8.1, 3.6),
                "A global grid\n2\u00b0 around the whole planet, for the weather coming from beyond 40\u00b0\u00a0W",
                nome=cascata(5),
            ),
            scheda(
                (18.5, 8.35, 8.1, 3.6),
                "INCA inside\nthe 1-km grid shares the attention blocks with the other two",
                nome=cascata(6),
            ),
            testo(
                (1.4, 12.45, 25.2, 1.0),
                "Status on 21 December 2026 \u00b7 training on the laptop's built-in GPU since 19 December \u00b7 judged only when training ends",
                "nota",
            ),
        ],
        "The new recipe has been training on the laptop since 19 December. It is at epoch 8 of at most 200; the "
        "numbers so far are interim and will be judged only at the end.",
        sezione="06  \u00b7  THE TRAINING",
        titolo="The new recipe is training now, on the laptop; it will be judged only when training ends",
    ),
    Diapositiva(
        "Results",
        [
            scheda(
                (1.4, 4.0, 8.1, 2.95),
                "\u221242%\ntemperature error vs persistence, whole domain, days 1\u20135",
                "numero|scheda_testo",
                nome=cascata(1),
            ),
            scheda(
                (9.95, 4.0, 8.1, 2.95),
                "\u221218%\nrain occurrence (Brier) against climatology, whole domain, days 1\u20135",
                "numero|scheda_testo",
                nome=cascata(2),
            ),
            scheda(
                (18.5, 4.0, 8.1, 2.95),
                "0.38\nfresh-snow skill against climatology, 37 Meteotrentino snow fields, day 1",
                "numero|scheda_testo",
                nome=cascata(3),
            ),
            immagine(
                (1.4, 7.1, 12.5, 6.6),
                "09_r_temperatura.png",
                "Temperature error by lead day on the two held-out years",
            ),
            immagine(
                (14.1, 7.1, 12.5, 6.6),
                "09_r_neve.png",
                "Snow Brier skill score by lead day on the two held-out years",
            ),
            testo(
                (1.4, 13.85, 25.2, 1.05),
                "November model. Inputs and truth: ERA5. Skill: 1 = perfect, 0 = no better than climatology. 726 forecasts, 1 Oct 2023 \u2013 30 Sep 2025, "
                "by a copy trained only up to February 2023, opened once on 23/11/2026. Snow fields: winters 2023/24 and 2024/25; dashed: ERA5 yes/no; "
                "bands: 95% block bootstrap.",
                "nota",
            ),
        ],
        "The November model, on two years that the copy scored here never saw: it was trained only up to February "
        "2023; inputs and truth are ERA5. Temperature errors drop by 42% against persistence and 46% against "
        "climatology, rain occurrence by 18% against climatology; at 37 Meteotrentino snow fields the day-1 skill "
        "for fresh snow is 0.38.",
        sezione="07  \u00b7  THE RESULTS SO FAR",
        titolo="The November model, judged against ERA5 on two unseen years, cut the temperature error by 42% vs persistence",
    ),
    Diapositiva(
        "Professionals",
        [
            immagine(
                (1.4, 4.0, 14.6, 10.0),
                "10_confronto_ampio.png",
                "WindowGist against ECMWF IFS at the stations of the Eastern Alps",
            ),
            cifra(
                (17.0, 4.0, 9.6, 2.75),
                f"{percento(_AMPIO_T['H_contro_IFS_pct'][0])}  \u00b7  {percento(_AMPIO_P['H_contro_IFS_pct'][0])}",
                f"day 1: temperature {intervallo(estremi_giorno(_AMPIO_T))} \u00b7 rain occurrence "
                f"{intervallo(estremi_giorno(_AMPIO_P))}: "
                + giudizio(_AMPIO_T["H_contro_IFS_pct"][0], piu_largo(_AMPIO_T, 0), "on par"),
                stile_ic(_AMPIO_T["H_contro_IFS_pct"][0], piu_largo(_AMPIO_T, 0)),
                cascata(1),
            ),
            cifra(
                (17.0, 6.9, 9.6, 2.75),
                percento(_AMPIO_T["complessiva_pct"]),
                f"days 1\u20135, temperature {intervalli_1_5(_AMPIO_T)}: "
                + giudizio(_AMPIO_T["complessiva_pct"], piu_largo(_AMPIO_T)),
                stile_ic(_AMPIO_T["complessiva_pct"], piu_largo(_AMPIO_T)),
                cascata(2),
            ),
            cifra(
                (17.0, 9.8, 9.6, 2.75),
                percento(_AMPIO_P["complessiva_pct"]),
                f"days 1\u20135, rain occurrence {intervalli_1_5(_AMPIO_P)}: "
                + giudizio(_AMPIO_P["complessiva_pct"], piu_largo(_AMPIO_P)),
                stile_ic(_AMPIO_P["complessiva_pct"], piu_largo(_AMPIO_P)),
                cascata(3),
            ),
            testo(
                (17.0, 12.75, 9.6, 2.1),
                f"November model \u00b7 {CONFRONTO['emissioni']} forecasts, {_PERIODO}, never seen in training \u00b7 negative = WindowGist better \u00b7 "
                "IFS rain counted as yes/no \u00b7 95% intervals; 10-day blocks allow for correlated neighbouring days",
                "nota",
            ),
        ],
        f"The November model against ECMWF's IFS on {CONFRONTO['emissioni']} days it never saw, judged by real stations: "
        "on day one it is on par for temperature and rain occurrence; over the five days IFS is better for rain "
        "occurrence and ahead for temperature, but not significantly once the correlation between neighbouring days "
        "is allowed for.",
        sezione="08  \u00b7  AGAINST THE PROFESSIONALS",
        titolo=f"Across {CONFRONTO['stazioni_riquadro']} stations of the Eastern Alps, WindowGist matched ECMWF's IFS on day\u00a01, then IFS pulled ahead",
    ),
    Diapositiva(
        "INCA",
        [
            immagine(
                (1.4, 4.0, 14.4, 6.8),
                "11_errore_per_giorno.png",
                f"Grouped bars of the 2-m temperature error (MAE, \u00b0C) by forecast day at {ERRORE_1KM['stazioni']} ARPAV stations that INCA does not use: "
                f"1 km with INCA against the 28-km point forecast; {giorni_a_parole(_GIORNI_1KM[True])} significantly lower, "
                f"{giorni_a_parole(_GIORNI_1KM[False])} not, with the stricter interval adopted on 5 December",
            ),
            cifra(
                (17.0, 4.0, 9.6, 3.1),
                percento(ERRORE_1KM["variazione_pct"][0]),
                f"day 1 at {ERRORE_1KM['stazioni']} independent stations, 95% interval "
                f"{intervallo(ERRORE_1KM['intervallo_pct'][0])}, against the 28-km point forecast",
                "numero",
                cascata(1),
            ),
            testo(
                (17.0, 7.5, 9.6, 3.3),
                "Against IFS on 80 spring\u2013summer forecasts, days\u00a01\u20135 at the same stations: 2.05 vs "
                "1.80\u00a0\u00b0C; a version that also read IFS forecasts got 1.87, ahead on days\u00a01\u20132.",
                "corpo_piccolo",
                cascata(2),
            ),
            testo(
                (1.4, 11.3, 25.2, 1.6),
                "The gain comes from INCA as a starting point: with ERA5 inputs the two are equal. In the new recipe INCA "
                "is no longer a separate version but part of the same network.",
                "corpo",
                cascata(3),
            ),
            testo(
                (1.4, 13.85, 25.2, 0.55),
                "INCA: the 1-km analysis of GeoSphere Austria \u00b7 November version with INCA \u00b7 200 forecasts of 6 February \u2013 28 March 2026 with IFS-analysis "
                "inputs, as in daily use",
                "nota",
            ),
        ],
        "WindowGist reads INCA, the 1-km analysis of GeoSphere Austria, and writes 1-km outputs over the Dolomites. "
        "At 67 independent stations the 1-km temperature error was 15% lower on day one and 11% on day two. Against "
        "IFS, tested once on 80 spring\u2013summer forecasts, it was still behind over five days.",
        sezione="09  \u00b7  A FINER LENS",
        titolo="With INCA at 1\u00a0km, the day-1 temperature error at 67 independent stations fell 15% below the 28-km forecast",
    ),
    Diapositiva(
        "Next",
        [
            testo((1.4, 4.0, 12.3, 0.5), "WHAT WE LEARNED", "etichetta_lago"),
            scheda(
                (1.4, 4.6, 12.3, 2.4),
                "A laptop can train and run a regional model\na 5-day forecast in under two minutes; the network now reads three grids at once",
                nome=cascata(1),
            ),
            scheda(
                (1.4, 7.2, 12.3, 2.4),
                "It beats simple baselines, not yet ECMWF\n42% less temperature error than persistence over two unseen years; at stations IFS led after day 1",
                nome=cascata(2),
            ),
            scheda(
                (1.4, 9.8, 12.3, 2.4),
                "The data are the main limit\nfew stations in the high valleys, rain sources 2.6\u00d7 apart; snow skill fades after day 3",
                nome=cascata(3),
            ),
            testo((14.3, 4.0, 12.3, 0.5), "NEXT", "etichetta_accento"),
            scheda(
                (14.3, 4.6, 12.3, 3.7),
                "Judge the new recipe\nwhen its training ends, on forecasts it never saw, against the November model and IFS",
                nome=cascata(4),
            ),
            scheda(
                (14.3, 8.5, 12.3, 3.7),
                "A station correction\nalready cut the error of raw IFS temperature by 34.5% at about 330 stations over 15 unseen months",
                nome=cascata(5),
            ),
            scheda(
                (1.4, 12.4, 25.2, 2.15),
                "Proof, live\nthe live test restarts with the new recipe: every morning a 5-day forecast, issued before the weather happens and judged against stations and IFS",
                accento=True,
                nome=cascata(6),
            ),
        ],
        "Three lessons, then the next steps: judge the new recipe when it has finished training, a station "
        "correction that already beats raw IFS, and a live test that restarts with the new recipe.",
        sezione="10  \u00b7  WHAT'S NEXT",
        titolo="A laptop runs a useful regional forecaster; local data, not a bigger network, are now the lever",
    ),
]
