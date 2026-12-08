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
_VIGO_T = CONFRONTO["vigo"]["t2m_mae"]
_VIGO_CONTRO_PERSISTENZA = 100.0 * (
    sum(_VIGO_T["per_modello"]["H"]) / sum(_VIGO_T["per_modello"]["persistenza"]) - 1.0
)
_PERIODO = (
    f"{data_breve(CONFRONTO['periodo'][0])} \u2013 {data_breve(CONFRONTO['periodo'][1])} 2026"
)
# Diapositive 7 e 13: variazioni e intervalli dai JSON di `grafici_decisioni.py`.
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

DIAPOSITIVE = [
    Diapositiva(
        "Cover",
        [
            immagine(
                (0.0, 0.0, LARGHEZZA_CM, ALTEZZA_CM),
                "01_titolo_nuvole.gif",
                "Real Meteosat cloud mask moving over Europe, 23 November to 2 December 2026",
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
                "Background: real Meteosat cloud mask over Europe, 23 November \u2013 2 December 2026.",
                "nota",
            ),
        ],
        "Welcome. This is WindowGist, a neural network that forecasts the weather five days ahead, built to do one "
        "thing well: snow in a small corner of the Dolomites. The clouds behind me are real satellite data from "
        "the last ten days.",
        transizione="dissolvenza",
        durata=0.8,
    ),
    Diapositiva(
        "Problem",
        [
            immagine(
                (1.4, 4.0, 16.4, 9.225),
                "02_problema_zoom.gif",
                "Zoom from the Alps to the model cell that contains Vigo di Cadore: one flat value beside the same area in 30 m relief, and a west-east profile through Vigo with the cell's model height",
                nome="!!mappa",
            ),
            cifra(
                (18.8, 4.0, 7.8, 2.6),
                "951 m",
                "Vigo di Cadore, on the valley floor",
                "numero_lago",
                cascata(1),
            ),
            cifra(
                (18.8, 6.85, 7.8, 2.6),
                "1,463 m",
                "the average height of its model cell",
                "numero",
                cascata(2),
            ),
            Elemento("linea", (18.8, 9.85, 2.2, 0.0)),
            testo(
                (18.8, 10.2, 7.8, 3.0),
                "In winter, a few hundred metres decide between rain and snow.",
                "corpo",
                cascata(3),
            ),
            testo(
                (1.4, 13.45, 16.4, 0.55),
                "Real data: ERA5 grid and model altitude \u00b7 Copernicus 30 m relief",
                "nota",
            ),
        ],
        "ERA5, the weather record WindowGist learns from, comes in boxes about 28 km wide. Vigo sits on a valley "
        "floor at 951 m; its box averages 1,463 m. In winter that gap is the difference between rain and snow.",
        sezione="01  \u00b7  THE PROBLEM",
        titolo="On the 28-km grid of ERA5, Vigo di Cadore is one box that sits 500\u00a0m above the village",
        durata=1.6,
    ),
    Diapositiva(
        "Idea",
        [
            immagine(
                (1.4, 4.0, 25.2, 9.9),
                "03_idea.png",
                "Diagram: 24 years of ERA5 to learn and live data to forecast, INCA at 1 km included, feed WindowGist; the right half is today's live forecast for Vigo di Cadore",
            ),
            testo(
                (1.4, 14.1, 25.2, 0.5),
                "Everything runs on an ordinary laptop with the GPU built into the processor  \u00b7  no data centre, no cloud",
                "didascalia",
            ),
        ],
        "The network learns from 24 years of ERA5, the best reconstruction of past weather. Every morning it may "
        "use only data available at forecast time, and everything runs on one ordinary laptop.",
        sezione="02  \u00b7  THE IDEA",
        titolo="WindowGist learns the weather from 24 years of history, then forecasts every morning from live data only",
    ),
    Diapositiva(
        "Data",
        [
            immagine(
                (1.4, 4.0, 17.6, 9.9),
                "04_dati_strati.gif",
                "Eight real data layers of 12 March 2026 stacked over the Alps, the live ones labelled with their measured delays (none yet for the satellite snow and INCA): the six grid layers merge into one 28-km grid input, ERA5 in training and the ECMWF analysis in its place in daily use; the stations and INCA stay separate inputs",
            ),
            testo((19.6, 4.0, 7.0, 0.5), "DELIBERATELY LEFT OUT", "etichetta_accento"),
            scheda(
                (19.6, 4.65, 7.0, 2.45),
                "ERA5 in real time\narrives 5 days late: for learning and judging only",
                nome=cascata(1),
            ),
            scheda(
                (19.6, 7.3, 7.0, 2.45),
                "Other models' forecasts",
                nome=cascata(2),
            ),
            scheda(
                (19.6, 9.95, 7.0, 2.45),
                "Meteotrentino snow fields\nkept apart as the referee for snow",
                nome=cascata(3),
            ),
        ],
        "Eight kinds of public data on the same real day: six arrive live, the measured ones 15 minutes to 15 hours "
        "late, the terrain is fixed and ERA5, five days late, only trains the network; the finest is INCA at 1 km. "
        "Three sources were left out on purpose: one is too late, one would make the network a copy, one is the referee.",
        sezione="03  \u00b7  THE DATA",
        titolo="Eight public data layers, six of them live, enter WindowGist as one grid, 1,470 station points and INCA at 1 km",
    ),
    Diapositiva(
        "Data problem",
        [
            testo((1.4, 4.0, 8.1, 0.5), "SCARCE", "etichetta_lago"),
            testo((9.95, 4.0, 8.1, 0.5), "IMPRECISE", "etichetta_pino"),
            testo((18.5, 4.0, 8.1, 0.5), "CONTRADICTORY", "etichetta_accento"),
            cifra(
                (1.4, 4.6, 8.1, 3.1),
                "4",
                "of the 1,470 stations lie within 10\u00a0km of Vigo",
                "numero",
                cascata(1),
            ),
            testo(
                (1.4, 7.9, 8.1, 5.4),
                "Only **11 days** with 10\u00a0mm of new snow to judge the design; the rule asks for 15",
                "corpo",
                cascata(2),
            ),
            cifra(
                (9.95, 4.6, 8.1, 3.1),
                "2.05\u00a0\u00b0C",
                "average error of the reanalysis itself at Vigo's three valley thermometers; repeating "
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
        "The main limit of this project is the data. Scarce: four of the 1,470 stations lie within 10 km of Vigo. "
        "Imprecise: even the reanalysis misses the valley thermometers by 2 \u00b0C. Contradictory: at the same "
        "gauges the radar reads 1.42 times the rain and INCA 0.55 times.",
        sezione="04  \u00b7  THE DATA PROBLEM",
        titolo="The data are the main limit: scarce, imprecise and contradictory; radar and INCA rain are 2.6\u00d7 apart at the same gauges",
    ),
    Diapositiva(
        "Bets",
        [
            scheda(
                (1.4, 4.0, 8.1, 4.75),
                "01\nLive analyses can replace the reanalysis, once corrected\nraw, 5.4\u00a0\u00b0C colder on February mornings in Vigo's grid box; corrected per cell and hour, Dolomites temperature error 1.80 \u2192 1.56\u00a0\u00b0C (reanalysis inputs: 1.29)",
                "numero_scheda|scheda_titolo|scheda_testo",
                nome=cascata(1),
            ),
            scheda(
                (9.95, 4.0, 8.1, 4.75),
                "02\nRain must be observed\nwithout any rain input, Dolomites snow is 3.1% worse; NASA IMERG arrives about 15\u00a0h late",
                "numero_scheda|scheda_titolo|scheda_testo",
                nome=cascata(2),
            ),
            scheda(
                (18.5, 4.0, 8.1, 4.75),
                "03\nSee locally and globally at once\n8 \u00d7 8 windows plus a pooled view of the whole map, after Swin and MaxViT",
                "numero_scheda|scheda_titolo|scheda_testo",
                nome=cascata(3),
            ),
            scheda(
                (1.4, 8.95, 8.1, 4.75),
                "04\nLearn the change, not the weather\nstart from the same hour of the last day: already 3.2 \u00b0C RMSE, against 4.7 \u00b0C for plain persistence",
                "numero_scheda|scheda_titolo|scheda_testo",
                nome=cascata(4),
            ),
            scheda(
                (9.95, 8.95, 8.1, 4.75),
                "05\nOne map, weighted where it matters\nthe whole Europe-Atlantic box, plus +50% weight in a Gaussian bell (\u03c3 1.5\u00b0) on the Dolomites",
                "numero_scheda|scheda_titolo|scheda_testo",
                nome=cascata(5),
            ),
            scheda(
                (18.5, 8.95, 8.1, 4.75),
                "06\nNo forecasts as inputs\nonly observations and analyses that exist at forecast time: IFS forecasts are the rival, never an input",
                "numero_scheda|scheda_titolo|scheda_testo",
                accento=True,
                nome=cascata(6),
            ),
            testo(
                (1.4, 13.85, 25.2, 0.9),
                "Papers and measurements: in the speaker notes",
                "nota",
            ),
        ],
        "Six bets shaped the design, each backed by a measurement or a paper; the sources are in the speaker notes.",
        sezione="05  \u00b7  THE BETS",
        titolo="Six design bets shaped WindowGist, each backed by a measurement or a paper",
    ),
    Diapositiva(
        "Test",
        [
            immagine(
                (1.4, 4.0, 17.4, 7.95),
                "06_verifica_fold.gif",
                "Animated timeline 2002\u20132027 of the periods each test used: the frozen network's training and validation with a zoom on the 7.5-day gap, a copy trained to February 2023 with its two held-out years, the comparison with ECMWF IFS and the live test",
            ),
            immagine(
                (19.4, 4.0, 7.2, 7.95),
                "06_decisioni.png",
                f"Forest plot of {len(DECISIONI['decisioni'])} design decisions, each decided by a paired test with IFS inputs: change of the deciding metric in percent, negative is better, "
                f"with its 95% interval by the stricter method adopted on 5 December; kept: {nomi_delle_decisioni('esito', 'tenuta')}; dropped: {nomi_delle_decisioni('esito', 'scartata')}. "
                f"Open dots, whose interval now crosses zero: {nomi_delle_decisioni('esclude_zero', False)}; those decisions were taken before, with the earlier interval",
            ),
            scheda(
                (1.4, 12.15, 8.1, 2.4),
                "1 \u00b7 Rule first, run second\nsince 2 November, the decision rule is written before each run",
                nome=cascata(1),
            ),
            scheda(
                (9.95, 12.15, 8.1, 2.4),
                "2 \u00b7 Paired block intervals\n95% jackknife-t since 5 December; 5-day blocks to decide, 10-day for the live test",
                nome=cascata(2),
            ),
            scheda(
                (18.5, 12.15, 8.1, 2.4),
                "3 \u00b7 Measure the noise\na replica with another seed moves the validation loss by about "
                f"{DECISIONI['rumore_fra_semi']['valore_pct']}%",
                nome=cascata(3),
            ),
        ],
        "Every trial since September trained on 2002 to January 2026 and was judged on paired validation forecasts "
        "from February and March 2026, 7.5 days after the last training data; since 2 November the rule is written "
        "before each run. Then a copy judged once on two held-out years, ECMWF's IFS at 423 stations, and the live test. "
        "Open dots: intervals that cross zero with the stricter method adopted on 5 December; those decisions stand as taken.",
        sezione="06  \u00b7  THE TEST",
        titolo="Each change had to win a paired test on months the model never saw; since November, under a rule written before the run",
    ),
    Diapositiva(
        "Model",
        [
            immagine(
                (1.59, 0.6, 12.02, 14.58),
                "07_architettura.gif",
                "Animated forward and backward pass of the frozen WindowGist network with real tensors; blue marks the parts of the separately trained version with INCA at 1 km",
            ),
            testo((15.4, 6.4, 11.2, 0.5), "SURVIVED THE TESTS", "etichetta_pino"),
            testo(
                (15.4, 6.95, 11.2, 2.3),
                "local 8 \u00d7 8 and global attention \u00b7 temporal mixer \u00b7 sigmoid gates \u00b7 weight averaging (EMA) \u00b7 "
                "sun position \u00b7 CMuon per head \u00b7 winds and humidity aloft \u00b7 stations as tokens",
                "corpo_piccolo",
                cascata(1),
            ),
            testo(
                (15.4, 9.75, 11.2, 0.5), "MIGHT RETURN WITH MORE DATA OR COMPUTE", "etichetta_lago"
            ),
            testo(
                (15.4, 10.3, 11.2, 0.9),
                "seed ensembles \u00b7 a 7-day horizon \u00b7 a CRPS loss \u00b7 XSA at scale",
                "corpo_piccolo",
                cascata(2),
            ),
            testo((15.4, 11.6, 11.2, 0.5), "HOW TO READ THE ANIMATION", "etichetta_accento"),
            testo(
                (15.4, 12.1, 11.2, 2.75),
                "Teal dot: the data going down the layers; red: the error coming back, with the size of each "
                "layer's gradient as a bar (log scale). Right: the current tensor, where Vigo's token looks, the "
                "+36 h forecast against ERA5 and INCA, and CMuon on one real gradient. Blue: parts that only the "
                "version with INCA has.",
                "nota",
                cascata(3),
            ),
        ],
        "On the left, one real forward and backward pass of the frozen network on a validation window: data "
        "flow down in teal, the error flows back in red, and the last row is the step the optimiser takes on "
        "its 10.6 million weights; blue rows belong to the version with INCA at 1 km, trained apart, with "
        "2.9 million more weights. On the right, what survived the tests, what might return and how to read "
        "the animation.",
        sezione="07  \u00b7  THE MODEL",
        titolo="WindowGist looks locally and globally at once; an earlier design grown to the same size trailed it at every epoch",
        riquadro_sezione=(15.4, 0.85, 11.2, 0.5),
        riquadro_titolo=(15.4, 1.42, 11.2, 4.4),
        piede_sinistro=False,
    ),
    Diapositiva(
        "Training",
        [
            immagine(
                (1.4, 4.0, 13.8, 10.4),
                "08_curva_apprendimento.png",
                "Training and validation loss per epoch of the final run, frozen at epoch 45",
            ),
            immagine(
                (15.6, 4.0, 11.0, 10.37),
                "08_addestramento.gif",
                "The 36-hour temperature error over Europe on one validation day for the run with INCA, from persistence "
                "through epochs 0\u201311, 40, 52 and 75, with the mean error of each in a row of boxes",
            ),
        ],
        "Each epoch shows the network 1,024 random five-day windows from 2002 to January 2026, then scores it on "
        "200 forecasts started 6 February \u2013 28 March 2026. The validation loss stopped improving at epoch 45: that "
        "checkpoint was frozen for the live test. On the right, the same recipe with INCA, which kept "
        "its weights after epochs 0 to 11, 40, 52 and 75: starting from persistence, the 36-hour temperature error "
        "shrinks epoch by epoch, then stops improving.",
        sezione="08  \u00b7  THE TRAINING",
        titolo="Validation temperature error fell from 2.23 to 1.50\u00a0\u00b0C; the validation loss bottomed out at epoch\u00a045, after 42 laptop hours",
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
                "Inputs and truth: ERA5. Skill: 1 = perfect, 0 = no better than climatology. 726 forecasts, 1 Oct 2023 \u2013 30 Sep 2025, "
                "by a copy trained only up to February 2023, opened once on 23/11/2026. Snow fields: winters 2023/24 and 2024/25; dashed: ERA5 yes/no; "
                "bands: 95% block bootstrap.",
                "nota",
            ),
        ],
        "Two years that the copy scored here never saw: it was trained only up to February 2023; inputs and truth are ERA5. "
        "Temperature errors drop by 42% against persistence and 46% against climatology, rain occurrence by 18% "
        "against climatology; at 37 Meteotrentino snow fields the day-1 skill for fresh snow is 0.38.",
        sezione="09  \u00b7  THE RESULTS",
        titolo="Judged against ERA5 on two unseen years, WindowGist cuts the temperature error by 42% vs persistence and 46% vs climatology",
    ),
    Diapositiva(
        "Professionals, wide",
        [
            immagine(
                (1.4, 4.0, 14.6, 10.0),
                "10_confronto_ampio.png",
                "WindowGist against ECMWF IFS at the stations of the Eastern Alps",
                nome="!!ampio",
            ),
            immagine(
                (28.6, 4.0, 14.6, 10.0),
                "10_confronto_vigo.png",
                "WindowGist against ECMWF IFS at the three stations around Vigo di Cadore",
                nome="!!vigo",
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
                f"{CONFRONTO['emissioni']} forecasts, {_PERIODO}, never seen in training \u00b7 negative = WindowGist better \u00b7 "
                "IFS rain counted as yes/no \u00b7 95% intervals; 10-day blocks allow for correlated neighbouring days",
                "nota",
            ),
        ],
        f"WindowGist against ECMWF's IFS on {CONFRONTO['emissioni']} days it never saw, judged by real stations. First the wide view: on day "
        "one it is on par for temperature and rain occurrence; over the five days IFS is better for rain occurrence and ahead "
        "for temperature, but not significantly once the correlation between neighbouring days is allowed for.",
        sezione="10  \u00b7  AGAINST THE PROFESSIONALS",
        titolo=f"Across {CONFRONTO['stazioni_riquadro']} stations of the Eastern Alps, WindowGist matches ECMWF's IFS on day\u00a01, then IFS pulls ahead",
    ),
    Diapositiva(
        "Professionals, local",
        [
            immagine(
                (-16.0, 4.0, 14.6, 10.0),
                "10_confronto_ampio.png",
                "WindowGist against ECMWF IFS at the stations of the Eastern Alps",
                nome="!!ampio",
            ),
            immagine(
                (1.4, 4.0, 14.6, 10.0),
                "10_confronto_vigo.png",
                "WindowGist against ECMWF IFS at the three stations around Vigo di Cadore",
                nome="!!vigo",
            ),
            cifra(
                (17.0, 4.0, 9.6, 2.75),
                percento(_VIGO_T["complessiva_pct"]),
                f"temperature error against IFS, days 1\u20135 {intervallo(_VIGO_T['complessiva_ic'])}: "
                + giudizio(_VIGO_T["complessiva_pct"], piu_largo(_VIGO_T)),
                stile_ic(_VIGO_T["complessiva_pct"], piu_largo(_VIGO_T)),
                cascata(1),
            ),
            cifra(
                (17.0, 6.9, 9.6, 2.75),
                percento(_VIGO_CONTRO_PERSISTENZA),
                "against simply repeating the last day at these stations: no better",
                "numero_tenue",
                cascata(2),
            ),
            testo(
                (17.0, 9.8, 9.6, 2.75),
                "For rain, the stations' own climatology beats WindowGist on **all five days** and IFS on **four**",
                "corpo",
                cascata(3),
            ),
            testo(
                (17.0, 12.75, 9.6, 2.1),
                f"{CONFRONTO['emissioni']} forecasts, {_PERIODO}, never seen in training \u00b7 negative = WindowGist better \u00b7 "
                "IFS rain counted as yes/no \u00b7 stations: Domegge, Auronzo and Santo Stefano di Cadore, valley floors, 822\u2013902\u00a0m",
                "nota",
            ),
        ],
        "Then the close-up: three valley stations around Vigo. On temperature IFS is ahead on average, but with "
        "three stations the difference is not significant, and WindowGist is no better than repeating yesterday. "
        "On rain the stations' own climatology beats both. This is the honest gap, and the next task.",
        sezione="11  \u00b7  AGAINST THE PROFESSIONALS",
        titolo="Around Vigo, three valley stations cannot separate WindowGist from IFS, and neither beats the stations' own rain climatology",
    ),
    Diapositiva(
        "INCA",
        [
            immagine(
                (1.4, 4.0, 17.4, 9.94),
                "11_innesto.gif",
                "The forecast of 2 December 2026 around Vigo di Cadore on the 28-km grid of the frozen model and at 1 km with INCA, "
                "over the hours already observed, with the observed temperature at Domegge, Auronzo and Santo Stefano di Cadore "
                "against both forecasts, and the error of this forecast at those three stations and at the ARPAV stations of the 1-km area with data",
            ),
            cifra(
                (19.4, 4.0, 7.2, 3.1),
                percento(ERRORE_1KM["variazione_pct"][0]),
                f"day 1 at {ERRORE_1KM['stazioni']} independent stations, 95% interval "
                f"{intervallo(ERRORE_1KM['intervallo_pct'][0])}, against the frozen model's point forecast",
                "numero",
                cascata(1),
            ),
            immagine(
                (19.4, 7.35, 7.2, 3.4),
                "11_errore_per_giorno.png",
                f"Grouped bars of the 2-m temperature error (MAE, \u00b0C) by forecast day at {ERRORE_1KM['stazioni']} ARPAV stations that INCA does not use: "
                f"1 km with INCA against the 28-km point forecast of the frozen model; {giorni_a_parole(_GIORNI_1KM[True])} significantly lower, "
                f"{giorni_a_parole(_GIORNI_1KM[False])} not, with the stricter interval adopted on 5 December",
            ),
            testo(
                (19.4, 10.95, 7.2, 3.1),
                "Near Vigo the gain is within the noise (INCA about 1\u00a0\u00b0C warm). Against IFS on 80 spring\u2013summer "
                "forecasts, days\u00a01\u20135 at ARPAV: 2.05 vs 1.80\u00a0\u00b0C; also reading IFS forecasts, 1.87, ahead on days\u00a01\u20132.",
                "corpo_piccolo",
                cascata(2),
            ),
            testo(
                (1.4, 14.1, 25.2, 0.55),
                "INCA: the 1-km analysis of GeoSphere Austria \u00b7 200 forecasts of 6 February \u2013 28 March 2026 with IFS-analysis "
                "inputs, as in daily use",
                "nota",
            ),
        ],
        "WindowGist reads INCA, the 1-km analysis of GeoSphere Austria, and writes 1-km outputs over the Dolomites. "
        "At 67 independent stations the 1-km temperature error is 15% lower on day one and 11% on day two; the 8% of "
        "day three is not significant with the stricter interval adopted on 5 December. The version with INCA runs "
        "every morning next to the frozen model, since 2 December. Against IFS, tested once on 80 spring\u2013summer "
        "forecasts at the ARPAV stations, days 1\u20135: 2.05 against 1.80\u00a0\u00b0C. A third version that also reads the "
        "IFS forecasts gets 1.87: \u22129% against the version with INCA [\u221213, \u22125], +4% against IFS [\u22128, +17]; "
        "ahead of IFS on days 1\u20132, behind on days 4\u20135.",
        sezione="12  \u00b7  A FINER LENS",
        titolo="With INCA at 1 km, WindowGist's day-1 temperature error at 67 independent stations is 15% below the frozen model's forecast",
    ),
    Diapositiva(
        "Next",
        [
            testo((1.4, 4.0, 12.3, 0.5), "WHAT WE LEARNED", "etichetta_lago"),
            scheda(
                (1.4, 4.6, 12.3, 2.4),
                "A laptop can run a useful regional model\n10.6 million weights, a 5-day forecast in under two minutes, live every morning since 2 December",
                nome=cascata(1),
            ),
            scheda(
                (1.4, 7.2, 12.3, 2.4),
                "It beats simple baselines, not yet ECMWF\n42% less temperature error than persistence over two unseen years; at stations IFS leads after day 1",
                nome=cascata(2),
            ),
            scheda(
                (1.4, 9.8, 12.3, 2.4),
                "The data are the main limit\nfew stations near Vigo, rain sources 2.6\u00d7 apart; snow skill fades after day 3, valleys need a local correction",
                nome=cascata(3),
            ),
            testo((14.3, 4.0, 12.3, 0.5), "NEXT", "etichetta_accento"),
            scheda(
                (14.3, 4.6, 12.3, 3.7),
                "A station correction beats raw IFS\ntemperature error \u221234.5% at about 330 stations (382 listed) over 15 unseen months, \u221238.6% within 10\u00a0km of Vigo",
                nome=cascata(4),
            ),
            scheda(
                (14.3, 8.5, 12.3, 3.7),
                "Then, more data and compute\nupper-air levels for all years, station history, a seed ensemble, a 7-day horizon",
                nome=cascata(5),
            ),
            scheda(
                (1.4, 12.4, 25.2, 2.15),
                "Proof, live\nevery morning at 09:30 UTC the frozen model issues a 5-day forecast, with the INCA version and its 1-km outputs beside it, judged against stations and IFS from 8 December 2026 to 30 April 2027",
                accento=True,
                nome=cascata(6),
            ),
        ],
        "Three lessons, then the next steps: a station correction that already beats raw IFS, then more data and "
        "compute. The most important test is already running: every morning the frozen model issues a forecast that "
        "will be judged against reality for the whole winter.",
        sezione="13  \u00b7  WHAT'S NEXT",
        titolo="A laptop runs a useful regional forecaster; local data, not a bigger network, are now the lever",
    ),
    Diapositiva(
        "Path",
        [
            immagine(
                (1.4, 4.0, 31.0, 10.6),
                "15_traiettorie.png",
                "Each version of WindowGist as a path, epoch by epoch, after reducing its six validation errors to two "
                "components; to the right all six errors are lower",
            ),
            testo(
                (1.4, 14.9, 31.0, 1.0),
                "Principal components of six validation errors logged at every epoch: temperature, wind, cloud, rain "
                "occurrence and amount, snow fraction; same 200 validation forecasts for every version.",
                "didascalia",
            ),
        ],
        "Each line is one version of WindowGist, epoch by epoch, with its six validation errors compressed into "
        "two numbers. To the right, all six errors are lower. Satellite data and winds aloft each moved the end "
        "point right, the dropped snow heads did not, and the final recipe, trained longer, went furthest.",
        sezione="14  \u00b7  HOW IT IMPROVED",
        titolo="In two dimensions, six validation errors show the path: satellite data and winds aloft helped, "
        "longer training helped most",
    ),
]
