"""Note del relatore in PDF: cosa dire a ogni diapositiva, partendo dalle basi.

Scrive un HTML (con le anteprime delle diapositive esportate da `esporta.ps1 -Diapositive`, se ci
sono) che `esporta.ps1 -Pdf` stampa in PDF A4 con Edge. Il testo e' in inglese, come
le diapositive; i numeri sono quelli dei rapporti del progetto e del confronto con IFS
(`docs/presentazione/media/confronto_ifs.json`).

Uso:
    python scripts/presentazione/note_relatore.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json
from datetime import date
from html import escape

from grafica import CARTELLA_MEDIA, PROJECT_ROOT

CARTELLA = PROJECT_ROOT / "docs" / "presentazione"
ANTEPRIME = CARTELLA / "anteprime"
USCITA_HTML = CARTELLA / "anteprime" / "speaker_notes.html"


def confronto() -> dict:
    percorso = CARTELLA_MEDIA / "confronto_ifs.json"
    return json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {}


def testo_periodo(numeri: dict) -> str:
    """Il periodo del confronto con IFS a parole, dal JSON di `confronto_ifs.py`."""
    if not numeri:
        return "the comparison period"
    da, a = (date.fromisoformat(giorno) for giorno in numeri["periodo"])
    return f"{da.day} {da:%B} to {a.day} {a:%B}"


def blocco(titolo: str, righe: list[str], classe: str = "box") -> str:
    voci = "".join(f"<p>{riga}</p>" for riga in righe)
    return f'<table class="{classe}" width="100%"><tr><td><p class="boxtitle">{escape(titolo)}</p>{voci}</td></tr></table>'


NOMI_RETI = {
    "arpav": "ARPAV",
    "bolzano": "Bolzano",
    "dwd": "DWD",
    "geosphere": "GeoSphere",
    "meteoswiss": "MeteoSwiss",
}


def per_giorno(valori: list[float], cifre: int = 2) -> str:
    return ", ".join(f"{valore:.{cifre}f}" for valore in valori)


def leggi_media(nome: str) -> dict:
    return json.loads((CARTELLA_MEDIA / nome).read_text(encoding="utf-8"))


def segnato(valore: float, cifre: int = 1) -> str:
    """Variazione con il segno e il meno tipografico."""
    return f"{valore:+.{cifre}f}".replace("-", "\u2212")


def tra_parentesi(estremi: list[float], cifre: int = 1) -> str:
    return f"[{segnato(estremi[0], cifre)}, {segnato(estremi[1], cifre)}]"


def giorni_significativi(bassi: list[float], alti: list[float]) -> list[int]:
    """Giorni (da 1) il cui intervallo al 95% esclude lo zero."""
    return [
        giorno
        for giorno, (basso, alto) in enumerate(zip(bassi, alti, strict=True), start=1)
        if basso > 0 or alto < 0
    ]


# Chiavi di confronto_ifs.json con gli intervalli a blocchi di 10 giorni (D44).
SUFFISSO_LUNGHI = "_blocchi_10_giorni"


def giorni_netti(misura: dict) -> list[int]:
    """Giorni (da 1) in cui la variazione contro IFS esclude lo zero sia a blocchi di 5 sia a
    blocchi di 10 giorni (D44)."""
    lunghi = giorni_significativi(*misura["H_contro_IFS_ic" + SUFFISSO_LUNGHI])
    return [
        giorno for giorno in giorni_significativi(*misura["H_contro_IFS_ic"]) if giorno in lunghi
    ]


def giorni_a_parole(giorni: list[int]) -> str:
    """[3, 4, 5] -> "days 3-5" (con il trattino lungo), [4] -> "day 4"."""
    if not giorni:
        return "no day"
    if len(giorni) == 1:
        return f"day {giorni[0]}"
    if giorni == list(range(giorni[0], giorni[-1] + 1)):
        return f"days {giorni[0]}\u2013{giorni[-1]}"
    return "days " + ", ".join(str(giorno) for giorno in giorni)


def numeri_delle_decisioni(dati: dict) -> list[str]:
    """Numeri della diapositiva del metodo da `decisioni.json`: intervallo di oggi e quello del giudizio."""
    righe = [
        f"{voce['decisione']}, {voce['metrica']}: {segnato(voce['variazione_pct'], voce['decimali'])}% "
        f"{tra_parentesi(voce['intervallo_pct'], voce['decimali'])}"
        + ("" if voce["esclude_zero"] else ", crosses zero")
        + f"; when decided {tra_parentesi(voce['intervallo_pct_al_giudizio'], voce['decimali'])}."
        for voce in dati["decisioni"]
    ]
    return [
        *righe,
        "95% intervals: jackknife-t over 5-day blocks, the stricter method adopted on 5 December, recomputed from "
        "the saved paired evaluations; when decided: percentiles of a block bootstrap with 1,000 "
        "resamples, which with ten blocks cover about 89% of cases instead of 95%.",
    ]


def numeri_errore_1km(dati: dict) -> list[str]:
    """Numeri della diapositiva su INCA: errore a 1 km alle stazioni ARPAV, dal JSON della figura."""
    significativi = giorni_significativi(*zip(*dati["intervallo_pct"], strict=True))
    persi = [
        giorno
        for giorno, ora, allora in zip(
            dati["giorni"], dati["esclude_zero"], dati["esclude_zero_al_giudizio"], strict=True
        )
        if allora and not ora
    ]
    vicino, era5 = dati["controlli"]["entro_10_km_da_pdi"], dati["controlli"]["ingressi_era5"]
    return [
        f"Temperature MAE at {dati['stazioni']} ARPAV stations by day, 1-km output with INCA / the frozen model's "
        "point forecast: "
        + ", ".join(
            f"{con:.2f} / {senza:.2f}"
            for con, senza in zip(
                dati["mae_1km_con_inca_c"], dati["mae_28km_al_punto_c"], strict=True
            )
        )
        + " \u00b0C; change by day with 95% interval: "
        + ", ".join(
            f"{segnato(valore)}% {tra_parentesi(estremi)}"
            for valore, estremi in zip(dati["variazione_pct"], dati["intervallo_pct"], strict=True)
        )
        + f"; significant on {giorni_a_parole(significativi)}"
        + "".join(
            f"; {giorni_a_parole([giorno])} was too with the bootstrap interval used until 5 December "
            f"{tra_parentesi(dati['intervallo_pct_al_giudizio'][giorno - 1])}"
            for giorno in persi
        )
        + ".",
        f"Within 10 km of the target point ({vicino['stazioni']} stations): {segnato(vicino['variazione_pct'][0])}% "
        f"{tra_parentesi(vicino['intervallo_pct'][0])} on day one; INCA itself is 1.07 \u00b0C too warm there. "
        "With ERA5 inputs the 1-km outputs and the frozen model's forecast are equal at the ARPAV stations "
        f"({segnato(era5['variazione_pct'][0])}% {tra_parentesi(era5['intervallo_pct'][0])} on day one).",
    ]


def testi_confronto(numeri: dict) -> dict[str, list[str]]:
    """Cosa dire e numeri della diapositiva sulle Alpi orientali, dal JSON di `confronto_ifs.py`."""
    if not numeri:
        vuoto = ["(run scripts/presentazione/confronto_ifs.py to fill in this part)"]
        return {"ampio_dire": vuoto, "ampio_numeri": []}
    a_t, a_p = numeri["ampio"]["t2m_mae"], numeri["ampio"]["pioggia_brier"]
    lunghi_t, lunghi_p = (misura["complessiva_ic" + SUFFISSO_LUNGHI] for misura in (a_t, a_p))
    blocchi = numeri["blocchi_degli_intervalli"]
    stazioni = numeri["stazioni_riquadro"]
    reti = ", ".join(
        f"{NOMI_RETI.get(nome, nome)} {numero}" for nome, numero in numeri["reti"].items()
    )
    ampio_dire = [
        f"The {stazioni} stations of the Eastern Alps. On day one the November model was on par with IFS for "
        f"temperature ({a_t['H_contro_IFS_pct'][0]:+.0f}%) and for the occurrence of rain "
        f"({a_p['H_contro_IFS_pct'][0]:+.0f}%). From day two IFS pulled ahead on average: the temperature error of "
        f"WindowGist was {a_t['H_contro_IFS_pct'][1]:+.0f}% higher on day two and {a_t['H_contro_IFS_pct'][4]:+.0f}% "
        f"higher on day five, {a_t['complessiva_pct']:+.0f}% over the five days.",
        f"With five-day blocks the 95% interval runs from {a_t['complessiva_ic'][0]:+.0f}% to "
        f"{a_t['complessiva_ic'][1]:+.0f}%; with ten-day blocks, which allow for errors correlated across "
        f"neighbouring days, from {lunghi_t[0]:+.0f}% to {lunghi_t[1]:+.0f}%: for temperature IFS was ahead, "
        "but not significantly.",
        f"For the occurrence of rain IFS was better over the five days ({a_p['complessiva_pct']:+.0f}%, interval "
        f"{a_p['complessiva_ic'][0]:+.0f}% to {a_p['complessiva_ic'][1]:+.0f}%; with ten-day blocks "
        f"{lunghi_p[0]:+.0f}% to {lunghi_p[1]:+.0f}%), although its single rain amount counts "
        "only as yes or no in the Brier score, while WindowGist gives a probability.",
        "What it already did well: a 10.6-million-weight network on a laptop, run in under two minutes, matched the "
        "best physical model on the first day over a whole mountain region.",
    ]
    ampio_numeri = [
        f"Eastern Alps, {stazioni} stations ({reti}). Temperature MAE by day 1-5 (\u00b0C): WindowGist "
        f"{per_giorno(a_t['per_modello']['H'])}; IFS {per_giorno(a_t['per_modello']['IFS'])}; persistence "
        f"{per_giorno(a_t['per_modello']['persistenza'])}; station climatology "
        f"{per_giorno(a_t['per_modello']['climatologia'])}.",
        f"Rain occurrence Brier by day (6 h, > 0.1 mm): WindowGist {per_giorno(a_p['per_modello']['H'], 3)}; IFS "
        f"{per_giorno(a_p['per_modello']['IFS'], 3)}; station climatology "
        f"{per_giorno(a_p['per_modello']['climatologia'], 3)}; IFS counted as yes or no, from its 6-h amount above "
        "0.1 mm.",
        f"{numeri['emissioni']} emissions at 00 UTC from {numeri['periodo'][0]} to {numeri['periodo'][1]}; WindowGist from "
        "the frozen November chain on archived inputs, IFS from the archived open-data steps; at the ARPAV stations, "
        "which publish hourly means, the truth is the mean of the hour ending at the forecast time; 95% jackknife-t "
        f"intervals (the stricter method adopted on 5 December) over 5-day blocks ({blocchi['blocchi']} blocks).",
        "Adjacent 5-day blocks are correlated (lag-1 correlation +0.26 for the temperature, measured in a review of "
        "5 December), so a difference counts as clear only if its interval also excludes zero "
        f"with 10-day blocks ({blocchi['blocchi_lunghi']} blocks). Days 1-5 with "
        f"10-day blocks: temperature {tra_parentesi(lunghi_t)}, rain occurrence {tra_parentesi(lunghi_p)}. Single "
        "days whose interval excludes zero with 5-day blocks: temperature "
        f"{giorni_a_parole(giorni_significativi(*a_t['H_contro_IFS_ic']))}, rain occurrence "
        f"{giorni_a_parole(giorni_significativi(*a_p['H_contro_IFS_ic']))}; with 10-day blocks too: temperature "
        f"{giorni_a_parole(giorni_netti(a_t))}, rain occurrence {giorni_a_parole(giorni_netti(a_p))}.",
    ]
    return {"ampio_dire": ampio_dire, "ampio_numeri": ampio_numeri}


def sezioni(numeri: dict) -> list[dict]:
    confronto_testi = testi_confronto(numeri)
    periodo, giorni = testo_periodo(numeri), numeri.get("emissioni", 0)
    return [
        {
            "titolo": "1 \u00b7 Cover: Deep Weather Forecasting, WindowGist",
            "tempo": "1 minute",
            "schermo": "Real Meteosat clouds, with their shadows, moving over Europe from 3 to 12 March 2026; a thin "
            "bar under the caption runs once per loop. The title sits on a light veil.",
            "dire": [
                "Good morning. Look at the clouds behind me: ten days of real satellite data over Europe, last March. "
                "Under them are the Dolomites, where the forecast that matters in winter is how much snow will fall "
                "tomorrow.",
                "In the next twenty-five minutes I will tell the story of WindowGist: a neural network that I "
                "designed and train on a laptop to forecast the weather for five days, with one obsession: snow in "
                "the Dolomites.",
                "The talk follows the work: the idea, the data, which take most of the time, the network, how it is "
                "tested, where the training stands today, and what the previous version achieved against the "
                "professionals.",
            ],
            "basi": [
                "<b>How weather is forecast today.</b> National weather services run physical models: the atmosphere "
                "is cut into boxes, and the equations of fluid dynamics and thermodynamics are solved step by step on "
                "a supercomputer. This is called numerical weather prediction (NWP).",
                "<b>What a data-driven model does instead.</b> It does not solve the equations. It learns, from many "
                "years of past weather, how the atmosphere tends to evolve, and then applies what it learned to "
                "today's situation. In recent years global models of this kind, such as FourCastNet, Pangu-Weather "
                "and GraphCast, have reached the quality of the physical models on many scores, at a small fraction "
                "of the computing cost.",
            ],
            "domande": [
                (
                    "Is this a product?",
                    "No. It is a personal research project; no claim is made before a live test.",
                ),
            ],
        },
        {
            "titolo": "2 \u00b7 The idea: WindowGist learns the weather from 24 years of history, then forecasts "
            "from live data only",
            "tempo": "1.5 minutes",
            "schermo": "Three columns, learn, forecast and run, each with one big number; below, two cards on what "
            "is forecast and on snow, and one sentence on IFS. Everything builds in one item at a time.",
            "dire": [
                "The idea fits on one slide. To learn, the network sees ERA5, the European reanalysis: a "
                "reconstruction of the weather every 6 hours since 2002. From January 2002 to January 2026 that "
                "makes 35,120 training windows of about ten days each.",
                "To forecast, every morning, it may only use data that exist at forecast time: ECMWF's analyses, "
                "rain and clouds seen by satellites, snow seen by satellite, 1,501 weather stations and INCA, the "
                "1-km analysis of GeoSphere Austria. Nothing else, and in particular no forecast made by other "
                "models: ECMWF's IFS is the rival, not a source.",
                "And everything runs on one ordinary laptop, using the GPU built into its processor, which shares "
                "its memory with everything else. That constraint shaped every decision.",
                "The output: five days, every six hours, temperature, rain, snow, cloud and wind, each with its "
                "uncertainty; for snow, the chance of at least 1, 10 and 20 mm of fresh snow in 24 hours; over the "
                "Dolomites also temperature, dew point and wind at 1 km.",
            ],
            "basi": [
                "<b>Reanalysis.</b> A reanalysis combines millions of past observations with a physical model to "
                "produce the most consistent picture of what the weather was, everywhere, every hour. ERA5 is the "
                "reference reanalysis of the European Centre for Medium-Range Weather Forecasts (ECMWF). It is "
                "published about five days late, so it is perfect for learning and useless for forecasting today.",
                "<b>Analysis.</b> The real-time cousin: the best estimate of the current state of the atmosphere, "
                "produced every 6 hours by the ECMWF model IFS.",
                "<b>Neural network.</b> A long chain of simple mathematical operations whose behaviour depends on "
                "millions of numbers called weights. <b>Training</b> means showing it many examples (input: five "
                "past days; correct answer: the five days that followed) and nudging the weights, a little at a time, "
                "to reduce its errors.",
            ],
            "numeri": [
                "Training fold of the current recipe: 35,120 training windows from 1 January 2002 to 24 January "
                "2026 at 18 UTC, 200 validation windows from 1 February to 2 April 2026, 320 test windows from 10 "
                "April to 8 July 2026.",
            ],
            "domande": [
                (
                    "Why not a cloud GPU?",
                    "The project is deliberately built to run on what I have; the cost of every "
                    "experiment is measured in laptop hours. More compute is the first item of the plans.",
                ),
            ],
        },
        {
            "titolo": "3 \u00b7 The data: eight public layers enter WindowGist as one 28-km grid, 1,501 station "
            "points and INCA at 1 km",
            "tempo": "2 minutes",
            "schermo": "Eight real data layers of 12 March 2026 00 UTC over the Alps drop onto a stack, the live ones "
            "labelled with their measured delays: the six grid layers merge into one input of 760 channels (ERA5 only "
            "in training), the stations and INCA stay separate inputs. On the right, three sources deliberately left out.",
            "dire": [
                "This animation shows the same moment, 12 March 2026 at midnight, seen by eight sources, all real.",
                "From the bottom: the terrain and other fixed fields; the ERA5 temperature, in grey because it "
                "arrives about five days late and serves only for training; the same temperature from the ECMWF "
                "analysis, which replaces ERA5 in real time, 6 to 11 hours late; the rain observed by the NASA IMERG "
                "satellites, about 15 hours late; the Meteosat cloud mask, about 15 minutes late; the snow cover seen "
                "by NASA satellites, dark where clouds hide the ground; and 1,501 stations from the German, Austrian, "
                "Swiss, South Tyrolean and Venetian services, within the hour. On top, the finest: INCA, the 1-km "
                "analysis of GeoSphere Austria, over the Dolomites.",
                "At the end the grid layers merge: for each forecast the network receives one block of numbers, 760 "
                "values for each of the 104,661 cells. The stations stay apart, as 1,501 separate points, and so does "
                "INCA: 212 channels on its 1-km pixels.",
                "On the right, what I decided not to feed the network. ERA5 arrives too late. Forecasts of other "
                "models are excluded on purpose: WindowGist must beat IFS, not copy it. The Meteotrentino snow fields "
                "are kept as an independent judge of snow.",
            ],
            "basi": [
                "<b>Channels.</b> Each kind of information is one layer of numbers over the grid, like the colour "
                "channels of a photograph.",
                "<b>Normalisation.</b> Every channel is rescaled to mean 0 and standard deviation 1, so that "
                "pressure in pascals and humidity in kg/kg weigh the same at the start.",
            ],
            "domande": [
                (
                    "Why not use the forecasts of IFS as inputs, if they are good?",
                    "Because then the network would be a "
                    "post-processing of IFS, and its score would mostly measure IFS. Keeping it pure is the only way to "
                    "know what a laptop network can do on its own.",
                ),
            ],
        },
        {
            "titolo": "4 \u00b7 Three grids at three scales: 2\u00b0 for the jet stream, 0.25\u00b0 for the forecast, "
            "1 km for the Dolomites",
            "tempo": "1.5 minutes",
            "schermo": "Three real maps of 12 March 2026 at 00 UTC. Left: the whole globe at 2 degrees, coloured by "
            "the wind at 250 hPa, with the regional domain boxed. Middle: the regional domain at 0.25 degrees with its "
            "relief and the 1,501 stations coloured by network, with the INCA area boxed. Right: INCA's 2-m temperature "
            "at 1 km over the Dolomites.",
            "dire": [
                "The network reads three grids at once. On the left, the whole planet at 2 degrees, 91 by 180 cells: "
                "the jet stream at 250 hPa, which brings the weather from beyond the western edge of the domain, at "
                "40 degrees west, days before it arrives.",
                "In the middle, the regional grid at 0.25 degrees, 261 by 401 cells, from the Atlantic to the "
                "Middle East: this is where the forecast is written. The dots are the 1,501 stations, coloured by "
                "network: Germany, Austria, Switzerland, Veneto and South Tyrol.",
                "On the right, INCA at 1 km, 172 by 203 pixels over the Dolomites: here the valleys appear, which "
                "the 28-km grid averages away.",
                "Each grid is cut into tokens of 4 by 4 cells: 23 by 45 global, 66 by 101 regional, 43 by 51 for "
                "INCA. All three go through the same attention blocks, with the same weights.",
            ],
            "basi": [
                "<b>Grid and resolution.</b> A model does not see a continuous world: it stores one value per box. "
                "Anything smaller than a box, such as a valley, is averaged away. ERA5's 0.25 degrees are about 28 km "
                "from north to south at this latitude.",
                "<b>Jet stream.</b> The band of strong wind around 10 km up, at 250 hPa, that steers the weather "
                "systems from west to east.",
            ],
            "numeri": [
                "Global grid: 91 \u00d7 180 cells at 2\u00b0, 16 fields (wind and geopotential at 250, 500 and 850 hPa, "
                "temperature at 500 and 850 hPa, mean sea-level pressure, 2-m temperature, total column water vapour, "
                "10-m wind) at 21 times plus 3 fixed fields = 339 channels; inside the regional box the fields the "
                "regional grid already has are set to zero. ERA5 from WeatherBench2 (1.5\u00b0, conservative) to "
                "10 January 2023, then the Copernicus data store at 1\u00b0, averaged conservatively to 2\u00b0.",
                "Stations in the store: 1,501 (DWD 767, GeoSphere 284, ARPAV 203, MeteoSwiss 150, Bolzano 97).",
                "INCA: 172 \u00d7 203 pixels of 1 km; 5 variables (2-m temperature, dew point, wind components, "
                "radiation) at 21 times with their availability, plus 2 fixed fields = 212 channels.",
            ],
        },
        {
            "titolo": "5 \u00b7 Up to 24 years of history to learn from; live, the same sources arrive 15 minutes to a "
            "day late",
            "tempo": "1.5 minutes",
            "schermo": "A timeline from 2002 to 2026, one bar per source as stored in the project, with the satellite "
            "snow drawn by sensor and the stations as a band of active stations; notes beside the IFS bars; on the "
            "right, the measured live delay of each source; at the bottom, the split into training, validation and test.",
            "dire": [
                "Each bar runs from the first to the last moment with data in the project's stores. ERA5, IMERG and "
                "the global grid cover the whole period from 2002; Meteosat clouds start in 2004 and INCA in March "
                "2011; satellite snow comes from two sensors, MODIS until 2012 and VIIRS since.",
                "ECMWF's live analyses, the IFS bars, exist in the archive only from November 2025, and on the "
                "global grid only for the two validation months. That is why the network learns from ERA5 and is "
                "judged on the months where the real analyses exist.",
                "On the right, how late each source arrives every morning: Meteosat in 15 minutes, the stations "
                "within the hour, the ECMWF analyses in 6 to 11 hours, IMERG in about 15, satellite snow in about a "
                "day, ERA5 in five.",
                "At the bottom, the split: training to 24 January 2026, then validation from February to April "
                "2026, then test from April to July.",
            ],
            "basi": [
                "<b>Training, validation and test.</b> Training data adjust the weights. Validation data choose between "
                "versions (for example, which epoch to keep). Test data are looked at only to report the final quality.",
            ],
            "numeri": [
                "Periods in the stores: ERA5 regional 1 Jan 2002 \u2013 31 Jul 2026; ERA5 global 1 Jan 2002 \u2013 11 Aug "
                "2026; IFS 0.25\u00b0 21 Nov 2025 \u2013 11 Aug 2026; IFS global 2\u00b0 1 Feb \u2013 28 Mar 2026; IMERG "
                "1 Jan 2002 \u2013 13 Dec 2026; Meteosat cloud mask 29 Jan 2004 \u2013 11 Aug 2026; INCA 15 Mar 2011 \u2013 "
                "12 Dec 2026; snow MODIS Terra 2002\u20132012 (and spare days later), VIIRS Suomi NPP 19 Jan 2012 \u2013 "
                "2 Nov 2026; at most about 1,200 stations active at the same time on 33 sampled moments.",
                "Live delays, measured: ERA5 about 5 days; IFS analyses 6\u201311 h; IMERG about 15 h; Meteosat about "
                "15 min; satellite snow about 1 day (Suomi NPP); stations 0.2\u20131 h; INCA not measured.",
            ],
        },
        {
            "titolo": "6 \u00b7 Each forecast reads 21 six-hourly steps and writes 20; the late sources are masked as "
            "in daily use",
            "tempo": "1.5 minutes",
            "schermo": "One forecast window: per source a row of 21 input boxes, six hours apart, ending at the forecast "
            "time; the last two IMERG boxes dashed (not yet out); satellite snow as one block two to three days before; "
            "then 20 output boxes from +6 to +120 h. Below, one card on training.",
            "dire": [
                "This is what one forecast sees. Twenty-one steps of six hours, five days and a quarter, from each "
                "source, and twenty steps out, from six hours to five days ahead.",
                "At forecast time not everything is out yet. The last two steps of IMERG rain are missing, the "
                "dashed boxes; the snow map is the last one clear enough, at least two days old.",
                "If the network were trained with everything present, it would lean on data that are never there in "
                "the morning. So training hides them the same way, at random: one to three IMERG steps, snow one or "
                "two days older. The network learns to work with what it will really have.",
            ],
            "basi": [
                "<b>Lead time.</b> How far ahead the forecast is: +6 h is the first step, +120 h the fifth day.",
                "<b>Mask.</b> A channel that says whether a value is real or missing, so that a missing value set to "
                "zero is not read as a real zero.",
            ],
        },
        {
            "titolo": "7 \u00b7 Per forecast: 760 channels per regional cell, 339 per global cell, 212 per INCA pixel, "
            "one token per station",
            "tempo": "1.5 minutes",
            "schermo": "A stacked bar of the 760 regional channels by group with a two-column legend; below it the 339 "
            "global and the 212 INCA channels, and a row for the station tokens.",
            "dire": [
                "Every cell of the regional grid carries 760 numbers. Half of them are the weather itself: 18 fields "
                "at 21 times. Then how they change over 6, 18 and 54 hours; a correction that brings ECMWF's live "
                "analyses towards ERA5, for each cell, month and hour, with a channel that says where the input came "
                "from; wind speed; the rain and clouds seen by satellites, with their availability; satellite snow; "
                "the position of the sun at every input and output time; the terrain, position and time of year.",
                "The global grid carries 339 numbers per cell, INCA 212 per pixel, and each station is a token of its "
                "own with its position, altitude, network and readings.",
            ],
            "basi": [
                "<b>Why the correction.</b> Live analyses and the reanalysis differ: raw, in one Dolomites grid box on "
                "February mornings, the analysis ran 5.4 degrees colder than ERA5. The network learns from ERA5 but "
                "forecasts from analyses, so it gets the raw analysis and, beside it, the average difference.",
            ],
            "numeri": [
                "Regional channels (760): weather fields 378 (18 \u00d7 21); tendencies 54; IFS \u2192 ERA5 correction "
                "72; input provenance 1; wind speed 21; IMERG 21 + availability 21; clouds 21 + availability 21; "
                "satellite snow 2; surface constants 10; terrain 8; sun position 123 (3 \u00d7 41 times); time 4; "
                "latitude 2; longitude 1.",
                "Half of the training windows receive true IFS \u2212 ERA5 differences on all 18 fields, so that the "
                "network sees what the live analyses look like.",
            ],
        },
        {
            "titolo": "8 \u00b7 The data problem: scarce, imprecise and contradictory; radar and INCA rain are "
            "2.6\u00d7 apart at the same gauges",
            "tempo": "1.5 minutes",
            "schermo": "Three columns that build in one by one: scarce, imprecise, contradictory. Each has one big "
            "number and one short fact, all measured in this project; places and periods are in these notes.",
            "dire": [
                "Before the model, the honest part: the main limit of this project is the data. They are scarce, "
                "they are imprecise, and different sources contradict each other.",
                "Scarce. In the two months used to judge the design there were only 11 days with 10 millimetres of "
                "new snow, where my own rule asks for 15 before trusting a result. And no open product observes rain "
                "and snow separately at 1 kilometre; the open 1-km forecasts are kept for a day at most, so there is "
                "no history to learn from.",
                "Imprecise. Even the reanalysis, our best picture of the past, misses three valley thermometers in "
                "the Dolomites by 2.05 degrees on average in February and March: simply repeating yesterday's "
                "reading does better, 1.71. On snowy days it gives 12 millimetres of new-snow water where Trentino's "
                "snow fields measured 21.",
                "Contradictory. In one November week, at the same 56 rain gauges, the Civil Protection radar measured "
                "1.42 times their rain and INCA only 0.55 times: a factor 2.6 between two serious products. Over the "
                "Alps in winter, the snow depths of the live analysis and of the reanalysis correlate at only 0.08.",
                "So every choice is also a choice about which data to trust: the reanalysis to learn, the live "
                "analyses to forecast, and stations that no model has seen to judge.",
            ],
            "basi": [
                "<b>Rain gauge.</b> A station that collects and weighs the rain falling on it: the closest thing to "
                "the truth, but only at one point, and it catches less snow in strong wind.",
                "<b>Radar.</b> The Civil Protection's national mosaic estimates rain every 5 minutes at 1 km from "
                "radar echoes alone.",
            ],
            "numeri": [
                "New snow, validation window (February\u2013March 2026, 33 Meteotrentino fields): 11 independent days "
                "with at least 10 mm, against the 15 the evaluation rule requires.",
                "Three valley thermometers of the Dolomites (822\u2013902 m), February\u2013March 2026: ERA5 brought to "
                "the point MAE 2.05 \u00b0C (bias +0.81), 24-hour persistence of the station 1.71 \u00b0C.",
                "New snow, Meteotrentino fields since 2003 (78,972 field-days, correlation 0.74): on snowy days with "
                "measured density 21.3 mm observed against 12.0 mm in ERA5.",
                "Radar test, 15\u201321 November 2025, 56 ARPAV gauges, 1,560 six-hour pairs: radar (SRI) 1.42 times "
                "the gauges (correlation 0.88), INCA 0.55 times (0.74).",
                "Snow depth, IFS analysis against ERA5, December 2025\u2013January 2026, 45.5\u201347.5 N 10\u201313 E: "
                "correlation 0.08 (0.91 over the whole domain).",
            ],
            "domande": [
                (
                    "Why not simply use the radar for rain?",
                    "It follows the gauges well (correlation 0.88), but in the tested week it read about 40% more "
                    "rain than they did, more in rain (1.45) than in snow (1.21), the opposite of what gauge losses "
                    "in snow would cause. A correction calibrated on the gauges is a possible next step.",
                ),
            ],
        },
        {
            "titolo": "9 \u00b7 The model: one network reads all three grids with the same blocks",
            "tempo": "4 minutes (the core of the talk)",
            "schermo": "An animated schema with real inputs of 12 March 2026. Column 1: the global, regional and INCA "
            "inputs with their channel counts, the stations as dots. Column 2: the same fields as tokens, 4 by 4 "
            "averages. Column 3: the network, from the temporal mixer to the heads; each attention block lights up in "
            "turn while an 8 by 8 window slides over the regional tokens and lines reach a few distant tokens for the "
            "global step. Column 4: the outputs and a strip of 20 lead times that fills up. The lines are examples, "
            "not measured attention weights.",
            "dire": [
                "This is the heart of the project. On the left, the three inputs of one real moment: the globe at "
                "2 degrees, the regional grid at 0.25 degrees with the stations as dots, and INCA at 1 km.",
                "First a temporal mixer mixes the channels inside each group: the same field at different times, or "
                "two observed times; nothing crosses from one group to another.",
                "Then the patch embedding cuts each map into squares of 4 by 4 cells and turns each square into a "
                "token, a list of 256 numbers. The second column shows what that means: each token is the average of "
                "its 16 cells, here drawn as a coarser picture of the same field.",
                "Each token then looks at the stations, with an attention that fades with distance; it can also "
                "choose to look at none of them.",
                "Then four attention blocks, the same four for all three grids. In each block every token looks at "
                "its 8 by 8 neighbourhood, the square that slides across the map, and at a compressed summary of the "
                "whole map, the global step. The two views are added, a gate decides how much to let through, and a "
                "small feed-forward network refines each token. The windows shift by four tokens every other block "
                "so that information crosses the window borders.",
                "Finally the heads turn every token back into cells: for each of the 20 lead times, the expected "
                "temperature and its uncertainty, the probability and amount of rain, the snow fraction, the "
                "probability of 24-hour snow above 1, 10 and 20 mm, cloud cover and wind, and at 1 km temperature, "
                "dew point and wind. For temperature, cloud and wind the head only adds a change to the same hour of "
                "the last input day.",
                "About 13.9 million weights in all. In November the network had 10.6 million and only the regional "
                "grid; a separate version added INCA. Now the three grids share the blocks.",
            ],
            "basi": [
                "<b>Token.</b> A small square of the map summarised as a list of numbers. Working on 6,666 regional "
                "tokens instead of 104,661 cells is what makes attention affordable.",
                "<b>Attention, the idea in one sentence.</b> Each location asks a question (query), every other "
                "location offers a label (key) and some content (value); the network takes more content from the "
                "locations whose labels match the question best. Comparing every pair is expensive, so WindowGist "
                "compares each token with its 64 neighbours and with a pooled summary of the whole map.",
                "<b>Residual connection.</b> Each block adds its result to its input instead of replacing it, so the "
                "network can refine step by step and the error can flow back easily.",
                "<b>Gated attention, SwiGLU.</b> A learned valve after attention (Qiu et al., arXiv:2505.06708) and the "
                "feed-forward layer with a multiplicative gate, both standard in modern transformers.",
                "<b>Probabilistic outputs.</b> For temperature, cloud and wind the network predicts a mean and a "
                "variance (how sure it is). Rain is a hurdle model: first the probability that it rains, then how "
                "much if it does. Snow is the fraction of the precipitation that falls as snow.",
            ],
            "numeri": [
                "Embedding 256, 4 blocks, 8 heads, 8 \u00d7 8 windows shifted by half a window in the odd blocks; "
                "global branch on 4 \u00d7 4 pooled tokens; gated attention, SwiGLU, temporal mixer, station "
                "cross-attention, 1-km head. About 13.9 million weights.",
                "Tokens: regional 66 \u00d7 101 (261 \u00d7 401 cells), global 23 \u00d7 45 (91 \u00d7 180), INCA 43 "
                "\u00d7 51 (172 \u00d7 203 pixels). Inputs: 760, 339 and 212 channels, 1,501 station tokens.",
                "Design sources: Karlbauer et al., arXiv:2407.14129 (weather backbones compared at equal budget); Liu et "
                "al., arXiv:2103.14030 (Swin); Tu et al., arXiv:2204.01697 (MaxViT); Stormer, arXiv:2312.03876 (patch "
                "size); Qiu et al., arXiv:2505.06708 (gated attention); CMuon, arXiv:2608.02502.",
            ],
            "domande": [
                (
                    "Why not a U-Net or a graph network like GraphCast?",
                    "The U-Net family was the August starting "
                    "point and lost; the controlled comparison of Karlbauer et al. shows windowed transformers among the "
                    "best at short range for temperature. Graph networks shine on the whole sphere; our box is regional.",
                ),
                (
                    "Is the animation the real network at work?",
                    "The inputs are real; the network is drawn as a schema, and the lines of the global step are "
                    "examples. A version traced on the real weights will follow when the training has finished.",
                ),
            ],
        },
        {
            "titolo": "10 \u00b7 The test: each change had to win a paired test on months the model never saw, under a "
            "rule written before the run",
            "tempo": "2 minutes",
            "schermo": "Left: the decisions of the autumn with their intervals, kept in green, dropped in coral, open "
            "dots where the interval now crosses zero. Right: three method cards and one sentence on the gap between "
            "training and validation.",
            "dire": [
                "Testing a weather model has one golden rule: never let it see the future. So every model trains on "
                "the past and is judged on later months, with 7.5 days, thirty six-hour slots, left out in between.",
                "On the left, decisions taken this way in the autumn. Each row shows what changed, the metric that "
                "decided, its change in percent, negative meaning better, and the 95% interval. Two changes were "
                "kept: stations as individual tokens lowered the Dolomites rain Brier score by 1.27%, and winds and "
                "humidity aloft lowered the domain wind error by 0.97%. Four were dropped: extra regularisation, "
                "Dolomites snow +4.05%; weighted snow heads, +2.70%; fine-tuning on IFS inputs, snow above 1,700 m "
                "+7.4%; and INCA inside the 28-km grid at that time, which improved nothing and made the Dolomites "
                "rainfall 1.92% worse.",
                "The chart shows the intervals of the stricter method adopted on 5 December. With it, three of these "
                "differences are no longer significant, the open dots. Those decisions were taken earlier, under the "
                "interval of that time, and stand as taken.",
                "On the right, the three method rules: since 2 November the decision rule is written before each "
                "run; models are compared on the same forecasts, with 95% intervals over five-day blocks; and the "
                "noise is measured: the same recipe trained with another seed moved the validation loss by about "
                "0.7%, so smaller differences decide nothing.",
            ],
            "basi": [
                "<b>Bootstrap and jackknife.</b> To know whether a 1% difference is real, we look at how much it moves "
                "when the forecasts are resampled. Days go in blocks of five because weather on consecutive days is "
                "correlated. With only ten blocks the bootstrap interval comes out too narrow, so since 5 December "
                "each block is left out in turn and the spread, widened with Student's t, gives the interval.",
                "<b>Seed.</b> The random number that decides the initial weights and the order of the examples. Two "
                "runs with different seeds differ a little; that difference is the noise floor.",
            ],
            "numeri": numeri_delle_decisioni(leggi_media("decisioni.json")),
            "domande": [
                (
                    "Why so much care?",
                    "Because with one laptop each run costs days, so there are few runs; few "
                    "runs make it easy to fool oneself with noise.",
                ),
            ],
        },
        {
            "titolo": "11 \u00b7 The training: the new recipe is training now, on the laptop; it will be judged only "
            "when training ends",
            "tempo": "1 minute",
            "schermo": "Three numbers: epoch 8 of at most 200, the best validation loss so far (3.54, interim) and "
            "about 13.9 million weights; three cards on what changed since November; the date of the status.",
            "dire": [
                "Where things stand today, 21 December. The new recipe has been training on the laptop since 19 "
                "December. It has completed epoch 8 of at most 200; training stops by itself after 30 epochs "
                "without improvement.",
                "The best validation loss so far is 3.54, at epoch 7. That is an internal score, not an error in "
                "degrees, and an interim one: I will judge the recipe only when training has ended.",
                "Three things changed since November. The live analyses enter as they are, with the correction "
                "towards ERA5 beside them rather than applied. A global grid at 2 degrees brings the weather from "
                "beyond the western edge. And INCA is no longer a separate version: its 1-km grid goes through the "
                "same blocks as the other two.",
            ],
            "basi": [
                "<b>Epoch.</b> One round of training examples: here 1,024 random windows, then a score on the 200 "
                "validation forecasts.",
                "<b>Loss.</b> The single number that measures how wrong the forecast is: a weighted sum of the errors "
                "of all outputs, including how well the uncertainty fits. Lower is better; its value only compares "
                "epochs of the same recipe.",
            ],
            "numeri": [
                "Status on 21 December 2026: epoch 8 under way; validation loss by epoch 1\u20137: 5.167, 4.471, "
                "4.118, 3.896, 3.735, 3.621, 3.536; validation 2-m temperature MAE at epoch 7: 1.80 \u00b0C. Interim "
                "numbers of a run in progress, not a result.",
            ],
            "domande": [
                (
                    "Is it better than the November model?",
                    "It is too early to say: the comparison will be made when training ends, on forecasts neither "
                    "model was trained on.",
                ),
            ],
        },
        {
            "titolo": "12 \u00b7 The results so far: the November model, judged against ERA5 on two unseen years, cut "
            "the temperature error by 42% vs persistence",
            "tempo": "2 minutes",
            "schermo": "Three key numbers that build in one by one; temperature error by lead day; snow skill by lead "
            "day against ERA5 and against 37 Meteotrentino snow fields.",
            "dire": [
                "These are the results of the previous recipe, the November model, on the most honest test available. "
                "Two full years, October 2023 to September 2025, that the model scored here never saw: a copy trained "
                "only up to February 2023 produced 726 forecasts on them, and the period was opened once, on 23 "
                "November. The truth here is ERA5, on the grid, and so are the inputs.",
                "Temperature: averaged over five days and the whole domain, the error is 1.27 degrees, 42% lower than "
                "persistence (2.17) and 46% lower than climatology (2.35). On day one it is 0.71 degrees; on day five "
                "1.74. In the Dolomites the errors are higher, from 1.05 to 2.39 degrees, but the gain over the "
                "baselines is similar.",
                "Rain: the Brier score of rain occurrence is 18% better than climatology, 0.13 against 0.16 over the "
                "five days.",
                "Snow, the priority: for fresh snow above 1 mm in 24 hours the skill against climatology in the "
                "Dolomites is 0.58 on day one, 0.43 on day two, 0.24 on day three, and close to zero by day five. "
                "Against the real snow measurements of 37 Meteotrentino fields the skill on day one is 0.38.",
                "And the weak points: snow skill fades after day three, snow amounts are underestimated by about 5 mm "
                "on snowy days, and wind is already worse than climatology on day three.",
            ],
            "basi": [
                "<b>MAE</b> (mean absolute error): the average size of the error, in degrees for temperature.",
                "<b>Climatology</b>: the average weather for that place, month and hour. A forecast worse than "
                "climatology adds nothing.",
                "<b>Brier score</b>: the error of a probability forecast; 0 is perfect. <b>Skill score</b>: "
                "1 \u2212 score / score of a reference. 1 is perfect, 0 is no better than the reference, negative is "
                "worse.",
            ],
            "numeri": [
                "Whole domain, all lead times: temperature MAE WindowGist 1.27 \u00b0C, persistence 2.17, climatology 2.35; "
                "\u221241.6% [\u221242.4; \u221240.9] vs persistence, \u221246.08% [\u221247.08; \u221245.05] vs "
                "climatology. Rain occurrence Brier 0.1270, persistence 0.2810, climatology 0.1555: \u221254.8% vs "
                "persistence, \u221218.4% [\u221218.8; \u221217.9] vs climatology. Wind +13.0% vs climatology, worse "
                "from day three (2.18 against 1.79 m/s).",
                "Dolomites, temperature MAE per day: 1.05, 1.38, 1.71, 2.09, 2.39 \u00b0C (persistence 1.97 \u2192 3.38).",
                "Snow \u2265 1 / 10 / 20 mm, Dolomites, day 1 BSS vs climatology: 0.58 / 0.44 / 0.42. Meteotrentino "
                "fields \u2265 1 mm (37 fields with readings): WindowGist 0.38, 0.26, 0.11, \u22120.01, \u22120.07 by "
                "day; ERA5 counted as yes or no on the same pairs 0.26 on day one, about 0.42 turned into a probability "
                "(an estimate that flatters ERA5). Snowy days at the fields: water-equivalent bias \u22124.9 mm.",
                "Source: the single evaluation of the two held-out years, 23/11/2026; its per-day series are saved with "
                "the slides.",
            ],
        },
        {
            "titolo": "13 \u00b7 Against the professionals: across the stations of the Eastern Alps, WindowGist matched "
            "ECMWF's IFS on day 1, then IFS pulled ahead",
            "tempo": "1.5 minutes",
            "schermo": f"The November model against ECMWF IFS on {giorni} days it never saw ({periodo} 2026) at the "
            "stations of the Eastern Alps; on the right three numbers (negative = WindowGist better).",
            "dire": [
                "The question everybody asks: is it better than the professionals? The reference is ECMWF IFS, the "
                "European Centre's physical model, run on a supercomputer and widely considered the best global "
                f"model. I ran the November model, exactly as it ran every morning, on the {giorni} days from "
                f"{periodo}, and compared both with what the stations measured. The honest answer is: not yet.",
                *confronto_testi["ampio_dire"],
                f"Two cautions. These are {giorni} days of autumn, not a whole winter; and these forecasts were "
                "computed afterwards from archived inputs. The real verdict needs a live test.",
            ],
            "numeri": confronto_testi["ampio_numeri"],
            "basi": [
                "<b>Fair comparison.</b> Same days, same stations, same lead times, same altitude correction "
                "(interpolation to the station and a temperature gradient of \u22120.56 \u00b0C per 100 m, after Rolland "
                "2003), and the same 5-day blocks and 95% intervals.",
                "<b>Correlated days.</b> Forecasts issued on neighbouring days meet the same weather, so their errors "
                "rise and fall together. Blocks of ten days instead of five allow for it better and give a wider, "
                "more honest interval.",
            ],
            "domande": [
                (
                    "Why IFS and not other services?",
                    "Because it is the reference model of the professionals and the "
                    "only one whose past forecasts I archived; many commercial apps are built on top of it.",
                ),
            ],
        },
        {
            "titolo": "14 \u00b7 A finer lens: with INCA at 1 km, the day-1 temperature error at 67 independent stations "
            "fell 15% below the 28-km forecast",
            "tempo": "1.5 minutes",
            "schermo": "Left: the 2-m temperature error by forecast day at 67 ARPAV stations that INCA does not use, "
            "1 km with INCA against the 28-km point forecast. Right: the day-1 change with its interval and one "
            "sentence on IFS. Below: where the gain comes from, and how INCA enters the new recipe.",
            "dire": [
                "INCA is the 1-km analysis that GeoSphere Austria produces every hour from stations, radar and "
                "satellites. In November a separate version of WindowGist read it and wrote temperature, dew point "
                "and wind at 1 km.",
                "Against 67 ARPAV stations, which INCA does not use, over the 200 validation forecasts, the 1-km "
                "temperature error was 15% lower than the 28-km point forecast on day one and 11% on day two. On day "
                "three it was 8% lower, but with the stricter interval adopted on 5 December that is no longer "
                "significant; on days four and five the difference is within the noise.",
                "Against IFS, tested once on 80 spring and summer forecasts at the same stations: 2.05 degrees over "
                "five days, IFS 1.80. A third version that also read the IFS forecasts got 1.87: ahead of IFS on days "
                "one and two, behind on days four and five.",
                "The gain comes from INCA as a starting point: with ERA5 inputs the two are equal. In the new recipe "
                "INCA is part of the same network.",
            ],
            "basi": [
                "<b>Independent stations.</b> Stations that the analysis does not use: only they can judge it fairly. "
                "Austrian and South Tyrolean stations enter INCA, so their scores (about \u221225% on day one) flatter "
                "the 1-km outputs.",
            ],
            "numeri": [
                *numeri_errore_1km(leggi_media("innesto_errore_per_giorno.json")),
                "Against IFS, one test under a rule written before its result: 80 forecasts started at 00 UTC from 15 April "
                "to 3 July 2026; 67 ARPAV stations; temperature MAE days 1\u20135: 1.87 \u00b0C for the version that also "
                "reads the IFS forecasts, 2.05 for the version with INCA, 1.80 for IFS: \u22129.0% [\u221213.2, \u22124.7] "
                "against the version with INCA, +3.7% [\u22127.8, +16.5] against IFS.",
            ],
            "domande": [
                (
                    "Why not use INCA directly?",
                    "INCA describes the present and the next few hours; it does not forecast five days ahead. "
                    "WindowGist learns to carry the INCA state forward, together with the large scale it already forecasts.",
                ),
            ],
        },
        {
            "titolo": "15 \u00b7 What's next: a laptop runs a useful regional forecaster; local data, not a bigger "
            "network, are now the lever",
            "tempo": "1 minute",
            "schermo": "Three lessons on the left, two next steps on the right, and the live test as a closing strip; "
            "the cards build in one by one.",
            "dire": [
                "Three lessons. A laptop can train and run a useful regional model, and the network now reads three "
                "grids at once. It clearly beat the simple baselines over two unseen years, but not yet the "
                "professionals: at real stations ECMWF IFS stayed ahead after the first day. And the data are the "
                "main limit: few stations in the high valleys, sources that disagree on rain and snow.",
                "Next: judge the new recipe when its training ends, on forecasts it never saw. A statistical "
                "correction of IFS at the stations already cut the temperature error of raw IFS by 34.5% over fifteen "
                "unseen months; much of that gain is calibration.",
                "Above all, prove it live: the live test restarts with the new recipe, every forecast issued before "
                "the weather happens and judged against stations and IFS.",
                "Thank you. I am happy to take questions.",
            ],
            "basi": [
                "<b>Prospective verification.</b> Judging a frozen model on forecasts issued before the weather "
                "happens. It is the strongest possible test, because nothing can be adjusted after the fact.",
            ],
            "domande": [
                (
                    "What happened to the live test of December?",
                    "It was closed without verified forecasts; the next one starts with the new recipe, after its "
                    "verdict.",
                ),
                (
                    "What would you do with ten times the compute?",
                    "Several seeds as an ensemble for honest "
                    "uncertainty, the seven-day horizon and a wider domain, and a CRPS loss for calibrated spreads.",
                ),
            ],
        },
    ]


STILE = """
@page { size: A4; margin: 2cm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; color: #1C1B19; line-height: 1.35;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
img, table { page-break-inside: avoid; }
h1 { font-family: 'Segoe UI Semibold', 'Segoe UI', Arial; font-size: 22pt; color: #1C1B19; margin: 0 0 6pt 0; }
h2 { font-family: 'Segoe UI Semibold', 'Segoe UI', Arial; font-size: 15pt; color: #1C1B19; margin: 14pt 0 4pt 0;
     page-break-before: always; }
h3 { font-family: 'Segoe UI Semibold', 'Segoe UI', Arial; font-size: 11.5pt; color: #C3412B; margin: 10pt 0 3pt 0; }
p { margin: 0 0 5pt 0; }
.meta { color: #67645E; font-size: 9.5pt; }
.box { border: 1px solid #A6CFCC; background: #EDF6F5; margin: 6pt 0 6pt 0; }
.boxnum { border: 1px solid #F4C2B8; background: #FDF1EE; margin: 6pt 0 6pt 0; }
.box td, .boxnum td { padding: 6pt 9pt 3pt 9pt; }
.boxtitle { font-family: 'Segoe UI Semibold', 'Segoe UI', Arial; color: #0F7C77; margin-bottom: 3pt; }
.q { font-family: 'Segoe UI Semibold', 'Segoe UI', Arial; }
"""


def html(sezioni_note: list[dict]) -> str:
    parti = [
        "<html><head><meta charset='utf-8'><title>WindowGist - speaker notes</title>"
        f"<style>{STILE}</style></head><body>",
        "<h1>Deep Weather Forecasting \u00b7 WindowGist</h1>",
        f"<p class='meta'>Speaker notes for the {len(sezioni_note)}-slide presentation \u00b7 Gabriele Laguna \u00b7 December 2026</p>",
        "<h3>How to use these notes</h3>",
        "<p>Each slide has: what is on screen, what to say (a script you can read or paraphrase), the basics to "
        "explain to people outside AI and meteorology, the key numbers with their source, and likely questions. "
        "The talk takes about 25 minutes; slide 9, the network, is the core and deserves the most time. "
        "The slides carry few words on purpose: the explanation is here. Each slide title is a full sentence "
        "with the message, and the picture below it is the evidence.</p>",
        "<h3>How the slides move</h3>",
        "<p>Every slide enters with a Morph transition: the section label, the title and the progress bar at the "
        "bottom glide into place. Cards and key numbers then build in by themselves, one after the other: one "
        "click per slide is enough.</p>",
        "<h3>The story in one paragraph</h3>",
        "<p>WindowGist is a neural network that forecasts the weather five days ahead, every six hours, for the "
        "Europe-Atlantic domain with the Dolomites and their snow as the priority. It learns from 24 years of ERA5, "
        "forecasts only from data available at forecast time and runs on a laptop. Most of the work is the data: "
        "eight public sources on three grids, global at 2 degrees, regional at 0.25 degrees and INCA at 1 km, plus "
        "1,501 stations, each with its history and its live delay, and data that are scarce, imprecise and "
        "contradictory. One network reads the three grids with the same attention blocks; the current recipe is "
        "training now and will be judged only when training ends. The previous recipe, the November model, cut the "
        "temperature error by 42% against persistence on two unseen years, matched ECMWF IFS on the first day at 423 "
        "stations of the Eastern Alps before IFS pulled ahead, and with INCA at 1 km lowered the day-1 temperature "
        "error at independent stations by 15%.</p>",
    ]
    for numero, sezione in enumerate(sezioni_note, start=1):
        parti.append(f"<h2>{escape(sezione['titolo'])}</h2>")
        parti.append(f"<p class='meta'>Suggested time: {escape(sezione['tempo'])}</p>")
        anteprima = ANTEPRIME / f"slide_{numero:02d}.png"
        if anteprima.exists():
            parti.append(f"<p><img src='{anteprima.name}' width='600'></p>")
        parti.append(f"<h3>On screen</h3><p>{escape(sezione['schermo'])}</p>")
        parti.append(
            "<h3>What to say</h3>"
            + "".join(f"<p>{escape(testo)}</p>" for testo in sezione["dire"] if testo)
        )
        parti.append(blocco("Basics for the audience", sezione["basi"]))
        if sezione.get("numeri"):
            parti.append(
                blocco(
                    "Numbers and sources", [escape(riga) for riga in sezione["numeri"]], "boxnum"
                )
            )
        if sezione.get("domande"):
            parti.append(
                "<h3>If asked</h3>"
                + "".join(
                    f"<p><span class='q'>{escape(domanda)}</span> {escape(risposta)}</p>"
                    for domanda, risposta in sezione["domande"]
                )
            )
    parti.append("</body></html>")
    return "".join(parti)


def main() -> None:
    ANTEPRIME.mkdir(parents=True, exist_ok=True)
    USCITA_HTML.write_text(html(sezioni(confronto())), encoding="utf-8")
    print(USCITA_HTML)


if __name__ == "__main__":
    main()
