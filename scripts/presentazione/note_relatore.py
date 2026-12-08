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
    """Numeri della diapositiva 7 da `decisioni.json`: intervallo di oggi e quello del giudizio."""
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
    """Numeri della diapositiva 13 sull'errore a 1 km alle stazioni ARPAV, dal JSON della figura."""
    significativi = giorni_significativi(*zip(*dati["intervallo_pct"], strict=True))
    persi = [
        giorno
        for giorno, ora, allora in zip(
            dati["giorni"], dati["esclude_zero"], dati["esclude_zero_al_giudizio"], strict=True
        )
        if allora and not ora
    ]
    vigo, era5 = dati["controlli"]["entro_10_km_da_vigo"], dati["controlli"]["ingressi_era5"]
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
        f"Within 10 km of Vigo ({vigo['stazioni']} stations): {segnato(vigo['variazione_pct'][0])}% "
        f"{tra_parentesi(vigo['intervallo_pct'][0])} on day one; INCA itself is 1.07 \u00b0C too warm there. "
        "With ERA5 inputs the 1-km outputs and the frozen model's forecast are equal at the ARPAV stations "
        f"({segnato(era5['variazione_pct'][0])}% {tra_parentesi(era5['intervallo_pct'][0])} on day one).",
    ]


def testi_confronto(numeri: dict) -> dict[str, list[str]]:
    """Cosa dire e numeri delle slide 11 (Alpi orientali) e 12 (Vigo), dal JSON di `confronto_ifs.py`."""
    if not numeri:
        vuoto = ["(run scripts/presentazione/confronto_ifs.py to fill in this part)"]
        return {"ampio_dire": vuoto, "vigo_dire": vuoto, "ampio_numeri": [], "vigo_numeri": []}
    a_t, a_p = numeri["ampio"]["t2m_mae"], numeri["ampio"]["pioggia_brier"]
    v_t, v_p = numeri["vigo"]["t2m_mae"], numeri["vigo"]["pioggia_brier"]
    lunghi_t, lunghi_p = (misura["complessiva_ic" + SUFFISSO_LUNGHI] for misura in (a_t, a_p))
    blocchi = numeri["blocchi_degli_intervalli"]
    stazioni = numeri["stazioni_riquadro"]
    reti = ", ".join(
        f"{NOMI_RETI.get(nome, nome)} {numero}" for nome, numero in numeri["reti"].items()
    )
    ampio_dire = [
        f"First the wide view: the {stazioni} stations of the Eastern Alps. On day one WindowGist is on par with IFS for "
        f"temperature ({a_t['H_contro_IFS_pct'][0]:+.0f}%) and for the occurrence of rain "
        f"({a_p['H_contro_IFS_pct'][0]:+.0f}%). From day two IFS pulls ahead on average: the temperature error of WindowGist is "
        f"{a_t['H_contro_IFS_pct'][1]:+.0f}% higher on day two and {a_t['H_contro_IFS_pct'][4]:+.0f}% higher on day "
        f"five, {a_t['complessiva_pct']:+.0f}% over the five days.",
        f"With five-day blocks the 95% interval runs from {a_t['complessiva_ic'][0]:+.0f}% to "
        f"{a_t['complessiva_ic'][1]:+.0f}%; with ten-day blocks, which allow for errors correlated across "
        f"neighbouring days, from {lunghi_t[0]:+.0f}% to {lunghi_t[1]:+.0f}%: for temperature IFS is ahead, "
        "but not significantly.",
        f"For the occurrence of rain IFS is better over the five days ({a_p['complessiva_pct']:+.0f}%, interval "
        f"{a_p['complessiva_ic'][0]:+.0f}% to {a_p['complessiva_ic'][1]:+.0f}%; with ten-day blocks "
        f"{lunghi_p[0]:+.0f}% to {lunghi_p[1]:+.0f}%), although its single rain amount counts "
        "only as yes or no in the Brier score, while WindowGist gives a probability.",
        "What WindowGist already does well: a 10.6-million-weight network on a laptop, run in under two minutes, matches the "
        "best physical model on the first day over a whole mountain region.",
    ]
    vigo_dire = [
        f"Then the close-up: the three valley stations around Vigo. On average IFS is ahead for "
        f"temperature, from {v_t['H_contro_IFS_pct'][0]:+.0f}% on day one to {v_t['H_contro_IFS_pct'][4]:+.0f}% on "
        f"day five and {v_t['complessiva_pct']:+.0f}% over the five days, but with only three stations the 95% interval "
        f"goes from {v_t['complessiva_ic'][0]:+.0f}% to {v_t['complessiva_ic'][1]:+.0f}%, and the lead moves with the "
        "weather: WindowGist's temperature error was 47% higher than IFS's from 6 October to 19 November and 30% lower "
        "in the cold days from 20 to "
        "27 November, on only 8 forecasts, too few for an interval. WindowGist is about as good as simply repeating the "
        "station's own last day. For rain the difference between the two is not significant "
        f"({v_p['complessiva_pct']:+.0f}%, interval {v_p['complessiva_ic'][0]:+.0f}% to "
        f"{v_p['complessiva_ic'][1]:+.0f}%), and the stations' own rain climatology beats WindowGist on all five days "
        "and IFS on four: at these three stations, this autumn, neither model has skill for rain over climatology.",
        "Why? IFS solves the physics on a grid of about 9 km and assimilates millions of observations every day. "
        "WindowGist learned from ERA5 at 0.25 degrees, so it inherits the error of ERA5 itself in the valleys, and in real "
        "time its inputs are IFS analyses corrected only on average: at the Vigo cell, on winter nights, they "
        "remain 2 to 4 degrees colder than ERA5. These are exactly the weak points the next steps address: a "
        "correction learned on the stations, and an input correction that depends on the weather regime.",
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
        "the frozen live chain on archived inputs, IFS from the archived open-data steps; pairing as in the live-test "
        "verification, with the station truth of that time: at the ARPAV stations, which publish hourly means, the "
        "mean of the hour ending at the forecast time (since 6 December the live test takes the mean of the two hours "
        "around it at ARPAV and MeteoSwiss stations, decided before any test: in spring and summer the hour before ran "
        "0.9 \u00b0C colder at 06 UTC and 0.8 \u00b0C warmer at 18 UTC); 95% jackknife-t intervals (the stricter "
        f"method adopted on 5 December) over 5-day blocks ({blocchi['blocchi']} blocks).",
        "Adjacent 5-day blocks are correlated (lag-1 correlation +0.26 for the temperature, measured in a review of "
        "5 December), so a difference counts as clear only if its interval also excludes zero "
        f"with 10-day blocks ({blocchi['blocchi_lunghi']} blocks; the live test will use them too). Days 1-5 with "
        f"10-day blocks: temperature {tra_parentesi(lunghi_t)}, rain occurrence {tra_parentesi(lunghi_p)}. Single "
        "days whose interval excludes zero with 5-day blocks: temperature "
        f"{giorni_a_parole(giorni_significativi(*a_t['H_contro_IFS_ic']))}, rain occurrence "
        f"{giorni_a_parole(giorni_significativi(*a_p['H_contro_IFS_ic']))}; with 10-day blocks too: temperature "
        f"{giorni_a_parole(giorni_netti(a_t))}, rain occurrence {giorni_a_parole(giorni_netti(a_p))}.",
    ]
    vigo_numeri = [
        f"Around Vigo (Auronzo, Santo Stefano di Cadore, Domegge di Cadore), temperature MAE by day (\u00b0C): WindowGist "
        f"{per_giorno(v_t['per_modello']['H'])}; IFS {per_giorno(v_t['per_modello']['IFS'])}; persistence "
        f"{per_giorno(v_t['per_modello']['persistenza'])}; station climatology "
        f"{per_giorno(v_t['per_modello']['climatologia'])}.",
        f"Rain occurrence Brier by day: WindowGist {per_giorno(v_p['per_modello']['H'], 3)}; IFS "
        f"{per_giorno(v_p['per_modello']['IFS'], 3)}; station climatology "
        f"{per_giorno(v_p['per_modello']['climatologia'], 3)} (station climatology beats WindowGist on all five days "
        "and IFS on four).",
        "Sub-periods, temperature over days 1-5 against IFS: 6 October to 19 November (45 forecasts) +46.5% [+16.5, "
        "+84.3]; 20 to 27 November (8 forecasts, two 5-day blocks: too few for an interval) \u221230% "
        "(the same comparison run on each period, 5 December).",
        "Single days against IFS whose interval excludes zero with 5-day blocks: "
        + (
            "; ".join(
                f"{nome} on day {giorno} ({misura['H_contro_IFS_pct'][giorno - 1]:+.0f}% "
                f"[{misura['H_contro_IFS_ic'][0][giorno - 1]:+.0f}, "
                f"{misura['H_contro_IFS_ic'][1][giorno - 1]:+.0f}], in favour of "
                f"{'IFS' if misura['H_contro_IFS_pct'][giorno - 1] > 0 else 'WindowGist'})"
                for nome, misura in (("temperature", v_t), ("rain occurrence", v_p))
                for giorno in giorni_significativi(*misura["H_contro_IFS_ic"])
            )
            or "none"
        )
        + "; with 10-day blocks too: "
        + (
            ", ".join(
                f"{nome} on day {giorno}"
                for nome, misura in (("temperature", v_t), ("rain occurrence", v_p))
                for giorno in giorni_netti(misura)
            )
            or "none"
        )
        + (
            ". Rain occurrence on day 3 excluded zero with the bootstrap interval used until 5 December "
            "([+4, +127]), not with the stricter one adopted then"
            if 3 not in giorni_significativi(*v_p["H_contro_IFS_ic"])
            else ""
        )
        + "; over days 1-5 neither interval excludes zero.",
    ]
    return {
        "ampio_dire": ampio_dire,
        "vigo_dire": vigo_dire,
        "ampio_numeri": ampio_numeri,
        "vigo_numeri": vigo_numeri,
    }


def sezioni(numeri: dict) -> list[dict]:
    confronto_testi = testi_confronto(numeri)
    periodo, giorni = testo_periodo(numeri), numeri.get("emissioni", 0)
    return [
        {
            "titolo": "1 \u00b7 Cover: Deep Weather Forecasting, WindowGist",
            "tempo": "1 minute",
            "schermo": "Real Meteosat clouds, with their shadows, moving over Europe from 23 November to 2 December 2026; "
            "the red dot, labelled Vigo di Cadore, marks the village, and a thin bar under the caption runs once per "
            "loop. The title sits on a light veil.",
            "dire": [
                "Good morning. Look at the clouds behind me: ten days of real satellite data over Europe. Somewhere "
                "under them, the red dot, is a village in the Dolomites where the forecast that matters is how much "
                "snow will fall tomorrow.",
                "In the next twenty-five minutes I will tell the story of WindowGist: a neural network that I "
                "designed, trained and now run every day to forecast the weather for five days, with one obsession: "
                "snow in a small part of the Dolomites around Vigo di Cadore.",
                "The talk follows the order in which the work was done: the problem, the idea, the data, the "
                "bets, how I tested them, the network that won, how it learned, and how it compares with the "
                "professional forecasts.",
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
                    "No. It is a personal research project, with the frozen model under a "
                    "live test until April 2027 before any claim is made.",
                ),
            ],
        },
        {
            "titolo": "2 \u00b7 The problem: on the 28-km grid of ERA5, Vigo is one box that sits 500 m above the village",
            "tempo": "1.5 minutes",
            "schermo": "The cover map shrinks into this slide (Morph). Left: the 28-km grid over the Alps, zooming in two "
            "steps to the cell that contains Vigo, which ends as one flat value. Right: the same area in the 30 m "
            "Copernicus relief. Below: a west-east profile through Vigo, with the cell's model height as a coral line "
            "and the village as a teal dot. On the right of the slide the two altitudes, 951 m and 1,463 m, build in one "
            "after the other.",
            "dire": [
                "ERA5, the reanalysis this network learns from, comes on a grid of 0.25 degrees: boxes about 28 km from "
                "north to south and 19 km from west to east at this latitude. ECMWF's own model, IFS, computes at about "
                "9 km, but the open IFS data archived here, including the analyses WindowGist reads every morning, are "
                "on the same 0.25-degree grid.",
                "Watch the left map. Over the Alps the grid is a mosaic of flat boxes, and the box that contains Vigo "
                "stays one flat value however close we get. On the right is the same area in 30-metre relief: valleys "
                "and peaks. Below, a cut from west to east through Vigo: the coral line is the height the model gives "
                "to the whole box, the teal dot is the village, on the valley floor.",
                "Vigo di Cadore sits on a valley floor at 951 metres. The box that contains it has an average altitude "
                "of 1,463 metres. A forecast for the box is therefore a forecast for a place five hundred metres "
                "higher than the village. Temperature, and whether precipitation falls as rain or snow, depend "
                "strongly on altitude.",
                "In winter the question people ask is: how much fresh snow in the next 24 hours? We measure it in "
                "millimetres of water and use three thresholds: 1, 10 and 20 mm.",
                "So the goal is precise: a better five-day forecast for one small mountain area, every day, with "
                "snow as the priority.",
            ],
            "basi": [
                "<b>Grid and resolution.</b> A model does not see a continuous world: it stores one value per box. "
                "Anything smaller than a box, such as a valley, is averaged away.",
                "<b>Snow water equivalent (SWE).</b> Snow is measured by the water it contains. As a rule of thumb "
                "1 mm of water is about 1 cm of fresh snow, but the ratio changes with the density of the snow.",
            ],
            "domande": [
                (
                    "Why not simply use a finer grid?",
                    "Because the training data (ERA5) come at 0.25 degrees, the real-time analyses used here are on "
                    "the same grid, and a finer grid multiplies the cost on a laptop. The altitude difference is "
                    "handled afterwards, at the point, with a temperature correction; around Vigo the network also "
                    "reads INCA at 1 km and writes 1-km outputs (slide 13).",
                ),
            ],
        },
        {
            "titolo": "3 \u00b7 The idea: WindowGist learns from 24 years of history and forecasts every morning "
            "from live data",
            "tempo": "1.5 minutes",
            "schermo": "Three cards on the left: 24 years of ERA5 to learn, WindowGist in the middle, live data to "
            "forecast, INCA at 1 km included; the right half is today's live forecast for Vigo; the laptop in one "
            "line below.",
            "dire": [
                "The idea fits on one picture. On the left, two kinds of input. To learn, the network sees ERA5, "
                "the European reanalysis: a reconstruction of the weather every 6 hours from 2002 to July 2026, "
                "35,912 snapshots of the atmosphere; the frozen network learned from those up to January 2026.",
                "To forecast, every day, it may only use data available at forecast time: the ECMWF analyses, rain seen "
                "by NASA satellites, clouds seen by Meteosat, snow seen by satellite, 1,470 weather stations and INCA, "
                "the 1-km analysis of GeoSphere Austria. Nothing else, and in particular no forecast made by other "
                "models.",
                "In the middle, WindowGist: a neural network with 10.6 million adjustable numbers. It reads the last "
                "five days and writes the next five, every six hours, for each 28-km cell of the map, in under two "
                "minutes.",
                "On the right, the output that matters here: this morning's live forecast for Vigo, corrected for the "
                "real altitude: temperature with its spread, and the chance of at least 1 mm of fresh snow on each day.",
                "And underneath, the constraint that shaped every decision: one ordinary laptop, with the GPU "
                "built into the processor and sharing its memory with everything else. One training epoch takes "
                "about 55 minutes; reaching the frozen model took 42 hours.",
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
                "<b>GPU.</b> A processor that performs thousands of multiplications in parallel. Training on the "
                "GPU built into the laptop's processor made one training step about 11 times faster than on the CPU "
                "(0.83 s against 9.24 s in the 1 October measurement).",
            ],
            "domande": [
                (
                    "Why not a cloud GPU?",
                    "The project is deliberately built to run on what I have; the cost of every "
                    "experiment was measured in laptop hours. More compute is the first item of the plans.",
                ),
            ],
        },
        {
            "titolo": "4 \u00b7 The data: eight public layers, six of them live, enter WindowGist as one grid, 1,470 "
            "station points and INCA at 1 km",
            "tempo": "1.5 minutes",
            "schermo": "Eight real data layers of 12 March 2026 00 UTC over the Alps drop onto a stack, the live ones "
            "labelled with their measured delays (none yet for the satellite snow and INCA): the six grid layers merge "
            "into one input (ERA5 only in training), the stations and INCA stay separate inputs. On the right, three "
            "sources deliberately left "
            "out.",
            "dire": [
                "This animation shows the same moment, 12 March 2026 at midnight, seen by eight sources, all real.",
                "From the bottom: the terrain and other fixed fields; the ERA5 temperature, in grey because it "
                "arrives about five days late and serves only for training; the same temperature from the ECMWF "
                "analysis, which replaces ERA5 in real time, 6 to 11 hours late; the rain observed by the NASA IMERG "
                "satellites, about 15 hours late; the Meteosat cloud mask, about 15 minutes late; the snow cover seen "
                "by NASA satellites, dark where clouds hide the ground; and 1,470 stations from the German, Austrian, "
                "Swiss, South Tyrolean and Venetian services, within the hour. On top, the finest: INCA, the 1-km "
                "analysis of GeoSphere Austria, over the Dolomites.",
                "At the end the grid layers merge, ERA5 in training and the ECMWF analysis in its place in daily use: for "
                "each forecast the network receives one block of numbers, "
                "687 values for each of the 104,661 cells. The stations stay apart, as 1,470 separate points, and so "
                "does INCA: 212 more channels on its 1-km pixels.",
                "On the right, what I decided not to feed the network. ERA5 arrives too late. Forecasts of other "
                "models are excluded on purpose: WindowGist must beat IFS, not copy it. The Meteotrentino snow fields are "
                "kept as an independent judge of snow, and the regional reanalysis CERRA is kept for a later "
                "downscaling step.",
            ],
            "basi": [
                "<b>Channels.</b> Each kind of information is one layer of numbers over the grid, like the colour "
                "channels of a photograph. The 687 channels are: 18 weather variables at 21 times (378), their "
                "changes over 6, 18 and 54 hours (54), wind speed (21), satellite rain and clouds with their "
                "availability (84), satellite snow (2), fixed fields of the terrain (18), position and time of year "
                "(7) and the position of the sun at the 41 input and output times (123).",
                "<b>Normalisation.</b> Every channel is rescaled to mean 0 and standard deviation 1, so that "
                "pressure in pascals and humidity in kg/kg weigh the same at the start.",
                "<b>Missing data.</b> When a satellite image is missing, an availability channel says so; during "
                "training up to half of the stations are switched off at random so that the network does not depend on "
                "any single one.",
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
            "titolo": "5 \u00b7 The data problem: scarce, imprecise and contradictory; radar and INCA rain are "
            "2.6\u00d7 apart at the same gauges",
            "tempo": "1.5 minutes",
            "schermo": "Three columns that build in one by one: scarce, imprecise, contradictory. Each has one big "
            "number and one short fact, all measured in this project; places and periods are in these notes.",
            "dire": [
                "Before the model, the honest part: the main limit of this project is the data. They are scarce, "
                "they are imprecise, and different sources contradict each other.",
                "Scarce. Of the 1,470 stations the network reads, only four lie within 10 kilometres of Vigo. In the "
                "two months used to judge the design there were only 11 days with 10 millimetres of new snow, where "
                "my own rule asks for 15 before trusting a result. And no open product observes rain and snow "
                "separately at 1 kilometre; the open 1-km forecasts are kept for a day at most, so there is no "
                "history to learn from.",
                "Imprecise. Even the reanalysis, our best picture of the past, misses Vigo's three valley "
                "thermometers by 2.05 degrees on average in February and March: simply repeating yesterday's reading "
                "does better, 1.71. On snowy days it gives 12 millimetres of new-snow water where Trentino's snow "
                "fields measured 21. And the live analyses, the ones we must use every morning, ran 1.9 degrees too "
                "cold at 82 stations near Vigo from February to April.",
                "Contradictory. In one November week, at the same 56 rain gauges, the Civil Protection radar measured "
                "1.42 times their rain and INCA only 0.55 times: a factor 2.6 between two serious products. At Vigo's "
                "cell, on February mornings, ECMWF's live analysis was on average 5.4 degrees colder than its own "
                "reanalysis, before any correction; over the Alps in winter their snow depths correlate at only 0.08.",
                "So every choice that follows is also a choice about which data to trust: the reanalysis to learn, "
                "the live analyses to forecast, and stations that no model has seen to judge.",
            ],
            "basi": [
                "<b>Reanalysis (ERA5).</b> ECMWF's reconstruction of the past atmosphere, consistent over decades, "
                "on a 28-km grid and about five days late.",
                "<b>Analysis.</b> The best estimate of the present state of the atmosphere, available in real time "
                "(IFS for the whole grid, INCA at 1 km).",
                "<b>Rain gauge.</b> A station that collects and weighs the rain falling on it: the closest thing to "
                "the truth, but only at one point, and it catches less snow in strong wind.",
                "<b>Radar.</b> The Civil Protection's national mosaic estimates rain every 5 minutes at 1 km from "
                "radar echoes alone.",
            ],
            "numeri": [
                "Stations within 10 km of Vigo, all networks: Domegge di Cadore (6.5 km), Auronzo (7.2), Sella "
                "Ciampigotto (8.7), Santo Stefano di Cadore (8.8); 14 within 20 km.",
                "New snow, validation window (February\u2013March 2026, 33 Meteotrentino fields): 11 independent days "
                "with at least 10 mm, against the 15 the evaluation rule requires.",
                "Valley thermometers Domegge, Auronzo, Santo Stefano (822\u2013902 m), February\u2013March 2026: ERA5 "
                "brought to the point MAE 2.05 \u00b0C (bias +0.81), 24-hour persistence of the station 1.71 \u00b0C, "
                "WindowGist at +24 h 2.01 \u00b0C.",
                "New snow, Meteotrentino fields since 2003 (78,972 field-days, correlation 0.74): on snowy days with "
                "measured density 21.3 mm observed against 12.0 mm in ERA5.",
                "82 stations within 60 km of Vigo, February\u2013April 2026: ERA5 MAE 1.65 \u00b0C (bias +0.12), raw "
                "IFS analysis 2.54 \u00b0C (bias \u22121.91).",
                "Radar test, 15\u201321 November 2025, 56 ARPAV gauges, 1,560 six-hour pairs: radar (SRI) 1.42 times "
                "the gauges (correlation 0.88), INCA 0.55 times (0.74).",
                "Vigo cell, IFS analysis minus ERA5 at 06 UTC, monthly means before correction: \u22123.7 (December), "
                "\u22122.3 (January), \u22125.4 (February), \u22123.7 (March) \u00b0C.",
                "Snow depth, IFS analysis against ERA5, December 2025\u2013January 2026, 45.5\u201347.5 N 10\u201313 E: "
                "correlation 0.08 (0.91 over the whole domain).",
            ],
            "domande": [
                (
                    "Isn't the network the real problem?",
                    "Partly: its uncertainty is too narrow on the first day and snow skill fades after day three. "
                    "But at Vigo's valley stations the forecast at +24 hours (2.01 \u00b0C) is already as close as "
                    "the reanalysis itself (2.05 \u00b0C): beyond that, better data matter more than a bigger network.",
                ),
                (
                    "Why not simply use the radar for rain?",
                    "It follows the gauges well (correlation 0.88), but in the tested week it read about 40% more "
                    "rain than they did, more in rain (1.45) than in snow (1.21), the opposite of what gauge losses "
                    "in snow would cause. A correction calibrated on the gauges, judged under a rule fixed in advance, "
                    "is the next step.",
                ),
            ],
        },
        {
            "titolo": "6 \u00b7 The bets: six design bets shaped WindowGist, each backed by a measurement or a "
            "paper",
            "tempo": "1.5 minutes",
            "schermo": "Six numbered cards that build in one by one, one bet each, with the evidence or the source.",
            "dire": [
                "Every design choice was a hypothesis, written down with a source, a paper or a measurement.",
                "One: real-time ECMWF analyses can replace ERA5, once corrected. Raw, they ran 5.4 degrees colder "
                "than ERA5 on February mornings in Vigo's grid box. After correcting their average difference cell by "
                "cell and hour by hour, the temperature error in the Dolomites falls from 1.80 to 1.56 degrees on the "
                "validation months; with ERA5 inputs it would be 1.29.",
                "Two: rain must be observed. The analyses carry no rain, and removing the rain inputs made the "
                "Dolomites snow 3.1% worse, so the rain comes from NASA's IMERG satellites, about 15 hours late.",
                "Three: the network must see local detail and the whole map at the same time. The design follows "
                "two well-known vision architectures, Swin and MaxViT, and a controlled comparison of weather "
                "backbones by Karlbauer and colleagues.",
                "Four: it is easier to learn the change than the weather itself. Repeating yesterday's value at the "
                "same hour is already a decent forecast, 3.2 degrees of error against 4.7 for repeating the last "
                "value. So the network starts from that and learns only the correction.",
                "Five: one model for the whole box, with extra weight around the Dolomites. Six: no forecasts as "
                "inputs; the analyses of IFS are the starting point, its forecasts are the rival.",
            ],
            "basi": [
                "<b>Hypothesis, in this project.</b> A statement that can be wrong and that a measurement can refute. "
                "If it cannot be measured, it is not used to decide.",
                "<b>Attention, the idea in one sentence.</b> Each location asks a question (query), every other "
                "location offers a label (key) and some content (value); the network takes more content from the "
                "locations whose labels match the question best. With 6,666 locations, comparing every pair is "
                "expensive, so WindowGist compares each location with its 64 neighbours and with a 442-cell summary of the "
                "whole map.",
                "<b>Persistence.</b> The simplest possible forecast: tomorrow equals today. Any model must beat it to "
                "be useful.",
            ],
            "numeri": [
                "Papers: Karlbauer et al., arXiv:2407.14129 (weather backbones compared at equal budget); Liu et al., "
                "arXiv:2103.14030 (Swin); Tu et al., arXiv:2204.01697 (MaxViT); Stormer, arXiv:2312.03876 (patch size); "
                "Qiu et al., arXiv:2505.06708 (gated attention); CMuon, arXiv:2608.02502.",
                "Measurements: IFS analysis minus ERA5 at 06 UTC in Vigo's grid box, February 2026 mean before any "
                "correction, \u22125.4 \u00b0C (report on the final run, 20 November); Dolomites temperature error "
                "1.80 \u2192 1.56 \u00b0C with the corrected analyses, 1.29 with ERA5 inputs (recipe notes, known "
                "limits); without rain inputs Dolomites snow 3.1% worse, and IMERG Late about 15 h late (design table "
                "of the plan).",
            ],
            "domande": [
                (
                    "Which papers matter most?",
                    "Karlbauer et al., arXiv:2407.14129 (backbones compared at equal "
                    "budget), Swin arXiv:2103.14030, MaxViT arXiv:2204.01697, Stormer arXiv:2312.03876 (patch size), "
                    "gated attention arXiv:2505.06708 and CMuon arXiv:2608.02502.",
                ),
            ],
        },
        {
            "titolo": "7 \u00b7 The test: paired comparisons on unseen months; since November, under a rule written "
            "before the run",
            "tempo": "2.5 minutes",
            "schermo": "Left: an animated timeline from 2002 to April 2027, built one row at a time: the frozen network, "
            "trained to 24 January 2026, with a zoom on the 7.5-day gap before its validation forecasts; a copy trained "
            "only to 9 February 2023 and its two held-out years; 53 forecasts against ECMWF IFS at 423 stations; the "
            "live test until 30 April 2027. Right: the decisions with their intervals, kept in green, dropped in coral, "
            "open dots where the interval now crosses zero. "
            "Below: three method cards.",
            "dire": [
                "Testing a weather model has one golden rule: never let it see the future. So every model trains on the "
                "past and is judged on later months, with 7.5 days, thirty six-hour slots, left out in between.",
                "The first row is where every trial since September was decided: the network learns from 2002 to 24 "
                "January 2026, and each change is judged on validation forecasts it never saw; for the frozen network, "
                "200 of them, issued from 6 February to 28 March 2026. The zoom shows the gap: no validation forecast "
                "touches training data.",
                "Three more checks are fully out of sample. A copy of the recipe, trained only up to 9 February 2023, "
                "was judged once on two held-out years, October 2023 to September 2025: 726 forecasts. The frozen "
                "network then met ECMWF's IFS on 53 forecasts, 6 October to 27 November 2026, at 423 stations. And the "
                "live test: the forecasting chain was frozen on 7 December, and every forecast from 8 December to 30 April "
                "2027 is judged against what really happens; the forecasts from 2 to 7 December were dry runs.",
                "On the right, six decisions taken this way. Each row shows what changed, the metric that decided, its "
                "change in percent, negative meaning better, and the 95% interval. Two changes were kept: stations as "
                "individual tokens lowered the Dolomites rain Brier score by 1.27%, and winds and humidity aloft "
                "lowered the domain wind error by 0.97%. Four were dropped: extra regularisation, Dolomites snow "
                "+4.05%; weighted snow heads, +2.70%; fine-tuning on IFS inputs, snow above 1,700 m +7.4%; and INCA "
                "inside the 28-km grid, which improved nothing and made the Dolomites rainfall 1.92% worse (the "
                "version with INCA still runs beside the frozen model, for its 1-km outputs).",
                "The chart shows the intervals of the stricter method adopted on 5 December. With it, three of these "
                "differences are no longer significant, the open dots: stations as tokens, extra regularisation and "
                "weighted snow heads. Those decisions were taken earlier, under the interval of that time, and stand "
                "as taken; the two dropped trials had also made the Dolomites temperature worse by more than the 1% "
                "the rule allows.",
                "Below, the three method rules: since 2 November the decision rule is written before each run; models "
                "are compared on the same forecasts, with 95% intervals over five-day blocks for these decisions (a "
                "bootstrap until 5 December, the stricter jackknife since then) and ten-day blocks in the live test; "
                "and the noise is measured: the same recipe trained with another seed moved the validation loss by "
                "about 0.7%, so smaller differences are noise.",
            ],
            "basi": [
                "<b>Training, validation and test.</b> Training data are used to adjust the weights. Validation data "
                "choose between versions (for example, which epoch to keep). Test data are looked at only to report "
                "the final quality. Using the test data to choose would make the reported quality optimistic.",
                "<b>Bootstrap.</b> To know whether a 1% difference is real, we resample the forecasts many times "
                "(1,000) and look at how much the difference moves. Days are resampled in blocks of five because "
                "weather on consecutive days is correlated; the live test uses blocks of ten days, because even "
                "neighbouring five-day blocks turned out to be correlated (slide 11).",
                "<b>Jackknife.</b> With only ten blocks that bootstrap interval comes out too narrow: it covers about "
                "89% of cases instead of 95%. Since 5 December each block is left out in turn, and the spread of the "
                "results, widened with Student's t, gives the interval.",
                "<b>Seed.</b> The random number that decides the initial weights and the order of the examples. Two "
                "runs with different seeds differ a little; that difference is the noise floor.",
            ],
            "numeri": numeri_delle_decisioni(leggi_media("decisioni.json")),
            "domande": [
                (
                    "Why so much care?",
                    "Because with one laptop each run costs two days, so there are few runs; few "
                    "runs make it easy to fool oneself with noise.",
                ),
            ],
        },
        {
            "titolo": "8 \u00b7 The model: WindowGist looks locally and globally at once; an earlier design grown to the "
            "same size trailed it at every epoch",
            "tempo": "4 minutes (the core of the talk)",
            "schermo": "Left half: one real forward and backward pass of the frozen network, row by row, forward "
            "pass in teal and backward pass in red; blue marks the separately trained version with INCA at 1 km (the "
            "INCA row, the 1-km outputs row with its weight total, the 1-km panel). Five panels with the real "
            "tensors: the current tensor and then its gradient, where Vigo's token looks, the 1-km temperature at "
            "+36 h against INCA, the outputs at +36 h against ERA5 and CMuon on a real gradient. Right: what "
            "survived, what might return and how to read the animation.",
            "dire": [
                "This is the heart of the project, and the animation on the left is not a cartoon: every map in it "
                "comes from one real forward and backward pass of the frozen network, whose weights are not changed, on "
                "a validation window ending on 18 February "
                "2026, the day before a snowfall in the Dolomites.",
                "Follow the teal dot down. The input is the block of 687 channels on the 261 by 401 grid, plus the "
                "1,470 station tokens. A temporal mixer first mixes the channels inside each group: the same field, "
                "or any two observed times; nothing crosses from one group to another.",
                "Then the patch embedding cuts the map into squares of 4 by 4 cells and turns each square into a "
                "token, a list of 256 numbers: 6,666 tokens in all. The top picture on the right, 'current tensor', "
                "shows these tokens, reduced to their three main components drawn as red, green and blue; before "
                "them it shows the 2-m temperature input.",
                "Each token then looks at the stations, with an attention that fades with distance; it can also "
                "choose to look at none of them. Vigo's token often does: averaged over its 8 heads, 68% of its "
                "station attention goes to no station; two heads use the stations, the other six mostly look at none.",
                "Then four blocks with the same layers, one row each, with the layers drawn in the first. In each "
                "block every token looks at its 8 by 8 neighbourhood, the golden square that flies "
                "into the attention panel, and at a compressed summary of the whole map; at each stop the panel shows "
                "where Vigo's token looks, darker meaning more weight. The two views are added, and a small "
                "feed-forward network refines each token. The windows shift by four tokens every other block so that "
                "information crosses the window borders.",
                "Finally a head turns every token back into 4 by 4 cells and 280 numbers per cell: for each of the 20 "
                "lead times, the expected temperature and its uncertainty, the probability and amount of rain, the "
                "snow fraction, the probability of 24-hour snow above 1, 10 and 20 mm, cloud cover and wind. For "
                "temperature, cloud and wind the head only adds a change to the same hour of the last input day: "
                "that is the diurnal anchor, in the same row.",
                "Blue marks INCA: its 1-km fields, 212 channels, become 2,193 tokens of 128 numbers, one every 4 km; "
                "after each of the four blocks they exchange information with the nearest tokens of the 28-km grid, "
                "and at the end a head writes temperature, dew point and wind at 1 km, the blue part of the outputs "
                "row. When the dot reaches them, the top picture zooms into the blue box around Vigo and then back "
                "out. The frozen model has no blue parts: they come from the version with INCA, trained "
                "separately on the same window, which has 2.9 million more weights, 13,425,009 in all, as the "
                "1-km outputs row says.",
                "Then the red part. The forecast is compared with what really happened: the fourth panel puts the "
                "36-hour forecast next to ERA5, temperature on top and, below, the probability of at least 0.1 mm "
                "of rain in six hours next to ERA5's yes or no; averaged over the map the forecast probability is "
                "30% and ERA5 has rain on 30% of the cells. The loss of this window, 1.632, flows back through every "
                "layer, and each of the 10.6 million weights learns in which direction it should move. The red bars "
                "show the real size of the gradient in each module, on a logarithmic scale; the bottom row is the "
                "step the optimiser takes with them, and the last panel shows CMuon evening out the directions of "
                "one real gradient.",
                "On the right of the slide, what survived the tests and what might return with more data or compute; "
                "what was dropped, with the number that decided, is on the previous slide. And the claim of the title: "
                "an earlier design with dense attention, grown to the same 7.3 million weights, kept a validation loss "
                "27 to 44% higher at every one of the 12 epochs it ran, so the gain came from the architecture, not the size. "
                "That loss is an internal score, not an error in degrees, and was measured before the loss fix of 2 October, "
                "so the percentage does not carry over to today's runs.",
            ],
            "basi": [
                "<b>Token.</b> A small square of the map summarised as a list of numbers. Working on 6,666 tokens "
                "instead of 104,661 cells is what makes attention affordable.",
                "<b>Residual connection.</b> Each block adds its result to its input instead of replacing it, so the "
                "network can refine step by step and the error can flow back easily.",
                "<b>RMSNorm, RoPE, SwiGLU.</b> Standard parts of modern transformers. RMSNorm keeps the numbers on a "
                "stable scale; RoPE (rotary position encoding) tells attention where each token is in 2D; SwiGLU is "
                "the feed-forward layer, 256 to 1,024 to 256 numbers, with a multiplicative gate.",
                "<b>Gated attention.</b> A learned on/off valve after attention (Qiu et al., arXiv:2505.06708). It "
                "lowered the validation loss by 0.83% for 4.2% more compute, which passed the adoption rule of the "
                "time (at least 0.5%); a later replica showed that two seeds differ by about 0.7%, so this gain is at "
                "the noise level.",
                "<b>Probabilistic outputs.</b> For temperature, cloud and wind the network predicts a mean and a "
                "variance (how sure it is). Rain is a hurdle model: first the probability that it rains, then how "
                "much if it does. Snow is the fraction of the precipitation that falls as snow.",
                "<b>Loss.</b> The single number that measures how wrong the forecast is. Here it is a weighted sum: "
                "Gaussian negative log-likelihood for temperature, cloud and wind (it punishes errors and also "
                "over-confidence), cross-entropy for probabilities, a Huber error for rain amounts. Each cell counts "
                "in proportion to its area, with a +50% Gaussian bell around the Dolomites.",
                "<b>Backpropagation.</b> The chain rule of calculus, applied layer by layer from the loss back to the "
                "input, gives the gradient: for every weight, how the loss changes if that weight changes.",
                "<b>Optimiser.</b> The rule that turns gradients into weight changes. WindowGist uses CMuon for matrices: the "
                "direction of the accumulated gradient is orthogonalised with five Newton-Schulz iterations, so that "
                "all directions learn at a similar pace (on one real gradient, the last block's feed-forward gate, "
                "the strongest direction was about 1,500 times the weakest before and less than 5 times after); "
                "query and key matrices are split per attention head. AdamW handles norms and biases. Gradients are "
                "clipped to norm 1, and a running average of the weights (EMA, 0.999) is the copy that is evaluated "
                "and saved.",
            ],
            "numeri": [
                "Input, 687 channels: 18 variables at 21 times, 5 days 6-hourly (378); 54 tendencies over 6, 18 and "
                "54 hours; wind speed (21); IMERG rain and Meteosat clouds with their availability (84); satellite "
                "snow and its age (2); 10 surface constants; 8 terrain descriptors; latitude and longitude (3); sun "
                "position at 41 times (123); time (4).",
                "Station tokens: 1,470 stations \u00d7 97 numbers: position, altitude (and the model's), network, "
                "then temperature and 6-h rain at the 21 times with their availability.",
                "Parameters: temporal mixer 471,969 (687 \u00d7 687, masked to same-group pairs: same field or two "
                "observed times); patch embedding 2,814,208; station "
                "attention 352,528; each of the 4 blocks 1,442,432; final norm 256; output head 1,151,360; total "
                "10,560,049.",
                "INCA (version with INCA, epoch 52): input 212 channels on 172 \u00d7 203 pixels of 1 km; embedding "
                "434,304; 4 own blocks of 328,064; exchange per block 98,440 (28-km grid to INCA) + 98,568 (INCA to "
                "the 28-km grid, starts at zero); 1-km head 330,368; INCA part 2,864,960, total 13,425,009.",
                "Shapes: input 687 \u00d7 261 \u00d7 401 \u2192 padded 264 \u00d7 404 \u2192 66 \u00d7 101 tokens "
                "\u00d7 256 \u2192 4,480 per token \u2192 pixel shuffle to 280 \u00d7 264 \u00d7 404 \u2192 cropped "
                "to 261 \u00d7 401.",
                "Local attention: 8 \u00d7 8 windows (117 windows after padding to 72 \u00d7 104), 8 heads of 32. "
                "Global attention: keys and values from 4 \u00d7 4 average pooling, 17 \u00d7 26 = 442 tokens.",
                "History: WindowGist beat the earlier dense-attention design (test temperature MAE 0.87 against "
                "1.02 \u00b0C; persistence 1.65); the earlier design grown to the same size kept a validation loss "
                "27\u201344% higher at each of its 12 epochs (before the 2 October loss fix). Rejected later: XSA (its reading was confounded by an optimiser bug, so it may return), "
                "LayerScale +2.1%, dense mixing +0.19%, IFS fine-tuning (snow "
                "above 1,700 m +7.4%), extra regularisation (snow +4.05%), weighted snow heads (snow +2.70%), "
                "stations averaged per cell. Adopted: gated attention, Muon per head (temperature \u22125.8%, wind "
                "\u22125.3%, rain \u22124.9%), upper-air winds (wind \u22120.97%), stations as tokens (Dolomites rain "
                "Brier \u22121.27%).",
            ],
            "domande": [
                (
                    "Why not a U-Net or a graph network like GraphCast?",
                    "The U-Net family was the August starting "
                    "point and lost; the controlled comparison of Karlbauer et al. shows windowed transformers among the "
                    "best at short range for temperature. Graph networks shine on the whole sphere; our box is regional.",
                ),
                (
                    "Why only 10.6 million weights?",
                    "Because of the laptop: the measured bottleneck was the number of "
                    "training steps, not the capacity; the earlier design, grown to the same size, showed that the "
                    "architecture matters more than the size.",
                ),
            ],
        },
        {
            "titolo": "9 \u00b7 The training: validation temperature error from 2.23 to 1.50 \u00b0C, best validation "
            "loss at epoch 45, after 42 laptop hours",
            "tempo": "1.5 minutes",
            "schermo": "Left: real learning curve of the frozen run, training and validation loss per epoch with the "
            "frozen epoch 45, and the validation temperature error per epoch. Right: animation from a later run of "
            "the same recipe (with INCA at 1 km over the Dolomites) that kept its weights after epochs 0 to 11, 40, 52 "
            "and 75: the error of its 36-hour temperature forecast over Europe for 12 February 2026 at 06 UTC, on the "
            "28-km grid; the row of boxes gives the mean error of each step and lights up the current one. It runs "
            "from the starting point (persistence) through epochs 0 to 11 and 40 to its best epoch on validation, 52, "
            "and its last, 75.",
            "dire": [
                "This is the real learning curve of the frozen run. One epoch means 1,024 random five-day windows "
                "taken from 2002 to January 2026; after each epoch the network is scored on 200 forecasts started 6 "
                "February \u2013 28 March 2026, which it never trains on.",
                "Both curves fall quickly at first: the temperature error on validation goes from 2.23 degrees after "
                "the first epoch to about 1.5. Then the validation curve flattens and, after epoch 45, slowly rises "
                "while the training curve keeps falling.",
                "That is the classic sign of over-fitting, with a twist: the average errors were still falling a "
                "little; what got worse was the uncertainty, which became too confident. So the checkpoint of epoch "
                "45 is the one that forecasts every day; code and model were frozen on 7 December.",
                "On the right, the same learning on a map. A later run of the same recipe kept copies of its weights "
                "after the first twelve epochs and after epochs 40, 52 and 75, and each copy forecasts the same "
                "validation day 36 hours ahead, a day of fast "
                "change. The network starts from persistence, the same hour of the last day, which misses by almost 4 "
                "degrees on average over the map; after the first epoch the error is 3.1 degrees, after twelve epochs "
                "1.3, after forty 1.1. After that the map barely changes: 1.1 degrees at epoch 52, the best on "
                "validation, and at epoch 75, the last.",
            ],
            "basi": [
                "<b>Epoch.</b> One round of training examples. <b>Learning rate.</b> How big each step is; it starts "
                "at 0.0003 after a two-epoch warm-up and is halved whenever validation stops improving for 4 epochs.",
                "<b>Over-fitting.</b> When a model starts memorising its training examples instead of learning rules "
                "that generalise: the training error keeps falling, the validation error rises.",
            ],
            "numeri": [
                "76 epochs (0 to 75) in about 77 hours, 42.4 of them up to epoch 45, about 55 minutes per epoch; "
                "frozen epoch 45, validation loss 2.3579 (2.4217 at epoch 75); validation temperature MAE 2.23 \u00b0C "
                "after epoch 0, 1.498 at 45, 1.496 at 75; wind MAE "
                "2.29 \u2192 2.22 m/s. At the point, only 77% of the observations fall inside the \u00b11.96\u03c3 band "
                "at +24 h (95% expected).",
                "Animation: mean absolute error of the 36-hour temperature over the map 3.9 \u00b0C for persistence, "
                "3.1 after epoch 0, 1.3 after epoch 11, 1.12 after epoch 40, 1.11 at epoch 52 (best on validation), 1.08 "
                "at epoch 75 (the last); the day is the validation window with the "
                "largest persistence error over the map.",
            ],
            "domande": [
                (
                    "Why not train longer?",
                    "An extension to epoch 80 with input noise raised the validation loss "
                    "(2.416 to 2.431) and was stopped; epoch 45 remained the best.",
                ),
            ],
        },
        {
            "titolo": "10 \u00b7 The results: judged against ERA5 on two unseen years, temperature error \u221242% vs "
            "persistence and \u221246% vs climatology",
            "tempo": "2 minutes",
            "schermo": "Three key numbers that build in one by one; temperature error by lead day; snow skill by lead "
            "day against ERA5 and against 37 Meteotrentino snow fields.",
            "dire": [
                "This is the most honest test available today. Two full years, October 2023 to September 2025, that "
                "the model scored here never saw: a copy with the frozen recipe, trained only up to February 2023, "
                "produced 726 forecasts on them, and the period was opened once, on 23 November. The truth here is "
                "ERA5, on the grid, and so are the inputs: not the live analyses of every morning, which cost some "
                "accuracy (slide 6).",
                "Temperature: averaged over five days and the whole domain, the error is 1.27 degrees, 42% lower than "
                "persistence (2.17) and 46% lower than climatology (2.35). On day one it is 0.71 degrees; on day five "
                "1.74. In the Dolomites the errors are higher, from 1.05 to 2.39 degrees, but the gain over the "
                "baselines is similar.",
                "Rain: the Brier score of rain occurrence is 18% better than climatology, 0.13 against 0.16 over the "
                "five days. Against persistence it is 55% better, but for rain persistence is a weak baseline: "
                "repeating the last day's rain at the same hour scores 0.28, far worse than climatology.",
                "Snow, the priority: for fresh snow above 1 mm in 24 hours the skill against climatology in the "
                "Dolomites is 0.58 on day one, 0.43 on day two, 0.24 on day three, and close to zero by day five. "
                "Against the real snow measurements of 37 Meteotrentino fields the skill on day one is 0.38 (95% "
                "interval 0.32 to 0.46). ERA5 itself scores 0.26 there, but only because it is counted as yes or no, "
                "which the Brier score penalises; turned into a probability, ERA5 would score above WindowGist (an "
                "estimate in the numbers below), so WindowGist does not beat the reanalysis it learned from.",
                "And the weak points, which I want to show too: snow skill fades after day three, the amounts of "
                "snow are underestimated by about 5 mm on snowy days, and wind is already worse than climatology on "
                "day three, 2.18 against 1.79 m/s.",
                "One more thing to keep in mind: these scores are measured against ERA5 on the grid, the same world "
                "the model learned from. The next slide changes the judge: real stations, and the best professional "
                "model.",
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
                "persistence, \u221218.4% [\u221218.8; \u221217.9] vs climatology. Rain amount \u221233.1%, cloud "
                "\u221223.2%, wind \u221211.9% vs persistence; wind +13.0% vs climatology, worse from day three (2.18 "
                "against 1.79 m/s).",
                "Dolomites, temperature MAE per day: 1.05, 1.38, 1.71, 2.09, 2.39 \u00b0C (persistence 1.97 \u2192 3.38).",
                "Snow \u2265 1 / 10 / 20 mm, Dolomites, day 1 BSS vs climatology: 0.58 / 0.44 / 0.42. Meteotrentino "
                "fields \u2265 1 mm (37 fields with readings): WindowGist 0.38, 0.26, 0.11, \u22120.01, \u22120.07 by "
                "day. ERA5 counted as yes or no on the same pairs: 0.26 [0.15, 0.36] on day one; turned into a probability "
                "with its own hit and false-alarm rates (0.83 and 0.13 over days 1\u20135, solved from its SEDI 0.841 and "
                "its yes/no Brier score; fitted on the same pairs, so optimistic for ERA5), about 0.42. Snowy days at the "
                "fields: water-equivalent bias \u22124.9 mm.",
                "Source: the single evaluation of the two held-out years, 23/11/2026; its per-day series and the lines "
                "quoted here are saved with the slides.",
            ],
            "domande": [
                (
                    "Why is this period special?",
                    "Because the copy scored here never saw it: it was trained only up to February 2023, its epoch "
                    "was chosen on February to April 2023, and the period was opened only once, after the recipe was "
                    "frozen.",
                ),
            ],
        },
        {
            "titolo": "11 \u00b7 Against the professionals, wide view: WindowGist matches IFS on day 1, then IFS pulls ahead",
            "tempo": "1.5 minutes",
            "schermo": f"WindowGist against ECMWF IFS on {giorni} days it never saw ({periodo} 2026) at the "
            "stations of the Eastern Alps; on the right three numbers (negative = WindowGist better).",
            "dire": [
                "The question everybody asks: is it better than the professionals? The reference is ECMWF IFS, the "
                "European Centre's physical model, run on a supercomputer and widely considered the best global "
                "model. I ran WindowGist, exactly as it runs "
                f"every morning, on the {giorni} days from {periodo}, and compared both with what the "
                "stations measured. The honest answer is: not yet.",
                *confronto_testi["ampio_dire"],
                f"Two cautions. These are {giorni} days of autumn and early winter, not a whole winter; and these forecasts were computed afterwards "
                "from archived inputs, which can be slightly more complete than in real time. The real verdict comes "
                "from the live test, which runs from December to April.",
            ],
            "numeri": confronto_testi["ampio_numeri"],
            "basi": [
                "<b>Fair comparison.</b> Same days, same stations, same lead times, same altitude correction "
                "(interpolation to the station and a temperature gradient of \u22120.56 \u00b0C per 100 m, after Rolland "
                "2003), and the same 5-day blocks and 95% intervals.",
                "<b>Correlated days.</b> Forecasts issued on neighbouring days meet the same weather, so their errors "
                "rise and fall together. The interval treats blocks of days as independent: blocks of ten days instead "
                "of five allow for it better and give a wider, more honest interval.",
                "<b>Lead time.</b> How far ahead the forecast is: day 1 means the first 24 hours after the forecast "
                "was issued.",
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
            "titolo": "12 \u00b7 Against the professionals, close-up: three valley stations cannot separate WindowGist "
            "from IFS, and neither beats the stations' own rain climatology",
            "tempo": "1.5 minutes",
            "schermo": "Morph: the Alpine chart slides out to the left while the chart of the three valley stations "
            "around Vigo slides in; on the right two numbers, one sentence on rain and a footnote with the stations.",
            "dire": [
                *confronto_testi["vigo_dire"],
                "Services such as 3B Meteo or Apple Weather keep no public archive of past forecasts, so they cannot "
                "be scored over many days; a daily archive of their forecasts would have to start now.",
            ],
            "numeri": confronto_testi["vigo_numeri"],
            "basi": [
                "<b>Persistence at a station.</b> Repeating the temperature the station measured at the same hour "
                "of the previous day. In a valley with frequent inversions it is a surprisingly hard baseline.",
            ],
            "domande": [
                (
                    "Can this be fixed?",
                    "Two answers sit beside the frozen model, which stays untouched: the version with INCA of the next "
                    "slide, which runs every day, and a statistical correction of IFS at the stations, which passed its "
                    "test written in advance (last slide).",
                ),
            ],
        },
        {
            "titolo": "13 \u00b7 A finer lens: with INCA at 1 km, the day-1 temperature error at 67 independent "
            "stations is 15% below the frozen model's point forecast",
            "tempo": "2 minutes",
            "schermo": "The forecast issued on 2 December 2026 at 00 UTC around Vigo di Cadore, on the 28-km grid of the "
            "frozen model (left) and at 1 km with INCA (right), with the relief in shade, Vigo in red and three valley "
            "stations as triangles; the maps move only through the hours already observed. Below, at Domegge, Auronzo "
            "and Santo Stefano di Cadore, the observed temperature (black) against the 1-km forecast (coral) and the "
            "frozen point forecast (teal), with a cursor at the hour of the maps; top right, the mean absolute error of "
            "this forecast only, at these three stations and at the ARPAV stations of the 1-km area with data. On the right of "
            "the slide, the error by day at 67 independent stations.",
            "dire": [
                "The problem of slide 2 was a 28-km box that sits 500 metres above the village. Here is a first answer. "
                "WindowGist reads INCA, the 1-km analysis that GeoSphere Austria produces every "
                "hour from stations, radar and satellites. Its fields enter at 1 km and become tokens every 4 km that "
                "exchange information with the tokens of the 28-km grid in every block, and the network also writes "
                "temperature, dew point and wind at 1 km.",
                "Look at the two maps. On the left the frozen forecast, in blocks of 28 km; on the right the same hours "
                "at 1 km, where the valleys appear. Below is the check that matters: three valley stations a few "
                "kilometres from Vigo, which INCA does not use, against both forecasts brought to the height of each "
                "station. At Domegge the 1-km forecast follows the thermometer closely; at Auronzo and Santo Stefano it "
                "stays several degrees too warm, because there INCA itself missed the cold air lying on the valley "
                "floor. Over the ARPAV stations of the 1-km area with data the same forecast is better at 1 km, as the second "
                "line at the top right shows: one forecast, so these are examples, not the result.",
                "The result is on the right. Against 67 ARPAV stations, which INCA does not use, over the 200 "
                "validation forecasts, the 1-km temperature error is 15% lower than the frozen model's point forecast "
                "on day one and 11% on day two. On day three it is 8% lower, but with the stricter interval adopted on "
                "5 December that is no longer significant; on days four and five the difference is within the noise.",
                "Two honest limits. Next to Vigo the gain stays within the noise, because there INCA itself runs about "
                "one degree too warm on average. And the gain comes from INCA as a starting point: with ERA5 inputs the "
                "two are equal.",
                "Against IFS, tested once on 80 spring and summer forecasts at 67 ARPAV stations: 2.05 degrees over five "
                "days, IFS 1.80. A third version that also reads the IFS forecasts gets 1.87, 9% better than the version "
                "with INCA (interval \u221213% to \u22125%) but not better than IFS (+4%, \u22128% to +17%): ahead on days one "
                "and two, behind on days four and five.",
            ],
            "basi": [
                "<b>INCA in WindowGist.</b> INCA sits with the analyses, satellites and stations that WindowGist reads; it is "
                "the only one at 1 km, so the network keeps that detail and also writes 1-km outputs.",
                "<b>Analysis.</b> The best estimate of the present state of the atmosphere, combining a model with "
                "observations. INCA does it every hour at 1 km over Austria and its neighbours.",
                "<b>Independent stations.</b> Stations that the analysis does not use: only they can judge it fairly. "
                "Austrian and South Tyrolean stations enter INCA, so their scores (about \u221225% on day one) flatter "
                "the 1-km outputs.",
            ],
            "numeri": [
                "Version with INCA: tokens every 4 km (43 \u00d7 51) over a 172 \u00d7 203 km box around Vigo; inputs at 1 km "
                "of temperature, dew point, wind and solar radiation, outputs of temperature, dew point and wind for "
                "the 20 lead times; 13.43 million weights (+2.86 million); best epoch 52 of 76.",
                *numeri_errore_1km(leggi_media("innesto_errore_per_giorno.json")),
                "28-km grid of the run with INCA against the frozen model: snow fraction +1.07% over the domain and rain "
                "amount +1.92% over the Dolomites, so it does not replace the frozen model. Validation: 200 forecasts "
                "started 6 February \u2013 28 March 2026, IFS-analysis inputs as in daily use, 5-day blocks with 95% "
                "jackknife-t intervals recomputed from the saved paired evaluations; daily 1-km outputs "
                "since 2 December 2026.",
                "Against IFS, one test under a rule written before its result: 80 forecasts started at 00 UTC from 15 April "
                "to 3 July 2026, inputs as in daily use; 67 ARPAV stations (truth: the value at the forecast time, mean of "
                "the two hours around it) and the INCA pixels of the 1-km area; 95% jackknife-t intervals over 8 blocks "
                "of 10 days, fewer than the 10 a firm verdict needs. Temperature MAE days 1\u20135 at the stations: 1.87 "
                "\u00b0C for a third version that also reads the IFS forecasts, 2.05 for the version with INCA, 1.80 for "
                "IFS (brought to the station height from its own orography): \u22129.0% [\u221213.2, \u22124.7] against the "
                "version with INCA, +3.7% [\u22127.8, +16.5] against IFS. On the pixels 1.67, 1.87 and 1.84 \u00b0C: "
                "\u221210.8% [\u221214.3, \u22127.1] and \u22129.3% [\u221223.2, +7.1]. It had to beat both rivals on both "
                "truths; it beat only the version with INCA, so it stays a research model. Against IFS by day: stations "
                "\u22128.6% and \u22128.4% on days 1\u20132 (intervals cross zero), +19.4% [+6.6, +33.7] on day 5; pixels "
                "\u221239.3% and \u221224.9% on days 1\u20132. Dew point \u22124.4% and wind speed \u22123.3% against the "
                "version with INCA.",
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
            "titolo": "14 \u00b7 What's next: a laptop runs a useful regional forecaster; local data, not a bigger "
            "network, are now the lever",
            "tempo": "1.5 minutes",
            "schermo": "Three lessons on the left, two next steps on the right, and the live test as a closing strip; "
            "the cards build in one by one.",
            "dire": [
                "Three lessons. First, a laptop can run a useful regional model: 10.6 million weights, a five-day "
                "forecast in under two minutes, issued every morning since 2 December, as dry runs until the freeze on 6 December. Second, it clearly beats the simple "
                "baselines over two unseen years, but not yet the professionals: at real stations ECMWF IFS stays "
                "ahead after the first day. Third, the data are the main limit: few stations near Vigo and sources that disagree on rain and snow; snow skill fades after "
                "day three, and valley nights and altitude need a local correction built on the stations.",
                "Next, the lever is local. A statistical correction of IFS, trained on each station's own history at "
                "the stations of the Dolomites circle, about 330 of them with temperature readings (382 listed), "
                "already beats raw IFS: over fifteen months it never "
                "saw, under a rule written before looking, it cuts the temperature error by 34.5%, and by 38.6% within "
                "10 km of Vigo. Two caveats: much of that gain is calibration, which the rule did not separate; and raw "
                "IFS counts rain only as yes or no, so its Brier score, 0.183, is worse than the stations' own "
                "climatology, 0.138, and the 53% lower rain Brier score of the correction flatters it. Next it should "
                "run every day; then come more data and compute: upper-air levels for all years, the station history, "
                "an ensemble of several seeds, a seven-day horizon.",
                "Above all, prove it live: every morning at 09:30 UTC the frozen model issues a forecast, with the "
                "INCA version and its 1-km outputs beside it, that will be judged against reality for the whole winter.",
                "Thank you. I am happy to take questions.",
            ],
            "basi": [
                "<b>Prospective verification.</b> Judging a frozen model on forecasts issued before the weather "
                "happens. It is the strongest possible test, because nothing can be adjusted after the fact.",
                "<b>Truth at the stations.</b> ARPAV and MeteoSwiss publish hourly means of temperature. For the live "
                "test the value at the forecast time is the mean of the two hours around it, decided on 6 December "
                "before any test: in spring and summer the hour before ran 0.9 \u00b0C colder at 06 UTC and 0.8 \u00b0C "
                "warmer at 18 UTC. Numbers already shown keep the truth of their time.",
            ],
            "domande": [
                (
                    "What would you do with ten times the compute?",
                    "Several seeds as an ensemble for honest "
                    "uncertainty, the seven-day horizon and a wider domain, and a CRPS loss for calibrated spreads.",
                ),
            ],
        },
        {
            "titolo": "15 \u00b7 How it improved: in two dimensions, six validation errors show the path; satellite "
            "data and winds aloft helped, longer training helped most",
            "tempo": "1 minute (extra slide, on trial: if it works it joins the training slide)",
            "schermo": "Left: every version's whole training as a path from epoch 0; right: a zoom on the last "
            "epochs, with a dot on the best validation epoch of each version.",
            "dire": [
                "At every epoch the training logs six validation errors: temperature, wind, cloud, rain occurrence, "
                "rain amount and snow fraction, always on the same 200 validation forecasts. Six numbers cannot be "
                "drawn, so principal component analysis compresses them into two. The first component carries 94% "
                "of the differences and weighs the six errors almost equally: to the right, everything is lower.",
                "On the left, every version starts far left at epoch 0 and runs right as it learns. The zoom shows "
                "where each one ended: satellite clouds and snow moved the end point right, winds and humidity aloft "
                "moved it further, and a second seed of the same recipe lands in the same place. The dropped snow "
                "heads ended no better than the baseline. The final recipe, trained longer, went furthest: at its "
                "frozen epoch all six errors are below the baseline's.",
            ],
            "basi": [
                "<b>Principal component analysis.</b> A way to draw many numbers in two dimensions: it finds "
                "the directions along which the points differ most and keeps the first two. Here each point is "
                "one epoch of one version, described by its six validation errors.",
            ],
            "numeri": [
                "<b>Errors at the best epoch, baseline vs final recipe.</b> Temperature 1.52 vs 1.50 \u00b0C, wind "
                "speed 2.35 vs 2.29 m/s, cloud cover 24.3 vs 24.0 points, rain Brier score 0.128 vs 0.127, rain "
                "amount 0.928 vs 0.921 mm, snow fraction 0.083 vs 0.082. Components: 94% and 6% of the variance; "
                "the second weighs wind against snow fraction.",
                "<b>Stations as tokens</b> were kept for rain over the Dolomites; averaged over the whole map they "
                "end close to the version without them.",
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
        "The talk takes about 25 minutes, plus one minute for the extra slide 15; slide 8, the architecture, is the core and deserves the most time. "
        "The slides carry few words on purpose: the explanation is here. Each slide title is a full sentence "
        "with the message, and the picture below it is the evidence.</p>",
        "<h3>How the slides move</h3>",
        "<p>Every slide enters with a Morph transition: the section label, the title and the progress bar at the "
        "bottom glide into place, the cover map shrinks into the map of slide 2, and on slide 12 the Alpine chart "
        "slides out while the Vigo chart slides in. Cards and key numbers then build in by themselves, one after "
        "the other: one click per slide is enough.</p>",
        "<h3>The story in one paragraph</h3>",
        "<p>ERA5, the record of past weather, comes in boxes of about 28 km, too coarse for a mountain village. "
        "WindowGist is a 10.6-million-weight neural network trained on 24 years of ERA5 that forecasts five days "
        "ahead, every six hours, using only data available at forecast time, and runs on a laptop. Every design choice "
        "was a written bet backed by a measurement or a paper; since November each change has had to win a paired "
        "test under a rule written before the run. On two reserved years, judged against ERA5, its temperature "
        "error is 42% below persistence and 46% below climatology, rain occurrence is 18% better than climatology, "
        "and snow has clear skill for three days. Against ECMWF IFS at 423 real stations it is on par on the first "
        "day, then IFS pulls ahead; around Vigo three valley stations cannot separate the two, and neither beats the "
        "stations' own rain climatology. With INCA at 1 km, the temperature error at independent stations drops by "
        "15% on the first day and 11% on the second, and a local correction of IFS at the stations cuts its temperature error "
        "by 34.5%. Throughout, the main limit is the data: scarce near Vigo, imprecise even in the reanalysis and "
        "contradictory between sources. The forecasting chain was frozen on 7 December 2026 and is judged live from the forecast of 8 December to 30 April 2027.</p>",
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
