"""Diagramma dell'idea: da dove vengono i dati, cosa fa WindowGist, cosa esce.

Statico (PNG), disegnato grande quanto il suo riquadro nella diapositiva 3 (25,2 x 9,9 cm in
contenuti.py), cosi' i punti dei testi sono quelli proiettati: almeno 12. A sinistra, dall'alto:
l'archivio ERA5 da cui la rete impara (istanti a 6 ore con dati, primo e ultimo anno, dal catalogo
degli slot), WindowGist e i dati in tempo reale con cui prevede; a destra, meta' figura,
l'ultima previsione del giorno per Vigo di Cadore (`datasets/previsioni/*_finale.csv`). Il
portatile non sta qui ma nel testo della diapositiva, che resta nitido.

Uso:
    python scripts/presentazione/diagramma_idea.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import csv
from datetime import datetime

import numpy as np
import polars as pl
from grafica import (
    ACCENTO,
    ACCENTO_CHIARO,
    BORDO,
    DATASETS,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    GRIGLIA,
    LAGO,
    PANNELLO,
    PANNELLO_SCURO,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as Tracciato
from matplotlib.ticker import FuncFormatter, MaxNLocator

LARGHEZZA_CM, ALTEZZA_CM = 25.2, 9.9
# Riquadri (x, y, larghezza, altezza) in cm, origine in basso a sinistra; a destra meta' figura.
IMPARA = (0.1, 7.15, 12.0, 2.6)
MODELLO = (0.1, 3.85, 12.0, 2.95)
PREVEDI = (0.1, 0.12, 12.0, 3.38)
PUNTO = (12.7, 0.12, 12.38, 9.63)
RIENTRO = 0.45
# Catalogo degli slot della ricetta congelata (`paths.tables_subdir` di configs/h_6h_5g_finale.yaml).
TABELLE = DATASETS / "tables_g_4slot"


def istanti_era5() -> tuple[int, str, str]:
    """Istanti a 6 ore con dati dell'archivio ERA5 di addestramento, col primo e l'ultimo anno.

    Dal catalogo (`usable`): l'asse dello store arriva all'11/08/2026, ma dal 01/08 ha solo `tp`
    e `sf`.
    """
    slot = pl.read_parquet(TABELLE / "slots.parquet", columns=["valid_time", "usable"])
    anni = slot.filter(pl.col("usable"))["valid_time"].dt.year()
    return anni.len(), str(anni.min()), str(anni.max())


def previsione_di_vigo() -> tuple[datetime, list[dict[str, str]]]:
    """Righe dell'ultima previsione del giorno (CSV della catena operativa) e la sua emissione."""
    ultima = max((DATASETS / "previsioni").glob("*_h_6h_5g_finale.csv"))
    emissione = datetime.strptime(ultima.name[:10], "%Y%m%d%H")
    with ultima.open(encoding="utf-8") as file:
        return emissione, list(csv.DictReader(file))


def main() -> None:
    imposta_carattere()
    istanti, primo_anno, ultimo_anno = istanti_era5()
    emissione, righe_vigo = previsione_di_vigo()
    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM)
    asse = fig.add_axes((0, 0, 1, 1))
    asse.set_axis_off()
    asse.set_xlim(0, LARGHEZZA_CM)
    asse.set_ylim(0, ALTEZZA_CM)
    disegnatore = fig.canvas.get_renderer()

    def frazione_figura(x, y, larghezza, altezza):
        return (x / LARGHEZZA_CM, y / ALTEZZA_CM, larghezza / LARGHEZZA_CM, altezza / ALTEZZA_CM)

    def scheda(riquadro, colore=PANNELLO, bordo=BORDO):
        x, y, larghezza, altezza = riquadro
        # Due ombre leggere e sfalsate al posto di una sfocatura.
        for scarto, alfa in ((0.03, 0.05), (0.09, 0.03)):
            asse.add_patch(
                FancyBboxPatch(
                    (x, y - scarto),
                    larghezza,
                    altezza,
                    boxstyle="round,pad=0,rounding_size=0.22",
                    facecolor=TESTO,
                    edgecolor="none",
                    alpha=alfa,
                )
            )
        asse.add_patch(
            FancyBboxPatch(
                (x, y),
                larghezza,
                altezza,
                boxstyle="round,pad=0,rounding_size=0.22",
                facecolor=colore,
                edgecolor=bordo,
                linewidth=0.8,
            )
        )

    def scritta(x, y, testo, dimensione=13, colore=TESTO, peso="normal", **altro):
        return asse.text(
            x,
            y,
            testo,
            fontsize=dimensione,
            color=colore,
            fontweight=peso,
            va=altro.pop("va", "baseline"),
            ha=altro.pop("ha", "left"),
            linespacing=altro.pop("linespacing", 1.25),
            zorder=altro.pop("zorder", 5),
            **altro,
        )

    def occhiello(x, y, testo, colore=TESTO_TENUE):
        return scritta(x, y, testo, 12, colore, "semibold", fontfamily="Bahnschrift")

    def pillola(x, y, testo, colore=TESTO, fondo=PANNELLO_SCURO, dimensione=12, **altro):
        return scritta(
            x,
            y,
            testo,
            dimensione,
            colore,
            bbox={
                "boxstyle": "round,pad=0.35,rounding_size=0.9",
                "facecolor": fondo,
                "edgecolor": "none",
            },
            **altro,
        )

    def bordo_destro(testo) -> float:
        estremo = testo.get_window_extent(disegnatore).x1
        return float(asse.transData.inverted().transform((estremo, 0.0))[0])

    def collega(da, a, colore, verticale=False):
        (x0, y0), (x1, y1) = da, a
        if verticale:
            meta = (y0 + y1) / 2
            punti = [(x0, y0), (x0, meta), (x1, meta), (x1, y1)]
        else:
            meta = (x0 + x1) / 2
            punti = [(x0, y0), (meta, y0), (meta, y1), (x1, y1)]
        curva = Tracciato(
            punti, [Tracciato.MOVETO, Tracciato.CURVE4, Tracciato.CURVE4, Tracciato.CURVE4]
        )
        asse.add_patch(
            PathPatch(curva, facecolor="none", edgecolor=colore, linewidth=1.3, zorder=1)
        )
        asse.plot([x0, x1], [y0, y1], "o", color=colore, markersize=4.5, zorder=2)

    # Imparare: l'archivio intero in una riga, quanti istanti e da quando (dallo store).
    x, y, larghezza, altezza = IMPARA
    scheda(IMPARA)
    cima = y + altezza
    occhiello(x + RIENTRO, cima - 0.48, "LEARN")
    scritta(x + RIENTRO, cima - 1.2, "24 years of ERA5", 19, peso="semibold")
    scritta(x + RIENTRO, cima - 1.8, "the best reconstruction of past weather", 13, TESTO_TENUE)
    scritta(
        x + RIENTRO,
        cima - 2.33,
        f"ERA5, {primo_anno}\u2013{ultimo_anno}: {istanti:,} six-hourly snapshots",
        13,
    )

    # La rete: scheda scura, con la linea del tempo che legge e scrive.
    x, y, larghezza, altezza = MODELLO
    scheda(MODELLO, colore=TESTO, bordo=TESTO)
    cima = y + altezza
    nome = scritta(x + RIENTRO, cima - 0.91, "WindowGist", 26, PANNELLO, "semibold")
    scritta(
        bordo_destro(nome) + 0.45,
        cima - 0.6,
        "a neural network with\n10.6 million weights",
        13,
        GRIGIO_CHIARO,
        va="center",
    )
    passo_barra, larghezza_barra, y_barre = 0.262, 0.15, y + 0.75
    x_ingressi = x + RIENTRO
    x_adesso = x_ingressi + 21 * passo_barra + 0.04
    x_uscite = x_adesso + 0.16
    for numero in range(41):
        uscita = numero >= 21
        x_barra = (
            (x_uscite + (numero - 21) * passo_barra)
            if uscita
            else (x_ingressi + numero * passo_barra)
        )
        asse.add_patch(
            FancyBboxPatch(
                (x_barra, y_barre),
                larghezza_barra,
                0.4,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=ACCENTO if uscita else TESTO_TENUE,
                edgecolor="none",
                zorder=5,
            )
        )
    x_fine = x_uscite + 19 * passo_barra + larghezza_barra
    asse.plot(
        [x_adesso, x_adesso],
        [y_barre - 0.1, y_barre + 0.5],
        color=ACCENTO_CHIARO,
        linewidth=1.2,
        zorder=5,
    )
    scritta(x_ingressi, y_barre + 0.62, "the last 5 days", 12, GRIGIO_CHIARO)
    scritta(x_adesso, y_barre + 0.62, "now", 12, ACCENTO_CHIARO, ha="center")
    scritta(x_fine, y_barre + 0.62, "the next 5 days", 12, PANNELLO, ha="right")
    scritta(x_ingressi, y_barre - 0.48, "every 6 hours, for each 28-km cell", 12, GRIGIO_MEDIO)
    scritta(x_fine, y_barre - 0.48, "in under two minutes", 12, GRIGIO_MEDIO, ha="right")

    # Prevedere: solo dati che escono entro un giorno, tutti fra quelli in tempo reale.
    x, y, larghezza, altezza = PREVEDI
    scheda(PREVEDI)
    cima = y + altezza
    occhiello(x + RIENTRO, cima - 0.48, "FORECAST  \u00b7  EVERY MORNING")
    titolo = scritta(x + RIENTRO, cima - 1.23, "live data only", 19, peso="semibold")
    scritta(bordo_destro(titolo) + 0.35, cima - 1.23, "all available at run time", 13, TESTO_TENUE)
    x_pillola, y_pillola, margine = x + RIENTRO + 0.15, cima - 1.9, x + larghezza - RIENTRO
    for testo in (
        "ECMWF analyses",
        "NASA IMERG rain",
        "Meteosat clouds",
        "satellite snow",
        "1,470 weather stations",
        "INCA at 1 km",
    ):
        etichetta = pillola(x_pillola, y_pillola, testo, va="center_baseline")
        # Il riquadro della pillola sporge di 0,35 corpi per lato.
        ingombro = bordo_destro(etichetta) - x_pillola + 0.15
        if x_pillola + ingombro > margine:
            x_pillola, y_pillola = x + RIENTRO + 0.15, y_pillola - 0.87
            etichetta.set_position((x_pillola, y_pillola))
        x_pillola += ingombro + 0.33

    # Uscita: meta' figura alla previsione vera di oggi per Vigo.
    x, y, larghezza, altezza = PUNTO
    scheda(PUNTO)
    cima = y + altezza
    occhiello(x + RIENTRO, cima - 0.48, "OUT  \u00b7  ONE POINT THAT MATTERS")
    scritta(x + RIENTRO, cima - 1.25, "Vigo di Cadore, 951 m", 22, peso="semibold")
    scritta(
        x + RIENTRO,
        cima - 1.87,
        f"live forecast of {emissione:%d %b %Y}, {emissione:%H} UTC",
        13,
        TESTO_TENUE,
    )
    ore = np.array([float(riga["scadenza_h"]) for riga in righe_vigo])
    media = np.array([float(riga["t2m"]) for riga in righe_vigo])
    deviazione = np.array([float(riga["t2m_std"]) for riga in righe_vigo])
    neve = {
        int(float(riga["scadenza_h"])): float(riga["p_neve24_ge_1mm"])
        for riga in righe_vigo
        if riga["p_neve24_ge_1mm"] != "nan"
    }
    giorni = [24 * numero for numero in range(1, 6)]
    etichette_giorni = [
        f"{datetime.fromisoformat(riga['valida_locale']):%a} {datetime.fromisoformat(riga['valida_locale']).day}"
        for riga in righe_vigo
        if int(float(riga["scadenza_h"])) in [ora - 12 for ora in giorni]
    ]
    x_grafico, larghezza_grafico = x + 1.65, larghezza - 2.1
    scritta(x + RIENTRO, cima - 2.55, "temperature \u00b1 1\u03c3 (\u00b0C)", 12, TESTO_TENUE)
    temperatura = fig.add_axes(frazione_figura(x_grafico, y + 3.83, larghezza_grafico, 2.8))
    temperatura.set_facecolor(PANNELLO)
    temperatura.fill_between(
        ore, media - deviazione, media + deviazione, color=GRIGIO_CHIARO, alpha=0.55, linewidth=0
    )
    temperatura.plot(ore, media, color=TESTO, linewidth=1.6)
    basso = float(np.floor((media - deviazione).min() - 1.0))
    alto = float(np.ceil((media + deviazione).max() + 1.0))
    temperatura.set_ylim(basso, alto)
    if basso < 0 < alto:
        # Lo zero conta per la neve: la linea dello zero e' un po' piu' scura delle altre.
        temperatura.axhline(0.0, color=GRIGIO_CHIARO, linewidth=1.0, zorder=0)
    temperatura.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10], integer=True))
    temperatura.yaxis.set_major_formatter(
        FuncFormatter(lambda valore, _: f"{round(valore):d}\u00b0".replace("-", "\u2212"))
    )
    temperatura.grid(axis="y", color=GRIGLIA, linewidth=0.8)
    temperatura.set_xlim(0, 120)
    temperatura.set_xticks([])
    for lato in ("top", "right", "left", "bottom"):
        temperatura.spines[lato].set_visible(False)
    temperatura.tick_params(colors=TESTO_TENUE, labelsize=12, length=0, pad=5)
    # Probabilita' di neve sotto, sulla stessa scala dei tempi.
    scritta(x + RIENTRO, y + 3.13, "chance of \u2265 1 mm of snow in 24 h", 12, LAGO)
    probabilita = fig.add_axes(frazione_figura(x_grafico, y + 0.83, larghezza_grafico, 1.9))
    probabilita.set_facecolor(PANNELLO)
    probabilita.set_xlim(0, 120)
    probabilita.set_ylim(0, 1.25)
    for ora in giorni:
        valore = neve.get(ora, 0.0)
        probabilita.bar(ora - 12, valore, width=16, color=LAGO, alpha=0.25, linewidth=0)
        probabilita.text(
            ora - 12,
            valore + 0.05,
            f"{valore:.0%}",
            ha="center",
            va="bottom",
            fontsize=13,
            color=LAGO,
            fontweight="semibold",
        )
    probabilita.set_yticks([])
    for lato in ("top", "right", "left"):
        probabilita.spines[lato].set_visible(False)
    probabilita.spines["bottom"].set_color(BORDO)
    probabilita.set_xticks([ora - 12 for ora in giorni], etichette_giorni)
    probabilita.tick_params(colors=TESTO_TENUE, labelsize=12, length=0, pad=6)
    for grafico in (temperatura, probabilita):
        for ora in giorni[:-1]:
            grafico.axvline(ora, color=GRIGLIA, linewidth=0.8, zorder=0)

    centro_x = IMPARA[0] + IMPARA[2] / 2
    collega(
        (centro_x, IMPARA[1]), (centro_x, MODELLO[1] + MODELLO[3]), GRIGIO_MEDIO, verticale=True
    )
    collega(
        (centro_x, PREVEDI[1] + PREVEDI[3]), (centro_x, MODELLO[1]), GRIGIO_MEDIO, verticale=True
    )
    collega(
        (MODELLO[0] + MODELLO[2], MODELLO[1] + MODELLO[3] / 2),
        (PUNTO[0], PUNTO[1] + PUNTO[3] / 2),
        ACCENTO,
    )
    print(salva_png(fig, "03_idea.png"))


if __name__ == "__main__":
    main()
