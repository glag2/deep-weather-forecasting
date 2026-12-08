"""Percorsi delle versioni di WindowGist nello spazio dei sei errori di validazione, ridotti a 2D (PCA).

Le corse della ricetta a 6 h e 5 giorni sul fold 94 hanno la stessa validazione (200 previsioni, slot
35190-35389) e `history.json` registra a ogni epoca sei errori: MAE di t2m, della velocita' del vento e
della nuvolosita', Brier e MAE della pioggia, MAE della frazione di neve. Lo script li standardizza su
tutti i punti, ne fa la PCA con la SVD di numpy e disegna ogni corsa come un percorso epoca per epoca
nelle prime due componenti: a sinistra tutto l'addestramento, a destra lo zoom sulle ultime epoche.
La prima componente pesa i sei errori quasi allo stesso modo: verso destra l'errore complessivo cala.
Scrive `15_traiettorie.png` (riquadro di 31 x 10,6 cm, corpi a 11 pt) e `traiettorie.json` in
`docs/presentazione/media`.

Uso:
    python scripts/presentazione/grafico_traiettorie.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json

import numpy as np
from grafica import (
    ACCENTO,
    BORDO,
    CARTELLA_MEDIA,
    GELO,
    GRIGIO_MEDIO,
    LAGO,
    LARICE,
    PANNELLO,
    PINO,
    PROJECT_ROOT,
    PRUGNA,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)
from matplotlib.patches import FancyArrowPatch, Rectangle

NOME_PNG = "15_traiettorie.png"
NOME_JSON = "traiettorie.json"
LARGHEZZA_CM, ALTEZZA_CM = 31.0, 10.6
CORPO = 11.0
FOLD = 94
METRICHE = {
    "t2m_mae_celsius": "temperature MAE",
    "wind_speed_mae_m_s": "wind speed MAE",
    "tcc_mae_percentage_points": "cloud cover MAE",
    "tp_brier": "rain Brier score",
    "tp_amount_mae_mm": "rain amount MAE",
    "sf_fraction_mae": "snow fraction MAE",
}
# Corsa, etichetta, colore, tratteggio; in ordine di progetto. La replica misura il rumore fra semi.
CORSE = [
    ("h_6h_5g_base40", "baseline", GRIGIO_MEDIO, "-"),
    ("h_6h_5g_sat40", "+ satellite clouds, snow", GELO, "-"),
    ("h_6h_5g_sat_quota40", "+ winds, humidity aloft", LAGO, "-"),
    ("h_6h_5g_sat_quota40_replica", "same, other seed", LAGO, ":"),
    ("h_6h_5g_stazioni_punti40", "+ stations as tokens", PINO, "-"),
    ("h_6h_5g_stazioni40", "stations on grid (dropped)", PRUGNA, "--"),
    ("h_6h_5g_sat_neve40", "snow heads (dropped)", ACCENTO, "--"),
    ("h_6h_5g_finale", "final recipe (frozen, ep. 45)", LARICE, "-"),
]
PRIMA_EPOCA_ZOOM = 30


def leggi_storie() -> dict[str, list[dict]]:
    storie = {}
    for corsa, *_ in CORSE:
        percorso = PROJECT_ROOT / "models" / corsa / f"fold_{FOLD}" / "history.json"
        storie[corsa] = json.loads(percorso.read_text(encoding="utf-8"))
    return storie


def componenti_principali(storie: dict[str, list[dict]]) -> dict:
    """Errori standardizzati su tutti i punti e proiettati sulle prime due componenti."""
    righe = [
        [epoca["val_components"][nome] for nome in METRICHE]
        for corsa in storie
        for epoca in storie[corsa]
    ]
    errori = np.asarray(righe, dtype=float)
    media, scarto = errori.mean(axis=0), errori.std(axis=0)
    standard = (errori - media) / scarto
    _, valori_singolari, assi = np.linalg.svd(standard, full_matrices=False)
    # Verso destra l'errore complessivo cala: la prima componente punta dove i sei errori scendono.
    if assi[0].sum() > 0:
        assi[0] = -assi[0]
    varianza = valori_singolari**2 / np.sum(valori_singolari**2)
    proiezione = standard @ assi[:2].T
    punti, inizio = {}, 0
    for corsa, storia in storie.items():
        fine = inizio + len(storia)
        punti[corsa] = proiezione[inizio:fine]
        inizio = fine
    # Direzione "tutti i sei errori piu' bassi" nel piano delle due componenti.
    meno_errore = assi[:2] @ (-np.ones(len(METRICHE)) / np.sqrt(len(METRICHE)))
    return {
        "punti": punti,
        "varianza": varianza,
        "assi": assi,
        "media": media,
        "scarto": scarto,
        "meno_errore": meno_errore,
    }


def epoca_migliore(storia: list[dict]) -> int:
    return min(range(len(storia)), key=lambda indice: storia[indice]["val_loss"])


def disegna(storie: dict[str, list[dict]], pca: dict) -> None:
    imposta_carattere()
    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM)
    intero = fig.add_axes((0.045, 0.16, 0.27, 0.72))
    zoom = fig.add_axes((0.37, 0.16, 0.34, 0.72))
    for asse in (intero, zoom):
        asse.set_facecolor(PANNELLO)
        for bordo in asse.spines.values():
            bordo.set_color(BORDO)
        asse.tick_params(labelsize=CORPO, colors=TESTO_TENUE, length=0)
        asse.grid(color=BORDO, linewidth=0.6)
        asse.set_axisbelow(True)
    varianza = pca["varianza"]
    for corsa, etichetta, colore, tratto in CORSE:
        punti = pca["punti"][corsa]
        storia = storie[corsa]
        spessore = 2.4 if corsa == "h_6h_5g_finale" else 1.6
        intero.plot(punti[:, 0], punti[:, 1], tratto, color=colore, linewidth=spessore * 0.7)
        intero.plot(punti[0, 0], punti[0, 1], "o", color=colore, markersize=4)
        da = next(i for i, epoca in enumerate(storia) if epoca["epoch"] >= PRIMA_EPOCA_ZOOM)
        zoom.plot(
            punti[da:, 0], punti[da:, 1], tratto, color=colore, linewidth=spessore, label=etichetta
        )
        migliore = epoca_migliore(storia)
        zoom.plot(
            punti[migliore, 0],
            punti[migliore, 1],
            "o",
            color=colore,
            markersize=8,
            markeredgecolor=TESTO,
            markeredgewidth=0.6,
        )
    # Riquadro dello zoom sul pannello di sinistra.
    zoom.autoscale()
    (x0, x1), (y0, y1) = zoom.get_xlim(), zoom.get_ylim()
    intero.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=TESTO_TENUE,
            linewidth=1.0,
            linestyle="--",
        )
    )
    # Freccia "meno errore su tutti e sei" nel pannello di sinistra.
    direzione = pca["meno_errore"] / np.linalg.norm(pca["meno_errore"])
    xmin, xmax = intero.get_xlim()
    lunghezza = 0.35 * (xmax - xmin)
    ymin, ymax = intero.get_ylim()
    partenza = np.array([xmin + 0.12 * (xmax - xmin), ymin + 0.18 * (ymax - ymin)])
    intero.add_patch(
        FancyArrowPatch(
            partenza,
            partenza + lunghezza * direzione,
            arrowstyle="-|>",
            mutation_scale=16,
            color=TESTO,
            linewidth=1.4,
        )
    )
    intero.text(
        partenza[0],
        partenza[1] - 0.07 * (ymax - ymin),
        "all six errors lower",
        fontsize=CORPO,
        color=TESTO,
        va="top",
    )
    intero.set_title("whole training, from epoch 0", fontsize=CORPO, color=TESTO, loc="left")
    zoom.set_title(
        f"zoom: epochs {PRIMA_EPOCA_ZOOM} onwards; dot = best validation epoch",
        fontsize=CORPO,
        color=TESTO,
        loc="left",
    )
    intero.set_xlabel(
        f"1st component ({100 * varianza[0]:.0f}% of variance): lower error \u2192", fontsize=CORPO
    )
    intero.set_ylabel(f"2nd component, {100 * varianza[1]:.0f}%", fontsize=CORPO)
    zoom.set_xlabel("lower overall error \u2192", fontsize=CORPO)
    zoom.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=CORPO,
        frameon=False,
        handlelength=2.2,
    )
    salva_png(fig, NOME_PNG)


def scrivi_json(storie: dict[str, list[dict]], pca: dict) -> None:
    corse = []
    for corsa, etichetta, *_ in CORSE:
        storia = storie[corsa]
        migliore = epoca_migliore(storia)
        corse.append(
            {
                "corsa": corsa,
                "etichetta": etichetta,
                "epoca_migliore": storia[migliore]["epoch"],
                "errori_epoca_migliore": {
                    nome: storia[migliore]["val_components"][nome] for nome in METRICHE
                },
                "punti": [
                    [round(float(x), 4), round(float(y), 4), epoca["epoch"]]
                    for (x, y), epoca in zip(pca["punti"][corsa], storia, strict=True)
                ],
            }
        )
    contenuto = {
        "descrizione": "PCA dei sei errori di validazione per epoca (standardizzati su tutti i punti) delle corse a 6 h e 5 giorni del fold 94, stessa validazione di 200 previsioni (slot 35190-35389); scritto da scripts/presentazione/grafico_traiettorie.py",
        "metriche": list(METRICHE),
        "varianza_spiegata": [round(float(v), 4) for v in pca["varianza"][:3]],
        "carichi": {
            "componente_1": [round(float(v), 3) for v in pca["assi"][0]],
            "componente_2": [round(float(v), 3) for v in pca["assi"][1]],
        },
        "corse": corse,
    }
    (CARTELLA_MEDIA / NOME_JSON).write_text(
        json.dumps(contenuto, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def main() -> None:
    storie = leggi_storie()
    pca = componenti_principali(storie)
    disegna(storie, pca)
    scrivi_json(storie, pca)
    print(f"{NOME_PNG} e {NOME_JSON}: varianza spiegata {np.round(100 * pca['varianza'][:2], 1)}%")


if __name__ == "__main__":
    main()
