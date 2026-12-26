"""Grafico del README: errore di WindowGist e di ECMWF IFS per giorno di previsione alle stazioni.

Legge i numeri gia' calcolati da `confronto_ifs.py` (`docs/presentazione/media/confronto_ifs.json`)
e scrive `image/README/confronto_ecmwf.png`. Il termine di paragone e' solo il modello di ECMWF.

Uso:
    python scripts/presentazione/grafico_ecmwf.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RADICE = Path(__file__).resolve().parents[2]
NUMERI = RADICE / "docs" / "presentazione" / "media" / "confronto_ifs.json"
USCITA = RADICE / "image" / "README" / "confronto_ecmwf.png"
SFONDO, TESTO, TENUE, GRIGLIA = "#F8F7F4", "#1D1D1B", "#66645F", "#E6E4DF"
SERIE = (("H", "WindowGist", "#E8553D", 3.2), ("IFS", "ECMWF IFS", "#0F7C77", 3.2))


def main() -> None:
    numeri = json.loads(NUMERI.read_text(encoding="utf-8"))
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figura, assi = plt.subplots(1, 2, figsize=(10, 4.3), dpi=130, facecolor=SFONDO)
    riquadri = (
        ("t2m_mae", "2 m temperature, MAE (\u00b0C)", (1.5, 3.0), "{:.2f}"),
        ("pioggia_brier", "Rain yes/no in 6 h, Brier score", (0.12, 0.24), "{:.3f}"),
    )
    for asse, (chiave, titolo, limiti, formato) in zip(assi, riquadri, strict=True):
        valori = numeri["ampio"][chiave]["per_modello"]
        giorni = range(1, len(valori["H"]) + 1)
        for nome, etichetta, colore, spessore in SERIE:
            asse.plot(giorni, valori[nome], "o-", color=colore, lw=spessore, ms=7, label=etichetta)
            altro = valori["IFS" if nome == "H" else "H"]
            for giorno, valore, confronto in zip(giorni, valori[nome], altro, strict=True):
                sopra = valore > confronto
                asse.annotate(
                    formato.format(valore),
                    (giorno, valore),
                    xytext=(0, 9 if sopra else -18),
                    textcoords="offset points",
                    ha="center",
                    fontsize=11,
                    color=colore,
                )
        asse.set_title(titolo, loc="left", fontsize=13, color=TESTO, pad=10)
        asse.set_ylim(*limiti)
        asse.set_xlim(0.6, 5.4)
        asse.set_xticks(list(giorni), [f"day {giorno}" for giorno in giorni])
        asse.tick_params(colors=TENUE, labelsize=11)
        asse.set_facecolor(SFONDO)
        asse.grid(axis="y", color=GRIGLIA)
        asse.set_axisbelow(True)
        asse.spines[["top", "right"]].set_visible(False)
        asse.spines[["left", "bottom"]].set_color(TENUE)
    voci, nomi = assi[0].get_legend_handles_labels()
    figura.legend(
        voci,
        nomi,
        loc="upper left",
        bbox_to_anchor=(0.05, 1.0),
        ncols=2,
        frameon=False,
        fontsize=13,
    )
    figura.tight_layout(rect=(0, 0, 1, 0.92))
    figura.savefig(USCITA, facecolor=SFONDO)
    print(USCITA)


if __name__ == "__main__":
    main()
