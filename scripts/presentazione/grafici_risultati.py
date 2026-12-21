"""Grafici dei risultati sul periodo riservato R (01/10/2023-30/09/2025), dal log della valutazione.

Legge il log di `scripts/valuta_periodo_r.py` (aperto una sola volta il 23/11/2026, fold 82,
epoca 35, ingressi ERA5): MAE della temperatura per giorno di scadenza contro persistenza e
climatologia, Brier skill score della neve fresca a 24 h per soglia contro ERA5 e contro i
campi neve Meteotrentino. Salva due PNG e i numeri estratti in `risultati_r.json`, conservando il
blocco `aggregati` (scritto a mano dalle righe del log, citato da diapositive e note).

Uso:
    python scripts/presentazione/grafici_risultati.py --log %TEMP%/dwf_bench/valuta_periodo_r.log
    python scripts/presentazione/grafici_risultati.py --solo-grafici
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from grafica import (
    ACCENTO,
    ACCENTO_CHIARO,
    ACCENTO_SCURO,
    CARTELLA_MEDIA,
    GRIGIO_MEDIO,
    GRIGLIA,
    SFONDO,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)
from matplotlib.lines import Line2D

# Riquadro di ciascun grafico sulla diapositiva 9 (`contenuti.py`), in cm.
RIQUADRO_CM = (12.5, 6.6)
# Corpo di ogni scritta: la figura e' grande quanto il riquadro, quindi sono i pt proiettati.
CORPO = 11.0
LOG_PREDEFINITO = Path(os.environ.get("TEMP", ".")) / "dwf_bench" / "valuta_periodo_r.log"
RIGA_GIORNO = re.compile(
    r"^(\S+)\s+(\w+)\s+g(\d)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+"
    r"([-+\d.]+)%\s+\[([-+\d.]+), ([-+\d.]+)\]\s+\|\s+([-+\d.]+)%"
)
RIGA_SOGLIA = re.compile(
    r"^(\S+)\s+(\d+)\s+(\d)\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+"
    r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\] \| ([-\d.]+) \["
)
RIGA_CAMPI = re.compile(
    r"^(\S+)\s+(\d+)\s+(\d)\s+\d+\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+"
    r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\] \| ([-\d.]+) \[([-\d.]+), ([-\d.]+)\]"
)


def leggi_log(percorso: Path) -> dict[str, object]:
    righe = percorso.read_text(encoding="utf-8").splitlines()
    sezione = ""
    giorni: dict[str, dict[str, list]] = {}
    soglie: dict[str, dict[str, list]] = {}
    campi: dict[str, dict[str, list]] = {}
    for riga in righe:
        if riga.startswith("######## griglia, anno intero"):
            sezione = "anno"
        elif riga.startswith("######## griglia, inverni"):
            sezione = "inverni"
        elif riga.startswith("== H: teste per soglia contro ERA5"):
            sezione = "soglie"
        elif riga.startswith("== H: affidabilita'"):
            sezione = ""
        elif riga.startswith("== H contro i campi neve Meteotrentino"):
            sezione = "campi"
        elif riga.startswith("== SWE nei giorni"):
            sezione = ""
        if sezione == "anno" and (trovata := RIGA_GIORNO.match(riga)):
            gruppo, metrica = trovata.group(1), trovata.group(2)
            voce = giorni.setdefault(
                f"{gruppo}|{metrica}", {"H": [], "persistenza": [], "climatologia": []}
            )
            voce["H"].append(float(trovata.group(4)))
            voce["persistenza"].append(float(trovata.group(5)))
            voce["climatologia"].append(float(trovata.group(6)))
        elif sezione == "soglie" and (trovata := RIGA_SOGLIA.match(riga)):
            gruppo, soglia = trovata.group(1), trovata.group(2)
            voce = soglie.setdefault(f"{gruppo}|{soglia}", {"bss": [], "basso": [], "alto": []})
            voce["bss"].append(float(trovata.group(4)))
            voce["basso"].append(float(trovata.group(5)))
            voce["alto"].append(float(trovata.group(6)))
        elif sezione == "campi" and (trovata := RIGA_CAMPI.match(riga)):
            gruppo, soglia = trovata.group(1), trovata.group(2)
            voce = campi.setdefault(
                f"{gruppo}|{soglia}", {"H": [], "basso": [], "alto": [], "ERA5": []}
            )
            voce["H"].append(float(trovata.group(4)))
            voce["basso"].append(float(trovata.group(5)))
            voce["alto"].append(float(trovata.group(6)))
            voce["ERA5"].append(float(trovata.group(7)))
    if not giorni or not soglie or not campi:
        raise SystemExit(f"{percorso}: sezioni attese non trovate")
    return {"per_giorno": giorni, "soglie_era5": soglie, "campi_meteotrentino": campi}


def stile_assi(asse) -> None:
    asse.set_facecolor(SFONDO)
    for lato in ("top", "right"):
        asse.spines[lato].set_visible(False)
    for lato in ("left", "bottom"):
        asse.spines[lato].set_color(TESTO_TENUE)
    asse.tick_params(colors=TESTO_TENUE, labelsize=CORPO, length=3, pad=2.5)
    asse.grid(axis="y", color=GRIGLIA, linewidth=0.5)
    asse.set_axisbelow(True)
    asse.set_xticks(np.arange(1, 6))
    asse.set_xlim(0.6, 5.4)
    asse.set_xlabel("forecast day", fontsize=CORPO, labelpad=2)


def legenda_in_testa(fig, maniglie=None) -> None:
    fig.legend(
        handles=maniglie,
        frameon=False,
        fontsize=CORPO,
        labelcolor=TESTO,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.085, 1.0),
        handlelength=1.2,
        columnspacing=1.0,
    )


def grafico_temperatura(numeri: dict) -> Path:
    fig = figura_cm(*RIQUADRO_CM)
    giorni = np.arange(1, 6)
    for posizione, (gruppo, titolo) in enumerate(
        (
            ("dominio/tutte", "whole domain, 104,661 cells"),
            ("dolomiti/tutte", "Dolomites, 160 cells"),
        )
    ):
        asse = fig.add_axes((0.1 + 0.47 * posizione, 0.18, 0.39, 0.59))
        stile_assi(asse)
        voce = numeri["per_giorno"][f"{gruppo}|t2m_mae_c"]
        for chiave, colore, etichetta, spessore, tratto in (
            ("H", ACCENTO, "WindowGist", 2.2, "-"),
            ("persistenza", GRIGIO_MEDIO, "persistence (last day)", 1.3, "-"),
            ("climatologia", TESTO_TENUE, "climatology", 1.1, "--"),
        ):
            asse.plot(
                giorni,
                voce[chiave],
                color=colore,
                linewidth=spessore,
                linestyle=tratto,
                marker="o",
                markersize=3.5,
                label=etichetta,
                zorder=3 if chiave == "H" else 2,
            )
        for giorno, valore in zip(giorni, voce["H"], strict=True):
            asse.annotate(
                f"{valore:.2f}",
                (giorno, valore),
                textcoords="offset points",
                xytext=(0, -13),
                ha="center",
                color=ACCENTO_SCURO,
                fontsize=CORPO,
                fontweight="semibold",
            )
        asse.set_ylim(0, 3.8)
        asse.set_title(titolo, color=TESTO, fontsize=CORPO, loc="left", pad=4)
        if posizione == 0:
            asse.set_ylabel("temperature MAE (\u00b0C)", fontsize=CORPO)
            legenda_in_testa(fig)
    return salva_png(fig, "09_r_temperatura.png")


def grafico_neve(numeri: dict) -> Path:
    fig = figura_cm(*RIQUADRO_CM)
    giorni = np.arange(1, 6)
    colori = (("1", ACCENTO_SCURO), ("10", ACCENTO), ("20", ACCENTO_CHIARO))
    maniglie = [
        Line2D([], [], color=colore, linewidth=1.8, marker="o", markersize=3.5, label=etichetta)
        for (_, colore), etichetta in zip(
            colori, ("\u2265 1 mm", "\u2265 10 mm", "\u2265 20 mm"), strict=True
        )
    ]
    maniglie.append(
        Line2D([], [], color=TESTO_TENUE, linewidth=1.0, linestyle="--", label="ERA5 yes/no")
    )
    legenda_in_testa(fig, maniglie)
    asse = fig.add_axes((0.1, 0.18, 0.39, 0.59))
    stile_assi(asse)
    for soglia, colore in colori:
        voce = numeri["soglie_era5"][f"dolomiti/tutte|{soglia}"]
        bss = np.array(voce["bss"][:5])
        asse.fill_between(giorni, voce["basso"][:5], voce["alto"][:5], color=colore, alpha=0.15)
        asse.plot(giorni, bss, color=colore, linewidth=1.8, marker="o", markersize=3.5)
    asse.axhline(0, color=TESTO_TENUE, linewidth=0.7)
    asse.set_ylim(-0.1, 0.7)
    asse.set_ylabel("fresh-snow skill (BSS)", fontsize=CORPO)
    asse.set_title("vs ERA5, Dolomites", color=TESTO, fontsize=CORPO, loc="left", pad=4)

    asse = fig.add_axes((0.57, 0.18, 0.39, 0.59))
    stile_assi(asse)
    for soglia, colore in colori[:2]:
        voce = numeri["campi_meteotrentino"][f"tutti|{soglia}"]
        asse.fill_between(giorni, voce["basso"][:5], voce["alto"][:5], color=colore, alpha=0.15)
        asse.plot(giorni, voce["H"][:5], color=colore, linewidth=1.8, marker="o", markersize=3.5)
        asse.plot(giorni, voce["ERA5"][:5], color=colore, linewidth=1.0, linestyle="--")
    asse.axhline(0, color=TESTO_TENUE, linewidth=0.7)
    asse.set_ylim(-0.1, 0.7)
    asse.set_title("vs 37 Meteotrentino fields", color=TESTO, fontsize=CORPO, loc="left", pad=4)
    return salva_png(fig, "09_r_neve.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, default=LOG_PREDEFINITO)
    parser.add_argument(
        "--solo-grafici",
        action="store_true",
        help="ridisegna i PNG da risultati_r.json, senza il log",
    )
    args = parser.parse_args()
    imposta_carattere()
    if args.solo_grafici:
        salvati = json.loads((CARTELLA_MEDIA / "risultati_r.json").read_text(encoding="utf-8"))
        for percorso in (grafico_temperatura(salvati), grafico_neve(salvati)):
            print(percorso)
        return
    numeri = leggi_log(args.log)
    CARTELLA_MEDIA.mkdir(parents=True, exist_ok=True)
    destinazione = CARTELLA_MEDIA / "risultati_r.json"
    precedente = (
        json.loads(destinazione.read_text(encoding="utf-8")) if destinazione.exists() else {}
    )
    aggregati = {"aggregati": precedente["aggregati"]} if "aggregati" in precedente else {}
    destinazione.write_text(
        json.dumps(
            {"fonte": "scripts/valuta_periodo_r.py, log del 23/11/2026", **numeri, **aggregati},
            indent=1,
        ),
        encoding="utf-8",
    )
    for percorso in (grafico_temperatura(numeri), grafico_neve(numeri)):
        print(percorso)


if __name__ == "__main__":
    main()
