"""Curva di apprendimento reale della finale (fold 94): perdita e errore di temperatura per epoca.

Legge `models/h_6h_5g_finale/fold_94/history.json` (perdita di addestramento e di validazione,
MAE di t2m sulla validazione) e segna l'epoca congelata dal metadata del checkpoint. Disegnata
grande quanto il suo riquadro nella diapositiva, accanto alla GIF `gif_addestramento.py`.

Uso:
    python scripts/presentazione/grafico_addestramento.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json

import numpy as np
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    GRIGIO_MEDIO,
    GRIGLIA,
    PROJECT_ROOT,
    SFONDO,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)

CARTELLA = PROJECT_ROOT / "models" / "h_6h_5g_finale" / "fold_94"
# Riquadro della curva nella diapositiva 8 (`contenuti.py`), in cm.
RIQUADRO_CM = (13.8, 10.4)
# Corpo di ogni scritta: la figura e' grande quanto il riquadro, quindi sono i pt proiettati.
CORPO = 11.0


def leggi_cronologia() -> dict[str, np.ndarray]:
    voci = json.loads((CARTELLA / "history.json").read_text(encoding="utf-8"))
    return {
        "epoca": np.array([voce["epoch"] for voce in voci]),
        "train": np.array([voce["train_loss"] for voce in voci]),
        "val": np.array([voce["val_loss"] for voce in voci]),
        "mae": np.array([voce["val_components"]["t2m_mae_celsius"] for voce in voci]),
        "ore": np.cumsum([voce["seconds"] for voce in voci]) / 3600.0,
    }


def main() -> None:
    imposta_carattere()
    cronologia = leggi_cronologia()
    metadati = json.loads((CARTELLA / "metadata.json").read_text(encoding="utf-8"))
    migliore = int(np.argmin(cronologia["val"]))
    # Le epoche si contano da 0, nella cronologia come nel metadata e nei log.
    epoche = cronologia["epoca"]
    if (
        abs(cronologia["val"][migliore] - float(metadati["val_loss"])) > 1e-6
        or epoche[migliore] != metadati["epoch"]
    ):
        raise SystemExit(
            f"epoca migliore {epoche[migliore]} diversa dal checkpoint {metadati['epoch']}"
        )

    fig = figura_cm(*RIQUADRO_CM)
    asse = fig.add_axes((0.12, 0.45, 0.85, 0.4))
    asse.set_facecolor(SFONDO)
    for lato in ("top", "right"):
        asse.spines[lato].set_visible(False)
    for lato in ("left", "bottom"):
        asse.spines[lato].set_color(TESTO_TENUE)
    asse.tick_params(colors=TESTO_TENUE, labelsize=CORPO, length=3, pad=2.5)
    asse.grid(color=GRIGLIA, linewidth=0.5)
    asse.plot(
        epoche,
        cronologia["train"],
        color=GRIGIO_MEDIO,
        linewidth=1.5,
        label="training loss (1,024 random windows)",
    )
    asse.plot(
        epoche,
        cronologia["val"],
        color=ACCENTO,
        linewidth=2.0,
        label="validation loss (200 windows, Feb-Apr 2026)",
    )
    asse.axvline(epoche[migliore], ymax=0.6, color=ACCENTO_SCURO, linewidth=1.0, linestyle="--")
    asse.plot(
        epoche[migliore], cronologia["val"][migliore], "o", color=ACCENTO_SCURO, markersize=5
    )
    asse.annotate(
        f"frozen: epoch {epoche[migliore]}\nvalidation {cronologia['val'][migliore]:.4f}",
        (epoche[migliore], cronologia["val"][migliore]),
        textcoords="offset points",
        xytext=(8, 20),
        color=ACCENTO_SCURO,
        fontsize=CORPO,
    )
    asse.set_ylabel("loss (lower is better)", fontsize=CORPO)
    asse.legend(frameon=False, labelcolor=TESTO, fontsize=CORPO, loc="upper right")
    asse.set_ylim(min(cronologia["train"].min(), cronologia["val"].min()) - 0.1, 4.6)

    asse2 = fig.add_axes((0.12, 0.1, 0.85, 0.22))
    asse2.set_facecolor(SFONDO)
    for lato in ("top", "right"):
        asse2.spines[lato].set_visible(False)
    for lato in ("left", "bottom"):
        asse2.spines[lato].set_color(TESTO_TENUE)
    asse2.tick_params(colors=TESTO_TENUE, labelsize=CORPO, length=3, pad=2.5)
    asse2.grid(color=GRIGLIA, linewidth=0.5)
    asse2.plot(epoche, cronologia["mae"], color=ACCENTO, linewidth=2.0)
    asse2.set_title(
        "validation T2m error (\u00b0C)", color=TESTO, fontsize=CORPO, loc="left", pad=3
    )
    asse2.set_xlabel("epoch", fontsize=CORPO, labelpad=2)
    asse2.set_xlim(asse.get_xlim())
    asse2.annotate(
        f"{cronologia['mae'][0]:.2f}",
        (epoche[0], cronologia["mae"][0]),
        textcoords="offset points",
        xytext=(6, -4),
        color=TESTO_TENUE,
        fontsize=CORPO,
        va="top",
    )
    asse2.annotate(
        f"{cronologia['mae'][migliore]:.2f}",
        (epoche[migliore], cronologia["mae"][migliore]),
        textcoords="offset points",
        xytext=(0, 8),
        color=ACCENTO_SCURO,
        fontsize=CORPO,
        ha="center",
    )
    fig.text(
        0.12,
        0.965,
        f"Final training run: {len(epoche)} epochs (0 to {epoche[-1]}) in {cronologia['ore'][-1]:.0f} h "
        f"on the laptop GPU;\nreaching epoch {epoche[migliore]} took {cronologia['ore'][migliore]:.1f} h",
        color=TESTO_TENUE,
        fontsize=CORPO,
        va="top",
    )
    print(salva_png(fig, "08_curva_apprendimento.png"), f"migliore {epoche[migliore]}")


if __name__ == "__main__":
    main()
