"""Figure statiche delle diapositive 7 e 13 dai loro JSON in `docs/presentazione/media`.

- `06_decisioni.png`, diapositiva 7 (riquadro di 7,2 x 7,95 cm accanto alla GIF della verifica): una
  riga per decisione presa con un confronto appaiato, la scritta sopra la barra, con la variazione %
  della metrica che ha deciso (negativa = meglio), l'intervallo al 95% e il colore dell'esito
  (`decisioni.json`); punto vuoto se l'intervallo comprende lo zero.
- `11_errore_per_giorno.png`, diapositiva 13 (riquadro di 7,2 x 3,4 cm): MAE di t2m per giorno di
  scadenza alle stazioni ARPAV del riquadro INCA, che INCA non usa, della versione con INCA a 1 km e
  del prodotto al punto del modello congelato, con la variazione di ogni giorno
  (`innesto_errore_per_giorno.json`).

Prima di disegnare, lo script rifa' dalle somme salvate delle valutazioni (`confronto` nei JSON:
`valutazione_quota_val_ifs.npz` di `valuta_per_quota.py` e `valutazione_innesto_*.npz` di
`valuta_innesto.py`, con i loro blocchi di 5 giorni) variazioni e MAE, che devono tornare con i
rapporti citati, e vi scrive gli intervalli al 95% jackknife-t
(`dwf.valutazione_quota.intervallo_variazione_relativa`, in uso dal 05/12/2026) con `esclude_zero`.
Gli intervalli dei rapporti, con cui si e' deciso, restano in `*_al_giudizio`. Ogni altro numero dei
JSON porta il file e la riga del rapporto da cui viene. Le figure sono grandi quanto i riquadri,
quindi i corpi sono quelli proiettati: 11 pt.

Uso:
    python scripts/presentazione/grafici_decisioni.py [--solo-grafici]
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    BORDO,
    CARTELLA_MEDIA,
    LAGO,
    PANNELLO,
    PINO,
    PROJECT_ROOT,
    SFONDO,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)
from matplotlib.patches import Rectangle

from dwf.config import Config
from dwf.valutazione_quota import (
    INDICE,
    METRICHE,
    blocchi_di_giorni,
    intervallo_variazione_relativa,
)

DECISIONI = CARTELLA_MEDIA / "decisioni.json"
ERRORE_PER_GIORNO = CARTELLA_MEDIA / "innesto_errore_per_giorno.json"
# Fold e blocchi di giorni delle valutazioni salvate (`valuta_per_quota.py`, `valuta_innesto.py`).
FOLD, GIORNI_PER_BLOCCO = 94, 5
CORPO = 11.0
PT_PER_CM = 72.0 / 2.54
MARGINE = 0.8
# Esito: parola della legenda, colore del segno, colore della cifra (il corallo scuro regge il contrasto).
ESITI = {"tenuta": ("kept", PINO, PINO), "scartata": ("dropped", ACCENTO, ACCENTO_SCURO)}

# Decisioni: riquadro in cm, asse delle variazioni in %, quote in pt dall'alto della figura.
RIQUADRO_DECISIONI = (7.2, 7.95)
ASSE_PCT, TACCHE_PCT = (-3.3, 12.6), (-2, 0, 2, 4, 6, 8, 10)
Y_LEGENDA, Y_PRIMA_RIGA, PASSO_RIGA, SOTTO_SCRITTA = 7.0, 22.0, 27.5, 12.0
DIDASCALIA = "Open dot: crosses zero with the stricter\ninterval of 5 December; decided before it"

# Errore per giorno: riquadro in cm, quote in pt dall'alto, barre in pt.
RIQUADRO_ERRORE = (7.2, 3.4)
Y_LEGENDA_ERRORE, Y_CIMA, Y_BASE = 6.5, 16.0, 68.0
LARGO_BARRA, FRA_BARRE = 15.5, 1.5
SERIE = (
    ("1 km with INCA", ACCENTO_SCURO, "mae_1km_con_inca_c"),
    ("28 km point forecast", LAGO, "mae_28km_al_punto_c"),
)


def percento(valore: float, decimali: int) -> str:
    """Variazione con il segno e il meno tipografico (U+2212): +4.05%, -1.27%."""
    return f"{valore:+.{decimali}f}%".replace("-", "\u2212")


def tela(riquadro: tuple[float, float], asse_x: tuple[float, float]):
    """Figura grande quanto il riquadro e un asse che la copre: x in `asse_x`, y in pt dall'alto."""
    fig = figura_cm(*riquadro)
    asse = fig.add_axes((0, 0, 1, 1))
    asse.set_axis_off()
    asse.set_xlim(*asse_x)
    asse.set_ylim(riquadro[1] * PT_PER_CM, 0)
    return fig, asse


def scrivi(asse, x, y, testo, colore=TESTO, **altro):
    return asse.text(
        x, y, testo, fontsize=CORPO, color=colore, va=altro.pop("va", "center"), **altro
    )


def larghezza_pt(testo) -> float:
    """Larghezza in pt di una scritta gia' posata."""
    fig = testo.get_figure()
    return testo.get_window_extent(fig.canvas.get_renderer()).width * 72.0 / fig.dpi


def arrotonda(valore: float, decimali: int) -> float:
    """Come le cifre dei rapporti, scritte con il formato `.Nf`."""
    return float(f"{float(valore):.{decimali}f}")


def controlla(nome: str, rifatti: np.ndarray, attesi, decimali: int) -> None:
    """I valori rifatti dalle somme salvate devono essere quelli dei rapporti citati nel JSON."""
    rifatti = [arrotonda(valore, decimali) for valore in np.ravel(rifatti)]
    if rifatti != [float(valore) for valore in np.ravel(attesi)]:
        raise SystemExit(f"{nome}: dalle somme salvate {rifatti}, nel JSON {attesi}")


def configurazione(percorso: str) -> Config:
    return Config.load(PROJECT_ROOT / percorso, project_root=PROJECT_ROOT)


def blocchi_delle_finestre(config: Config, inizi: Sequence[int], scarto: int) -> np.ndarray:
    """Blocchi di giorni delle finestre dall'istante `inizio + ingressi + scarto` dell'asse dello
    store: scarto 0 come `valuta_per_quota.py`, -1 come `valuta_innesto.py`."""
    with xr.open_zarr(config.zarr_path, consolidated=True, chunks=None) as store:
        tempi = pd.to_datetime(store["valid_time"].values).to_pydatetime()
    passo = config.windows.input_slots + scarto
    return blocchi_di_giorni([tempi[int(inizio) + passo] for inizio in inizi], GIORNI_PER_BLOCCO)


def variazione_appaiata(
    candidata: np.ndarray, riferimento: np.ndarray, blocchi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Variazione % della metrica (somma dei numeratori / somma dei denominatori) della candidata
    contro il riferimento e intervallo al 95% jackknife-t a blocchi, da somme
    (finestra, ..., [numeratore, denominatore])."""
    totale_c, totale_r = candidata.sum(axis=0), riferimento.sum(axis=0)
    stima = (totale_c[..., 0] / totale_c[..., 1]) / (totale_r[..., 0] / totale_r[..., 1]) - 1.0
    basso, alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
    return 100.0 * stima, 100.0 * basso, 100.0 * alto


def ricalcola_decisioni(dati: dict) -> None:
    """Intervallo ed `esclude_zero` di ogni decisione dalle somme su tutte le scadenze dei due
    modelli, come il confronto appaiato di `valuta_per_quota.py`."""
    for voce in dati["decisioni"]:
        confronto = voce["confronto"]
        configs = [configurazione(confronto[ruolo]) for ruolo in ("candidata", "riferimento")]
        letti = []
        for config in configs:
            with np.load(config.fold_dir(FOLD) / confronto["valutazione"]) as archivio:
                letti.append(
                    (
                        archivio["starts"].tolist(),
                        archivio["gruppi"].tolist(),
                        archivio["somme"].sum(axis=1),
                    )
                )
        (inizi, gruppi, candidata), (inizi_r, gruppi_r, riferimento) = letti
        if inizi != inizi_r or gruppi != gruppi_r:
            raise SystemExit(
                f"{voce['decisione']}: finestre o gruppi diversi, confronto non appaiato"
            )
        colonne = [INDICE[nome] for nome in METRICHE[confronto["metrica"]]]
        gruppo = gruppi.index(confronto["gruppo"])
        stima, basso, alto = variazione_appaiata(
            candidata[:, gruppo][:, colonne],
            riferimento[:, gruppo][:, colonne],
            blocchi_delle_finestre(configs[0], inizi, 0),
        )
        controlla(voce["decisione"], stima, voce["variazione_pct"], voce["decimali"])
        voce["intervallo_pct"] = [
            arrotonda(basso, voce["decimali"]),
            arrotonda(alto, voce["decimali"]),
        ]
        voce["esclude_zero"] = bool(basso > 0 or alto < 0)


def ricalcola_errore_per_giorno(dati: dict) -> None:
    """Intervalli ed `esclude_zero` per giorno della figura e dei `controlli` delle note, dalle somme
    alle stazioni di `valuta_innesto.py`; variazioni e MAE devono tornare con il rapporto."""
    config = configurazione(dati["confronto"]["config"])
    giorni = len(dati["giorni"])
    for nome, voce in (("figura", dati), *dati["controlli"].items()):
        confronto = {**dati["confronto"], **voce.get("confronto", {})}
        with np.load(config.fold_dir(FOLD) / confronto["valutazione"]) as archivio:
            inizi = archivio["starts"].tolist()
            somme = archivio["somme_stazioni"]
            gruppo = archivio["gruppi_stazioni"].tolist().index(confronto["gruppo"])
            sorgenti = archivio["sorgenti_stazioni"].tolist()
            quantita = [archivio["quantita"].tolist().index(nome_q) for nome_q in ("abs", "n")]
        # (finestra, scadenza, gruppo, sorgente, variabile, quantita') per giorno di scadenza.
        per_giorno = somme.reshape(somme.shape[0], giorni, -1, *somme.shape[2:]).sum(axis=2)
        candidata, riferimento = (
            per_giorno[:, :, gruppo, sorgenti.index(confronto[ruolo]), 0][..., quantita]
            for ruolo in ("candidata", "riferimento")
        )
        stima, basso, alto = variazione_appaiata(
            candidata, riferimento, blocchi_delle_finestre(config, inizi, -1)
        )
        controlla(nome, stima, voce["variazione_pct"], 1)
        for chiave, somme_mae in (
            ("mae_1km_con_inca_c", candidata),
            ("mae_28km_al_punto_c", riferimento),
        ):
            if chiave in voce:
                totale = somme_mae.sum(axis=0)
                controlla(f"{nome}, {chiave}", totale[:, 0] / totale[:, 1], voce[chiave], 2)
        voce["intervallo_pct"] = [
            [arrotonda(b, 1), arrotonda(a, 1)] for b, a in zip(basso, alto, strict=True)
        ]
        voce["esclude_zero"] = ((basso > 0) | (alto < 0)).tolist()


def grafico_decisioni(dati: dict) -> Path:
    righe = dati["decisioni"]
    for riga in righe:
        basso, alto = riga["intervallo_pct"]
        if riga["esito"] not in ESITI or not basso <= riga["variazione_pct"] <= alto:
            raise SystemExit(f"{DECISIONI.name}: riga incoerente: {riga['decisione']}")
    fig, asse = tela(RIQUADRO_DECISIONI, ASSE_PCT)
    pct_per_pt = (ASSE_PCT[1] - ASSE_PCT[0]) / (RIQUADRO_DECISIONI[0] * PT_PER_CM)
    sinistra, destra = ASSE_PCT[0] + MARGINE * pct_per_pt, ASSE_PCT[1] - MARGINE * pct_per_pt

    # Legenda: i due esiti a sinistra, il verso della scala a destra.
    x = sinistra + 3.3 * pct_per_pt
    for nome, colore, colore_cifra in ESITI.values():
        asse.plot(x, Y_LEGENDA, "o", color=colore, markersize=6.5)
        voce = scrivi(
            asse, x + 5.5 * pct_per_pt, Y_LEGENDA, nome, colore_cifra, fontweight="semibold"
        )
        x += (5.5 + larghezza_pt(voce) + 13.0) * pct_per_pt
    scrivi(asse, destra, Y_LEGENDA, "negative = better", TESTO_TENUE, ha="right")

    y_asse = Y_PRIMA_RIGA + PASSO_RIGA * (len(righe) - 1) + SOTTO_SCRITTA + 8.5
    asse.plot([0, 0], [Y_PRIMA_RIGA - 6.5, y_asse], color=TESTO_TENUE, linewidth=0.8, zorder=1)
    # Il fondo delle scritte copre la linea dello zero che passa loro dietro.
    fondo = {"boxstyle": "square,pad=0.1", "facecolor": SFONDO, "edgecolor": "none"}
    for indice, riga in enumerate(righe):
        _, colore, colore_cifra = ESITI[riga["esito"]]
        y = Y_PRIMA_RIGA + PASSO_RIGA * indice
        decisione = scrivi(
            asse, sinistra, y, riga["decisione"], fontweight="semibold", bbox=fondo, zorder=2
        )
        x = sinistra + (larghezza_pt(decisione) + 3.0) * pct_per_pt
        scrivi(asse, x, y, f"\u00b7 {riga['metrica']}", TESTO_TENUE, bbox=fondo, zorder=2)
        basso, alto = riga["intervallo_pct"]
        y_barra = y + SOTTO_SCRITTA
        asse.plot(
            [basso, alto],
            [y_barra, y_barra],
            color=colore,
            linewidth=2.2,
            solid_capstyle="round",
            zorder=3,
        )
        # Punto vuoto: l'intervallo comprende lo zero; la decisione resta quella presa allora.
        pieno = riga["esclude_zero"]
        asse.plot(
            riga["variazione_pct"],
            y_barra,
            "o",
            color=colore,
            markersize=7.5,
            markerfacecolor=colore if pieno else SFONDO,
            markeredgecolor=SFONDO if pieno else colore,
            markeredgewidth=1.2 if pieno else 1.6,
            zorder=4,
        )
        cifra = scrivi(
            asse,
            max(alto, 0.0) + 4.5 * pct_per_pt,
            y_barra,
            percento(riga["variazione_pct"], riga["decimali"]),
            colore_cifra,
            fontweight="semibold",
        )
        if max(alto, 0.0) + (4.5 + larghezza_pt(cifra)) * pct_per_pt > destra:
            # A destra dell'intervallo non c'e' posto: la cifra va alla sua sinistra.
            cifra.set_x(basso - 4.5 * pct_per_pt)
            cifra.set_horizontalalignment("right")

    asse.plot([sinistra, destra], [y_asse, y_asse], color=BORDO, linewidth=0.8)
    for tacca in TACCHE_PCT:
        asse.plot([tacca, tacca], [y_asse, y_asse + 2.5], color=TESTO_TENUE, linewidth=0.8)
        etichetta = f"{tacca:+d}".replace("-", "\u2212") if tacca else "0"
        if tacca == TACCHE_PCT[-1]:
            # Il segno % solo sull'ultima tacca: con tutte, le scritte si toccherebbero.
            etichetta += "%"
        scrivi(asse, tacca, y_asse + 9.0, etichetta, TESTO_TENUE, ha="center")
    scrivi(asse, sinistra, y_asse + 18.5, DIDASCALIA, TESTO_TENUE, va="top", linespacing=1.2)
    return salva_png(fig, "06_decisioni.png")


def grafico_errore(dati: dict) -> Path:
    giorni = dati["giorni"]
    for chiave in [*(chiave for _, _, chiave in SERIE), "variazione_pct", "esclude_zero"]:
        if len(dati[chiave]) != len(giorni):
            raise SystemExit(f"{ERRORE_PER_GIORNO.name}: {chiave} non ha un valore per giorno")
    larghezza = RIQUADRO_ERRORE[0] * PT_PER_CM
    fig, asse = tela(RIQUADRO_ERRORE, (0.0, larghezza))

    # Legenda: la prima serie a sinistra, la seconda allineata a destra.
    (nome_a, colore_a, _), (nome_b, colore_b, _) = SERIE
    scrivi(asse, MARGINE + 9.5, Y_LEGENDA_ERRORE, nome_a)
    voce_b = scrivi(asse, larghezza - MARGINE, Y_LEGENDA_ERRORE, nome_b, ha="right")
    for x, colore in (
        (MARGINE, colore_a),
        (larghezza - MARGINE - larghezza_pt(voce_b) - 9.5, colore_b),
    ):
        asse.add_patch(
            Rectangle((x, Y_LEGENDA_ERRORE - 3.25), 6.5, 6.5, facecolor=colore, linewidth=0)
        )

    passo = (larghezza - 2 * MARGINE) / len(giorni)
    scala = (Y_BASE - Y_CIMA) / max(max(dati[chiave]) for _, _, chiave in SERIE)
    for indice, giorno in enumerate(giorni):
        centro = MARGINE + passo * (indice + 0.5)
        lati = (centro - FRA_BARRE / 2 - LARGO_BARRA, centro + FRA_BARRE / 2)
        for x, (_, colore, chiave) in zip(lati, SERIE, strict=True):
            valore = dati[chiave][indice]
            cima = Y_BASE - valore * scala
            asse.add_patch(
                Rectangle((x, cima), LARGO_BARRA, valore * scala, facecolor=colore, linewidth=0)
            )
            # Valore dentro la barra, in verticale: due cifre affiancate non starebbero nel gruppo.
            scrivi(
                asse,
                x + LARGO_BARRA / 2,
                cima + 2.5,
                f"{valore:.2f}\u00b0",
                PANNELLO,
                rotation=90,
                ha="center",
                va="top",
                fontweight="semibold",
            )
        scrivi(asse, centro, Y_BASE + 7.5, f"day {giorno}", TESTO_TENUE, ha="center")
        significativa = dati["esclude_zero"][indice]
        variazione = percento(dati["variazione_pct"][indice], 1)
        scrivi(
            asse,
            centro,
            Y_BASE + 20.5,
            variazione,
            ACCENTO_SCURO if significativa else TESTO_TENUE,
            ha="center",
            fontweight="semibold" if significativa else "normal",
        )
    asse.plot([MARGINE, larghezza - MARGINE], [Y_BASE, Y_BASE], color=BORDO, linewidth=0.8)
    return salva_png(fig, "11_errore_per_giorno.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--solo-grafici",
        action="store_true",
        help="ridisegna i PNG dai JSON cosi' come sono, senza le valutazioni salvate",
    )
    args = parser.parse_args()
    imposta_carattere()
    for percorso, ricalcola, grafico in (
        (DECISIONI, ricalcola_decisioni, grafico_decisioni),
        (ERRORE_PER_GIORNO, ricalcola_errore_per_giorno, grafico_errore),
    ):
        dati = json.loads(percorso.read_text(encoding="utf-8"))
        if not args.solo_grafici:
            ricalcola(dati)
            percorso.write_text(json.dumps(dati, indent=1) + "\n", encoding="utf-8")
            print(percorso)
        print(grafico(dati))


if __name__ == "__main__":
    main()
