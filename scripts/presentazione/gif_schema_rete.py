"""GIF dello schema di WindowGist (ricetta di A27): tre griglie di ingressi reali, token, blocchi, uscite.

Una sola rete legge tre griglie nello stesso istante reale (predefinito 12/03/2026 00 UTC, nella
validazione del fold 94), come le analisi IFS che riceve in validazione: la griglia globale a 2
gradi (`ifs_globale_2p0.zarr`, vento a 250 hPa), il dominio a 0,25 gradi (`era5_slots_ifs_oper_quota.zarr`,
temperatura a 2 m, con le stazioni d'ingresso) e INCA a 1 km (`inca_pdi_6h.zarr`). Le mappe dei
token sono gli stessi campi mediati su 4 x 4 celle, la grana del patch embedding: non sono i token
appresi. Poi i blocchi, ognuno con la finestra locale 8 x 8 che scorre sui token e il passo
globale, in cui ogni token puo' leggere i token delle tre griglie (le linee sono esempi, non pesi
d'attenzione misurati). Infine le teste e i 20 istanti d'uscita. Numeri dalla config di A27
(`configs/h_6h_5g_grezzi_globale.yaml`), dal suo `metadata.json` e dal codice
(`dwf.data.era5_globale`, `dwf.data.inca`); i pesi, circa 13,9 milioni, da agent/todo.md.
Nessuna rete caricata. Le scritte sono ferme dal primo fotogramma; si muovono frecce, cornici,
finestra, linee e barra delle scadenze. La versione con i tensori veri e' `gif_architettura.py`.

Uso:
    python scripts/presentazione/gif_schema_rete.py [--istante 2026-03-12T00] [--readme]
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime

import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    BORDO,
    DATASETS,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    PANNELLO,
    PROJECT_ROOT,
    PRUGNA,
    TEMPERATURA,
    TESTO,
    TESTO_TENUE,
    campi_statici,
    figura_cm,
    griglia,
    immagine_della_figura,
    imposta_carattere,
    ombreggiatura,
    salva_gif,
)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from dwf.data.era5_globale import CAMPI_ERA5_GLOBALE, n_canali_era5_globale
from dwf.data.inca import n_canali_inca

LARGHEZZA_CM, ALTEZZA_CM = 25.2, 13.0
DPI = 120
METADATA_A27 = PROJECT_ROOT / "models" / "h_6h_5g_grezzi_globale" / "fold_94" / "metadata.json"
# Dalla config di A27.
PATCH, CANALI_TOKEN, BLOCCHI, TESTE, FINESTRA = 4, 256, 4, 8, 8
SLOT_INGRESSO, SLOT_USCITA = 21, 20
VARIABILI_INCA = ("t2m", "td2m", "u10", "v10", "gl")
VENTO = LinearSegmentedColormap.from_list("vento", ["#F3F2EF", "#BCDDDA", LAGO, "#0A4744", PRUGNA])
DURATA_MS = 90


def indice_tempo(tempi: np.ndarray, istante: np.datetime64) -> int:
    trovati = np.flatnonzero(tempi == istante)
    if trovati.size == 0:
        raise SystemExit(f"istante {istante} assente")
    return int(trovati[0])


def media_a_blocchi(campo: np.ndarray, lato: int) -> np.ndarray:
    """Media su blocchi `lato` x `lato`, con i bordi incompleti mediati su cio' che c'e'."""
    alto, largo = campo.shape
    righe, colonne = -(-alto // lato), -(-largo // lato)
    pieno = np.full((righe * lato, colonne * lato), np.nan, dtype=np.float64)
    pieno[:alto, :largo] = campo
    with np.errstate(invalid="ignore"):
        return np.nanmean(pieno.reshape(righe, lato, colonne, lato), axis=(1, 3))


def leggi(istante: str) -> dict[str, object]:
    momento = np.datetime64(istante)
    globale = xr.open_zarr(DATASETS / "ifs_globale_2p0.zarr", consolidated=None)
    indice = indice_tempo(globale["valid_time"].values, momento)
    if not int(globale["scritto"].values[indice]):
        raise SystemExit(f"analisi IFS globale non scritta a {istante}")
    vento = np.hypot(globale["u250"][indice].values, globale["v250"][indice].values)
    ifs = xr.open_zarr(DATASETS / "era5_slots_ifs_oper_quota.zarr", consolidated=None)
    t2m = ifs["t2m"][indice_tempo(ifs["valid_time"].values, momento)].values - 273.15
    inca = xr.open_zarr(DATASETS / "inca_pdi_6h.zarr", consolidated=None)
    t2m_inca = inca["t2m"][indice_tempo(inca["valid_time"].values, momento)].values.astype(np.float64)
    quota_inca = inca["quota"].values.astype(np.float64)
    if inca["lat"].values[0, 0] < inca["lat"].values[-1, 0]:
        t2m_inca, quota_inca = t2m_inca[::-1], quota_inca[::-1]
    stazioni = xr.open_zarr(DATASETS / "stazioni_punti_6h.zarr", consolidated=None)
    anagrafica = stazioni.attrs["stazioni"]
    anagrafica = json.loads(anagrafica) if isinstance(anagrafica, str) else anagrafica
    latitudini, longitudini = griglia()
    terra, _ = campi_statici()
    metadata = json.loads(METADATA_A27.read_text(encoding="utf-8"))
    return {
        "vento": vento,
        "t2m": t2m,
        "terra": terra,
        "lat": latitudini,
        "lon": longitudini,
        "t2m_inca": t2m_inca,
        "quota_inca": quota_inca,
        "stazioni": np.array([(voce["lon"], voce["lat"]) for voce in anagrafica]),
        "canali_griglia": int(metadata["in_channels"]),
    }


def morbido(frazione: float) -> float:
    frazione = float(np.clip(frazione, 0.0, 1.0))
    return 0.5 - 0.5 * np.cos(np.pi * frazione)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--istante", default="2026-03-12T00")
    parser.add_argument("--readme", action="store_true", help="copia anche in image/README/")
    args = parser.parse_args()
    dati = leggi(args.istante)
    momento = datetime.strptime(args.istante, "%Y-%m-%dT%H")
    canali_globali = n_canali_era5_globale(SLOT_INGRESSO)
    canali_inca = n_canali_inca(VARIABILI_INCA, SLOT_INGRESSO)

    imposta_carattere()
    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM, dpi=DPI)
    a = fig.add_axes((0, 0, 1, 1))
    a.set_xlim(0, LARGHEZZA_CM)
    a.set_ylim(0, ALTEZZA_CM)
    a.set_axis_off()

    def scritta(x, y, testo, punti=11, colore=TESTO, peso="normal", **altro):
        return a.text(x, y, testo, fontsize=punti, color=colore, fontweight=peso, zorder=10, **altro)

    def intestazione(x, y, testo, colore=TESTO_TENUE):
        return scritta(x, y, testo, 11, colore, "semibold", fontfamily="Bahnschrift", va="bottom")

    # --- colonna 1: ingressi reali -------------------------------------------------------------
    x_ingressi = 0.35
    intestazione(x_ingressi, 12.5, f"INPUTS \u00b7 {momento.day} {momento:%b %Y} {momento:%H} UTC".upper())
    # Globale 2:1.
    riquadro_globale = (x_ingressi, 8.95, 5.6, 2.8)
    a.imshow(dati["vento"], cmap=VENTO, vmin=0, vmax=70, extent=(riquadro_globale[0], riquadro_globale[0] + riquadro_globale[2], riquadro_globale[1], riquadro_globale[1] + riquadro_globale[3]), interpolation="nearest", aspect="auto", zorder=2)
    # Riquadro del dominio regionale dentro la mappa globale (40 W-60 E, 10-75 N).
    gx = lambda lon: riquadro_globale[0] + (lon + 180.0) / 360.0 * riquadro_globale[2]  # noqa: E731
    gy = lambda lat: riquadro_globale[1] + (lat + 90.0) / 180.0 * riquadro_globale[3]  # noqa: E731
    a.add_patch(Rectangle((gx(-40), gy(10)), gx(60) - gx(-40), gy(75) - gy(10), fill=False, edgecolor=ACCENTO, linewidth=1.2, zorder=3))
    scritta(x_ingressi, 11.95, f"Global \u00b7 2\u00b0 \u00b7 {canali_globali} channels", 11.5, TESTO, "semibold", va="bottom")
    # Dominio: 100 gradi di longitudine per 65 di latitudine, proporzioni a 45 N.
    largo_dominio = 4.2
    alto_dominio = largo_dominio * 65.5 / 100.25 / np.cos(np.radians(45))
    riquadro_dominio = (x_ingressi, 8.1 - 0.45 - alto_dominio, largo_dominio, alto_dominio)
    estensione_dominio = (riquadro_dominio[0], riquadro_dominio[0] + largo_dominio, riquadro_dominio[1], riquadro_dominio[1] + alto_dominio)
    a.imshow(np.clip((dati["t2m"] + 25) / 50, 0, 1), cmap=TEMPERATURA, vmin=0, vmax=1, extent=estensione_dominio, interpolation="bilinear", aspect="auto", zorder=2)
    a.contour(
        np.linspace(estensione_dominio[0], estensione_dominio[1], len(dati["lon"])),
        np.linspace(estensione_dominio[3], estensione_dominio[2], len(dati["lat"])),
        dati["terra"],
        levels=[0.5],
        colors=[TESTO_TENUE],
        linewidths=0.4,
        alpha=0.6,
        zorder=3,
    )
    sx = lambda lon: estensione_dominio[0] + (lon - dati["lon"][0] + 0.125) / 100.25 * largo_dominio  # noqa: E731
    sy = lambda lat: estensione_dominio[2] + (lat - dati["lat"][-1] + 0.125) / 65.5 * alto_dominio  # noqa: E731
    a.scatter(sx(dati["stazioni"][:, 0]), sy(dati["stazioni"][:, 1]), s=0.6, color=TESTO, linewidths=0, zorder=4)
    scritta(x_ingressi, riquadro_dominio[1] + alto_dominio + 0.2, f"Regional \u00b7 0.25\u00b0 \u00b7 {dati['canali_griglia']} channels", 11.5, TESTO, "semibold", va="bottom")
    scritta(x_ingressi + largo_dominio + 0.15, riquadro_dominio[1] + alto_dominio, f"dots:\n{len(dati['stazioni']):,}\nstations", 11, TESTO_TENUE, va="top")
    # INCA con il rilievo in ombra.
    alto_px, largo_px = dati["t2m_inca"].shape
    largo_inca = 3.0
    alto_inca = largo_inca * alto_px / largo_px
    riquadro_inca = (x_ingressi, 0.45, largo_inca, alto_inca)
    estensione_inca = (riquadro_inca[0], riquadro_inca[0] + largo_inca, riquadro_inca[1], riquadro_inca[1] + alto_inca)
    colori_inca = TEMPERATURA(np.clip((dati["t2m_inca"] + 15.0) / 30.0, 0, 1))[..., :3]
    colori_inca *= 1.0 - 0.5 * (1.0 - ombreggiatura(dati["quota_inca"], 1000.0))[..., None]
    a.imshow(np.nan_to_num(colori_inca, nan=0.9), extent=estensione_inca, interpolation="bilinear", aspect="auto", zorder=2)
    scritta(x_ingressi, riquadro_inca[1] + alto_inca + 0.2, f"INCA \u00b7 1 km \u00b7 {canali_inca} channels", 11.5, TESTO, "semibold", va="bottom")
    for riquadro in (riquadro_globale, riquadro_dominio, riquadro_inca):
        a.add_patch(Rectangle(riquadro[:2], riquadro[2], riquadro[3], fill=False, edgecolor=BORDO, linewidth=0.8, zorder=3))

    # --- colonna 2: token (medie 4 x 4 degli stessi campi) --------------------------------------
    x_token = 7.0
    intestazione(x_token, 12.5, f"TOKENS \u00b7 {PATCH} \u00d7 {PATCH} CELLS EACH")
    token_globali = media_a_blocchi(dati["vento"], PATCH)
    token_regionali = media_a_blocchi(dati["t2m"], PATCH)
    token_inca = media_a_blocchi(dati["t2m_inca"], PATCH)
    mosaici = {}
    for nome, campo, riquadro_sorgente, tavolozza, scala in (
        ("globale", token_globali, riquadro_globale, VENTO, (0, 70)),
        ("regionale", token_regionali, riquadro_dominio, TEMPERATURA, (-25, 25)),
        ("inca", token_inca, riquadro_inca, TEMPERATURA, (-15, 15)),
    ):
        x0, y0, largo, alto = riquadro_sorgente
        estensione = (x_token, x_token + largo, y0, y0 + alto)
        immagine = a.imshow(
            np.clip((campo - scala[0]) / (scala[1] - scala[0]), 0, 1),
            cmap=tavolozza,
            vmin=0,
            vmax=1,
            extent=estensione,
            interpolation="nearest",
            aspect="auto",
            zorder=2,
            alpha=0.0,
        )
        cornice = Rectangle((x_token, y0), largo, alto, fill=False, edgecolor=BORDO, linewidth=0.8, zorder=3)
        a.add_patch(cornice)
        freccia = FancyArrowPatch((x0 + largo + 0.1, y0 + alto / 2), (x0 + largo + 0.12, y0 + alto / 2), arrowstyle="-|>", mutation_scale=10, color=GRIGIO_MEDIO, linewidth=1.2, zorder=4)
        a.add_patch(freccia)
        mosaici[nome] = {"immagine": immagine, "estensione": estensione, "forma": campo.shape, "freccia": freccia, "da": x0 + largo + 0.1, "a": x_token - 0.1, "y": y0 + alto / 2}
    righe_reg, colonne_reg = mosaici["regionale"]["forma"]
    righe_glob, colonne_glob = mosaici["globale"]["forma"]
    righe_inca, colonne_inca = mosaici["inca"]["forma"]
    scritta(x_token, riquadro_globale[1] + riquadro_globale[3] + 0.2, f"{righe_glob} \u00d7 {colonne_glob} tokens", 11, TESTO_TENUE, va="bottom")
    scritta(x_token, riquadro_dominio[1] + alto_dominio + 0.2, f"{righe_reg} \u00d7 {colonne_reg} tokens", 11, TESTO_TENUE, va="bottom")
    scritta(x_token, riquadro_inca[1] + alto_inca + 0.2, f"{righe_inca} \u00d7 {colonne_inca} tokens", 11, TESTO_TENUE, va="bottom")
    scritta(x_token, 0.05, "4 \u00d7 4 averages of the inputs", 11, TESTO_TENUE, va="bottom")

    def sul_mosaico(nome: str, riga: float, colonna: float) -> tuple[float, float]:
        x0, x1, y0, y1 = mosaici[nome]["estensione"]
        righe, colonne = mosaici[nome]["forma"]
        return x0 + (colonna + 0.5) / colonne * (x1 - x0), y1 - (riga + 0.5) / righe * (y1 - y0)

    def lato_token(nome: str) -> tuple[float, float]:
        x0, x1, y0, y1 = mosaici[nome]["estensione"]
        righe, colonne = mosaici[nome]["forma"]
        return (x1 - x0) / colonne, (y1 - y0) / righe

    # Finestra locale 8 x 8 sui token regionali e linee del passo globale.
    largo_t, alto_t = lato_token("regionale")
    finestra = Rectangle((0, 0), FINESTRA * largo_t, FINESTRA * alto_t, fill=False, edgecolor=ACCENTO, linewidth=1.6, zorder=6, alpha=0.0)
    a.add_patch(finestra)
    interrogazione = Rectangle((0, 0), largo_t, alto_t, facecolor=ACCENTO, edgecolor="none", zorder=7, alpha=0.0)
    a.add_patch(interrogazione)
    # Token interrogante sull'Atlantico (riga e colonna dei token regionali), chiavi d'esempio:
    # token globali a ovest del dominio, token regionali lontani e token INCA.
    query = (righe_reg * 0.42, colonne_reg * 0.12)
    chiavi = [
        ("globale", righe_glob * 0.28, colonne_glob * 0.22),
        ("globale", righe_glob * 0.22, colonne_glob * 0.30),
        ("globale", righe_glob * 0.70, colonne_glob * 0.55),
        ("regionale", righe_reg * 0.20, colonne_reg * 0.75),
        ("regionale", righe_reg * 0.80, colonne_reg * 0.55),
        ("inca", righe_inca * 0.40, colonne_inca * 0.50),
        ("inca", righe_inca * 0.75, colonne_inca * 0.20),
    ]
    linee = []
    for nome, riga, colonna in chiavi:
        (linea,) = a.plot([], [], color=ACCENTO, linewidth=1.0, alpha=0.0, zorder=6, solid_capstyle="round")
        (punto,) = a.plot([], [], "o", color=ACCENTO, markersize=3.5, alpha=0.0, zorder=7)
        linee.append((linea, punto, nome, riga, colonna))

    # --- colonna 3: la rete, tappa per tappa ------------------------------------------------------
    x_rete, largo_rete = 12.75, 5.5
    intestazione(x_rete, 12.5, "NETWORK \u00b7 ~13.9 M WEIGHTS")
    tappe = [
        ("mixer", "Temporal mixer", "mixes the 21 input times"),
        ("patch", "Patch embedding", f"three grids \u2192 tokens of {CANALI_TOKEN}"),
        ("stazioni", "Station cross-attention", "tokens read the 1,501 stations"),
        *[(f"blocco{numero}", f"Attention block {numero + 1}", f"{FINESTRA} \u00d7 {FINESTRA} window, then global step") for numero in range(BLOCCHI)],
        ("teste", "Heads", "per variable, and at 1 km"),
    ]
    alto_tappa, passo_tappa, cima = 0.95, 1.38, 11.95
    cornici = {}
    for indice, (nome, titolo, nota) in enumerate(tappe):
        y = cima - indice * passo_tappa - alto_tappa
        cornice = FancyBboxPatch((x_rete, y), largo_rete, alto_tappa, boxstyle="round,pad=0,rounding_size=0.15", facecolor=PANNELLO, edgecolor=BORDO, linewidth=1.0, zorder=3)
        a.add_patch(cornice)
        scritta(x_rete + 0.25, y + alto_tappa - 0.3, titolo, 11.5, TESTO, "semibold", va="center")
        scritta(x_rete + 0.25, y + 0.27, nota, 11, TESTO_TENUE, va="center")
        cornici[nome] = cornice
        if indice:
            a.annotate("", xy=(x_rete + largo_rete / 2, y + alto_tappa + 0.02), xytext=(x_rete + largo_rete / 2, y + passo_tappa - 0.02), arrowprops={"arrowstyle": "-|>", "color": GRIGIO_CHIARO, "linewidth": 1.0, "mutation_scale": 8}, zorder=2)
    segno = Rectangle((x_rete - 0.22, 0), 0.09, alto_tappa - 0.2, facecolor=ACCENTO, edgecolor="none", zorder=8, alpha=0.0)
    a.add_patch(segno)
    scritta(x_rete, 0.05, "same weights for all three grids", 11, TESTO_TENUE, va="bottom")

    # --- colonna 4: uscite --------------------------------------------------------------------------
    x_uscite = 18.85
    intestazione(x_uscite, 12.5, f"OUTPUTS \u00b7 {SLOT_USCITA} LEAD TIMES")
    uscite = [
        ("Temperature at 2 m", "mean and spread"),
        ("Rain in 6 h", "chance \u2265 0.1 mm and amount"),
        ("Snow", "fraction; P(\u2265 1, 10, 20 mm in 24 h)"),
        ("Cloud cover", "mean and spread"),
        ("Wind at 10 m", "u and v, mean and spread"),
        ("At 1 km on INCA", "T2m, dew point, wind"),
    ]
    for indice, (titolo, nota) in enumerate(uscite):
        y = 11.6 - indice * 1.05
        colore = ACCENTO if indice < 5 else PRUGNA
        a.add_patch(Rectangle((x_uscite, y - 0.38), 0.12, 0.76, facecolor=colore, edgecolor="none", zorder=3))
        scritta(x_uscite + 0.3, y + 0.16, titolo, 11.5, TESTO, "semibold", va="center")
        scritta(x_uscite + 0.3, y - 0.24, nota, 11, TESTO_TENUE, va="center")
    # Striscia delle scadenze: 20 caselle che si riempiono.
    y_striscia, largo_casella = 4.55, 0.29
    caselle = []
    for numero in range(SLOT_USCITA):
        casella = Rectangle((x_uscite + numero * largo_casella, y_striscia), largo_casella - 0.05, 0.42, facecolor=PANNELLO, edgecolor=GRIGIO_CHIARO, linewidth=0.7, zorder=3)
        a.add_patch(casella)
        caselle.append(casella)
    scritta(x_uscite, y_striscia + 0.6, "every 6 h", 11, TESTO_TENUE, va="bottom")
    scritta(x_uscite, y_striscia - 0.15, "+6 h", 11, TESTO_TENUE, va="top")
    scritta(x_uscite + SLOT_USCITA * largo_casella - 0.05, y_striscia - 0.15, f"+{6 * SLOT_USCITA} h", 11, TESTO_TENUE, va="top", ha="right")
    scritta(x_uscite, 3.3, "T, cloud, wind: the network learns\nthe change from the same hour\nof the last input day", 11, TESTO_TENUE, va="top")


    # --- animazione -------------------------------------------------------------------------------
    def evidenzia(nome: str | None) -> None:
        for chiave, cornice in cornici.items():
            attiva = chiave == nome
            cornice.set_edgecolor(ACCENTO if attiva else BORDO)
            cornice.set_linewidth(1.8 if attiva else 1.0)
        if nome is None:
            segno.set_alpha(0.0)
        else:
            segno.set_alpha(1.0)
            segno.set_y(cornici[nome].get_y() + 0.1)

    def mostra_globale(alfa: float, quante: int) -> None:
        qx, qy = sul_mosaico("regionale", *query)
        for numero, (linea, punto, nome, riga, colonna) in enumerate(linee):
            kx, ky = sul_mosaico(nome, riga, colonna)
            visibile = alfa if numero < quante else 0.0
            linea.set_data([qx, kx], [qy, ky])
            punto.set_data([kx], [ky])
            linea.set_alpha(0.8 * visibile)
            punto.set_alpha(visibile)

    def poni_finestra(riga: float, colonna: float, alfa: float) -> None:
        x0, _x1, _y0, y1 = mosaici["regionale"]["estensione"]
        finestra.set_xy((x0 + colonna * largo_t, y1 - (riga + FINESTRA) * alto_t))
        finestra.set_alpha(alfa)

    def poni_interrogazione(alfa: float) -> None:
        x, y = sul_mosaico("regionale", *query)
        interrogazione.set_xy((x - largo_t / 2, y - alto_t / 2))
        interrogazione.set_alpha(alfa)

    fotogrammi, durate = [], []

    def scatta(durata: int = DURATA_MS) -> None:
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(durata)

    # 0. Fermo iniziale: ingressi e rete, nient'altro.
    evidenzia(None)
    scatta(1800)
    # 1. Mixer.
    evidenzia("mixer")
    for _ in range(4):
        scatta()
    durate[-1] = 900
    # 2. Patch embedding: frecce verso i token, i mosaici compaiono.
    evidenzia("patch")
    for passo in range(12):
        frazione = morbido((passo + 1) / 12)
        for mosaico in mosaici.values():
            fine = mosaico["da"] + max(frazione, 0.02) * (mosaico["a"] - mosaico["da"])
            mosaico["freccia"].set_positions((mosaico["da"], mosaico["y"]), (fine, mosaico["y"]))
            mosaico["immagine"].set_alpha(frazione)
        scatta()
    durate[-1] = 1000
    # 3. Stazioni: il token interrogante si accende.
    evidenzia("stazioni")
    for passo in range(6):
        poni_interrogazione(morbido((passo + 1) / 6))
        scatta()
    durate[-1] = 900
    # 4. Blocchi: la finestra 8 x 8 scorre (spostata di meta' nei blocchi dispari), poi il passo globale.
    percorso = [(righe_reg * 0.25, colonne_reg * 0.05), (righe_reg * 0.30, colonne_reg * 0.55)]
    for numero in range(BLOCCHI):
        evidenzia(f"blocco{numero}")
        spostamento = 0 if numero % 2 == 0 else FINESTRA // 2
        inizio, fine = percorso
        for passo in range(10):
            frazione = morbido(passo / 9)
            riga = round((inizio[0] + frazione * (fine[0] - inizio[0])) / FINESTRA) * FINESTRA + spostamento
            colonna = round((inizio[1] + frazione * (fine[1] - inizio[1])) / FINESTRA) * FINESTRA + spostamento
            poni_finestra(riga, colonna, 1.0)
            mostra_globale(0.0, 0)
            scatta()
        poni_finestra(0, 0, 0.0)
        for passo in range(len(linee)):
            mostra_globale(1.0, passo + 1)
            scatta(110)
        durate[-1] = 700
        mostra_globale(0.0, 0)
    # 5. Teste e scadenze.
    evidenzia("teste")
    poni_interrogazione(0.0)
    for casella in caselle:
        casella.set_facecolor(ACCENTO)
        casella.set_edgecolor(ACCENTO)
        scatta(110)
    durate[-1] = 3500

    percorso_gif = salva_gif(fotogrammi, "07_schema_rete.gif", durate, colori=200)
    print(f"{percorso_gif}: {len(fotogrammi)} fotogrammi, {sum(durate) / 1000:.1f} s, {percorso_gif.stat().st_size / 1e6:.2f} MB")
    if args.readme:
        (PROJECT_ROOT / "image" / "README").mkdir(parents=True, exist_ok=True)
        shutil.copy2(percorso_gif, PROJECT_ROOT / "image" / "README" / "architettura.gif")
    print(f"campi globali {len(CAMPI_ERA5_GLOBALE)}, token {righe_glob}x{colonne_glob}, {righe_reg}x{colonne_reg}, {righe_inca}x{colonne_inca}")


if __name__ == "__main__":
    main()
