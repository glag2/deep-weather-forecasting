"""GIF del problema: la cella da 28 km che contiene Vigo di Cadore accanto al rilievo vero.

Tutto sta al suo posto dal primo fotogramma, scritte comprese: si muove solo la mappa di
sinistra. Li' le celle del modello (0,25 gradi, ~28 km) hanno un solo colore ciascuna, quello
della loro quota nel modello ERA5 (`era5_static.zarr`); lo zoom parte dalle Alpi, si ferma sulle
Dolomiti e arriva alla cella di Vigo di Cadore con le vicine. A destra la stessa zona d'arrivo nel
rilievo vero del DEM Copernicus GLO-30 a 30 m (`datasets/dem`, tile N46 E012), con la stessa scala
di colori delle quote. Sotto, il profilo ovest-est del DEM per Vigo attraverso la cella e la quota
della cella nel modello. Solo segni, nessun numero: le quote stanno sulla diapositiva. L'ultimo
fotogramma resta fermo per tutta la diapositiva.

Uso:
    python scripts/presentazione/gif_problema.py
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from grafica import (
    ACCENTO,
    BORDO,
    DATASETS,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    MARE,
    PANNELLO,
    TESTO,
    TESTO_TENUE,
    VIGO,
    campi_statici,
    figura_cm,
    griglia,
    immagine_della_figura,
    imposta_carattere,
    ombreggiatura,
    salva_gif,
)
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Polygon, Rectangle
from PIL import Image

# Riquadro della GIF sulla diapositiva "Problem" (contenuti.py): i punti qui sono punti proiettati.
RIQUADRO_CM = (16.4, 9.225)
LARGHEZZA, ALTEZZA = 960, 540
# Riquadri in pixel (sinistra, alto, larghezza, altezza) delle due mappe e del profilo; fra mappe e
# profilo la legenda.
MAPPA_MODELLO = (10, 46, 465, 284)
MAPPA_RILIEVO = (485, 46, 465, 284)
CENTRO_LEGENDA = 349
PROFILO = (10, 368, 940, 166)
TILE_DEM = DATASETS / "dem" / "Copernicus_DSM_COG_10_N46_00_E012_00_DEM.tif"
ESTENSIONE_DEM = (12.0, 13.0, 46.0, 47.0)
# Partenza sulle Alpi (ovest, est, sud, nord); le due tappe dello zoom sono centrate sulla cella di
# Vigo, con queste mezze ampiezze in gradi: le Dolomiti, poi la cella con un po' delle vicine.
ALPI = (5.5, 16.5, 43.6, 48.3)
MEZZE_AMPIEZZE_TAPPE = ((0.6, 0.5), (0.125, 0.14))
FOTOGRAMMI_PER_ZOOM = (28, 30)
DURATA_MS = 80
FERMO_INIZIALE_MS = 1200
PAUSA_TAPPA_MS = 1000
# L'ultimo fotogramma resta per tutta la diapositiva (il ritardo massimo in una GIF e' ~655 s).
FERMO_FINALE_MS = 600_000
# Una sola scala di quote per celle, rilievo e profilo: grigio scuro a 300 m, bianco a 3000 m.
QUOTE_DELLA_SCALA = (300.0, 3000.0)
RILIEVO = LinearSegmentedColormap.from_list(
    "rilievo", [TESTO_TENUE, GRIGIO_MEDIO, GRIGIO_CHIARO, BORDO, PANNELLO]
)
PUNTO_VIGO = {
    "marker": "o",
    "color": LAGO,
    "markersize": 7.5,
    "markeredgecolor": PANNELLO,
    "markeredgewidth": 1.3,
}
LINEA_PROFILO = {"color": TESTO, "linewidth": 1.1, "linestyle": (0, (4, 3))}


def tinta(quote: np.ndarray) -> np.ndarray:
    """Colore RGB delle quote sulla scala comune."""
    bassa, alta = QUOTE_DELLA_SCALA
    return RILIEVO(np.clip((np.asarray(quote) - bassa) / (alta - bassa), 0.0, 1.0))[..., :3]


def leggi_dem() -> np.ndarray:
    """Quote del tile DEM a 30 m, righe da nord a sud, sull'estensione `ESTENSIONE_DEM`."""
    with Image.open(TILE_DEM) as immagine:
        return np.asarray(immagine, dtype=np.float32)


def passi_dem(quote: np.ndarray) -> tuple[float, float]:
    """Passo dei pixel del DEM in gradi di longitudine e di latitudine."""
    ovest, est, sud, nord = ESTENSIONE_DEM
    return (est - ovest) / quote.shape[1], (nord - sud) / quote.shape[0]


def ritaglia_dem(
    quote: np.ndarray, estensione: tuple, passo: int
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Copia dei pixel del DEM che coprono `estensione`, uno ogni `passo`, e la loro estensione."""
    passo_lon, passo_lat = passi_dem(quote)
    ovest, nord = ESTENSIONE_DEM[0], ESTENSIONE_DEM[3]
    prima_colonna = max(0, math.floor((estensione[0] - ovest) / passo_lon))
    ultima_colonna = min(quote.shape[1], math.ceil((estensione[1] - ovest) / passo_lon))
    prima_riga = max(0, math.floor((nord - estensione[3]) / passo_lat))
    ultima_riga = min(quote.shape[0], math.ceil((nord - estensione[2]) / passo_lat))
    parte = quote[prima_riga:ultima_riga:passo, prima_colonna:ultima_colonna:passo].copy()
    righe, colonne = parte.shape
    return parte, (
        ovest + prima_colonna * passo_lon,
        ovest + (prima_colonna + colonne * passo) * passo_lon,
        nord - (prima_riga + righe * passo) * passo_lat,
        nord - prima_riga * passo_lat,
    )


def profilo_ovest_est(
    quote: np.ndarray, latitudine: float, ovest: float, est: float
) -> tuple[np.ndarray, np.ndarray]:
    """Longitudini e quote del DEM a 30 m lungo il parallelo `latitudine`, da `ovest` a `est`."""
    passo_lon, passo_lat = passi_dem(quote)
    riga = int((ESTENSIONE_DEM[3] - latitudine) / passo_lat)
    colonne = np.arange(
        round((ovest - ESTENSIONE_DEM[0]) / passo_lon), round((est - ESTENSIONE_DEM[0]) / passo_lon)
    )
    longitudini = ESTENSIONE_DEM[0] + (colonne + 0.5) * passo_lon
    return longitudini, quote[riga, colonne].astype(np.float64)


def interpola_estensione(da: tuple, a: tuple, peso: float) -> tuple[float, float, float, float]:
    """Zoom geometrico attorno al punto che resta fermo sullo schermo, partenza e arrivo morbidi."""
    morbido = 0.5 - 0.5 * math.cos(math.pi * peso)
    lati = []
    for primo, secondo in ((0, 1), (2, 3)):
        ampiezza_da, ampiezza_a = da[secondo] - da[primo], a[secondo] - a[primo]
        # Il punto fisso occupa la stessa frazione del riquadro nelle due tappe.
        fisso = (da[primo] * ampiezza_a - a[primo] * ampiezza_da) / (ampiezza_a - ampiezza_da)
        scala = (ampiezza_a / ampiezza_da) ** morbido
        lati += [fisso + (da[primo] - fisso) * scala, fisso + (da[secondo] - fisso) * scala]
    ovest, est, sud, nord = lati
    return ovest, est, sud, nord


def adatta_proporzioni(estensione: tuple, rapporto: float) -> tuple[float, float, float, float]:
    """Allarga l'estensione alle proporzioni `rapporto` del riquadro, in km veri."""
    ovest, est, sud, nord = estensione
    coseno = math.cos(math.radians((sud + nord) / 2))
    larghezza_km, altezza_km = (est - ovest) * coseno, nord - sud
    if larghezza_km / altezza_km < rapporto:
        mezza = altezza_km * rapporto / coseno / 2
        centro = (ovest + est) / 2
        return centro - mezza, centro + mezza, sud, nord
    mezza = larghezza_km / rapporto / 2
    centro = (sud + nord) / 2
    return ovest, est, centro - mezza, centro + mezza


def linee_della_griglia() -> LineCollection:
    """Bordi delle celle da 0,25 gradi sulle Alpi."""
    bordi_lon = np.arange(3.875, 19.0, 0.25)
    bordi_lat = np.arange(42.875, 50.0, 0.25)
    segmenti = [[(x, bordi_lat[0]), (x, bordi_lat[-1])] for x in bordi_lon]
    segmenti += [[(bordi_lon[0], y), (bordi_lon[-1], y)] for y in bordi_lat]
    return LineCollection(segmenti, colors=[TESTO], linewidths=0.6, alpha=0.0, zorder=6)


def imposta_linee(linee: LineCollection, estensione: tuple) -> None:
    """Griglia piu' marcata quando le celle sono grandi sullo schermo."""
    pixel_per_cella = 0.25 / (estensione[1] - estensione[0]) * MAPPA_MODELLO[2]
    forza = rampa(pixel_per_cella, 10.0, 180.0)
    linee.set_linewidth(0.3 + 0.7 * forza)
    linee.set_alpha(0.25 + 0.2 * forza)


def rampa(valore: float, inizio: float, fine: float) -> float:
    return float(np.clip((valore - inizio) / (fine - inizio), 0.0, 1.0))


def frazioni(riquadro: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    """Riquadro in pixel (sinistra, alto, larghezza, altezza) in frazioni della figura."""
    sinistra, alto, larghezza, altezza = riquadro
    return (
        sinistra / LARGHEZZA,
        1.0 - (alto + altezza) / ALTEZZA,
        larghezza / LARGHEZZA,
        altezza / ALTEZZA,
    )


def pannello_mappa(fig: Figure, riquadro: tuple[int, int, int, int], titolo: str) -> Axes:
    """Asse di una mappa con cornice sottile e il titolo fisso sopra."""
    asse = fig.add_axes(frazioni(riquadro))
    asse.set_xticks([])
    asse.set_yticks([])
    for lato in asse.spines.values():
        lato.set_color(GRIGIO_CHIARO)
        lato.set_linewidth(0.8)
    fig.text(
        riquadro[0] / LARGHEZZA,
        1.0 - (riquadro[1] - 6) / ALTEZZA,
        titolo,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="semibold",
        color=TESTO,
    )
    return asse


def segni_della_cella(asse: Axes, cella: tuple[float, float, float, float]) -> None:
    """Bordo della cella di Vigo, linea del profilo e punto di Vigo, uguali sulle due mappe."""
    ovest, est, sud, nord = cella
    asse.add_patch(
        Rectangle(
            (ovest, sud),
            est - ovest,
            nord - sud,
            fill=False,
            edgecolor=ACCENTO,
            linewidth=1.8,
            zorder=8,
        )
    )
    asse.plot([ovest, est], [VIGO[0], VIGO[0]], zorder=8, **LINEA_PROFILO)
    asse.plot(VIGO[1], VIGO[0], linestyle="none", zorder=9, **PUNTO_VIGO)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Lo strato di neve da satellite non c'e' piu': l'opzione resta perche' i vecchi comandi vadano.
    parser.add_argument("--giorno", help="ignorato: la GIF non mostra piu' la neve da satellite")
    parser.parse_args()
    imposta_carattere()
    latitudini, longitudini = griglia()
    terra, quota = campi_statici()
    riga = int(np.argmin(np.abs(latitudini - VIGO[0])))
    colonna = int(np.argmin(np.abs(longitudini - VIGO[1])))
    quota_cella = float(quota[riga, colonna])
    centro_lon, centro_lat = float(longitudini[colonna]), float(latitudini[riga])
    cella = (centro_lon - 0.125, centro_lon + 0.125, centro_lat - 0.125, centro_lat + 0.125)
    rapporto = MAPPA_MODELLO[2] / MAPPA_MODELLO[3]
    tappe = [adatta_proporzioni(ALPI, rapporto)]
    for mezza_lon, mezza_lat in MEZZE_AMPIEZZE_TAPPE:
        attorno = (
            centro_lon - mezza_lon,
            centro_lon + mezza_lon,
            centro_lat - mezza_lat,
            centro_lat + mezza_lat,
        )
        tappe.append(adatta_proporzioni(attorno, rapporto))
    finale = tappe[-1]
    quote_dem = leggi_dem()
    rilievo, estensione_rilievo = ritaglia_dem(quote_dem, finale, passo=2)
    longitudini_profilo, quote_profilo = profilo_ovest_est(quote_dem, VIGO[0], cella[0], cella[1])
    del quote_dem
    quota_vigo = float(np.interp(VIGO[1], longitudini_profilo, quote_profilo))

    fig = figura_cm(*RIQUADRO_CM, dpi=(LARGHEZZA + 0.5) * 2.54 / RIQUADRO_CM[0])
    asse_modello = pannello_mappa(fig, MAPPA_MODELLO, "Weather models: one value per cell")
    asse_rilievo = pannello_mappa(fig, MAPPA_RILIEVO, "The real ground: 30 m relief")
    frazione_terra = np.clip(terra, 0.0, 1.0)[..., None]
    asse_modello.imshow(
        tinta(quota) * frazione_terra + np.asarray(MARE(0.35))[:3] * (1.0 - frazione_terra),
        extent=(
            longitudini[0] - 0.125,
            longitudini[-1] + 0.125,
            latitudini[-1] - 0.125,
            latitudini[0] + 0.125,
        ),
        origin="upper",
        interpolation="nearest",
        aspect="auto",
    )
    luce = ombreggiatura(rilievo, 2 * 30.0, altezza=35.0)
    asse_rilievo.imshow(
        np.clip(tinta(rilievo) * (0.45 + 0.75 * luce[..., None]), 0.0, 1.0),
        extent=estensione_rilievo,
        origin="upper",
        interpolation="antialiased",
        aspect="auto",
    )
    linee_modello, linee_rilievo = linee_della_griglia(), linee_della_griglia()
    for asse, linee in ((asse_modello, linee_modello), (asse_rilievo, linee_rilievo)):
        asse.add_collection(linee)
        segni_della_cella(asse, cella)
    imposta_linee(linee_rilievo, finale)
    asse_rilievo.set_xlim(finale[0], finale[1])
    asse_rilievo.set_ylim(finale[2], finale[3])
    # Collegano la cella sulle due mappe; svaniscono durante l'ultimo zoom.
    connettori = [
        ConnectionPatch(
            xyA=(cella[1], latitudine),
            coordsA="data",
            axesA=asse_modello,
            xyB=(cella[0], latitudine),
            coordsB="data",
            axesB=asse_rilievo,
            color=ACCENTO,
            linewidth=0.9,
            zorder=10,
        )
        for latitudine in (cella[2], cella[3])
    ]
    for connettore in connettori:
        fig.add_artist(connettore)

    asse_profilo = fig.add_axes(frazioni(PROFILO))
    asse_profilo.set_axis_off()
    basso = float(quote_profilo.min())
    alto = max(float(quote_profilo.max()), quota_cella)
    # Sotto il fondovalle resta posto per "west" ed "east", sopra la cresta un margine.
    fondo, cima = basso - 0.22 * (alto - basso), alto + 0.1 * (alto - basso)
    gradiente = asse_profilo.imshow(
        tinta(np.linspace(fondo, cima, 256))[:, None, :],
        extent=(cella[0], cella[1], fondo, cima),
        origin="lower",
        interpolation="bilinear",
        aspect="auto",
    )
    sagoma = np.column_stack(
        [
            np.concatenate([[cella[0]], longitudini_profilo, [cella[1]]]),
            np.concatenate([[fondo], quote_profilo, [fondo]]),
        ]
    )
    gradiente.set_clip_path(Polygon(sagoma, closed=True, transform=asse_profilo.transData))
    asse_profilo.plot(longitudini_profilo, quote_profilo, color=TESTO_TENUE, linewidth=1.0)
    asse_profilo.plot(
        cella[:2], [quota_cella, quota_cella], color=ACCENTO, linewidth=2.6, solid_capstyle="butt"
    )
    asse_profilo.annotate(
        "",
        xy=(VIGO[1], quota_cella),
        xytext=(VIGO[1], quota_vigo),
        arrowprops={
            "arrowstyle": "<->",
            "color": TESTO,
            "linewidth": 1.2,
            "shrinkA": 5.0,
            "shrinkB": 1.5,
        },
    )
    asse_profilo.plot(VIGO[1], quota_vigo, linestyle="none", zorder=6, **PUNTO_VIGO)
    asse_profilo.set_xlim(cella[0], cella[1])
    asse_profilo.set_ylim(fondo, cima)
    for scritta, posizione, allineamento in (("west", 0.006, "left"), ("east", 0.994, "right")):
        asse_profilo.text(
            posizione,
            0.04,
            scritta,
            transform=asse_profilo.transAxes,
            ha=allineamento,
            va="bottom",
            fontsize=11,
            color=TESTO,
        )
    fig.legend(
        handles=[
            Line2D([], [], linestyle="none", **PUNTO_VIGO),
            Line2D([], [], color=ACCENTO, linewidth=2.6),
            Line2D([], [], **LINEA_PROFILO),
        ],
        labels=[
            "Vigo di Cadore",
            "its model cell and its height",
            "profile below",
        ],
        loc="center",
        bbox_to_anchor=(0.5, 1.0 - CENTRO_LEGENDA / ALTEZZA),
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=TESTO,
        handlelength=1.8,
        handletextpad=0.6,
        columnspacing=2.0,
    )

    fotogrammi, durate = [], []

    def mostra(estensione: tuple, visibilita_connettori: float, durata: int) -> None:
        asse_modello.set_xlim(estensione[0], estensione[1])
        asse_modello.set_ylim(estensione[2], estensione[3])
        imposta_linee(linee_modello, estensione)
        for connettore in connettori:
            connettore.set_alpha(0.6 * visibilita_connettori)
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(durata)

    mostra(tappe[0], 1.0, FERMO_INIZIALE_MS)
    for indice, numero in enumerate(FOTOGRAMMI_PER_ZOOM):
        ultimo_zoom = indice == len(FOTOGRAMMI_PER_ZOOM) - 1
        for passo in range(1, numero + 1):
            peso = passo / numero
            svanire = rampa(peso, 0.2, 0.8) if ultimo_zoom else 0.0
            estensione = interpola_estensione(tappe[indice], tappe[indice + 1], peso)
            mostra(estensione, 1.0 - svanire, DURATA_MS)
        durate[-1] = PAUSA_TAPPA_MS
    durate[-1] = FERMO_FINALE_MS
    percorso = salva_gif(fotogrammi, "02_problema_zoom.gif", durate)
    moto_s = (sum(durate) - FERMO_FINALE_MS) / 1000
    print(
        f"{percorso}: {len(fotogrammi)} fotogrammi, {percorso.stat().st_size / 1e6:.1f} MB, "
        f"{moto_s:.1f} s di moto; cella ({riga}, {colonna}) quota {quota_cella:.0f} m, "
        f"Vigo nel DEM {quota_vigo:.0f} m"
    )


if __name__ == "__main__":
    main()
