"""GIF del titolo: nuvole Meteosat reali che scorrono sul dominio, a 6 ore, in ciclo.

Fonte: maschera di nuvole Meteosat (store operativo `msg_clm_recente.zarr`, CLM di EUMETSAT
sulla griglia ERA5), che per cella conta i pixel di ogni classe: la frazione nuvolosa e' la
quota di pixel `nuvola` fra quelli osservati. Fra due istanti reali le nuvole non sfumano sul
posto ma si spostano: lo spostamento viene stimato dai due campi (correlazione di fase su
riquadri sovrapposti) e i fotogrammi intermedi trasportano il primo campo in avanti e il
secondo all'indietro prima di mescolarli. Un istante senza osservazioni si salta (le nuvole si
fermerebbero per poi saltare) e ogni intervallo ha fotogrammi in proporzione alle sue ore.
Testi fissi dal primo fotogramma, la didascalia con fonte e periodo e il nome di Vigo di Cadore;
si muovono le nuvole, l'impulso su Vigo e la barra sottile del ciclo.
Lo store ha un buco dal 10/11 12 UTC al 14/11 18 UTC: il periodo predefinito (10 giorni) parte
dopo. Il velo chiaro dietro al titolo non sta nella GIF ma nella diapositiva; sotto il velo la GIF
tiene i colori del fotogramma prima con piu' tolleranza, perche' li' si vedono attenuati: se il
velo cambia, la GIF va rifatta.

Uso (periodo della presentazione):
    python scripts/presentazione/gif_titolo.py --da 2026-11-23T00 --a 2026-12-02T00
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    DATASETS,
    GRIGIO_CHIARO,
    OMBRA_NUVOLE,
    PANNELLO,
    TESTO,
    VIGO,
    campi_statici,
    figura_cm,
    griglia,
    immagine_della_figura,
    imposta_carattere,
    salva_gif,
    sfondo_mappa,
)
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import shift as sposta

# 960 x 540 pixel su tutta la diapositiva (28 x 15,75 cm): i punti dei testi sono quelli proiettati.
LARGHEZZA, LARGHEZZA_CM, ALTEZZA_CM = 960, 28.0, 15.75
# Riquadro 16:9 dentro il disco visto da Meteosat (oltre, la maschera non ha dati).
OVEST, EST, SUD, NORD = -24.0, 38.0, 22.6, 57.5
# Fotogrammi ogni 6 ore (l'istante reale e due intermedi); un intervallo piu' lungo ne ha di piu'.
PASSI_INTERMEDI = 3
DURATA_MS = 110
# Dall'ultimo istante si torna al primo con una dissolvenza, senza spostamento.
FOTOGRAMMI_CHIUSURA = 8
# Un impulso attorno a Vigo ogni 12 fotogrammi.
PERIODO_IMPULSO = 12
# Le nuvole sottili restano trasparenti: alfa = frazione^1,6, al piu' 0,93.
NUVOLE_MORBIDE = LinearSegmentedColormap.from_list(
    "nuvole_morbide", [(1, 1, 1, 0.93 * (valore / 8) ** 1.6) for valore in range(9)]
)
OMBRA = LinearSegmentedColormap.from_list(
    "ombra", [(*to_rgb(OMBRA_NUVOLE), 0.0), (*to_rgb(OMBRA_NUVOLE), 0.36)]
)
# Ombra a sud-est di 2 celle (0,5 gradi), sfocata: rilievo senza coprire la mappa.
SPOSTAMENTO_OMBRA = (2.0, 2.0)
# Velo della copertina (contenuti.py: 19 cm; costruisci_presentazione.scrivi_velo: 92% fino al 45%,
# poi sfuma a zero). Un pixel tiene il colore di prima finche' lo scarto, attenuato dal velo, resta
# entro SCARTO_VISIBILE su 255: sulla diapositiva non si vede, nella GIF dimezza il peso.
VELO_CM, VELO_PIENO, VELO_ALFA = 19.0, 0.45, 0.92
SCARTO_VISIBILE = 8


def frazioni_nuvolose(da: str, a: str) -> tuple[np.ndarray, np.ndarray]:
    store = xr.open_zarr(DATASETS / "msg_clm_recente.zarr", consolidated=None)
    tempi = store["valid_time"].values
    scelti = np.flatnonzero((tempi >= np.datetime64(da)) & (tempi <= np.datetime64(a)))
    if scelti.size < 2:
        raise SystemExit("servono almeno due istanti nel periodo")
    conteggi = store["frazioni"].isel(slot=scelti)
    nuvola = conteggi.sel(classe="nuvola").values.astype(np.float32)
    osservati = nuvola + conteggi.sel(classe=["sereno_acqua", "sereno_terra"]).sum("classe").values
    with np.errstate(invalid="ignore", divide="ignore"):
        frazioni = np.where(osservati > 0, nuvola / osservati, np.nan).astype(np.float32)
        copertura = osservati / np.maximum(store["pixel_per_cella"].values, 1.0)
    # Un buco si riempie con l'istante precedente: e' sfondo, non un dato da verificare.
    for indice in range(1, len(frazioni)):
        buco = np.isnan(frazioni[indice])
        frazioni[indice][buco] = frazioni[indice - 1][buco]
    frazioni = np.nan_to_num(frazioni, nan=0.0)
    # Un istante tutto vuoto ne e' una copia: le nuvole si fermerebbero e poi salterebbero.
    nuovi = np.r_[True, np.any(frazioni[1:] != frazioni[:-1], axis=(1, 2))]
    frazioni, scelti = frazioni[nuovi], scelti[nuovi]
    # Verso il bordo del disco le nuvole svaniscono invece di finire su un arco netto.
    visibile = gaussian_filter(np.clip(np.nanmedian(copertura, axis=0), 0, 1), sigma=4)
    # Mezza cella di sfumatura: toglie la scalettatura dei 0,25 gradi senza spostare le nuvole.
    return gaussian_filter(frazioni, sigma=(0, 0.6, 0.6)) * visibile, tempi[scelti]


def _affina(prima: float, centro: float, dopo: float) -> float:
    """Posizione del massimo fra tre campioni, con una parabola (frazione di cella)."""
    denominatore = prima - 2.0 * centro + dopo
    return 0.0 if abs(denominatore) < 1e-9 else 0.5 * (prima - dopo) / denominatore


def spostamento(
    prima: np.ndarray, dopo: np.ndarray, lato: int = 32, passo: int = 16, massimo: float = 12.0
) -> np.ndarray:
    """Campo (dy, dx) in celle che porta le nuvole di `prima` su `dopo`, liscio su tutta la griglia.

    Correlazione di fase su riquadri sovrapposti; non votano i riquadri senza struttura (sereno o
    coperto uniforme) ne' quelli con picco debole o spostamento implausibile, poi una media
    gaussiana pesata dalla forza del picco riempie i vuoti e liscia il campo.
    """
    righe, colonne = prima.shape
    meta = lato // 2
    finestra = np.outer(np.hanning(lato), np.hanning(lato))
    centri_y = np.arange(meta, righe - meta + 1, passo)
    centri_x = np.arange(meta, colonne - meta + 1, passo)
    voti = np.zeros((2, centri_y.size, centri_x.size))
    pesi = np.zeros((centri_y.size, centri_x.size))
    for riga, cy in enumerate(centri_y):
        for colonna, cx in enumerate(centri_x):
            a = prima[cy - meta : cy + meta, cx - meta : cx + meta]
            b = dopo[cy - meta : cy + meta, cx - meta : cx + meta]
            if a.std() < 0.05 or b.std() < 0.05:
                continue
            croce = np.fft.fft2((b - b.mean()) * finestra) * np.conj(
                np.fft.fft2((a - a.mean()) * finestra)
            )
            correlazione = np.real(np.fft.ifft2(croce / (np.abs(croce) + 1e-9)))
            py, px = np.unravel_index(int(np.argmax(correlazione)), correlazione.shape)
            picco = correlazione[py, px]
            dy = py + _affina(correlazione[py - 1, px], picco, correlazione[(py + 1) % lato, px])
            dx = px + _affina(correlazione[py, px - 1], picco, correlazione[py, (px + 1) % lato])
            dy, dx = (valore - lato if valore > meta else valore for valore in (dy, dx))
            if picco < 0.08 or math.hypot(dy, dx) > massimo:
                continue
            voti[:, riga, colonna] = dy, dx
            pesi[riga, colonna] = picco
    normale = gaussian_filter(pesi, 1.0) + 1e-6
    campo = np.stack([gaussian_filter(voti[k] * pesi, 1.0) / normale for k in range(2)])
    yy = np.interp(np.arange(righe), centri_y, np.arange(centri_y.size))
    xx = np.interp(np.arange(colonne), centri_x, np.arange(centri_x.size))
    coordinate = np.meshgrid(yy, xx, indexing="ij")
    return np.stack(
        [map_coordinates(campo[k], coordinate, order=1, mode="nearest") for k in range(2)]
    )


def intermedio(
    prima: np.ndarray, dopo: np.ndarray, flusso: np.ndarray, frazione: float
) -> np.ndarray:
    """Campo a `frazione` fra i due istanti: entrambi trasportati lungo il flusso, poi mescolati."""
    righe, colonne = prima.shape
    yy, xx = np.mgrid[0:righe, 0:colonne].astype(np.float32)
    dy, dx = flusso
    avanti = map_coordinates(
        prima, [yy - frazione * dy, xx - frazione * dx], order=1, mode="nearest"
    )
    indietro = map_coordinates(
        dopo, [yy + (1 - frazione) * dy, xx + (1 - frazione) * dx], order=1, mode="nearest"
    )
    return (1 - frazione) * avanti + frazione * indietro


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--da", default="2026-11-15T00")
    parser.add_argument("--a", default="2026-11-24T18")
    args = parser.parse_args()
    imposta_carattere()
    latitudini, longitudini = griglia()
    terra, quota = campi_statici()
    frazioni, tempi = frazioni_nuvolose(args.da, args.a)

    def ombra_di(campo: np.ndarray) -> np.ndarray:
        return gaussian_filter(sposta(campo, SPOSTAMENTO_OMBRA, order=1, cval=0.0), sigma=1.5)

    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM, dpi=(LARGHEZZA + 0.5) * 2.54 / LARGHEZZA_CM)
    asse = fig.add_axes((0, 0, 1, 1))
    asse.set_axis_off()
    sfondo_mappa(asse, latitudini, longitudini, terra, quota, scurisci=0.45)
    estensione = (
        longitudini[0] - 0.125,
        longitudini[-1] + 0.125,
        latitudini[-1] - 0.125,
        latitudini[0] + 0.125,
    )
    ombra = asse.imshow(
        ombra_di(frazioni[0]),
        cmap=OMBRA,
        vmin=0,
        vmax=1,
        extent=estensione,
        origin="upper",
        interpolation="bilinear",
    )
    strato = asse.imshow(
        frazioni[0],
        cmap=NUVOLE_MORBIDE,
        vmin=0,
        vmax=1,
        extent=estensione,
        origin="upper",
        interpolation="bilinear",
    )
    (impulso,) = asse.plot(
        VIGO[1],
        VIGO[0],
        "o",
        markerfacecolor="none",
        markeredgecolor=ACCENTO,
        markeredgewidth=1.6,
        zorder=5,
    )
    asse.plot(
        VIGO[1],
        VIGO[0],
        "o",
        color=ACCENTO,
        markersize=10,
        markeredgecolor=PANNELLO,
        markeredgewidth=1.5,
        zorder=6,
    )
    asse.annotate(
        "Vigo di Cadore",
        (VIGO[1], VIGO[0]),
        xytext=(12, 0),
        textcoords="offset points",
        fontsize=12,
        color=TESTO,
        va="center",
        zorder=7,
        bbox={
            "boxstyle": "round,pad=0.3,rounding_size=0.5",
            "facecolor": PANNELLO,
            "edgecolor": "none",
            "alpha": 0.9,
        },
    )
    asse.set_xlim(OVEST, EST)
    asse.set_ylim(SUD, NORD)
    asse.set_aspect("auto")
    # Didascalia fissa in basso a destra, fuori dal velo, con la barra sottile del ciclo.
    primo, ultimo = (istante.astype("datetime64[s]").item() for istante in (tempi[0], tempi[-1]))
    anno = "" if primo.year == ultimo.year else f" {primo.year}"
    didascalia = fig.text(
        1.0 - 0.7 / LARGHEZZA_CM,
        0.75 / ALTEZZA_CM,
        f"Meteosat clouds, {primo.day} {primo:%b}{anno} \u2013 {ultimo.day} {ultimo:%b %Y}",
        fontsize=12,
        color=TESTO,
        ha="right",
        va="baseline",
        zorder=3,
    )
    scritta = didascalia.get_window_extent(fig.canvas.get_renderer())
    scritta = scritta.transformed(fig.transFigure.inverted())
    margine_x, margine_y = 0.25 / LARGHEZZA_CM, 0.18 / ALTEZZA_CM
    y_barra = scritta.y0 - 0.2 / ALTEZZA_CM
    fig.patches.append(
        FancyBboxPatch(
            (scritta.x0 - margine_x, y_barra - margine_y),
            scritta.width + 2 * margine_x,
            scritta.y1 - y_barra + 2 * margine_y,
            boxstyle="round,pad=0,rounding_size=0.01",
            transform=fig.transFigure,
            facecolor=PANNELLO,
            edgecolor="none",
            alpha=0.9,
            zorder=2,
        )
    )
    traccia = Line2D(
        [scritta.x0, scritta.x1],
        [y_barra, y_barra],
        transform=fig.transFigure,
        color=GRIGIO_CHIARO,
        linewidth=2.0,
        solid_capstyle="round",
        zorder=2.5,
    )
    barra = Line2D(
        [scritta.x0, scritta.x0],
        [y_barra, y_barra],
        transform=fig.transFigure,
        color=ACCENTO,
        linewidth=2.0,
        solid_capstyle="round",
        zorder=2.6,
    )
    fig.add_artist(traccia)
    fig.add_artist(barra)

    flussi = [spostamento(frazioni[k], frazioni[k + 1]) for k in range(len(frazioni) - 1)]
    sequenza = []
    for indice, flusso in enumerate(flussi):
        # Fotogrammi in proporzione alle ore: un istante saltato non accelera le nuvole.
        ore = (tempi[indice + 1] - tempi[indice]) / np.timedelta64(6, "h")
        passi = PASSI_INTERMEDI * round(ore)
        for passo in range(passi):
            sequenza.append(
                intermedio(frazioni[indice], frazioni[indice + 1], flusso, passo / passi)
            )
    for passo in range(FOTOGRAMMI_CHIUSURA):
        peso = 0.5 - 0.5 * math.cos(math.pi * passo / FOTOGRAMMI_CHIUSURA)
        sequenza.append((1 - peso) * frazioni[-1] + peso * frazioni[0])

    fotogrammi = []
    for numero, campo in enumerate(sequenza):
        strato.set_data(campo)
        ombra.set_data(ombra_di(campo))
        avanzamento = (numero + 1) / len(sequenza)
        barra.set_xdata([scritta.x0, scritta.x0 + scritta.width * avanzamento])
        fase = (numero % PERIODO_IMPULSO) / PERIODO_IMPULSO
        impulso.set_markersize(10 + 20 * fase)
        impulso.set_alpha(0.9 * (1 - fase) ** 1.5)
        fotogrammi.append(immagine_della_figura(fig))
    # Tolleranza per colonna: SCARTO_VISIBILE fuori dal velo, di piu' dove il velo attenua.
    x_cm = (np.arange(LARGHEZZA) + 0.5) * LARGHEZZA_CM / LARGHEZZA
    sfumatura = np.clip((x_cm / VELO_CM - VELO_PIENO) / (1.0 - VELO_PIENO), 0.0, 1.0)
    oltre_il_velo = 1.0 - VELO_ALFA * (1.0 - sfumatura**2 * (3.0 - 2.0 * sfumatura))
    tolleranza = np.minimum(SCARTO_VISIBILE / oltre_il_velo, 64.0)[None, :]
    percorso = salva_gif(
        fotogrammi, "01_titolo_nuvole.gif", DURATA_MS, colori=170, tolleranza=tolleranza
    )
    spostamenti = np.concatenate([np.hypot(*flusso).ravel() for flusso in flussi])
    print(
        f"{percorso}: {len(tempi)} istanti, {len(fotogrammi)} fotogrammi, "
        f"{len(fotogrammi) * DURATA_MS / 1000:.1f} s, {percorso.stat().st_size / 1e6:.1f} MB; "
        f"spostamento mediano {np.median(spostamenti):.1f} celle per intervallo, "
        f"p95 {np.quantile(spostamenti, 0.95):.1f}"
    )


if __name__ == "__main__":
    main()
