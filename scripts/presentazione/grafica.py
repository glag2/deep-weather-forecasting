"""Stile, mappe e GIF condivisi dalle figure della presentazione (`docs/presentazione/`).

Le figure si disegnano con matplotlib a dimensione esatta in pixel e si salvano come GIF con
una tavolozza comune a tutti i fotogrammi, cosi' i colori non sfarfallano fra un fotogramma e
l'altro, e i pixel fermi trasparenti, cosi' ogni fotogramma pesa solo per quello che cambia.
Le mappe usano la griglia ERA5 del dominio (0,25 gradi, 75-10 N, 40 W-60 E).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = PROJECT_ROOT / "datasets"
CARTELLA_MEDIA = PROJECT_ROOT / "docs" / "presentazione" / "media"

# Tavolozza "Dolomiti" (scelta dell'autore il 25/11, poi resa piu' moderna): bianco calcare quasi
# neutro, grigi pietra senza marrone, corallo dell'enrosadira, turchese dei laghi alpini.
# Contrasti sul fondo: TESTO_TENUE 5,5:1, ACCENTO_SCURO 4,8:1, LAGO 4,7:1, PINO 4,7:1.
SFONDO = "#F8F7F4"
PANNELLO = "#FFFFFF"
PANNELLO_SCURO = "#F0EEEA"
BORDO = "#E2E0DB"
GRIGLIA = "#EBE9E5"
GRIGIO_MEDIO = "#A3A09A"
GRIGIO_CHIARO = "#D0CDC7"
TESTO = "#1C1B19"
TESTO_TENUE = "#67645E"
ACCENTO = "#E8553E"
ACCENTO_SCURO = "#C3412B"
ACCENTO_CHIARO = "#F4B2A5"
LAGO = "#0F7C77"
LARICE = "#E2A12B"
PINO = "#2A7D4D"
PRUGNA = "#7A5AB5"
GELO = "#3C8BD1"
COLORI_DI_MARCA = (
    SFONDO,
    PANNELLO,
    PANNELLO_SCURO,
    BORDO,
    GRIGLIA,
    GRIGIO_MEDIO,
    GRIGIO_CHIARO,
    TESTO,
    TESTO_TENUE,
    ACCENTO,
    ACCENTO_SCURO,
    ACCENTO_CHIARO,
    LAGO,
    LARICE,
    PINO,
    PRUGNA,
    GELO,
)

VIGO = (46.5004, 12.4726, 951.0)
# Cerchio delle Dolomiti della verifica: riquadro di righe e colonne della griglia ERA5.
RIGHE_DOLOMITI = (108, 121)
COLONNE_DOLOMITI = (202, 220)

# Mappe: pietra quasi neutra in rilievo e acqua color lago; nuvole e neve bianche restano leggibili.
MARE = LinearSegmentedColormap.from_list("mare", ["#D3E6E5", "#A6C9C9"])
TERRA = LinearSegmentedColormap.from_list("terra", ["#E4E3DF", "#C9C7C2", "#A2A09A", "#75736E"])
COSTA = "#7FA3A2"
OMBRA_NUVOLE = "#1E2A30"
NUVOLE = LinearSegmentedColormap.from_list(
    "nuvole", [(1, 1, 1, 0.0), (1, 1, 1, 0.35), (1, 1, 1, 0.95)]
)
TEMPERATURA = LinearSegmentedColormap.from_list(
    "temperatura", ["#2F62B0", "#86B3E3", "#F3F2EF", "#F2A285", "#CF3E2E"]
)


def imposta_carattere() -> str:
    """Segoe UI se installato (Windows), altrimenti il sans-serif di matplotlib."""
    disponibili = {font.name for font in font_manager.fontManager.ttflist}
    nome = "Segoe UI" if "Segoe UI" in disponibili else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": nome,
            "text.color": TESTO,
            "axes.labelcolor": TESTO,
            "axes.edgecolor": TESTO_TENUE,
            "xtick.color": TESTO_TENUE,
            "ytick.color": TESTO_TENUE,
            "axes.facecolor": SFONDO,
            "figure.facecolor": SFONDO,
            "savefig.facecolor": SFONDO,
        }
    )
    return nome


def figura(larghezza: int, altezza: int, dpi: int = 100) -> plt.Figure:
    """Figura di `larghezza` x `altezza` pixel esatti."""
    return plt.figure(figsize=(larghezza / dpi, altezza / dpi), dpi=dpi, facecolor=SFONDO)


def figura_cm(larghezza_cm: float, altezza_cm: float, dpi: int = 250) -> plt.Figure:
    """Figura grande quanto il riquadro sulla diapositiva: 10 pt nel grafico = 10 pt proiettati."""
    return plt.figure(figsize=(larghezza_cm / 2.54, altezza_cm / 2.54), dpi=dpi, facecolor=SFONDO)


def immagine_della_figura(fig: plt.Figure) -> np.ndarray:
    """Pixel RGB della figura disegnata."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def salva_png(fig: plt.Figure, nome: str) -> Path:
    percorso = CARTELLA_MEDIA / nome
    percorso.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(percorso, dpi=fig.dpi, facecolor=fig.get_facecolor())
    return percorso


def salva_gif(
    fotogrammi: Sequence[np.ndarray],
    nome: str,
    durata_ms: int | Sequence[int],
    *,
    retinatura: bool = False,
    colori: int = 255,
    zone_retinate: Sequence[tuple[int, int, int, int]] = (),
    trasparenza: bool = True,
    tolleranza: float | np.ndarray = 0,
    ciclo: int | None = 0,
) -> Path:
    """GIF con una tavolozza unica, stimata su un campione di fotogrammi, e i colori di marca.

    Con `trasparenza` (predefinita) un pixel che non cambia tiene l'indice del fotogramma prima e
    nella GIF resta trasparente (GIF89a, disposal 1): la retinatura non tremola e ogni fotogramma
    pesa solo per quello che cambia. Floyd-Steinberg su tutto il fotogramma con `retinatura`,
    altrimenti solo nelle `zone_retinate` (sinistra, alto, destra, basso in pixel: di solito le
    mappe), che entrano anche nel campione della tavolozza. `trasparenza=False` salva i fotogrammi
    interi come prima. `tolleranza` (scalare o matrice che si allarga ad altezza x larghezza): un
    pixel tiene l'indice di prima anche se il colore mostrato dista al piu' tanto dal nuovo (massimo
    sui tre canali, 0-255); l'errore resta entro la tolleranza, senza accumularsi.
    `ciclo`: 0 ripete all'infinito, None una volta sola.
    """
    if not fotogrammi:
        raise ValueError("nessun fotogramma")
    larghezza = fotogrammi[0].shape[1]
    zone = [] if retinatura else list(zone_retinate)
    campione = list(fotogrammi[:: max(1, len(fotogrammi) // 12)])
    for sinistra, alto, destra, basso in zone:
        # Ritagli della zona da fotogrammi sparsi, in fila, tagliati in righe larghe quanto la tela.
        passo = max(3, len(fotogrammi) // 32)
        striscia = np.concatenate([f[alto:basso, sinistra:destra] for f in fotogrammi[::passo]], 1)
        colonne = -(-striscia.shape[1] // larghezza) * larghezza
        striscia = np.take(striscia, np.arange(colonne) % striscia.shape[1], axis=1)
        campione += np.split(striscia, colonne // larghezza, axis=1)
    mosaico = Image.fromarray(np.concatenate(campione, axis=0))
    # Con la trasparenza una voce resta libera: Pillow la da' ai pixel fermi.
    stimati = min(colori, 256 - int(trasparenza) - len(COLORI_DI_MARCA))
    tavolozza = mosaico.quantize(colors=stimati, method=Image.Quantize.MEDIANCUT)
    # I colori di marca occupano voci proprie: piccoli accenti non finiscono sul colore vicino.
    voci = tavolozza.getpalette()[: 3 * stimati]
    for colore in COLORI_DI_MARCA:
        voci += [int(colore[indice : indice + 2], 16) for indice in (1, 3, 5)]
    # Le voci in piu' copiano l'ultimo colore: a pari distanza vince la prima, cosi' restano libere.
    voci += (voci[-3:] if trasparenza else [0, 0, 0]) * (256 - len(voci) // 3)
    tavolozza.putpalette(voci)
    colori_voci = np.array(voci, dtype=np.int16).reshape(-1, 3)
    retino = Image.Dither.FLOYDSTEINBERG if retinatura else Image.Dither.NONE
    immagini = []
    precedente = indici_precedenti = None
    for fotogramma in fotogrammi:
        indici = np.array(Image.fromarray(fotogramma).quantize(palette=tavolozza, dither=retino))
        for sinistra, alto, destra, basso in zone:
            ritaglio = Image.fromarray(
                np.ascontiguousarray(fotogramma[alto:basso, sinistra:destra])
            )
            indici[alto:basso, sinistra:destra] = np.asarray(
                ritaglio.quantize(palette=tavolozza, dither=Image.Dither.FLOYDSTEINBERG)
            )
        if trasparenza and precedente is not None:
            fermi = np.all(fotogramma == precedente, axis=2)
            if np.any(tolleranza):
                scarto = np.abs(colori_voci[indici_precedenti] - fotogramma).max(axis=2)
                fermi |= scarto <= tolleranza
            indici[fermi] = indici_precedenti[fermi]
        immagine = Image.fromarray(indici)
        immagine.putpalette(voci)
        immagini.append(immagine)
        precedente, indici_precedenti = fotogramma, indici
    percorso = CARTELLA_MEDIA / nome
    percorso.parent.mkdir(parents=True, exist_ok=True)
    # Tavolozza globale: sotto i 512 x 512 pixel Pillow ne ricompatterebbe una per fotogramma.
    opzioni = {"optimize": True, "palette": bytes(voci)} if trasparenza else {"optimize": False}
    immagini[0].save(
        percorso,
        save_all=True,
        append_images=immagini[1:],
        duration=list(durata_ms) if not isinstance(durata_ms, int) else durata_ms,
        loop=ciclo,
        disposal=1,
        **opzioni,
    )
    return percorso


def griglia() -> tuple[np.ndarray, np.ndarray]:
    """Latitudini (decrescenti) e longitudini della griglia del dominio."""
    statico = xr.open_zarr(DATASETS / "era5_static.zarr", consolidated=None)
    return statico["latitude"].values, statico["longitude"].values


def campi_statici() -> tuple[np.ndarray, np.ndarray]:
    """Maschera terra-mare (0-1) e quota del modello in metri sulla griglia."""
    statico = xr.open_zarr(DATASETS / "era5_static.zarr", consolidated=None)
    terra = statico["lsm"].values.astype(np.float32)
    quota = (statico["z"].values / 9.80665).astype(np.float32)
    return terra, quota


def ombreggiatura(
    quota: np.ndarray, passo_m: float, azimut: float = 315.0, altezza: float = 40.0
) -> np.ndarray:
    """Ombreggiatura del rilievo (0-1) da una griglia di quote a passo costante."""
    gradiente_y, gradiente_x = np.gradient(quota, passo_m)
    pendenza = np.pi / 2.0 - np.arctan(np.hypot(gradiente_x, gradiente_y))
    esposizione = np.arctan2(-gradiente_x, gradiente_y)
    azimut_rad = np.radians(360.0 - azimut + 90.0)
    altezza_rad = np.radians(altezza)
    luce = np.sin(altezza_rad) * np.sin(pendenza) + np.cos(altezza_rad) * np.cos(pendenza) * np.cos(
        azimut_rad - esposizione
    )
    return np.clip((luce + 1.0) / 2.0, 0.0, 1.0)


def sfondo_mappa(
    asse: plt.Axes,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    terra: np.ndarray,
    quota: np.ndarray,
    *,
    luce: float = 1.0,
    scurisci: float = 0.0,
) -> None:
    """Mare color lago, terra ombreggiata dalla quota del modello e linea di costa.

    `scurisci` sposta terra e mare verso i toni scuri: serve dove sopra passano nuvole bianche.
    """
    estensione = (
        longitudini[0] - 0.125,
        longitudini[-1] + 0.125,
        latitudini[-1] - 0.125,
        latitudini[0] + 0.125,
    )
    rilievo = ombreggiatura(quota, 25_000.0)
    valore = np.clip(
        0.15 + 0.55 * np.sqrt(np.clip(quota, 0, None) / 3000.0) + 0.25 * (rilievo - 0.5), 0, 1
    )
    # Un'unica immagine RGB mescolata con la frazione di terra: niente bordi scuri sulla costa,
    # che una maschera interpolata lascerebbe.
    colore_terra = TERRA(np.clip(valore * luce * (1.0 - scurisci) + scurisci, 0, 1))[..., :3]
    colore_mare = MARE(np.full_like(quota, 0.35 + 0.65 * scurisci))[..., :3]
    frazione = np.clip(terra, 0.0, 1.0)[..., None]
    asse.imshow(
        colore_mare * (1.0 - frazione) + colore_terra * frazione,
        extent=estensione,
        origin="upper",
        interpolation="bilinear",
    )
    asse.contour(
        longitudini,
        latitudini,
        terra,
        levels=[0.5],
        colors=[COSTA],
        linewidths=0.5,
        alpha=0.6,
    )


__all__ = [
    "ACCENTO",
    "ACCENTO_CHIARO",
    "ACCENTO_SCURO",
    "BORDO",
    "CARTELLA_MEDIA",
    "COLONNE_DOLOMITI",
    "COSTA",
    "DATASETS",
    "GELO",
    "GRIGIO_CHIARO",
    "GRIGIO_MEDIO",
    "GRIGLIA",
    "LAGO",
    "LARICE",
    "MARE",
    "NUVOLE",
    "OMBRA_NUVOLE",
    "PANNELLO",
    "PANNELLO_SCURO",
    "PINO",
    "PROJECT_ROOT",
    "PRUGNA",
    "RIGHE_DOLOMITI",
    "SFONDO",
    "TEMPERATURA",
    "TERRA",
    "TESTO",
    "TESTO_TENUE",
    "VIGO",
    "campi_statici",
    "figura",
    "figura_cm",
    "griglia",
    "immagine_della_figura",
    "imposta_carattere",
    "ombreggiatura",
    "salva_gif",
    "salva_png",
    "sfondo_mappa",
]
