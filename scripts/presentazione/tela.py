"""Tela per le GIF grandi del README: testo e forme nitide, mappe a classi di colore, GIF in flusso.

Disegna con Pillow a dimensione esatta in pixel, senza figure matplotlib: un fotogramma da
1920 x 1200 costa pochi centesimi di secondo e le mappe hanno solo i colori della loro scala, che
una GIF comprime bene e riproduce uguali. `ScrittoreGif` scrive un fotogramma alla volta (in memoria
ne restano due), solo nel riquadro che cambia e con i pixel fermi trasparenti.

Le tinte sono quelle di `grafica.py`.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from grafica import (
    ACCENTO_SCURO,
    BORDO,
    GELO,
    GRIGIO_CHIARO,
    LAGO,
    PANNELLO,
    PRUGNA,
    SFONDO,
    TESTO,
    TESTO_TENUE,
)
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import GifImagePlugin, Image, ImageDraw, ImageFont

COSTA, COSTA_TENUE = "#3F3D39", "#8B8882"
SOVRACAMPIONE = 4
Riquadro = tuple[float, float, float, float]
# Contorni delle terre emerse di Natural Earth, scala 1:110 milioni, pubblico dominio.
TERRE_EMERSE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_land.geojson"


def rgb(colore: str) -> tuple[int, int, int]:
    return tuple(round(255 * canale) for canale in to_rgb(colore))


def mescola(colore: str, altro: str, quota: float) -> str:
    """Il colore con una `quota` (da 0 a 1) di `altro`."""
    parti = zip(rgb(colore), rgb(altro), strict=True)
    return "#" + "".join(f"{round(a + (b - a) * quota):02X}" for a, b in parti)


@lru_cache(maxsize=64)
def carattere(misura: int, peso: str = "regular") -> ImageFont.FreeTypeFont:
    """Segoe UI dove c'e' (Windows), altrimenti il carattere predefinito di matplotlib."""
    nomi = ["Segoe UI", "Helvetica Neue", "DejaVu Sans"]
    percorso = font_manager.findfont(font_manager.FontProperties(family=nomi, weight=peso))
    return ImageFont.truetype(percorso, misura)


# --------------------------------------------------------------------------- #
# Scale di colore
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Scala:
    """Classi di colore: `len(colori) == len(limiti) + 1`, dal valore piu' basso al piu' alto."""

    limiti: tuple[float, ...]
    colori: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.colori) != len(self.limiti) + 1:
            raise ValueError(f"{len(self.colori)} colori per {len(self.limiti)} limiti")

    def dipingi(self, campo: np.ndarray, vuoto: str = PANNELLO) -> np.ndarray:
        """`(..., 3)` uint8; i NaN prendono il colore `vuoto`."""
        tabella = np.array([rgb(colore) for colore in (*self.colori, vuoto)], dtype=np.uint8)
        classi = np.digitize(campo, self.limiti)
        classi[~np.isfinite(campo)] = len(self.colori)
        return tabella[classi]


class Rampa:
    """Una sfumatura tagliata in classi fisse: tutte le scale che ne nascono usano gli stessi
    colori, cosi' i 256 di una GIF bastano a molte variabili."""

    def __init__(self, sfumatura: Sequence[str], classi: int) -> None:
        mappa = LinearSegmentedColormap.from_list("rampa", list(sfumatura))
        quote = np.linspace(0.0, 1.0, classi)
        self.colori = tuple(
            "#" + "".join(f"{round(255 * c):02X}" for c in mappa(q)[:3]) for q in quote
        )

    def __call__(self, *limiti: float) -> Scala:
        return Scala(tuple(float(limite) for limite in limiti), self.colori)

    def passo(self, minimo: float, massimo: float) -> Scala:
        """Limiti a passo costante da `minimo` a `massimo`."""
        return self(*np.linspace(minimo, massimo, len(self.colori) - 1))


TERMICA = Rampa(("#1D4484", "#2F62B0", "#86B3E3", "#F3F2EF", "#F2A285", "#CF3E2E", "#8F2A1F"), 17)
SEGNATA = Rampa(("#4B3480", PRUGNA, "#C3B3DF", "#F3F2EF", "#F1D29B", "#C98A1C", "#80540A"), 11)
BLU = Rampa(("#F4F7FA", "#C5DDF0", "#7FB4DF", GELO, "#1F5E99", "#123A63"), 10)
TURCHESE = Rampa(("#F3F6F5", "#BBDBD8", "#6DB2AC", LAGO, "#084E4B"), 9)
GRIGIA = Rampa(("#F6F5F2", "#DDDAD5", "#BDBAB4", "#9B9892", "#7A7771"), 10)
VIOLA = Rampa(("#F6F4FA", "#D3C8E8", "#A78FD0", PRUGNA, "#442C78"), 9)
CORALLO = Rampa(("#FBF6F4", "#F8CFC5", "#F0987F", "#E8553E", ACCENTO_SCURO, "#7E2517"), 9)
TERRENO = Rampa(("#E4E9DF", "#E3DCCB", "#CDBDA3", "#AD9678", "#8A725A", "#6B5747"), 9)
# Lo stesso rilievo schiarito, come fondo su cui leggere dei punti.
TERRENO_TENUE = Rampa([mescola(colore, PANNELLO, 0.5) for colore in TERRENO.colori], 9)
MARE = "#C9DEDE"
COLORI_DELLE_MAPPE = (
    *TERMICA.colori,
    *SEGNATA.colori,
    *BLU.colori,
    *TURCHESE.colori,
    *GRIGIA.colori,
    *VIOLA.colori,
    *CORALLO.colori,
    *TERRENO.colori,
    *TERRENO_TENUE.colori,
    MARE,
    COSTA,
    COSTA_TENUE,
)


# --------------------------------------------------------------------------- #
# Mappe
# --------------------------------------------------------------------------- #


def ridimensiona(
    campo: np.ndarray,
    larghezza: int,
    altezza: int,
    *,
    celle: bool = False,
    vista: Riquadro | None = None,
) -> np.ndarray:
    """Il campo a `(altezza, larghezza)` pixel, interpolato oppure a celle piene. `vista` ne prende
    una parte: (sinistra, alto, destra, basso) in celle. I NaN restano."""
    metodo = Image.Resampling.NEAREST if celle else Image.Resampling.BILINEAR
    valori = np.asarray(campo, dtype=np.float32)

    def scala(pieni: np.ndarray) -> np.ndarray:
        immagine = Image.fromarray(np.ascontiguousarray(pieni))
        return np.asarray(immagine.resize((int(larghezza), int(altezza)), metodo, box=vista))

    assenti = ~np.isfinite(valori)
    if not assenti.any():
        return scala(valori)
    peso = scala((~assenti).astype(np.float32))
    somma = scala(np.where(assenti, 0.0, valori).astype(np.float32))
    return np.where(peso > 0.5, somma / np.maximum(peso, 1e-6), np.nan)


def contorno(maschera: np.ndarray) -> np.ndarray:
    """I pixel dove una maschera booleana cambia verso destra o verso il basso."""
    bordo = np.zeros(maschera.shape, dtype=bool)
    bordo[:, :-1] |= maschera[:, 1:] != maschera[:, :-1]
    bordo[:-1, :] |= maschera[1:, :] != maschera[:-1, :]
    return bordo


def terre_emerse(percorso: Path, larghezza: int = 1440, altezza: int = 720) -> np.ndarray:
    """`(altezza, larghezza)` booleana del globo da 90 N e 180 O, da `percorso`; se il file manca lo
    scarica da Natural Earth."""
    if not percorso.exists():
        risposta = requests.get(TERRE_EMERSE, timeout=60)
        risposta.raise_for_status()
        percorso.parent.mkdir(parents=True, exist_ok=True)
        percorso.write_bytes(risposta.content)
    immagine = Image.new("L", (larghezza, altezza), 0)
    penna = ImageDraw.Draw(immagine)
    for voce in json.loads(percorso.read_text(encoding="utf-8"))["features"]:
        geometria = voce["geometry"]
        poligoni = (
            [geometria["coordinates"]]
            if geometria["type"] == "Polygon"
            else geometria["coordinates"]
        )
        for anelli in poligoni:
            for posto, anello in enumerate(anelli):
                punti = [
                    ((lon + 180.0) / 360.0 * larghezza, (90.0 - lat) / 180.0 * altezza)
                    for lon, lat, *_ in anello
                ]
                penna.polygon(punti, fill=0 if posto else 255)
    return np.asarray(immagine) > 127


def tratteggio(altezza: int, larghezza: int) -> np.ndarray:
    """`(altezza, larghezza, 3)` a righe oblique tenui: il segno di "nessun dato"."""
    righe = (np.arange(altezza)[:, None] + np.arange(larghezza)[None]) % 12 < 2
    return np.where(righe[..., None], np.uint8(rgb(GRIGIO_CHIARO)), np.uint8(rgb(PANNELLO)))


class Mappa:
    """Un riquadro geografico in pixel con la sua costa.

    `terra` e' la frazione (o maschera) di terra sulla griglia dei campi; `vista` ne prende una
    parte, in celle come in `ridimensiona`.
    """

    def __init__(
        self,
        terra: np.ndarray,
        larghezza: int,
        altezza: int,
        *,
        vista: Riquadro | None = None,
        costa: str = COSTA,
    ) -> None:
        self.larghezza, self.altezza = int(larghezza), int(altezza)
        self.celle = terra.shape
        self.vista = vista or (0.0, 0.0, float(terra.shape[1]), float(terra.shape[0]))
        self.terra = (
            ridimensiona(terra.astype(np.float32), larghezza, altezza, vista=self.vista) >= 0.5
        )
        self.costa, self._bordo = rgb(costa), contorno(self.terra)

    def campo(
        self,
        valori: np.ndarray,
        scala: Scala,
        *,
        celle: bool = False,
        vuoto: str | None = PANNELLO,
        vista: Riquadro | None = None,
    ) -> np.ndarray:
        """`(altezza, larghezza, 3)`: il campo dipinto con la costa sopra. Una griglia piu' rada
        della terra vale sullo stesso riquadro, salvo `vista` in celle del campo. I NaN prendono il
        colore `vuoto`, o il tratteggio se e' None."""
        if vista is None:
            passo_y, passo_x = (
                terra / campo for terra, campo in zip(self.celle, valori.shape, strict=True)
            )
            sinistra, alto, destra, basso = self.vista
            vista = (sinistra / passo_x, alto / passo_y, destra / passo_x, basso / passo_y)
        grandi = ridimensiona(valori, self.larghezza, self.altezza, celle=celle, vista=vista)
        pixel = scala.dipingi(grandi, vuoto or PANNELLO)
        if vuoto is None:
            assenti = ~np.isfinite(grandi)
            pixel[assenti] = tratteggio(self.altezza, self.larghezza)[assenti]
        return self.con_costa(pixel)

    def con_costa(self, pixel: np.ndarray) -> np.ndarray:
        pixel[self._bordo] = self.costa
        return pixel

    def posto(
        self, righe: np.ndarray | float, colonne: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(x, y)` in pixel della mappa per righe e colonne in celle (interi al centro cella)."""
        sinistra, alto, destra, basso = self.vista
        x = (np.asarray(colonne) + 0.5 - sinistra) / (destra - sinistra) * self.larghezza
        y = (np.asarray(righe) + 0.5 - alto) / (basso - alto) * self.altezza
        return x, y


def punti(
    pixel: np.ndarray,
    ascisse: np.ndarray,
    ordinate: np.ndarray,
    colori: np.ndarray,
    raggio: float,
    bordo: str = COSTA_TENUE,
) -> None:
    """Dischi sfumati di `raggio`, con un filo attorno, sopra `pixel` `(H, W, 3)`: uno per ascissa,
    ordinata e colore."""
    portata = int(np.ceil(raggio + 2))
    scarti = np.arange(-portata, portata + 1)
    filo = np.array(rgb(bordo), dtype=np.float32)
    for x, y, colore in zip(ascisse, ordinate, colori, strict=True):
        righe, colonne = round(float(y)) + scarti, round(float(x)) + scarti
        righe = righe[(righe >= 0) & (righe < pixel.shape[0])]
        colonne = colonne[(colonne >= 0) & (colonne < pixel.shape[1])]
        if not (righe.size and colonne.size):
            continue
        distanza = np.hypot(righe[:, None] - y, colonne[None] - x)
        disco = np.clip(raggio + 0.5 - distanza, 0.0, 1.0)[..., None]
        intero = np.clip(raggio + 1.5 - distanza, 0.0, 1.0)[..., None]
        zona = pixel[righe[0] : righe[-1] + 1, colonne[0] : colonne[-1] + 1]
        sopra = filo + (np.asarray(colore, dtype=np.float32) - filo) * disco
        zona[:] = np.rint(zona + (sopra - zona) * intero).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Tela
# --------------------------------------------------------------------------- #


def _tratti(
    spezzata: Sequence[tuple[float, float]], lungo: float
) -> list[list[tuple[float, float]]]:
    """I tratti pieni di una spezzata tratteggiata, con vuoti lunghi quanto i pieni."""
    punti_ = np.array(spezzata, dtype=float)
    percorso = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(punti_, axis=0).T))])
    pezzi = []
    for inizio in np.arange(0.0, percorso[-1], 2 * lungo):
        fine = min(inizio + lungo, percorso[-1])
        dentro = percorso[(percorso > inizio) & (percorso < fine)]
        quote = np.concatenate([[inizio], dentro, [fine]])
        ascisse, ordinate = (np.interp(quote, percorso, punti_[:, asse]) for asse in (0, 1))
        pezzi.append(list(zip(ascisse.tolist(), ordinate.tolist(), strict=True)))
    return pezzi


class Tela:
    """Un'immagine su cui disegnare in pixel, con l'origine in alto a sinistra."""

    def __init__(self, larghezza: int, altezza: int, fondo: str = SFONDO) -> None:
        self.immagine = Image.new("RGB", (larghezza, altezza), rgb(fondo))
        self._penna = ImageDraw.Draw(self.immagine)

    def copia(self) -> Tela:
        nuova = object.__new__(Tela)
        nuova.immagine = self.immagine.copy()
        nuova._penna = ImageDraw.Draw(nuova.immagine)
        return nuova

    # Testo --------------------------------------------------------------------------------------

    def testo(
        self,
        x: float,
        y: float,
        scritta: str,
        misura: int = 26,
        colore: str = TESTO,
        peso: str = "regular",
        ancora: str = "ls",
    ) -> float:
        """Scrive con l'ancora di Pillow (inizio riga, linea di base) e rende la x finale."""
        forma = carattere(misura, peso)
        self._penna.text((x, y), scritta, font=forma, fill=rgb(colore), anchor=ancora)
        return x + forma.getlength(scritta)

    def riga(self, x: float, y: float, pezzi: Sequence[tuple], misura: int = 26) -> float:
        """Pezzi `(scritta, colore, peso)` di seguito sulla stessa linea di base."""
        for scritta, *stile in pezzi:
            x = self.testo(x, y, scritta, misura, *stile)
        return x

    def paragrafo(
        self,
        x: float,
        y: float,
        scritta: str,
        larghezza: float,
        misura: int = 26,
        colore: str = TESTO_TENUE,
        peso: str = "regular",
        interlinea: float = 1.34,
    ) -> float:
        """Testo a capo entro `larghezza`; rende la linea di base che seguirebbe."""
        forma, riga = carattere(misura, peso), ""
        for parola in scritta.split():
            prova = f"{riga} {parola}".strip()
            if riga and forma.getlength(prova) > larghezza:
                self.testo(x, y, riga, misura, colore, peso)
                y += round(misura * interlinea)
                prova = parola
            riga = prova
        self.testo(x, y, riga, misura, colore, peso)
        return y + round(misura * interlinea)

    # Forme --------------------------------------------------------------------------------------

    def _forma(self, riquadro: Riquadro, colore: str, disegna: Callable) -> None:
        """Forma con i bordi sfumati: disegnata in grande in una maschera e rimpicciolita."""
        x0, y0 = (int(np.floor(v)) - 1 for v in riquadro[:2])
        x1, y1 = (int(np.ceil(v)) + 1 for v in riquadro[2:])
        maschera = Image.new("L", ((x1 - x0) * SOVRACAMPIONE, (y1 - y0) * SOVRACAMPIONE), 0)

        def punto(x: float, y: float) -> tuple[float, float]:
            return (x - x0) * SOVRACAMPIONE, (y - y0) * SOVRACAMPIONE

        disegna(ImageDraw.Draw(maschera), punto)
        maschera = maschera.resize((x1 - x0, y1 - y0), Image.Resampling.BOX)
        self.immagine.paste(rgb(colore), (x0, y0), maschera)

    def rettangolo(
        self,
        riquadro: Riquadro,
        fondo: str | None = PANNELLO,
        bordo: str | None = None,
        spessore: float = 2.0,
        raggio: float = 0.0,
    ) -> None:
        """Rettangolo pieno, bordato o entrambi; il bordo sta dentro il riquadro."""
        x0, y0, x1, y1 = riquadro

        def pieno(rientro: float) -> Callable:
            def disegna(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
                a, b = punto(x0 + rientro, y0 + rientro), punto(x1 - rientro, y1 - rientro)
                tondo = max(raggio - rientro, 0.0) * SOVRACAMPIONE
                penna.rounded_rectangle((*a, b[0] - 1, b[1] - 1), tondo, fill=255)

            return disegna

        def cornice(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
            a, b = punto(x0, y0), punto(x1, y1)
            largo, tondo = round(spessore * SOVRACAMPIONE), raggio * SOVRACAMPIONE
            penna.rounded_rectangle((*a, b[0] - 1, b[1] - 1), tondo, outline=255, width=largo)

        if fondo is not None:
            if bordo is not None:
                self._forma(riquadro, bordo, pieno(0.0))
            self._forma(riquadro, fondo, pieno(spessore if bordo is not None else 0.0))
        elif bordo is not None:
            self._forma(riquadro, bordo, cornice)

    def linea(
        self,
        spezzata: Sequence[tuple[float, float]],
        colore: str,
        spessore: float = 2.0,
        tratto: float | None = None,
    ) -> None:
        """Spezzata con estremi e giunti tondi, oppure a tratti lunghi `tratto` pixel."""
        if tratto is not None:
            for pezzo in _tratti(spezzata, tratto):
                self.linea(pezzo, colore, spessore)
            return
        ascisse, ordinate = zip(*spezzata, strict=True)
        mezzo = spessore * SOVRACAMPIONE / 2

        def disegna(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
            grandi = [punto(x, y) for x, y in spezzata]
            penna.line(grandi, fill=255, width=round(spessore * SOVRACAMPIONE), joint="curve")
            for x, y in grandi:
                penna.ellipse((x - mezzo, y - mezzo, x + mezzo, y + mezzo), fill=255)

        riquadro = (
            min(ascisse) - spessore,
            min(ordinate) - spessore,
            max(ascisse) + spessore,
            max(ordinate) + spessore,
        )
        self._forma(riquadro, colore, disegna)

    def poligono(self, vertici: Sequence[tuple[float, float]], colore: str) -> None:
        ascisse, ordinate = zip(*vertici, strict=True)

        def disegna(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
            penna.polygon([punto(x, y) for x, y in vertici], fill=255)

        self._forma((min(ascisse), min(ordinate), max(ascisse), max(ordinate)), colore, disegna)

    def freccia(
        self, da: tuple[float, float], a: tuple[float, float], colore: str, spessore: float = 4.0
    ) -> None:
        """Freccia orizzontale o verticale che parte da `da` e tocca con la punta `a`."""
        partenza, arrivo = np.array(da, dtype=float), np.array(a, dtype=float)
        verso = np.sign(arrivo - partenza)
        if np.abs(verso).sum() != 1:
            raise ValueError("Solo frecce orizzontali o verticali")
        base = arrivo - verso * 3.4 * spessore
        lato = verso[::-1] * 2.0 * spessore
        self.linea([tuple(partenza + verso * spessore / 2), tuple(base)], colore, spessore)
        self.poligono([tuple(arrivo), tuple(base + lato), tuple(base - lato)], colore)

    def cerchio(
        self,
        x: float,
        y: float,
        raggio: float,
        fondo: str | None,
        bordo: str | None = None,
        spessore: float = 2.0,
    ) -> None:
        riquadro = (x - raggio, y - raggio, x + raggio, y + raggio)

        def disco(misura: float) -> Callable:
            def disegna(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
                penna.ellipse(
                    (*punto(x - misura, y - misura), *punto(x + misura, y + misura)), fill=255
                )

            return disegna

        def anello(penna: ImageDraw.ImageDraw, punto: Callable) -> None:
            limiti = (*punto(x - raggio, y - raggio), *punto(x + raggio, y + raggio))
            penna.ellipse(limiti, outline=255, width=round(spessore * SOVRACAMPIONE))

        if fondo is not None:
            if bordo is not None:
                self._forma(riquadro, bordo, disco(raggio))
            self._forma(riquadro, fondo, disco(raggio - (spessore if bordo is not None else 0.0)))
        elif bordo is not None:
            self._forma(riquadro, bordo, anello)

    # Immagini e legende -------------------------------------------------------------------------

    def incolla(self, x: float, y: float, pixel: np.ndarray, bordo: str | None = BORDO) -> None:
        """Mette `pixel` `(H, W, 3)` con l'angolo in alto a sinistra in `(x, y)` e la cornice."""
        x, y = round(x), round(y)
        altezza, larghezza = pixel.shape[:2]
        if bordo is not None:
            self._penna.rectangle((x - 1, y - 1, x + larghezza, y + altezza), outline=rgb(bordo))
        self.immagine.paste(Image.fromarray(np.ascontiguousarray(pixel)), (x, y))

    def legenda(
        self,
        x: float,
        y: float,
        larghezza: float,
        scala: Scala,
        etichette: Sequence[tuple[float, str]],
        unita: str = "",
        altezza: int = 14,
        misura: int = 21,
    ) -> None:
        """Barra a classi larga `larghezza`, con le etichette ai limiti dati e l'unita' a destra."""
        passo = larghezza / len(scala.colori)
        for posto, colore in enumerate(scala.colori):
            inizio, fine = round(x + posto * passo), round(x + (posto + 1) * passo)
            self.rettangolo((inizio, y, fine, y + altezza), colore)
        self.rettangolo((x - 1, y - 1, x + larghezza + 1, y + altezza + 1), None, BORDO, 1.0)
        for valore, scritta in etichette:
            posto = float(np.interp(valore, scala.limiti, np.arange(1, len(scala.limiti) + 1)))
            centro = x + posto * passo
            self.testo(centro, y + altezza + 4 + misura, scritta, misura, TESTO_TENUE, ancora="ms")
        if unita:
            self.testo(x + larghezza + 12, y + altezza + 1, unita, misura, TESTO_TENUE)


# --------------------------------------------------------------------------- #
# GIF
# --------------------------------------------------------------------------- #


def costruisci_tavolozza(fissi: Iterable[str], campioni: Iterable[Image.Image]) -> np.ndarray:
    """`(255, 3)`: i colori fissi (mappe e tinte piene) esatti, poi le sfumature di testo e bordi
    piu' frequenti nei campioni. L'indice 255 resta per i pixel trasparenti."""
    esatti = np.array(list(dict.fromkeys(rgb(colore) for colore in fissi)), dtype=np.uint8)
    if len(esatti) > 200:
        raise ValueError(f"{len(esatti)} colori fissi: troppi per una GIF")
    noti = {int(r) << 16 | int(g) << 8 | int(b) for r, g, b in esatti}
    conteggi: dict[int, int] = {}
    for campione in campioni:
        pixel = np.asarray(campione, dtype=np.uint32)
        codici = (pixel[..., 0] << 16) | (pixel[..., 1] << 8) | pixel[..., 2]
        for codice, quanti in zip(*np.unique(codici, return_counts=True), strict=True):
            if int(codice) not in noti:
                conteggi[int(codice)] = conteggi.get(int(codice), 0) + int(quanti)
    altri = np.array(list(conteggi), dtype=np.uint32)
    colori = np.stack([altri >> 16, (altri >> 8) & 255, altri & 255], axis=-1).astype(np.uint8)
    liberi = 255 - len(esatti)
    if len(altri) > liberi:
        # Ogni sfumatura conta secondo la radice della frequenza: anche le rare devono restare.
        pesi = np.sqrt(np.array(list(conteggi.values()), dtype=float))
        ripetuti = np.repeat(colori, np.maximum(1, 4 * pesi / pesi.mean()).astype(int), axis=0)
        ridotta = Image.fromarray(ripetuti[None]).quantize(
            liberi, Image.Quantize.MEDIANCUT, kmeans=3
        )
        colori = np.array(ridotta.getpalette()[: 3 * liberi], dtype=np.uint8).reshape(-1, 3)
    tavolozza = np.concatenate([esatti, colori])
    return np.concatenate([tavolozza, np.tile(tavolozza[:1], (255 - len(tavolozza), 1))])


class ScrittoreGif:
    """Scrive una GIF animata in ciclo, un fotogramma alla volta, con una tavolozza comune."""

    TRASPARENTE = 255

    def __init__(self, percorso: Path, misura: tuple[int, int], tavolozza: np.ndarray) -> None:
        self.percorso, self.misura = Path(percorso), misura
        self.fotogrammi, self.millisecondi, self.scritti = 0, 0, 0
        self._tabella = self._piu_vicini(tavolozza)
        self._ultimo: np.ndarray | None = None
        self._sospeso: tuple[list[np.ndarray], tuple[int, int], int] | None = None
        self.percorso.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.percorso.open("wb")
        colori = np.concatenate([tavolozza, [[255, 255, 255]]]).astype(np.uint8)
        # 0xF7: tavolozza globale di 256 colori. L'estensione NETSCAPE chiede il ciclo infinito.
        self._file.write(b"GIF89a" + struct.pack("<HHBBB", *misura, 0xF7, 0, 0) + colori.tobytes())
        self._file.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    def __enter__(self) -> ScrittoreGif:
        return self

    def __exit__(self, *errore: object) -> None:
        self.chiudi()

    @staticmethod
    def _piu_vicini(tavolozza: np.ndarray) -> np.ndarray:
        """Per ogni codice `0xRRGGBB` il posto in tavolozza: esatto per i suoi colori, per gli altri
        il piu' vicino al centro della cella da 4 livelli in cui cadono."""
        livelli = np.arange(64) * 4 + 2
        griglia = np.stack(np.meshgrid(livelli, livelli, livelli, indexing="ij"), -1).reshape(-1, 3)
        vicini = np.empty(len(griglia), dtype=np.uint8)
        colori = tavolozza.astype(np.int32)
        for inizio in range(0, len(griglia), 8192):
            pezzo = griglia[inizio : inizio + 8192, None]
            vicini[inizio : inizio + 8192] = np.square(pezzo - colori[None]).sum(-1).argmin(1)
        tabella = vicini.reshape(64, 64, 64).repeat(4, 0).repeat(4, 1).repeat(4, 2).ravel()
        codici = colori[:, 0] << 16 | colori[:, 1] << 8 | colori[:, 2]
        tabella[codici[::-1]] = np.arange(len(colori), dtype=np.uint8)[::-1]
        return tabella

    def aggiungi(self, immagine: Image.Image, millisecondi: int) -> None:
        """Un fotogramma; se e' uguale al precedente ne allunga la durata."""
        if immagine.size != self.misura:
            raise ValueError(f"Fotogramma {immagine.size}, attesa {self.misura}")
        pixel = np.asarray(immagine).astype(np.uint32)
        indici = self._tabella[pixel[..., 0] << 16 | pixel[..., 1] << 8 | pixel[..., 2]]
        if self._ultimo is None:
            self._metti([indici], (0, 0), millisecondi)
        else:
            cambiati = indici != self._ultimo
            if not cambiati.any():
                assert self._sospeso is not None
                self._sospeso = (*self._sospeso[:2], self._sospeso[2] + millisecondi)
                return
            righe, colonne = np.flatnonzero(cambiati.any(1)), np.flatnonzero(cambiati.any(0))
            zona = (slice(righe[0], righe[-1] + 1), slice(colonne[0], colonne[-1] + 1))
            solo_cambiati = np.where(cambiati[zona], indici[zona], self.TRASPARENTE).astype(
                np.uint8
            )
            self._metti(
                [indici[zona], solo_cambiati], (int(colonne[0]), int(righe[0])), millisecondi
            )
        self._ultimo = indici

    def _metti(
        self, versioni: list[np.ndarray], origine: tuple[int, int], millisecondi: int
    ) -> None:
        self._scarica()
        self._sospeso = (versioni, origine, millisecondi)

    def _scarica(self) -> None:
        """Scrive il fotogramma in attesa nella versione piu' leggera, con o senza trasparenza."""
        if self._sospeso is None:
            return
        versioni, origine, millisecondi = self._sospeso
        codificate = []
        for versione in versioni:
            blocchi = GifImagePlugin.getdata(
                Image.fromarray(np.ascontiguousarray(versione)),
                origine,
                duration=millisecondi,
                transparency=self.TRASPARENTE,
                disposal=1,
            )
            codificate.append(b"".join(blocchi))
        scelta = min(codificate, key=len)
        self._file.write(scelta)
        self.scritti += len(scelta)
        self.fotogrammi += 1
        self.millisecondi += millisecondi
        self._sospeso = None

    def chiudi(self) -> None:
        if not self._file.closed:
            self._scarica()
            self._file.write(b"\x3b")
            self._file.close()


__all__ = [
    "BLU",
    "COLORI_DELLE_MAPPE",
    "CORALLO",
    "COSTA",
    "COSTA_TENUE",
    "GRIGIA",
    "MARE",
    "SEGNATA",
    "TERMICA",
    "TERRENO",
    "TERRENO_TENUE",
    "TURCHESE",
    "VIOLA",
    "Mappa",
    "Rampa",
    "Riquadro",
    "Scala",
    "ScrittoreGif",
    "Tela",
    "carattere",
    "contorno",
    "costruisci_tavolozza",
    "mescola",
    "punti",
    "rgb",
    "ridimensiona",
    "terre_emerse",
    "tratteggio",
]
