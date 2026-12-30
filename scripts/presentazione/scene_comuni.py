"""Parti comuni alle due GIF grandi del README: dati, scale, pagina, linea del tempo, comando.

Una scena e' un generatore che rende coppie (tela, millisecondi); `esegui` le mette in fila in una
GIF, oppure ne scrive l'ultimo fotogramma in PNG per guardarlo.
"""

# Il segno meno tipografico nelle scritte.
# ruff: noqa: RUF001
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from grafica import (
    ACCENTO,
    BORDO,
    GELO,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    LARICE,
    PANNELLO,
    PANNELLO_SCURO,
    PRUGNA,
    SFONDO,
    TESTO,
    TESTO_TENUE,
)
from tela import (
    BLU,
    COLORI_DELLE_MAPPE,
    GRIGIA,
    TERMICA,
    VIOLA,
    Mappa,
    Riquadro,
    Scala,
    ScrittoreGif,
    Tela,
    costruisci_tavolozza,
    mescola,
    terre_emerse,
)

IMMAGINI = Path(__file__).resolve().parents[2] / "image" / "README"
LARGHEZZA, ALTEZZA, MARGINE = 1920, 1200, 48
INGRESSI, SCADENZE = 21, 20
# Rapporto fra larghezza e altezza della regione (100 x 65 gradi) alle sue latitudini medie.
FORMA_REGIONE = 1.10
TINTE = {"regionale": LAGO, "stazioni": LARICE, "inca": GELO, "globale": PRUGNA}

SCALA_T = TERMICA.passo(-30, 30)
SCALA_NUVOLE = GRIGIA.passo(0.1, 0.9)
SCALA_QUOTE = BLU.passo(0.1, 0.9)
SCALA_VENTO = VIOLA(2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20)

COLORI_COMUNI = (
    *COLORI_DELLE_MAPPE,
    SFONDO,
    PANNELLO,
    PANNELLO_SCURO,
    BORDO,
    GRIGIO_MEDIO,
    GRIGIO_CHIARO,
    TESTO,
    TESTO_TENUE,
    ACCENTO,
    *TINTE.values(),
    *(mescola(tinta, SFONDO, 0.35) for tinta in TINTE.values()),
)
GIORNI = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MESI = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

Fotogramma = tuple[Tela, int]
Scena = Callable[["Dati"], Iterator[Fotogramma]]


class Dati:
    """Il `.npz` di `previsione_vera.py`, letto un campo alla volta, e le coste."""

    def __init__(self, percorso: Path) -> None:
        self.archivio = np.load(percorso, allow_pickle=False)
        self.terra = self["statico_lsm"]
        self.globo = terre_emerse(percorso.parent / "ne_110m_land.geojson").astype(np.float32)
        self.tempi = [
            tempo.astype("datetime64[s]").astype(datetime).replace(tzinfo=UTC)
            for tempo in self.archivio["tempi"]
        ]

    def __getitem__(self, nome: str) -> np.ndarray:
        valori = self.archivio[nome]
        return valori.astype(np.float32) if valori.dtype == np.float16 else valori

    def quando(self, posto: int, anno: bool = False) -> str:
        tempo = self.tempi[posto]
        giorno = f"{GIORNI[tempo.weekday()]} {tempo.day} {MESI[tempo.month - 1]}"
        return f"{giorno}{f' {tempo.year}' if anno else ''}, {tempo.hour:02d} UTC"


def ore(posto: int) -> str:
    """Distanza dell'istante `posto` dall'ultimo osservato: -120 h, ..., now, ..., +120 h."""
    distanza = 6 * (posto - (INGRESSI - 1))
    return f"−{-distanza} h" if distanza < 0 else f"+{distanza} h" if distanza else "now"


def numero(valore: float, cifre: int = 0) -> str:
    """Un numero col segno meno tipografico."""
    return f"{valore:,.{cifre}f}".replace("-", "−")


# --------------------------------------------------------------------------- #
# Pezzi di pagina
# --------------------------------------------------------------------------- #


def pagina(posto: int, quante: int, titolo: str, sotto: str) -> Tela:
    """Fondo, titolo, sottotitolo e posizione nella sequenza."""
    tela = Tela(LARGHEZZA, ALTEZZA)
    tela.testo(MARGINE, 76, titolo, 46, TESTO, "semibold")
    if tela.testo(MARGINE, 120, sotto, 27, TESTO_TENUE) > LARGHEZZA - MARGINE:
        raise ValueError(f"Sottotitolo troppo lungo: {sotto}")
    for tacca in range(quante):
        x = LARGHEZZA - MARGINE - (quante - tacca) * 34 + 6
        tela.rettangolo((x, 52, x + 28, 58), TESTO if tacca <= posto else GRIGIO_CHIARO, raggio=3)
    return tela


def istante(tela: Tela, destra: float, y: float, dati: Dati, posto: int) -> None:
    """Data tenue e distanza da adesso, allineate a destra."""
    tela.testo(destra, y, ore(posto), 26, TESTO, "semibold", "rs")
    tela.testo(destra - 98, y, dati.quando(posto), 21, TESTO_TENUE, ancora="rs")


def binario(
    tela: Tela,
    x: float,
    y: float,
    larghezza: float,
    corrente: int,
    *,
    quanti: int = INGRESSI,
    tinta: str = LAGO,
    vuoti: Sequence[int] = (),
    etichette: Sequence[tuple[int, str]] = ((0, "−120 h"), (INGRESSI - 1, "now")),
    futuro: tuple[int, str] | None = None,
) -> None:
    """Gli istanti come punti su una linea, con in grande il `corrente`; `vuoti` sono quelli senza
    dato, `futuro` il posto da cui cambia tinta e la tinta."""
    passo = larghezza / (quanti - 1)
    tela.linea([(x, y), (x + larghezza, y)], GRIGIO_CHIARO, 2)
    for posto in range(quanti):
        centro = x + posto * passo
        colore = futuro[1] if futuro and posto >= futuro[0] else tinta
        if posto == corrente:
            tela.cerchio(centro, y, 10, SFONDO if posto in vuoti else colore, colore, 3)
        elif posto in vuoti:
            tela.cerchio(centro, y, 6, SFONDO, GRIGIO_MEDIO, 2)
        else:
            tela.cerchio(centro, y, 5, mescola(colore, SFONDO, 0.35))
    for posto, scritta in etichette:
        tela.testo(x + posto * passo, y + 34, scritta, 21, TESTO_TENUE, ancora="ms")


def tavola(
    tela: Tela,
    x: float,
    y: float,
    larghezza: float,
    colonne: int,
    riquadri: Sequence[tuple[str, np.ndarray]],
    *,
    passo_righe: float,
    misura: int = 21,
) -> None:
    """Mappe piccole in griglia, ognuna col suo nome sopra; `riquadri` sono (nome, pixel)."""
    passo = (larghezza - riquadri[0][1].shape[1]) / (colonne - 1)
    for posto, (nome, pixel) in enumerate(riquadri):
        riga, colonna = divmod(posto, colonne)
        sinistra, alto = round(x + colonna * passo), round(y + riga * passo_righe)
        tela.testo(sinistra, alto - 8, nome, misura, TESTO)
        tela.incolla(sinistra, alto, pixel)


def legenda_gradi(tela: Tela, x: float, y: float, larghezza: float = 420) -> None:
    tela.legenda(x, y, larghezza, SCALA_T, [(v, numero(v)) for v in (-24, -12, 0, 12, 24)], "°C")


def vista_regionale(ovest: float, est: float, sud: float, nord: float) -> Riquadro:
    """Un riquadro in gradi, in celle della griglia regionale: i nodi (da 75 N e 40 O, ogni 0,25)
    stanno al centro cella."""
    colonne = ((lon + 40) / 0.25 + 0.5 for lon in (ovest, est))
    righe = ((75 - lat) / 0.25 + 0.5 for lat in (nord, sud))
    (sinistra, destra), (alto, basso) = colonne, righe
    return sinistra, alto, destra, basso


def dipingi_globo(mappa: Mappa, valori: np.ndarray, scala: Scala) -> np.ndarray:
    """Un campo a 2 gradi sulla mappa del globo: i nodi, da 90 N e 180 O, stanno al centro cella."""
    chiuso = np.concatenate([valori, valori[:, :1]], axis=1)
    return mappa.campo(chiuso, scala, vista=(0.5, 0.5, 180.5, 90.5))


def riquadro_della_regione(
    tela: Tela, x: float, y: float, globo: Mappa, spessore: float = 3
) -> None:
    """La regione (75-10 N, 40 O-60 E) sulla mappa del globo con l'angolo in `(x, y)`."""
    da_ovest, da_nord = globo.larghezza / 360, globo.altezza / 180
    lati = (x + 140 * da_ovest, y + 15 * da_nord, x + 240 * da_ovest, y + 80 * da_nord)
    tela.rettangolo(lati, None, ACCENTO, spessore)


def attese(quanti: int, passo: int, ultima: int) -> list[int]:
    """Millisecondi di ogni fotogramma di una sequenza che si ferma sull'ultimo."""
    return [passo] * (quanti - 1) + [ultima]


# --------------------------------------------------------------------------- #
# Comando
# --------------------------------------------------------------------------- #


def esegui(descrizione: str, scene: Sequence[Scena], colori: Iterable[str], nome: str) -> None:
    """Comando dei due script: scrive la GIF `nome` in image/README, o i provini delle scene."""
    argomenti = argparse.ArgumentParser(description=descrizione)
    argomenti.add_argument("--dati", type=Path, required=True, help="npz di previsione_vera.py")
    argomenti.add_argument("--uscita", type=Path, default=IMMAGINI / nome)
    argomenti.add_argument(
        "--provini", type=Path, help="cartella: solo l'ultimo fotogramma di ogni scena"
    )
    argomenti.add_argument("--scene", type=int, nargs="+", help="solo queste scene, contate da 0")
    scelte = argomenti.parse_args()
    dati = Dati(scelte.dati)
    numeri = scelte.scene or range(len(scene))

    ultimi = {}
    for posto in numeri:
        *_, (tela, _) = scene[posto](dati)
        ultimi[posto] = tela.immagine
    if scelte.provini:
        scelte.provini.mkdir(parents=True, exist_ok=True)
        for posto, immagine in ultimi.items():
            immagine.save(scelte.provini / f"{Path(nome).stem}_{posto}.png")
        return
    tavolozza = costruisci_tavolozza(colori, ultimi.values())
    ultimi.clear()
    with ScrittoreGif(scelte.uscita, (LARGHEZZA, ALTEZZA), tavolozza) as gif:
        for posto in numeri:
            prima = gif.scritti
            for tela, millisecondi in scene[posto](dati):
                gif.aggiungi(tela.immagine, millisecondi)
            print(f"{scene[posto].__name__}: {(gif.scritti - prima) / 1e6:.2f} MB", flush=True)
    secondi, peso = gif.millisecondi / 1000, scelte.uscita.stat().st_size / 1e6
    print(f"{scelte.uscita}: {gif.fotogrammi} fotogrammi, {secondi:.0f} s, {peso:.1f} MB")


__all__ = [
    "ALTEZZA",
    "COLORI_COMUNI",
    "FORMA_REGIONE",
    "INGRESSI",
    "LARGHEZZA",
    "MARGINE",
    "SCADENZE",
    "SCALA_NUVOLE",
    "SCALA_QUOTE",
    "SCALA_T",
    "SCALA_VENTO",
    "TINTE",
    "Dati",
    "Fotogramma",
    "attese",
    "binario",
    "dipingi_globo",
    "esegui",
    "istante",
    "legenda_gradi",
    "numero",
    "ore",
    "pagina",
    "riquadro_della_regione",
    "tavola",
    "vista_regionale",
]
