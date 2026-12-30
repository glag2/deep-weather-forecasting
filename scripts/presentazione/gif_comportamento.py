"""GIF "How it behaves" del README: che cosa fa la rete con i dati, su una previsione vera.

Mostra come nasce la previsione, che cosa esce insieme, quanto si dice sicura, dove guarda ogni
token, quanto si sposta la previsione senza una fonte e quanto indietro legge. Ogni mappa e ogni
curva viene dal file di `previsione_vera.py`; e' un caso, non un punteggio. Testi in inglese.

Uso:
    python scripts/presentazione/gif_comportamento.py --dati datasets/presentazione/previsione_vera.npz
"""

# I testi delle figure restano interi e usano i segni tipografici di per, meno e intervallo.
# ruff: noqa: E501, RUF001
from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))

from grafica import (  # noqa: E402
    ACCENTO,
    BORDO,
    GELO,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    PANNELLO,
    PINO,
    PRUGNA,
    SFONDO,
    TESTO,
    TESTO_TENUE,
)
from scene_comuni import (  # noqa: E402
    COLORI_COMUNI,
    INGRESSI,
    LARGHEZZA,
    MARGINE,
    SCADENZE,
    SCALA_NUVOLE,
    SCALA_QUOTE,
    SCALA_T,
    SCALA_VENTO,
    TINTE,
    Dati,
    Fotogramma,
    attese,
    binario,
    esegui,
    istante,
    legenda_gradi,
    numero,
    pagina,
    riquadro_della_regione,
)
from tela import (  # noqa: E402
    CORALLO,
    COSTA_TENUE,
    SEGNATA,
    Mappa,
    Scala,
    Tela,
    mescola,
    ridimensiona,
    tratteggio,
)

SCENE = 6
AL_GIORNO = 4
# Mezza ampiezza dell'intervallo al 90% di una gaussiana, in deviazioni standard.
NOVANTA = 1.645
LUOGO = ("Warsaw", 52.23, 21.01)
# Latitudine, longitudine e lato del nome sulla mappa.
CITTA = {
    "London": (51.51, -0.13, "sinistra"),
    "Berlin": (52.52, 13.41, "sopra"),
    "Paris": (48.86, 2.35, "destra"),
    "Warsaw": (52.23, 21.01, "destra"),
    "Madrid": (40.42, -3.70, "sinistra"),
    "Rome": (41.90, 12.50, "destra"),
}
LATI = {"sinistra": (-13, 7, "rs"), "destra": (13, 7, "ls"), "sopra": (0, -14, "ms")}
BANDA, FUTURO = mescola(ACCENTO, SFONDO, 0.82), mescola(LAGO, SFONDO, 0.5)
GIORNI_AVANTI = tuple((INGRESSI - 1 + AL_GIORNO * g, f"+{24 * g} h") for g in range(1, 6))
SCADENZE_LUNGHE = tuple((AL_GIORNO * g - 1, f"+{24 * g} h") for g in range(1, 6))


def scena(posto: int, dati: Dati, titolo: str, sotto: str) -> Tela:
    """Pagina con in fondo che cosa si sta guardando."""
    tela = pagina(posto, SCENE, titolo, sotto)
    epoca, previste = int(dati["epoca"]), int(dati["epoche_previste"])
    ora = dati.quando(INGRESSI - 1, anno=True)
    nota = f"One real forecast, inputs up to {ora}. Weights after {epoca} of the {previste} planned epochs."
    tela.testo(LARGHEZZA - MARGINE, 1180, nota, 21, TESTO_TENUE, ancora="rs")
    return tela


def cella(dati: Dati, lat: float, lon: float) -> tuple[int, int]:
    """Riga e colonna del nodo regionale piu' vicino."""
    return int(np.abs(dati["latitudini"] - lat).argmin()), int(
        np.abs(dati["longitudini"] - lon).argmin()
    )


class Grafico:
    """Un riquadro con un asse orizzontale a istanti e uno verticale a valori."""

    def __init__(
        self,
        tela: Tela,
        riquadro: tuple[float, float, float, float],
        istanti: int,
        limiti: tuple[float, float],
        tacche: Sequence[float],
        *,
        unita: str = "",
        misura: int = 21,
    ) -> None:
        self.x0, self.alto, self.x1, self.basso = riquadro
        self.istanti, self.limiti = istanti, limiti
        for valore in tacche:
            y = self.y(valore)
            tela.linea([(self.x0, y), (self.x1, y)], BORDO, 1.5)
            scritta = f"{numero(valore)}{unita if valore == max(tacche) else ''}"
            tela.testo(self.x0 - 12, y + 7, scritta, misura, TESTO_TENUE, ancora="rs")

    def x(self, posto: float) -> float:
        return self.x0 + posto * (self.x1 - self.x0) / (self.istanti - 1)

    def y(self, valore: float) -> float:
        minimo, massimo = self.limiti
        return self.basso - (float(valore) - minimo) / (massimo - minimo) * (self.basso - self.alto)

    def punti(self, valori: np.ndarray, primo: int = 0) -> list[tuple[float, float]]:
        return [(self.x(primo + k), self.y(valore)) for k, valore in enumerate(valori)]

    def banda(
        self, tela: Tela, sotto: np.ndarray, sopra: np.ndarray, colore: str, primo: int = 0
    ) -> None:
        tela.poligono([*self.punti(sopra, primo), *reversed(self.punti(sotto, primo))], colore)

    def cursore(self, tela: Tela, posto: float) -> None:
        tela.linea([(self.x(posto), self.alto), (self.x(posto), self.basso)], TESTO, 2)


def limiti_tondi(
    minimo: float, massimo: float, passo: float
) -> tuple[tuple[float, float], list[float]]:
    """Limiti dell'asse e tacche a multipli di `passo`."""
    basso, alto = np.floor(minimo / passo) * passo, np.ceil(massimo / passo) * passo
    return (float(basso), float(alto)), np.arange(basso, alto + passo / 2, passo).tolist()


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #


def scena_ancora(dati: Dati) -> Iterator[Fotogramma]:
    """La temperatura prevista come ultimo giorno osservato piu' uno scarto, in mappa e in un punto."""
    base = scena(
        0,
        dati,
        "How it behaves: the last day seen, plus a learned change",
        "For temperature, cloud and wind the network predicts how much each hour will differ from the same hour of "
        "the last day.",
    )
    storia, previsto = dati["storia_t2m"], dati["previsto_t2m"]
    vero, dev = dati["vero_t2m"], dati["previsto_t2m_dev"]
    ancora = storia[[INGRESSI - AL_GIORNO + k % AL_GIORNO for k in range(SCADENZE)]]
    mappa = Mappa(dati.terra, 420, 382)
    scala_scarto = SEGNATA(-12, -8, -5, -3, -1, 1, 3, 5, 8, 12)
    colonne, alto = (48, 508, 968, 1452), 226
    titoli = (
        ("same hour, last day seen", "copied from the input"),
        ("change", "what the network gives"),
        ("forecast", "the sum of the two"),
        ("what happened", "ERA5, not seen by the network"),
    )
    for x, (titolo, sotto) in zip(colonne, titoli, strict=True):
        base.testo(x, 184, titolo, 26, TESTO, "semibold")
        base.testo(x, 213, sotto, 22, TESTO_TENUE)
    for x, segno in ((488, "+"), (948, "=")):
        base.testo(x, alto + 206, segno, 44, TESTO, "semibold", "ms")
    legenda_gradi(base, colonne[0], 624, 360)
    base.legenda(
        colonne[1], 624, 360, scala_scarto, [(v, numero(v)) for v in (-8, -3, 0, 3, 8)], "°C"
    )

    nome, lat, lon = LUOGO
    riga, colonna = cella(dati, lat, lon)
    passato, qui, copia = (
        storia[:, riga, colonna],
        previsto[:, riga, colonna],
        ancora[:, riga, colonna],
    )
    dopo, mezza = vero[:, riga, colonna], NOVANTA * dev[:, riga, colonna]
    base.testo(MARGINE, 726, f"{nome}, temperature 2 m", 26, TESTO, "semibold")
    tutti = np.concatenate([passato, qui - mezza, qui + mezza, dopo])
    limiti, tacche = limiti_tondi(tutti.min(), tutti.max(), 5)
    grafico = Grafico(
        base, (120, 752, 1840, 1092), INGRESSI + SCADENZE, limiti, tacche, unita=" °C"
    )
    grafico.banda(base, qui - mezza, qui + mezza, BANDA, INGRESSI)
    adesso = grafico.x(INGRESSI - 1)
    base.linea([(adesso, 744), (adesso, 1092)], GRIGIO_MEDIO, 2)
    base.testo(adesso, 1124, "now", 21, TESTO, "semibold", "ms")
    for posto, scritta in ((0, "−120 h"), *GIORNI_AVANTI):
        base.testo(grafico.x(posto), 1124, scritta, 21, TESTO_TENUE, ancora="ms")
    base.linea(grafico.punti(passato), LAGO, 3)
    base.linea(grafico.punti(copia, INGRESSI), TESTO_TENUE, 2.5, tratto=7)
    base.linea(grafico.punti(qui, INGRESSI), ACCENTO, 4)
    for x, y in grafico.punti(dopo, INGRESSI):
        base.cerchio(x, y, 6, TESTO, SFONDO, 1.5)
    for x, y in grafico.punti(passato[-AL_GIORNO:], INGRESSI - AL_GIORNO):
        base.cerchio(x, y, 8, SFONDO, LAGO, 3)
    x = 430.0
    for scritta, colore, segno in (
        ("analyses so far", LAGO, "linea"),
        ("the last day, repeated", TESTO_TENUE, "tratti"),
        ("forecast, with 90% range", ACCENTO, "banda"),
        ("what happened", TESTO, "punto"),
    ):
        if segno == "banda":
            base.rettangolo((x, 709, x + 40, 729), BANDA)
        if segno == "punto":
            base.cerchio(x + 28, 719, 7, colore)
        else:
            base.linea(
                [(x, 719), (x + 40, 719)], colore, 3.5, tratto=7 if segno == "tratti" else None
            )
        x = base.testo(x + 50, 726, scritta, 23, TESTO) + 40
    base.freccia((x + 8, 732), (x + 8, 706), PINO, 4)
    posto_del_cambio = x + 26

    for scadenza, attesa in enumerate(attese(SCADENZE, 420, 2600)):
        tela = base.copia()
        istante(tela, LARGHEZZA - MARGINE, 656, dati, INGRESSI + scadenza)
        scarto = previsto[scadenza] - ancora[scadenza]
        campi = (
            (ancora[scadenza], SCALA_T),
            (scarto, scala_scarto),
            (previsto[scadenza], SCALA_T),
            (vero[scadenza], SCALA_T),
        )
        for x, (campo, scala) in zip(colonne, campi, strict=True):
            tela.incolla(x, alto, mappa.campo(campo, scala))
        x = grafico.x(INGRESSI + scadenza)
        da, a = grafico.y(copia[scadenza]), grafico.y(qui[scadenza])
        if abs(a - da) > 18:
            tela.freccia((x, da), (x, a - 7 * np.sign(a - da)), PINO, 4)
        cambio = float(qui[scadenza] - copia[scadenza])
        scritta = f"change {'+' if cambio > 0 else ''}{numero(cambio, 1)} °C"
        tela.testo(posto_del_cambio, 726, scritta, 23, TESTO)
        tela.cerchio(x, grafico.y(dopo[scadenza]), 6, TESTO, SFONDO, 1.5)
        tela.cerchio(x, da, 6, SFONDO, TESTO_TENUE, 2.5)
        tela.cerchio(x, a, 8, ACCENTO, SFONDO, 2)
        yield tela, attesa


def scena_insieme(dati: Dati) -> Iterator[Fotogramma]:
    """Pioggia, nuvole, vento e 1 km dello stesso passaggio, sopra la previsione e sotto l'accaduto."""
    base = scena(
        1,
        dati,
        "The same pass gives rain, cloud, wind and the 1 km Alps",
        "Above, the forecast. Below, what then happened. Far ahead the maps get smoother: the network hedges what it "
        "cannot know.",
    )
    mappa = Mappa(dati.terra, 420, 382)
    accaduta = Scala((0.5,), (SCALA_QUOTE.colori[0], SCALA_QUOTE.colori[7]))
    soglia = float(dati["soglia_pioggia_mm"])
    vento = np.hypot(dati["previsto_u10"], dati["previsto_v10"])
    vento_vero = np.hypot(dati["vero_u10"], dati["vero_v10"])
    colonne = (
        (
            f"chance of > {soglia:g} mm in 6 h",
            f"> {soglia:g} mm fell, ERA5",
            dati["previsto_prob_pioggia"],
            SCALA_QUOTE,
        ),
        ("cloud cover", "cloud cover, ERA5", dati["previsto_tcc"], SCALA_NUVOLE),
        ("wind speed 10 m", "wind speed 10 m, ERA5", vento, SCALA_VENTO),
        (
            "temperature 2 m, 1 km",
            "temperature 2 m, INCA",
            dati["previsto_inca_t2m"][:, ::-1],
            SCALA_T,
        ),
    )
    veri = (
        ((dati["vero_tp"] > soglia).astype(np.float32), accaduta),
        (dati["vero_tcc"], SCALA_NUVOLE),
        (vento_vero, SCALA_VENTO),
        (dati["inca_vero_t2m"][:, ::-1], SCALA_T),
    )
    ascisse = [MARGINE + 468 * k for k in range(4)]
    for x, (sopra, sotto, _, _) in zip(ascisse, colonne, strict=True):
        base.testo(x, 186, sopra, 25, TESTO, "semibold")
        base.testo(x, 618, sotto, 25, TESTO, "semibold")
    quote = [(v, f"{100 * v:.0f}") for v in (0.1, 0.5, 0.9)]
    base.legenda(ascisse[0], 1030, 340, SCALA_QUOTE, quote, "%")
    base.legenda(ascisse[1], 1030, 340, SCALA_NUVOLE, quote, "%")
    base.legenda(
        ascisse[2], 1030, 340, SCALA_VENTO, [(v, numero(v)) for v in (5, 10, 15, 20)], "m/s"
    )
    legenda_gradi(base, ascisse[3], 1030, 340)

    def dipinto(campo: np.ndarray, scala: Scala) -> np.ndarray:
        if campo.shape == dati.terra.shape:
            return mappa.campo(campo, scala)
        return scala.dipingi(ridimensiona(campo, 420, 356))

    for scadenza, attesa in enumerate(attese(SCADENZE, 420, 2400)):
        tela = base.copia()
        for x, (_, _, campo, scala), (vero, scala_vera) in zip(ascisse, colonne, veri, strict=True):
            tela.incolla(x, 200, dipinto(campo[scadenza], scala))
            tela.incolla(x, 632, dipinto(vero[scadenza], scala_vera))
        binario(
            tela,
            78,
            1108,
            1440,
            scadenza,
            quanti=SCADENZE,
            tinta=ACCENTO,
            etichette=SCADENZE_LUNGHE,
        )
        istante(tela, LARGHEZZA - MARGINE, 1116, dati, INGRESSI + scadenza)
        yield tela, attesa


def scena_incertezza(dati: Dati) -> Iterator[Fotogramma]:
    """La larghezza dell'intervallo al 90% in mappa e i pennacchi di sei citta'."""
    base = scena(
        2,
        dati,
        "It also says how sure it is",
        "Each value comes with its own spread. The 90% range should hold the truth nine times out of ten.",
    )
    previsto, dev, vero = dati["previsto_t2m"], dati["previsto_t2m_dev"], dati["vero_t2m"]
    grande = Mappa(dati.terra, 760, 691)
    scala = CORALLO(1, 1.5, 2, 3, 4, 5, 7, 10)
    base.testo(MARGINE, 186, "90% range of the temperature, ±", 25, TESTO, "semibold")
    base.legenda(MARGINE, 912, 480, scala, [(v, numero(v)) for v in (1, 2, 4, 7, 10)], "°C")
    grafici = []
    for posto, (nome, (lat, lon, lato)) in enumerate(CITTA.items()):
        riga, colonna = cella(dati, lat, lon)
        qui, vera = previsto[:, riga, colonna], vero[:, riga, colonna]
        mezza = NOVANTA * dev[:, riga, colonna]
        x, y = 924 + posto % 2 * 514, 178 + posto // 2 * 322
        base.testo(x, y + 8, nome, 25, TESTO, "semibold")
        tutti = np.concatenate([qui - mezza, qui + mezza, vera])
        limiti, tacche = limiti_tondi(tutti.min(), tutti.max(), 5)
        riquadro = (x, y + 28, x + 404, y + 258)
        grafico = Grafico(base, riquadro, SCADENZE, limiti, tacche[:: 1 + (len(tacche) > 5)])
        grafico.banda(base, qui - mezza, qui + mezza, BANDA)
        base.linea(grafico.punti(qui), ACCENTO, 4)
        for px, py in grafico.punti(vera):
            base.cerchio(px, py, 6, TESTO, SFONDO, 1.5)
        for quando, scritta in SCADENZE_LUNGHE:
            base.testo(grafico.x(quando), y + 286, scritta, 19, TESTO_TENUE, ancora="ms")
        grafici.append(
            (grafico, *(float(v) for v in grande.posto(riga, colonna)), nome, LATI[lato])
        )
    base.rettangolo((924, 1131, 964, 1151), BANDA)
    base.linea([(924, 1141), (964, 1141)], ACCENTO, 3.5)
    x = base.testo(974, 1148, "forecast and its 90% range, °C", 22, TESTO) + 40
    base.cerchio(x, 1141, 7, TESTO)
    base.testo(x + 16, 1148, "what happened", 22, TESTO)
    for scadenza, attesa in enumerate(attese(SCADENZE, 420, 2600)):
        tela = base.copia()
        tela.incolla(MARGINE, 200, grande.campo(NOVANTA * dev[scadenza], scala))
        for grafico, px, py, nome, (accanto, sopra, ancora) in grafici:
            grafico.cursore(tela, scadenza)
            tela.cerchio(MARGINE + px, 200 + py, 7, TESTO, SFONDO, 2)
            tela.testo(
                MARGINE + px + accanto, 200 + py + sopra, nome, 22, TESTO, "semibold", ancora
            )
        binario(
            tela, 78, 1010, 700, scadenza, quanti=SCADENZE, tinta=ACCENTO, etichette=SCADENZE_LUNGHE
        )
        istante(tela, MARGINE + 760, 186, dati, INGRESSI + scadenza)
        yield tela, attesa


def scena_attenzione(dati: Dati) -> Iterator[Fotogramma]:
    """Per una citta' alla volta, i pesi dell'attenzione vicina e lontana nei quattro blocchi."""
    luoghi = [str(nome) for nome in dati["luoghi"]]
    riassunto, vicini, _, globali = (int(quante) for quante in dati["chiavi_per_sorgente"])
    scala = CORALLO(0.5, 1, 2, 4, 8, 16, 32, 64)
    regione = Mappa(dati.terra, 432, 393, costa=COSTA_TENUE)
    globo = Mappa(dati.globo, 432, 216, costa=COSTA_TENUE)
    ascisse = [MARGINE + 464 * blocco for blocco in range(4)]
    citta = ("Vienna", "London", "Berlin", "Rome", "Madrid")
    for turno, nome in enumerate(citta):
        luogo = luoghi.index(nome)
        tela = scena(
            3,
            dati,
            f"Where one token looks: {nome}",
            "In each block a token looks two ways in parallel: at its 8 × 8 window (near) and at every grid (far). "
            "Darker: more weight.",
        )
        riga, colonna = (int(posto) for posto in dati["luoghi_token"][luogo])
        for blocco, x in enumerate(ascisse):
            vicina = dati[f"locale_{blocco}"][luogo].mean(0) * 64
            lontana = dati[f"globale_{blocco}"][luogo].mean(0)
            r0, c0 = (int(posto) for posto in dati[f"locale_origine_{blocco}"][luogo])
            tela.testo(x, 180, f"Block {blocco + 1}", 27, TESTO, "semibold")
            tela.testo(x, 212, "near, its window", 22, TESTO_TENUE)
            finestra = Mappa(dati.terra, 144, 200, vista=(4 * c0, 4 * r0, 4 * c0 + 32, 4 * r0 + 32))
            tela.incolla(x, 222, finestra.campo(vicina, scala, celle=True, vista=(0, 0, 8, 8)))
            tela.cerchio(
                x + (colonna - c0 + 0.5) * 18, 222 + (riga - r0 + 0.5) * 25, 7, TESTO, PANNELLO, 2
            )
            quote = (
                ("region", lontana[: riassunto + vicini].sum(), LAGO),
                ("INCA", lontana[riassunto + vicini : -globali].sum(), GELO),
                ("globe", lontana[-globali:].sum(), PRUGNA),
            )
            tela.testo(x + 184, 212, "far, by source", 22, TESTO_TENUE)
            for posto, (fonte, quota, colore) in enumerate(quote):
                y = 254 + posto * 64
                tela.testo(x + 184, y, fonte, 23, TESTO)
                tela.testo(x + 432, y, f"{100 * quota:.0f}%", 23, TESTO, "semibold", "rs")
                tela.rettangolo((x + 184, y + 10, x + 432, y + 24), GRIGIO_CHIARO, raggio=4)
                tela.rettangolo(
                    (x + 184, y + 10, x + 184 + max(8, 248 * quota), y + 24), colore, raggio=4
                )
            # Il riassunto regionale ha una chiave ogni 4 x 4 token, il globo una per token.
            campo = lontana[:riassunto].reshape(17, 26) * lontana.size
            tela.testo(x, 452, "far, over the region", 22, TESTO_TENUE)
            tela.incolla(
                x, 462, regione.campo(campo, scala, celle=True, vista=(0, 0, 401 / 16, 261 / 16))
            )
            largo, lungo = 432 / 401 * 4, 393 / 261 * 4
            lati = (x + c0 * largo, 462 + r0 * lungo, x + (c0 + 8) * largo, 462 + (r0 + 8) * lungo)
            tela.rettangolo(lati, None, TESTO, 2)
            tela.cerchio(
                x + (colonna + 0.5) * largo, 462 + (riga + 0.5) * lungo, 5, TESTO, PANNELLO, 1.5
            )
            campo = lontana[-globali:].reshape(23, 45) * lontana.size
            chiuso = np.concatenate([campo, campo[:, :1]], axis=1)
            tela.testo(x, 884, "far, over the globe", 22, TESTO_TENUE)
            tela.incolla(
                x, 894, globo.campo(chiuso, scala, celle=True, vista=(0.125, 0.125, 45.125, 22.625))
            )
            riquadro_della_regione(tela, x, 894, globo, 2)
        tela.legenda(
            MARGINE,
            1130,
            380,
            scala,
            [(v, f"{v:g}") for v in (1, 4, 16, 64)],
            "× the average weight",
        )
        yield tela, 2200 if turno < len(citta) - 1 else 2600


def scena_senza(dati: Dati) -> Iterator[Fotogramma]:
    """Quanto si sposta la previsione togliendo una fonte alla volta."""
    base = scena(
        4,
        dati,
        "The same forecast without one source",
        "How far it moves, not how much worse it gets. Stations, INCA and Meteosat were at times missing in training, "
        "the others never.",
    )
    prove = (
        ("globale", "Globe", "set to its average", TINTE["globale"]),
        ("imerg", "IMERG rain", "as if unpublished", LAGO),
        ("storia", "Older analyses", "last day repeated", LAGO),
        ("inca", "INCA 1 km", "as if missing", TINTE["inca"]),
        ("neve", "Snow cover", "as if never clear", LAGO),
        ("meteosat", "Meteosat cloud", "as if missing", LAGO),
        ("stazioni", "Stations", "as if missing", TINTE["stazioni"]),
    )
    area = np.cos(np.radians(dati["latitudini"]))[:, None] * np.ones_like(dati.terra)
    area /= area.sum()
    mappa = Mappa(dati.terra, 248, 225, costa=COSTA_TENUE)
    scala_t = CORALLO(0.1, 0.25, 0.5, 1, 2, 3, 5, 8)
    scala_p = Scala((1, 2, 4, 7, 10, 15, 20, 30, 45), SCALA_QUOTE.colori)
    passo = (LARGHEZZA - 2 * MARGINE - 248) / 6
    colonne = []
    for posto, (chiave, nome, come, colore) in enumerate(prove):
        x = round(MARGINE + posto * passo)
        gradi = np.abs(dati[f"senza_{chiave}_t2m"])
        probabilita = 100 * np.abs(dati[f"senza_{chiave}_prob_pioggia"])
        medie = (gradi * area).sum((1, 2)), (probabilita * area).sum((1, 2))
        base.rettangolo((x, 168, x + 12, 188), colore)
        base.testo(x + 22, 187, nome, 25, TESTO, "semibold")
        base.testo(x, 217, come, 22, TESTO_TENUE)
        grafico = Grafico(
            base, (x + 34, 880, x + 248, 1040), SCADENZE, (0.0, 2.25), (0, 1, 2), misura=20
        )
        base.linea(grafico.punti(medie[0]), colore, 4)
        base.testo(grafico.x(0), 1068, "+6 h", 19, TESTO_TENUE, ancora="ls")
        base.testo(grafico.x(SCADENZE - 1), 1068, "+120 h", 19, TESTO_TENUE, ancora="rs")
        colonne.append((x, gradi, probabilita, medie, grafico, colore))
    base.testo(
        MARGINE, 852, "mean change over the region, by lead time: temperature, °C", 22, TESTO_TENUE
    )
    base.legenda(MARGINE, 1104, 380, scala_t, [(v, f"{v:g}") for v in (0.1, 0.5, 2, 8)], "°C")
    base.legenda(
        560, 1104, 380, scala_p, [(v, str(v)) for v in (1, 4, 10, 20, 45)], "points, rain chance"
    )
    for scadenza, attesa in enumerate(attese(SCADENZE, 420, 3200)):
        tela = base.copia()
        istante(tela, LARGHEZZA - MARGINE, 1120, dati, INGRESSI + scadenza)
        for x, gradi, probabilita, (medi, punti_medi), grafico, colore in colonne:
            tela.incolla(x, 230, mappa.campo(gradi[scadenza], scala_t))
            fine = tela.testo(x, 492, f"{medi[scadenza]:.2f}", 30, TESTO, "semibold")
            tela.testo(fine + 8, 492, "°C, temperature", 21, TESTO_TENUE)
            tela.incolla(x, 516, mappa.campo(probabilita[scadenza], scala_p))
            fine = tela.testo(x, 778, f"{punti_medi[scadenza]:.1f}", 30, TESTO, "semibold")
            tela.testo(fine + 8, 778, "points, rain chance", 21, TESTO_TENUE)
            tela.cerchio(grafico.x(scadenza), grafico.y(medi[scadenza]), 7, colore, SFONDO, 2)
        yield tela, attesa


def scena_ritardi(dati: Dati) -> Iterator[Fotogramma]:
    """Quanto pesa ogni istante nel primo strato, fonte per fonte."""
    tela = scena(
        5,
        dati,
        "How far back it reads",
        "Size of the learned weights that read each input time, relative to the strongest time of the same source.",
    )
    gruppi, ritardi = dati["canali_gruppo"], dati["canali_ritardo"]
    regionali = np.square(dati["norma_regionale"].astype(float))

    def del_gruppo(gruppo: str, istanti: range) -> np.ndarray:
        return np.sqrt(
            [regionali[(gruppi == gruppo) & (ritardi == ritardo)].sum() for ritardo in istanti]
        )

    def per_istante(norme: np.ndarray, campi: int) -> np.ndarray:
        return np.sqrt(np.square(norme.astype(float)).reshape(campi, INGRESSI).sum(0))

    passati, tutti = range(INGRESSI - 1, -1, -1), range(INGRESSI - 1, -INGRESSI, -1)
    pioggia = del_gruppo("imerg", passati)
    # In esercizio gli ultimi due istanti di IMERG mancano sempre: i loro pesi non leggono nulla.
    pioggia[-2:] = np.nan
    stazioni = per_istante(dati["norma_stazioni"][10 : 10 + 2 * INGRESSI], 2)
    pannelli = (
        ("ECMWF analyses", "18 fields", del_gruppo("state", passati), LAGO, 0, 0),
        (
            "Globe",
            "16 fields",
            per_istante(dati["norma_globale"][: 16 * INGRESSI], 16),
            PRUGNA,
            0,
            1,
        ),
        ("INCA 1 km", "5 fields", per_istante(dati["norma_inca"][: 5 * INGRESSI], 5), GELO, 0, 2),
        ("Stations", "flat: no time stands out", stazioni, TINTE["stazioni"], 0, 3),
        ("IMERG rain", "last two times: not yet out", pioggia, LAGO, 1, 0),
        ("Meteosat cloud", "", del_gruppo("nuvole_satellite", passati), LAGO, 1, 1),
        ("Sun", "known 5 days ahead", del_gruppo("solar", tutti), LAGO, 1, 2),
    )
    for nome, sotto, valori, colore, riga, colonna in pannelli:
        x, y = MARGINE + colonna * 464, 180 + riga * 480
        larghezza = 432 if len(valori) == INGRESSI else 896
        largo, suolo = larghezza / len(valori), y + 392
        tela.testo(x, y + 4, nome, 27, TESTO, "semibold")
        tela.testo(x, y + 34, sotto, 22, TESTO_TENUE)
        for posto, quota in enumerate((valori / np.nanmax(valori)).tolist()):
            sinistra, destra = round(x + posto * largo) + 2, round(x + (posto + 1) * largo) - 2
            if np.isfinite(quota):
                piena = colore if posto < INGRESSI else FUTURO
                tela.rettangolo((sinistra, suolo - 330 * quota, destra, suolo), piena, raggio=3)
            else:
                tela.incolla(sinistra, suolo - 330, tratteggio(330, destra - sinistra), None)
        tela.linea([(x, suolo + 1), (x + larghezza, suolo + 1)], GRIGIO_MEDIO, 2)
        tela.testo(x, suolo + 32, "−120 h", 21, TESTO_TENUE)
        adesso = min(x + (INGRESSI - 0.5) * largo, x + larghezza - 20)
        tela.testo(adesso, suolo + 32, "now", 21, TESTO_TENUE, ancora="ms")
        if len(valori) > INGRESSI:
            tela.testo(x + larghezza, suolo + 32, "+120 h", 21, TESTO_TENUE, ancora="rs")
    yield tela, 6500


SCENE_IN_ORDINE = (
    scena_ancora,
    scena_insieme,
    scena_incertezza,
    scena_attenzione,
    scena_senza,
    scena_ritardi,
)
COLORI = (*COLORI_COMUNI, PINO, BANDA, FUTURO)

if __name__ == "__main__":
    esegui(__doc__.splitlines()[0], SCENE_IN_ORDINE, COLORI, "how_it_behaves.gif")
