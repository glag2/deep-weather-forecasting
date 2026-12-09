"""GIF della verifica: i periodi davvero usati, una riga alla volta, con lo zoom sul confine fra addestramento e validazione.

Asse dal 2002 all'aprile 2027, una riga per periodo, ognuno da una fonte del repository:
1. la rete congelata (fold 94, quello di tutte le prove da settembre, `agent/RUNS.md`): finestre
   di addestramento e di validazione dal `metadata.json` del modello, date dall'asse `valid_time`
   dello store;
2. la copia addestrata sul fold 82 (suo `metadata.json`) e i due anni riservati, 726 finestre
   aperte una volta sola (D28, D36, `agent/research/2026-11-23_chiusura_campagna_h.md`);
3. il confronto con IFS alle stazioni (`docs/presentazione/media/confronto_ifs.json`);
4. la prova dal vivo dalla prima emissione dopo il ricongelamento del 06/12/2026, quella delle 00 UTC
   del 07/12, al 30/04/2027 (D43); le previsioni quotidiane dal 02/12 al 06/12 sono state prove a secco.
Il riquadro in alto ingrandisce la fine dell'addestramento: ultima finestra di addestramento,
cuscinetto di `gap_slots` slot da 6 ore e prima finestra di validazione. Le scritte sono ferme dal
primo fotogramma; crescono solo barre, evidenziazioni e cursore. La figura e' grande quanto il suo
riquadro nella diapositiva "Test" (`contenuti.py`): i punti dei caratteri sono quelli proiettati.

Uso:
    python scripts/presentazione/gif_verifica.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    ACCENTO_CHIARO,
    ACCENTO_SCURO,
    BORDO,
    CARTELLA_MEDIA,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    PANNELLO,
    PINO,
    PROJECT_ROOT,
    PRUGNA,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    immagine_della_figura,
    imposta_carattere,
    salva_gif,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from dwf.config import Config

NOME_GIF = "06_verifica_fold.gif"
CONFIG = PROJECT_ROOT / "configs" / "h_6h_5g_finale.yaml"
FOLD_CONGELATO, FOLD_COPIA = 94, 82
CONFRONTO_IFS = CARTELLA_MEDIA / "confronto_ifs.json"
# Periodi senza tabella nel repository. Anni riservati: rapporto di chiusura del 23/11 e D36 (726
# finestre delle 00 UTC, aperte una volta). Prova dal vivo: D43, dalla prima previsione dopo il
# ricongelamento del 06/12/2026 (19:35 UTC), quella delle 00 UTC del 07/12.
RISERVATI = (date(2023, 10, 1), date(2025, 9, 30))
PREVISIONI_RISERVATI = 726
DAL_VIVO = (date(2026, 12, 7), date(2027, 4, 30))
SLOT = timedelta(hours=6)

# Riquadro della GIF nella diapositiva "Test" (contenuti.py): 17,4 cm a 204 dpi, 1397 pixel.
LARGO_CM, ALTO_CM, DPI = 17.4, 7.95, 204
CORPO = 11.0
# Asse del tempo e righe, in cm sulla figura: barre dall'alto, ognuna con la sua frase sopra.
INIZIO_ASSE, FINE_ASSE = datetime(2001, 10, 1), datetime(2027, 6, 1)
X_SINISTRA, X_DESTRA = 0.45, 16.95
Y_ASSE, Y_ANNI = 0.55, 0.27
Y_BARRE = (3.40, 2.53, 1.66, 0.79)
ALTO_BARRA, SOPRA_BARRA, RAGGIO_ANELLO = 0.26, 0.39, 0.2
# Zoom: riquadro, scritte in alto, barra intera, finestre, etichette, date, nota.
ZOOM_BASSO, ZOOM_ALTO = 4.40, 7.85
X_ZOOM_SINISTRA, X_ZOOM_DESTRA = 0.60, 16.80
Y_ZOOM_TITOLI, Y_ZOOM_BARRA, Y_ZOOM_FINESTRE = 7.48, 6.98, 6.42
Y_ZOOM_ETICHETTE, Y_ZOOM_DATE, Y_ZOOM_NOTA = 5.88, 5.30, 4.78
ALTO_ZOOM_BARRA, ALTO_FINESTRA, TINTA_INGRESSI = 0.34, 0.30, 0.45
# Margini dello zoom prima dell'ultima finestra di addestramento e dopo la prima di validazione.
MARGINI_ZOOM = (timedelta(hours=42), timedelta(hours=246))
# Ritmo: millisecondi per fotogramma, attesa a vuoto, pausa dopo una riga, fermo finale.
DURATA_MS, ATTESA_MS, PAUSA_MS, FERMO_FINALE_MS = 80, 400, 600, 6000
COLORI_GIF = 128


@dataclass(frozen=True)
class Periodi:
    """Istanti UTC dei periodi disegnati: gli inizi sono compresi, le fini escluse."""

    inizio_dati: datetime
    ultimo_dato: datetime
    fine_addestramento: datetime
    inizio_validazione: datetime
    fine_validazione: datetime
    prima_emissione: datetime
    ultima_emissione: datetime
    previsioni_validazione: int
    # Inizio, confine fra ingressi e uscite, fine.
    finestra_addestramento: tuple[datetime, datetime, datetime]
    finestra_validazione: tuple[datetime, datetime, datetime]
    slot_cuscinetto: int
    copia_inizio_dati: datetime
    copia_ultimo_dato: datetime
    copia_fine_addestramento: datetime
    copia_validazione: tuple[datetime, datetime]
    confronto_ifs: tuple[date, date]
    previsioni_ifs: int
    stazioni_ifs: int


def finestre_del_fold(config: Config, fold: int) -> dict:
    """Primo e ultimo inizio delle finestre usate dal modello del fold, forma della finestra, cuscinetto."""
    metadati = json.loads((config.fold_dir(fold) / "metadata.json").read_text(encoding="utf-8"))
    return {**metadati["data"], "cuscinetto": metadati["provenienza"]["suddivisione"]["gap_slots"]}


def ultimo_slot(finestre: dict, blocco: str) -> int:
    """Ultimo slot toccato dal blocco: la coda dell'ultima finestra, ingressi piu' uscite."""
    return finestre[blocco]["ultimo"] + finestre["input_slots"] + finestre["output_slots"] - 1


def periodi_dal_repo() -> Periodi:
    """Periodi dai metadati dei due modelli, dall'asse dello store e dal confronto con IFS."""
    config = Config.load(CONFIG, project_root=PROJECT_ROOT)
    tempi = xr.open_zarr(config.zarr_path, consolidated=None)["valid_time"].values

    def istante(slot: int) -> datetime:
        return datetime.fromisoformat(str(tempi[slot])[:19])

    def fine(slot: int) -> datetime:
        return istante(slot) + SLOT

    congelato, copia = (finestre_del_fold(config, fold) for fold in (FOLD_CONGELATO, FOLD_COPIA))
    for finestre in (congelato, copia):
        ultimo, primo_val = ultimo_slot(finestre, "train"), finestre["val"]["primo"]
        # Le scritte contano slot da 6 ore contigui: il cuscinetto deve esserlo davvero.
        if (
            primo_val - ultimo - 1 != finestre["cuscinetto"]
            or istante(primo_val) - istante(ultimo) != (finestre["cuscinetto"] + 1) * SLOT
        ):
            raise SystemExit(
                f"cuscinetto inatteso: train {finestre['train']}, val {finestre['val']}"
            )
    ingresso, uscita = congelato["input_slots"], congelato["output_slots"]
    train, val = congelato["train"], congelato["val"]
    confronto = json.loads(CONFRONTO_IFS.read_text(encoding="utf-8"))
    return Periodi(
        inizio_dati=istante(train["primo"]),
        ultimo_dato=istante(ultimo_slot(congelato, "train")),
        fine_addestramento=fine(ultimo_slot(congelato, "train")),
        inizio_validazione=istante(val["primo"]),
        fine_validazione=fine(ultimo_slot(congelato, "val")),
        prima_emissione=istante(val["primo"] + ingresso - 1),
        ultima_emissione=istante(val["ultimo"] + ingresso - 1),
        previsioni_validazione=val["finestre"],
        finestra_addestramento=(
            istante(train["ultimo"]),
            fine(train["ultimo"] + ingresso - 1),
            fine(ultimo_slot(congelato, "train")),
        ),
        finestra_validazione=(
            istante(val["primo"]),
            fine(val["primo"] + ingresso - 1),
            fine(val["primo"] + ingresso + uscita - 1),
        ),
        slot_cuscinetto=congelato["cuscinetto"],
        copia_inizio_dati=istante(copia["train"]["primo"]),
        copia_ultimo_dato=istante(ultimo_slot(copia, "train")),
        copia_fine_addestramento=fine(ultimo_slot(copia, "train")),
        copia_validazione=(istante(copia["val"]["primo"]), fine(ultimo_slot(copia, "val"))),
        confronto_ifs=(
            date.fromisoformat(confronto["periodo"][0]),
            date.fromisoformat(confronto["periodo"][1]),
        ),
        previsioni_ifs=confronto["emissioni"],
        stazioni_ifs=confronto["stazioni_riquadro"],
    )


def data_breve(giorno: date) -> str:
    return f"{giorno.day} {giorno:%b}"


def data_lunga(giorno: date) -> str:
    return f"{giorno.day} {giorno:%b %Y}"


def mezzanotte(giorno: date) -> datetime:
    return datetime(giorno.year, giorno.month, giorno.day)


def crescita(quota: float) -> float:
    """Avanzamento che parte svelto e rallenta in fondo."""
    return 1.0 - (1.0 - quota) ** 3


def disegna(periodi: Periodi) -> tuple[list[np.ndarray], list[int]]:
    """Fotogrammi e durate: le righe si accendono una alla volta; per primo lo stato completo."""
    fig = figura_cm(LARGO_CM, ALTO_CM, dpi=DPI)
    tela = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    tela.set_xlim(0.0, LARGO_CM)
    tela.set_ylim(0.0, ALTO_CM)
    tela.axis("off")
    renderer = fig.canvas.get_renderer()
    giorno = timedelta(days=1)

    def larghezza(testo: str, peso: str) -> float:
        """Larghezza in cm, spazi in testa e in coda compresi: misurata fra due stanghette."""
        prove = [
            tela.text(0.0, 0.0, campione, fontsize=CORPO, fontweight=peso)
            for campione in (f"|{testo}|", "||")
        ]
        con_testo, senza = (prova.get_window_extent(renderer).width for prova in prove)
        for prova in prove:
            prova.remove()
        return (con_testo - senza) / DPI * 2.54

    def frase(
        x: float, y: float, parti: Sequence[tuple[str, str, str]], allinea: str = "left"
    ) -> None:
        """Pezzi di testo di seguito sulla stessa riga, ognuno col suo colore e peso."""
        larghezze = [larghezza(contenuto, peso) for contenuto, _, peso in parti]
        punto = x - sum(larghezze) * {"left": 0.0, "center": 0.5, "right": 1.0}[allinea]
        for (contenuto, colore, peso), larga in zip(parti, larghezze, strict=True):
            tela.text(
                punto, y, contenuto, color=colore, fontsize=CORPO, fontweight=peso, va="center"
            )
            punto += larga

    def linea(
        xs: list[float], ys: list[float], colore: str, spessore: float = 0.8, **altro
    ) -> Line2D:
        tratto = Line2D(xs, ys, color=colore, linewidth=spessore, **altro)
        tela.add_line(tratto)
        return tratto

    def riempimento(x: float, y: float, alto: float, colore: str, **altro) -> Rectangle:
        """Barra che parte vuota da x e cresce verso destra."""
        stile = {"facecolor": colore, "edgecolor": "none", "zorder": 2, **altro}
        rettangolo = Rectangle((x, y - alto / 2), 0.0, alto, **stile)
        tela.add_patch(rettangolo)
        return rettangolo

    def contorno(x0: float, x1: float, y: float, alto: float) -> None:
        """Traccia tenue della barra ancora spenta."""
        tela.add_patch(
            Rectangle(
                (x0, y - alto / 2),
                x1 - x0,
                alto,
                facecolor="none",
                edgecolor=BORDO,
                linewidth=0.8,
                zorder=1,
            )
        )

    def x_asse(istante: datetime) -> float:
        quota = (istante - INIZIO_ASSE) / (FINE_ASSE - INIZIO_ASSE)
        return X_SINISTRA + quota * (X_DESTRA - X_SINISTRA)

    zoom_inizio = periodi.finestra_addestramento[0] - MARGINI_ZOOM[0]
    zoom_fine = periodi.finestra_validazione[2] + MARGINI_ZOOM[1]

    def x_zoom(istante: datetime) -> float:
        quota = (istante - zoom_inizio) / (zoom_fine - zoom_inizio)
        return X_ZOOM_SINISTRA + quota * (X_ZOOM_DESTRA - X_ZOOM_SINISTRA)

    def barra(
        riga: int, inizio: datetime, fine: datetime, colore: str, **altro
    ) -> tuple[Rectangle, float]:
        return riempimento(x_asse(inizio), Y_BARRE[riga], ALTO_BARRA, colore, **altro), x_asse(fine)

    # Asse degli anni: una tacca per anno, il nome ogni quattro.
    primo_anno, fine_asse = periodi.inizio_dati.year, mezzanotte(DAL_VIVO[1]) + giorno
    linea([x_asse(datetime(primo_anno, 1, 1)), x_asse(fine_asse)], [Y_ASSE, Y_ASSE], GRIGIO_CHIARO)
    for anno in range(primo_anno, DAL_VIVO[1].year + 1):
        x = x_asse(datetime(anno, 1, 1))
        con_nome = (anno - primo_anno) % 4 == 0
        linea(
            [x, x],
            [Y_ASSE - (0.1 if con_nome else 0.06), Y_ASSE],
            GRIGIO_MEDIO if con_nome else GRIGIO_CHIARO,
        )
        if con_nome:
            tela.text(
                x, Y_ANNI, str(anno), color=TESTO_TENUE, fontsize=CORPO, ha="center", va="center"
            )

    # Righe: frase ferma sopra, binario tenue, barre che crescono.
    ifs_inizio, ifs_fine = periodi.confronto_ifs
    frasi = (
        [
            ("The frozen network: ", TESTO, "semibold"),
            (
                f"trained on {periodi.inizio_dati.year} \u2192 {data_lunga(periodi.ultimo_dato)}",
                LAGO,
                "normal",
            ),
        ],
        [
            ("A copy ", TESTO, "semibold"),
            (f"trained only up to {data_lunga(periodi.copia_ultimo_dato)}", LAGO, "normal"),
            (", judged once on ", TESTO, "normal"),
            (f"two held-out years: {PREVISIONI_RISERVATI} forecasts", PRUGNA, "normal"),
        ],
        [
            ("The frozen network against ECMWF IFS ", TESTO, "semibold"),
            (f"at {periodi.stazioni_ifs} stations: ", TESTO, "normal"),
            (
                f"{periodi.previsioni_ifs} forecasts, {data_breve(ifs_inizio)} \u2192 {data_lunga(ifs_fine)}",
                ACCENTO_SCURO,
                "normal",
            ),
        ],
        [
            ("Live test: ", TESTO, "semibold"),
            (
                f"judged from the first forecast after the freeze, {data_lunga(DAL_VIVO[0])} \u2192 {data_lunga(DAL_VIVO[1])}",
                ACCENTO_SCURO,
                "normal",
            ),
        ],
    )
    for y, parti in zip(Y_BARRE, frasi, strict=True):
        linea([x_asse(periodi.inizio_dati), x_asse(fine_asse)], [y, y], BORDO, 1.0, zorder=1)
        frase(X_SINISTRA, y + SOPRA_BARRA, parti)
    addestramento = barra(0, periodi.inizio_dati, periodi.fine_addestramento, LAGO)
    validazione = barra(0, periodi.inizio_validazione, periodi.fine_validazione, PINO)
    copia = barra(1, periodi.copia_inizio_dati, periodi.copia_fine_addestramento, LAGO)
    copia_validazione = barra(1, *periodi.copia_validazione, PINO)
    riservati = barra(1, mezzanotte(RISERVATI[0]), mezzanotte(RISERVATI[1]) + giorno, PRUGNA)
    confronto = barra(2, mezzanotte(ifs_inizio), mezzanotte(ifs_fine) + giorno, ACCENTO)
    # La prova dal vivo e' in corso: tinta chiara rigata.
    dal_vivo = barra(
        3,
        mezzanotte(DAL_VIVO[0]),
        fine_asse,
        ACCENTO_CHIARO,
        edgecolor=ACCENTO,
        linewidth=0.0,
        hatch="////",
    )

    # Anello sul confine della prima riga, collegato al riquadro dello zoom da un filo verticale.
    meta_cuscinetto = (
        periodi.fine_addestramento + (periodi.inizio_validazione - periodi.fine_addestramento) / 2
    )
    anello = Circle(
        (x_asse(meta_cuscinetto), Y_BARRE[0]),
        RAGGIO_ANELLO,
        fill=False,
        edgecolor=TESTO,
        linewidth=1.1,
        alpha=0.0,
        zorder=4,
    )
    tela.add_patch(anello)
    raccordo = linea(
        [x_asse(meta_cuscinetto), x_asse(meta_cuscinetto)],
        [Y_BARRE[0] + RAGGIO_ANELLO, ZOOM_BASSO],
        TESTO_TENUE,
        0.9,
        alpha=0.0,
        zorder=3,
    )

    # Zoom: ultima finestra di addestramento, cuscinetto, prima finestra di validazione.
    tela.add_patch(
        FancyBboxPatch(
            (X_SINISTRA, ZOOM_BASSO),
            X_DESTRA - X_SINISTRA,
            ZOOM_ALTO - ZOOM_BASSO,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=PANNELLO,
            edgecolor=BORDO,
            linewidth=0.9,
            zorder=0.5,
        )
    )
    xa0, xa1, xa2 = (x_zoom(istante) for istante in periodi.finestra_addestramento)
    xv0, xv1, xv2 = (x_zoom(istante) for istante in periodi.finestra_validazione)
    x_fine, x_val = x_zoom(periodi.fine_addestramento), x_zoom(periodi.inizio_validazione)
    contorno(X_ZOOM_SINISTRA, X_ZOOM_DESTRA, Y_ZOOM_BARRA, ALTO_ZOOM_BARRA)
    contorno(xa0, xa2, Y_ZOOM_FINESTRE, ALTO_FINESTRA)
    contorno(xv0, xv2, Y_ZOOM_FINESTRE, ALTO_FINESTRA)
    zoom_addestramento = (riempimento(X_ZOOM_SINISTRA, Y_ZOOM_BARRA, ALTO_ZOOM_BARRA, LAGO), x_fine)
    zoom_cuscinetto = (
        riempimento(
            x_fine,
            Y_ZOOM_BARRA,
            ALTO_ZOOM_BARRA,
            PANNELLO,
            edgecolor=GRIGIO_MEDIO,
            linewidth=0.0,
            hatch="////",
        ),
        x_val,
    )
    zoom_validazione = (riempimento(x_val, Y_ZOOM_BARRA, ALTO_ZOOM_BARRA, PINO), X_ZOOM_DESTRA)
    finestra_addestramento, finestra_validazione = (
        (
            riempimento(x0, Y_ZOOM_FINESTRE, ALTO_FINESTRA, colore, alpha=TINTA_INGRESSI),
            riempimento(x1, Y_ZOOM_FINESTRE, ALTO_FINESTRA, colore),
            x2,
        )
        for (x0, x1, x2), colore in (((xa0, xa1, xa2), LAGO), ((xv0, xv1, xv2), PINO))
    )
    centro = (x_fine + x_val) / 2
    frase(X_ZOOM_SINISTRA, Y_ZOOM_TITOLI, [("training", LAGO, "semibold")])
    frase(
        x_val,
        Y_ZOOM_TITOLI,
        [
            ("validation", PINO, "semibold"),
            (
                f": {periodi.previsioni_validazione} forecasts, {data_breve(periodi.prima_emissione)} "
                f"\u2192 {data_breve(periodi.ultima_emissione)}",
                TESTO,
                "normal",
            ),
        ],
    )
    giorni_cuscinetto = periodi.slot_cuscinetto * SLOT / giorno
    frase(
        centro, Y_ZOOM_FINESTRE, [(f"{giorni_cuscinetto:g}-day gap", TESTO, "semibold")], "center"
    )
    for x, etichetta in (
        ((xa0 + xa1) / 2, "inputs"),
        ((xa1 + xa2) / 2, "targets"),
        (centro, f"{periodi.slot_cuscinetto} six-hour slots"),
        ((xv0 + xv1) / 2, "inputs"),
        ((xv1 + xv2) / 2, "forecast"),
    ):
        frase(x, Y_ZOOM_ETICHETTE, [(etichetta, TESTO_TENUE, "normal")], "center")
    for x, istante in (
        (x_fine, periodi.ultimo_dato),
        (x_val, periodi.inizio_validazione),
        (xv1, periodi.prima_emissione),
        (xv2, periodi.finestra_validazione[2] - SLOT),
    ):
        linea(
            [x, x],
            [Y_ZOOM_DATE + 0.2, Y_ZOOM_BARRA - ALTO_ZOOM_BARRA / 2],
            GRIGIO_CHIARO,
            linestyle=(0, (2, 2)),
            zorder=0.8,
        )
        frase(x, Y_ZOOM_DATE, [(data_breve(istante), TESTO_TENUE, "normal")], "center")
    nota = (
        "Every trial since September was judged on validation forecasts; "
        "none touches training data."
    )
    frase(X_ZOOM_SINISTRA, Y_ZOOM_NOTA, [(nota, TESTO, "normal")])

    # Linguetta della riga in costruzione e cursore sulla punta della barra che cresce.
    linguetta = Rectangle(
        (0.15, 0.0),
        0.1,
        ALTO_BARRA / 2 + SOPRA_BARRA + 0.19,
        facecolor=ACCENTO,
        edgecolor="none",
        visible=False,
    )
    tela.add_patch(linguetta)
    cursore = linea([], [], TESTO, 1.2, visible=False, zorder=4)

    fotogrammi: list[np.ndarray] = []
    durate: list[int] = []

    def scatta(durata: int = DURATA_MS) -> None:
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(durata)

    def anima(passi: int, *aggiornamenti: Callable[[float], None]) -> None:
        for passo in range(1, passi + 1):
            quota = crescita(passo / passi)
            for aggiorna in aggiornamenti:
                aggiorna(quota)
            scatta()

    def cresci(
        barra_e_fine: tuple[Rectangle, float], y: float | None = None
    ) -> Callable[[float], None]:
        """Allunga la barra fino alla sua fine; con `y` il cursore ne segue la punta."""
        rettangolo, fine_x = barra_e_fine
        inizio_x = rettangolo.get_x()

        def aggiorna(quota: float) -> None:
            punta = inizio_x + (fine_x - inizio_x) * quota
            rettangolo.set_width(punta - inizio_x)
            if y is not None:
                cursore.set_data([punta, punta], [y - 0.19, y + 0.19])
                cursore.set_visible(quota < 1.0)

        return aggiorna

    def cresci_finestra(finestra: tuple[Rectangle, Rectangle, float]) -> Callable[[float], None]:
        """Prima gli ingressi, poi le uscite."""
        ingressi, uscite, fine_x = finestra
        inizio_x, confine = ingressi.get_x(), uscite.get_x()

        def aggiorna(quota: float) -> None:
            punta = inizio_x + (fine_x - inizio_x) * quota
            ingressi.set_width(min(punta, confine) - inizio_x)
            uscite.set_width(max(punta - confine, 0.0))

        return aggiorna

    def accendi(*elementi: Circle | Line2D) -> Callable[[float], None]:
        def aggiorna(quota: float) -> None:
            for elemento in elementi:
                elemento.set_alpha(quota)

        return aggiorna

    def evidenzia(riga: int | None) -> None:
        linguetta.set_visible(riga is not None)
        if riga is not None:
            linguetta.set_y(Y_BARRE[riga] - ALTO_BARRA / 2)

    evidenzia(0)
    scatta(ATTESA_MS)
    anima(14, cresci(addestramento, Y_BARRE[0]))
    anima(5, accendi(anello, raccordo), cresci(zoom_addestramento))
    anima(8, cresci_finestra(finestra_addestramento))
    anima(5, cresci(zoom_cuscinetto))
    anima(9, cresci(zoom_validazione), cresci_finestra(finestra_validazione), cresci(validazione))
    durate[-1] += PAUSA_MS
    evidenzia(1)
    anima(12, cresci(copia, Y_BARRE[1]))
    anima(4, cresci(copia_validazione))
    anima(8, cresci(riservati, Y_BARRE[1]))
    durate[-1] += PAUSA_MS
    evidenzia(2)
    anima(6, cresci(confronto, Y_BARRE[2]))
    durate[-1] += PAUSA_MS
    evidenzia(3)
    anima(8, cresci(dal_vivo, Y_BARRE[3]))
    evidenzia(None)
    scatta(FERMO_FINALE_MS)
    # Si parte dallo stato completo: e' quello che mostrano anteprime, editor e PDF.
    return fotogrammi[-1:] + fotogrammi[:-1], durate[-1:] + durate[:-1]


def main() -> None:
    imposta_carattere()
    periodi = periodi_dal_repo()
    fotogrammi, durate = disegna(periodi)
    percorso = salva_gif(fotogrammi, NOME_GIF, durate, colori=COLORI_GIF)
    print(
        f"{percorso}: {len(fotogrammi)} fotogrammi, {sum(durate) / 1000:.1f} s, "
        f"{percorso.stat().st_size / 1e6:.2f} MB; addestramento {periodi.inizio_dati:%Y-%m-%d} .. "
        f"{periodi.ultimo_dato:%Y-%m-%d %H} UTC, cuscinetto {periodi.slot_cuscinetto} slot, validazione "
        f"{periodi.inizio_validazione:%Y-%m-%d %H} .. {periodi.fine_validazione:%Y-%m-%d %H} UTC con "
        f"{periodi.previsioni_validazione} emissioni {periodi.prima_emissione:%Y-%m-%d %H} .. "
        f"{periodi.ultima_emissione:%Y-%m-%d %H} UTC; copia fino a {periodi.copia_ultimo_dato:%Y-%m-%d %H} "
        f"UTC; IFS {periodi.confronto_ifs[0]} .. {periodi.confronto_ifs[1]} ({periodi.previsioni_ifs} "
        f"emissioni, {periodi.stazioni_ifs} stazioni)"
    )


if __name__ == "__main__":
    main()
