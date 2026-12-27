"""GIF tecnica dell'architettura: un passo di addestramento vero, operazione per operazione.

A sinistra gli strati della rete con operazione, forme e pesi; a destra quello che l'operazione in
corso fa davvero, dai tensori di `traccia_tre_griglie.py`: ingressi, matrice del miscelatore, attenzioni,
rami dei blocchi, uscite, CRPS, gradienti e aggiornamento. Forme e pesi vengono dalla traccia e
dalla configurazione; se un conto non torna lo script si ferma.

Uso:
    python scripts/presentazione/traccia_tre_griglie.py
    python scripts/presentazione/gif_passo_tecnico.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501, RUF001
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    BORDO,
    GELO,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    GRIGLIA,
    LAGO,
    LARICE,
    PANNELLO,
    PANNELLO_SCURO,
    PINO,
    PRUGNA,
    TEMPERATURA,
    TESTO,
    TESTO_TENUE,
    figura,
    immagine_della_figura,
    imposta_carattere,
    salva_gif,
)
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Rectangle

from dwf.config import Config

RADICE = Path(__file__).resolve().parents[2]
LARGHEZZA, ALTEZZA = 1200, 880
LARGO_STRATI = 484
LARGO_SCENA = LARGHEZZA - LARGO_STRATI
MARGINE = 14
UTILE = LARGO_SCENA - 2 * MARGINE
CALORE = LinearSegmentedColormap.from_list("calore", [PANNELLO, "#F6C3B8", ACCENTO, ACCENTO_SCURO])
FREDDO = LinearSegmentedColormap.from_list("freddo", [PANNELLO, "#BCDDDA", LAGO, "#0A4744"])
GRIGLIE = ("regionale", "inca", "globale")
NOMI = {"regionale": "regional 0.25°", "inca": "INCA 1 km", "globale": "global 2°"}
COLORI = {"regionale": LAGO, "inca": GELO, "globale": PRUGNA}
OVEST, EST, SUD, NORD = -40.125, 60.125, 9.875, 75.125
GRUPPI = {
    "state": ("ERA5 state: 18 variables × 21 times", LAGO),
    "tendency": ("tendencies", "#4FA39E"),
    "wind_speed": ("wind speed", "#97CBC7"),
    "correzione_ifs": ("analysis correction", GRIGIO_MEDIO),
    "provenienza_ifs": ("", GRIGIO_MEDIO),
    "imerg": ("satellite rain, clouds, snow", GELO),
    "imerg_disponibile": ("", GELO),
    "nuvole_satellite": ("", GELO),
    "nuvole_disponibile": ("", GELO),
    "neve_satellite": ("", GELO),
    "static": ("terrain, position, time", PINO),
    "topography": ("", PINO),
    "latitude": ("", PINO),
    "longitude": ("", PINO),
    "time": ("", PINO),
    "solar": ("sun geometry", LARICE),
}


def normale(mappa: np.ndarray, alto: float = 0.99) -> np.ndarray:
    basso, cima = np.nanquantile(mappa, 0.01), np.nanquantile(mappa, alto)
    return np.clip((np.asarray(mappa, dtype=np.float32) - basso) / max(cima - basso, 1e-12), 0, 1)


def morbido(frazione: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(max(frazione, 0.0), 1.0))


def ripartizione(frazione: float) -> float:
    return 0.5 * (1.0 + math.erf(frazione / math.sqrt(2.0)))


class Tela:
    """Una figura in pixel con l'origine in alto a sinistra."""

    def __init__(self, larghezza: int, altezza: int) -> None:
        self.fig = figura(larghezza, altezza)
        self.asse = self.fig.add_axes((0, 0, 1, 1))
        self.larghezza, self.altezza = larghezza, altezza
        self.pulisci()

    def pulisci(self) -> None:
        self.asse.clear()
        self.asse.set_axis_off()
        self.asse.set_xlim(0, self.larghezza)
        self.asse.set_ylim(self.altezza, 0)
        self.asse.set_autoscale_on(False)

    def testo(self, x, y, contenuto, *, pt=11.0, colore=TESTO, peso="normal", ha="left"):
        return self.asse.text(
            x,
            y,
            contenuto,
            fontsize=pt,
            color=colore,
            fontweight=peso,
            ha=ha,
            va="center",
            zorder=9,
        )

    def scatola(self, x, y, w, h, *, colore="none", bordo=BORDO, spessore=1.0, z=2.0):
        self.asse.add_patch(
            Rectangle((x, y), w, h, facecolor=colore, edgecolor=bordo, linewidth=spessore, zorder=z)
        )

    def mappa(
        self, dati, x, y, w, h, *, scala=None, bordo=BORDO, nitida=True, z=3.0, limiti=(0, 1)
    ):
        immagine = self.asse.imshow(
            dati,
            extent=(x, x + w, y + h, y),
            origin="upper",
            aspect="auto",
            cmap=scala,
            vmin=limiti[0],
            vmax=limiti[1],
            interpolation="nearest" if nitida else "bilinear",
            zorder=z,
        )
        self.asse.set_xlim(0, self.larghezza)
        self.asse.set_ylim(self.altezza, 0)
        if bordo:
            self.scatola(x, y, w, h, bordo=bordo, z=z + 0.4)
        return immagine

    def linea(self, xs, ys, colore, spessore=2.0, **altro) -> None:
        self.asse.plot(xs, ys, color=colore, linewidth=spessore, zorder=altro.pop("z", 5), **altro)

    def pixel(self) -> np.ndarray:
        return immagine_della_figura(self.fig)


class Animazione:
    def __init__(self, t: dict[str, np.ndarray], config: Config) -> None:
        self.t = t
        self.pesi_perdita = config.training.loss_weights
        self.strati = Tela(LARGO_STRATI, ALTEZZA)
        self.scena = Tela(LARGO_SCENA, ALTEZZA)
        self.colonne: dict[tuple, np.ndarray] = {}
        self.fotogrammi: list[np.ndarray] = []
        self.durate: list[int] = []
        self.conteggi = dict(
            zip(t["parametri_nomi"].tolist(), t["parametri_conteggi"].tolist(), strict=True)
        )
        self.n_token = {n: int(np.prod(t[f"forma_token_{n}"])) for n in GRIGLIE}
        self.righe = self._righe()

    def pesi(self, *prefissi: str) -> int:
        return sum(n for nome, n in self.conteggi.items() if nome.startswith(prefissi))

    def _righe(self) -> list[tuple[str, str, str, str]]:
        t = self.t
        forma = {n: "×".join(str(int(v)) for v in t[f"forma_ingresso_{n}"]) for n in GRIGLIE}
        token = {n: "×".join(str(int(v)) for v in t[f"forma_token_{n}"]) for n in GRIGLIE}
        stazioni, numeri = (int(v) for v in t["stazioni_forma"])
        interrogazioni, chiavi = sum(self.n_token.values()), int(t["chiavi_per_sorgente"].sum())
        blocco = self.pesi("blocks.0.")
        if any(self.pesi(f"blocks.{n}.") != blocco for n in range(4)):
            raise SystemExit("blocchi con pesi diversi")
        incorpora = self.pesi(
            "patch_embed", "innesto.embed", "innesto.risoluzione", "griglia_globale"
        )
        teste = self.pesi("head", "innesto.testa", "output_norm")
        righe = [
            (
                "in",
                "Inputs, 5 days every 6 h",
                f"{forma['regionale']} · {forma['inca']} · {forma['globale']}",
                "",
            ),
            (
                "mix",
                "Temporal mixer",
                "x + (W ⊙ M) x, 1×1 conv, regional grid only",
                f"{self.pesi('temporal_mixer'):,}",
            ),
            (
                "patch",
                "Patch embedding, one per grid",
                f"4×4 conv, stride 4 → {token['regionale']}, {token['inca']}, {token['globale']}",
                f"{incorpora:,}",
            ),
            (
                "staz",
                "Station cross-attention",
                f"{stazioni:,} stations × {numeri} numbers, regional tokens",
                f"{self.pesi('stazioni_puntuali'):,}",
            ),
            (
                "norm",
                "RMSNorm",
                "x̂ = γ ⊙ x / √mean(x²), one per residual step",
                f"{self.pesi('blocks.0.attention_norm', 'blocks.0.ffn_norm'):,}",
            ),
            (
                "loc",
                "Local attention",
                "8 heads, 8×8 windows inside each grid",
                f"{self.pesi('blocks.0.local_branch'):,}",
            ),
            (
                "glo",
                "Global attention",
                f"{interrogazioni:,} queries × {chiavi:,} keys, all grids",
                f"{self.pesi('blocks.0.global_branch'):,}",
            ),
            ("som", "Residual sum", "x + local(x̂) + global(x̂), in parallel", ""),
            (
                "ffn",
                "SwiGLU",
                "x + W₃(SiLU(W₁x̂) ⊙ W₂x̂), 256 → 1024 → 256",
                f"{self.pesi('blocks.0.ffn.'):,}",
            ),
            (
                "testa",
                "Output heads",
                f"1×1 conv + pixel shuffle → {int(t['uscita_canali_regionale'])} and {int(t['uscita_canali_inca'])} channels",
                f"{teste:,}",
            ),
            ("anc", "Diurnal anchor", "+ same hour of the last input day", ""),
            ("perd", "Loss", "CRPS, cross-entropy, Huber", ""),
            ("ind", "Backward pass", "∂L/∂x through every layer", ""),
            ("agg", "Update", "clip → Muon / AdamW → weight average", ""),
        ]
        self.blocco = blocco
        if incorpora + teste + 4 * blocco + self.pesi("temporal_mixer", "stazioni_puntuali") != sum(
            self.conteggi.values()
        ):
            raise SystemExit("la somma dei pesi degli strati non e' il totale della rete")
        return righe

    def colonna(self, attiva: str, blocco: int, indietro: bool) -> np.ndarray:
        chiave = (attiva, blocco, indietro)
        if chiave in self.colonne:
            return self.colonne[chiave]
        s = self.strati
        s.pulisci()
        s.testo(16, 28, "WindowGist", pt=17, peso="semibold")
        s.testo(
            16,
            54,
            f"{sum(self.conteggi.values()):,} weights · one real training step",
            pt=11,
            colore=TESTO_TENUE,
        )
        s.testo(LARGO_STRATI - 14, 54, "weights", pt=10.5, colore=TESTO_TENUE, ha="right")
        y, alto = 72, 47
        colore = ACCENTO if indietro else LAGO
        for nome, titolo, dettaglio, pesi in self.righe:
            if nome == "norm":
                s.scatola(
                    8, y + 2, LARGO_STRATI - 14, 30 + 5 * (alto + 4) + 4, colore=PANNELLO_SCURO, z=1
                )
                s.testo(
                    18,
                    y + 18,
                    "Transformer block, same weights for the 3 grids",
                    pt=11,
                    peso="semibold",
                )
                for numero in range(4):
                    acceso = numero == blocco
                    s.scatola(
                        LARGO_STRATI - 104 + 23 * numero,
                        y + 8,
                        20,
                        20,
                        colore=colore if acceso else PANNELLO,
                        bordo=colore if acceso else GRIGIO_CHIARO,
                    )
                    s.testo(
                        LARGO_STRATI - 94 + 23 * numero,
                        y + 18,
                        str(numero + 1),
                        pt=10.5,
                        ha="center",
                        colore=PANNELLO if acceso else TESTO_TENUE,
                    )
                y += 32
            dentro = nome in ("norm", "loc", "glo", "som", "ffn")
            x = 18 if dentro else 8
            acceso = nome == attiva
            s.scatola(
                x,
                y,
                LARGO_STRATI - 14 - 2 * (x - 8),
                alto,
                colore=PANNELLO,
                bordo=colore if acceso else BORDO,
                spessore=2.4 if acceso else 0.8,
            )
            if acceso:
                s.scatola(x, y, 6, alto, colore=colore, bordo="none", z=3)
            s.testo(
                x + 14, y + 15, titolo, pt=11.5, peso="semibold", colore=colore if acceso else TESTO
            )
            s.testo(x + 14, y + 34, dettaglio, pt=10.5, colore=TESTO_TENUE)
            s.testo(LARGO_STRATI - 16 - (x - 8), y + 15, pesi, pt=11, ha="right")
            y += alto + 4
            if nome == "ffn":
                y += 6
        if y > ALTEZZA:
            raise SystemExit(f"colonna degli strati troppo alta: {y}")
        limite = LARGO_STRATI - 8
        disegnatore = s.fig.canvas.get_renderer()
        for scritta in s.asse.texts:
            if scritta.get_window_extent(disegnatore).x1 > limite:
                raise SystemExit(f"scritta troppo lunga: {scritta.get_text()}")
        self.colonne[chiave] = s.pixel()
        return self.colonne[chiave]

    def scatta(
        self, attiva: str, *, blocco: int = -1, indietro: bool = False, ms: int = 110
    ) -> None:
        disegnatore = self.scena.fig.canvas.get_renderer()
        for scritta in self.scena.asse.texts:
            if scritta.get_window_extent(disegnatore).x1 > LARGO_SCENA:
                raise SystemExit(f"scritta troppo lunga: {scritta.get_text()}")
        self.fotogrammi.append(
            np.concatenate([self.colonna(attiva, blocco, indietro), self.scena.pixel()], axis=1)
        )
        self.durate.append(ms)

    def apri(self, titolo: str, formula: str, nota: str = "") -> Tela:
        s = self.scena
        s.pulisci()
        s.testo(MARGINE, 28, titolo, pt=16, peso="semibold")
        s.testo(MARGINE, 58, formula, pt=12.5, colore=LAGO)
        if nota:
            s.testo(MARGINE, 82, nota, pt=11, colore=TESTO_TENUE)
        return s

    # --- scene -----------------------------------------------------------------------------

    def ingressi(self) -> None:
        t = self.t
        alto, cima = 440, 104
        nord_i, sud_i, ovest_i, est_i = (float(v) for v in t["inca_bordi"])

        def vista(centro_lon, centro_lat, largo):
            return centro_lon, centro_lat, largo

        mondo = vista(0.0, 0.0, 372.0)
        europa = vista((OVEST + EST) / 2, (NORD + SUD) / 2, 108.0)
        alpi = vista((ovest_i + est_i) / 2, (nord_i + sud_i) / 2, 1.5 * (est_i - ovest_i))
        lontano = t["globale_ultimi"][t["globale_nomi"].tolist().index("t2m")]
        fasi = [
            (mondo, mondo, 6),
            (mondo, europa, 9),
            (europa, europa, 21),
            (europa, alpi, 10),
            (alpi, alpi, 7),
        ]
        canali = dict(zip(t["gruppi_nomi"].tolist(), t["gruppi_canali"].tolist(), strict=True))
        for numero_fase, (da, a, quanti) in enumerate(fasi):
            for k in range(quanti):
                f = morbido(k / max(1, quanti - 1))
                largo = da[2] * (a[2] / da[2]) ** f
                peso = (da[2] - largo) / (da[2] - a[2]) if da[2] != a[2] else 0.0
                clon, clat = da[0] + (a[0] - da[0]) * peso, da[1] + (a[1] - da[1]) * peso
                s = self.apri(
                    "Three nested grids and 1,501 stations",
                    "2 m temperature as the network receives it",
                    "The global field is set to 0 where the regional grid already covers it",
                )
                scala = UTILE / largo

                def px(lon, lat, scala=scala, clon=clon, clat=clat):
                    return MARGINE + UTILE / 2 + (lon - clon) * scala, cima + alto / 2 - (
                        lat - clat
                    ) * scala

                ritardo = 20 - k if numero_fase == 2 else (20 if numero_fase < 2 else 0)
                strati = [
                    (lontano, (-181.0, 179.0, 91.0, -91.0), TEMPERATURA, (-2.2, 2.2), PRUGNA),
                    (
                        t[f"ingresso_t2m_ritardo{ritardo}"],
                        (OVEST, EST, NORD, SUD),
                        TEMPERATURA,
                        (-32, 32),
                        LAGO,
                    ),
                    (t["inca_t2m_c"], (ovest_i, est_i, nord_i, sud_i), TEMPERATURA, (-18, 8), GELO),
                ]
                for z, (dati, (o, e, n, d), tavola, limiti, colore) in enumerate(strati):
                    x0, y0 = px(o, n)
                    x1, y1 = px(e, d)
                    immagine = s.mappa(
                        dati,
                        x0,
                        y0,
                        x1 - x0,
                        y1 - y0,
                        scala=tavola,
                        limiti=limiti,
                        bordo=colore,
                        nitida=False,
                        z=2 + z,
                    )
                    ritaglio = Rectangle((MARGINE, cima), UTILE, alto, transform=s.asse.transData)
                    immagine.set_clip_path(ritaglio)
                    s.asse.patches[-1].set_clip_path(ritaglio)
                    s.asse.patches[-1].set_linewidth(2.2)
                s.scatola(MARGINE, cima, UTILE, alto, bordo=GRIGIO_CHIARO, z=8)
                y = cima + alto + 20
                s.testo(MARGINE, y, "input times", pt=11, colore=TESTO_TENUE)
                for slot in range(21):
                    acceso = slot == 20 - ritardo
                    s.scatola(
                        MARGINE + 100 + slot * 27.8,
                        y - 9,
                        24,
                        18,
                        colore=LARICE if acceso else GRIGLIA,
                        bordo="none",
                    )
                y += 38
                for nome, testo_griglia in (
                    ("globale", "16 fields × 21 times + 3 constants"),
                    ("inca", "5 variables × 21 times + availability + 2 constants"),
                    ("regionale", "the 760 channels below"),
                ):
                    c, h, w = (int(v) for v in t[f"forma_ingresso_{nome}"])
                    s.scatola(MARGINE, y - 7, 14, 14, colore=COLORI[nome], bordo="none")
                    s.testo(
                        MARGINE + 24, y, f"{NOMI[nome]}: {c} × {h} × {w}", pt=11.5, peso="semibold"
                    )
                    s.testo(MARGINE + 280, y, testo_griglia, pt=11, colore=TESTO_TENUE)
                    y += 25
                y += 4
                x = MARGINE
                for gruppo, (_, colore) in GRUPPI.items():
                    w = UTILE * canali[gruppo] / sum(canali.values())
                    s.scatola(x, y, w, 22, colore=colore, bordo="none")
                    x += w
                y += 44
                for indice, (etichetta, colore) in enumerate(v for v in GRUPPI.values() if v[0]):
                    colonna, riga = indice % 2, indice // 2
                    s.scatola(
                        MARGINE + 350 * colonna,
                        y + 24 * riga - 6,
                        12,
                        12,
                        colore=colore,
                        bordo="none",
                    )
                    s.testo(
                        MARGINE + 20 + 350 * colonna,
                        y + 24 * riga,
                        etichetta,
                        pt=11,
                        colore=TESTO_TENUE,
                    )
                self.scatta("in", ms=130)

    def miscelatore(self) -> None:
        t = self.t
        maschera = t["mixer_mixing_mask"].astype(np.float32)
        matrice = np.abs(t["mixer_projection_weight"].astype(np.float32)) * maschera
        attivi = int(maschera.sum())
        disegno = np.where(maschera > 0, 0.12 + 0.88 * normale(matrice, 0.999) ** 0.45, 0.0)
        lato, x0, y0 = 500, 120, 116
        n = len(matrice)
        bordi = np.concatenate([[0], np.cumsum(t["gruppi_canali"])])
        nomi = t["gruppi_nomi"].tolist()
        for riga in np.linspace(4, n - 8, 24).astype(int):
            s = self.apri(
                "Temporal mixer",
                "y = x + (W ⊙ M) x      W: 760 × 760, the same at every grid cell",
                f"M keeps {attivi:,} of {n * n:,} weights: same group, and same field or both observed in time",
            )
            s.mappa(disegno, x0, y0, lato, lato, scala=FREDDO, nitida=False)
            for indice, nome in enumerate(nomi):
                if t["gruppi_canali"][indice] >= 50:
                    centro = y0 + lato * (bordi[indice] + bordi[indice + 1]) / 2 / n
                    etichetta = {
                        "state": "ERA5 state",
                        "tendency": "tendencies",
                        "correzione_ifs": "correction",
                        "solar": "sun",
                    }.get(nome, nome)
                    s.testo(x0 - 8, centro, etichetta, pt=11, ha="right", colore=TESTO_TENUE)
            y = y0 + lato * (riga + 0.5) / n
            s.linea([x0, x0 + lato], [y, y], ACCENTO, 2)
            s.testo(x0, y0 + lato + 18, "input channel →", pt=11, colore=TESTO_TENUE)
            valori = t["mixer_projection_weight"][riga].astype(np.float32) * maschera[riga]
            base, alto = y0 + lato + 100, 52
            s.linea([x0, x0 + lato], [base, base], GRIGIO_CHIARO, 1)
            s.linea(
                x0 + lato * (np.arange(n) + 0.5) / n,
                base - alto * valori / max(np.abs(valori).max(), 1e-9),
                ACCENTO,
                1.0,
            )
            s.testo(x0 - 8, base, "this row of W", pt=11, ha="right", colore=ACCENTO)
            s.testo(
                MARGINE,
                818,
                "All 760 rows act at once, at every cell. The red line only picks the row drawn in red.",
                pt=11.5,
            )
            self.scatta("mix")

    def patch(self) -> None:
        """Un blocco 4 x 4 e il suo token, in otto punti: la convoluzione li fa tutti insieme."""
        t = self.t
        ingressi = {
            "regionale": (t["ingresso_t2m_ritardo0"], (-32, 32)),
            "inca": (t["inca_t2m_c"], (-18, 8)),
            "globale": (t["globale_ultimi"][t["globale_nomi"].tolist().index("t2m")], (-2.2, 2.2)),
        }
        punti = [(0.2, 0.2), (0.35, 0.7), (0.5, 0.35), (0.7, 0.8), (0.8, 0.3), (0.6, 0.55)]
        w, lato = 232, 96
        x_zoom, x_colore, x_token = MARGINE + 256, MARGINE + 384, MARGINE + 456
        for frazione_riga, frazione_colonna in punti:
            s = self.apri(
                "Patch embedding",
                "token = Conv2d(C → 256, kernel 4, stride 4)      + a learned vector for INCA and global",
                "All tokens are computed at once; the red box follows one example at a time",
            )
            y = 122
            for nome in GRIGLIE:
                dati, limiti = ingressi[nome]
                righe, colonne = (int(v) for v in t[f"forma_token_{nome}"])
                canali = int(t[f"forma_ingresso_{nome}"][0])
                h = w * dati.shape[0] / dati.shape[1]
                r, k = int(frazione_riga * righe), int(frazione_colonna * colonne)
                token = t["token_patch"] if nome == "regionale" else t[f"token_ingresso_{nome}"]
                for x, scritta in (
                    (MARGINE, f"{NOMI[nome]}: {canali} channels"),
                    (x_token, f"{righe} × {colonne} = {righe * colonne:,} tokens"),
                ):
                    s.testo(x, y, scritta, pt=11.5, peso="semibold", colore=COLORI[nome])
                s.mappa(dati, MARGINE, y + 14, w, h, scala=TEMPERATURA, limiti=limiti)
                s.mappa(token, x_token, y + 14, w, h)
                cella = w / dati.shape[1]
                s.scatola(
                    MARGINE + 4 * k * cella - 3,
                    y + 14 + 4 * r * cella - 3,
                    4 * cella + 6,
                    4 * cella + 6,
                    bordo=ACCENTO,
                    spessore=2,
                    z=6,
                )
                s.scatola(
                    x_token + k * w / colonne - 3,
                    y + 14 + r * h / righe - 3,
                    w / colonne + 6,
                    h / righe + 6,
                    bordo=ACCENTO,
                    spessore=2,
                    z=6,
                )
                blocco = dati[4 * r : 4 * r + 4, 4 * k : 4 * k + 4]
                centro = y + 14 + h / 2
                s.mappa(
                    blocco,
                    x_zoom,
                    centro - lato / 2,
                    lato,
                    lato,
                    scala=TEMPERATURA,
                    limiti=limiti,
                    bordo=ACCENTO,
                )
                s.testo(x_zoom + lato + 16, centro, "→", pt=14, ha="center")
                s.mappa(token[r : r + 1, k : k + 1], x_colore, centro - 20, 40, 40, bordo=ACCENTO)
                s.testo(
                    x_zoom, centro + lato / 2 + 14, f"4 × 4 × {canali}", pt=11, colore=TESTO_TENUE
                )
                s.testo(x_colore + 20, centro + 34, "256", pt=11, ha="center", colore=TESTO_TENUE)
                y += h + 46
            s.testo(
                MARGINE, y + 4, "Left: temperature, one of the channels.", pt=11, colore=TESTO_TENUE
            )
            s.testo(
                MARGINE,
                y + 26,
                "Token colours: 3 main directions of the 256 numbers, grid by grid.",
                pt=11,
                colore=TESTO_TENUE,
            )
            self.scatta("patch", ms=700)

    def stazioni(self) -> None:
        t = self.t
        riga, colonna = (int(v) for v in t["token_pdi_regionale"])
        cy, cx = riga * 4 + 1.5, colonna * 4 + 1.5
        geometria, presenti = t["stazioni_geometria"], t["stazioni_presenti"]
        pesi, scale = t["attenzione_stazioni"], t["stazioni_scale"]
        lato_y, lato_x = 520, UTILE
        celle_y = 34.0
        scala = lato_y / celle_y
        y0 = 110
        r0, c0 = cy - celle_y * 0.46, cx - lato_x / scala / 2
        campo = t["ingresso_t2m_ritardo0"]
        for testa in range(8):
            for _ in range(1):
                s = self.apri(
                    "Station cross-attention",
                    "logit = q·k / √32 − d² / (2 s²)      softmax over the stations and a null key",
                    f"Head {testa + 1} of 8 · learned distance scale s = {scale[testa] * 27.8:.0f} km · one Dolomites token asks",
                )
                ritaglio = Rectangle((MARGINE, y0), lato_x, lato_y, transform=s.asse.transData)
                immagine = s.mappa(
                    campo,
                    MARGINE - (c0 + 0.5) * scala,
                    y0 - (r0 + 0.5) * scala,
                    401 * scala,
                    261 * scala,
                    scala=TEMPERATURA,
                    limiti=(-28, 28),
                    bordo=None,
                    z=2,
                )
                immagine.set_alpha(0.55)
                immagine.set_clip_path(ritaglio)
                x = MARGINE + (geometria[:, 1] - c0) * scala
                y = y0 + (geometria[:, 0] - r0) * scala
                dentro = (
                    (x > MARGINE + 3)
                    & (x < MARGINE + lato_x - 3)
                    & (y > y0 + 3)
                    & (y < y0 + lato_y - 3)
                    & presenti
                )
                s.asse.scatter(
                    x[dentro], y[dentro], s=7, color=GRIGIO_MEDIO, zorder=4, linewidths=0
                )
                valori = pesi[testa, :-1]
                grandi = dentro & (valori > 0.02 * valori.max())
                s.asse.scatter(
                    x[grandi],
                    y[grandi],
                    s=170 * valori[grandi] / max(valori.max(), 1e-9) + 6,
                    color=ACCENTO,
                    alpha=0.75,
                    zorder=5,
                    linewidths=0,
                )
                coseno = float(geometria[np.argmin(np.abs(geometria[:, 0] - cy)), 2])
                centro = (MARGINE + (cx - c0) * scala, y0 + (cy - r0) * scala)
                cerchio = Ellipse(
                    centro,
                    2 * scale[testa] / coseno * scala,
                    2 * scale[testa] * scala,
                    fill=False,
                    edgecolor=LAGO,
                    linewidth=2,
                    zorder=6,
                )
                s.asse.add_patch(cerchio)
                cerchio.set_clip_path(ritaglio)
                s.scatola(
                    centro[0] - 2 * scala,
                    centro[1] - 2 * scala,
                    4 * scala,
                    4 * scala,
                    bordo=LARICE,
                    spessore=2.4,
                    z=7,
                )
                s.scatola(MARGINE, y0, lato_x, lato_y, bordo=GRIGIO_CHIARO, z=8)
                y = y0 + lato_y + 26
                for etichetta, colore, dx in (
                    ("the token, 4 × 4 cells", LARICE, 0),
                    ("distance s", LAGO, 220),
                    ("station weight, relative to the head's largest", ACCENTO, 340),
                ):
                    s.scatola(MARGINE + dx, y - 6, 12, 12, colore=colore, bordo="none")
                    s.testo(MARGINE + dx + 20, y, etichetta, pt=11, colore=TESTO_TENUE)
                s.testo(
                    MARGINE,
                    y + 36,
                    "Share of the null key (look at no station), by head",
                    pt=11.5,
                    peso="semibold",
                )
                for indice in range(8):
                    base, passo = y + 134, UTILE / 8
                    alto = 66 * float(pesi[indice, -1])
                    s.scatola(
                        MARGINE + indice * passo,
                        base - 66,
                        passo - 16,
                        66,
                        colore=GRIGLIA,
                        bordo="none",
                    )
                    s.scatola(
                        MARGINE + indice * passo,
                        base - alto,
                        passo - 16,
                        alto,
                        colore=ACCENTO if indice == testa else GRIGIO_MEDIO,
                        bordo="none",
                        z=3,
                    )
                    s.testo(
                        MARGINE + indice * passo + (passo - 16) / 2,
                        base + 14,
                        f"{100 * float(pesi[indice, -1]):.0f}%",
                        pt=11,
                        ha="center",
                        colore=TESTO_TENUE,
                    )
                self.scatta("staz", ms=600)

    def norma(self) -> None:
        t = self.t
        for _ in range(1):
            s = self.apri(
                "Tokens enter the block",
                "x̂ = γ ⊙ x / √mean(x²)      then local and global attention read the same x̂",
                "Local attention splits each grid into 8 × 8 windows",
            )
            y = 122
            for nome, w, h in (("regionale", 420, 274), ("inca", 230, 194), ("globale", 330, 167)):
                righe, colonne = (int(v) for v in t[f"forma_token_{nome}"])
                s.testo(
                    MARGINE,
                    y,
                    f"{NOMI[nome]}: {math.ceil(righe / 8) * math.ceil(colonne / 8)} windows",
                    pt=11.5,
                    peso="semibold",
                    colore=COLORI[nome],
                )
                s.mappa(t[f"token_ingresso_{nome}"], MARGINE, y + 14, w, h)
                for asse_verticale, totale, estensione in ((True, colonne, w), (False, righe, h)):
                    for bordo in range(8, totale, 8):
                        p = estensione * bordo / totale
                        if asse_verticale:
                            s.linea([MARGINE + p] * 2, [y + 14, y + 14 + h], TESTO, 0.9)
                        else:
                            s.linea([MARGINE, MARGINE + w], [y + 14 + p] * 2, TESTO, 0.9)
                y += h + 40
            self.scatta("norm", blocco=0, ms=1800)

    def locale(self) -> None:
        t = self.t
        pesi = t["attenzione_locale0_regionale"].mean(0)
        r0, c0 = (int(v) for v in t["attenzione_origine0_regionale"])
        token = t["token_ingresso_regionale"]
        finestra = token[r0 : r0 + 8, c0 : c0 + 8]
        massimo = float(np.quantile(pesi, 0.995))
        zoom, lato, matrice = 12, 300, 372
        w, h = 318, 208
        for k in range(zoom + 32):
            f = morbido(k / (zoom - 1)) if k < zoom else 1.0
            query = max(0, k - zoom) * 2
            s = self.apri(
                "Local attention, one 8 × 8 window",
                "A = softmax(q kᵀ / √32)      out = Wₒ(A v ⊙ σ(W_g x̂))",
                "q and k are RMS-normalised and rotated by 2-D RoPE · mean of the 8 heads",
            )
            s.mappa(token, MARGINE, 112, w, h)
            origine = (MARGINE + w * c0 / 101, 112 + h * r0 / 66, w * 8 / 101, h * 8 / 66)
            s.scatola(*origine, bordo=LARICE, spessore=2.4, z=6)
            arrivo = (MARGINE + 370, 112, lato, lato)
            corrente = [a + (b - a) * f for a, b in zip(origine, arrivo, strict=True)]
            s.mappa(finestra, *corrente, bordo=LARICE, z=6.5)
            s.testo(MARGINE, 112 + h + 18, "regional tokens (66 × 101)", pt=11, colore=TESTO_TENUE)
            if k >= zoom:
                s.testo(
                    MARGINE + 370,
                    112 + lato + 18,
                    "window tokens and the query (red)",
                    pt=11,
                    colore=TESTO_TENUE,
                )
                cella = lato / 8
                s.scatola(
                    arrivo[0] + query % 8 * cella,
                    arrivo[1] + query // 8 * cella,
                    cella,
                    cella,
                    bordo=ACCENTO,
                    spessore=3,
                    z=8,
                )
                s.testo(MARGINE, 462, "A: 64 queries × 64 keys", pt=11.5, peso="semibold")
                s.mappa(
                    np.clip(pesi / massimo, 0, 1),
                    MARGINE,
                    478,
                    matrice - 60,
                    matrice - 60,
                    scala=FREDDO,
                )
                passo = (matrice - 60) / 64
                s.scatola(
                    MARGINE,
                    478 + query * passo,
                    matrice - 60,
                    passo,
                    bordo=ACCENTO,
                    spessore=1.8,
                    z=8,
                )
                s.testo(
                    MARGINE + 370,
                    462,
                    "this row of A, back on the window",
                    pt=11.5,
                    peso="semibold",
                )
                riga = pesi[query].reshape(8, 8)
                s.mappa(np.clip(riga / massimo, 0, 1), MARGINE + 370, 478, lato, lato, scala=FREDDO)
                s.scatola(
                    MARGINE + 370 + query % 8 * cella,
                    478 + query // 8 * cella,
                    cella,
                    cella,
                    bordo=ACCENTO,
                    spessore=3,
                    z=8,
                )
                s.testo(
                    MARGINE,
                    832,
                    "All 64 tokens of all windows do this at once; the red box picks one query, one row of A.",
                    pt=11.5,
                )
            self.scatta("loc", blocco=0, ms=110 if k < zoom else 170)

    def globale(self) -> None:
        t = self.t
        quante = [int(v) for v in t["chiavi_per_sorgente"]]
        r0, r1, c0, c1 = (int(v) for v in t["vicini"])
        righe_i, colonne_i = (int(v) for v in t["forma_token_inca"])
        righe_g, colonne_g = (int(v) for v in t["forma_token_globale"])
        forme = [(17, 26), (r1 - r0, c1 - c0), (righe_i, colonne_i), (righe_g, colonne_g)]
        if [a * b for a, b in forme] != quante:
            raise SystemExit(f"chiavi {quante} diverse dalle forme {forme}")
        etichette = [
            "regional, pooled 4 × 4: 17 × 26 keys",
            f"regional around INCA: {forme[1][0]} × {forme[1][1]}",
            f"INCA tokens: {righe_i} × {colonne_i}",
            f"global tokens: {righe_g} × {colonne_g}",
        ]
        posti = [
            (MARGINE, 136, 330, 216),
            (MARGINE + 372, 136, 216, 216),
            (MARGINE, 398, 252, 212),
            (MARGINE + 300, 398, 388, 198),
        ]
        for chi, domanda in (
            ("regionale", "a regional token over the Dolomites asks"),
            ("inca", "an INCA token in the same place asks"),
        ):
            tutti = t[f"attenzione_globale0_{chi}"]
            for testa in range(8):
                for _ in range(1):
                    s = self.apri(
                        "Global attention, shared by the three grids",
                        f"q: {sum(self.n_token.values()):,} tokens      k, v: {sum(quante):,}      A = softmax(q kᵀ / √32)",
                        f"Head {testa + 1} of 8 · {domanda}",
                    )
                    pesi = tutti[testa]
                    inizio = 0
                    quote = []
                    for indice, (forma, numero) in enumerate(zip(forme, quante, strict=True)):
                        parte = pesi[inizio : inizio + numero].reshape(forma)
                        inizio += numero
                        quote.append(float(parte.sum()))
                        if indice == 2:
                            parte = parte[::-1]
                        x, y, w, h = posti[indice]
                        s.testo(x, y - 14, etichette[indice], pt=11.5, peso="semibold")
                        s.mappa(
                            np.sqrt(
                                np.clip(parte / max(float(np.quantile(pesi, 0.999)), 1e-9), 0, 1)
                            ),
                            x,
                            y,
                            w,
                            h,
                            scala=FREDDO,
                        )
                    if chi == "regionale":
                        riga, colonna = (int(v) // 4 for v in t["token_pdi_regionale"])
                        x, y, w, h = posti[0]
                        s.scatola(
                            x + colonna * w / 26,
                            y + riga * h / 17,
                            w / 26,
                            h / 17,
                            bordo=ACCENTO,
                            spessore=2,
                            z=8,
                        )
                        s.testo(
                            UTILE + MARGINE,
                            648,
                            "red box: the query",
                            pt=11,
                            colore=ACCENTO,
                            ha="right",
                        )
                    s.testo(
                        MARGINE, 648, "Where this head's attention goes", pt=11.5, peso="semibold"
                    )
                    nomi = ("regional, pooled", "regional near INCA", "INCA", "global")
                    for indice, (nome, quota) in enumerate(zip(nomi, quote, strict=True)):
                        y = 678 + 32 * indice
                        s.testo(MARGINE, y, nome, pt=11.5)
                        s.scatola(MARGINE + 170, y - 10, 440, 20, colore=GRIGLIA, bordo="none")
                        s.scatola(
                            MARGINE + 170,
                            y - 10,
                            440 * quota,
                            20,
                            colore=(LAGO, LAGO, GELO, PRUGNA)[indice],
                            bordo="none",
                            z=3,
                        )
                        s.testo(MARGINE + 690, y, f"{100 * quota:.0f}%", pt=11.5, ha="right")
                    s.testo(
                        MARGINE,
                        832,
                        "One softmax over the keys of all grids. It runs in parallel with local attention, on the same x̂.",
                        pt=11.5,
                    )
                    self.scatta("glo", blocco=0, ms=550)

    def rami(self, blocco: int, ms: int, quanti: int = 4) -> None:
        """I quattro passi del blocco sulle tre griglie: rami, SwiGLU e token in uscita."""
        t = self.t
        spostate = "shifted by 4 tokens" if blocco % 2 else "not shifted"
        colonne = (
            ("locale", "‖local(x̂)‖", FREDDO),
            ("globale", "‖global(x̂)‖", FREDDO),
            ("ffn", "‖SwiGLU(x̂)‖", FREDDO),
            ("token", "tokens out", None),
        )
        h = 136
        larghi = {n: h * t[f"forma_ingresso_{n}"][2] / t[f"forma_ingresso_{n}"][1] for n in GRIGLIE}
        for k in range(quanti):
            tappa = min(3, 4 * k // quanti)
            s = self.apri(
                f"Block {blocco + 1} of 4 on the three grids",
                "x ← x + local(x̂) + global(x̂)      x ← x + SwiGLU(x̂)",
                f"Local windows {spostate} · darker = larger update of that token",
            )
            x = MARGINE
            for nome in GRIGLIE:
                s.testo(x, 112, NOMI[nome], pt=11.5, colore=COLORI[nome], peso="semibold")
                x += larghi[nome] + 12
            for indice, (ramo, etichetta, tavola) in enumerate(colonne):
                # I due rami di attenzione sono paralleli: compaiono insieme.
                visibile = indice <= max(1, tappa)
                y = 134 + indice * (h + 29)
                s.testo(MARGINE, y + 2, etichetta, pt=11.5, peso="semibold")
                x = MARGINE
                for nome in GRIGLIE:
                    if ramo == "token":
                        dati = t[f"token{blocco}_{nome}"]
                        vuoto = np.ones_like(dati)
                    else:
                        dati = normale(t[f"norma_{ramo}{blocco}_{nome}"])
                        vuoto = np.zeros_like(dati)
                    s.mappa(dati if visibile else vuoto, x, y + 15, larghi[nome], h, scala=tavola)
                    x += larghi[nome] + 12
            s.testo(
                MARGINE,
                818,
                "Same weights for all grids: they differ only in their tokens and positions.",
                pt=11.5,
            )
            if blocco == 3:
                s.testo(
                    MARGINE,
                    844,
                    "The global tokens end here: only regional and INCA tokens have an output head.",
                    pt=11.5,
                )
            attiva = "som" if tappa < 2 else "ffn"
            self.scatta(attiva, blocco=blocco, ms=ms)

    def teste(self) -> None:
        t = self.t
        differenza = t["uscita_t2m_c"] - t["ancora_t2m_c"]
        c, ci = int(t["uscita_canali_regionale"]), int(t["uscita_canali_inca"])
        largo = (UTILE - 24) / 3
        alto = largo * 261 / 401
        for tappa in range(4):
            s = self.apri(
                "Output heads and diurnal anchor",
                f"256 → {c} × 16 → pixel shuffle → {c} × 261 × 401      256 → {ci} × 16 → {ci} × 172 × 203",
                f"{c} = 14 numbers × 20 lead times · {ci} = 4 variables × (mean, log σ²) × 20",
            )
            y = 146
            s.testo(
                MARGINE,
                y - 14,
                "Temperature at +36 h, regional grid",
                pt=11.5,
                peso="semibold",
                colore=LAGO,
            )
            for indice, (dati, limiti, etichetta) in enumerate(
                (
                    (differenza, (-12, 12), "change from the head (±12 °C)"),
                    (t["ancora_t2m_c"], (-32, 32), "+ anchor: same hour, last day"),
                    (t["uscita_t2m_c"], (-32, 32), "= forecast mean (±32 °C)"),
                )
            ):
                x = MARGINE + indice * (largo + 12)
                parziale = dati if indice <= tappa else np.full(dati.shape, np.nan)
                s.mappa(parziale, x, y, largo, alto, scala=TEMPERATURA, limiti=limiti)
                s.testo(x, y + alto + 16, etichetta, pt=11, colore=TESTO_TENUE)
            y = 382
            errore = float(np.nanmean(np.abs(t["inca_uscita_t2m_c"] - t["inca_vero_t2m_c"])))
            s.testo(
                MARGINE,
                y - 14,
                "Temperature at +36 h, 1 km head",
                pt=11.5,
                peso="semibold",
                colore=GELO,
            )
            w = (UTILE - 20) / 2
            h = w * 172 / 203
            limiti = (-14, 9)
            for indice, (dati, etichetta) in enumerate(
                (
                    (t["inca_uscita_t2m_c"], "forecast mean (with its own anchor)"),
                    (t["inca_vero_t2m_c"], "INCA analysis, the target"),
                )
            ):
                x = MARGINE + indice * (w + 20)
                parziale = dati if tappa == 3 else np.full(dati.shape, np.nan)
                s.mappa(parziale, x, y, w, h, scala=TEMPERATURA, limiti=limiti)
                s.testo(x, y + h + 16, etichetta, pt=11, colore=TESTO_TENUE)
            if tappa == 3:
                s.testo(
                    MARGINE,
                    y + h + 50,
                    f"Mean absolute error of this window at +36 h: {errore:.1f} °C at 1 km, {float(np.abs(t['uscita_t2m_c'] - t['vero_t2m_c']).mean()):.1f} °C on the regional grid.",
                    pt=11.5,
                )
            self.scatta("testa" if tappa == 0 else "anc", ms=2200 if tappa == 3 else 900)

    def contributi(self) -> list[tuple[str, float, str]]:
        """Quanto ogni termine pesa nella perdita; deve ridare i totali della traccia."""
        t, p = self.t, self.pesi_perdita
        valori = dict(zip(t["perdita_nomi"].tolist(), t["perdita_valori"].tolist(), strict=True))
        gaussiane = {
            n: p.gaussian * p.gaussian_per_target.get(n, 1.0) * valori[f"{n}_crps"]
            for n in ("t2m", "tcc", "u10", "v10")
        }
        soglie = p.snow_thresholds * sum(v for n, v in valori.items() if n.startswith("sf_soglia"))
        chilometro = p.innesto * float(
            np.mean(
                [
                    p.innesto_per_target.get(n, 1.0) * valori[f"innesto_{n}"]
                    for n in t["inca_bersagli"].tolist()
                ]
            )
        )
        voci = [
            ("temperature, CRPS", gaussiane["t2m"], LAGO),
            ("cloud cover, censored CRPS", gaussiane["tcc"], LAGO),
            ("wind u and v, CRPS", gaussiane["u10"] + gaussiane["v10"], LAGO),
            ("rain yes/no, cross-entropy", p.precip_occurrence * valori["tp_occurrence"], PRUGNA),
            ("rain amount, Huber", p.precip_amount * valori["tp_amount"], PRUGNA),
            (
                "snow share and 24 h thresholds",
                p.snow_fraction * valori["sf_fraction"] + soglie,
                PRUGNA,
            ),
            ("1 km outputs, CRPS", chilometro, GELO),
        ]
        somma = sum(v for _, v, _ in voci)
        if abs(somma - float(t["perdita_totale"])) > 2e-3:
            raise SystemExit(
                f"i termini danno {somma:.4f}, la perdita e' {float(t['perdita_totale']):.4f}"
            )
        return voci

    def perdita(self) -> None:
        t = self.t
        media, sigma, vero = t["cella_t2m_media"], t["cella_t2m_sigma"], t["cella_t2m_vero"]
        voci = self.contributi()
        ore = 6 * np.arange(1, 21)
        x0, largo = MARGINE + 46, UTILE - 56
        basso, alto = (
            float((media - 2 * sigma).min()) - 1,
            float(max((media + 2 * sigma).max(), vero.max())) + 1,
        )
        y0, h = 126, 210

        z0 = float(min((media - 3 * sigma).min(), vero.min() - 1))
        z1 = float(max((media + 3 * sigma).max(), vero.max() + 1))

        def px(ora):
            return x0 + largo * (np.asarray(ora) - 3) / 120

        def py(gradi):
            return y0 + h * (alto - np.asarray(gradi)) / (alto - basso)

        for k in range(20):
            s = self.apri(
                "Loss",
                "CRPS(F, y) = ∫ (F(z) − 1[z ≥ y])² dz      in closed form for a Gaussian",
                "It rewards a mean close to the truth and an honest spread · 2 m temperature, the median-error cell",
            )
            s.scatola(x0, y0, largo, h, colore=PANNELLO, z=1)
            for gradi in range(math.ceil(basso / 10) * 10, int(alto) + 1, 10):
                s.linea([x0, x0 + largo], [py(gradi)] * 2, GRIGLIA, 1, z=2)
                s.testo(
                    x0 - 8, float(py(gradi)), f"{gradi}°", pt=10.5, ha="right", colore=TESTO_TENUE
                )
            s.asse.fill_between(
                px(ore),
                py(media - sigma),
                py(media + sigma),
                color=LAGO,
                alpha=0.22,
                linewidth=0,
                zorder=3,
            )
            s.linea(px(ore), py(media), LAGO, 2.4)
            s.linea(px(ore), py(vero), TESTO, 2.0)
            s.linea([px(ore[k])] * 2, [y0, y0 + h], ACCENTO, 2)
            for giorno in range(1, 6):
                s.testo(
                    float(px(24 * giorno - 9)),
                    y0 + h + 15,
                    f"day {giorno}",
                    pt=10.5,
                    ha="center",
                    colore=TESTO_TENUE,
                )
            for dx, etichetta, colore in (
                (8, "forecast mean ± 1 σ", LAGO),
                (190, "ERA5, the target", TESTO),
            ):
                s.testo(x0 + dx, y0 - 14, etichetta, pt=11, colore=colore, peso="semibold")
            y1, h1, w1 = 402, 170, 330
            m, d, v = float(media[k]), float(sigma[k]), float(vero[k])
            z = np.linspace(z0, z1, 480)
            curva = np.array([ripartizione((a - m) / d) for a in z])
            gradino = (z >= v).astype(float)
            xs, giu = MARGINE + w1 * (z - z0) / (z1 - z0), y1 + h1
            s.scatola(MARGINE, y1, w1, h1, colore=PANNELLO, z=1)
            s.asse.fill_between(
                xs,
                giu,
                giu - h1 * (curva - gradino) ** 2,
                color=ACCENTO,
                alpha=0.3,
                linewidth=0,
                zorder=3,
            )
            s.linea(xs, giu - h1 * curva, LAGO, 2.4)
            s.linea(xs, giu - h1 * gradino, TESTO, 2)
            s.testo(
                MARGINE,
                y1 - 14,
                "at the red line: F, step at y; red area = CRPS",
                pt=11.5,
                peso="semibold",
            )
            s.testo(MARGINE + 366, y1 - 14, "CRPS at each lead time (°C)", pt=11.5, peso="semibold")
            tutti = []
            for a, b, c in zip(media, sigma, vero, strict=True):
                r = float((c - a) / b)
                tutti.append(
                    float(b)
                    * (
                        r * (2 * ripartizione(r) - 1)
                        + 2 * math.exp(-0.5 * r * r) / math.sqrt(2 * math.pi)
                        - 1 / math.sqrt(math.pi)
                    )
                )
            passo = (UTILE - 366) / 20
            for indice, valore in enumerate(tutti):
                lungo = h1 * valore / max(tutti)
                s.scatola(
                    MARGINE + 366 + indice * passo,
                    giu - lungo,
                    passo - 3,
                    lungo,
                    colore=ACCENTO if indice == k else GRIGIO_MEDIO,
                    bordo="none",
                )
            s.testo(
                MARGINE,
                612,
                f"Terms of the loss on this window: L = {float(t['perdita_totale']):.2f}",
                pt=11.5,
                peso="semibold",
            )
            massimo = max(v for _, v, _ in voci)
            for indice, (etichetta, valore, colore) in enumerate(voci):
                y = 640 + 28 * indice
                s.testo(MARGINE, y, etichetta, pt=11)
                lungo = 360 * valore / massimo
                s.scatola(MARGINE + 256, y - 9, lungo, 18, colore=colore, bordo="none")
                s.testo(UTILE + MARGINE, y, f"{valore:.2f}", pt=11, ha="right")
            s.testo(
                MARGINE,
                848,
                "Averaged over cells by area, with extra weight on the Dolomites.",
                pt=11,
                colore=TESTO_TENUE,
            )
            self.scatta("perd", ms=300)

    def indietro(self) -> None:
        t = self.t
        gradienti = dict(
            zip(t["parametri_nomi"].tolist(), t["parametri_gradienti"].tolist(), strict=True)
        )

        def norma(*prefissi: str) -> float:
            return math.sqrt(sum(v * v for n, v in gradienti.items() if n.startswith(prefissi)))

        moduli = [
            ("heads", norma("head", "innesto.testa", "output_norm")),
            *[(f"block {n + 1}", norma(f"blocks.{n}.")) for n in (3, 2, 1, 0)],
            ("stations", norma("stazioni_puntuali")),
            (
                "patches",
                norma("patch_embed", "innesto.embed", "innesto.risoluzione", "griglia_globale"),
            ),
            ("mixer", norma("temporal_mixer")),
        ]
        tappe = [
            ("gradiente_token3", "after block 4", 3, 1),
            ("gradiente_token2", "after block 3", 3, 2),
            ("gradiente_token1", "after block 2", 2, 3),
            ("gradiente_token0", "after block 1", 1, 4),
            ("gradiente_token_ingresso", "before block 1", 0, 6),
            ("gradiente_ingresso", "at the inputs", -1, 8),
        ]
        massimo = max(v for _, v in moduli)
        for prefisso, dove, blocco, accesi in tappe:
            for _ in range(1):
                s = self.apri(
                    f"Backward pass: gradient {dove}",
                    "‖∂L/∂x‖ for every token" if blocco >= 0 else "‖∂L/∂x‖ for every input cell",
                    "Chain rule, last layer to first · each map has its own colour scale",
                )
                y = 124
                for nome, w, h in (
                    ("regionale", 440, 270),
                    ("inca", 230, 190),
                    ("globale", 330, 165),
                ):
                    dati = normale(t[f"{prefisso}_{nome}"]) ** 0.6
                    s.testo(MARGINE, y, NOMI[nome], pt=11.5, peso="semibold", colore=COLORI[nome])
                    s.mappa(dati, MARGINE, y + 14, w, h, scala=CALORE)
                    if nome == "globale" and blocco == 3 and accesi == 1:
                        s.testo(
                            MARGINE + 344, y + 50, "0: no head reads", pt=11, colore=TESTO_TENUE
                        )
                        s.testo(
                            MARGINE + 344,
                            y + 70,
                            "the last global tokens",
                            pt=11,
                            colore=TESTO_TENUE,
                        )
                    y += h + 42
                x = MARGINE + 480
                s.testo(x, 124, "gradient of the weights", pt=11.5, peso="semibold")
                for indice, (etichetta, valore) in enumerate(moduli):
                    yy = 156 + 32 * indice
                    s.testo(x, yy, etichetta, pt=11)
                    if indice < accesi:
                        s.scatola(
                            x + 80, yy - 9, 90 * valore / massimo, 18, colore=ACCENTO, bordo="none"
                        )
                        s.testo(UTILE + MARGINE, yy, f"{valore:.2f}", pt=11, ha="right")
                self.scatta("ind", blocco=blocco, indietro=True, ms=900)

    def aggiornamento(self) -> None:
        t = self.t
        norma, taglio = float(t["norma_gradiente"]), float(t["taglio_gradiente"])
        fattore = min(1.0, taglio / norma)
        prima, dopo = t["muon_prima"], t["muon_dopo"]
        for k in range(3):
            s = self.apri(
                "Update of the weights",
                "g ← g · min(1, 1/‖g‖)      Muon: U Σ Vᵀ → ≈ U Vᵀ (Newton-Schulz)      AdamW",
                "Muon, on the momentum of g: block matrices, head by head. AdamW: all the rest",
            )
            s.testo(
                MARGINE,
                124,
                "1. Clipping: the whole gradient is multiplied by one number",
                pt=12,
                peso="semibold",
            )
            corrente = norma * fattore
            s.scatola(MARGINE, 144, 560, 30, colore=GRIGLIA, bordo="none")
            s.scatola(MARGINE, 144, 560 * corrente / norma, 30, colore=ACCENTO, bordo="none", z=3)
            limite = MARGINE + 560 * min(taglio, norma) / norma
            s.linea([limite, limite], [138, 180], TESTO, 2)
            s.testo(limite + 8, 192, f"‖g‖ limit {taglio:g}", pt=11, colore=TESTO_TENUE)
            s.testo(UTILE + MARGINE, 159, f"‖g‖ {norma:.2f} → {corrente:.2f}", pt=11.5, ha="right")
            s.testo(
                MARGINE,
                240,
                "2. Newton-Schulz on one real gradient (SwiGLU, block 4): singular values",
                pt=12,
                peso="semibold",
            )
            x0, y0, w, h = MARGINE + 40, 262, UTILE - 50, 270
            s.scatola(x0, y0, w, h, colore=PANNELLO, z=1)
            cima = 1.05 * max(float(dopo.max()), float(prima.max()))
            for valore in (0.0, 0.5, 1.0):
                y = y0 + h * (1 - valore / cima)
                s.linea([x0, x0 + w], [y, y], GRIGLIA, 1, z=2)
                s.testo(x0 - 6, y, f"{valore:g}", pt=10.5, ha="right", colore=TESTO_TENUE)
            asse = x0 + w * (np.arange(len(prima)) + 0.5) / len(prima)
            s.linea(asse, y0 + h * (1 - prima / cima), ACCENTO, 2.4)
            if k >= 1:
                s.linea(asse, y0 + h * (1 - dopo / cima), LAGO, 2.4)
            s.scatola(MARGINE + 40, y0 + h + 12, 12, 12, colore=ACCENTO, bordo="none")
            s.testo(
                MARGINE + 60,
                y0 + h + 18,
                "before: a few directions dominate",
                pt=11,
                colore=TESTO_TENUE,
            )
            s.scatola(MARGINE + 350, y0 + h + 12, 12, 12, colore=LAGO, bordo="none")
            s.testo(
                MARGINE + 370,
                y0 + h + 18,
                "after Newton-Schulz: much more even",
                pt=11,
                colore=TESTO_TENUE,
            )
            s.testo(
                MARGINE,
                606,
                "3. Weight average: the forecasts use w̄, not w",
                pt=12,
                peso="semibold",
            )
            s.testo(MARGINE, 632, "w̄ ← 0.999 w̄ + 0.001 w after every step", pt=12.5, colore=LAGO)
            s.testo(
                MARGINE,
                662,
                "share of each past step in w̄, last 3,000 steps",
                pt=11,
                colore=TESTO_TENUE,
            )
            passi = np.arange(3000)
            quota = 0.999**passi
            fino = len(passi) if k == 2 else 0
            xs = MARGINE + UTILE * (1 - passi / 3000)
            s.asse.fill_between(
                xs[:fino],
                800,
                800 - 118 * quota[:fino],
                color=LAGO,
                alpha=0.35,
                linewidth=0,
                zorder=3,
            )
            s.linea([MARGINE, MARGINE + UTILE], [800, 800], GRIGIO_CHIARO, 1)
            s.testo(UTILE + MARGINE, 816, "now", pt=11, ha="right", colore=TESTO_TENUE)
            s.testo(MARGINE, 848, "One epoch: 1,024 of these steps, batch size 1.", pt=11.5)
            self.scatta("agg", indietro=True, ms=1300 if k < 2 else 3500)

    def costruisci(self) -> None:
        self.ingressi()
        self.miscelatore()
        self.patch()
        self.stazioni()
        self.norma()
        self.locale()
        self.globale()
        self.rami(0, 700)
        for blocco in (1, 2, 3):
            self.rami(blocco, 550)
        self.teste()
        self.perdita()
        self.indietro()
        self.aggiornamento()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--progetto", type=Path, default=RADICE, help="cartella con datasets/")
    parser.add_argument("--config", type=Path, default=Path("configs/h_6h_5g_globale_crps.yaml"))
    parser.add_argument(
        "--anteprime", type=Path, default=None, help="cartella dei PNG di controllo, senza GIF"
    )
    parser.add_argument("--nome", default="passo_tecnico.gif")
    args = parser.parse_args()
    # Segoe UI non ha il prodotto elemento per elemento.
    rcParams["font.family"] = [imposta_carattere(), "Segoe UI Symbol", "DejaVu Sans"]
    config = Config.load(args.config, project_root=args.progetto)
    with np.load(
        args.progetto / "datasets/presentazione/traccia_tre_griglie.npz", allow_pickle=False
    ) as dati:
        traccia = {nome: dati[nome] for nome in dati.files}
    animazione = Animazione(traccia, config)
    if args.anteprime:
        from PIL import Image

        args.anteprime.mkdir(parents=True, exist_ok=True)
        scatta = animazione.scatta
        conta = {"n": 0}

        def solo_alcuni(attiva, **altro):
            conta["n"] += 1
            if conta["n"] % 13 == 0:
                scatta(attiva, **altro)
                Image.fromarray(animazione.fotogrammi.pop()).save(
                    args.anteprime / f"{conta['n']:03d}_{attiva}.png"
                )

        animazione.scatta = solo_alcuni
        animazione.costruisci()
        print(f"{conta['n']} fotogrammi in tutto")
        return
    animazione.costruisci()
    zona = (LARGO_STRATI, 95, LARGHEZZA, ALTEZZA)
    percorso = salva_gif(
        animazione.fotogrammi,
        args.nome,
        animazione.durate,
        colori=200,
        tolleranza=2,
        zone_retinate=(zona,),
    )
    print(
        f"{percorso}: {len(animazione.durate)} fotogrammi, {sum(animazione.durate) / 1000:.0f} s, {percorso.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
