"""GIF dell'architettura di WindowGist: forward e backward reali della finale, passo per passo.

Disegna ogni componente di `WindowGistNet` (`src/dwf/models/window_gist/`) con i suoi numeri
reali e anima solo il funzionamento: impulso del forward (verde lago) dall'ingresso alla loss,
impulso del backward (rosa enrosadira) a ritroso fino agli ingressi, poi clipping, CMuon, AdamW e
media esponenziale. Le scritte sono ferme; cambiano solo mappe, evidenziazioni e barre. Le
mappe vengono da `traccia_rete.py`: tensori, pesi d'attenzione del token di Vigo e gradienti
di un vero passo sulla finestra di validazione scelta.

INCA, la fonte di dati a 1 km, ha due righe proprie (l'ingresso dopo l'attenzione sulle
stazioni, le uscite a 1 km dopo le uscite) e un riquadro con la previsione a 1 km contro INCA: i
loro numeri vengono dalla traccia della versione con INCA (`--traccia-inca`), tutto il resto dalla
rete congelata. Quando il tensore corrente passa dalla griglia intera a INCA, e ritorno, la vista
zooma: il riquadro INCA, nella sua posizione vera sulla griglia da 0,25 gradi (bordi dalle
coordinate dello store INCA, `--store-inca`), si allarga fino a riempire il pannello mentre la
mappa sfuma in quella a 1 km. Allo stesso modo la finestra 8x8 del token di Vigo vola sulla
mappa dell'attenzione locale.

Uso:
    python scripts/presentazione/traccia_rete.py
    python scripts/presentazione/traccia_rete.py --config configs/h_6h_5g_innesto.yaml
    python scripts/presentazione/gif_architettura.py
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    BORDO,
    CARTELLA_MEDIA,
    COLORI_DI_MARCA,
    GELO,
    GRIGIO_MEDIO,
    GRIGLIA,
    LAGO,
    LARICE,
    PANNELLO,
    PANNELLO_SCURO,
    PINO,
    PROJECT_ROOT,
    PRUGNA,
    SFONDO,
    TEMPERATURA,
    TESTO,
    TESTO_TENUE,
    VIGO,
    figura,
    immagine_della_figura,
    imposta_carattere,
)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox, TransformedBbox
from PIL import Image

from dwf.data.features import STAZIONE_DESCRITTORI, STAZIONE_GEOMETRIA

LARGHEZZA, ALTEZZA = 960, 1164
TRACCIA = PROJECT_ROOT / "datasets" / "presentazione" / "traccia_rete.npz"
TRACCIA_INCA = PROJECT_ROOT / "datasets" / "presentazione" / "traccia_rete_inca.npz"
STORE_INCA = PROJECT_ROOT / "datasets" / "inca_vigo_6h.zarr"
NOME_GIF = "07_architettura.gif"
# Griglia ERA5 del dominio: centro della prima cella a 75 N e 40 W, passo 0,25 gradi.
NORD_GRIGLIA, OVEST_GRIGLIA, PASSO_GRIGLIA = 75.0, -40.0, 0.25
# Variabili INCA come compaiono nelle scritte.
NOMI_INCA = {"t2m": "T", "td2m": "dew point", "u10": "wind u", "v10": "v", "gl": "global radiation"}
AVANTI, INDIETRO, EVIDENZA = LAGO, ACCENTO, LARICE
# Sul fondo chiaro i valori bassi spariscono nel fondo e quelli alti prendono il colore pieno.
CALORE = LinearSegmentedColormap.from_list("calore", [SFONDO, "#F6C3B8", ACCENTO, ACCENTO_SCURO])
FREDDO = LinearSegmentedColormap.from_list("freddo", [SFONDO, "#BCDDDA", LAGO, "#0A4744"])
COLORI_GRUPPI = {
    "state": LAGO,
    "tendency": "#4FA39E",
    "wind_speed": "#97CBC7",
    "imerg": "#4F6BC9",
    "imerg_disponibile": "#9AA9E2",
    "nuvole_satellite": "#7C858F",
    "nuvole_disponibile": "#B8BFC7",
    "neve_satellite": GELO,
    "static": PINO,
    "topography": "#8DB79A",
    "latitude": PRUGNA,
    "longitude": PRUGNA,
    "solar": LARICE,
    "time": ACCENTO,
}
# Impaginazione in pixel: tappe a sinistra, pannelli a destra, stessa altezza utile.
ALTO, BASSO = 1100.0, 10.0
X_FLUSSO = 20.0
X_RIGHE, LARGO_RIGHE = 32.0, 514.0
X_BARRE, LARGO_BARRE, ALTO_BARRE = 553.0, 12.0, 40.0
X_PANNELLI, LARGO_PANNELLI, MARGINE, SPAZIO_PANNELLI = 576.0, 374.0, 10.0, 7.0
TITOLO_RIGA, TESTO_RIGA, PASSO_RIGA = 13.5, 11.5, 17.0
TITOLO_PANNELLO, TESTO_PANNELLO, ETICHETTA = 12.5, 10.5, 10.0
# Mappa delle stazioni (gradi): proporzioni vicine a quelle vere attorno a 48 N.
OVEST_STAZIONI, EST_STAZIONI, SUD_STAZIONI, NORD_STAZIONI = 4.5, 18.0, 44.0, 52.5
# Ritmo: millisecondi per fotogramma, pausa in fondo a ogni tappa, fermo finale.
DURATA_MS, PAUSA_TAPPA_MS, FERMO_FINALE_MS = 80, 200, 3000
# Fotogrammi dello zoom, della pausa su INCA, del volo della finestra di Vigo; passo del blocco
# in cui la vista passa dai token in ingresso a quelli in uscita.
FOTOGRAMMI_ZOOM, TENUTA_INCA, VOLO_FINESTRA, CAMBIO_BLOCCO = 10, 3, 5, 8
COLORI_GIF = 238
# Tappe in cui il tensore corrente zooma: +1 dalla griglia intera a INCA, -1 il ritorno.
ZOOM_TAPPE = {
    ("avanti", "inca"): 1,
    ("avanti", "blocco0"): -1,
    ("avanti", "uscite_1km"): 1,
    ("avanti", "perdita"): -1,
    ("indietro", "uscite_1km"): 1,
    ("indietro", "uscite"): -1,
    ("indietro", "inca"): 1,
    ("indietro", "stazioni"): -1,
}
# (fase, tappa, fotogrammi).
SEQUENZA = (
    ("fermo", "", 4),
    ("avanti", "ingressi", 8),
    ("avanti", "stazioni_token", 6),
    ("avanti", "mixer", 6),
    ("avanti", "patch", 12),
    ("avanti", "stazioni", 10),
    ("avanti", "inca", FOTOGRAMMI_ZOOM + TENUTA_INCA + 6),
    ("avanti", "blocco0", FOTOGRAMMI_ZOOM + 12),
    ("avanti", "blocco1", 12),
    ("avanti", "blocco2", 12),
    ("avanti", "blocco3", 12),
    ("avanti", "testa", 7),
    ("avanti", "ancora", 6),
    ("avanti", "uscite", 10),
    ("avanti", "uscite_1km", FOTOGRAMMI_ZOOM + 5),
    ("avanti", "perdita", FOTOGRAMMI_ZOOM + 4),
    ("indietro", "uscite_1km", FOTOGRAMMI_ZOOM + 3),
    ("indietro", "uscite", FOTOGRAMMI_ZOOM + 2),
    ("indietro", "ancora", 4),
    ("indietro", "testa", 7),
    ("indietro", "blocco3", 7),
    ("indietro", "blocco2", 7),
    ("indietro", "blocco1", 7),
    ("indietro", "blocco0", 7),
    ("indietro", "inca", FOTOGRAMMI_ZOOM + 3),
    ("indietro", "stazioni", FOTOGRAMMI_ZOOM + 2),
    ("indietro", "patch", 7),
    ("indietro", "mixer", 5),
    ("indietro", "ingressi", 8),
    ("aggiorna", "aggiornamento", 28),
    ("fermo_finale", "", 6),
)


class Scena:
    """Asse in pixel con primitive di disegno; restituisce gli oggetti da animare."""

    def __init__(self) -> None:
        self.fig = figura(LARGHEZZA, ALTEZZA)
        self.asse = self.fig.add_axes((0, 0, 1, 1))
        self.asse.set_axis_off()
        self.asse.set_xlim(0, LARGHEZZA)
        self.asse.set_ylim(0, ALTEZZA)

    def testo(
        self, x, y, contenuto, *, dimensione=TESTO_RIGA, colore=TESTO, peso="normal", **altro
    ):
        return self.asse.text(
            x,
            y,
            contenuto,
            fontsize=dimensione,
            color=colore,
            fontweight=peso,
            va=altro.pop("va", "center"),
            ha=altro.pop("ha", "left"),
            **altro,
        )

    def larghezza(self, testo) -> float:
        """Larghezza in pixel di un testo sulla tela."""
        return testo.get_window_extent(self.fig.canvas.get_renderer()).width

    def riquadro(
        self, x, y, larghezza, altezza, *, colore=PANNELLO, bordo=TESTO_TENUE, spessore=0.8
    ):
        patch = FancyBboxPatch(
            (x, y),
            larghezza,
            altezza,
            boxstyle="round,pad=0,rounding_size=6",
            facecolor=colore,
            edgecolor=bordo,
            linewidth=spessore,
            zorder=2,
        )
        self.asse.add_patch(patch)
        return patch

    def casella(self, x, y, larghezza, altezza) -> None:
        """Fondo chiaro dove arrivera' una mappa: il pannello non sembra vuoto prima del suo turno."""
        self.asse.add_patch(
            Rectangle(
                (x, y),
                larghezza,
                altezza,
                facecolor=PANNELLO,
                edgecolor=BORDO,
                linewidth=0.6,
                zorder=2.5,
            )
        )

    def immagine(self, dati, x, y, larghezza, altezza, **altro):
        return self.asse.imshow(
            dati,
            extent=(x, x + larghezza, y, y + altezza),
            origin="upper",
            aspect="auto",
            zorder=altro.pop("zorder", 3),
            **altro,
        )

    def etichetta_su_mappa(self, x, y, contenuto) -> None:
        """Scritta nell'angolo in alto a sinistra di una mappa, su un fondo chiaro."""
        self.testo(
            x + 4,
            y - 9,
            contenuto,
            dimensione=ETICHETTA,
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": SFONDO,
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )


def media_teste(pesi: np.ndarray) -> np.ndarray:
    return pesi.mean(axis=0)


def normalizza(mappa: np.ndarray, quantile: float = 0.995) -> np.ndarray:
    mappa = np.nan_to_num(np.asarray(mappa, dtype=np.float32))
    alto = np.quantile(mappa, quantile)
    basso = np.quantile(mappa, 0.005)
    return np.clip((mappa - basso) / max(alto - basso, 1e-12), 0, 1)


def sigmoide(valori: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(valori, dtype=np.float32)))


def morbido(frazione: float) -> float:
    """Da 0 a 1 accelerando e rallentando (mezzo coseno)."""
    return 0.5 - 0.5 * math.cos(math.pi * min(max(frazione, 0.0), 1.0))


def liscio(valore: float) -> float:
    """Gradino morbido: 0 sotto 0, 1 sopra 1."""
    valore = min(max(valore, 0.0), 1.0)
    return valore * valore * (3.0 - 2.0 * valore)


def a_colori(mappa: np.ndarray, tavolozza) -> np.ndarray:
    return tavolozza(np.clip(mappa, 0.0, 1.0))[..., :3].astype(np.float32)


def sulla_griglia(mappa: np.ndarray, forma: tuple[int, int]) -> np.ndarray:
    """Ripete i pixel di una mappa piu' grossa (token, mezza risoluzione) fino alla forma della griglia."""
    passo = -(-forma[0] // mappa.shape[0])
    grande = np.repeat(np.repeat(np.asarray(mappa, dtype=np.float32), passo, axis=0), passo, axis=1)
    return grande[: forma[0], : forma[1]]


def strisce(sopra: np.ndarray, sotto: np.ndarray, righe: int) -> np.ndarray:
    """Le prime `righe` righe da `sopra`, le altre da `sotto`: una mappa che ne copre un'altra dall'alto."""
    unione = sotto.copy()
    unione[:righe] = sopra[:righe]
    return unione


def celle(lat: float, lon: float) -> tuple[float, float]:
    """Riga e colonna continue sulla griglia ERA5 (0 = bordo nord e bordo ovest della prima cella)."""
    return (NORD_GRIGLIA - lat) / PASSO_GRIGLIA + 0.5, (lon - OVEST_GRIGLIA) / PASSO_GRIGLIA + 0.5


def riquadro_inca(percorso: Path, forma: tuple[int, int]) -> tuple[float, float, float, float]:
    """Righe nord e sud, colonne ovest ed est del riquadro INCA sulla griglia ERA5, bordi esterni."""
    if not percorso.exists():
        raise SystemExit(f"store INCA assente: {percorso}")
    store = xr.open_zarr(percorso, consolidated=None)
    lat = store["lat"].values.astype(np.float64)
    lon = store["lon"].values.astype(np.float64)
    if lat.shape != forma:
        raise SystemExit(f"lo store INCA ha {lat.shape} pixel, la traccia {forma}")
    # Il bordo esterno sta mezzo pixel oltre i centri dei pixel di bordo.
    mezzo_lat = 0.5 * float(np.median(np.abs(np.diff(lat, axis=0))))
    mezzo_lon = 0.5 * float(np.median(np.abs(np.diff(lon, axis=1))))
    riga_nord, colonna_ovest = celle(lat.max() + mezzo_lat, lon.min() - mezzo_lon)
    riga_sud, colonna_est = celle(lat.min() - mezzo_lat, lon.max() + mezzo_lon)
    return riga_nord, riga_sud, colonna_ovest, colonna_est


def traccia_inca(percorso: Path, t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """La traccia della versione con INCA: stessa finestra e stessa griglia da 28 km della congelata."""
    if not percorso.exists():
        raise SystemExit(
            f"traccia INCA assente: {percorso}; crearla con\n"
            "  python scripts/presentazione/traccia_rete.py --config configs/h_6h_5g_innesto.yaml"
        )
    ti = dict(np.load(percorso, allow_pickle=False))
    if "inca_canali" not in ti:
        raise SystemExit(f"{percorso} non ha le chiavi inca_*: non e' la traccia con INCA")
    if str(ti["ultimo_ingresso"]) != str(t["ultimo_ingresso"]):
        raise SystemExit(
            f"finestre diverse: congelata {t['ultimo_ingresso']}, con INCA {ti['ultimo_ingresso']}"
        )
    aggiunti = sum(
        int(numero)
        for modulo, numero in zip(ti["parametri_moduli"], ti["parametri_conteggi"], strict=True)
        if str(modulo).startswith("innesto.")
    )
    if int(ti["parametri_totali"]) - aggiunti != int(t["parametri_totali"]):
        raise SystemExit(
            "la griglia da 28 km della versione con INCA non ha i pesi della congelata"
        )
    return ti


def in_pixel(x: float, y: float, larghezza: float, altezza: float) -> tuple[int, int, int, int]:
    """Rettangolo della tela (y dal basso) in pixel dell'immagine: sinistra, alto, destra, basso."""
    return (
        math.floor(x),
        math.floor(ALTEZZA - y - altezza),
        math.ceil(x + larghezza),
        math.ceil(ALTEZZA - y),
    )


def salva_gif_leggera(
    fotogrammi: list[np.ndarray],
    nome: str,
    durate: list[int],
    zone_mappe: list[tuple[int, int, int, int]],
) -> Path:
    """Come `grafica.salva_gif` (una tavolozza per tutti i fotogrammi, colori di marca riservati),
    ma la tavolozza guarda anche le zone delle mappe, che hanno la retinatura; un pixel che non
    cambia tiene il suo indice, cosi' la retinatura non tremola e nella GIF resta trasparente."""
    larghezza = fotogrammi[0].shape[1]
    campione = list(fotogrammi[:: max(1, len(fotogrammi) // 12)])
    for sinistra, alto, destra, basso in zone_mappe:
        # Ritagli delle mappe in fila, tagliati in righe larghe quanto la tela.
        striscia = np.concatenate([f[alto:basso, sinistra:destra] for f in fotogrammi[::3]], axis=1)
        striscia = np.concatenate([striscia, striscia[:, : -striscia.shape[1] % larghezza]], axis=1)
        campione += np.split(striscia, striscia.shape[1] // larghezza, axis=1)
    mosaico = Image.fromarray(np.concatenate(campione, axis=0))
    # Una voce resta libera per la trasparenza.
    stimati = min(COLORI_GIF, 255 - len(COLORI_DI_MARCA))
    tavolozza = mosaico.quantize(colors=stimati, method=Image.Quantize.MEDIANCUT)
    voci = tavolozza.getpalette()[: 3 * stimati]
    for colore in COLORI_DI_MARCA:
        voci += [int(colore[indice : indice + 2], 16) for indice in (1, 3, 5)]
    voci += [0, 0, 0] * (256 - len(voci) // 3)
    tavolozza.putpalette(voci)
    del campione, mosaico
    # Fotogrammi RGB liberati man mano che diventano a tavolozza.
    fotogrammi.reverse()
    immagini = []
    precedente = indici_precedenti = None
    while fotogrammi:
        fotogramma = fotogrammi.pop()
        indici = np.array(
            Image.fromarray(fotogramma).quantize(palette=tavolozza, dither=Image.Dither.NONE)
        )
        for sinistra, alto, destra, basso in zone_mappe:
            zona = Image.fromarray(np.ascontiguousarray(fotogramma[alto:basso, sinistra:destra]))
            indici[alto:basso, sinistra:destra] = np.asarray(
                zona.quantize(palette=tavolozza, dither=Image.Dither.FLOYDSTEINBERG)
            )
        if precedente is not None:
            indici = np.where(
                np.all(fotogramma == precedente, axis=2), indici_precedenti, indici
            ).astype(np.uint8)
        immagine = Image.fromarray(indici)
        immagine.putpalette(voci)
        immagini.append(immagine)
        precedente, indici_precedenti = fotogramma, indici
    percorso = CARTELLA_MEDIA / nome
    percorso.parent.mkdir(parents=True, exist_ok=True)
    immagini[0].save(
        percorso,
        save_all=True,
        append_images=immagini[1:],
        duration=list(durate),
        loop=0,
        disposal=1,
        optimize=True,
    )
    return percorso


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--traccia", type=Path, default=TRACCIA)
    parser.add_argument("--traccia-inca", type=Path, default=TRACCIA_INCA)
    parser.add_argument("--store-inca", type=Path, default=STORE_INCA)
    args = parser.parse_args()
    imposta_carattere()
    t = dict(np.load(args.traccia, allow_pickle=False))
    ti = traccia_inca(args.traccia_inca, t)
    s = Scena()
    a = s.asse

    # Numeri reali: pesi per modulo e forme dei tensori delle due tracce.
    conteggi = dict(
        zip(map(str, t["parametri_moduli"]), t["parametri_conteggi"].astype(int), strict=True)
    )

    def pesi(prefisso: str) -> int:
        return sum(
            numero
            for modulo, numero in conteggi.items()
            if modulo == prefisso or modulo.startswith(prefisso + ".")
        )

    pesi_blocchi = {pesi(f"blocks.{numero}") for numero in range(4)}
    if len(pesi_blocchi) != 1:
        raise SystemExit(f"pesi diversi fra i blocchi: {sorted(pesi_blocchi)}")
    pesi_blocco = pesi_blocchi.pop()
    gruppi = list(zip(t["gruppi_nomi"], t["gruppi_canali"].astype(int), strict=True))
    canali = sum(numero for _, numero in gruppi)
    per_gruppo = {str(nome): int(numero) for nome, numero in gruppi}
    # Slot d'ingresso dal token di stazione: geometria, descrittori, poi 4 valori per slot.
    tempi, resto_stazione = divmod(
        int(t["stazioni_caratteristiche"]) - len(STAZIONE_GEOMETRIA) - len(STAZIONE_DESCRITTORI), 4
    )
    variabili_stato, resto_stato = divmod(per_gruppo["state"], tempi)
    if resto_stazione or resto_stato:
        raise SystemExit("token di stazione o canali di stato senza la forma attesa")
    righe_griglia, colonne_griglia = (int(valore) for valore in t["uscita_t2m_c"].shape)
    righe_token, colonne_token = (int(valore) for valore in t["token_patch"].shape[:2])
    dim_token, resto_patch = divmod(pesi("patch_embed"), 16 * canali + 1)
    uscite_testa, resto_testa = divmod(pesi("head"), dim_token + 1)
    if resto_patch or resto_testa:
        raise SystemExit("patch embedding o testa senza la forma attesa (4x4 e 1x1 con bias)")
    teste, finestra_locale, _ = t["attenzione_locale0"].shape
    _, righe_globali, colonne_globali = t["attenzione_globale0"].shape
    riga_v, colonna_v = (int(valore) for valore in t["token_vigo"])
    parte_inca = sum(
        int(numero)
        for modulo, numero in zip(ti["parametri_moduli"], ti["parametri_conteggi"], strict=True)
        if str(modulo).startswith("innesto.")
    )
    bersagli_inca = [NOMI_INCA[str(nome)] for nome in ti["inca_bersagli"]]
    canali_inca = int(ti["inca_canali"])
    alto_inca, largo_inca = (int(valore) for valore in ti["inca_forma"])
    righe_inca, colonne_inca = (int(valore) for valore in ti["inca_token_forma"])
    dim_inca, patch_inca = int(ti["inca_token_canali"]), int(ti["inca_patch"])
    passi_uscita = int(ti["inca_uscite_canali"]) // (2 * len(bersagli_inca))
    riga_nord, riga_sud, colonna_ovest, colonna_est = riquadro_inca(
        args.store_inca, (alto_inca, largo_inca)
    )

    # Titolo fisso e legenda, sulla riga del sottotitolo a destra.
    s.testo(
        28,
        1145,
        f"WindowGist \u00b7 {int(t['parametri_totali']):,} weights \u00b7 one real forward and backward pass",
        dimensione=16,
        peso="semibold",
    )
    sottotitolo = s.testo(
        28,
        1120,
        f"frozen model (epoch 45, EMA) \u00b7 ERA5 inputs \u00b7 last input {str(t['ultimo_ingresso']).replace('T', ' ')} UTC",
        dimensione=11,
        colore=TESTO_TENUE,
    )
    destra = X_PANNELLI + LARGO_PANNELLI - MARGINE
    for voce, colore in (("backward, update", INDIETRO), ("forward", AVANTI), ("INCA", GELO)):
        sinistra = destra - s.larghezza(
            s.testo(destra, 1120, voce, dimensione=11, colore=colore, ha="right")
        )
        a.plot([sinistra - 30, sinistra - 6], [1120, 1120], color=colore, linewidth=3)
        destra = sinistra - 46
    # Ogni scritta accanto a un'altra va controllata: la GIF non si guarda fotogramma per fotogramma.
    sovrapposte: list[str] = []
    if 28 + s.larghezza(sottotitolo) > sinistra - 30 - 10:
        sovrapposte.append(f"sottotitolo e legenda: {sottotitolo.get_text()}")

    # Colonna di sinistra: le tappe dall'alto in basso, titolo e al piu' due righe.
    spostamenti = {numero: 0 if numero % 2 == 0 else finestra_locale // 2 for numero in range(4)}
    specifiche = [
        (
            "ingressi",
            f"Input: {canali} channels on the {righe_griglia} \u00d7 {colonne_griglia} grid (0.25\u00b0)",
            [
                f"{variabili_stato} variables \u00d7 {tempi} times (5 days, 6-hourly) = {per_gruppo['state']}; {per_gruppo['tendency']} tendencies;",
                "wind speed; IMERG rain, Meteosat clouds (with availability); snow;",
                f"{per_gruppo['static']} surface constants, {per_gruppo['topography']} terrain descriptors, lat/lon, sun ({per_gruppo['solar']}), time",
            ],
        ),
        (
            "stazioni_token",
            f"Station tokens: {len(t['stazioni_riga_colonna']):,} stations \u00d7 {int(t['stazioni_caratteristiche'])} numbers",
            [
                "position, altitude (station and model grid), network,",
                f"then T and 6-h rain at the {tempi} times, each with its availability",
            ],
        ),
        (
            "mixer",
            f"Temporal mixer: residual 1\u00d71 convolution, {canali} \u2192 {canali}",
            [
                "inside each group: same field, or any two observed times;",
                f"nothing crosses groups \u00b7 {pesi('temporal_mixer'):,} weights before the mask",
            ],
        ),
        (
            "patch",
            f"Patch embedding: 4 \u00d7 4 cells \u2192 one token of {dim_token}",
            [
                f"{righe_token} \u00d7 {colonne_token} = {righe_token * colonne_token:,} tokens (grid padded) \u00b7 {pesi('patch_embed'):,} weights"
            ],
        ),
        (
            "stazioni",
            f"Station cross-attention \u00b7 {pesi('stazioni_puntuali'):,} weights",
            [
                f"every token looks at the stations, less at distant ones ({teste} heads,",
                "own distance scales); no-data stations skipped; a null key = none",
            ],
        ),
        (
            "inca",
            f"INCA 1-km analysis: {canali_inca} channels on {alto_inca} \u00d7 {largo_inca} pixels",
            [
                f"{patch_inca} \u00d7 {patch_inca} patches \u2192 {righe_inca * colonne_inca:,} tokens of {dim_inca}, one every {patch_inca} km",
                "after every block they trade with the nearby tokens of the 28-km grid",
            ],
        ),
        ("blocco0", f"Hybrid attention block 1 \u00b7 {pesi_blocco:,} weights", []),
        *[
            (
                f"blocco{numero}",
                f"Hybrid attention block {numero + 1} \u00b7 {pesi_blocco:,} weights",
                [
                    f"same layers as block 1; windows shifted by {spostamenti[numero]} tokens"
                    if spostamenti[numero]
                    else "same layers as block 1; windows not shifted"
                ],
            )
            for numero in (1, 2, 3)
        ],
        (
            "testa",
            f"Output head: token \u2192 4 \u00d7 4 cells \u00d7 {uscite_testa // 16} numbers",
            [
                f"1\u00d71 convolution {dim_token} \u2192 {uscite_testa:,}, pixel shuffle \u00b7 {pesi('head'):,} weights"
            ],
        ),
        (
            "ancora",
            "Diurnal anchor: + same hour of the last input day",
            ["for T, cloud and wind the network learns only the change"],
        ),
        (
            "uscite",
            f"Outputs: {passi_uscita} lead times, +6 h \u2026 +{6 * passi_uscita} h",
            [
                "T, cloud and wind with their uncertainty, rain probability and",
                "amount, snow fraction, P(24-h snow \u2265 1, 10, 20 mm)",
            ],
        ),
        (
            "uscite_1km",
            f"1-km outputs: {', '.join(bersagli_inca)} \u00d7 {passi_uscita} lead times",
            [
                "own INCA blocks beside the four blocks, then a head at 1 km;",
                f"INCA version, trained apart: +{parte_inca:,} weights, {int(ti['parametri_totali']):,} in all",
            ],
        ),
        (
            "perdita",
            f"Composite loss L = {float(t['perdita_totale']):.3f} on this window",
            [
                "Gaussian NLL for T, cloud and wind, cross-entropy for rain and",
                "snow, Huber for the rain amount; cells by area, +50% near Vigo",
            ],
        ),
        (
            "aggiornamento",
            "Backward and update",
            [
                f"gradients of all {int(t['parametri_totali']) / 1e6:.2f} M weights (red bars, log), clipped to \u2016g\u2016 \u2264 1;",
                "the step: CMuon on block matrices, AdamW on the rest, EMA 0.999",
            ],
        ),
    ]
    # Titolo e una riga 48 px, ogni riga in piu' PASSO_RIGA; l'ingresso ha anche la barra dei canali.
    altezze = [
        70
        if nome == "blocco0"
        else 48 + PASSO_RIGA * (len(righe) - 1) + (11 if nome == "ingressi" else 0)
        for nome, _, righe in specifiche
    ]
    if (ALTO - BASSO - sum(altezze)) / (len(specifiche) - 1) < 4:
        raise SystemExit("troppe righe nella colonna delle tappe: non resta spazio fra le tappe")
    spazio = (ALTO - BASSO - sum(altezze)) / (len(specifiche) - 1)
    tappe: dict[str, tuple[float, float, float, float]] = {}
    riquadri = {}
    oltre: list[str] = []
    cima = ALTO
    for (nome, titolo, righe), altezza in zip(specifiche, altezze, strict=True):
        y = cima - altezza
        riquadri[nome] = s.riquadro(X_RIGHE, y, LARGO_RIGHE, altezza)
        tappe[nome] = (X_RIGHE, y, LARGO_RIGHE, altezza)
        # Le scritte devono stare nella tappa: a destra del titolo dei blocchi resta "<-> INCA".
        limite = LARGO_RIGHE - 24
        scritte = [s.testo(X_RIGHE + 12, cima - 14, titolo, dimensione=TITOLO_RIGA, peso="semibold")]
        for numero, riga in enumerate(righe):
            scritte.append(
                s.testo(X_RIGHE + 12, cima - 33 - PASSO_RIGA * numero, riga, colore=TESTO_TENUE)
            )
        oltre += [
            f"{nome}: {scritta.get_text()} ({s.larghezza(scritta):.0f} px)"
            for numero, scritta in enumerate(scritte)
            if s.larghezza(scritta)
            > limite - (60 if numero == 0 and nome.startswith("blocco") else 0)
        ]
        if nome.startswith("blocco"):
            # Dopo ogni blocco i token della griglia da 28 km e quelli INCA si scambiano informazione.
            s.testo(
                X_RIGHE + LARGO_RIGHE - 10,
                cima - 14,
                "\u2194 INCA",
                dimensione=11,
                colore=GELO,
                ha="right",
            )
        cima = y - spazio
    if oltre:
        raise SystemExit("scritte oltre la loro tappa:\n" + "\n".join(oltre))
    # La barra dei canali dell'ingresso, colorata per gruppo.
    _, y, _, _ = tappe["ingressi"]
    cursore = X_RIGHE + 12
    for nome, numero in gruppi:
        larghezza_gruppo = (LARGO_RIGHE - 24) * numero / canali
        a.add_patch(
            Rectangle(
                (cursore, y + 8),
                larghezza_gruppo,
                7,
                facecolor=COLORI_GRUPPI.get(nome, TESTO),
                edgecolor=SFONDO,
                linewidth=0.4,
                zorder=3,
            )
        )
        cursore += larghezza_gruppo
    # Il primo blocco mostra i suoi strati; gli altri tre sono uguali.
    _, y, _, altezza = tappe["blocco0"]
    celle_blocco = [
        ("RMSNorm", 60),
        (f"local {finestra_locale}\u00d7{finestra_locale}, {teste} heads\nshift 0, gated", 112),
        ("+", 14),
        (f"global: {righe_globali * colonne_globali} keys\n4\u00d74-pooled, gated", 104),
        ("+x", 22),
        (f"RMSNorm, SwiGLU\n{dim_token}\u2192{4 * dim_token}\u2192{dim_token}", 120),
        ("+x", 22),
    ]
    x = X_RIGHE + 12
    for etichetta, larghezza in celle_blocco:
        semplice = etichetta in ("+", "+x")
        if not semplice:
            s.riquadro(x, y + 7, larghezza, 36, colore=PANNELLO_SCURO, bordo=BORDO, spessore=0.6)
        s.testo(
            x + larghezza / 2,
            y + 25,
            etichetta,
            dimensione=ETICHETTA if not semplice else 12,
            colore=TESTO if not semplice else AVANTI,
            ha="center",
            linespacing=1.15,
        )
        x += larghezza + 6
    # INCA: le sue due righe hanno un filo blu.
    for nome in ("inca", "uscite_1km"):
        x, y, _, altezza = tappe[nome]
        a.add_patch(
            Rectangle((x + 1.5, y + 5), 3, altezza - 10, facecolor=GELO, edgecolor="none", zorder=3)
        )

    # Norme dei gradienti per modulo (reali, scala logaritmica), tutte lunghe uguali a fondo scala.
    moduli = [str(nome) for nome in t["parametri_moduli"]]
    norme = dict(zip(moduli, t["parametri_gradienti"].astype(float), strict=True))
    moduli_inca = [str(nome) for nome in ti["parametri_moduli"]]
    norme_inca = dict(zip(moduli_inca, ti["parametri_gradienti"].astype(float), strict=True))

    def norma(norme_traccia: dict[str, float], prefissi: tuple[str, ...]) -> float:
        return math.sqrt(
            sum(
                valore**2 for modulo, valore in norme_traccia.items() if modulo.startswith(prefissi)
            )
        )

    condivise = {
        "mixer": norma(norme, ("temporal_mixer",)),
        "patch": norma(norme, ("patch_embed",)),
        "stazioni": norma(norme, ("stazioni_puntuali",)),
        **{f"blocco{numero}": norma(norme, (f"blocks.{numero}.",)) for numero in range(4)},
        "testa": norma(norme, ("head",)),
    }
    # Le barre INCA hanno una scala propria: vengono da un'altra traccia.
    proprie_inca = {
        "inca": norma(norme_inca, ("innesto.embed",)),
        "uscite_1km": norma(
            norme_inca,
            (
                "innesto.blocchi",
                "innesto.dal_grosso",
                "innesto.al_grosso",
                "innesto.norma",
                "innesto.testa",
            ),
        ),
    }
    barre = {}
    for gruppo_norme in (condivise, proprie_inca):
        massimo_log = max(math.log10(max(valore, 1e-12)) for valore in gruppo_norme.values())
        for nome, valore in gruppo_norme.items():
            _, y, _, altezza = tappe[nome]
            base = y + altezza / 2 - ALTO_BARRE / 2
            a.add_patch(
                Rectangle(
                    (X_BARRE, base),
                    LARGO_BARRE,
                    ALTO_BARRE,
                    facecolor=GRIGLIA,
                    edgecolor="none",
                    zorder=3,
                )
            )
            barra = Rectangle(
                (X_BARRE, base), LARGO_BARRE, 0, facecolor=INDIETRO, edgecolor="none", zorder=4
            )
            a.add_patch(barra)
            lunghezza = ALTO_BARRE * float(
                np.clip((math.log10(max(valore, 1e-12)) - (massimo_log - 4)) / 4, 0.05, 1)
            )
            barre[nome] = (barra, lunghezza)

    # Linea del flusso e impulso.
    centri = {nome: y + altezza / 2 for nome, (_, y, _, altezza) in tappe.items()}
    a.plot(
        [X_FLUSSO, X_FLUSSO], [centri["aggiornamento"], ALTO], color=BORDO, linewidth=2, zorder=1
    )
    for y in centri.values():
        a.plot([X_FLUSSO, X_RIGHE], [y, y], color=BORDO, linewidth=1.2, zorder=1)
    alone = Circle((X_FLUSSO, ALTO), 11, color=AVANTI, alpha=0.0, zorder=6)
    impulso = Circle((X_FLUSSO, ALTO), 5, color=AVANTI, alpha=0.0, zorder=7)
    a.add_patch(alone)
    a.add_patch(impulso)
    # Colonna di destra: pannelli impilati con gli stessi margini.
    x_c = X_PANNELLI + MARGINE
    largo_c = LARGO_PANNELLI - 2 * MARGINE
    destra_c = x_c + largo_c

    def pannello(cima: float, fondo: float, titolo: str, nota: str = "") -> None:
        s.riquadro(
            X_PANNELLI, fondo, LARGO_PANNELLI, cima - fondo, colore=PANNELLO_SCURO, bordo=BORDO
        )
        scritta = s.testo(x_c, cima - 15, titolo, dimensione=TITOLO_PANNELLO, peso="semibold")
        if nota:
            accanto = s.testo(
                destra_c, cima - 15, nota, dimensione=TESTO_PANNELLO, colore=TESTO_TENUE, ha="right"
            )
            if s.larghezza(scritta) + s.larghezza(accanto) > largo_c - 10:
                sovrapposte.append(f"pannello: {titolo} / {nota}")

    # Tensore corrente: la griglia intera in proporzione, oppure lo zoom sul riquadro INCA.
    vw = largo_c
    vh = round(vw * righe_griglia / colonne_griglia)
    vx, vy = x_c, ALTO - 30 - vh
    fondo = vy - 43
    pannello(ALTO, fondo, "current tensor")
    s.casella(vx, vy, vw, vh)
    for scostamento, riga in (
        (13, "forward: T2m, then tokens as RGB (3 main axes)"),
        (28, "backward: gradient size \u2016\u2202L/\u2202x\u2016 per cell or token"),
    ):
        scritta = s.testo(
            vx, vy - scostamento, riga, dimensione=TESTO_PANNELLO, colore=TESTO_TENUE
        )
        if s.larghezza(scritta) > largo_c:
            sovrapposte.append(f"tensore corrente: {riga}")
    # Telecamera: porzione (colonna sinistra, destra, riga alta, bassa) della griglia nel riquadro.
    intera = (0.0, float(colonne_griglia), 0.0, float(righe_griglia))
    alto_vista_inca = vh - 6
    largo_vista_inca = alto_vista_inca * largo_inca / alto_inca
    sinistra_inca = vx + (vw - largo_vista_inca) / 2
    ampiezza_colonne = (colonna_est - colonna_ovest) * vw / largo_vista_inca
    ampiezza_righe = (riga_sud - riga_nord) * vh / alto_vista_inca
    inizio_colonne = colonna_ovest - (sinistra_inca - vx) / vw * ampiezza_colonne
    # La mappa INCA zoomata sta 3 pixel dentro il riquadro, col suo bordo blu tutto visibile.
    inizio_righe = riga_nord - 3 / vh * ampiezza_righe
    zoom_inca = (
        inizio_colonne,
        inizio_colonne + ampiezza_colonne,
        inizio_righe,
        inizio_righe + ampiezza_righe,
    )

    def inquadratura(avanzamento: float) -> tuple[float, float, float, float]:
        """Dalla griglia intera (0) allo zoom su INCA (1): scala geometrica attorno a un punto fermo."""
        finestra = []
        for indice in (0, 2):
            inizio_a, fine_a = intera[indice], intera[indice + 1]
            inizio_b, fine_b = zoom_inca[indice], zoom_inca[indice + 1]
            ampiezza_a, ampiezza_b = fine_a - inizio_a, fine_b - inizio_b
            ampiezza = ampiezza_a * (ampiezza_b / ampiezza_a) ** avanzamento
            inizio = inizio_a + (inizio_b - inizio_a) * (ampiezza_a - ampiezza) / (
                ampiezza_a - ampiezza_b
            )
            finestra += [inizio, inizio + ampiezza]
        return finestra[0], finestra[1], finestra[2], finestra[3]

    def sulla_tela(inquadrata, riga: float, colonna: float) -> tuple[float, float]:
        sinistra, destra, alta, bassa = inquadrata
        return (
            vx + (colonna - sinistra) / (destra - sinistra) * vw,
            vy + vh - (riga - alta) / (bassa - alta) * vh,
        )

    def estensione(inquadrata, riga_alta, colonna_sinistra, riga_bassa, colonna_destra):
        sinistra, alto_y = sulla_tela(inquadrata, riga_alta, colonna_sinistra)
        destra, basso_y = sulla_tela(inquadrata, riga_bassa, colonna_destra)
        return sinistra, destra, basso_y, alto_y

    def rettangolo(inquadrata, riga_alta, colonna_sinistra, riga_bassa, colonna_destra):
        sinistra, destra, basso_y, alto_y = estensione(
            inquadrata, riga_alta, colonna_sinistra, riga_bassa, colonna_destra
        )
        return sinistra, basso_y, destra - sinistra, alto_y - basso_y

    zone_mappe = [in_pixel(vx, vy, vw, vh)]
    ritaglio = TransformedBbox(Bbox.from_bounds(vx, vy, vw, vh), a.transData)
    vista_grossa = s.immagine(
        np.zeros((righe_griglia, colonne_griglia, 3), dtype=np.float32),
        vx,
        vy,
        vw,
        vh,
        interpolation="bilinear",
    )
    vista_fine = s.immagine(
        np.zeros((alto_inca, largo_inca, 3), dtype=np.float32),
        vx,
        vy,
        vw,
        vh,
        interpolation="bilinear",
        alpha=0.0,
        zorder=3.5,
    )
    riquadro_zoom = Rectangle(
        (vx, vy), 1, 1, fill=False, edgecolor=GELO, linewidth=1.6, alpha=0.0, zorder=4.5
    )
    finestra = Rectangle(
        (vx, vy), 1, 1, fill=False, edgecolor=EVIDENZA, linewidth=1.8, alpha=0.0, zorder=5
    )
    a.add_patch(riquadro_zoom)
    a.add_patch(finestra)
    (segno_vigo,) = a.plot([vx], [vy], "o", color=EVIDENZA, markersize=4.5, alpha=0.0, zorder=6)
    for artista in (vista_grossa, vista_fine, riquadro_zoom, finestra, segno_vigo):
        artista.set_clip_box(ritaglio)
    cella_vigo = celle(VIGO[0], VIGO[1])

    # Attenzione del token di Vigo: locale, globale e sulle stazioni, in una fila di mappe.
    cima = fondo - SPAZIO_PANNELLI
    alto_mappe = 92
    largo_globale = round(alto_mappe * colonne_globali / righe_globali)
    largo_stazioni = largo_c - alto_mappe - largo_globale - 16
    x_locale, x_globale = x_c, x_c + alto_mappe + 8
    x_stazioni = x_globale + largo_globale + 8
    y_mappe = cima - 45 - alto_mappe
    fondo = y_mappe - 23
    pannello(cima, fondo, "attention of the Vigo token", f"mean of {teste} heads")
    for x, voce in (
        (x_locale, f"local {finestra_locale}\u00d7{finestra_locale}"),
        (x_globale, f"global, {righe_globali} \u00d7 {colonne_globali} keys"),
        (x_stazioni, "stations"),
    ):
        s.testo(x, cima - 35, voce, dimensione=TESTO_PANNELLO, colore=TESTO_TENUE)
    for x, larghezza in (
        (x_locale, alto_mappe),
        (x_globale, largo_globale),
        (x_stazioni, largo_stazioni),
    ):
        s.casella(x, y_mappe, larghezza, alto_mappe)
    locale = s.immagine(
        np.zeros((finestra_locale, finestra_locale)),
        x_locale,
        y_mappe,
        alto_mappe,
        alto_mappe,
        cmap=FREDDO,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=0.0,
    )
    globale = s.immagine(
        np.zeros((righe_globali, colonne_globali)),
        x_globale,
        y_mappe,
        largo_globale,
        alto_mappe,
        cmap=FREDDO,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=0.0,
    )
    bersaglio_locale = (x_locale, y_mappe, alto_mappe, alto_mappe)
    richiamo = Rectangle(
        (vx, vy), 1, 1, fill=False, edgecolor=EVIDENZA, linewidth=1.8, alpha=0.0, zorder=7
    )
    a.add_patch(richiamo)
    righe_colonne = t["stazioni_riga_colonna"]
    presenti = t["stazioni_presenti"].astype(bool)
    pesi_staz = media_teste(t["attenzione_stazioni"])[:-1]
    lat_staz = NORD_GRIGLIA - righe_colonne[:, 0] * PASSO_GRIGLIA
    lon_staz = OVEST_GRIGLIA + righe_colonne[:, 1] * PASSO_GRIGLIA

    def sulla_mappa_stazioni(lat, lon):
        return (
            x_stazioni + (lon - OVEST_STAZIONI) / (EST_STAZIONI - OVEST_STAZIONI) * largo_stazioni,
            y_mappe + (lat - SUD_STAZIONI) / (NORD_STAZIONI - SUD_STAZIONI) * alto_mappe,
        )

    dentro = (
        presenti
        & (lon_staz >= OVEST_STAZIONI)
        & (lon_staz <= EST_STAZIONI)
        & (lat_staz >= SUD_STAZIONI)
        & (lat_staz <= NORD_STAZIONI)
    )
    x_staz, y_staz = sulla_mappa_stazioni(lat_staz, lon_staz)
    a.scatter(x_staz[dentro], y_staz[dentro], s=1.2, color=GRIGIO_MEDIO, zorder=3, linewidths=0)
    peso_norm = np.clip(pesi_staz / max(pesi_staz[dentro].max(), 1e-12), 0, 1)
    scelte = [indice for indice in np.argsort(-pesi_staz) if dentro[indice]][:60]
    punti_staz = a.scatter(
        x_staz[scelte],
        y_staz[scelte],
        s=5 + 30 * peso_norm[scelte],
        color=AVANTI,
        alpha=0.0,
        zorder=4,
        edgecolors="none",
    )
    a.plot(*sulla_mappa_stazioni(VIGO[0], VIGO[1]), "o", color=EVIDENZA, markersize=4, zorder=5)
    nullo = float(media_teste(t["attenzione_stazioni"])[-1])
    leggenda = s.testo(
        x_c,
        y_mappe - 13,
        "darker/bigger = more weight (\u221a scale)",
        dimensione=TESTO_PANNELLO,
        colore=TESTO_TENUE,
    )
    chiave_nulla = s.testo(
        destra_c,
        y_mappe - 13,
        f"null key {nullo:.0%}",
        dimensione=TESTO_PANNELLO,
        colore=TESTO_TENUE,
        ha="right",
    )
    if s.larghezza(leggenda) + s.larghezza(chiave_nulla) > largo_c - 10:
        sovrapposte.append(f"attenzione: {leggenda.get_text()} / {chiave_nulla.get_text()}")

    # Previsione a 1 km della versione con INCA contro l'analisi INCA, alla stessa scadenza.
    cima = fondo - SPAZIO_PANNELLI
    largo_mappa = (largo_c - 8) / 2
    alto_mappa_inca = largo_mappa * alto_inca / largo_inca
    fondo = cima - 30 - alto_mappa_inca - 8
    pannello(
        cima,
        fondo,
        f"1-km T2m at +{int(ti['scadenza_ore'])} h vs INCA",
        f"mean |error| {float(ti['inca_mae_t2m']):.2f} \u00b0C",
    )
    immagini_inca = []
    for numero, (voce, campo) in enumerate(
        (("forecast", ti["inca_uscita_t2m_c"]), ("INCA", ti["inca_vero_t2m_c"]))
    ):
        x = x_c + numero * (largo_mappa + 8)
        s.casella(x, cima - 30 - alto_mappa_inca, largo_mappa, alto_mappa_inca)
        zone_mappe.append(in_pixel(x, cima - 30 - alto_mappa_inca, largo_mappa, alto_mappa_inca))
        immagini_inca.append(
            s.immagine(
                np.ma.masked_invalid(np.clip((campo + 20) / 40, 0, 1)),
                x,
                cima - 30 - alto_mappa_inca,
                largo_mappa,
                alto_mappa_inca,
                cmap=TEMPERATURA,
                vmin=0,
                vmax=1,
                alpha=0.0,
            )
        )
        s.etichetta_su_mappa(x, cima - 30, voce)

    # Uscite reali e verita' ERA5 alla scadenza mostrata.
    cima = fondo - SPAZIO_PANNELLI
    alto_mappa = 106
    fondo = cima - 30 - 2 * alto_mappa - 6 - 8
    pannello(
        cima,
        fondo,
        f"outputs at +{int(t['scadenza_ore'])} h vs ERA5",
        "T: \u221220 \u2192 +20 \u00b0C",
    )
    # Pioggia: probabilita' prevista di almeno 0,1 mm nelle 6 h e il si'/no di ERA5 (soglia della testa).
    pannelli_uscita = [
        ("forecast T2m", np.clip((t["uscita_t2m_c"] + 20) / 40, 0, 1), TEMPERATURA),
        ("ERA5 T2m", np.clip((t["vero_t2m_c"] + 20) / 40, 0, 1), TEMPERATURA),
        ("P(rain \u2265 0.1 mm in 6 h)", sigmoide(t["uscita_pioggia_logit"]), FREDDO),
        (
            "ERA5: rain \u2265 0.1 mm, yes/no",
            np.ma.masked_invalid(t["vero_pioggia"].astype(np.float32)),
            FREDDO,
        ),
    ]
    immagini_uscita = []
    for numero, (voce, mappa, colori) in enumerate(pannelli_uscita):
        x = x_c + (numero % 2) * (largo_mappa + 8)
        y = cima - 30 - alto_mappa - (numero // 2) * (alto_mappa + 6)
        s.casella(x, y, largo_mappa, alto_mappa)
        zone_mappe.append(in_pixel(x, y, largo_mappa, alto_mappa))
        immagini_uscita.append(
            s.immagine(mappa, x, y, largo_mappa, alto_mappa, cmap=colori, vmin=0, vmax=1, alpha=0.0)
        )
        s.etichetta_su_mappa(x, y + alto_mappa, voce)

    # CMuon: valori singolari veri del gradiente prima e dopo Newton-Schulz.
    cima = fondo - SPAZIO_PANNELLI
    prima = t["muon_prima"].astype(float)
    dopo = t["muon_dopo"].astype(float)
    pannello(
        cima,
        BASSO,
        "CMuon on a real gradient",
        f"spread {prima.max() / prima.min():,.0f}\u00d7 \u2192 {dopo.max() / dopo.min():.1f}\u00d7",
    )
    s.testo(
        x_c,
        cima - 33,
        "block 4, SwiGLU gate: singular values,",
        dimensione=TESTO_PANNELLO,
        colore=TESTO_TENUE,
    )
    s.testo(
        x_c,
        cima - 48,
        "raw (red) \u2192 after Newton-Schulz (green)",
        dimensione=TESTO_PANNELLO,
        colore=TESTO_TENUE,
    )
    base_muon = BASSO + 24
    alto_muon = cima - 62 - base_muon
    prima_n = prima / prima.max()
    dopo_n = dopo / max(dopo.max(), 1e-12)
    numero_barre = 64
    passo_barre = largo_c / numero_barre
    barre_muon = []
    for posizione, indice in enumerate(np.linspace(0, len(prima_n) - 1, numero_barre).astype(int)):
        barra = Rectangle(
            (x_c + 1 + posizione * passo_barre, base_muon),
            passo_barre * 0.7,
            alto_muon * prima_n[indice],
            facecolor=INDIETRO,
            edgecolor="none",
            alpha=0.25,
            zorder=3,
        )
        a.add_patch(barra)
        barre_muon.append((barra, prima_n[indice], dopo_n[indice]))
    s.testo(x_c, BASSO + 13, "largest", dimensione=ETICHETTA, colore=TESTO_TENUE)
    s.testo(destra_c, BASSO + 13, "smallest", dimensione=ETICHETTA, colore=TESTO_TENUE, ha="right")
    if sovrapposte:
        raise SystemExit("scritte sovrapposte:\n" + "\n".join(sovrapposte))
    # Mappe della vista, tutte a colori sulla griglia ERA5 o sui pixel INCA.
    griglia = (righe_griglia, colonne_griglia)
    forma_inca = (alto_inca, largo_inca)
    ingressi = dict(
        zip(map(str, t["ingressi_nomi"]), t["ingressi"].astype(np.float32), strict=True)
    )
    ingresso = sulla_griglia(a_colori(normalizza(ingressi["state|t2m|0"]), TEMPERATURA), griglia)
    token = {
        nome: sulla_griglia(t[f"token_{nome}"], griglia)
        for nome in ("patch", "stazioni", "blocco0", "blocco1", "blocco2", "blocco3")
    }
    uscita_t2m = a_colori(np.clip((t["uscita_t2m_c"] + 20) / 40, 0, 1), TEMPERATURA)
    gradiente = {
        nome: sulla_griglia(a_colori(normalizza(t[f"gradiente_{nome}"]), CALORE), griglia)
        for nome in (
            "testa",
            "blocco0",
            "blocco1",
            "blocco2",
            "blocco3",
            "stazioni",
            "patch",
            "ingresso",
        )
    }
    inca_t2m = a_colori(normalizza(ti["inca_t2m_c"]), TEMPERATURA)
    inca_token = sulla_griglia(ti["inca_token_patch"], forma_inca)
    inca_uscita = a_colori(np.clip((ti["inca_uscita_t2m_c"] + 20) / 40, 0, 1), TEMPERATURA)
    inca_gradiente_testa = sulla_griglia(
        a_colori(normalizza(ti["inca_gradiente_testa"]), CALORE), forma_inca
    )
    inca_gradiente_ingresso = a_colori(normalizza(ti["inca_gradiente_ingresso"]), CALORE)
    gradiente_indietro = {
        "uscite": gradiente["testa"],
        "ancora": gradiente["testa"],
        "testa": gradiente["testa"],
        **{f"blocco{numero}": gradiente[f"blocco{numero}"] for numero in range(4)},
        "stazioni": gradiente["stazioni"],
        "patch": gradiente["patch"],
        "mixer": gradiente["patch"],
        "ingressi": gradiente["ingresso"],
    }

    def contenuto(fase: str, nome: str, passo: int, passi: int):
        """Mappa della griglia e mappa INCA (o None) del tensore corrente; None, None = resta com'e'."""
        frazione = (passo + 1) / passi
        if fase == "fermo":
            return ingresso, None
        if fase == "avanti":
            if nome in ("ingressi", "stazioni_token", "mixer"):
                return ingresso, None
            if nome == "patch":
                # I token coprono l'ingresso riga per riga, come la convoluzione a passo 4.
                return strisce(
                    token["patch"], ingresso, 4 * math.ceil(righe_token * frazione)
                ), None
            if nome == "stazioni":
                return token["stazioni"], None
            if nome == "inca":
                dopo = passo - FOTOGRAMMI_ZOOM - TENUTA_INCA
                if dopo < 0:
                    return token["stazioni"], inca_t2m
                quota = (dopo + 1) / (passi - FOTOGRAMMI_ZOOM - TENUTA_INCA)
                return token["stazioni"], strisce(
                    inca_token, inca_t2m, 4 * math.ceil(righe_inca * quota)
                )
            if nome.startswith("blocco"):
                numero = int(nome[-1])
                prima = token["stazioni" if numero == 0 else f"blocco{numero - 1}"]
                passo_blocco = passo - (FOTOGRAMMI_ZOOM if numero == 0 else 0)
                if passo_blocco < 0:
                    return prima, inca_token
                return (token[nome] if passo_blocco >= CAMBIO_BLOCCO else prima), None
            if nome in ("uscite_1km", "perdita"):
                return uscita_t2m, inca_uscita
            return uscita_t2m, None
        if fase == "indietro":
            if nome == "uscite_1km":
                return uscita_t2m, inca_gradiente_testa
            if nome == "uscite":
                return gradiente["testa"], inca_gradiente_testa
            if nome == "inca":
                return gradiente["blocco0"], inca_gradiente_ingresso
            if nome == "stazioni":
                return gradiente["stazioni"], inca_gradiente_ingresso
            return gradiente_indietro[nome], None
        return None, None

    # Fotogrammi.
    ordine = list(tappe)
    alfa_uscite = alfa_uscite_inca = 0.0
    grossa, fine = ingresso, None
    fotogrammi: list[np.ndarray] = []
    durate: list[int] = []
    for fase, nome, passi in SEQUENZA:
        verso = ZOOM_TAPPE.get((fase, nome), 0)
        for passo in range(passi):
            frazione = (passo + 1) / passi
            for patch in riquadri.values():
                patch.set_edgecolor(TESTO_TENUE)
                patch.set_linewidth(0.8)
            if nome in riquadri:
                riquadri[nome].set_edgecolor(AVANTI if fase == "avanti" else INDIETRO)
                riquadri[nome].set_linewidth(2.2)

            # Impulso lungo la linea del flusso, verso la tappa corrente.
            if nome in centri:
                indice = ordine.index(nome)
                if fase == "avanti":
                    partenza = centri[ordine[indice - 1]] if indice > 0 else ALTO
                else:
                    partenza = (
                        centri[ordine[indice + 1]] if indice + 1 < len(ordine) else centri[nome]
                    )
                viaggio = max(1, min(7, round(0.6 * passi)))
                y_impulso = partenza + (centri[nome] - partenza) * min(1.0, (passo + 1) / viaggio)
                colore = AVANTI if fase == "avanti" else INDIETRO
                for cerchio in (impulso, alone):
                    cerchio.center = (X_FLUSSO, y_impulso)
                    cerchio.set_color(colore)
                impulso.set_alpha(1.0)
                alone.set_alpha(0.3 + 0.2 * math.sin(frazione * math.pi))
            else:
                impulso.set_alpha(0.0)
                alone.set_alpha(0.0)

            # Tensore corrente: zoom fra la griglia e INCA con dissolvenza fra le due mappe.
            nuove = contenuto(fase, nome, passo, passi)
            if nuove[0] is not None:
                grossa, fine = nuove
            if verso and passo < FOTOGRAMMI_ZOOM:
                avanzamento = morbido((passo + 1) / FOTOGRAMMI_ZOOM)
                zoom = avanzamento if verso > 0 else 1.0 - avanzamento
            else:
                zoom = 1.0 if verso > 0 else 0.0
            inquadrata = inquadratura(zoom)
            vista_grossa.set_data(grossa)
            vista_grossa.set_extent(
                estensione(inquadrata, 0.0, 0.0, righe_griglia, colonne_griglia)
            )
            vista_grossa.set_alpha(1.0 - liscio((zoom - 0.5) / 0.5))
            if fine is not None:
                vista_fine.set_data(fine)
            vista_fine.set_extent(
                estensione(inquadrata, riga_nord, colonna_ovest, riga_sud, colonna_est)
            )
            vista_fine.set_alpha(liscio((zoom - 0.15) / 0.55) if fine is not None else 0.0)
            riquadro_zoom.set_bounds(
                *rettangolo(inquadrata, riga_nord, colonna_ovest, riga_sud, colonna_est)
            )
            if verso > 0 or (verso < 0 and passo < FOTOGRAMMI_ZOOM):
                riquadro_zoom.set_alpha(1.0)
            elif verso < 0:
                riquadro_zoom.set_alpha(max(0.0, 1.0 - (passo - FOTOGRAMMI_ZOOM + 1) / 3))
            else:
                riquadro_zoom.set_alpha(0.0)
            segno_vigo.set_data(*([valore] for valore in sulla_tela(inquadrata, *cella_vigo)))
            vigo = fase == "avanti" and (
                nome in ("stazioni", "inca", "uscite_1km")
                or nome.startswith("blocco")
                or (nome == "perdita" and passo < FOTOGRAMMI_ZOOM)
            )
            segno_vigo.set_alpha(1.0 if vigo else 0.0)

            # Blocchi: la finestra 8x8 di Vigo vola sulla mappa dell'attenzione locale.
            numero = int(nome[-1]) if fase == "avanti" and nome.startswith("blocco") else -1
            passo_blocco = passo - (FOTOGRAMMI_ZOOM if numero == 0 else 0) if numero >= 0 else -1
            if passo_blocco >= 0:
                spostamento = spostamenti[numero]
                riga_s = (riga_v - spostamento) % (
                    -(-righe_token // finestra_locale) * finestra_locale
                )
                colonna_s = (colonna_v - spostamento) % (
                    -(-colonne_token // finestra_locale) * finestra_locale
                )
                riga0 = (riga_s // finestra_locale) * finestra_locale + spostamento
                colonna0 = (colonna_s // finestra_locale) * finestra_locale + spostamento
                quadro = rettangolo(
                    intera,
                    4 * riga0,
                    4 * colonna0,
                    4 * (riga0 + finestra_locale),
                    4 * (colonna0 + finestra_locale),
                )
                finestra.set_bounds(*quadro)
                finestra.set_alpha(1.0 if passo_blocco < CAMBIO_BLOCCO else 0.35)
                volo = morbido(passo_blocco / VOLO_FINESTRA)
                richiamo.set_bounds(
                    *(
                        inizio + (arrivo - inizio) * volo
                        for inizio, arrivo in zip(quadro, bersaglio_locale, strict=True)
                    )
                )
                richiamo.set_alpha(1.0)
                if passo_blocco >= VOLO_FINESTRA - 1:
                    pesi_l = media_teste(t[f"attenzione_locale{numero}"])
                    pesi_g = media_teste(t[f"attenzione_globale{numero}"])
                    locale.set_data(np.sqrt(pesi_l / pesi_l.max()))
                    globale.set_data(np.sqrt(pesi_g / pesi_g.max()))
                    alfa = 0.6 if passo_blocco == VOLO_FINESTRA - 1 else 1.0
                else:
                    alfa = 0.0 if numero == 0 else 1.0 if passo_blocco == 0 else 0.35
                locale.set_alpha(alfa)
                globale.set_alpha(alfa)
            else:
                finestra.set_alpha(0.0)
                richiamo.set_alpha(0.0)

            if fase == "avanti" and nome == "stazioni":
                punti_staz.set_alpha(min(1.0, frazione * 1.5))
            if fase == "avanti" and nome == "uscite":
                alfa_uscite = min(1.0, alfa_uscite + 0.25)
                for immagine in immagini_uscita:
                    immagine.set_alpha(alfa_uscite)
            if fase == "avanti" and nome == "uscite_1km" and passo >= FOTOGRAMMI_ZOOM:
                alfa_uscite_inca = min(1.0, alfa_uscite_inca + 0.25)
                for immagine in immagini_inca:
                    immagine.set_alpha(alfa_uscite_inca)
            if fase == "indietro" and nome in barre:
                barra, lunghezza = barre[nome]
                barra.set_height(lunghezza * min(1.0, frazione * 1.4))
            if fase == "aggiorna":
                peso = morbido((frazione - 0.15) / 0.6)
                for barra, valore_prima, valore_dopo in barre_muon:
                    barra.set_height(alto_muon * ((1 - peso) * valore_prima + peso * valore_dopo))
                    barra.set_alpha(0.45 + 0.55 * min(1.0, frazione * 3))
                    barra.set_facecolor(INDIETRO if peso < 0.5 else PINO)
            fotogrammi.append(immagine_della_figura(s.fig))
            durate.append(DURATA_MS + (PAUSA_TAPPA_MS if passo == passi - 1 and nome else 0))
    durate[-1] = FERMO_FINALE_MS
    percorso = salva_gif_leggera(fotogrammi, NOME_GIF, durate, zone_mappe)
    print(
        f"{percorso}: {len(durate)} fotogrammi, {sum(durate) / 1000:.1f} s, "
        f"{percorso.stat().st_size / 1e6:.2f} MB"
    )


if __name__ == "__main__":
    main()
