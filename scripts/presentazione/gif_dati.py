"""GIF dei dati: gli strati reali che WindowGist riceve, impilati sulla stessa geografia e poi fusi.

Un istante reale (predefinito 12/03/2026 00 UTC, validazione del fold 94) sulle Alpi: rilievo e
campi statici ERA5, temperatura a 2 m di ERA5 (solo addestramento, in grigio) e dell'analisi IFS
(tempo reale, `era5_slots_ifs_oper_quota.zarr`), pioggia osservata NASA IMERG Late a 6 ore,
frazione nuvolosa Meteosat, neve da satellite MODIS/VIIRS del giorno e le 1.470 stazioni (qui
quelle del riquadro). L'ultimo strato e' INCA: la temperatura a 2 m di
INCA-v1 a 1 km (`inca_pdi_6h.zarr`) sul suo riquadro nelle Dolomiti, col rilievo INCA in ombra.
Gli strati cadono uno sull'altro; i sei della griglia da 28 km si fondono nell'ingresso a griglia
(canali dal `metadata.json` di A27), stazioni e INCA restano ingressi a parte. Accanto a
ogni strato in tempo reale il ritardo misurato (docs/OPERATIVITA.md, sezione 3); INCA e la neve da
satellite non ne hanno uno misurato (~1 giorno era di Suomi NPP, fermo dal 02/11/2026; NOAA-20, in
esercizio, non e' misurato). Le scritte sono ferme dal primo fotogramma: si muovono solo fogli,
linee e segni. Nessun punto segnato sulle mappe (dal 21/12/2026). Con `--readme` copia la GIF
anche in `image/README/dati_strati.gif`.

Uso:
    python scripts/presentazione/gif_dati.py --istante 2026-03-12T00 [--readme]
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    COSTA,
    DATASETS,
    GELO,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    LAGO,
    MARE,
    NUVOLE,
    OMBRA_NUVOLE,
    PANNELLO,
    PANNELLO_SCURO,
    PROJECT_ROOT,
    PRUGNA,
    SFONDO,
    TEMPERATURA,
    TERRA,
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
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D

# Grande quanto la GIF nella diapositiva 4 (contenuti.py): 11 pt qui sono 11 pt proiettati.
LARGHEZZA_CM, ALTEZZA_CM = 17.6, 9.9
# Circa 1100 pixel di larghezza, come la versione disegnata a 1120.
DPI = 160
OVEST, EST, SUD, NORD = 3.5, 19.5, 43.0, 49.25
PIXEL_STRATO = (740, 250)
PIOGGIA = LinearSegmentedColormap.from_list(
    "pioggia",
    [(0.0, (*to_rgb(GELO), 0.0)), (0.33, (*to_rgb(GELO), 0.85)), (1.0, (*to_rgb(PRUGNA), 1.0))],
)
NEVE = LinearSegmentedColormap.from_list(
    "neve", [(*to_rgb(PANNELLO), 0.0), (*to_rgb(PANNELLO), 0.95)]
)
# ERA5 in grigi: serve solo ad addestrare, in esercizio arriva ~5 giorni dopo.
GRIGI_ERA5 = LinearSegmentedColormap.from_list(
    "grigi_era5", [TESTO_TENUE, GRIGIO_MEDIO, GRIGIO_CHIARO, PANNELLO_SCURO]
)
FOTOGRAMMI_CADUTA = 12
FOTOGRAMMI_FUSIONE = 22
DURATA_MS = 80
PAUSA_STRATO_MS = 1300
FERMO_PILA_MS = 3000
FERMO_FUSIONE_MS = 4000


def riquadro(latitudini: np.ndarray, longitudini: np.ndarray) -> tuple[slice, slice]:
    righe = np.flatnonzero((latitudini <= NORD) & (latitudini >= SUD))
    colonne = np.flatnonzero((longitudini >= OVEST) & (longitudini <= EST))
    return slice(righe[0], righe[-1] + 1), slice(colonne[0], colonne[-1] + 1)


def indice_tempo(tempi: np.ndarray, istante: np.datetime64) -> int:
    trovati = np.flatnonzero(tempi == istante)
    if trovati.size == 0:
        raise SystemExit(f"istante {istante} assente")
    return int(trovati[0])


def leggi_strati(istante: str) -> dict[str, object]:
    latitudini, longitudini = griglia()
    righe, colonne = riquadro(latitudini, longitudini)
    momento = np.datetime64(istante)
    terra, quota = campi_statici()
    era5 = xr.open_zarr(DATASETS / "era5_slots_g_6h_quota.zarr", consolidated=None)
    ifs = xr.open_zarr(DATASETS / "era5_slots_ifs_oper_quota.zarr", consolidated=None)
    imerg = xr.open_zarr(DATASETS / "imerg_late_6h.zarr", consolidated=None)
    nuvole = xr.open_zarr(DATASETS / "msg_clm_griglia_2004.zarr", consolidated=None)
    neve = xr.open_zarr(DATASETS / "neve_satellite.zarr", consolidated=None)
    stazioni = xr.open_zarr(DATASETS / "stazioni_punti_6h.zarr", consolidated=None)
    inca = xr.open_zarr(DATASETS / "inca_pdi_6h.zarr", consolidated=None)

    t2m_era5 = era5["t2m"].isel(slot=indice_tempo(era5["valid_time"].values, momento)).values
    t2m_ifs = ifs["t2m"].isel(slot=indice_tempo(ifs["valid_time"].values, momento)).values
    pioggia = (
        imerg["tp_imerg"].isel(time=indice_tempo(imerg["time"].values, momento)).values * 1000.0
    )
    conteggi = nuvole["frazioni"].isel(slot=indice_tempo(nuvole["valid_time"].values, momento))
    nuvola = conteggi.sel(classe="nuvola").values.astype(np.float32)
    osservati = nuvola + conteggi.sel(classe=["sereno_acqua", "sereno_terra"]).sum("classe").values
    giorno = neve.sel(giorno=momento.astype("datetime64[D]"))
    neve_cella = giorno["neve"].values.astype(np.float32)
    sereno = giorno["sereno"].values.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        frazione_nuvole = np.where(osservati > 0, nuvola / osservati, 0.0)
        neve_serena = np.where((neve_cella <= 100) & (sereno > 20), neve_cella / sereno, np.nan)
    anagrafica = stazioni.attrs["stazioni"]
    anagrafica = json.loads(anagrafica) if isinstance(anagrafica, str) else anagrafica
    valori = stazioni["t2m"].isel(slot=indice_tempo(stazioni["valid_time"].values, momento)).values
    punti = [
        (voce["lon"], voce["lat"], valore)
        for voce, valore in zip(anagrafica, valori, strict=True)
        if OVEST <= voce["lon"] <= EST and SUD <= voce["lat"] <= NORD and np.isfinite(valore)
    ]
    t2m_inca = inca["t2m"].isel(slot=indice_tempo(inca["valid_time"].values, momento)).values
    if not np.isfinite(t2m_inca).any():
        raise SystemExit(f"INCA-v1 senza dati a {istante}")
    # Righe da nord a sud come la griglia del modello: l'ombra del rilievo viene da nord-ovest.
    verso = -1 if inca["lat"].values[0, 0] < inca["lat"].values[-1, 0] else 1
    # Temperature in kelvin negli store di addestramento, in gradi per le stazioni e per INCA.
    return {
        "lat": latitudini[righe],
        "lon": longitudini[colonne],
        "terra": terra[righe, colonne],
        "quota": quota[righe, colonne],
        "t2m_era5": t2m_era5[righe, colonne] - 273.15,
        "t2m_ifs": t2m_ifs[righe, colonne] - 273.15,
        "pioggia": pioggia[righe, colonne],
        "nuvole": np.clip(frazione_nuvole[righe, colonne], 0, 1),
        "neve": np.clip(neve_serena[righe, colonne], 0, 1),
        "stazioni": np.array(punti),
        "stazioni_totali": len(anagrafica),
        "inca_t2m": t2m_inca[::verso],
        "inca_lat": inca["lat"].values[::verso],
        "inca_lon": inca["lon"].values[::verso],
        "inca_quota": inca["quota"].values[::verso],
    }


def disegna_strato(dati: dict[str, object], tipo: str) -> np.ndarray:
    """Un foglio RGBA del riquadro, con lo strato `tipo` su una base (piu' scura sotto nuvole e
    neve bianche) e la costa."""
    fig = plt.figure(figsize=(PIXEL_STRATO[0] / 100, PIXEL_STRATO[1] / 100), dpi=100)
    fig.patch.set_alpha(0.0)
    asse = fig.add_axes((0, 0, 1, 1))
    asse.set_axis_off()
    lat, lon = dati["lat"], dati["lon"]
    estensione = (lon[0] - 0.125, lon[-1] + 0.125, lat[-1] - 0.125, lat[0] + 0.125)
    terra = dati["terra"]
    # Nuvole e neve bianche si leggono su terra e mare scuriti, come nella copertina.
    scurisci = 0.45 if tipo in ("nuvole", "neve") else 0.0
    base = (
        MARE(np.full_like(terra, 0.5 + 0.5 * scurisci))[..., :3] * (1 - terra[..., None])
        + np.array(TERRA(scurisci)[:3]) * terra[..., None]
    )
    if tipo in ("rilievo", "fusione") or scurisci:
        luce = ombreggiatura(dati["quota"], 20_000.0)
        valore = np.clip(
            0.12 + 0.6 * np.sqrt(np.clip(dati["quota"], 0, None) / 3200.0) + 0.3 * (luce - 0.5),
            0,
            1,
        )
        valore = scurisci + (1 - scurisci) * valore
        base = base * (1 - terra[..., None]) + TERRA(valore)[..., :3] * terra[..., None]
    asse.imshow(base, extent=estensione, origin="upper", interpolation="bilinear")
    composito = tipo == "fusione"
    if tipo in ("era5", "ifs") or composito:
        # Il composito e' l'ingresso in esercizio: temperatura dell'analisi IFS, non di ERA5.
        asse.imshow(
            dati["t2m_era5" if tipo == "era5" else "t2m_ifs"],
            cmap=GRIGI_ERA5 if tipo == "era5" else TEMPERATURA,
            vmin=-15,
            vmax=15,
            extent=estensione,
            origin="upper",
            interpolation="bilinear",
            alpha=0.3 if composito else 0.92,
        )
    if tipo == "pioggia" or composito:
        asse.imshow(
            np.clip(dati["pioggia"], 0, 12),
            cmap=PIOGGIA,
            vmin=0.2,
            vmax=12,
            extent=estensione,
            origin="upper",
            interpolation="bilinear",
        )
    if tipo == "nuvole" or composito:
        asse.imshow(
            dati["nuvole"],
            cmap=NUVOLE,
            vmin=0,
            vmax=1,
            extent=estensione,
            origin="upper",
            interpolation="bilinear",
            alpha=0.55 if composito else 1.0,
        )
    if tipo == "neve" or composito:
        neve = dati["neve"]
        if not composito:
            # Dove le nuvole coprono il suolo il satellite non vede la neve: velo scuro.
            velo = np.zeros((*neve.shape, 4))
            velo[np.isnan(neve)] = (*to_rgb(OMBRA_NUVOLE), 0.35)
            asse.imshow(velo, extent=estensione, origin="upper", interpolation="nearest")
        asse.imshow(
            np.nan_to_num(neve),
            cmap=NEVE,
            vmin=0,
            vmax=1,
            extent=estensione,
            origin="upper",
            interpolation="nearest",
        )
    if tipo == "stazioni":
        punti = dati["stazioni"]
        asse.scatter(
            punti[:, 0],
            punti[:, 1],
            c=punti[:, 2],
            cmap=TEMPERATURA,
            vmin=-15,
            vmax=15,
            s=9,
            linewidths=0.3,
            edgecolors=SFONDO,
        )
    if tipo == "inca":
        # Il riquadro INCA e' un rettangolo nella proiezione di Lambert dell'Austria: in gradi lo
        # porta una trasformazione affine degli indici dei pixel, a meno di 1,5 km agli angoli.
        quota_inca = dati["inca_quota"]
        righe, colonne = np.indices(quota_inca.shape)
        indici = np.column_stack([colonne.ravel(), righe.ravel(), np.ones(righe.size)])
        da_pixel = Affine2D(
            np.vstack(
                [
                    np.linalg.lstsq(indici, dati["inca_lon"].ravel(), rcond=None)[0],
                    np.linalg.lstsq(indici, dati["inca_lat"].ravel(), rcond=None)[0],
                    (0.0, 0.0, 1.0),
                ]
            )
        )
        colori = TEMPERATURA(np.clip((dati["inca_t2m"] + 15.0) / 30.0, 0.0, 1.0))[..., :3]
        scurita = 0.6 * (1.0 - ombreggiatura(quota_inca, 1000.0))
        tessera = asse.imshow(
            colori * (1.0 - scurita[..., None]), origin="upper", interpolation="auto"
        )
        tessera.set_transform(da_pixel + asse.transData)
        altezza_inca, larghezza_inca = quota_inca.shape
        angoli = da_pixel.transform(
            [
                (-0.5, -0.5),
                (larghezza_inca - 0.5, -0.5),
                (larghezza_inca - 0.5, altezza_inca - 0.5),
                (-0.5, altezza_inca - 0.5),
            ]
        )
        asse.add_patch(Polygon(angoli, closed=True, fill=False, edgecolor=ACCENTO, linewidth=1.8))
    asse.contour(lon, lat, terra, levels=[0.5], colors=[COSTA], linewidths=0.6, alpha=0.8)
    asse.set_xlim(estensione[0], estensione[1])
    asse.set_ylim(estensione[2], estensione[3])
    asse.set_aspect("auto")
    fig.canvas.draw()
    pixel = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return pixel


def canali_griglia() -> int:
    """Canali d'ingresso della griglia a 0,25 gradi di A27, dal suo `metadata.json`."""
    metadata = PROJECT_ROOT / "models" / "h_6h_5g_grezzi_globale" / "fold_94" / "metadata.json"
    return int(json.loads(metadata.read_text(encoding="utf-8"))["in_channels"])


def morbido(valore: float) -> float:
    valore = float(np.clip(valore, 0.0, 1.0))
    return 1.0 - (1.0 - valore) ** 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--istante", default="2026-03-12T00")
    parser.add_argument("--readme", action="store_true", help="copia anche in image/README/")
    args = parser.parse_args()
    imposta_carattere()
    dati = leggi_strati(args.istante)
    momento = datetime.strptime(args.istante, "%Y-%m-%dT%H")
    # (tipo, nome, gettone accanto al nome, stile del gettone, seconda riga). Ritardi misurati da
    # docs/OPERATIVITA.md, sezione 3. INCA e la neve da satellite restano senza gettone: nessun
    # ritardo misurato (~1 giorno era di Suomi NPP, fermo dal 02/11/2026; NOAA-20 non e' misurato).
    strati = [
        ("rilievo", "Terrain and static fields", "fixed", "fermo", ""),
        ("era5", "ERA5", "training only \u00b7 ~5 days late", "fermo", ""),
        ("ifs", "ECMWF IFS analysis", "~6\u201311 h late", "vivo", ""),
        ("pioggia", "NASA IMERG rain", "~15 h late", "vivo", ""),
        ("nuvole", "Meteosat clouds", "~15 min late", "vivo", ""),
        ("neve", "Satellite snow", "", "", "dark: hidden by clouds"),
        (
            "stazioni",
            f"{int(dati['stazioni_totali']):,} weather stations",
            "~0.2\u20131 h late",
            "vivo",
            "own point input",
        ),
        ("inca", "INCA \u00b7 GeoSphere Austria", "", "", "own 1-km input"),
    ]
    # Stazioni e INCA non si fondono con la griglia: sono ingressi a parte.
    indice_stazioni = len(strati) - 2
    fogli = [disegna_strato(dati, tipo) for tipo, *_ in strati]
    foglio_fuso = disegna_strato(dati, "fusione")

    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM, dpi=DPI)
    asse = fig.add_axes((0, 0, 1, 1))
    asse.set_axis_off()
    asse.set_xlim(0, LARGHEZZA_CM)
    asse.set_ylim(0, ALTEZZA_CM)
    disegnatore = fig.canvas.get_renderer()
    # Fogli obliqui, in cm: larghezza, altezza e spostamento del lato alto. Poca inclinazione:
    # ogni mappa si legge nella pausa in cui sta in cima alla pila.
    larghezza_foglio, altezza_foglio, inclinazione, origine_x = 7.8, 2.6, 0.85, 0.25
    # I sei fogli della griglia vicini, stazioni e INCA staccati sopra: tre ingressi.
    basi = [0.3 + 0.8 * indice for indice in range(indice_stazioni)] + [5.85, 7.0]
    base_fusa = basi[2]
    # Riga del nome di ogni strato; la seconda riga sta 0,55 cm sotto.
    righe = [0.7, 1.5, 2.3, 3.1, 3.9, 5.05, 6.78, 8.3]
    x_nomi, y_griglia = 9.9, 5.63

    def scritta(x, y, testo, punti, colore, peso="normal", **altro):
        return asse.text(
            x,
            y,
            testo,
            fontsize=punti,
            color=colore,
            fontweight=peso,
            va="center_baseline",
            zorder=12,
            **altro,
        )

    def bordo_destro_testo(testo) -> float:
        estremo = testo.get_window_extent(disegnatore).x1
        return float(asse.transData.inverted().transform((estremo, 0.0))[0])

    # Le scritte nascono qui e non cambiano piu': da un fotogramma all'altro si muovono solo
    # fogli, linee, segno e graffa.
    stili_gettone = {
        "vivo": (LAGO, PANNELLO, LAGO),
        "fermo": (TESTO_TENUE, PANNELLO_SCURO, PANNELLO_SCURO),
    }
    for indice, (tipo, nome, gettone, stile, seconda) in enumerate(strati):
        nome_scritto = scritta(
            x_nomi, righe[indice], nome, 12, TESTO_TENUE if tipo == "era5" else TESTO, "semibold"
        )
        if gettone:
            colore, fondo, bordo = stili_gettone[stile]
            scritta(
                bordo_destro_testo(nome_scritto) + 0.3,
                righe[indice],
                gettone,
                11,
                colore,
                "semibold",
                bbox={
                    "boxstyle": "round,pad=0.25,rounding_size=0.55",
                    "facecolor": fondo,
                    "edgecolor": bordo,
                    "linewidth": 0.6,
                },
            )
        if seconda:
            ingresso = seconda.startswith("own")
            scritta(
                x_nomi,
                righe[indice] - 0.55,
                seconda,
                11,
                ACCENTO_SCURO if ingresso else TESTO_TENUE,
                "semibold" if ingresso else "normal",
            )
    scritta(
        x_nomi,
        9.55,
        f"real data  \u00b7  {momento.day} {momento:%B %Y}, {momento:%H} UTC".upper(),
        11,
        TESTO_TENUE,
        "semibold",
        fontfamily="Bahnschrift",
    )
    scritta(
        x_nomi,
        y_griglia,
        f"ONE 28-KM GRID INPUT  \u00b7  {canali_griglia()} CHANNELS",
        11,
        ACCENTO_SCURO,
        "semibold",
        fontfamily="Bahnschrift",
    )

    immagini, ombre, guide = [], [], []
    for indice, foglio in enumerate(fogli):
        immagine = asse.imshow(
            foglio, extent=(0, 1, 0, 1), origin="upper", interpolation="bilinear", zorder=2 + indice
        )
        immagini.append(immagine)
        # Ombra morbida sotto il foglio: lo stacca da quello sotto senza bordi scuri.
        ombra = Polygon(
            np.zeros((4, 2)), closed=True, facecolor=TESTO, edgecolor="none", zorder=1.5 + indice
        )
        asse.add_patch(ombra)
        ombre.append(ombra)
        (guida,) = asse.plot(
            [0, 0],
            [0, 0],
            color=GRIGIO_MEDIO,
            linewidth=0.8,
            alpha=0.0,
            zorder=1,
            solid_capstyle="round",
        )
        guide.append(guida)
    # Il foglio fuso sta sopra i sei della griglia e sotto stazioni e INCA.
    immagine_fusa = asse.imshow(
        foglio_fuso,
        extent=(0, 1, 0, 1),
        origin="upper",
        interpolation="bilinear",
        zorder=1.7 + indice_stazioni,
        alpha=0.0,
    )
    ombra_fusa = Polygon(
        np.zeros((4, 2)),
        closed=True,
        facecolor=TESTO,
        edgecolor="none",
        alpha=0.0,
        zorder=1.65 + indice_stazioni,
    )
    asse.add_patch(ombra_fusa)
    # Segno dello strato che arriva; graffa delle sei righe della griglia durante la fusione.
    segno = FancyBboxPatch(
        (x_nomi - 0.27, 0.0),
        0.08,
        0.44,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor=ACCENTO,
        edgecolor="none",
        alpha=0.0,
        zorder=12,
    )
    asse.add_patch(segno)
    (graffa,) = asse.plot(
        [x_nomi - 0.23, x_nomi - 0.23],
        [righe[0] - 0.25, y_griglia + 0.2],
        color=ACCENTO,
        linewidth=2.0,
        alpha=0.0,
        zorder=12,
        solid_capstyle="round",
    )

    def ancora(indice: int, y_foglio: float) -> tuple[float, float]:
        """Punto del lato destro di un foglio dove arriva la linea dell'etichetta: a meta' della
        parte che i fogli sopra lasciano vedere."""
        visibile = altezza_foglio
        if indice < len(basi) - 1:
            visibile = min(basi[indice + 1] - basi[indice], altezza_foglio)
        y = y_foglio + visibile / 2
        return origine_x + larghezza_foglio + inclinazione * visibile / 2 / altezza_foglio + 0.08, y

    def posiziona(indice: int, y: float, alfa: float, immagine=None) -> None:
        trasformazione = Affine2D(
            np.array(
                [
                    [larghezza_foglio, inclinazione, origine_x],
                    [0.0, altezza_foglio, y],
                    [0.0, 0.0, 1.0],
                ]
            )
        )
        bersaglio = immagini[indice] if immagine is None else immagine
        bersaglio.set_transform(trasformazione + asse.transData)
        bersaglio.set_alpha(alfa)
        angoli = np.array(
            [
                (origine_x, y),
                (origine_x + larghezza_foglio, y),
                (origine_x + larghezza_foglio + inclinazione, y + altezza_foglio),
                (origine_x + inclinazione, y + altezza_foglio),
            ]
        )
        ombra = ombre[indice] if immagine is None else ombra_fusa
        ombra.set_xy(angoli + np.array([0.1, -0.12]))
        ombra.set_alpha(0.1 * alfa)

    def collega(indice: int, punto: tuple[float, float], alfa: float) -> None:
        guide[indice].set_data([punto[0], x_nomi - 0.4], [punto[1], righe[indice]])
        guide[indice].set_alpha(alfa)

    def evidenzia(corrente: int | None) -> None:
        segno.set_alpha(0.0 if corrente is None else 1.0)
        if corrente is not None:
            segno.set_y(righe[corrente] - 0.22)
        for indice, guida in enumerate(guide):
            guida.set_color(ACCENTO if indice == corrente else GRIGIO_MEDIO)

    fotogrammi, durate = [], []
    for indice in range(len(fogli)):
        posiziona(indice, ALTEZZA_CM + 1.0, 0.0)
    for corrente in range(len(fogli)):
        evidenzia(corrente)
        for passo in range(FOTOGRAMMI_CADUTA):
            avanzamento = morbido((passo + 1) / FOTOGRAMMI_CADUTA)
            y = basi[corrente] + (1 - avanzamento) * 3.5
            posiziona(corrente, y, avanzamento)
            collega(corrente, ancora(corrente, y), avanzamento)
            fotogrammi.append(immagine_della_figura(fig))
            durate.append(DURATA_MS)
        durate[-1] += PAUSA_STRATO_MS
    evidenzia(None)
    inizio_pila = len(fotogrammi)
    fotogrammi.append(immagine_della_figura(fig))
    durate.append(FERMO_PILA_MS)
    x_fusa = origine_x + larghezza_foglio + inclinazione / 2 + 0.08
    y_fusa = base_fusa + altezza_foglio / 2
    for indice in range(indice_stazioni):
        guide[indice].set_color(ACCENTO)
    for passo in range(FOTOGRAMMI_FUSIONE):
        avanzamento = morbido((passo + 1) / FOTOGRAMMI_FUSIONE)
        for indice in range(indice_stazioni):
            y = (1 - avanzamento) * basi[indice] + avanzamento * base_fusa
            posiziona(indice, y, 1.0 - avanzamento)
            # Le linee delle sei righe convergono sul foglio fuso: il segno della fusione.
            x_partenza, y_partenza = ancora(indice, basi[indice])
            collega(
                indice,
                (
                    (1 - avanzamento) * x_partenza + avanzamento * x_fusa,
                    (1 - avanzamento) * y_partenza + avanzamento * y_fusa,
                ),
                1.0,
            )
        # Il foglio fuso e' il composito reale degli stessi strati, non un'immagine di repertorio.
        posiziona(0, base_fusa, avanzamento, immagine_fusa)
        graffa.set_alpha(avanzamento)
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(DURATA_MS)
    durate[-1] = FERMO_FUSIONE_MS
    # Si parte dalla pila completa: e' quella che mostrano anteprime, editor e PDF.
    fotogrammi = fotogrammi[inizio_pila:] + fotogrammi[:inizio_pila]
    durate = durate[inizio_pila:] + durate[:inizio_pila]
    percorso = salva_gif(fotogrammi, "04_dati_strati.gif", durate, colori=230)
    if args.readme:
        (PROJECT_ROOT / "image" / "README").mkdir(parents=True, exist_ok=True)
        shutil.copy2(percorso, PROJECT_ROOT / "image" / "README" / "dati_strati.gif")
    print(
        f"{percorso}: {len(fotogrammi)} fotogrammi, {sum(durate) / 1000:.1f} s, "
        f"{percorso.stat().st_size / 1e6:.1f} MB; {len(dati['stazioni'])} stazioni nel riquadro"
    )


if __name__ == "__main__":
    main()
