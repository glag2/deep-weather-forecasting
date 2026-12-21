"""Figure statiche del dataset di WindowGist (ricetta di A27), per la presentazione e per il README.

Quattro PNG, tutti da dati e configurazioni del repository, senza caricare reti:

- `05_dati_griglie.png`: le tre griglie che la rete legge nello stesso istante reale. A sinistra
  l'ERA5 globale a 2 gradi (`era5_globale_2p0.zarr`, vento a 250 hPa, campo che lo store tiene anche
  dentro il dominio) col riquadro del dominio; al centro il dominio a 0,25 gradi con il rilievo del
  modello (`era5_static.zarr`), le stazioni dello store d'ingresso colorate per rete e il riquadro
  INCA; a destra la temperatura a 2 m di INCA a 1 km col rilievo INCA in ombra. Nessun punto
  segnato: il punto d'interesse non compare.
- `05_dati_fonti.png`: periodo coperto da ogni fonte, letto dagli assi degli store (primo e ultimo
  istante con dati; per le stazioni il numero di stazioni con dati su un campione di istanti, per la
  neve da satellite il sensore di ogni giorno), il ritardo in tempo reale da docs/OPERATIVITA.md
  (sezione 3) e la divisione del fold 94 della config di A27 dal suo `metadata.json`.
- `05_dati_finestra.png`: la finestra di una previsione: 21 istanti d'ingresso a 6 ore, 20 d'uscita,
  e per fonte gli istanti che all'emissione mancano (config `h_6h_5g_grezzi_globale.yaml`).
- `05_dati_canali.png`: i canali d'ingresso per gruppo, contati dal `metadata.json` di A27 (griglia
  a 0,25 gradi) e dalle funzioni del codice per la griglia globale e INCA.

Le figure sono grandi quanto il loro riquadro nella diapositiva (25,2 cm di larghezza): i corpi
sono quelli proiettati, almeno 11 pt. Con `--readme` le copia anche in `image/README/`.

Uso:
    python scripts/presentazione/figure_dati.py [--istante 2026-03-12T00] [--readme]
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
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
    BORDO,
    CARTELLA_MEDIA,
    DATASETS,
    GELO,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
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
    campi_statici,
    figura_cm,
    griglia,
    imposta_carattere,
    ombreggiatura,
    salva_png,
    sfondo_mappa,
)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

from dwf.data.era5_globale import CAMPI_ERA5_GLOBALE, n_canali_era5_globale
from dwf.data.inca import n_canali_inca

CONFIG_A27 = PROJECT_ROOT / "configs" / "h_6h_5g_grezzi_globale.yaml"
METADATA_A27 = PROJECT_ROOT / "models" / "h_6h_5g_grezzi_globale" / "fold_94" / "metadata.json"
CARTELLA_README = PROJECT_ROOT / "image" / "README"
LARGHEZZA_CM = 25.2
DPI = 200
# Dalla config di A27: istanti d'ingresso e d'uscita, variabili e mascherature in valutazione.
SLOT_INGRESSO, SLOT_USCITA = 21, 20
VARIABILI_INCA = ("t2m", "td2m", "u10", "v10", "gl")
IMERG_MASCHERATI, NEVE_RITARDO_GIORNI = 2, 2
VENTO = LinearSegmentedColormap.from_list(
    "vento", ["#F3F2EF", "#BCDDDA", LAGO, "#0A4744", PRUGNA]
)
COLORI_RETI = {
    "dwd": GRIGIO_MEDIO,
    "geosphere": ACCENTO,
    "meteoswiss": PRUGNA,
    "bolzano": LARICE,
    "arpav": LAGO,
}
NOMI_RETI = {
    "dwd": "DWD",
    "geosphere": "GeoSphere",
    "meteoswiss": "MeteoSwiss",
    "bolzano": "Bolzano",
    "arpav": "ARPAV",
}
NOMI_SENSORI = {1: "MODIS Terra", 2: "VIIRS Suomi NPP", 3: "VIIRS NOAA-20", 4: "VIIRS NOAA-21"}
NOTE_FONTI = {"ifs": "open data with all fields since 21 Nov 2025", "ifs_globale": "so far for the validation period"}


def indice_tempo(tempi: np.ndarray, istante: np.datetime64) -> int:
    trovati = np.flatnonzero(tempi == istante)
    if trovati.size == 0:
        raise SystemExit(f"istante {istante} assente")
    return int(trovati[0])


def anagrafica_stazioni(store: xr.Dataset) -> list[dict]:
    voci = store.attrs["stazioni"]
    return json.loads(voci) if isinstance(voci, str) else voci


def da_pixel_inca(inca: xr.Dataset) -> np.ndarray:
    """Matrice affine indici (colonna, riga, 1) -> (lon, lat) del riquadro INCA (Lambert ~ affine)."""
    lat, lon = inca["lat"].values.astype(np.float64), inca["lon"].values.astype(np.float64)
    righe, colonne = np.indices(lat.shape)
    indici = np.column_stack([colonne.ravel(), righe.ravel(), np.ones(righe.size)])
    return np.vstack(
        [
            np.linalg.lstsq(indici, lon.ravel(), rcond=None)[0],
            np.linalg.lstsq(indici, lat.ravel(), rcond=None)[0],
        ]
    )


def angoli_inca(inca: xr.Dataset) -> np.ndarray:
    alto, largo = inca["lat"].shape
    affine = da_pixel_inca(inca)
    angoli = np.array(
        [(-0.5, -0.5, 1), (largo - 0.5, -0.5, 1), (largo - 0.5, alto - 0.5, 1), (-0.5, alto - 0.5, 1)]
    )
    return angoli @ affine.T


def figura_griglie(istante: str) -> None:
    momento = np.datetime64(istante)
    globale = xr.open_zarr(DATASETS / "era5_globale_2p0.zarr", consolidated=None)
    indice = indice_tempo(globale["valid_time"].values, momento)
    if not int(globale["scritto"].values[indice]):
        raise SystemExit(f"ERA5 globale non scritto a {istante}")
    u250 = globale["u250"][indice].values
    v250 = globale["v250"][indice].values
    vento = np.hypot(u250, v250)
    lat_g, lon_g = globale["latitude"].values, globale["longitude"].values

    latitudini, longitudini = griglia()
    terra, quota = campi_statici()
    stazioni = xr.open_zarr(DATASETS / "stazioni_punti_6h.zarr", consolidated=None)
    anagrafica = anagrafica_stazioni(stazioni)
    inca = xr.open_zarr(DATASETS / "inca_pdi_6h.zarr", consolidated=None)
    t2m_inca = inca["t2m"][indice_tempo(inca["valid_time"].values, momento)].values.astype(np.float32)
    if not np.isfinite(t2m_inca).any():
        raise SystemExit(f"INCA senza dati a {istante}")
    quota_inca = inca["quota"].values.astype(np.float32)
    # Righe da nord a sud, come le immagini: l'ombra del rilievo viene da nord-ovest.
    if inca["lat"].values[0, 0] < inca["lat"].values[-1, 0]:
        t2m_inca, quota_inca = t2m_inca[::-1], quota_inca[::-1]
    angoli = angoli_inca(inca)

    imposta_carattere()
    altezza_cm = 9.6
    fig = figura_cm(LARGHEZZA_CM, altezza_cm, dpi=DPI)

    def riquadro_cm(x: float, y: float, larghezza: float, altezza: float) -> tuple[float, float, float, float]:
        return (x / LARGHEZZA_CM, y / altezza_cm, larghezza / LARGHEZZA_CM, altezza / altezza_cm)

    def titolo_cm(x: float, riga1: str, riga2: str) -> None:
        fig.text(x / LARGHEZZA_CM, 9.15 / altezza_cm, riga1, fontsize=12, fontweight="semibold", color=TESTO, va="center")
        fig.text(x / LARGHEZZA_CM, 8.6 / altezza_cm, riga2, fontsize=11, color=TESTO_TENUE, va="center")

    def barra_colori(x: float, y: float, larghezza: float, tavolozza, estremi: tuple[int, int], unita: str) -> None:
        barra = fig.add_axes(riquadro_cm(x, y, larghezza, 0.22))
        barra.imshow(np.linspace(0, 1, 256)[None, :], cmap=tavolozza, aspect="auto", extent=(*estremi, 0, 1))
        barra.set_yticks([])
        barra.set_xticks([estremi[0], (estremi[0] + estremi[1]) // 2, estremi[1]])
        barra.tick_params(labelsize=11, length=2, colors=TESTO_TENUE, pad=1)
        for bordo in barra.spines.values():
            bordo.set_visible(False)
        fig.text((x + larghezza + 0.2) / LARGHEZZA_CM, (y + 0.11) / altezza_cm, unita, fontsize=11, color=TESTO_TENUE, va="center")

    # Pannelli in cm: globale 2:1, dominio con le proporzioni a 45 N, INCA con i suoi pixel quadrati.
    a_glob = fig.add_axes(riquadro_cm(0.3, 3.4, 9.0, 4.5))
    larghezza_dom = 7.0
    altezza_dom = larghezza_dom * 65.5 / 100.25 / np.cos(np.radians(45))
    a_dom = fig.add_axes(riquadro_cm(10.25, 7.9 - altezza_dom, larghezza_dom, altezza_dom))
    alto, largo = quota_inca.shape
    larghezza_inca = 6.65
    a_inca = fig.add_axes(riquadro_cm(18.25, 7.9 - larghezza_inca * alto / largo, larghezza_inca, larghezza_inca * alto / largo))

    # 1. globale: vento a 250 hPa su 91 x 180 celle, celle visibili; riquadro del dominio.
    a_glob.imshow(
        vento,
        cmap=VENTO,
        vmin=0,
        vmax=70,
        extent=(lon_g[0] - 1, lon_g[-1] + 1, lat_g[-1] - 1, lat_g[0] + 1),
        origin="upper",
        interpolation="nearest",
        aspect="auto",
    )
    a_glob.add_patch(Rectangle((-40, 10), 100, 65, fill=False, edgecolor=ACCENTO, linewidth=1.6, zorder=4))
    a_glob.set_xlim(-180, 180)
    a_glob.set_ylim(-90, 90)
    titolo_cm(0.3, "Global ERA5 \u00b7 2\u00b0 \u00b7 91 \u00d7 180 cells", f"{len(CAMPI_ERA5_GLOBALE)} fields; here wind at 250 hPa, the jet streams")
    barra_colori(0.3, 2.55, 3.6, VENTO, (0, 70), "m/s")
    a_glob.text(-40, 77, "regional domain", fontsize=11, color=ACCENTO_SCURO, va="bottom")

    # 2. dominio regionale: rilievo del modello, stazioni per rete, riquadro INCA.
    sfondo_mappa(a_dom, latitudini, longitudini, terra, quota)
    conteggi: dict[str, int] = {}
    for rete, colore in COLORI_RETI.items():
        punti = [(voce["lon"], voce["lat"]) for voce in anagrafica if voce["fonte"] == rete]
        conteggi[rete] = len(punti)
        if punti:
            xy = np.array(punti)
            a_dom.scatter(xy[:, 0], xy[:, 1], s=1.6, color=colore, linewidths=0, zorder=5)
    altre = len(anagrafica) - sum(conteggi.values())
    if altre:
        raise SystemExit(f"{altre} stazioni di reti senza colore")
    a_dom.add_patch(Polygon(angoli, closed=True, fill=False, edgecolor=ACCENTO, linewidth=1.4, zorder=6))
    a_dom.set_xlim(longitudini[0] - 0.125, longitudini[-1] + 0.125)
    a_dom.set_ylim(latitudini[-1] - 0.125, latitudini[0] + 0.125)
    a_dom.set_aspect("auto")
    titolo_cm(10.25, "Regional grid \u00b7 0.25\u00b0 (~28 km)", f"{len(latitudini)} \u00d7 {len(longitudini)} cells \u00b7 {len(anagrafica):,} stations \u00b7 INCA area")
    # Legenda su due righe, ogni voce subito dopo la precedente: le larghezze vengono dal renderer.
    disegnatore = fig.canvas.get_renderer()
    for riga, reti in enumerate((("dwd", "geosphere", "arpav"), ("meteoswiss", "bolzano"))):
        x_cm = 10.25
        for rete in reti:
            voce = fig.text(
                x_cm / LARGHEZZA_CM,
                (0.95 - 0.5 * riga) / altezza_cm,
                f"{NOMI_RETI[rete]} {conteggi[rete]:,}",
                fontsize=11,
                color=TESTO_TENUE if rete == "dwd" else COLORI_RETI[rete],
                va="center",
            )
            x_cm += voce.get_window_extent(disegnatore).width / fig.dpi * 2.54 + 0.35

    # 3. INCA a 1 km: temperatura con il rilievo in ombra.
    colori = TEMPERATURA(np.clip((t2m_inca + 15.0) / 30.0, 0.0, 1.0))[..., :3]
    scurita = 0.55 * (1.0 - ombreggiatura(quota_inca, 1000.0))
    a_inca.imshow(np.nan_to_num(colori * (1.0 - scurita[..., None]), nan=0.9), interpolation="nearest", aspect="auto")
    titolo_cm(18.25, "INCA analysis \u00b7 1 km", f"{alto} \u00d7 {largo} pixels \u00b7 2-m temperature")
    barra_colori(19.3, 1.55, 3.6, TEMPERATURA, (-15, 15), "\u00b0C")
    for asse, colore in ((a_glob, BORDO), (a_dom, BORDO), (a_inca, ACCENTO)):
        asse.set_xticks([])
        asse.set_yticks([])
        for bordo in asse.spines.values():
            bordo.set_color(colore)
            bordo.set_linewidth(1.4 if colore == ACCENTO else 0.8)
    data = datetime.strptime(istante, "%Y-%m-%dT%H")
    fig.text(
        0.3 / LARGHEZZA_CM,
        0.7 / altezza_cm,
        f"REAL DATA \u00b7 {data.day} {data:%B %Y}, {data:%H} UTC",
        fontsize=11,
        color=TESTO_TENUE,
        fontweight="semibold",
        fontfamily="Bahnschrift",
        va="center",
    )
    salva_png(fig, "05_dati_griglie.png")
    plt.close(fig)
    print(f"griglie: stazioni per rete {conteggi}, INCA {alto} x {largo}")


def primo_ultimo(tempi: np.ndarray, presenti: np.ndarray) -> tuple[np.datetime64, np.datetime64]:
    indici = np.flatnonzero(presenti)
    if indici.size == 0:
        raise SystemExit("nessun istante con dati")
    return tempi[indici[0]], tempi[indici[-1]]


def ultimo_finito(variabile: xr.DataArray, tempi: np.ndarray, passo: int = 1) -> np.datetime64:
    """Ultimo istante con almeno un valore finito, cercando all'indietro a passi di `passo`."""
    for indice in range(len(tempi) - 1, -1, -passo):
        if np.isfinite(variabile[indice].values).any():
            if passo > 1:
                # Dentro il blocco: il primo all'indietro con dati.
                for fine in range(min(indice + passo - 1, len(tempi) - 1), indice - 1, -1):
                    if np.isfinite(variabile[fine].values).any():
                        return tempi[fine]
            return tempi[indice]
    raise SystemExit(f"{variabile.name}: nessun dato")


def periodi_fonti() -> dict[str, object]:
    """Periodi con dati di ogni fonte, dagli store (letture di assi e di pochi istanti)."""
    periodi: dict[str, object] = {}
    era5 = xr.open_zarr(DATASETS / "era5_slots_g_6h_quota.zarr", consolidated=None)
    tempi_era5 = era5["valid_time"].values
    periodi["era5"] = (tempi_era5[0], ultimo_finito(era5["t2m"], tempi_era5, passo=8))
    globale = xr.open_zarr(DATASETS / "era5_globale_2p0.zarr", consolidated=None)
    periodi["era5_globale"] = primo_ultimo(globale["valid_time"].values, globale["scritto"].values > 0)
    ifs = xr.open_zarr(DATASETS / "era5_slots_ifs_oper_quota.zarr", consolidated=None)
    tempi_ifs = ifs["valid_time"].values
    periodi["ifs"] = (tempi_ifs[0], ultimo_finito(ifs["t2m"], tempi_ifs))
    ifs_globale = xr.open_zarr(DATASETS / "ifs_globale_2p0.zarr", consolidated=None)
    periodi["ifs_globale"] = primo_ultimo(ifs_globale["valid_time"].values, ifs_globale["scritto"].values > 0)
    imerg = xr.open_zarr(DATASETS / "imerg_late_6h.zarr", consolidated=None)
    tempi_imerg = imerg["time"].values
    periodi["imerg"] = (tempi_imerg[0], ultimo_finito(imerg["tp_imerg"], tempi_imerg))
    nuvole = xr.open_zarr(DATASETS / "msg_clm_griglia_2004.zarr", consolidated=None)
    periodi["nuvole"] = primo_ultimo(nuvole["valid_time"].values, nuvole["osservato"].values > 0)
    neve = xr.open_zarr(DATASETS / "neve_satellite.zarr", consolidated=None)
    giorni, fonti = neve["giorno"].values, neve["fonte"].values
    # Tratti di giorni consecutivi con lo stesso sensore (0 = nessun dato).
    cambi = np.flatnonzero(np.diff(fonti.astype(np.int16))) + 1
    inizi, fini = np.concatenate([[0], cambi]), np.concatenate([cambi, [len(fonti)]])
    periodi["neve"] = [
        (int(fonti[inizio]), giorni[inizio], giorni[fine - 1] + np.timedelta64(1, "D"))
        for inizio, fine in zip(inizi, fini, strict=True)
        if fonti[inizio] > 0
    ]
    stazioni = xr.open_zarr(DATASETS / "stazioni_punti_6h.zarr", consolidated=None)
    tempi_stazioni = stazioni["valid_time"].values
    # Un istante ogni ~blocco di righe dello store: poche letture, la crescita delle reti nel tempo.
    campione = np.linspace(0, len(tempi_stazioni) - 1, 33).round().astype(int)
    attive = [int(np.isfinite(stazioni["t2m"][indice].values).sum()) for indice in campione]
    periodi["stazioni"] = (tempi_stazioni[campione], np.array(attive))
    inca = xr.open_zarr(DATASETS / "inca_pdi_6h.zarr", consolidated=None)
    tempi_inca = inca["valid_time"].values
    # INCA-v1 dal marzo 2011 (todo, 12/12): primo istante con dati cercato per bisezione nel mese.
    basso = indice_tempo(tempi_inca, np.datetime64("2011-03-01T00"))
    alto = indice_tempo(tempi_inca, np.datetime64("2011-04-01T00"))
    if np.isfinite(inca["t2m"][basso].values).any() or not np.isfinite(inca["t2m"][alto].values).any():
        raise SystemExit("INCA: inizio fuori dal marzo 2011")
    while alto - basso > 1:
        mezzo = (basso + alto) // 2
        if np.isfinite(inca["t2m"][mezzo].values).any():
            alto = mezzo
        else:
            basso = mezzo
    periodi["inca"] = (tempi_inca[alto], ultimo_finito(inca["t2m"], tempi_inca, passo=28))
    return periodi


def divisione_fold() -> dict[str, tuple[np.datetime64, np.datetime64, int]]:
    """Periodi del fold 94 di A27: date dei dati toccati dalle finestre di ogni parte."""
    metadata = json.loads(METADATA_A27.read_text(encoding="utf-8"))
    era5 = xr.open_zarr(DATASETS / "era5_slots_g_6h_quota.zarr", consolidated=None)
    tempi = era5["valid_time"].values
    durata = metadata["data"]["input_slots"] + metadata["data"]["output_slots"] - 1
    return {
        parte: (
            tempi[metadata["data"][parte]["primo"]],
            tempi[metadata["data"][parte]["ultimo"] + durata],
            int(metadata["data"][parte]["finestre"]),
        )
        for parte in ("train", "val", "test")
    }


def anno_decimale(istante: np.datetime64) -> float:
    giorno = istante.astype("datetime64[D]")
    anno = int(str(giorno)[:4])
    inizio = np.datetime64(f"{anno}-01-01")
    fine = np.datetime64(f"{anno + 1}-01-01")
    return anno + float((istante - inizio) / (fine - inizio))


def figura_fonti() -> None:
    periodi = periodi_fonti()
    fold = divisione_fold()
    imposta_carattere()
    fig = figura_cm(LARGHEZZA_CM, 10.4, dpi=DPI)
    asse = fig.add_axes((0.255, 0.20, 0.585, 0.73))
    inizio_asse, fine_asse = 2000.0, 2027.0
    # (chiave, nome, ruolo, ritardo in tempo reale). Ritardi da docs/OPERATIVITA.md, sezione 3.
    righe = [
        ("era5", "ERA5 reanalysis \u00b7 0.25\u00b0", "train", "~5 days"),
        ("era5_globale", "ERA5 global \u00b7 2\u00b0", "train", "~5 days"),
        ("ifs", "ECMWF IFS analyses \u00b7 0.25\u00b0", "vivo", "~6\u201311 h"),
        ("ifs_globale", "ECMWF IFS analyses \u00b7 2\u00b0", "vivo", "~6\u201311 h"),
        ("imerg", "NASA IMERG rain", "vivo", "~15 h"),
        ("nuvole", "Meteosat clouds", "vivo", "~15 min"),
        ("neve", "Satellite snow", "vivo", "~1 day"),
        ("stazioni", "Weather stations", "vivo", "~0.2\u20131 h"),
        ("inca", "INCA analysis \u00b7 1 km", "vivo", "not measured"),
    ]
    altezza = 0.56
    for posizione, (chiave, nome, ruolo, ritardo) in enumerate(righe):
        y = len(righe) - 1 - posizione
        colore = GRIGIO_MEDIO if ruolo == "train" else LAGO
        if chiave == "neve":
            colori_sensori = {1: "#7FB8B4", 2: LAGO, 3: PINO, 4: GELO}
            tratti_lunghi: dict[int, tuple[float, float]] = {}
            for codice, primo, ultimo in periodi["neve"]:
                x0, x1 = anno_decimale(primo), anno_decimale(ultimo)
                asse.barh(y, x1 - x0, left=x0, height=altezza, color=colori_sensori[codice], linewidth=0)
                if x1 - x0 > tratti_lunghi.get(codice, (0.0, 0.0))[1] - tratti_lunghi.get(codice, (0.0, 0.0))[0]:
                    tratti_lunghi[codice] = (x0, x1)
            for codice, (x0, x1) in tratti_lunghi.items():
                if x1 - x0 > 4:
                    asse.text((x0 + x1) / 2, y, NOMI_SENSORI[codice], fontsize=11, color=PANNELLO, ha="center", va="center")
        elif chiave == "stazioni":
            tempi, attive = periodi["stazioni"]
            x = np.array([anno_decimale(t) for t in tempi])
            altezze = altezza * attive / attive.max()
            asse.fill_between(x, y - altezze / 2, y + altezze / 2, step="mid", color=colore, linewidth=0)
        else:
            primo, ultimo = periodi[chiave]
            x0, x1 = anno_decimale(primo), anno_decimale(ultimo)
            asse.barh(y, x1 - x0, left=x0, height=altezza, color=colore, linewidth=0)
            if chiave in NOTE_FONTI:
                asse.text(x0 - 0.3, y, NOTE_FONTI[chiave], fontsize=11, color=TESTO_TENUE, ha="right", va="center")
        bordo_y = asse.get_yaxis_transform()
        asse.text(-0.015, y, nome, transform=bordo_y, fontsize=11.5, color=TESTO, ha="right", va="center")
        asse.text(1.025, y, ritardo, transform=bordo_y, fontsize=11, color=TESTO_TENUE if ruolo == "train" else LAGO, va="center")
    asse.text(1.025, len(righe) - 0.2, "LIVE DELAY", transform=asse.get_yaxis_transform(), fontsize=11, color=TESTO_TENUE, fontweight="semibold", fontfamily="Bahnschrift", va="bottom")
    # Divisione del fold 94 in basso: addestramento, validazione, test.
    y_fold = -1.15
    colori_fold = {"train": GRIGIO_CHIARO, "val": ACCENTO, "test": PRUGNA}
    for parte, (primo, ultimo, _finestre) in fold.items():
        x0, x1 = anno_decimale(primo), anno_decimale(ultimo)
        asse.barh(y_fold, x1 - x0, left=x0, height=altezza, color=colori_fold[parte], linewidth=0)
    x_train = anno_decimale(fold["train"][0])
    asse.text(x_train + 0.3, y_fold, f"training: {fold['train'][2]:,} windows of 41 times", fontsize=11, color=TESTO, va="center")
    bordo_y = asse.get_yaxis_transform()
    asse.text(-0.015, y_fold, "Training split", transform=bordo_y, fontsize=11.5, color=TESTO, fontweight="semibold", ha="right", va="center")
    val, test = fold["val"], fold["test"]
    asse.text(1.025, y_fold, f"val {val[2]} \u00b7 test {test[2]}", transform=bordo_y, fontsize=11, color=ACCENTO_SCURO, va="center")
    asse.axhline(-0.5, color=BORDO, linewidth=0.8)
    asse.set_ylim(y_fold - 0.55, len(righe) - 0.4)
    asse.set_xlim(inizio_asse, fine_asse)
    asse.set_yticks([])
    asse.set_xticks(range(2002, 2027, 4))
    asse.tick_params(axis="x", labelsize=11, colors=TESTO_TENUE, length=0)
    asse.grid(axis="x", color=PANNELLO_SCURO, linewidth=0.8)
    asse.set_axisbelow(True)
    for bordo in asse.spines.values():
        bordo.set_visible(False)
    fig.text(0.255, 0.075, "\u25a0 training history and target", fontsize=11, color=GRIGIO_MEDIO, va="center")
    fig.text(0.505, 0.075, "\u25a0 live inputs at forecast time", fontsize=11, color=LAGO, va="center")
    fig.text(0.255, 0.025, f"First to last time with data in the stores; stations: how many report (up to {int(periodi['stazioni'][1].max()):,}), {len(periodi['stazioni'][0])} sampled times.", fontsize=11, color=TESTO_TENUE, va="center")
    salva_png(fig, "05_dati_fonti.png")
    plt.close(fig)
    riepilogo = {
        chiave: (str(valore[0])[:10], str(valore[1])[:10])
        for chiave, valore in periodi.items()
        if chiave not in ("neve", "stazioni")
    }
    riepilogo["neve"] = [(NOMI_SENSORI[codice], str(a)[:10], str(b)[:10]) for codice, a, b in periodi["neve"] if (b - a) > np.timedelta64(365, "D")]
    riepilogo["stazioni_max"] = int(periodi["stazioni"][1].max())
    riepilogo["fold"] = {parte: (str(a)[:13], str(b)[:13], n) for parte, (a, b, n) in fold.items()}
    print("fonti:", json.dumps(riepilogo, indent=1))


def figura_finestra() -> None:
    imposta_carattere()
    fig = figura_cm(LARGHEZZA_CM, 8.4, dpi=DPI)
    asse = fig.add_axes((0.2, 0.12, 0.785, 0.72))
    ore_ingresso = np.arange(-(SLOT_INGRESSO - 1) * 6, 1, 6)
    ore_uscita = np.arange(6, 6 * SLOT_USCITA + 1, 6)
    # (nome, istanti d'ingresso disponibili all'emissione, nota): mascherature della valutazione.
    righe = [
        ("IFS analyses \u00b7 0.25\u00b0 and 2\u00b0", SLOT_INGRESSO, ""),
        ("Meteosat clouds", SLOT_INGRESSO, ""),
        ("Weather stations", SLOT_INGRESSO, ""),
        ("INCA \u00b7 1 km", SLOT_INGRESSO, ""),
        ("NASA IMERG rain", SLOT_INGRESSO - IMERG_MASCHERATI, f"last {IMERG_MASCHERATI} not yet published"),
        ("Satellite snow", None, f"latest clear daily map, \u2265 {NEVE_RITARDO_GIORNI} days old"),
    ]
    bordo_y = asse.get_yaxis_transform()
    for posizione, (nome, disponibili, nota) in enumerate(righe):
        y = len(righe) - posizione
        if disponibili is None:
            fine = -24 * NEVE_RITARDO_GIORNI
            asse.add_patch(Rectangle((fine - 24 + 0.6, y - 0.3), 24 - 1.2, 0.6, facecolor=GELO, linewidth=0))
        else:
            for numero, ora in enumerate(ore_ingresso):
                presente = numero < disponibili
                asse.add_patch(
                    Rectangle(
                        (ora - 2.4, y - 0.3),
                        4.8,
                        0.6,
                        facecolor=LAGO if presente else PANNELLO,
                        edgecolor="none" if presente else GRIGIO_MEDIO,
                        linewidth=0.8,
                        linestyle=(0, (2, 1.5)),
                    )
                )
        if nota:
            asse.text(6, y, nota, fontsize=11, color=TESTO_TENUE, va="center")
        asse.text(-0.012, y, nome, transform=bordo_y, fontsize=11.5, color=TESTO, ha="right", va="center")
    y_uscita = 0
    for ora in ore_uscita:
        asse.add_patch(Rectangle((ora - 2.4, y_uscita - 0.3), 4.8, 0.6, facecolor=ACCENTO, linewidth=0))
    asse.text(-0.012, y_uscita, "Forecast", transform=bordo_y, fontsize=11.5, color=ACCENTO_SCURO, fontweight="semibold", ha="right", va="center")
    asse.axvline(0, color=TESTO, linewidth=1.2, ymin=0.1, ymax=0.9)
    cima = len(righe) + 0.8
    asse.text(0, cima, "issue time", fontsize=11, color=TESTO, ha="center", va="bottom", fontweight="semibold")
    asse.text(-63, cima, f"{SLOT_INGRESSO} input times, every 6 h (5 days + 6 h)", fontsize=11, color=LAGO, ha="center", va="bottom")
    asse.text(63, cima, f"{SLOT_USCITA} lead times, +6 h \u2026 +{6 * SLOT_USCITA} h", fontsize=11, color=ACCENTO_SCURO, ha="center", va="bottom")
    asse.text(124, -0.85, "T2m, rain, snow, cloud, wind \u00b7 at 1 km: T2m, dew point, wind", fontsize=11, color=TESTO_TENUE, ha="right", va="center")
    asse.set_xlim(-124, 124)
    asse.set_ylim(-1.25, len(righe) + 1.5)
    asse.set_yticks([])
    asse.set_xticks([-120, -96, -72, -48, -24, 0, 24, 48, 72, 96, 120])
    asse.set_xticklabels(["\u2212120 h", "\u221296 h", "\u221272 h", "\u221248 h", "\u221224 h", "0", "+24 h", "+48 h", "+72 h", "+96 h", "+120 h"])
    asse.tick_params(axis="x", labelsize=11, colors=TESTO_TENUE, length=0)
    for bordo in asse.spines.values():
        bordo.set_visible(False)
    salva_png(fig, "05_dati_finestra.png")
    plt.close(fig)


def figura_canali() -> None:
    metadata = json.loads(METADATA_A27.read_text(encoding="utf-8"))
    conteggi: dict[str, int] = {}
    for canale in metadata["channels"]:
        conteggi[canale["group"]] = conteggi.get(canale["group"], 0) + 1
    totale = int(metadata["in_channels"])
    if sum(conteggi.values()) != totale:
        raise SystemExit("canali del metadata non coerenti")
    # Gruppi del metadata riuniti per la lettura, nell'ordine della barra.
    gruppi = [
        ("weather state, 18 fields \u00d7 21 times", ("state",), LAGO),
        ("changes over 1, 3, 9 steps; wind speed", ("tendency", "wind_speed"), "#4FA39E"),
        ("IFS\u2192ERA5 monthly correction", ("correzione_ifs", "provenienza_ifs"), "#97CBC7"),
        ("IMERG rain, Meteosat clouds, availability", ("imerg", "imerg_disponibile", "nuvole_satellite", "nuvole_disponibile"), GELO),
        ("sun at 41 times; date and place", ("solar", "time", "latitude", "longitude"), LARICE),
        ("terrain; satellite snow", ("static", "topography", "neve_satellite"), PINO),
    ]
    usati = {gruppo for _, chiavi, _ in gruppi for gruppo in chiavi}
    if usati != set(conteggi):
        raise SystemExit(f"gruppi non disegnati: {set(conteggi) ^ usati}")
    stazioni = xr.open_zarr(DATASETS / "stazioni_punti_6h.zarr", consolidated=None)
    n_stazioni = len(anagrafica_stazioni(stazioni))
    globali = n_canali_era5_globale(SLOT_INGRESSO)
    inca = n_canali_inca(VARIABILI_INCA, SLOT_INGRESSO)

    imposta_carattere()
    fig = figura_cm(LARGHEZZA_CM, 8.2, dpi=DPI)
    asse = fig.add_axes((0.2, 0.04, 0.72, 0.84))
    asse.set_xlim(0, totale * 1.1)
    asse.set_ylim(-0.5, 5.2)
    bordo_y = asse.get_yaxis_transform()
    y_griglia, sinistra = 4.4, 0
    for numero, (nome, chiavi, colore) in enumerate(gruppi):
        quanti = sum(conteggi[chiave] for chiave in chiavi)
        asse.barh(y_griglia, quanti, left=sinistra, height=0.6, color=colore, edgecolor=SFONDO, linewidth=1.5)
        if quanti >= 60:
            asse.text(sinistra + quanti / 2, y_griglia, f"{quanti}", fontsize=11, color=PANNELLO, ha="center", va="center", fontweight="semibold")
        # Legenda a due colonne sotto la barra.
        colonna, riga = divmod(numero, 3)
        x, y = colonna * totale * 0.52, y_griglia - 0.62 - 0.42 * riga
        asse.add_patch(Rectangle((x, y - 0.13), 9, 0.26, facecolor=colore, linewidth=0))
        asse.text(x + 15, y, f"{quanti}  {nome}", fontsize=11, color=TESTO, va="center")
        sinistra += quanti
    asse.text(totale + 10, y_griglia, f"{totale}", fontsize=13, color=TESTO, fontweight="semibold", va="center")
    altre = [
        (1.75, "Global grid \u00b7 2\u00b0", globali, PRUGNA, f"{len(CAMPI_ERA5_GLOBALE)} fields \u00d7 21 times + 3 static"),
        (1.0, "INCA \u00b7 1 km", inca, ACCENTO, f"{len(VARIABILI_INCA)} fields \u00d7 21 times, value + availability, + 2 static"),
    ]
    for y, etichetta, quanti, colore, nota in altre:
        asse.barh(y, quanti, height=0.5, color=colore, linewidth=0)
        asse.text(quanti + 10, y, f"{quanti}", fontsize=13, color=TESTO, fontweight="semibold", va="center")
        asse.text(quanti + 62, y, nota, fontsize=11, color=TESTO_TENUE, va="center")
        asse.text(-0.012, y, etichetta, transform=bordo_y, fontsize=11.5, color=TESTO, ha="right", va="center")
    asse.text(-0.012, y_griglia, "Regional grid \u00b7 0.25\u00b0", transform=bordo_y, fontsize=11.5, color=TESTO, ha="right", va="center")
    asse.text(-0.012, 0.2, "Stations", transform=bordo_y, fontsize=11.5, color=TESTO, ha="right", va="center")
    asse.text(0, 0.2, f"{n_stazioni:,} tokens, one per station: exact place and height, T2m and 6-h rain at the 21 times", fontsize=11, color=TESTO, va="center")
    asse.text(0, 5.05, "INPUT CHANNELS PER CELL, PIXEL OR STATION", fontsize=11, color=TESTO_TENUE, fontweight="semibold", fontfamily="Bahnschrift", va="bottom")
    asse.set_xticks([])
    asse.set_yticks([])
    for bordo in asse.spines.values():
        bordo.set_visible(False)
    salva_png(fig, "05_dati_canali.png")
    plt.close(fig)
    print(f"canali: griglia {totale} {conteggi}; globale {globali}; INCA {inca}; stazioni {n_stazioni}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--istante", default="2026-03-12T00")
    parser.add_argument("--solo", choices=("griglie", "fonti", "finestra", "canali"))
    parser.add_argument("--readme", action="store_true", help="copia anche in image/README/")
    args = parser.parse_args()
    figure = {
        "griglie": lambda: figura_griglie(args.istante),
        "fonti": figura_fonti,
        "finestra": figura_finestra,
        "canali": figura_canali,
    }
    for nome, disegna in figure.items():
        if args.solo in (None, nome):
            disegna()
            if args.readme:
                CARTELLA_README.mkdir(parents=True, exist_ok=True)
                shutil.copy2(CARTELLA_MEDIA / f"05_dati_{nome}.png", CARTELLA_README / f"dati_{nome}.png")


if __name__ == "__main__":
    main()
