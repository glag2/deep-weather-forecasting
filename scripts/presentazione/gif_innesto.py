"""GIF di INCA: la stessa previsione a 28 km e a 1 km, giudicata alle stazioni di fondovalle.

Legge le uscite di un'emissione: la temperatura a 2 m a 1 km della versione con INCA, con la sua
orografia (`datasets/previsioni/<emissione>_h_6h_5g_innesto_1km.npz`), e i campi delle Dolomiti del
modello congelato della stessa emissione (`_h_6h_5g_finale_dolomiti.npz`, celle da 0,25 gradi alla
quota del modello). In alto le due mappe affiancate attorno a Vigo, col rilievo a 1 km in ombra,
animate sulle sole scadenze gia' osservate. Sotto, alle tre stazioni ARPAV di fondovalle attorno a
Vigo (nessuna e' a Vigo), la t2m osservata dello store recente delle stazioni
(`datasets/stazioni_punti_recente.zarr`: per le ARPAV la media dell'ora che finisce allo slot, la
verita' dei numeri pubblicati prima del 06/12, non il valore all'istante che dal 06/12 usa
`scripts/verifica_p_stazioni.py`) contro le due
previsioni riportate alla quota della stazione: il pixel a 1 km piu' vicino col gradiente di
`dwf.punto`, come `scripts/valuta_innesto.py`, e il prodotto al punto del modello congelato
(`dwf.punto.previsione_al_punto`, come la tabella del giorno). Un'ora senza osservazione resta un
buco nella serie e fuori dall'errore assoluto medio, calcolato qui sulle coppie mostrate; accanto,
lo stesso errore, con lo stesso metodo e sulle stesse ore, a tutte le stazioni ARPAV del riquadro
a 1 km (entro 1 km da un pixel, come `scripts/valuta_innesto.py`; INCA non le usa). Le scritte
sono ferme dal primo fotogramma: si muovono solo le mappe e il cursore sulle serie. Nelle scritte
niente codici interni.

Uso:
    python scripts/presentazione/gif_innesto.py [--emissione 2026-12-02T00]

Senza `--emissione` vale la prima emissione con le uscite dei due modelli, la piu' osservata.
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    BORDO,
    GRIGLIA,
    LAGO,
    PANNELLO,
    PROJECT_ROOT,
    TEMPERATURA,
    TESTO,
    TESTO_TENUE,
    VIGO,
    figura_cm,
    immagine_della_figura,
    imposta_carattere,
    ombreggiatura,
    salva_gif,
)
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.text import Text

from dwf.data.stazioni import RAGGIO_TERRA_KM
from dwf.data.topography import quota_in_metri
from dwf.punto import correggi_t2m_per_quota, previsione_al_punto

CARTELLA = PROJECT_ROOT / "datasets" / "previsioni"
# Osservazioni recenti alle stazioni, lo store della verifica di P (`scripts/verifica_p_stazioni.py`).
STORE_STAZIONI = PROJECT_ROOT / "datasets" / "stazioni_punti_recente.zarr"
STATICI = PROJECT_ROOT / "datasets" / "era5_static.zarr"
# Riquadro dell'immagine sulla diapositiva 13 (`contenuti.py`) in cm: i punti sono quelli proiettati.
LARGHEZZA_CM, ALTEZZA_CM = 17.4, 9.94
DPI = 164
PASSI_TRANSIZIONE = 4
DURATA_MS = 80
PAUSA_MS = 650
FERMO_FINALE_MS = 2600
# Stazioni ARPAV di fondovalle attorno a Vigo: nome nello store, nome sulla figura e scostamento
# in punti della scritta dal triangolo sulla mappa.
STAZIONI = (
    ("Domegge di Cadore", "Domegge", (0, -7)),
    ("Auronzo", "Auronzo", (-6, 0)),
    ("Santo Stefano di Cadore", "Santo Stefano", (6, 0)),
)
# Oltre questa distanza dal pixel piu' vicino la stazione e' fuori dal riquadro a 1 km (`valuta_innesto.py`).
DISTANZA_MASSIMA_KM = 1.0
# Mappe attorno a Vigo e alle stazioni (ovest, est, sud, nord in gradi), dentro il riquadro a 1 km:
# qualche cella da 28 km intera e i quattro punti distinti alla misura della diapositiva.
RIQUADRO_MAPPE = (12.06, 13.08, 46.20, 46.82)
ALTEZZA_MAPPE_CM = 4.65
# Riferimenti per orientarsi sulla mappa da 28 km, coordinate dei centri abitati.
LUOGHI = (
    ("Bolzano", 46.4983, 11.3548),
    ("Cortina", 46.5405, 12.1357),
    ("Belluno", 46.1426, 12.2167),
    ("Lienz", 46.8297, 12.7697),
    ("Innsbruck", 47.2692, 11.4041),
)
# Nero trasparente sui versanti in ombra, niente sui versanti al sole.
OMBRA = LinearSegmentedColormap.from_list("ombra", [(0, 0, 0, 0.34), (0, 0, 0, 0.0)])


def prima_emissione() -> datetime:
    """La prima emissione con le uscite a 1 km e i campi del modello congelato: la piu' osservata."""
    for file in sorted(CARTELLA.glob("*_h_6h_5g_innesto_1km.npz")):
        if (CARTELLA / f"{file.name[:10]}_h_6h_5g_finale_dolomiti.npz").exists():
            return datetime.strptime(file.name[:10], "%Y%m%d%H")
    raise SystemExit(
        f"nessuna emissione con le uscite a 1 km e i campi del modello congelato in {CARTELLA}"
    )


def leggi(emissione: datetime) -> dict:
    """Campi a 1 km e da 28 km (scadenza, lat, lon) in gradi C, le loro quote e gli istanti."""
    radice = f"{CARTELLA / f'{emissione:%Y%m%d%H}'}"
    with np.load(f"{radice}_h_6h_5g_innesto_1km.npz") as fine:
        mancante, scala = int(fine["mancante"]), float(fine["scala"])
        dati = {
            "fine": np.where(fine["t2m"] == mancante, np.nan, fine["t2m"] * scala),
            "lat": np.asarray(fine["lat"], dtype=np.float64),
            "lon": np.asarray(fine["lon"], dtype=np.float64),
            "quota": np.asarray(fine["quota_m"], dtype=np.float64),
        }
    with np.load(f"{radice}_h_6h_5g_finale_dolomiti.npz") as grossa:
        dati["grossa"] = np.asarray(grossa["t2m"], dtype=np.float64)
        dati["lat_g"] = np.asarray(grossa["latitudini"], dtype=np.float64)
        dati["lon_g"] = np.asarray(grossa["longitudini"], dtype=np.float64)
        dati["istanti"] = pd.to_datetime(grossa["istanti_utc"], format="%Y-%m-%dT%H:%MZ")
        righe_colonne = grossa["riquadro"].tolist()
    if dati["fine"].shape[0] != len(dati["istanti"]):
        raise SystemExit(f"{emissione:%Y%m%d%H}: scadenze diverse fra le uscite a 1 km e a 28 km")
    # Quota delle celle come nella tabella del giorno: il geopotenziale statico in metri.
    with xr.open_zarr(STATICI, consolidated=None) as statici:
        dati["quota_g"] = quota_in_metri(
            statici["z"]
            .isel(latitude=slice(*righe_colonne[:2]), longitude=slice(*righe_colonne[2:]))
            .values
        )
    return dati


def previsioni_alla_stazione(
    dati: dict, lat: float, lon: float, quota: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Le due previsioni alla quota di una stazione, per scadenza; None fuori dal riquadro a 1 km.

    A 1 km: il pixel piu' vicino, entro `DISTANZA_MASSIMA_KM`, col gradiente di `dwf.punto`, come
    `scripts/valuta_innesto.py`. Modello congelato: il prodotto al punto della tabella del giorno,
    bilineare e gradiente dalla quota della griglia.
    """
    distanze = RAGGIO_TERRA_KM * np.hypot(
        np.radians(dati["lat"] - lat),
        np.radians(dati["lon"] - lon) * np.cos(np.radians((dati["lat"] + lat) / 2.0)),
    )
    y, x = np.unravel_index(int(np.argmin(distanze)), distanze.shape)
    if distanze[y, x] > DISTANZA_MASSIMA_KM:
        return None
    punto = previsione_al_punto(
        {"t2m": dati["grossa"]}, dati["lat_g"], dati["lon_g"], dati["quota_g"], lat, lon, quota
    )
    return correggi_t2m_per_quota(dati["fine"][:, y, x], dati["quota"][y, x], quota), punto["t2m"]


def stazioni(dati: dict) -> list[dict]:
    """Le tre stazioni con la t2m osservata e le due previsioni alla loro quota, per scadenza.

    Osservata: lo store recente agli istanti delle scadenze, NaN dove manca; le previsioni da
    `previsioni_alla_stazione`.
    """
    with xr.open_zarr(STORE_STAZIONI, consolidated=None) as store:
        voci = store.attrs["stazioni"]
        voci = json.loads(voci) if isinstance(voci, str) else list(voci)
        indici = []
        for nome, *_ in STAZIONI:
            trovate = [
                indice
                for indice, voce in enumerate(voci)
                if voce["nome"] == nome and voce["fonte"] == "arpav"
            ]
            if len(trovate) != 1:
                raise SystemExit(f"{STORE_STAZIONI.name}: {len(trovate)} stazioni ARPAV {nome!r}")
            indici.append(trovate[0])
        tempi = pd.DatetimeIndex(pd.to_datetime(store["valid_time"].values))
        posizioni = tempi.get_indexer(dati["istanti"])
        osservate = np.full((len(posizioni), len(indici)), np.nan)
        presenti = posizioni >= 0
        if presenti.any():
            osservate[presenti] = (
                store["t2m"].isel(slot=posizioni[presenti], stazione=indici).values
            )
    serie = []
    for colonna, ((_, breve, scostamento), indice) in enumerate(zip(STAZIONI, indici, strict=True)):
        voce = voci[indice]
        lat, lon, quota = float(voce["lat"]), float(voce["lon"]), float(voce["quota_m"])
        previste = previsioni_alla_stazione(dati, lat, lon, quota)
        if previste is None:
            raise SystemExit(f"{breve}: nessun pixel a 1 km entro {DISTANZA_MASSIMA_KM:g} km")
        serie.append(
            {
                "nome": breve,
                "scostamento": scostamento,
                "lat": lat,
                "lon": lon,
                "quota": quota,
                "osservata": osservate[:, colonna],
                "fine": previste[0],
                "grossa": previste[1],
            }
        )
    return serie


def errore_arpav_del_riquadro(dati: dict, scadenze: int) -> dict:
    """Errore assoluto medio delle due previsioni a tutte le stazioni ARPAV del riquadro a 1 km.

    Come per le tre stazioni e come in `scripts/valuta_innesto.py`: le ARPAV entro
    `DISTANZA_MASSIMA_KM` da un pixel (INCA non le usa), le previsioni di
    `previsioni_alla_stazione` e le prime `scadenze` ore; contano le ore con l'osservazione e le
    due previsioni.
    """
    with xr.open_zarr(STORE_STAZIONI, consolidated=None) as store:
        voci = store.attrs["stazioni"]
        voci = json.loads(voci) if isinstance(voci, str) else list(voci)
        indici, previste = [], []
        for indice, voce in enumerate(voci):
            if voce["fonte"] != "arpav":
                continue
            serie = previsioni_alla_stazione(
                dati, float(voce["lat"]), float(voce["lon"]), float(voce["quota_m"])
            )
            if serie is not None:
                indici.append(indice)
                previste.append(serie)
        tempi = pd.DatetimeIndex(pd.to_datetime(store["valid_time"].values))
        posizioni = tempi.get_indexer(dati["istanti"][:scadenze])
        osservate = np.full((scadenze, len(indici)), np.nan)
        presenti = posizioni >= 0
        if presenti.any():
            osservate[presenti] = (
                store["t2m"].isel(slot=posizioni[presenti], stazione=indici).values
            )
    fine = np.stack([serie[0][:scadenze] for serie in previste], axis=1)
    grossa = np.stack([serie[1][:scadenze] for serie in previste], axis=1)
    coppie = np.isfinite(osservate) & np.isfinite(fine) & np.isfinite(grossa)
    return {
        "nel_riquadro": len(indici),
        "stazioni": int(coppie.any(axis=0).sum()),
        "coppie": int(coppie.sum()),
        "fine": float(np.abs(fine - osservate)[coppie].mean()),
        "grossa": float(np.abs(grossa - osservate)[coppie].mean()),
    }


def bordi(centri: np.ndarray) -> np.ndarray:
    """Bordi delle celle da 0,25 gradi attorno ai centri, nello stesso verso."""
    passo = centri[1] - centri[0]
    return np.concatenate([centri - passo / 2.0, centri[-1:] + passo / 2.0])


def gradi(valore: float) -> str:
    """Gradi col segno tipografico: 0, +5, \u22125."""
    return f"{valore:+.0f}".replace("+0", "0").replace("-", "\u2212")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emissione", type=datetime.fromisoformat, default=None)
    args = parser.parse_args()
    imposta_carattere()
    emissione = args.emissione or prima_emissione()
    dati = leggi(emissione)
    serie = stazioni(dati)
    osservate = np.stack([stazione["osservata"] for stazione in serie], axis=1)
    con_dato = np.flatnonzero(np.isfinite(osservate).any(axis=1))
    if con_dato.size == 0:
        raise SystemExit(
            f"{STORE_STAZIONI.name}: nessuna osservazione delle tre stazioni dopo l'emissione"
        )
    # Solo le scadenze gia' osservate, fino all'ultima con almeno una stazione: i buchi prima restano.
    scadenze = int(con_dato[-1]) + 1
    istanti = dati["istanti"][:scadenze]
    ore = np.asarray((istanti - pd.Timestamp(emissione)) / pd.Timedelta(hours=1), dtype=np.float64)
    vere = osservate[:scadenze]
    previste = {
        chiave: np.stack([stazione[chiave][:scadenze] for stazione in serie], axis=1)
        for chiave in ("fine", "grossa")
    }
    # Errore di questa sola previsione sulle coppie mostrate: l'osservazione e le due previsioni.
    coppie = np.isfinite(vere) & np.isfinite(previste["fine"]) & np.isfinite(previste["grossa"])
    errore = {
        chiave: float(np.abs(valori - vere)[coppie].mean()) for chiave, valori in previste.items()
    }
    arpav = errore_arpav_del_riquadro(dati, scadenze)
    print(
        f"emissione {emissione:%d/%m/%Y %H} UTC: {scadenze} scadenze osservate, da +{ore[0]:.0f} a "
        f"+{ore[-1]:.0f} h (fino al {istanti[-1]:%d/%m %H} UTC), osservazioni da {STORE_STAZIONI.name}"
    )
    for numero, stazione in enumerate(serie):
        mancanti = [
            f"{istante:%d/%m %H}"
            for istante, valore in zip(istanti, vere[:, numero], strict=True)
            if not np.isfinite(valore)
        ]
        print(
            f"  {stazione['nome']} ({stazione['quota']:.0f} m): {scadenze - len(mancanti)}/{scadenze} ore osservate"
            + (f", mancano {', '.join(mancanti)} UTC" if mancanti else "")
        )
    print(
        f"errore assoluto medio alle 3 stazioni di fondovalle, {int(coppie.sum())} coppie: 1 km {errore['fine']:.2f} C, 28 km {errore['grossa']:.2f} C"
    )
    print(
        f"errore assoluto medio alle {arpav['stazioni']} stazioni ARPAV del riquadro a 1 km con osservazioni (su {arpav['nel_riquadro']}), {arpav['coppie']} coppie: 1 km {arpav['fine']:.2f} C, 28 km {arpav['grossa']:.2f} C"
    )

    ovest, est, sud, nord = RIQUADRO_MAPPE
    vicini = (
        (dati["lat"] >= sud - 0.05)
        & (dati["lat"] <= nord + 0.05)
        & (dati["lon"] >= ovest - 0.05)
        & (dati["lon"] <= est + 0.05)
    )
    righe, colonne = np.flatnonzero(vicini.any(axis=1)), np.flatnonzero(vicini.any(axis=0))
    taglio = (slice(righe[0], righe[-1] + 1), slice(colonne[0], colonne[-1] + 1))
    lat, lon = dati["lat"][taglio], dati["lon"][taglio]
    fine = dati["fine"][(slice(0, scadenze), *taglio)]
    grossa = dati["grossa"][:scadenze]
    dentro = (
        (dati["lat_g"][:, None] >= sud - 0.125)
        & (dati["lat_g"][:, None] <= nord + 0.125)
        & (dati["lon_g"][None, :] >= ovest - 0.125)
        & (dati["lon_g"][None, :] <= est + 0.125)
    )
    valori = np.concatenate([fine.ravel(), grossa[:, dentro].ravel()])
    limite = 5.0 * np.ceil(np.nanpercentile(np.abs(valori), 99) / 5.0)
    norma = Normalize(-limite, limite)
    ombra = ombreggiatura(dati["quota"], 1000.0)[taglio]

    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM, dpi=DPI)

    def posto(
        sinistra: float, basso: float, larghezza: float, altezza: float
    ) -> tuple[float, float, float, float]:
        """Rettangolo nella figura da centimetri sulla diapositiva."""
        return (
            sinistra / LARGHEZZA_CM,
            basso / ALTEZZA_CM,
            larghezza / LARGHEZZA_CM,
            altezza / ALTEZZA_CM,
        )

    def scrivi(sinistra: float, altezza: float, testo: str, **stile: object) -> Text:
        """Scritta ferma, centrata in verticale a `altezza` cm dal fondo."""
        return fig.text(sinistra / LARGHEZZA_CM, altezza / ALTEZZA_CM, testo, va="center", **stile)

    coseno = np.cos(np.radians((sud + nord) / 2.0))
    larghezza_mappa = ALTEZZA_MAPPE_CM * (est - ovest) * coseno / (nord - sud)
    alone = [withStroke(linewidth=2.4, foreground=PANNELLO, alpha=0.75)]
    pannelli = []
    for posizione, (titolo, colore) in enumerate(
        (("Frozen model \u00b7 28 km", LAGO), ("With INCA \u00b7 1 km", ACCENTO_SCURO))
    ):
        sinistra = 0.15 + posizione * (larghezza_mappa + 0.25)
        asse = fig.add_axes(posto(sinistra, 4.45, larghezza_mappa, ALTEZZA_MAPPE_CM))
        asse.set_axis_off()
        if posizione == 0:
            mappa = asse.pcolormesh(
                bordi(dati["lon_g"]),
                bordi(dati["lat_g"]),
                grossa[0],
                cmap=TEMPERATURA,
                norm=norma,
                shading="flat",
            )
        else:
            mappa = asse.pcolormesh(
                lon, lat, fine[0], cmap=TEMPERATURA, norm=norma, shading="nearest"
            )
        asse.pcolormesh(lon, lat, ombra, cmap=OMBRA, vmin=0.0, vmax=1.0, shading="nearest")
        if posizione == 0:
            for nome, luogo_lat, luogo_lon in LUOGHI:
                if ovest < luogo_lon < est and sud < luogo_lat < nord:
                    asse.plot(luogo_lon, luogo_lat, "o", color=TESTO, markersize=3.2, alpha=0.75)
                    asse.annotate(
                        nome,
                        (luogo_lon, luogo_lat),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        color=TESTO,
                        fontsize=11,
                        path_effects=alone,
                    )
        else:
            for stazione in serie:
                asse.plot(
                    stazione["lon"],
                    stazione["lat"],
                    "^",
                    color=TESTO,
                    markersize=6.5,
                    markeredgecolor=PANNELLO,
                    markeredgewidth=0.9,
                )
                destra, alto = stazione["scostamento"]
                asse.annotate(
                    stazione["nome"],
                    (stazione["lon"], stazione["lat"]),
                    xytext=(destra, alto),
                    textcoords="offset points",
                    ha="right" if destra < 0 else "left" if destra > 0 else "center",
                    va="top" if alto < 0 else "bottom" if alto > 0 else "center",
                    color=TESTO,
                    fontsize=11,
                    path_effects=alone,
                )
        asse.plot(
            VIGO[1],
            VIGO[0],
            "o",
            color=ACCENTO,
            markersize=7.5,
            markeredgecolor=PANNELLO,
            markeredgewidth=1.3,
        )
        asse.annotate(
            "Vigo di Cadore",
            (VIGO[1], VIGO[0]),
            xytext=(6, -6),
            textcoords="offset points",
            va="center",
            color=ACCENTO_SCURO,
            fontsize=11,
            fontweight="semibold",
            path_effects=alone,
        )
        asse.set_xlim(ovest, est)
        asse.set_ylim(sud, nord)
        asse.set_aspect(1.0 / coseno)
        scrivi(sinistra, 9.5, titolo, color=colore, fontsize=12.5, fontweight="semibold")
        pannelli.append(mappa)

    colonna = 0.15 + 2.0 * larghezza_mappa + 0.25 + 0.4
    scrivi(colonna, 9.5, "WindowGist forecast", color=TESTO, fontsize=12.5, fontweight="semibold")
    scrivi(
        colonna,
        9.05,
        f"issued {emissione.day} {emissione:%b %Y}, {emissione:%H} UTC",
        color=TESTO_TENUE,
        fontsize=11,
    )
    scrivi(colonna, 8.5, "2-m temperature", color=TESTO_TENUE, fontsize=11)
    # Rientra di poco: la prima tacca, centrata sul bordo, resta in colonna con le scritte.
    barra = fig.add_axes(posto(colonna + 0.25, 7.95, LARGHEZZA_CM - colonna - 1.05, 0.22))
    barra.imshow(
        np.linspace(-limite, limite, 256)[None],
        cmap=TEMPERATURA,
        aspect="auto",
        extent=(-limite, limite, 0, 1),
    )
    barra.set_yticks([])
    # Tacche intere: con un limite di 15 i quarti cadrebbero su 7,5 gradi.
    passo_barra = 5.0 if limite <= 10.0 else 10.0
    segni = np.arange(-passo_barra * np.floor(limite / passo_barra), limite + 0.1, passo_barra)
    barra.set_xticks(segni)
    barra.set_xticklabels(
        [gradi(valore) for valore in segni[:-1]] + [f"{gradi(segni[-1])} \u00b0C"]
    )
    barra.tick_params(colors=TESTO_TENUE, labelsize=11, length=0, pad=3)
    for lato in barra.spines.values():
        lato.set_visible(False)

    # Errore assoluto medio di questa sola previsione, calcolato qui sopra: alle tre stazioni qui
    # sotto e a tutte le ARPAV del riquadro a 1 km. Colonne nell'ordine delle mappe; il tratto sotto
    # ogni intestazione fa da legenda alla serie dello stesso colore.
    scrivi(colonna, 7.08, "Mean absolute error, \u00b0C,", color=TESTO_TENUE, fontsize=11)
    scrivi(colonna, 6.64, "this forecast only:", color=TESTO_TENUE, fontsize=11)
    scrivi(colonna, 5.9, "3 valley stations", color=TESTO, fontsize=11)
    scrivi(colonna, 5.42, f"{arpav['stazioni']} ARPAV stations", color=TESTO, fontsize=11)
    scrivi(colonna, 5.0, "with data, 1-km area", color=TESTO, fontsize=11)
    disegnatore = fig.canvas.get_renderer()
    for destra, chiave, colore, colore_cifra, spessore, intestazione in (
        (LARGHEZZA_CM - 1.6, "grossa", LAGO, LAGO, 1.8, "28 km"),
        (LARGHEZZA_CM - 0.2, "fine", ACCENTO, ACCENTO_SCURO, 2.0, "1 km"),
    ):
        titolo_colonna = scrivi(
            destra,
            6.64,
            intestazione,
            color=colore_cifra,
            fontsize=11.5,
            fontweight="semibold",
            ha="right",
        )
        estremi = titolo_colonna.get_window_extent(disegnatore).transformed(
            fig.transFigure.inverted()
        )
        fig.add_artist(
            Line2D(
                [estremi.x0, estremi.x1],
                [6.34 / ALTEZZA_CM] * 2,
                transform=fig.transFigure,
                color=colore,
                linewidth=spessore,
            )
        )
        for altezza, valore in ((5.9, errore[chiave]), (5.42, arpav[chiave])):
            scrivi(
                destra,
                altezza,
                f"{valore:.1f}",
                color=colore_cifra,
                fontsize=12.5,
                fontweight="semibold",
                ha="right",
            )
    fig.add_artist(
        Line2D(
            [
                colonna / LARGHEZZA_CM,
                (colonna + 0.3) / LARGHEZZA_CM,
                (colonna + 0.6) / LARGHEZZA_CM,
            ],
            [4.42 / ALTEZZA_CM] * 3,
            transform=fig.transFigure,
            color=TESTO,
            linewidth=1.3,
            marker="o",
            markevery=[1],
            markersize=3.4,
        )
    )
    scrivi(colonna + 0.8, 4.42, "observed (ARPAV)", color=TESTO, fontsize=11.5)

    tutte = np.concatenate([vere.ravel(), previste["fine"].ravel(), previste["grossa"].ravel()])
    basso, alto = np.floor(np.nanmin(tutte)) - 1.0, np.ceil(np.nanmax(tutte)) + 1.0
    segni_y = np.arange(5.0 * np.ceil(basso / 5.0), alto, 5.0)
    passo_giorni = 24.0 if ore[-1] - ore[0] <= 96.0 else 48.0
    mezzanotti = np.arange(24.0 * np.ceil(ore[0] / 24.0), ore[-1] + 1.0, passo_giorni)
    giorni = [emissione + timedelta(hours=float(ora)) for ora in mezzanotti]
    larghezza_serie = (LARGHEZZA_CM - 1.05 - 0.15 - 0.3 * (len(serie) - 1)) / len(serie)
    cursori, punti = [], []
    for numero, stazione in enumerate(serie):
        sinistra = 1.05 + numero * (larghezza_serie + 0.3)
        asse = fig.add_axes(posto(sinistra, 0.62, larghezza_serie, 2.76))
        asse.set_facecolor("none")
        for lato in ("top", "right"):
            asse.spines[lato].set_visible(False)
        for lato in ("left", "bottom"):
            asse.spines[lato].set_color(BORDO)
        asse.grid(color=GRIGLIA, linewidth=0.6)
        asse.plot(ore, previste["grossa"][:, numero], color=LAGO, linewidth=1.8)
        asse.plot(ore, previste["fine"][:, numero], color=ACCENTO, linewidth=2.0)
        # Un'ora senza osservazione resta vuota: nessun tratto la scavalca.
        asse.plot(ore, vere[:, numero], color=TESTO, linewidth=1.3, marker="o", markersize=3.4)
        asse.set_xlim(ore[0] - 3.0, ore[-1] + 3.0)
        asse.set_ylim(basso, alto)
        asse.set_xticks(mezzanotti)
        asse.set_xticklabels([f"{giorno.day} {giorno:%b}" for giorno in giorni])
        asse.set_yticks(segni_y)
        asse.set_yticklabels([gradi(valore) if numero == 0 else "" for valore in segni_y])
        asse.tick_params(colors=TESTO_TENUE, labelsize=11, length=2, pad=2)
        scrivi(
            sinistra,
            3.68,
            f"{stazione['nome']} \u00b7 {stazione['quota']:.0f} m",
            color=TESTO,
            fontsize=11.5,
        )
        cursori.append(asse.axvline(ore[0], color=TESTO_TENUE, linewidth=1.0))
        for chiave, colore in (("grossa", LAGO), ("fine", ACCENTO)):
            valori_serie = previste[chiave][:, numero]
            punto = asse.plot([ore[0]], [valori_serie[0]], "o", color=colore, markersize=5.5)[0]
            punti.append((punto, valori_serie))
    scrivi(0.15, 3.68, "\u00b0C", color=TESTO_TENUE, fontsize=11)

    fotogrammi, durate = [], []

    def mostra(indice: float, durata: int) -> None:
        prima, dopo = int(np.floor(indice)), int(np.ceil(indice))
        peso = indice - prima
        for mappa, campo in zip(pannelli, (grossa, fine), strict=True):
            mappa.set_array(((1.0 - peso) * campo[prima] + peso * campo[dopo]).ravel())
        ora = (1.0 - peso) * ore[prima] + peso * ore[dopo]
        for cursore in cursori:
            cursore.set_xdata([ora, ora])
        for punto, valori_serie in punti:
            punto.set_data([ora], [(1.0 - peso) * valori_serie[prima] + peso * valori_serie[dopo]])
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(durata)

    for passo in range(scadenze):
        if passo > 0:
            for sotto in range(1, PASSI_TRANSIZIONE):
                mostra(passo - 1 + sotto / PASSI_TRANSIZIONE, DURATA_MS)
        mostra(float(passo), FERMO_FINALE_MS if passo == scadenze - 1 else PAUSA_MS)
    print(
        salva_gif(fotogrammi, "11_innesto.gif", durate),
        f"{len(fotogrammi)} fotogrammi, scala \u00b1{limite:.0f} C",
    )


if __name__ == "__main__":
    main()
