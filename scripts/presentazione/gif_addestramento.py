"""GIF dell'addestramento: l'errore della previsione di temperatura a +36 h, epoca dopo epoca.

Rilegge i pesi tenuti dopo le epoche 0-11 e 40 di una corsa della ricetta finale con INCA a
1 km (`models/h_6h_5g_innesto/fold_94/istantanee/`, copiati durante la corsa), quelli della
migliore sulla validazione (52, i pesi della corsa) e dell'ultima (75, in `epoche/`), e con
ciascuno prevede la stessa finestra di validazione; la mappa e' l'errore della griglia grossa contro ERA5
sull'Europa. Il primo fotogramma e' il punto di partenza della rete, la persistenza diurna su cui
le teste sono ancorate (uscita nulla). La finestra predefinita e' quella della validazione con il
piu' grande errore di persistenza a +36 h sulla mappa: un cambio di tempo, dove l'apprendimento si
vede. Nelle scritte niente codici interni.

I campi d'errore vanno in cache (`datasets/presentazione/addestramento_<chiave>.npz`, chiave:
config, statistiche e pesi di ogni epoca, finestra): i rilanci ridisegnano soltanto. Gli errori
medi delle caselle vanno in `docs/presentazione/media/addestramento_errori.json`, fonte dei numeri
citati. Testi fissi dal primo fotogramma: si muovono la mappa e l'evidenza della casella.

Uso:
    python scripts/presentazione/gif_addestramento.py [--emissione 2026-03-12T00]
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime

import numpy as np
import xarray as xr
from grafica import (
    ACCENTO,
    BORDO,
    CARTELLA_MEDIA,
    PANNELLO_SCURO,
    PROJECT_ROOT,
    TEMPERATURA,
    TESTO,
    TESTO_TENUE,
    campi_statici,
    figura_cm,
    griglia,
    immagine_della_figura,
    imposta_carattere,
    salva_gif,
    sfondo_mappa,
)
from matplotlib.patches import FancyBboxPatch

from dwf.config import Config
from dwf.persistence import WEIGHTS_NAME, load_model
from dwf.slots import diurnal_reference_index

CONFIG = PROJECT_ROOT / "configs" / "h_6h_5g_innesto.yaml"
FOLD = 94
# Epoca -> cartella dei pesi nel fold: istantanee copiate in corsa, la migliore e l'ultima.
MIGLIORE, ULTIMA = 52, 75
PESI = {
    **{epoca: f"istantanee/epoca_{epoca:03d}" for epoca in (*range(12), 40)},
    MIGLIORE: ".",
    ULTIMA: f"epoche/epoca_{ULTIMA:03d}",
}
EPOCHE = tuple(PESI)
# Sesta uscita a 6 ore: +36 h dall'ultimo ingresso.
SCADENZA = 5
OVEST, EST, SUD, NORD = -15.0, 35.0, 35.0, 62.0
# Riquadro sulla diapositiva (contenuti.py), 700 pixel di larghezza: i punti sono quelli proiettati.
LARGHEZZA_CM, ALTEZZA_CM, LARGHEZZA = 11.0, 10.37, 700
LIMITE_C = 6.0
PASSI_TRANSIZIONE = 5
DURATA_MS = 60
PAUSA_MS = 750
FERMO_INIZIO_MS = 2200
FERMO_FINALE_MS = 4500
# Campi d'errore gia' calcolati; il JSON e' la fonte dei numeri delle caselle.
CACHE = PROJECT_ROOT / "datasets" / "presentazione"
NOME_JSON = "addestramento_errori.json"


def riquadro(latitudini: np.ndarray, longitudini: np.ndarray) -> tuple[slice, slice]:
    righe = np.flatnonzero((latitudini <= NORD) & (latitudini >= SUD))
    colonne = np.flatnonzero((longitudini >= OVEST) & (longitudini <= EST))
    return slice(righe[0], righe[-1] + 1), slice(colonne[0], colonne[-1] + 1)


def scegli_finestra(
    config: Config, starts: list[int], righe: slice, colonne: slice, emissione: datetime | None
) -> int:
    """Inizio della finestra emessa a `emissione`, o quella col piu' grande errore di persistenza."""
    store = xr.open_zarr(config.zarr_path, consolidated=None)
    t2m, tempi = store["t2m"], store["valid_time"].values
    ingressi = config.windows.input_slots
    if emissione is not None:
        for inizio in starts:
            if tempi[inizio + ingressi - 1] == np.datetime64(emissione):
                return inizio
        raise SystemExit(f"nessuna finestra di validazione emessa a {emissione:%Y-%m-%d %H:%M}")
    riferimento = diurnal_reference_index(SCADENZA, ingressi, config.time.slots_per_day)
    errori = []
    for inizio in starts:
        vero = t2m.isel(slot=inizio + ingressi + SCADENZA).values[righe, colonne]
        persistenza = t2m.isel(slot=inizio + riferimento).values[righe, colonne]
        errori.append(float(np.abs(vero - persistenza).mean()))
    return starts[int(np.argmax(errori))]


def errori_per_epoca(config: Config, inizio: int, righe: slice, colonne: slice) -> dict:
    """Errore a +36 h `(lat, lon)` del riquadro: persistenza, poi un campo per epoca."""
    # La rete serve solo quando manca la cache: torch si carica qui.
    import torch

    from dwf.data.dataset import WeatherWindowDataset, build_reader, chiama_rete, split_baselines
    from dwf.models.window_gist.innesto import uscita_grossa
    from dwf.train import load_checkpoint

    rete, stats, input_layout, output_layout = load_checkpoint(config, FOLD)
    lettore = build_reader(config, input_layout)
    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        [inizio],
        lettore,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
    )
    campione = dataset[0]
    _, riferimenti = split_baselines(campione)
    riferimenti = {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()}
    vero = stats.denormalize("t2m", campione["target_t2m"][SCADENZA].numpy())[righe, colonne]

    def errore(uscita: torch.Tensor) -> np.ndarray:
        previsione = output_layout.apply_anchor(uscita, riferimenti)
        media = output_layout.select(previsione, "t2m", "mean")[0, SCADENZA].numpy()
        return (stats.denormalize("t2m", media)[righe, colonne] - vero).astype(np.float32)

    cartella = config.fold_dir(FOLD)
    campi = {}
    with torch.no_grad():
        for epoca in EPOCHE:
            pesi, metadati = load_model(cartella / PESI[epoca])
            if metadati["epoch"] != epoca:
                raise SystemExit(f"pesi dell'epoca {epoca}: il metadata dice {metadati['epoch']}")
            rete.load_state_dict({nome: torch.from_numpy(valori) for nome, valori in pesi.items()})
            rete.eval()
            uscita = uscita_grossa(chiama_rete(rete, campione, aggiungi_lotto=True))
            if not campi:
                # Uscita nulla: la media e' l'ancora, cioe' la persistenza diurna.
                campi[None] = errore(torch.zeros_like(uscita))
            campi[epoca] = errore(uscita)
            print(f"epoca {epoca}: errore medio {np.abs(campi[epoca]).mean():.2f} C", flush=True)
    ingressi = config.windows.input_slots
    return {
        "campi": campi,
        "emissione": lettore.valid_time(inizio + ingressi - 1),
        "valido": lettore.valid_time(inizio + ingressi + SCADENZA),
    }


def impronta(config: Config, emissione: datetime | None) -> str:
    """Chiave della cache: config, statistiche e pesi di ogni epoca (dimensione e data), finestra."""
    cartella = config.fold_dir(FOLD)
    voci = [
        hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "piu' variabile" if emissione is None else emissione.isoformat(),
        SCADENZA,
        [OVEST, EST, SUD, NORD],
    ]
    pesi = [cartella / PESI[epoca] / WEIGHTS_NAME for epoca in EPOCHE]
    for file in (cartella / "norm_stats.parquet", *pesi):
        stato = file.stat()
        voci.append(f"{file.relative_to(cartella).as_posix()} {stato.st_size} {stato.st_mtime_ns}")
    return hashlib.sha256(json.dumps(voci).encode()).hexdigest()[:16]


def campi_d_errore(
    config: Config, emissione: datetime | None, righe: slice, colonne: slice
) -> dict:
    """Campi d'errore per epoca dalla cache; senza cache li calcola la rete e li mette in cache."""
    percorso = CACHE / f"addestramento_{impronta(config, emissione)}.npz"
    chiavi = [None, *EPOCHE]
    if percorso.exists():
        print(f"cache {percorso}: si ridisegna soltanto", flush=True)
        with np.load(percorso) as salvati:
            return {
                "campi": dict(zip(chiavi, salvati["campi"], strict=True)),
                "emissione": datetime.fromisoformat(str(salvati["emissione"])),
                "valido": datetime.fromisoformat(str(salvati["valido"])),
            }
    from dwf.data.dataset import sample_starts

    inizio = scegli_finestra(config, sample_starts(config, FOLD, "val"), righe, colonne, emissione)
    dati = errori_per_epoca(config, inizio, righe, colonne)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    parziale = percorso.with_suffix(".parziale")
    with parziale.open("wb") as file:
        np.savez(
            file,
            campi=np.stack([dati["campi"][chiave] for chiave in chiavi]),
            emissione=dati["emissione"].isoformat(),
            valido=dati["valido"].isoformat(),
        )
    parziale.replace(percorso)
    return dati


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--emissione",
        type=datetime.fromisoformat,
        default=None,
        help="ultimo ingresso della finestra di validazione (predefinita: la piu' variabile)",
    )
    args = parser.parse_args()
    imposta_carattere()
    config = Config.load(CONFIG, project_root=PROJECT_ROOT)
    latitudini, longitudini = griglia()
    righe, colonne = riquadro(latitudini, longitudini)
    dati = campi_d_errore(config, args.emissione, righe, colonne)
    chiavi = [None, *EPOCHE]
    medi = {chiave: float(np.abs(dati["campi"][chiave]).mean()) for chiave in chiavi}
    emissione, valido = dati["emissione"], dati["valido"]
    fonte = CARTELLA_MEDIA / NOME_JSON
    contenuto = {
        "descrizione": (
            "Errore assoluto medio della temperatura a 2 m prevista contro ERA5, media semplice sulle "
            "celle da 0,25 gradi del riquadro, stessa finestra di validazione per ogni epoca; epoca "
            "null = punto di partenza, la persistenza diurna (uscita nulla della rete). Scritto da "
            "scripts/presentazione/gif_addestramento.py."
        ),
        "configurazione": CONFIG.relative_to(PROJECT_ROOT).as_posix(),
        "emissione_utc": f"{emissione:%Y-%m-%dT%H:%M}",
        "valido_utc": f"{valido:%Y-%m-%dT%H:%M}",
        "scadenza_ore": round((valido - emissione).total_seconds() / 3600),
        "riquadro_gradi": {"ovest": OVEST, "est": EST, "sud": SUD, "nord": NORD},
        "errori_medi_c": [{"epoca": chiave, "errore": round(medi[chiave], 3)} for chiave in chiavi],
    }
    fonte.write_text(json.dumps(contenuto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    terra, quota = campi_statici()
    lat, lon = latitudini[righe], longitudini[colonne]

    fig = figura_cm(LARGHEZZA_CM, ALTEZZA_CM, dpi=(LARGHEZZA + 0.5) * 2.54 / LARGHEZZA_CM)
    asse = fig.add_axes((0.009, 0.267, 0.982, 0.608))
    asse.set_axis_off()
    sfondo_mappa(asse, lat, lon, terra[righe, colonne], quota[righe, colonne])
    estensione = (lon[0] - 0.125, lon[-1] + 0.125, lat[-1] - 0.125, lat[0] + 0.125)
    mappa = asse.imshow(
        np.zeros((lat.size, lon.size)),
        cmap=TEMPERATURA,
        vmin=-LIMITE_C,
        vmax=LIMITE_C,
        extent=estensione,
        origin="upper",
        interpolation="bilinear",
        alpha=0.82,
    )
    # La costa di nuovo sopra l'errore, che la coprirebbe.
    asse.contour(
        lon,
        lat,
        terra[righe, colonne],
        levels=[0.5],
        colors=[TESTO_TENUE],
        linewidths=0.5,
        alpha=0.55,
    )
    asse.set_aspect(1.0 / np.cos(np.radians((SUD + NORD) / 2.0)))
    asse.set_xlim(estensione[0], estensione[1])
    asse.set_ylim(estensione[2], estensione[3])

    # Intestazione fissa: quale corsa, quale campo, quale istante.
    fig.text(
        0.018,
        0.937,
        "Same recipe, run with INCA \u00b7 28-km grid",
        color=TESTO,
        fontsize=13,
        fontweight="semibold",
        va="baseline",
    )
    fig.text(
        0.018,
        0.892,
        f"36-h temperature error, valid {valido.day} {valido:%b %Y}, {valido:%H} UTC",
        color=TESTO_TENUE,
        fontsize=11,
        va="baseline",
    )

    barra = fig.add_axes((0.236, 0.229, 0.527, 0.024))
    barra.imshow(
        np.linspace(-LIMITE_C, LIMITE_C, 256)[None],
        cmap=TEMPERATURA,
        aspect="auto",
        extent=(-LIMITE_C, LIMITE_C, 0, 1),
    )
    barra.set_yticks([])
    barra.set_xticks([-LIMITE_C, -3, 0, 3, LIMITE_C])
    barra.set_xticklabels(
        [f"\u2212{LIMITE_C:.0f}", "\u22123", "0", "+3", f"+{LIMITE_C:.0f} \u00b0C"]
    )
    barra.tick_params(colors=TESTO_TENUE, labelsize=11, length=0, pad=2)
    for lato in barra.spines.values():
        lato.set_visible(False)
    fig.text(0.222, 0.241, "too cold", color=TESTO_TENUE, fontsize=11, ha="right", va="center")
    fig.text(0.778, 0.241, "too warm", color=TESTO_TENUE, fontsize=11, ha="left", va="center")

    # Caselle fisse dal primo fotogramma, partenza ed epoche con l'errore medio: si sposta l'evidenza.
    fig.text(
        0.017,
        0.139,
        "Mean error over the map, \u00b0C \u00b7 start = persistence",
        color=TESTO_TENUE,
        fontsize=11,
        va="baseline",
    )
    larghezze = [0.95 / LARGHEZZA_CM] + [0.6 / LARGHEZZA_CM] * len(EPOCHE)
    spazio = 0.045 / LARGHEZZA_CM
    x = (1.0 - sum(larghezze) - spazio * len(EPOCHE)) / 2
    caselle = []
    for chiave, larghezza in zip(chiavi, larghezze, strict=True):
        casella = FancyBboxPatch(
            (x, 0.019),
            larghezza,
            0.101,
            boxstyle="round,pad=0,rounding_size=0.006",
            transform=fig.transFigure,
            facecolor=PANNELLO_SCURO,
            edgecolor=BORDO,
            linewidth=0.6,
        )
        fig.patches.append(casella)
        caselle.append(casella)
        etichetta = "start" if chiave is None else str(chiave)
        for y, scritta, peso in (
            (0.0935, etichetta, "normal"),
            (0.0492, f"{medi[chiave]:.1f}", "semibold"),
        ):
            fig.text(
                x + larghezza / 2,
                y,
                scritta,
                color=TESTO,
                fontsize=11,
                fontweight=peso,
                ha="center",
                va="center",
            )
        x += larghezza + spazio

    fotogrammi, durate = [], []

    def mostra(posizione: int, campo: np.ndarray, durata: int) -> None:
        mappa.set_data(campo)
        for indice, casella in enumerate(caselle):
            casella.set_facecolor(ACCENTO if indice == posizione else PANNELLO_SCURO)
        fotogrammi.append(immagine_della_figura(fig))
        durate.append(durata)

    for posizione, chiave in enumerate(chiavi):
        campo = dati["campi"][chiave]
        if posizione > 0:
            precedente = dati["campi"][chiavi[posizione - 1]]
            for passo in range(1, PASSI_TRANSIZIONE):
                peso = passo / PASSI_TRANSIZIONE
                mostra(posizione, (1 - peso) * precedente + peso * campo, DURATA_MS)
        if posizione == 0:
            durata = FERMO_INIZIO_MS
        elif posizione == len(chiavi) - 1:
            durata = FERMO_FINALE_MS
        else:
            durata = PAUSA_MS
        mostra(posizione, campo, durata)
    percorso = salva_gif(fotogrammi, "08_addestramento.gif", durate)
    print(
        f"{percorso}: {len(fotogrammi)} fotogrammi, {sum(durate) / 1000:.1f} s, "
        f"{percorso.stat().st_size / 1e6:.1f} MB"
    )
    errori = ", ".join(
        f"{'partenza' if chiave is None else chiave} {medi[chiave]:.2f}" for chiave in chiavi
    )
    print(f"{fonte}: valida {valido:%Y-%m-%d %H} UTC; errori medi {errori}")


if __name__ == "__main__":
    main()
