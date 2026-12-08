"""Verifica un checkpoint contro le stazioni vicine al punto (ARPAV, Bolzano, GeoSphere).

Per ogni finestra dello split interpola la previsione nel punto di ogni stazione, corregge la
temperatura per la quota reale e la confronta con l'osservazione allo stesso istante UTC; la
pioggia attesa a 6 ore (probabilita' x quantita') con la somma osservata delle 6 ore precedenti.
Lo stesso confronto fatto con ERA5 (il bersaglio) dice quanto della differenza viene dalla
griglia a 0,25 gradi e non dalla previsione.

Uso:
    python scripts/verifica_stazioni.py --config configs/h_6h_base.yaml [--raggio-km 60]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from dwf.config import Config
from dwf.data.dataset import (
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    sample_starts,
    split_baselines,
)
from dwf.data.stazioni import distanza_km
from dwf.data.topography import quota_in_metri
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.osservazioni import leggi_stazioni, valori_agli_slot
from dwf.punto import VIGO_DI_CADORE, correggi_t2m_per_quota, interpola_al_punto
from dwf.registro import registra_esecuzione
from dwf.train import fold_dir, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SORGENTI = ("modello", "era5")


def campi_fisici(previsione, campione, layout, stats) -> dict[str, np.ndarray]:
    """t2m in gradi C e pioggia a 6 ore in mm (scadenza, lat, lon), previsti e ERA5."""
    t2m = stats.denormalize("t2m", layout.select(previsione, "t2m", "mean")[0].numpy())
    t2m_era5 = stats.denormalize("t2m", campione["target_t2m"].numpy())
    probabilita = torch.sigmoid(layout.select(previsione, "tp", "occurrence_logit"))[0].numpy()
    quantita = stats.denormalize("tp", layout.select(previsione, "tp", "amount")[0].numpy())
    tp_era5 = stats.denormalize("tp", campione["target_tp_amount"].numpy())
    return {
        "t2m_modello": t2m,
        "t2m_era5": t2m_era5,
        "tp_modello": 1000.0 * np.maximum(quantita, 0.0) * probabilita,
        "tp_era5": 1000.0 * np.maximum(tp_era5, 0.0),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--raggio-km", type=float, default=60.0)
    parser.add_argument("--stazioni", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    reader = build_reader(config, input_layout)
    starts = sample_starts(config, args.fold, args.split)[: args.max_windows]
    n_ingresso, n_uscita = config.windows.input_slots, config.windows.output_slots
    quota_griglia = quota_in_metri(reader.static["z"])
    latitudini, longitudini = reader.latitudes, reader.longitudes

    serie = {
        stazione: tabella
        for stazione, tabella in leggi_stazioni(args.stazioni).items()
        if distanza_km(*VIGO_DI_CADORE, stazione.lat, stazione.lon) <= args.raggio_km
    }
    istanti = sorted(
        {
            reader.valid_time(inizio + n_ingresso + passo)
            for inizio in starts
            for passo in range(n_uscita)
        }
    )
    posizione_istante = {istante: indice for indice, istante in enumerate(istanti)}
    osservati = {
        stazione: valori_agli_slot(tabella, istanti) for stazione, tabella in serie.items()
    }
    quote_punto = {
        stazione: float(
            interpola_al_punto(quota_griglia, latitudini, longitudini, stazione.lat, stazione.lon)
        )
        for stazione in serie
    }
    print(f"{len(serie)} stazioni entro {args.raggio_km} km, {len(starts)} finestre")

    # somme[stazione][variabile_sorgente] = (|errore|, errore, n) per scadenza
    somme = {
        stazione: {
            f"{variabile}_{sorgente}": np.zeros((3, n_uscita))
            for variabile in ("t2m", "tp")
            for sorgente in SORGENTI
        }
        for stazione in serie
    }
    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        starts,
        reader,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
    )
    network.eval()
    for posizione, inizio in enumerate(starts):
        campione = dataset[posizione]
        _, riferimenti = split_baselines(campione)
        previsione = output_layout.apply_anchor(
            uscita_grossa(chiama_rete(network, campione, aggiungi_lotto=True)),
            {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
        )
        campi = campi_fisici(previsione, campione, output_layout, stats)
        colonne = [
            posizione_istante[reader.valid_time(inizio + n_ingresso + passo)]
            for passo in range(n_uscita)
        ]
        for stazione in serie:
            t2m_oss, tp_oss = (valori[colonne] for valori in osservati[stazione])
            for sorgente in SORGENTI:
                t2m = correggi_t2m_per_quota(
                    interpola_al_punto(
                        campi[f"t2m_{sorgente}"],
                        latitudini,
                        longitudini,
                        stazione.lat,
                        stazione.lon,
                    ),
                    quote_punto[stazione],
                    stazione.quota_m,
                )
                tp = interpola_al_punto(
                    campi[f"tp_{sorgente}"], latitudini, longitudini, stazione.lat, stazione.lon
                )
                for variabile, previsto, vero in (("t2m", t2m, t2m_oss), ("tp", tp, tp_oss)):
                    errore = previsto - vero
                    valido = np.isfinite(errore)
                    accumulo = somme[stazione][f"{variabile}_{sorgente}"]
                    accumulo[0] += np.where(valido, np.abs(errore), 0.0)
                    accumulo[1] += np.where(valido, errore, 0.0)
                    accumulo[2] += valido
        if posizione == 0 or (posizione + 1) % 50 == 0:
            print(f"  {posizione + 1}/{len(starts)} finestre", flush=True)

    uscita = fold_dir(config, args.fold) / f"verifica_stazioni_{args.split}.csv"
    with uscita.open("w", newline="", encoding="utf-8") as file:
        scrittore = csv.writer(file)
        scrittore.writerow(
            [
                "fonte",
                "stazione",
                "nome",
                "quota_m",
                "distanza_km",
                "variabile",
                "sorgente",
                "scadenza_h",
                "mae",
                "bias",
                "n",
            ]
        )
        for stazione, accumuli in somme.items():
            km = distanza_km(*VIGO_DI_CADORE, stazione.lat, stazione.lon)
            for chiave, (assoluti, errori, numeri) in accumuli.items():
                variabile, sorgente = chiave.split("_")
                for passo in range(n_uscita):
                    n = numeri[passo]
                    scrittore.writerow(
                        [
                            stazione.fonte,
                            stazione.id,
                            stazione.nome,
                            stazione.quota_m,
                            round(km, 1),
                            variabile,
                            sorgente,
                            6 * (passo + 1),
                            assoluti[passo] / n if n else "",
                            errori[passo] / n if n else "",
                            int(n),
                        ]
                    )
    print(f"tabella per scadenza: {uscita}")

    print(
        f"\n{'stazione':<34} {'quota':>6} {'km':>5} {'n':>5} "
        f"{'T MAE mod':>9} {'T MAE era5':>10} {'T bias mod':>10} "
        f"{'P MAE mod':>9} {'P MAE era5':>10}"
    )
    totali = {chiave: np.zeros(3) for chiave in somme[next(iter(somme))]} if somme else {}
    for stazione in sorted(serie, key=lambda s: distanza_km(*VIGO_DI_CADORE, s.lat, s.lon)):
        riga = {chiave: valori.sum(axis=1) for chiave, valori in somme[stazione].items()}
        for chiave, valori in riga.items():
            totali[chiave] += valori

        def mae(chiave: str, riga=riga) -> float:
            return riga[chiave][0] / riga[chiave][2] if riga[chiave][2] else float("nan")

        bias_t = (
            riga["t2m_modello"][1] / riga["t2m_modello"][2]
            if riga["t2m_modello"][2]
            else float("nan")
        )
        print(
            f"{stazione.fonte[:3]} {stazione.nome[:30]:<30} {stazione.quota_m:>6.0f} "
            f"{distanza_km(*VIGO_DI_CADORE, stazione.lat, stazione.lon):>5.1f} "
            f"{int(riga['t2m_modello'][2]):>5} {mae('t2m_modello'):>9.2f} {mae('t2m_era5'):>10.2f} "
            f"{bias_t:>10.2f} {mae('tp_modello'):>9.2f} {mae('tp_era5'):>10.2f}"
        )
    if totali:
        print(
            "TUTTE: "
            + ", ".join(
                f"{chiave} MAE {valori[0] / valori[2]:.3f} bias {valori[1] / valori[2]:+.3f} "
                f"(n {int(valori[2])})"
                for chiave, valori in totali.items()
                if valori[2]
            )
        )


if __name__ == "__main__":
    with registra_esecuzione("verifica_stazioni"):
        main()
