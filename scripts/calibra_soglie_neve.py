"""S0: soglie di decisione della neve fresca a 24 h tarate sulla validazione (todo 7.1, S0).

Per ogni gruppo e soglia del contratto (1/10/20 mm di SWE) cerca la soglia sul previsto che
da' la stessa frequenza di eventi dell'osservato nella prima meta' delle finestre di
validazione, e la giudica sulla seconda meta' (separate da tanti giorni quanti ne prevede una
finestra, per non condividere giorni verificati). Vale per la SWE attesa e, se il modello le
ha, per le probabilita' delle teste per soglia. I campi per cella restano in
`neve24_campi_<split>.npz` del fold, legati ai pesi.

Uso:
    python scripts/calibra_soglie_neve.py --config configs/h_6h_muon_testa.yaml --fold 94
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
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
from dwf.data.topography import quota_in_metri
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM, metriche_da_conteggi, somme_24h
from dwf.persistence import WEIGHTS_NAME
from dwf.registro import registra_esecuzione
from dwf.train import fold_dir, load_checkpoint
from dwf.valutazione_quota import gruppi_di_valutazione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRUPPI = ("dominio/tutte", "dominio/>1700", "dolomiti/tutte", "dolomiti/>1700")


def _conteggi(previsto: np.ndarray, osservato: np.ndarray) -> np.ndarray:
    return np.array([
        np.count_nonzero(previsto & osservato),
        np.count_nonzero(previsto & ~osservato),
        np.count_nonzero(~previsto & osservato),
        np.count_nonzero(~previsto & ~osservato),
    ])


def giorni_per_cella(
    vera_mm: np.ndarray, attesa_mm: np.ndarray, teste_6h: list[np.ndarray], celle: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """SWE a 24 h vera e attesa (giorni, celle) e teste per soglia (soglia, giorni, celle).

    I giorni sono quelli coperti dagli slot previsti (2 o 7); la testa si legge alla scadenza
    che chiude ciascuna somma.
    """
    osservati = somme_24h(vera_mm)
    giorni = osservati.shape[0]
    fine_giorno = SLOT_PER_GIORNO * np.arange(1, giorni + 1) - 1

    def per_cella(valori: np.ndarray) -> np.ndarray:
        return valori.reshape(giorni, -1)[:, celle]

    teste = np.stack([per_cella(testa[fine_giorno]) for testa in teste_6h]) if teste_6h else None
    return per_cella(osservati), per_cella(somme_24h(attesa_mm)), teste


@torch.no_grad()
def campi_di_validazione(config: Config, fold: int, split: str) -> dict[str, np.ndarray]:
    """SWE osservata e attesa a 24 h, piu' le probabilita' delle teste, sulle celle dei gruppi."""
    network, stats, input_layout, layout = load_checkpoint(config, fold)
    reader = build_reader(config, input_layout)
    starts = sample_starts(config, fold, split)
    gruppi = gruppi_di_valutazione(
        quota_in_metri(reader.static["z"]),
        reader.static["lsm"],
        reader.latitudes,
        reader.longitudes,
        center_lat=config.training.spatial_weighting.focus_lat,
        center_lon=config.training.spatial_weighting.focus_lon,
        radius_deg=config.training.spatial_weighting.focus_radius_deg,
    )
    maschere = np.stack([gruppi.maschere[gruppi.nomi.index(nome)] for nome in GRUPPI])
    celle = np.flatnonzero(maschere.any(axis=0))

    archivio = fold_dir(config, fold) / f"neve24_campi_{split}.npz"
    impronta = hashlib.sha256((fold_dir(config, fold) / WEIGHTS_NAME).read_bytes()).hexdigest()
    if archivio.exists():
        salvato = np.load(archivio, allow_pickle=False)
        if str(salvato["impronta_pesi"]) == impronta and salvato["starts"].tolist() == starts:
            print(f"campi riusati da {archivio}")
            return dict(salvato)

    dataset = WeatherWindowDataset(
        config, input_layout, stats, starts, reader,
        crop_size=None, crops_per_window=1, seed=config.training.seed, deterministic_crops=True,
    )
    teste = layout.threshold_components("sf")
    network.eval()
    osservati, attesi, probabilita = [], [], []
    inizio = time.perf_counter()
    for posizione in range(len(starts)):
        campione = dataset[posizione]
        _, riferimenti = split_baselines(campione)
        previsione = layout.apply_anchor(
            uscita_grossa(chiama_rete(network, campione, aggiungi_lotto=True)),
            {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
        )
        quantita_vera = np.maximum(stats.denormalize("tp", campione["target_tp_amount"].numpy()), 0)
        vera_mm = 1000.0 * quantita_vera * campione["target_sf_fraction"].numpy()
        p_prec = torch.sigmoid(layout.select(previsione, "tp", "occurrence_logit"))[0].numpy()
        quantita = np.maximum(
            stats.denormalize("tp", layout.select(previsione, "tp", "amount")[0].numpy()), 0
        )
        frazione = torch.sigmoid(layout.select(previsione, "sf", "fraction_logit"))[0].numpy()
        osservato, atteso, teste_giorno = giorni_per_cella(
            vera_mm,
            1000.0 * quantita * frazione * p_prec,
            [torch.sigmoid(layout.select(previsione, "sf", c))[0].numpy() for c in teste],
            celle,
        )
        osservati.append(osservato)
        attesi.append(atteso)
        if teste_giorno is not None:
            probabilita.append(teste_giorno)
        if posizione == 0 or (posizione + 1) % 20 == 0:
            trascorso = time.perf_counter() - inizio
            print(f"  {posizione + 1}/{len(starts)} finestre, {trascorso:.0f} s", flush=True)

    campi = {
        "starts": np.array(starts),
        "impronta_pesi": np.array(impronta),
        "gruppi": np.array(GRUPPI),
        "maschere": maschere.reshape(len(GRUPPI), -1)[:, celle],
        "osservati": np.stack(osservati).astype(np.float32),
        "attesi": np.stack(attesi).astype(np.float32),
    }
    if teste:
        campi["teste"] = np.stack(probabilita).astype(np.float32)
    np.savez_compressed(archivio, **campi)
    print(f"campi salvati in {archivio}")
    return campi


def calibra(campi: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """Soglia a frequenza uguale sulla prima meta', giudicata sulla seconda."""
    finestre, giorni = campi["osservati"].shape[:2]
    # Finestre a 6 ore: a questa distanza quelle ai lati del taglio non condividono giorni.
    separazione = giorni * SLOT_PER_GIORNO
    taglio = finestre // 2
    taratura = slice(0, taglio - separazione // 2)
    prova = slice(taglio + separazione // 2, finestre)
    previsioni = {"attesa": (campi["attesi"], list(SOGLIE_MM))}
    if "teste" in campi:
        for indice, soglia in enumerate(SOGLIE_MM):
            previsioni[f"testa {soglia:.0f} mm"] = (campi["teste"][:, indice], [0.5])
    righe = []
    for posizione, gruppo in enumerate(campi["gruppi"].tolist()):
        maschera = campi["maschere"][posizione]
        for soglia in SOGLIE_MM:
            oss_t = campi["osservati"][taratura][..., maschera] >= soglia
            oss_p = campi["osservati"][prova][..., maschera] >= soglia
            for nome, (valori, decisioni) in previsioni.items():
                if nome.startswith("testa") and not nome.startswith(f"testa {soglia:.0f} "):
                    continue
                grezza = decisioni[0] if nome.startswith("testa") else soglia
                prev_t = valori[taratura][..., maschera]
                prev_p = valori[prova][..., maschera]
                frequenza = float(oss_t.mean())
                tarata = float(np.quantile(prev_t, 1.0 - frequenza)) if frequenza > 0 else np.nan
                for etichetta, decisione in (("grezza", grezza), ("tarata", tarata)):
                    if not np.isfinite(decisione):
                        continue
                    metriche = metriche_da_conteggi(_conteggi(prev_p >= decisione, oss_p))
                    righe.append({
                        "gruppo": gruppo, "soglia_mm": soglia, "previsione": nome,
                        "decisione": etichetta, "valore": decisione,
                        "eventi_prova": int(oss_p.sum()), **metriche,
                    })
    return righe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = Config.load(args.config, project_root=PROJECT_ROOT)

    righe = calibra(campi_di_validazione(config, args.fold, args.split))
    print(
        f"\n{'gruppo':<16} {'soglia':>6} {'previsione':<14} {'decisione':<8} {'valore':>8} "
        f"{'eventi':>7} {'POD':>6} {'FAR':>6} {'bias':>6} {'SEDI':>6}"
    )
    for riga in righe:
        falsi = riga["falsi_allarmi"] / max(riga["successi"] + riga["falsi_allarmi"], 1)
        print(
            f"{riga['gruppo']:<16} {riga['soglia_mm']:>6.0f} {riga['previsione']:<14} "
            f"{riga['decisione']:<8} {riga['valore']:>8.3f} {riga['eventi_prova']:>7} "
            f"{riga['tasso_successi']:>6.3f} {falsi:>6.3f} {riga['bias_frequenza']:>6.2f} "
            f"{riga['sedi']:>6.3f}"
        )
    uscita = fold_dir(config, args.fold) / f"soglie_neve_calibrate_{args.split}.json"
    uscita.write_text(json.dumps(righe, indent=1, default=float), encoding="utf-8")
    print(f"\nsalvate in {uscita}")


if __name__ == "__main__":
    with registra_esecuzione("calibra_soglie_neve"):
        main()
