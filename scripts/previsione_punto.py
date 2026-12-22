"""Previsione di un checkpoint a un punto, con la temperatura riportata alla quota reale.

La quota reale si legge dal tile Copernicus DEM GLO-30 in `datasets/dem/`, scaricato da
CDSE al primo uso; la quota della
griglia dal geopotenziale statico. Oggi gli ingressi vengono dallo store ERA5, quindi la
previsione e' una ricostruzione su un istante passato; con gli ingressi operativi lo
stesso percorso dara' la previsione di oggi.

Uso:
    python scripts/previsione_punto.py --config configs/h_feat_1_sole.yaml \
        --istante 2026-03-01T00:00 [--lat 46.5 --lon 12.5]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from dwf.config import Config
from dwf.credentials import load_env_file
from dwf.data.dataset import (
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    split_baselines,
)
from dwf.data.dem import assicura_tile
from dwf.data.topography import quota_in_metri
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.punto import PDI_CENTRO, previsione_al_punto, quota_da_tile
from dwf.train import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARTELLA_DEM = PROJECT_ROOT / "datasets" / "dem"


def indice_di_partenza(reader, istante: datetime, input_slots: int, totale: int) -> int:
    """Primo slot della finestra il cui ultimo ingresso e' `istante`."""
    istanti = [reader.valid_time(i).replace(tzinfo=UTC) for i in range(reader.n_slots)]
    if istante not in istanti:
        raise SystemExit(f"{istante:%Y-%m-%d %H:%M} non e' uno slot dello store")
    inizio = istanti.index(istante) - input_slots + 1
    if inizio < 0 or inizio + totale > len(istanti):
        raise SystemExit("Finestra fuori dallo store: servono ingressi e scadenze completi")
    return inizio


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--istante", type=datetime.fromisoformat, required=True,
                        help="Ultimo slot osservato, UTC")
    parser.add_argument("--lat", type=float, default=PDI_CENTRO[0])
    parser.add_argument("--lon", type=float, default=PDI_CENTRO[1])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    load_env_file(args.env_file)

    tile = assicura_tile(args.lat, args.lon, CARTELLA_DEM)
    quota_reale = quota_da_tile(tile, args.lat, args.lon)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    reader = build_reader(config, input_layout)
    istante = args.istante.replace(tzinfo=UTC)
    totale = config.windows.input_slots + config.windows.output_slots
    inizio = indice_di_partenza(reader, istante, config.windows.input_slots, totale)
    dataset = WeatherWindowDataset(
        config, input_layout, stats, [inizio], reader,
        crop_size=None, crops_per_window=1, seed=config.training.seed,
        deterministic_crops=True,
    )
    campione = dataset[0]
    _, riferimenti = split_baselines(campione)
    network.eval()
    previsione = output_layout.apply_anchor(
        uscita_grossa(chiama_rete(network, campione, aggiungi_lotto=True)),
        {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
    )

    def fisico(variabile: str) -> np.ndarray:
        valori = output_layout.select(previsione, variabile, "mean")[0].numpy()
        return valori * float(stats.std[variabile]) + float(stats.mean[variabile])

    u10, v10 = fisico("u10"), fisico("v10")
    probabilita = torch.sigmoid(output_layout.select(previsione, "tp", "occurrence_logit"))[0]
    quantita = output_layout.select(previsione, "tp", "amount")[0].numpy()
    campi = {
        "t2m": fisico("t2m"),
        "tcc": 100.0 * np.clip(fisico("tcc"), 0.0, 1.0),
        "vento": np.hypot(u10, v10),
        "prob_pioggia": probabilita.numpy(),
        "pioggia_mm": 1000.0 * np.maximum(stats.denormalize("tp", quantita), 0.0),
        "frazione_neve": torch.sigmoid(
            output_layout.select(previsione, "sf", "fraction_logit")
        )[0].numpy(),
    }
    serie = previsione_al_punto(
        campi, reader.latitudes, reader.longitudes, quota_in_metri(reader.static["z"]),
        args.lat, args.lon, quota_reale,
    )

    print(
        f"{config.paths.models_subdir} | punto {args.lat:.4f} N {args.lon:.4f} E | quota reale "
        f"{quota_reale:.0f} m, griglia {float(serie['quota_griglia_m']):.0f} m | "
        f"ultimo ingresso {istante:%Y-%m-%d %H:%M} UTC"
    )
    print("istante UTC          t2m C  griglia  nuvole%  vento m/s  p(pioggia)  mm se piove  neve")
    for slot in range(config.windows.output_slots):
        valido = reader.valid_time(inizio + config.windows.input_slots + slot)
        print(
            f"{valido:%Y-%m-%d %H:%M}  {serie['t2m'][slot]:7.1f} {serie['t2m_griglia'][slot]:8.1f} "
            f"{serie['tcc'][slot]:8.0f} {serie['vento'][slot]:10.1f} "
            f"{serie['prob_pioggia'][slot]:11.2f} {serie['pioggia_mm'][slot]:12.2f} "
            f"{serie['frazione_neve'][slot]:5.2f}"
        )


if __name__ == "__main__":
    main()
