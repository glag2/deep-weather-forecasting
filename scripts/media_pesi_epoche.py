"""Media dei pesi delle ultime epoche salvate ("model soup"), come modello valutabile a parte.

Scrive `models/<models_subdir>_media/fold_<N>/` con i file del fold di partenza (statistiche,
cronologia) e i pesi mediati, piu' una config gemella da passare a `valuta_per_quota.py`.

Uso:
    python scripts/media_pesi_epoche.py --config configs/h_6h_finale_40.yaml --fold 94
    python scripts/valuta_per_quota.py --config configs/h_6h_finale_40.yaml \
        --config models/h_6h_finale_40_media/config.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from dwf.config import Config
from dwf.persistence import load_model, save_model
from dwf.train import EPOCHE_NAME, fold_dir

RADICE = Path(__file__).resolve().parents[1]


def media_pesi(cartelle: list[Path]) -> tuple[dict[str, np.ndarray], dict]:
    """Media aritmetica dei pesi in virgola mobile; gli altri tensori dall'ultima epoca."""
    somme: dict[str, np.ndarray] = {}
    ultimi: dict[str, np.ndarray] = {}
    metadati: dict = {}
    for cartella in cartelle:
        pesi, metadati = load_model(cartella)
        if somme and set(pesi) != set(ultimi):
            raise SystemExit(f"{cartella}: tensori diversi dalle altre epoche")
        for nome, valori in pesi.items():
            ultimi[nome] = valori
            if np.issubdtype(valori.dtype, np.floating):
                somme[nome] = somme.get(nome, 0.0) + valori.astype(np.float64)
    mediati = {
        nome: (somme[nome] / len(cartelle)).astype(valori.dtype) if nome in somme else valori
        for nome, valori in ultimi.items()
    }
    return mediati, metadati


def epoche_consecutive(cartelle: list[Path]) -> list[int]:
    """Epoche delle cartelle `epoca_NNN` scelte; errore se non sono consecutive.

    Un salvataggio fallito non ferma la corsa (`_salva_pesi_epoca`) e lascia un buco: la media
    sarebbe di epoche non consecutive sotto l'etichetta di un intervallo.
    """
    epoche = [int(cartella.name.removeprefix("epoca_")) for cartella in cartelle]
    if epoche != list(range(epoche[0], epoche[0] + len(epoche))):
        raise SystemExit(
            f"Epoche salvate non consecutive in {cartelle[0].parent}: {epoche} (pesi di un'epoca "
            "non salvati?); nessuna media, con --ultime se ne sceglie una serie consecutiva"
        )
    return epoche


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--ultime", type=int, default=5, help="quante epoche mediare")
    args = parser.parse_args()

    config = Config.load(args.config, project_root=RADICE)
    sorgente = fold_dir(config, args.fold)
    epoche = sorted(item for item in (sorgente / EPOCHE_NAME).glob("epoca_*") if item.is_dir())
    scelte = epoche[-args.ultime :]
    if len(scelte) < 2:
        raise SystemExit(f"Servono almeno 2 epoche salvate in {sorgente / EPOCHE_NAME}")
    epoche_mediate = epoche_consecutive(scelte)

    dati = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dati["paths"]["models_subdir"] = f"{dati['paths']['models_subdir']}_media"
    dati["paths"]["artifacts_subdir"] = f"{dati['paths']['artifacts_subdir']}_media"
    percorso_config = (
        RADICE / config.paths.models_dir / dati["paths"]["models_subdir"] / "config.yaml"
    )
    percorso_config.parent.mkdir(parents=True, exist_ok=True)
    percorso_config.write_text(yaml.safe_dump(dati, sort_keys=False), encoding="utf-8")
    config_media = Config.load(percorso_config, project_root=RADICE)
    destinazione = fold_dir(config_media, args.fold)
    if destinazione.exists():
        raise SystemExit(f"{destinazione} esiste gia': rimuoverlo a mano se va rifatto")
    destinazione.mkdir(parents=True)
    for file in sorgente.iterdir():
        if file.is_file() and not file.name.startswith("valutazione_"):
            shutil.copy2(file, destinazione / file.name)

    pesi, metadati = media_pesi(scelte)
    metadati["weights"] = f"media_epoche_{scelte[0].name}_{scelte[-1].name}"
    metadati["checkpoint_kind"] = "media_epoche"
    metadati["epoche_mediate"] = epoche_mediate
    save_model(destinazione, pesi, metadati)
    print(f"media di {[c.name for c in scelte]} -> {destinazione}")
    print(f"config per la valutazione: {percorso_config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
