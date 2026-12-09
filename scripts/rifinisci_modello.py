"""Rifinisce sugli ingressi IFS veri un modello addestrato su ERA5 (todo A11).

Rilanciabile con lo stesso comando: una rifinitura completata si salta, una interrotta
ricomincia da capo (dura poche ore, la ripresa a meta' non vale la complessita').

Uso:
    python -u scripts/rifinisci_modello.py --config configs/h_6h_rif_f0.yaml --fold 94 \
        --device xpu --num-workers 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dwf.config import Config
from dwf.rifinitura import rifinisci_fold
from dwf.train import fold_dir

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.train_model import blocca_destinazione  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    config = Config.load(args.config, project_root=RADICE)
    with blocca_destinazione(fold_dir(config, args.fold).parent):
        rifinisci_fold(config, args.fold, device=args.device, num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
