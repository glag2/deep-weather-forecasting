"""Prosegue una corsa fermata con un'altra perdita, in una cartella nuova.

Scrive in `paths.models_subdir` della config di destinazione uno snapshot `latest` con pesi,
ottimizzatore, media dei pesi, passo di apprendimento e generatori della sorgente; poi si addestra
con `train_model.py --resume`. La cartella della sorgente si legge soltanto. Ripartono da capo
migliore, pazienza, plateau e cronologia: la `val_loss` nuova ha un'altra scala. Le due config
possono differire solo nella perdita, se no ci si ferma.

Se la sorgente ha uno snapshot a meta' dell'epoca dopo `latest`, si parte da quello: i passi
gia' fatti restano nei pesi e quell'epoca si rifa' intera.

Uso:
    python scripts/cambia_perdita.py --da configs/h_6h_5g_grezzi_globale.yaml \
        --a configs/h_6h_5g_globale_crps.yaml --fold 94
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RADICE = Path(__file__).resolve().parents[1]
if str(RADICE) not in sys.path:
    sys.path.insert(0, str(RADICE))

from dwf.checkpoint import contenuti_dello_stato_letto, load_training_state  # noqa: E402
from dwf.config import Config  # noqa: E402
from dwf.persistence import (  # noqa: E402
    METADATA_NAME,
    WEIGHTS_NAME,
    load_model,
    metadati_in_byte,
    pesi_in_byte,
    salva_generazione,
)
from dwf.provenienza import (  # noqa: E402
    CHIAVE_PROVENIENZA,
    impronta_configurazione,
    provenienza,
)
from dwf.train import (  # noqa: E402
    CHIAVE_PARZIALE,
    LATEST_NAME,
    PARZIALE_NAME,
    TrainingError,
    fold_dir,
)
from scripts.train_model import NOME_BLOCCO, pid_del_blocco  # noqa: E402

REGISTRO_NAME = "cambio_perdita.json"
DELLA_PERDITA = re.compile(
    r"training\.loss_weights\..+|targets\.\d+\.limiti(\.\d+)?|paths\.(models|artifacts)_subdir"
)


def _piatto(valore: Any, prefisso: str = "") -> dict[str, Any]:
    """`{"a": {"b": [1]}}` -> `{"a.b.0": 1}`."""
    if isinstance(valore, dict):
        voci = valore.items()
    elif isinstance(valore, (list, tuple)):
        voci = enumerate(valore)
    else:
        return {prefisso: valore}
    piatto: dict[str, Any] = {}
    for nome, contenuto in voci:
        piatto |= _piatto(contenuto, f"{prefisso}.{nome}" if prefisso else str(nome))
    return piatto


def differenze_fuori_dalla_perdita(sorgente: Config, destinazione: Config) -> list[str]:
    """Campi diversi fra le due config, tolti la perdita e le cartelle d'uscita."""
    prima, dopo = _piatto(sorgente.model_dump()), _piatto(destinazione.model_dump())
    assente = object()
    diversi = {
        nome
        for nome in prima.keys() | dopo.keys()
        if prima.get(nome, assente) != dopo.get(nome, assente) and not DELLA_PERDITA.fullmatch(nome)
    }
    # Un collegamento e lo store a cui porta sono gli stessi dati sotto due nomi.
    if sorgente.inca_path.resolve() == destinazione.inca_path.resolve():
        diversi.discard("features.inca_store")
    return sorted(diversi)


def cambia_perdita(sorgente: Config, destinazione: Config, fold: int) -> dict[str, Any]:
    """Prepara la cartella di `destinazione` per `--resume`; restituisce il registro del cambio."""
    fuori = differenze_fuori_dalla_perdita(sorgente, destinazione)
    if fuori:
        raise TrainingError(f"Le due config non differiscono solo nella perdita: {fuori}")
    impronta, impronta_sorgente = map(impronta_configurazione, (destinazione, sorgente))
    perdite = [
        (config.training.loss_weights, [bersaglio.limiti for bersaglio in config.targets])
        for config in (sorgente, destinazione)
    ]
    if perdite[0] == perdite[1]:
        raise TrainingError("Le due config hanno la stessa perdita: basta riprendere la corsa")
    origine, nuova = fold_dir(sorgente, fold), fold_dir(destinazione, fold)
    if nuova.resolve() == origine.resolve() or (nuova.exists() and any(nuova.iterdir())):
        raise TrainingError(f"{nuova} non e' vuota: non si sovrascrive")
    pid = pid_del_blocco(origine / NOME_BLOCCO) if (origine / NOME_BLOCCO).exists() else None
    if pid is not None:
        raise TrainingError(f"La corsa in {origine} e' in esecuzione (pid {pid}): fermarla prima")

    pesi, metadati = load_model(origine / LATEST_NAME)
    ultimo = load_training_state(origine / LATEST_NAME)
    if ultimo.get("completed"):
        raise TrainingError(f"La corsa in {origine} e' gia' conclusa")
    epoca, passi, runtime = int(ultimo["epoch"]), 0, ultimo["runtime"]
    if (origine / PARZIALE_NAME).exists():
        parziale = load_training_state(origine / PARZIALE_NAME)
        if parziale["epoch"] == epoca + 1:
            pesi, metadati = load_model(origine / PARZIALE_NAME)
            passi, runtime = int(parziale[CHIAVE_PARZIALE]["passi_fatti"]), parziale["runtime"]
    trovata = (metadati.get(CHIAVE_PROVENIENZA) or {}).get("impronta_configurazione")
    if trovata != impronta_sorgente:
        raise TrainingError(
            f"Lo snapshot in {origine} ha impronta {str(trovata)[:12]}, la config di partenza "
            f"{impronta_sorgente[:12]}: non e' la sua"
        )
    # Il plateau confronterebbe la perdita nuova col minimo della vecchia e ridurrebbe il passo.
    for fattore in (runtime["scheduler"] or {}).get("lr_lambdas") or []:
        if isinstance(fattore, dict) and "epoche_ferme" in fattore:
            fattore.update(migliore=None, epoche_ferme=0)

    registro = {
        "sorgente": str(origine),
        "impronta_sorgente": impronta_sorgente,
        "impronta_destinazione": impronta,
        "epoca": epoca,
        "passi_dell_epoca_dopo": passi,
        "migliore_sorgente": {"epoca": ultimo["best_epoch"], "val_loss": ultimo["best_val_loss"]},
        "creato_il": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    stato = {
        "version": ultimo["version"],
        "epoch": epoca,
        "best_epoch": -1,
        "best_val_loss": None,
        "history": [],
        "completed": False,
        "runtime": runtime,
    }
    nuovi = metadati | {
        "epoch": epoca,
        "val_loss": None,
        "checkpoint_kind": "latest",
        "completed": False,
        CHIAVE_PROVENIENZA: provenienza(destinazione),
    }
    nuova.mkdir(parents=True, exist_ok=True)
    (nuova / REGISTRO_NAME).write_text(json.dumps(registro, indent=2), encoding="utf-8")
    # Per ultimo: finche' manca non c'e' nulla da riprendere.
    salva_generazione(
        nuova / LATEST_NAME,
        {
            WEIGHTS_NAME: pesi_in_byte(pesi),
            METADATA_NAME: metadati_in_byte(nuovi),
            **contenuti_dello_stato_letto(stato),
        },
    )
    return registro


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--da", type=Path, required=True, help="config della corsa fermata")
    parser.add_argument("--a", type=Path, required=True, help="config con la perdita nuova")
    parser.add_argument("--fold", type=int, default=94)
    args = parser.parse_args()
    sorgente, destinazione = (
        Config.load(percorso, project_root=RADICE) for percorso in (args.da, args.a)
    )
    registro = cambia_perdita(sorgente, destinazione, args.fold)
    print(json.dumps(registro, indent=2))
    print(f"pronta: {fold_dir(destinazione, args.fold)}; proseguire con train_model.py --resume")
    return 0


if __name__ == "__main__":
    sys.exit(main())
