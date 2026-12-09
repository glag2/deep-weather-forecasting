"""Controllo preliminare di una campagna di bracci sperimentali, prima di spendere ore.

Il problema che risolve. I bracci girano in sequenza e ognuno dura ore. Se la configurazione
del terzo contiene un errore, oggi lo si scopre quando arriva il suo turno, cioe' a notte
inoltrata e dopo che i primi due hanno occupato la macchina. Tutto cio' che puo' fallire va
quindi provato prima: si caricano le configurazioni, si costruiscono i layout e la rete, si
verifica che le cartelle di destinazione siano libere e che due bracci non scrivano nello
stesso posto.

Non addestra e non scrive nulla. Uscita diversa da zero se un braccio non e' lanciabile.

Uso:
    python scripts/verifica_campagna.py
    python scripts/verifica_campagna.py --config configs/exp_neve.yaml --fold 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dwf.config import Config
from dwf.data.dataset import sample_starts, target_specs
from dwf.data.features import InputLayout
from dwf.data.ingressi_ifs import LettoreDifferenzeIfs
from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss
from dwf.provenienza import impronta_configurazione
from dwf.train import (
    TrainingError,
    build_network,
    check_destination_free,
    fold_dir,
    frequenze_soglie,
)

RADICE = Path(__file__).resolve().parents[1]

# La campagna prevista. Va tenuta allineata a scripts/esegui_esperimenti.ps1 e a
# docs/ESPERIMENTI.md: se divergono, si addestra una cosa e si documenta un'altra.
CAMPAGNA = (
    ("A regolarizzazione", "configs/exp_regolarizzazione.yaml", 0),
    ("B piu' dati", "configs/exp_piu_dati.yaml", 13),
    ("C peso della neve", "configs/exp_neve.yaml", 0),
    ("E vento e pressione", "configs/exp_dinamica.yaml", 0),
)


def verifica(nome: str, percorso: Path, fold: int) -> list[str]:
    """Tutti i problemi trovati per un braccio. Lista vuota significa lanciabile."""
    problemi: list[str] = []
    if not percorso.exists():
        return [f"configurazione assente: {percorso}"]

    try:
        config = Config.load(percorso, project_root=RADICE)
    except Exception as errore:
        return [f"configurazione non valida: {type(errore).__name__}: {errore}"]

    try:
        ingresso = InputLayout.from_config(config)
        uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    except Exception as errore:
        return [f"layout non costruibile: {type(errore).__name__}: {errore}"]

    try:
        rete = build_network(config, uscita, ingresso.n_channels, input_layout=ingresso)
        parametri = sum(p.numel() for p in rete.parameters())
    except Exception as errore:
        problemi.append(f"rete non costruibile: {type(errore).__name__}: {errore}")
        parametri = 0

    # La perdita si costruisce fail-closed: un peso mancante o un bersaglio inesistente fra i
    # pesi per testa gaussiana si scoprono qui invece che al primo lotto.
    try:
        CompositeLoss(
            uscita,
            config.training.loss_weights,
            slot_hours=config.time.slot_hours,
            input_slots=config.windows.input_slots,
            frequenze_soglie=frequenze_soglie(config),
            soglie_solo_terra=config.training.soglie_neve_solo_terra,
        )
    except Exception as errore:
        problemi.append(f"perdita non costruibile: {type(errore).__name__}: {errore}")

    try:
        finestre = {n: len(sample_starts(config, fold, n)) for n in ("train", "val", "test")}
        if finestre["train"] == 0:
            problemi.append(f"il fold {fold} non ha finestre di addestramento")
    except Exception as errore:
        problemi.append(f"tabella dei fold non leggibile: {type(errore).__name__}: {errore}")
        finestre = {}

    destinazione = fold_dir(config, fold)
    try:
        check_destination_free(
            destinazione, config.model.architecture, impronta_configurazione(config)
        )
    except TrainingError as errore:
        problemi.append(f"destinazione non libera: {errore}")

    # I bersagli devono esistere fra le variabili dinamiche ingerite, altrimenti il primo
    # lotto solleva `Manca la variabile target` dopo aver caricato tutto.
    disponibili = set(config.variables.dynamic_short_names)
    mancanti = [s.name for s in target_specs(config) if s.name not in disponibili]
    if mancanti:
        problemi.append(f"bersagli assenti fra le variabili ingerite: {mancanti}")

    # Lo store delle differenze si apre solo all'avvio: assente o su un altro reticolo, la
    # corsa si fermerebbe quando tocca a lei nella coda.
    aumento = ""
    if config.training.aumento_differenze_ifs:
        try:
            differenze = LettoreDifferenzeIfs(
                config.differenze_ifs_path,
                lunghezza=config.windows.input_slots,
                forma=(config.region.n_lat, config.region.n_lon),
                ore=config.time.slot_hours,
                variabili=config.training.differenze_ifs_variabili,
            )
            aumento = f"differenze IFS-ERA5, sequenze per ora UTC {differenze.sequenze_per_ora}"
        except Exception as errore:
            problemi.append(
                f"differenze IFS-ERA5 non utilizzabili: {type(errore).__name__}: {errore}"
            )

    print(f"  canali {ingresso.n_channels} -> uscita {uscita.total_channels}, "
          f"parametri {parametri:,}, finestre {finestre}")
    print(f"  destinazione {destinazione}")
    print(f"  impronta {impronta_configurazione(config)[:12]}")
    if aumento:
        print(f"  aumento con {aumento}")
    return problemi


def main() -> int:
    analizzatore = argparse.ArgumentParser(description=__doc__)
    analizzatore.add_argument("--config", type=Path, help="verifica un solo braccio")
    analizzatore.add_argument("--fold", type=int, default=0)
    argomenti = analizzatore.parse_args()

    if argomenti.config:
        bracci = [("braccio indicato", str(argomenti.config), argomenti.fold)]
    else:
        bracci = list(CAMPAGNA)

    esito = 0
    destinazioni: dict[Path, str] = {}
    impronte: dict[str, str] = {}

    for nome, relativo, fold in bracci:
        percorso = relativo if Path(relativo).is_absolute() else RADICE / relativo
        print()
        print(f"--- {nome}  ({relativo}, fold {fold})")
        problemi = verifica(nome, Path(percorso), fold)

        # Due bracci che scrivono nella stessa cartella si cancellano a vicenda, e la guardia
        # dentro l'addestramento non puo' accorgersene perche' il primo non ha ancora scritto.
        if Path(percorso).exists():
            try:
                config = Config.load(Path(percorso), project_root=RADICE)
                destinazione = fold_dir(config, fold)
                if destinazione in destinazioni:
                    problemi.append(
                        f"scrive nella stessa cartella di '{destinazioni[destinazione]}': "
                        f"il secondo cancellerebbe il primo"
                    )
                destinazioni[destinazione] = nome
                impronta = impronta_configurazione(config)
                if impronta in impronte:
                    problemi.append(
                        f"configurazione identica a '{impronte[impronta]}': "
                        f"i due bracci misurerebbero la stessa cosa"
                    )
                impronte[impronta] = nome
            except Exception:
                pass

        if problemi:
            esito = 1
            for problema in problemi:
                print(f"  PROBLEMA: {problema}")
        else:
            print("  lanciabile")

    print()
    if esito == 0:
        print(f"Tutti i {len(bracci)} bracci sono lanciabili.")
    else:
        print("Almeno un braccio non e' lanciabile: correggere prima di avviare la campagna.")
    return esito


if __name__ == "__main__":
    sys.exit(main())
