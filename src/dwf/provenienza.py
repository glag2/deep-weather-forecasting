"""Da dove viene un checkpoint: che cosa lo ha prodotto, e con quali scelte.

Il problema che questo modulo risolve. Fino a ora `metadata.json` registrava i canali,
l'architettura, l'epoca e la perdita, cioe' *che cosa* e' il modello, ma non *come* e' stato
ottenuto: i pesi della perdita, il seme, il tasso di apprendimento e la regolarizzazione non
comparivano da nessuna parte. Con una sola corsa la cosa si sopporta, perche' la memoria
supplisce. Con cinque bracci lanciati la stessa notte non si sopporta piu': davanti a cinque
`metrics.parquet` che dicono tutti `dwf, fold 0` non c'e' modo di sapere quale peso della neve
ha prodotto quale numero.

Non basta rimandare al file di configurazione, per due ragioni. La prima e' che i file si
modificano: `exp_neve.yaml` fra un mese potrebbe non contenere piu' cio' con cui la corsa e'
girata, e nulla lo segnalerebbe. La seconda e' che il nome della cartella non e' una prova: se
`models_subdir` viene scritto male, i risultati finiscono sotto un'etichetta che mente.

L'impronta e' calcolata sulla configurazione **risolta**, non sui byte del file. Cosi' due
corse identiche che differiscono per un commento hanno la stessa impronta, e due corse che
differiscono per un peso ce l'hanno diversa: e' la proprieta' che serve per decidere se una
cartella puo' essere riusata.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dwf.config import Config

__all__ = [
    "CHIAVE_PROVENIENZA",
    "impronta_configurazione",
    "provenienza",
    "riassunto_provenienza",
]

CHIAVE_PROVENIENZA = "provenienza"
# Impostata da `dwf.registro.registra_esecuzione` con il percorso del log dell'esecuzione.
VARIABILE_REGISTRO = "DWF_REGISTRO_ESECUZIONE"

# `project_root` e' un percorso assoluto della macchina: includerlo darebbe impronte diverse
# alla stessa configurazione su due computer, che e' l'opposto di quello che serve.
CAMPI_ESCLUSI_DALL_IMPRONTA = ("project_root",)
CAMPI_INCA = (
    "include_inca", "inca_store", "inca_store_v2", "inca_raccordo", "inca_variabili",
    "inca_bersagli", "inca_spenta_addestramento",
)


def _configurazione_canonica(config: Config) -> dict[str, Any]:
    """La configurazione come dizionario ordinato e indipendente dalla macchina."""
    dati = config.model_dump(mode="json")
    for campo in CAMPI_ESCLUSI_DALL_IMPRONTA:
        dati.pop(campo, None)
    for sezione, campo in (
        ("model", "variable_embedding"),
        ("model", "gated_attention"),
        ("model", "exclusive_attention"),
        ("model", "dense_mixing"),
        ("model", "ancora_solo_ingressi"),
        ("model", "innesto_integrato"),
        ("model", "innesto_raggruppamento_chiavi"),
        ("model", "globale_interrogazioni_per_pezzo"),
        ("features", "include_slope_exposure"),
        ("features", "include_coast_distance"),
        ("training", "muon_per_testa"),
        ("training", "soglie_neve_solo_terra"),
    ):
        if not dati[sezione][campo]:
            dati[sezione].pop(campo)
    if not dati["features"]["exclude_input_variables"]:
        dati["features"].pop("exclude_input_variables")
    if not dati["features"]["include_imerg"]:
        for campo in ("include_imerg", "imerg_store", "imerg_mascherati_addestramento",
                      "imerg_mascherati_valutazione"):
            dati["features"].pop(campo)
    if not dati["features"]["include_nuvole_satellite"]:
        for campo in ("include_nuvole_satellite", "nuvole_store"):
            dati["features"].pop(campo)
    if not dati["features"]["include_neve_satellite"]:
        for campo in ("include_neve_satellite", "neve_store", "neve_ritardo_addestramento",
                      "neve_ritardo_valutazione"):
            dati["features"].pop(campo)
    stazioni = dati["features"]["include_stazioni"] or dati["features"]["include_stazioni_puntuali"]
    if not dati["features"]["include_stazioni"]:
        for campo in ("include_stazioni", "stazioni_store"):
            dati["features"].pop(campo)
    if not dati["features"]["include_stazioni_puntuali"]:
        for campo in ("include_stazioni_puntuali", "stazioni_punti_store"):
            dati["features"].pop(campo)
    if not stazioni or not dati["features"]["stazioni_spente_addestramento"]:
        dati["features"].pop("stazioni_spente_addestramento")
    if not dati["features"]["include_inca"]:
        for campo in CAMPI_INCA:
            dati["features"].pop(campo)
        for campo in ("innesto_canali", "innesto_patch", "innesto_teste"):
            dati["model"].pop(campo)
        dati["training"]["loss_weights"].pop("innesto")
    elif dati["model"].get("innesto_integrato"):
        for campo in ("innesto_canali", "innesto_teste"):
            dati["model"].pop(campo)
    if dati["training"]["lr_schedule"] != "plateau":
        for campo in ("plateau_pazienza", "plateau_riduzione", "plateau_minimo"):
            dati["training"].pop(campo)
    if not dati["training"]["aumento_differenze_ifs"]:
        for campo in ("aumento_differenze_ifs", "differenze_ifs_store",
                      "differenze_ifs_stagione_giorni", "differenze_ifs_variabili",
                      "differenze_ifs_probabilita"):
            dati["training"].pop(campo)
    else:
        if not dati["training"]["differenze_ifs_stagione_giorni"]:
            dati["training"].pop("differenze_ifs_stagione_giorni")
        if dati["training"]["differenze_ifs_variabili"] == ["t2m", "u10", "v10"]:
            dati["training"].pop("differenze_ifs_variabili")
        if dati["training"]["differenze_ifs_probabilita"] == 1.0:
            dati["training"].pop("differenze_ifs_probabilita")
    if not dati["training"]["validazione_ingressi_ifs"]:
        dati["training"].pop("validazione_ingressi_ifs")
    if not dati["features"]["correzione_ifs_canali"]:
        for campo in ("correzione_ifs_canali", "correzione_ifs_mensile"):
            dati["features"].pop(campo)
    if not dati["features"]["include_era5_globale"]:
        for campo in ("include_era5_globale", "era5_globale_store"):
            dati["features"].pop(campo)
        for campo in ("globale_patch", "globale_compressione"):
            dati["model"].pop(campo)
    if dati["training"]["input_noise_canali"] == "tutti":
        dati["training"].pop("input_noise_canali")
    if dati.get("rifinitura", "assente") is None:
        dati.pop("rifinitura")
    if not dati["training"]["loss_weights"]["snow_thresholds"]:
        dati["training"]["loss_weights"].pop("snow_thresholds")
    if dati["training"]["loss_weights"]["gaussian_form"] == "nll":
        dati["training"]["loss_weights"].pop("gaussian_form")
    if not dati["training"]["loss_weights"]["innesto_per_target"]:
        dati["training"]["loss_weights"].pop("innesto_per_target")
    for bersaglio in dati["targets"]:
        if bersaglio.get("limiti") is None:
            bersaglio.pop("limiti", None)
        if bersaglio.get("soglie_24h_mm") is None:
            bersaglio.pop("soglie_24h_mm", None)
        if bersaglio.get("soglie_24h_frequenze") is None:
            bersaglio.pop("soglie_24h_frequenze", None)
    if dati["time"]["accum_alignment"] == "centrata":
        dati["time"].pop("accum_alignment")
    return dati


def impronta_configurazione(config: Config) -> str:
    """Impronta SHA-256 della configurazione risolta.

    `sort_keys` non e' un vezzo: senza di esso l'impronta dipenderebbe dall'ordine di
    inserimento delle chiavi, quindi due configurazioni identiche potrebbero risultare diverse.
    """
    testo = json.dumps(_configurazione_canonica(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def _git(*argomenti: str) -> str | None:
    """Esegue un comando git leggendone l'uscita, o None se non e' possibile.

    Gli argomenti passano come lista e senza shell. Un repository assente o un git non
    installato non devono far fallire un addestramento di ore: la provenienza e' preziosa, ma
    non piu' della corsa.
    """
    try:
        esito = subprocess.run(
            ["git", *argomenti],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            # Senza, git risponde per la cartella da cui e' stato lanciato lo script.
            cwd=Path(__file__).resolve().parents[2],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if esito.returncode != 0:
        return None
    return esito.stdout.strip()


def _stato_del_codice() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    ramo = _git("rev-parse", "--abbrev-ref", "HEAD")
    modifiche = _git("status", "--porcelain")
    stato: dict[str, Any] = {"commit": commit, "ramo": ramo}
    if modifiche is not None:
        # Un albero sporco significa che il commit registrato NON descrive il codice che ha
        # girato. Dichiararlo e' piu' utile che tacerlo: chi rilegge sa quanto fidarsi.
        stato["albero_sporco"] = bool(modifiche)
        stato["file_modificati"] = len([r for r in modifiche.splitlines() if r.strip()])
    return stato


def provenienza(config: Config) -> dict[str, Any]:
    """Il blocco da salvare dentro `metadata.json` accanto al modello.

    Contiene solo cio' che serve a rifare la corsa o a spiegarne il risultato: le sezioni
    della configurazione che influenzano l'addestramento, lo stato del codice, il momento e
    le versioni. Non contiene i dati ne' i pesi, che stanno altrove nello stesso archivio.
    """
    return {
        "impronta_configurazione": impronta_configurazione(config),
        "salvata_il": datetime.now(UTC).isoformat(timespec="seconds"),
        # Qui sta la risposta alla domanda "con quali pesi e' stata addestrata?": l'intera
        # sezione, non una selezione, perche' una selezione dimentica il campo aggiunto domani.
        "addestramento": config.training.model_dump(mode="json"),
        "modello": config.model.model_dump(mode="json"),
        "finestre": config.windows.model_dump(mode="json"),
        "suddivisione": config.split.model_dump(mode="json"),
        "bersagli": [b.model_dump(mode="json") for b in config.targets],
        "ore_degli_slot": list(config.time.slot_hours),
        "cartella_dei_modelli": config.paths.models_subdir,
        "codice": _stato_del_codice(),
        # Con l'albero sporco il commit non basta: il log accanto ha lo zip dei sorgenti.
        "registro_esecuzione": os.environ.get(VARIABILE_REGISTRO),
        "ambiente": {
            "python": sys.version.split()[0],
            "torch": _versione_di_torch(),
        },
    }


def _versione_di_torch() -> str | None:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch e' una dipendenza del progetto
        return None
    return str(torch.__version__)


def riassunto_provenienza(metadati: dict[str, Any]) -> list[str]:
    """Righe leggibili con le scelte che hanno prodotto un checkpoint.

    Serve al report e alla lettura a posteriori: `metadata.json` e' completo ma non si legge,
    e la domanda che si fa davanti a cinque bracci e' sempre la stessa, quali pesi.
    """
    blocco = metadati.get(CHIAVE_PROVENIENZA)
    if not isinstance(blocco, dict):
        return ["provenienza non registrata: checkpoint precedente a questa tracciatura"]

    righe = [f"impronta configurazione   {blocco.get('impronta_configurazione', '?')[:16]}"]
    righe.append(f"salvato il                {blocco.get('salvata_il', '?')}")

    codice = blocco.get("codice") or {}
    commit = (codice.get("commit") or "?")[:12]
    sporco = codice.get("albero_sporco")
    nota = "" if sporco is None else (" (albero sporco)" if sporco else " (albero pulito)")
    righe.append(f"codice                    {commit}{nota}")

    addestramento = blocco.get("addestramento") or {}
    pesi = addestramento.get("loss_weights") or {}
    if pesi:
        righe.append("pesi della perdita:")
        for nome, valore in pesi.items():
            if isinstance(valore, dict):
                if valore:
                    dettaglio = ", ".join(f"{k}={v}" for k, v in valore.items())
                    righe.append(f"   {nome:22s} {dettaglio}")
                continue
            # Anche gli zeri vanno mostrati: sapere che un termine era spento e' esattamente
            # cio' che distingue un braccio dall'altro.
            righe.append(f"   {nome:22s} {valore}")

    for nome in ("seed", "optimizer", "learning_rate", "weight_decay", "ema_decay",
                 "input_noise_std", "epochs", "early_stopping_patience"):
        if nome in addestramento:
            righe.append(f"{nome:25s} {addestramento[nome]}")

    modello = blocco.get("modello") or {}
    for nome in ("architecture", "drop_path", "layer_scale_init"):
        if nome in modello:
            righe.append(f"{nome:25s} {modello[nome]}")

    return righe
