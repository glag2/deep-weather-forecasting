"""Rifinitura D41 v1: WindowGist con INCA e le corse IFS delle 00 UTC all'ingresso a 1 km.

Piano fissato prima di ogni addestramento (agent/DECISIONS.md, D41 "Plan v1"). Partenza:
l'epoca 52 della versione con INCA (`configs/h_6h_5g_innesto.yaml`, fold 94) con l'ingresso a
1 km allargato ai canali IFS di `dwf.data.corse_ifs` a pesi nulli
(`dwf.models.window_gist.corse_ifs`): al passo 0 la rete e' l'epoca 52. Si allena solo la parte
a 1 km, con AdamW e lo stesso weight decay, col passo in vigore all'epoca 52 di quella corsa
(rigiocato dalla sua cronologia) come passo pieno; stesse perdite e pesi (composita grossa e
1 km), stessi ingressi ERA5, stazioni e INCA, stesso campionamento senza ritagli e stessi semi;
canali IFS spenti nel 10% dei campioni di addestramento. Finestre: train e validazione del fold
94 con T0 alle 00 UTC e la corsa IFS del giorno (676 e 50); il test del fold non si legge.
Epoca 0 = validazione della partenza, preceduta dalla stessa validazione dell'epoca 52 senza
canali IFS per confronto; poi epoche di una passata sulle finestre di train con la logica di
`dwf.train.train_fold` e i valori della configurazione (`--config`): al piu' `training.epochs`,
arresto dopo `training.early_stopping_patience` epoche senza miglioramento, passo pieno per il
livello del plateau (`FattorePlateau` col riscaldamento, la pazienza, la riduzione e il minimo
della configurazione). Migliore, plateau e arresto guardano la perdita a 1 km di validazione,
scelta del piano (si registra anche quella grossa). Fino al 04/12 la corsa aveva passo costante,
al piu' 30 epoche e arresto dopo 6: l'autore li ha cambiati a corsa avviata e `--riprendi`
converte una volta lo stato salvato cosi' (`converti_al_plateau`, cambio scritto nei metadati e
nel log). Media esponenziale dei pesi come nella versione con INCA
(`dwf.optim.MediaEsponenziale`, decay della configurazione con la sua rampa iniziale): parte dai
pesi dell'epoca 52 e segue i parametri allenabili dopo ogni passo; validazione, scelta e `best`
usano i pesi medi (la versione con INCA validava anche i grezzi e teneva i migliori).

A ogni fine epoca, in `models/h_6h_5g_innesto_corse_ifs/fold_94` o in `--cartella`: `latest`
(rete intera con i pesi grezzi, ottimizzatore, plateau, media esponenziale con i suoi passi,
epoca, migliore, cronologia con le voci di train.py, generatori casuali, `"monitor": "val_1km"`
in training_state.json) e poi, se migliora, `best` (rete intera, pesi medi), che `--riprendi`
rifa' dallo stato se la corsa e' caduta fra i due. La validazione registra anche, a 1 km, MAE di
rugiada e velocita' del vento e spread previsto per variabile. Durante le epoche
`avanzamento.json` come train.py, per il quadro di scripts/supervisore.ps1.
Pausa per P: prima di ogni epoca, se adesso piu' la durata attesa (la piu' lunga delle ultime 5
epoche piu' 30 minuti, 90 minuti se non misurata) tocca le 09:00-10:30 UTC, esce con codice 0 e
si riprende con `--riprendi`.

Uso:
    python -u scripts/rifinisci_corse_ifs.py --device xpu
        --config configs/h_6h_5g_innesto_corse_ifs.yaml
    python -u scripts/rifinisci_corse_ifs.py --device xpu --riprendi
        --config configs/h_6h_5g_innesto_corse_ifs.yaml
    python -u scripts/rifinisci_corse_ifs.py --device cpu --num-workers 0 --max-finestre 1
        --max-epoche 1 --cartella <cartella di prova>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from datetime import time as orario
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from dwf.checkpoint import (
    STATE_METADATA_NAME,
    CheckpointError,
    contenuti_dello_stato,
    load_training_state,
    restore_training_state,
)
from dwf.config import Config
from dwf.data.corse_ifs import (
    CANALI_CORSE_IFS,
    CARTELLA_CORSE,
    DatasetCorseIfs,
    LettoreCorseIfs,
    descrizione_canali,
)
from dwf.data.dataset import (
    WeatherWindowDataset,
    WindowBatchSampler,
    ZarrWindowReader,
    build_reader,
    data_fingerprint,
    sample_starts,
)
from dwf.data.features import NormStats
from dwf.data.inca import NORMALIZZAZIONE_INCA, LettoreInca, chiave_inca
from dwf.models.losses import CompositeLoss, PerditaInnesto, soft_clamp
from dwf.models.window_gist.corse_ifs import (
    CHIAVE_CORSE_IFS,
    EPOCA_SORGENTE,
    allarga_ingresso_inca,
    carica_sorgente,
    congela_tranne_inca,
    conta_parametri,
    contenuti_rete_corse_ifs,
    media_della_parte_inca,
    salva_rete_corse_ifs,
)
from dwf.models.window_gist.innesto import blocco_innesto
from dwf.optim import gruppi_di_decadimento
from dwf.persistence import (
    METADATA_NAME,
    PersistenceError,
    leggi_file,
    load_model,
    salva_generazione,
)
from dwf.provenienza import CHIAVE_PROVENIENZA, provenienza
from dwf.registro import registra_esecuzione
from dwf.tables import NORM_STATS, write_table
from dwf.train import (
    AVANZAMENTO_NAME,
    AVANZAMENTO_OGNI_SECONDI,
    HISTORY_NAME,
    LATEST_NAME,
    FattorePlateau,
    TrainingError,
    _scrivi_avanzamento,
    avanza_campionatore,
    build_scheduler,
    deve_fermarsi,
    frequenze_soglie,
    make_loader,
    maschera_rumore_ingresso,
    resolve_device,
    riduci_su_plateau,
    run_epoch,
    stato_del_migliore,
    terra_per_soglie,
)
from scripts.train_model import blocca_destinazione

RADICE = Path(__file__).resolve().parents[1]
CONFIG = RADICE / "configs" / "h_6h_5g_innesto_corse_ifs.yaml"
CONFIG_SORGENTE = RADICE / "configs" / "h_6h_5g_innesto.yaml"
FOLD = 94
# Limiti della corsa fino al 04/12 (passo costante), per riconoscere lo stato salvato allora.
EPOCHE_PRECEDENTI = 30
PAZIENZA_PRECEDENTE = 6
CAMBIO_DELL_AUTORE = date(2026, 12, 4)
# Validazione che decide migliore, plateau e arresto; il quadro la legge da training_state.json.
MONITOR = "val_1km"
BEST_NAME = "best"
PAUSA_P = (orario(9, 0), orario(10, 30))
DURATA_PREDEFINITA = timedelta(minutes=90)
# Le epoche durano 2665-8084 s secondo il carico della macchina. La media delle ultime 3 veniva
# superata da 9 epoche su 22; la piu' lunga delle ultime 5 piu' 30 minuti da nessuna (2-23).
EPOCHE_PER_LA_STIMA = 5
MARGINE_DELLA_STIMA = timedelta(minutes=30)
# Le sole voci in cui la configurazione puo' differire da quella della versione con INCA.
CARTELLE_PROPRIE = ("models_subdir", "artifacts_subdir")
# Voci dei metadati che una ripresa ritrova uguali (non le epoche massime, che --max-epoche cambia).
CHIAVI_DEL_PASSO = (
    "tipo",
    "passo",
    "weight_decay",
    "lr_schedule",
    "plateau",
    "pazienza",
    "media_esponenziale",
    "monitor",
)


def controlla_copia(config: Config, sorgente: Config, nome: str = CONFIG.name) -> None:
    """Errore se la configurazione differisce da quella della versione con INCA oltre le cartelle
    d'uscita: la rifinitura deve vedere gli stessi dati, le stesse perdite e la stessa rete."""
    propria = config.model_dump(mode="json", exclude={"project_root"})
    originale = sorgente.model_dump(mode="json", exclude={"project_root"})
    for dati in (propria, originale):
        for campo in CARTELLE_PROPRIE:
            dati["paths"].pop(campo)
    diverse = sorted(
        sezione
        for sezione in propria.keys() | originale.keys()
        if propria.get(sezione) != originale.get(sezione)
    )
    if diverse:
        raise TrainingError(f"{nome} differisce da {CONFIG_SORGENTE.name} in {diverse}")


def _plateau(parametri: dict[str, Any]) -> FattorePlateau:
    return FattorePlateau(
        parametri["riscaldamento"],
        parametri["pazienza"],
        parametri["riduzione"],
        parametri["minimo"],
    )


def livello_all_epoca(storia: list[dict[str, Any]], parametri: dict[str, Any], epoca: int) -> float:
    """Livello del plateau in vigore durante `epoca`, rigiocando le validazioni registrate come a
    fine epoca (`FattorePlateau.fine_epoca` in `dwf.train.riduci_su_plateau`)."""
    fattore = _plateau(parametri)
    for attesa, record in enumerate(storia):
        if record["epoch"] != attesa:
            raise TrainingError("Cronologia della corsa sorgente non contigua")
        if attesa == epoca:
            return fattore.livello
        fattore.fine_epoca(record["val_loss"])
    raise TrainingError(f"La cronologia della corsa sorgente non arriva all'epoca {epoca}")


def passo_della_sorgente(
    cartella: Path, epoca: int, passi_per_epoca: int
) -> tuple[float, float, float]:
    """Passo di AdamW in vigore durante `epoca` della corsa in `cartella`, dal suo stato `latest`:
    passo, livello del plateau e passo pieno."""
    stato = load_training_state(cartella / LATEST_NAME)
    pianificatore = stato["runtime"]["scheduler"]
    ottimizzatore = stato["runtime"]["optimizer"]
    gruppi = ottimizzatore.get("adamw", ottimizzatore)
    quanti = len(gruppi["param_groups"])
    salvati = pianificatore["lr_lambdas"][-quanti:]
    basi = pianificatore["base_lrs"][-quanti:]
    if not isinstance(salvati[0], dict) or any(voce != salvati[0] for voce in salvati):
        raise TrainingError("La corsa sorgente non ha un plateau unico sui gruppi AdamW")
    if len(set(basi)) != 1:
        raise TrainingError("Gruppi AdamW della corsa sorgente con passi pieni diversi")
    parametri = salvati[0]
    if epoca * passi_per_epoca < parametri["riscaldamento"]:
        raise TrainingError(f"All'epoca {epoca} la corsa sorgente era ancora nel riscaldamento")
    livello = livello_all_epoca(stato["history"], parametri, epoca)
    # Rigiocata fino in fondo la cronologia deve ridare il plateau salvato, se no non lo descrive.
    rigiocato = _plateau(parametri)
    for record in stato["history"]:
        rigiocato.fine_epoca(record["val_loss"])
    if (rigiocato.livello, rigiocato.migliore, rigiocato.epoche_ferme) != (
        parametri["livello"],
        parametri["migliore"],
        parametri["epoche_ferme"],
    ):
        raise TrainingError("La cronologia rigiocata non rida' il plateau salvato dalla sorgente")
    return basi[0] * livello, livello, basi[0]


def sovrapposta_alla_pausa(adesso: datetime, durata: timedelta) -> bool:
    """L'intervallo da `adesso` a `adesso + durata` tocca le 09:00-10:30 UTC di qualche giorno?"""
    adesso = adesso.astimezone(UTC)
    fine = adesso + durata
    giorno = adesso.date() - timedelta(days=1)
    while giorno <= fine.date():
        inizio_pausa = datetime.combine(giorno, PAUSA_P[0], tzinfo=UTC)
        fine_pausa = datetime.combine(giorno, PAUSA_P[1], tzinfo=UTC)
        if adesso < fine_pausa and fine > inizio_pausa:
            return True
        giorno += timedelta(days=1)
    return False


def durata_attesa(storia: list[dict[str, Any]]) -> timedelta:
    """La piu' lunga delle ultime epoche di addestramento misurate piu' `MARGINE_DELLA_STIMA`; 90
    minuti se non ce ne sono."""
    misurate = [record["seconds"] for record in storia if record["epoch"] >= 1]
    misurate = misurate[-EPOCHE_PER_LA_STIMA:]
    if not misurate:
        return DURATA_PREDEFINITA
    return timedelta(seconds=max(misurate)) + MARGINE_DELLA_STIMA


def finestre_con_corsa(
    config: Config, split: str, lettore: ZarrWindowReader, corse: LettoreCorseIfs
) -> list[int]:
    """Inizi del fold con T0 alle 00 UTC e la corsa IFS del giorno."""
    ingressi = config.windows.input_slots
    return [
        inizio
        for inizio in sample_starts(config, FOLD, split)
        if corse.percorso(lettore.valid_time(inizio + ingressi - 1)) is not None
    ]


def impronta_finestre(inizi_train: list[int], inizi_val: list[int]) -> str:
    testo = json.dumps({"train": inizi_train, "val": inizi_val}, separators=(",", ":"))
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def termini_della_perdita(
    componenti: dict[str, float], totale: float, perdita_fine: PerditaInnesto
) -> tuple[float, float]:
    """Perdita a 1 km (pesata come nel totale) e perdita grossa di un'epoca."""
    medie = [componenti[f"innesto_{nome}"] for nome in perdita_fine.variabili]
    fine = perdita_fine.peso * float(np.mean(medie))
    return fine, totale - fine


class MisureFini:
    """`PerditaInnesto` per `run_epoch` in validazione che intanto somma, sui punti con INCA e in
    unita' fisiche, lo spread previsto (radice della varianza) di ogni variabile a 1 km e l'errore
    assoluto di rugiada e velocita' del vento: con `innesto_t2m_mae` di `run_epoch` separano
    calibrazione e accuratezza. Perdita e componenti restano quelle di `perdita`."""

    def __init__(self, perdita: PerditaInnesto, stats: NormStats) -> None:
        self.perdita = perdita
        self.variabili = perdita.variabili
        self.output_slots = perdita.output_slots
        self.peso = perdita.peso
        self.stats = stats
        self.somme: dict[str, tuple[float, int]] = {}

    def __call__(
        self, uscita_fine: torch.Tensor, batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        risultato = self.perdita(uscita_fine, batch)
        with torch.no_grad():
            self._misura(uscita_fine.detach(), batch)
        return risultato

    def _somma(self, chiave: str, valori: torch.Tensor) -> None:
        somma, punti = self.somme.get(chiave, (0.0, 0))
        somma += float(valori.sum(dtype=torch.float64))
        self.somme[chiave] = (somma, punti + valori.numel())

    def _misura(self, uscita: torch.Tensor, batch: Mapping[str, torch.Tensor]) -> None:
        vento = {}
        for nome in self.variabili:
            variabile = NORMALIZZAZIONE_INCA[nome][0]
            # In unita' fisiche solo dove la normalizzazione e' lineare.
            if self.stats.transform.get(variabile) != "identity":
                continue
            scala, centro = self.stats.std[variabile], self.stats.mean[variabile]
            previsto = blocco_innesto(uscita, self.variabili, self.output_slots, nome, "mean")
            previsto = previsto + batch[chiave_inca("ancora", nome)]
            osservato = batch[chiave_inca("bersaglio", nome)]
            presenti = batch[chiave_inca("maschera", nome)] > 0
            # La varianza della perdita (`gaussian_nll`), limitata da `soft_clamp`.
            log_var = blocco_innesto(uscita, self.variabili, self.output_slots, nome, "log_var")
            sigma = torch.exp(0.5 * soft_clamp(log_var))
            self._somma(f"innesto_{nome}_spread", sigma[presenti] * scala)
            if nome == "td2m":
                self._somma("innesto_td2m_mae", (previsto - osservato).abs()[presenti] * scala)
            if nome in ("u10", "v10"):
                vento[nome] = (previsto * scala + centro, osservato * scala + centro, presenti)
        if len(vento) == 2:
            (u, u_osservato, con_u), (v, v_osservato, con_v) = vento["u10"], vento["v10"]
            velocita = torch.sqrt(u.square() + v.square())
            osservata = torch.sqrt(u_osservato.square() + v_osservato.square())
            self._somma("innesto_vento_mae", (velocita - osservata).abs()[con_u & con_v])

    def medie(self) -> dict[str, float]:
        """Ogni misura mediata sui suoi punti."""
        return {chiave: somma / punti for chiave, (somma, punti) in self.somme.items() if punti}


def limiti_della_config(config: Config) -> dict[str, Any]:
    """Epoche, pazienza dell'arresto e plateau del passo della configurazione, come li usa
    `dwf.train.train_fold`; errore se il passo della configurazione non va sul plateau."""
    addestramento = config.training
    if addestramento.lr_schedule != "plateau":
        raise TrainingError(
            "La rifinitura segue il plateau di train.py, la configurazione ha lr_schedule "
            f"{addestramento.lr_schedule!r}"
        )
    return {
        "epoche": addestramento.epochs,
        "pazienza": addestramento.early_stopping_patience,
        "plateau": {
            "riscaldamento": addestramento.warmup_fraction,
            "pazienza": addestramento.plateau_pazienza,
            "riduzione": addestramento.plateau_riduzione,
            "minimo": addestramento.plateau_minimo,
        },
    }


def pianificatore_del_passo(
    ottimizzatore: torch.optim.Optimizer, config: Config, n_epoche: int, passi_per_epoca: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Il plateau di `dwf.train.build_scheduler` coi parametri della configurazione, chiamato come
    in `train_fold`: riscaldamento su `warmup_fraction` dei passi di tutta la corsa."""
    plateau = limiti_della_config(config)["plateau"]
    return build_scheduler(
        ottimizzatore,
        config.training.lr_schedule,
        plateau["riscaldamento"],
        n_epoche * passi_per_epoca,
        pazienza=plateau["pazienza"],
        riduzione=plateau["riduzione"],
        minimo=plateau["minimo"],
    )


def descrizione_del_passo(
    passo: float, decadimento: float, decay_media: float, limiti: dict[str, Any], n_epoche: int
) -> dict[str, Any]:
    """Ottimizzatore, passo e arresto come li scrivono i metadati della rifinitura."""
    return {
        "tipo": "adamw",
        "passo": passo,
        "weight_decay": decadimento,
        "lr_schedule": "plateau",
        "plateau": limiti["plateau"],
        "media_esponenziale": decay_media,
        "epoche_massime": n_epoche,
        "pazienza": limiti["pazienza"],
        "scelta": "perdita a 1 km di validazione dei pesi medi",
        "monitor": MONITOR,
    }


def rigioca_plateau(fattore: FattorePlateau, storia: list[dict[str, Any]]) -> FattorePlateau:
    """`fattore` dopo le validazioni a 1 km di `storia`, una per epoca dalla 0 (la partenza), come
    a fine epoca (`dwf.train.riduci_su_plateau`)."""
    for record in storia:
        fattore.fine_epoca(record[MONITOR])
    return fattore


def controlla_latest(
    stato: dict[str, Any], ottimizzatore_salvato: dict[str, Any], attesa: dict[str, Any]
) -> bool:
    """Errore se `latest` non e' coerente: cronologia dall'epoca 0 a quella salvata, migliore pari
    al primo minimo della perdita a 1 km, passo e arresto dei metadati uguali ad `attesa` o, per
    lo stato senza plateau, quelli del passo costante di prima del 04/12 con la corsa non ancora
    finita per quei limiti. Vero per lo stato senza plateau, da convertire."""
    storia = stato["history"]
    epoca = int(stato["epoch"])
    if [record["epoch"] for record in storia] != list(range(epoca + 1)):
        raise TrainingError("Cronologia di latest non contigua dall'epoca 0 a quella salvata")
    migliore, epoca_migliore = math.inf, -1
    for record in storia:
        if record[MONITOR] < migliore:
            migliore, epoca_migliore = record[MONITOR], record["epoch"]
    if (epoca_migliore, migliore) != (stato["best_epoch"], stato["best_val_loss"]):
        raise TrainingError("Il migliore di latest non e' il minimo della perdita a 1 km")
    if stato["runtime"]["scheduler"] is not None:
        diverse = [
            chiave
            for chiave in CHIAVI_DEL_PASSO
            if ottimizzatore_salvato.get(chiave) != attesa.get(chiave)
        ]
        if diverse:
            raise TrainingError(
                f"Passo e arresto di latest diversi dalla configurazione: {diverse}"
            )
        return False
    if (
        ottimizzatore_salvato.get("costante") is not True
        or ottimizzatore_salvato.get("pazienza") != PAZIENZA_PRECEDENTE
        or not 1 <= ottimizzatore_salvato.get("epoche_massime", 0) <= EPOCHE_PRECEDENTI
    ):
        raise TrainingError("latest senza plateau ma con metadati diversi dal passo costante")
    if epoca >= ottimizzatore_salvato["epoche_massime"] or deve_fermarsi(
        epoca, epoca_migliore, PAZIENZA_PRECEDENTE
    ):
        raise TrainingError("Coi limiti del passo costante la corsa era finita, latest no")
    return True


def converti_al_plateau(
    pianificatore: torch.optim.lr_scheduler.LambdaLR, storia: list[dict[str, Any]], passi_fatti: int
) -> FattorePlateau:
    """Porta il plateau appena costruito dove sarebbe dopo `storia` e `passi_fatti` passi, per lo
    stato salvato col passo costante (prima del 04/12): livello, minimo ed epoche ferme dalle
    validazioni a 1 km rigiocate, riscaldamento contato sui passi fatti; il passo dei gruppi
    cambia subito, come in `dwf.train.riduci_su_plateau`."""
    fattore = rigioca_plateau(pianificatore.lr_lambdas[0], storia)
    pianificatore.last_epoch = passi_fatti
    for gruppo, base in zip(
        pianificatore.optimizer.param_groups, pianificatore.base_lrs, strict=True
    ):
        # Come la salva train.py; lo stato dell'ottimizzatore senza plateau non ce l'ha.
        gruppo["initial_lr"] = base
        gruppo["lr"] = base * fattore(passi_fatti)
    return fattore


def cambio_dell_autore(
    limiti: dict[str, Any], dall_epoca: int, prima: dict[str, Any]
) -> dict[str, Any]:
    """Il cambio di epoche, arresto e passo deciso dall'autore il 04/12, per metadati e log."""
    plateau = limiti["plateau"]
    testo = (
        f"parametri cambiati dall'autore il {CAMBIO_DELL_AUTORE:%d/%m}: {limiti['epoche']} "
        f"epoche, plateau come train.py (riscaldamento {plateau['riscaldamento']:g} dei passi, "
        f"pazienza {plateau['pazienza']}, riduzione {plateau['riduzione']:g}, minimo "
        f"{plateau['minimo']:g}, sulla perdita a 1 km), arresto dopo {limiti['pazienza']} senza "
        f"miglioramento; dall'epoca {dall_epoca}, prima passo costante {prima['passo']:g}, al "
        f"piu' {prima['epoche_massime']} epoche e arresto dopo {prima['pazienza']}"
    )
    return {"data": CAMBIO_DELL_AUTORE.isoformat(), "dall_epoca": dall_epoca, "testo": testo}


def riprendi_il_plateau(
    stato: dict[str, Any],
    ottimizzatore_salvato: dict[str, Any],
    pianificatore: torch.optim.lr_scheduler.LambdaLR,
    passi_per_epoca: int,
    limiti: dict[str, Any],
) -> dict[str, Any] | None:
    """Dopo il ripristino di `stato`, gia' passato da `controlla_latest`: converte lo stato senza
    plateau (`converti_al_plateau`) o controlla che il plateau salvato sia quello della cronologia
    rigiocata; restituisce il cambio dei parametri dell'autore, nuovo o gia' scritto in latest."""
    epoca = int(stato["epoch"])
    passi_fatti = epoca * passi_per_epoca
    passi_media = stato["runtime"]["media"]["passi"]
    if passi_media != passi_fatti:
        raise TrainingError(
            f"latest ha {passi_media} passi della media, attesi {epoca} epoche da {passi_per_epoca}"
        )
    if stato["runtime"]["scheduler"] is None:
        converti_al_plateau(pianificatore, stato["history"], passi_fatti)
        return cambio_dell_autore(limiti, epoca + 1, ottimizzatore_salvato)
    fattore = pianificatore.lr_lambdas[0]
    rigiocato = rigioca_plateau(
        FattorePlateau(fattore.riscaldamento, fattore.pazienza, fattore.riduzione, fattore.minimo),
        stato["history"],
    )
    salvato = (fattore.livello, fattore.migliore, fattore.epoche_ferme)
    if pianificatore.last_epoch != passi_fatti or salvato != (
        rigiocato.livello,
        rigiocato.migliore,
        rigiocato.epoche_ferme,
    ):
        raise TrainingError("Il plateau di latest non e' quello della cronologia rigiocata")
    return ottimizzatore_salvato.get("cambio")


def segna_avanzamento(
    percorso: Path, fasi: list[tuple[str, int]], epoca: int, fase: int
) -> Callable[[int], None]:
    """Come `avanzamento` in `dwf.train.train_fold`, per il quadro di scripts/supervisore.ps1:
    riscrive `percorso` con lo stesso schema dopo il primo e l'ultimo batch della fase e, in
    mezzo, al piu' ogni `AVANZAMENTO_OGNI_SECONDI`."""
    nome_fase, totale = fasi[fase]
    ultima = 0.0

    def segna(fatti: int) -> None:
        nonlocal ultima
        adesso = time.monotonic()
        if 1 < fatti < totale and adesso - ultima < AVANZAMENTO_OGNI_SECONDI:
            return
        ultima = adesso
        _scrivi_avanzamento(
            percorso,
            {
                "epoca": epoca,
                "fase": nome_fase,
                "indice_fase": fase,
                "fatti": fatti,
                "totale": totale,
                "fasi": [{"nome": nome, "totale": quanti} for nome, quanti in fasi],
            },
        )

    return segna


def voce_di_epoca(
    epoca: int,
    train: tuple[float, dict[str, float], float] | None,
    val: tuple[float, dict[str, float], float],
    perdita_fine: PerditaInnesto,
    finestre: tuple[int, int],
    memoria_usata: str,
) -> dict[str, Any]:
    """Voce della cronologia: le chiavi di `dwf.train.EpochRecord`, con le componenti di train e
    di validazione di `run_epoch` come in train.py, piu' perdite a 1 km e grossa, durate, finestre
    e memoria; fra le componenti di validazione la MAE della temperatura a 1 km in gradi anche
    come `t2m_mae_1km_celsius` (in `run_epoch` e' `innesto_t2m_mae`)."""
    perdita_val, componenti_val, durata_val = val
    fine_val, grossa_val = termini_della_perdita(componenti_val, perdita_val, perdita_fine)
    if "innesto_t2m_mae" in componenti_val:
        componenti_val = componenti_val | {"t2m_mae_1km_celsius": componenti_val["innesto_t2m_mae"]}
    record: dict[str, Any] = {
        "epoch": epoca,
        "train_loss": None,
        "train_1km": None,
        "val_loss": perdita_val,
        "val_1km": fine_val,
        "val_grossa": grossa_val,
        "seconds": durata_val,
        "seconds_train": 0.0,
        "seconds_val": durata_val,
        "finestre_train": finestre[0],
        "finestre_val": finestre[1],
        "components": {},
        "val_components": componenti_val,
        "memoria": memoria_usata,
    }
    if train is not None:
        perdita_train, componenti_train, durata_train = train
        record["train_loss"] = perdita_train
        fine_train, _ = termini_della_perdita(componenti_train, perdita_train, perdita_fine)
        record["train_1km"] = fine_train
        record["seconds"] = durata_train + durata_val
        record["seconds_train"] = durata_train
        record["components"] = componenti_train
    valori = (perdita_val, fine_val, *([] if train is None else [train[0]]))
    if not all(math.isfinite(valore) for valore in valori):
        raise TrainingError(f"Perdita non finita all'epoca {epoca}: {valori}")
    return record


def _senza_array(valore: Any) -> Any:
    """La decodifica di `dwf.checkpoint` senza leggere gli array: al posto dei tensori il nome."""
    if not isinstance(valore, dict) or "kind" not in valore:
        return valore
    if valore["kind"] in ("tensor", "ndarray"):
        return valore["array"]
    voci = valore["items"]
    if valore["kind"] == "dict":
        return {_senza_array(chiave): _senza_array(voce) for chiave, voce in voci}
    if valore["kind"] == "tuple":
        return tuple(_senza_array(voce) for voce in voci)
    return [_senza_array(voce) for voce in voci]


def piano_della_ripresa(cartella: Path, config: Config) -> dict[str, Any]:
    """Cosa farebbe `--riprendi` con lo stato `latest` in `cartella`, senza costruire la rete ne'
    leggere dati: gli stessi controlli e lo stesso plateau (`controlla_latest`,
    `riprendi_il_plateau`) su un ottimizzatore di due parametri, dal solo training_state.json (gli
    array di ottimizzatore e media non servono al passo)."""
    # Dalla generazione salvata, anche se la sua pubblicazione si e' fermata a meta'.
    stato = json.loads(leggi_file(cartella, STATE_METADATA_NAME))
    stato["runtime"] = _senza_array(stato["runtime"])
    metadati = json.loads(leggi_file(cartella, METADATA_NAME))
    salvato = metadati.get("ottimizzatore", {})
    epoca, epoca_migliore = int(stato["epoch"]), int(stato["best_epoch"])
    piano: dict[str, Any] = {
        "epoca_salvata": epoca,
        "migliore": {"epoca": epoca_migliore, MONITOR: stato["best_val_loss"]},
        "completata": bool(stato["completed"]),
    }
    if piano["completata"]:
        return piano
    addestramento = config.training
    limiti = limiti_della_config(config)
    passi_per_epoca = len(
        WindowBatchSampler(
            metadati[CHIAVE_CORSE_IFS]["finestre"]["train"],
            1,
            addestramento.batch_size,
            max_batches=max(1, addestramento.samples_per_epoch // addestramento.batch_size),
            windows_per_batch=addestramento.windows_per_batch,
        )
    )
    attesa = descrizione_del_passo(
        salvato.get("passo"),
        addestramento.weight_decay,
        addestramento.ema_decay,
        limiti,
        limiti["epoche"],
    )
    a_passo_costante = controlla_latest(stato, salvato, attesa)
    parametri = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    ottimizzatore = torch.optim.AdamW(
        [{"params": parametri[:1]}, {"params": parametri[1:], "weight_decay": 0.0}],
        lr=salvato["passo"],
        weight_decay=addestramento.weight_decay,
    )
    pianificatore = pianificatore_del_passo(
        ottimizzatore, config, limiti["epoche"], passi_per_epoca
    )
    # Come il ripristino di latest: passo dei gruppi salvato, plateau salvato se c'e'.
    for gruppo, gruppo_salvato in zip(
        ottimizzatore.param_groups, stato["runtime"]["optimizer"]["param_groups"], strict=True
    ):
        gruppo["lr"] = gruppo_salvato["lr"]
    if not a_passo_costante:
        pianificatore.load_state_dict(stato["runtime"]["scheduler"])
    cambio = riprendi_il_plateau(stato, salvato, pianificatore, passi_per_epoca, limiti)
    fattore = pianificatore.lr_lambdas[0]
    return piano | {
        "formato": "passo costante, da convertire al plateau" if a_passo_costante else "plateau",
        "limiti": limiti,
        "passi_per_epoca": passi_per_epoca,
        "passi_fatti": pianificatore.last_epoch,
        "plateau": {
            "livello": fattore.livello,
            "migliore": fattore.migliore,
            "epoche_ferme": fattore.epoche_ferme,
            "riscaldamento_passi": fattore.riscaldamento,
        },
        "passo_dei_gruppi": [gruppo["lr"] for gruppo in ottimizzatore.param_groups],
        "prossima_epoca": epoca + 1,
        "arresto_se_non_migliora_dopo_l_epoca": epoca_migliore + limiti["pazienza"],
        "ultima_epoca": limiti["epoche"],
        "cambio": cambio,
    }


def memoria(dispositivo: torch.device) -> str:
    """Memoria privata del processo e, su XPU, picco del dispositivo dall'ultimo azzeramento."""
    processo = psutil.Process().memory_info()
    testo = f"processo {getattr(processo, 'private', processo.rss) / 1e9:.1f} GB"
    if dispositivo.type == "xpu":
        testo += f", picco XPU {torch.xpu.max_memory_allocated() / 1e9:.1f} GB"
    return testo


def riga_di_epoca(record: dict[str, Any], migliore: bool) -> str:
    validazione = record["val_components"]
    testo = f"epoca {record['epoch']:3d}"
    if record["train_loss"] is not None:
        testo += f"  train {record['train_loss']:.4f} (1 km {record['train_1km']:.4f})"
    testo += (
        f"  val {record['val_loss']:.4f} (1 km {record['val_1km']:.5f}, grossa "
        f"{record['val_grossa']:.4f})"
    )
    if "innesto_t2m_mae" in validazione:
        testo += f"  t2m 1 km mae {validazione['innesto_t2m_mae']:.3f} C"
    if "t2m_mae_celsius" in validazione:
        testo += f", grossa {validazione['t2m_mae_celsius']:.3f} C"
    if "innesto_td2m_mae" in validazione:
        testo += f"; td2m 1 km mae {validazione['innesto_td2m_mae']:.3f} C"
    if "innesto_vento_mae" in validazione:
        testo += f"; vento 1 km mae {validazione['innesto_vento_mae']:.2f} m/s"
    spread = [
        f"{nome} {validazione[f'innesto_{nome}_spread']:.2f}"
        for nome in ("t2m", "td2m", "u10", "v10")
        if f"innesto_{nome}_spread" in validazione
    ]
    if spread:
        testo += "; spread 1 km " + " ".join(spread)
    if record["train_loss"] is not None:
        testo += (
            f"  {record['seconds_train']:.0f} s train "
            f"({record['seconds_train'] / record['finestre_train']:.2f} s/finestra)"
        )
    testo += f" + {record['seconds_val']:.0f} s val  {record['memoria']}"
    return testo + (" *" if migliore else "")


def analizza_argomenti() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG,
        help="copia di configs/h_6h_5g_innesto.yaml con le cartelle della rifinitura",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "xpu"), default="auto")
    parser.add_argument(
        "--num-workers", type=int, default=2, help="processi di lettura dei dati (default 2)"
    )
    parser.add_argument(
        "--max-finestre",
        type=int,
        default=None,
        help="solo le prime N finestre di train e di validazione (prove)",
    )
    parser.add_argument(
        "--max-epoche",
        type=int,
        default=None,
        help="al piu' N epoche di addestramento (di norma training.epochs della configurazione)",
    )
    parser.add_argument("--riprendi", action="store_true", help="riprende dallo stato latest")
    parser.add_argument(
        "--cartella",
        type=Path,
        default=None,
        help="cartella d'uscita al posto di models/h_6h_5g_innesto_corse_ifs/fold_94 (prove)",
    )
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers non puo' essere negativo")
    if args.max_finestre is not None and args.max_finestre < 1:
        parser.error("--max-finestre deve essere almeno 1")
    if args.max_epoche is not None and args.max_epoche < 1:
        parser.error("--max-epoche deve essere almeno 1")
    return args


def rifinisci(
    args: argparse.Namespace, config: Config, sorgente: Config, destinazione: Path
) -> int:
    """La rifinitura in `destinazione`; 0 anche quando si ferma per la pausa di P."""
    latest = destinazione / LATEST_NAME
    cartella_migliore = destinazione / BEST_NAME
    file_avanzamento = destinazione / AVANZAMENTO_NAME
    limiti = limiti_della_config(config)
    stato: dict[str, Any] | None = None
    if args.riprendi:
        # Basta la cartella: lo stato puo' essere ancora nella generazione da pubblicare.
        if not latest.is_dir():
            raise TrainingError(
                f"Nessuno stato da riprendere in {latest}: avviare senza --riprendi"
            )
        stato = load_training_state(latest)
        if stato.get("completed"):
            print(f"rifinitura gia' completata in {destinazione} (migliore: {stato['best_epoch']})")
            return 0
    elif latest.exists() or cartella_migliore.exists():
        raise TrainingError(
            f"{destinazione} ha gia' una rifinitura: usare --riprendi o un'altra --cartella"
        )
    storia: list[dict[str, Any]] = [] if stato is None else list(stato["history"])
    attesa = durata_attesa(storia)
    if sovrapposta_alla_pausa(datetime.now(UTC), attesa):
        print(
            f"pausa per P: {datetime.now(UTC):%H:%M} UTC piu' {attesa} toccherebbe le "
            "09:00-10:30 UTC; nulla di nuovo da salvare, rilanciare dopo le 10:30 UTC"
            + (" con --riprendi" if stato is not None else "")
        )
        return 0

    dispositivo = resolve_device(args.device)
    seme = config.training.seed + FOLD
    torch.manual_seed(seme)
    np.random.seed(seme)
    cartella_sorgente = sorgente.fold_dir(FOLD)
    rete, stats, ingressi, uscite, metadati_sorgente = carica_sorgente(sorgente, FOLD)
    impronta_dati = data_fingerprint(config, FOLD)
    if impronta_dati != metadati_sorgente.get("data"):
        raise TrainingError("Le finestre del fold 94 non sono piu' quelle della versione con INCA")
    totali, della_parte, _ = conta_parametri(rete)
    canali_inca = rete.innesto.spec.in_channels
    print(
        f"partenza: {cartella_sorgente}, epoca {metadati_sorgente['epoch']} "
        f"(pesi {metadati_sorgente.get('weights')}, val {metadati_sorgente['val_loss']:.4f}); "
        f"{totali:,} parametri, {della_parte:,} della parte a 1 km, ingresso INCA {canali_inca} "
        "canali"
    )
    batch_per_epoca = max(1, config.training.samples_per_epoch // config.training.batch_size)
    passo, livello, passo_pieno = passo_della_sorgente(
        cartella_sorgente, EPOCA_SORGENTE, batch_per_epoca
    )
    decadimento = config.training.weight_decay
    print(
        f"passo AdamW pieno {passo:.4g} = {passo_pieno:.4g} x livello {livello:g} del plateau "
        f"all'epoca {EPOCA_SORGENTE} (cronologia rigiocata, coerente con lo stato salvato); "
        f"weight decay {decadimento:g}"
    )

    lettore = build_reader(config, ingressi, cache_size=1)
    inca = LettoreInca(config.inca_path)
    corse = LettoreCorseIfs(config.data_root / CARTELLA_CORSE, inca.lat, inca.lon, stats)
    inizi_train = finestre_con_corsa(config, "train", lettore, corse)
    inizi_val = finestre_con_corsa(config, "val", lettore, corse)
    ingressi_slot = config.windows.input_slots
    for nome, inizi in (("train", inizi_train), ("validazione", inizi_val)):
        if not inizi:
            raise TrainingError(f"Nessuna finestra di {nome} con T0 alle 00 UTC e la corsa IFS")
        primo = lettore.valid_time(inizi[0] + ingressi_slot - 1)
        ultimo = lettore.valid_time(inizi[-1] + ingressi_slot - 1)
        print(
            f"finestre di {nome} del fold {FOLD} con T0 alle 00 UTC e la corsa IFS: {len(inizi)} "
            f"(T0 {primo:%Y-%m-%d} - {ultimo:%Y-%m-%d})"
        )
    if args.max_finestre is not None:
        inizi_train = inizi_train[: args.max_finestre]
        inizi_val = inizi_val[: args.max_finestre]
        print(f"prova: solo {len(inizi_train)} di train e {len(inizi_val)} di validazione")
    impronta = impronta_finestre(inizi_train, inizi_val)

    criterio = CompositeLoss(
        uscite,
        config.training.loss_weights,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    perdita_fine = PerditaInnesto(
        tuple(config.features.inca_bersagli),
        config.windows.output_slots,
        config.training.loss_weights.innesto,
        forma=config.training.loss_weights.gaussian_form,
        pesi=config.training.loss_weights.innesto_per_target,
    )
    canale_quota = ingressi.index_of("z") if "z" in ingressi.static_variables else None
    terra = terra_per_soglie(config, ingressi, stats)
    rumore_canali = maschera_rumore_ingresso(config, ingressi, dispositivo)
    lotto = config.training.batch_size
    per_lotto = config.training.windows_per_batch
    massimo_val = max(1, batch_per_epoca // 4)
    seme_val = config.training.seed + 1000 + FOLD

    def valuta(
        loader: Any, avanzamento: Callable[[int], None] | None = None
    ) -> tuple[float, dict[str, float], float]:
        avvio = time.perf_counter()
        misure = MisureFini(perdita_fine, stats)
        perdita, componenti = run_epoch(
            rete,
            loader,
            criterio,
            None,
            None,
            uscite,
            channels_last=config.training.channels_last,
            canale_quota=canale_quota,
            readable_stats=stats,
            device=dispositivo,
            terra=terra,
            avanzamento=avanzamento,
            innesto=misure,
        )
        return perdita, componenti | misure.medie(), time.perf_counter() - avvio

    rete = rete.to(dispositivo)
    if config.training.channels_last:
        rete = rete.to(memory_format=torch.channels_last)
    confronto: tuple[float, float, float] | None = None
    if stato is None:
        base = WeatherWindowDataset(
            config,
            ingressi,
            stats,
            inizi_val,
            lettore,
            crop_size=None,
            crops_per_window=1,
            seed=seme_val,
            deterministic_crops=True,
        )
        loader_base = make_loader(
            base,
            lotto,
            shuffle=False,
            seed=config.training.seed,
            max_batches=massimo_val,
            num_workers=0,
            windows_per_batch=per_lotto,
        )
        fasi_partenza = [
            ("validazione senza IFS", len(loader_base)),
            ("validazione media", len(loader_base)),
        ]
        perdita_base, componenti_base, durata_base = valuta(
            loader_base, segna_avanzamento(file_avanzamento, fasi_partenza, 0, 0)
        )
        fine_base, grossa_base = termini_della_perdita(componenti_base, perdita_base, perdita_fine)
        confronto = (perdita_base, fine_base, grossa_base)
        print(
            f"epoca {EPOCA_SORGENTE} senza canali IFS sulle {len(inizi_val)} finestre di "
            f"validazione: val {perdita_base:.6f} (1 km {fine_base:.6f}, grossa "
            f"{grossa_base:.6f}), {durata_base:.0f} s"
        )
        del loader_base, base

    allarga_ingresso_inca(rete, CANALI_CORSE_IFS)
    if config.training.channels_last:
        rete = rete.to(memory_format=torch.channels_last)
    allenabili = congela_tranne_inca(rete)
    totali, della_parte, n_allenabili = conta_parametri(rete)
    print(
        f"rete allargata: ingresso a 1 km di {rete.innesto.spec.in_channels} canali ({canali_inca} "
        f"INCA + {CANALI_CORSE_IFS} IFS), {totali:,} parametri, allenabili {n_allenabili:,} in "
        f"{len(allenabili)} tensori (parte a 1 km {della_parte:,}), il resto congelato"
    )
    ottimizzatore = torch.optim.AdamW(
        gruppi_di_decadimento([p for p in rete.parameters() if p.requires_grad], decadimento),
        lr=passo,
        weight_decay=decadimento,
    )
    media = media_della_parte_inca(rete, config.training.ema_decay)
    print(
        f"media esponenziale come la versione con INCA: decay {media.decay:g} con la rampa di "
        f"MediaEsponenziale, aggiornata dopo ogni passo su {len(media.ombra)} tensori "
        f"({sum(valore.numel() for valore in media.ombra.values()):,} valori); validazione, "
        "scelta e best sui pesi medi"
    )
    dataset_train = DatasetCorseIfs(
        config,
        ingressi,
        stats,
        inizi_train,
        lettore,
        crop_size=None,
        crops_per_window=1,
        seed=seme,
        corse=corse,
    )
    dataset_val = DatasetCorseIfs(
        config,
        ingressi,
        stats,
        inizi_val,
        lettore,
        crop_size=None,
        crops_per_window=1,
        seed=seme_val,
        deterministic_crops=True,
        corse=corse,
    )
    loader_train = make_loader(
        dataset_train,
        lotto,
        shuffle=True,
        seed=seme,
        max_batches=batch_per_epoca,
        num_workers=args.num_workers,
        windows_per_batch=per_lotto,
    )
    loader_val = make_loader(
        dataset_val,
        lotto,
        shuffle=False,
        seed=config.training.seed,
        max_batches=massimo_val,
        num_workers=args.num_workers,
        windows_per_batch=per_lotto,
    )

    n_epoche = limiti["epoche"] if args.max_epoche is None else args.max_epoche
    passi_per_epoca = len(loader_train)
    pianificatore = pianificatore_del_passo(ottimizzatore, config, n_epoche, passi_per_epoca)
    fattore = pianificatore.lr_lambdas[0]
    print(
        f"come train.py, dalla configurazione: al piu' {n_epoche} epoche da {passi_per_epoca} "
        f"passi, arresto dopo {limiti['pazienza']} senza miglioramento; passo {passo:.4g} x "
        f"livello del plateau (riscaldamento {fattore.riscaldamento} passi, pazienza "
        f"{fattore.pazienza}, riduzione {fattore.riduzione:g}, minimo {fattore.minimo:g}); "
        "migliore, plateau e arresto sulla perdita a 1 km di validazione"
    )
    fasi = [("addestramento", passi_per_epoca), ("validazione media", len(loader_val))]
    blocco_ifs = {
        **descrizione_canali(stats),
        "canali_inca": canali_inca,
        "finestre": {"train": len(inizi_train), "val": len(inizi_val), "impronta": impronta},
    }
    descrizione_sorgente = {
        "config": str(CONFIG_SORGENTE.relative_to(RADICE).as_posix()),
        "cartella": str(cartella_sorgente),
        "epoca": metadati_sorgente["epoch"],
        "val_loss": metadati_sorgente["val_loss"],
        "pesi": metadati_sorgente.get("weights"),
        "impronta_configurazione": metadati_sorgente.get(CHIAVE_PROVENIENZA, {}).get(
            "impronta_configurazione"
        ),
    }
    descrizione_ottimizzatore = descrizione_del_passo(
        passo, decadimento, media.decay, limiti, n_epoche
    ) | {
        "passo_pieno_sorgente": passo_pieno,
        "livello_plateau_sorgente": livello,
        "riscaldamento_passi": fattore.riscaldamento,
    }
    tracciatura = provenienza(config)

    def metadati(record: dict[str, Any], tipo: str, completata: bool) -> dict[str, Any]:
        return {
            "in_channels": ingressi.n_channels,
            "architecture": config.model.architecture,
            "fold": FOLD,
            "epoch": record["epoch"],
            "val_loss": record["val_loss"],
            "val_1km": record["val_1km"],
            "val_grossa": record["val_grossa"],
            "weights": "media_esponenziale" if tipo == "best" else "grezzi",
            "channels": ingressi.describe(),
            "outputs": uscite.describe(),
            "data": impronta_dati,
            "checkpoint_kind": tipo,
            "completed": completata,
            CHIAVE_CORSE_IFS: blocco_ifs,
            "sorgente": descrizione_sorgente,
            "ottimizzatore": descrizione_ottimizzatore,
            CHIAVE_PROVENIENZA: tracciatura,
        }

    def salva_migliore(record: dict[str, Any], completata: bool) -> None:
        with media.applicata(rete):
            salva_rete_corse_ifs(cartella_migliore, rete, metadati(record, "best", completata))

    def salva(record: dict[str, Any], epoca_migliore: int, migliore: float, completata: bool):
        # Pesi, metadati e stato in una generazione sola; nello stato il monitor per il quadro.
        salva_generazione(
            latest,
            contenuti_rete_corse_ifs(rete, metadati(record, "latest", completata))
            | contenuti_dello_stato(
                epoch=record["epoch"],
                best_epoch=epoca_migliore,
                best_val_loss=migliore,
                history=storia,
                completed=completata,
                optimizer=ottimizzatore,
                scheduler=pianificatore,
                media=media,
                dispositivo=dispositivo,
                aggiunte={"monitor": MONITOR},
            ),
        )
        # best dopo latest: se la corsa cade fra i due, --riprendi lo rifa' dallo stato.
        if record["epoch"] == epoca_migliore:
            salva_migliore(record, completata)

    def registra(
        epoca: int,
        train: tuple[float, dict[str, float], float] | None,
        val: tuple[float, dict[str, float], float],
    ) -> dict[str, Any]:
        finestre = (len(inizi_train), len(inizi_val))
        return voce_di_epoca(epoca, train, val, perdita_fine, finestre, memoria(dispositivo))

    if stato is not None:
        try:
            pesi, metadati_latest = load_model(latest)
        except PersistenceError as errore:
            raise TrainingError(f"Pesi latest non leggibili: {errore}") from errore
        if metadati_latest.get("epoch") != stato.get("epoch"):
            raise TrainingError(
                "Stato latest incoerente: epoca dei pesi diversa da quella dello stato"
            )
        salvato = metadati_latest.get(CHIAVE_CORSE_IFS, {}).get("finestre", {})
        if salvato.get("impronta") != impronta:
            raise TrainingError(
                "Le finestre non sono quelle della corsa da riprendere (--max-finestre diverso?)"
            )
        ottimizzatore_salvato = metadati_latest.get("ottimizzatore", {})
        if ottimizzatore_salvato.get("passo") != passo:
            raise TrainingError("Il passo ricostruito non e' quello della corsa da riprendere")
        a_passo_costante = controlla_latest(stato, ottimizzatore_salvato, descrizione_ottimizzatore)
        rete.load_state_dict({nome: torch.from_numpy(valori) for nome, valori in pesi.items()})
        forme_attese = {nome: valore.shape for nome, valore in media.ombra.items()}
        try:
            restore_training_state(
                stato,
                optimizer=ottimizzatore,
                scheduler=None if a_passo_costante else pianificatore,
                media=media,
                dispositivo=dispositivo,
            )
        except (CheckpointError, KeyError, ValueError, RuntimeError) as errore:
            raise TrainingError(f"Stato latest non ripristinabile: {errore}") from errore
        forme_salvate = {nome: valore.shape for nome, valore in media.ombra.items()}
        if forme_salvate != forme_attese or stato["runtime"]["media"]["decay"] != media.decay:
            raise TrainingError("La media esponenziale di latest non e' quella di questa corsa")
        media.ombra = {nome: valore.to(dispositivo) for nome, valore in media.ombra.items()}
        cambio = riprendi_il_plateau(
            stato, ottimizzatore_salvato, pianificatore, passi_per_epoca, limiti
        )
        if cambio is not None:
            descrizione_ottimizzatore["cambio"] = cambio
            if a_passo_costante:
                print(cambio["testo"])
        migliore = float(stato["best_val_loss"])
        epoca_migliore = int(stato["best_epoch"])
        prima = int(stato["epoch"]) + 1
        su_disco = stato_del_migliore(
            cartella_migliore, prima - 1, epoca_migliore, migliore, MONITOR, ("indietro",)
        )
        if su_disco == "indietro":
            salva_migliore(storia[-1], False)
            print(
                "best rifatto dallo stato di latest: la migliore e' l'epoca salvata "
                f"{epoca_migliore}, la corsa era caduta prima di scriverne best"
            )
        avanza_campionatore(loader_train.batch_sampler, int(stato["epoch"]))
        print(
            f"ripresa dall'epoca {prima}: migliore l'epoca {epoca_migliore} (1 km {migliore:.6f}); "
            f"passo {ottimizzatore.param_groups[0]['lr']:.4g}, livello {fattore.livello:g} del "
            f"plateau con {fattore.epoche_ferme} epoche senza miglioramento"
        )
    else:
        write_table(stats.to_table(), NORM_STATS, destinazione)
        if dispositivo.type == "xpu":
            torch.xpu.reset_peak_memory_stats()
        with media.applicata(rete):
            validazione = valuta(
                loader_val, segna_avanzamento(file_avanzamento, fasi_partenza, 0, 1)
            )
        record = registra(0, None, validazione)
        storia.append(record)
        migliore, epoca_migliore, prima = record[MONITOR], 0, 1
        # La partenza e' il primo minimo anche per il plateau, come per migliore e arresto.
        riduci_su_plateau(pianificatore, record[MONITOR])
        print(riga_di_epoca(record, True))
        if confronto is not None:
            print(
                f"  scarto dall'epoca {EPOCA_SORGENTE} senza canali IFS: val "
                f"{record['val_loss'] - confronto[0]:+.2e}, 1 km "
                f"{record['val_1km'] - confronto[1]:+.2e}, grossa "
                f"{record['val_grossa'] - confronto[2]:+.2e}"
            )
        salva(record, epoca_migliore, migliore, False)

    if prima > n_epoche:
        print(f"nessuna epoca da fare: l'ultima salvata e' la {prima - 1} su {n_epoche}")
        return 0
    for epoca in range(prima, n_epoche + 1):
        attesa = durata_attesa(storia)
        adesso = datetime.now(UTC)
        if sovrapposta_alla_pausa(adesso, attesa):
            print(
                f"pausa per P: {adesso:%H:%M} UTC piu' {attesa} (durata attesa dell'epoca "
                f"{epoca}) toccherebbe le 09:00-10:30 UTC; stato salvato all'epoca {epoca - 1} "
                f"in {latest}; riprendere dopo le 10:30 UTC con --riprendi"
            )
            return 0
        if dispositivo.type == "xpu":
            torch.xpu.reset_peak_memory_stats()
        avvio = time.perf_counter()
        perdita_train, componenti_train = run_epoch(
            rete,
            loader_train,
            criterio,
            ottimizzatore,
            config.training.grad_clip_norm,
            uscite,
            pianificatore,
            channels_last=config.training.channels_last,
            media=media,
            rumore_ingresso=config.training.input_noise_std,
            canale_quota=canale_quota,
            device=dispositivo,
            maschera_rumore=rumore_canali,
            terra=terra,
            avanzamento=segna_avanzamento(file_avanzamento, fasi, epoca, 0),
            innesto=perdita_fine,
        )
        durata_train = time.perf_counter() - avvio
        with media.applicata(rete):
            validazione = valuta(loader_val, segna_avanzamento(file_avanzamento, fasi, epoca, 1))
        record = registra(epoca, (perdita_train, componenti_train, durata_train), validazione)
        storia.append(record)
        if record[MONITOR] < migliore:
            migliore, epoca_migliore = record[MONITOR], epoca
        # Prima di latest, come train.py: livello e contatori del plateau ripartono con --riprendi.
        ridotto = riduci_su_plateau(pianificatore, record[MONITOR])
        completata = deve_fermarsi(epoca, epoca_migliore, limiti["pazienza"]) or epoca == n_epoche
        salva(record, epoca_migliore, migliore, completata)
        print(riga_di_epoca(record, epoca == epoca_migliore))
        if ridotto is not None:
            print(
                f"  passo ridotto a {ridotto:g} volte il pieno ({ridotto * passo:.3g}) dopo "
                f"{fattore.pazienza} epoche senza miglioramento"
            )
        if completata:
            if epoca < n_epoche:
                print(
                    f"arresto anticipato: {epoca - epoca_migliore} epoche senza miglioramento "
                    f"(pazienza {limiti['pazienza']})"
                )
            break

    (destinazione / HISTORY_NAME).write_text(json.dumps(storia, indent=2), encoding="utf-8")
    print(
        f"rifinitura finita: migliore l'epoca {epoca_migliore} (1 km {migliore:.6f}) in "
        f"{cartella_migliore}"
    )
    return 0


def main() -> int:
    args = analizza_argomenti()
    config = Config.load(args.config, project_root=RADICE)
    sorgente = Config.load(CONFIG_SORGENTE, project_root=RADICE)
    controlla_copia(config, sorgente, args.config.name)
    if args.max_epoche is not None and args.max_epoche > config.training.epochs:
        raise TrainingError(
            f"--max-epoche oltre le {config.training.epochs} epoche della configurazione"
        )
    cartella_sorgente = sorgente.fold_dir(FOLD)
    destinazione = (args.cartella if args.cartella is not None else config.fold_dir(FOLD)).resolve()
    if destinazione == cartella_sorgente or cartella_sorgente in destinazione.parents:
        raise TrainingError(f"Non si scrive nella cartella della versione con INCA: {destinazione}")
    with blocca_destinazione(destinazione):
        return rifinisci(args, config, sorgente, destinazione)


if __name__ == "__main__":
    with registra_esecuzione("rifinisci_corse_ifs", archivia_codice=True):
        raise SystemExit(main())
