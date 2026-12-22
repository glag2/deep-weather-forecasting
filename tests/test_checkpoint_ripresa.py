"""Riprese di `train_fold` su CPU, con una rete minima e dati sintetici.

R05: una corsa interrotta e ripresa arriva agli stessi pesi della corsa continua anche con gli
aumenti accesi (stazioni spente a caso), perche' gli aumenti seguono epoca e campione e non la
vita del dataset. R04: un'estensione interrotta prima di un minimo nuovo si riprende col migliore
ereditato dalla sorgente, senza rileggerla; un migliore estraneo o una configurazione diversa
restano rifiutati. nucleo-01: la pulizia delle epoche vecchie non ferma la corsa; alla ripresa il
migliore di un'epoca persa fra migliore e latest resta il riferimento, ogni altro si rifiuta.
nucleo-02: una caduta a meta' epoca riparte dallo snapshot dei lotti gia' fatti.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

import dwf.train as train
from dwf.checkpoint import load_training_state
from dwf.config import Config
from dwf.data.features import STAZIONI_T2M, STAZIONI_TP, InputLayout, NormStats, transform_of
from dwf.persistence import WEIGHTS_NAME, load_model, save_model
from dwf.provenienza import CHIAVE_PROVENIENZA, impronta_configurazione
from dwf.train import CHIAVE_ESTENSIONE, LATEST_NAME, TrainingError, train_fold

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
FORMA = (12, 14)
CELLE_STAZIONI = [(2, 3), (5, 7), (9, 1), (11, 13)]
SALVA_PESI_EPOCA = train._salva_pesi_epoca
SALVA_LATEST = train._save_latest_checkpoint


class Interruzione(Exception):
    """Il processo fermato a meta' di un'epoca."""


class LettoreSintetico:
    """Finestre 12 x 14 con le variabili del layout e stazioni in quattro celle."""

    def __init__(self, layout: InputLayout, n_slots: int = 80) -> None:
        generatore = np.random.default_rng(0)
        forma = (n_slots, *FORMA)
        self._dati = {
            nome: generatore.normal(size=forma).astype(np.float32)
            for nome in layout.dynamic_variables
        }
        pioggia = generatore.exponential(0.0005, size=forma)
        pioggia[pioggia < 0.0002] = 0.0
        self._dati["tp"] = pioggia.astype(np.float32)
        self._dati["sf"] = (0.5 * pioggia).astype(np.float32)
        for nome in (STAZIONI_T2M, STAZIONI_TP):
            campo = np.full(forma, np.nan, dtype=np.float32)
            for riga, colonna in CELLE_STAZIONI:
                campo[:, riga, colonna] = generatore.uniform(0.0, 0.002, n_slots)
            self._dati[nome] = campo
        self.static = {nome: np.zeros(FORMA, dtype=np.float32) for nome in layout.static_variables}
        self.shape = FORMA
        self.latitudes = np.linspace(75.0, 10.0, FORMA[0]).astype(np.float32)
        self.longitudes = np.linspace(-40.0, 60.0, FORMA[1]).astype(np.float32)

    def valid_time(self, slot_index: int) -> datetime:
        return datetime(2024, 1, 1, 6, tzinfo=UTC) + timedelta(hours=6 * int(slot_index))

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        return {nome: valori[start : start + length] for nome, valori in self._dati.items()}


class ReteMinima(torch.nn.Module):
    """Una convoluzione 1 x 1: pesi, gradienti e ottimizzatore veri, in pochi millisecondi."""

    def __init__(self, canali: int, uscite: int) -> None:
        super().__init__()
        self.strato = torch.nn.Conv2d(canali, uscite, kernel_size=1)
        self.n_parameters = sum(parametro.numel() for parametro in self.parameters())

    def forward(self, caratteristiche: torch.Tensor) -> torch.Tensor:
        return self.strato(caratteristiche)


def _statistiche(config: Config, layout: InputLayout, *args: object, **kwargs: object) -> NormStats:
    """Media 0 e deviazione 1 con le trasformazioni vere, che l'estensione ricontrolla."""
    nomi = list(layout.normalized_variables)
    trasformazioni = {nome: transform_of(nome) for nome in nomi}
    return NormStats(
        mean=dict.fromkeys(nomi, 0.0),
        std=dict.fromkeys(nomi, 1.0),
        transform={nome: coppia[0] for nome, coppia in trasformazioni.items()},
        scale={nome: coppia[1] for nome, coppia in trasformazioni.items()},
        computed_on_split="train",
    )


@pytest.fixture
def senza_dati(monkeypatch: pytest.MonkeyPatch) -> None:
    """`train_fold` senza store, tabelle, git ne' rete vera."""
    monkeypatch.setattr(
        train,
        "sample_starts",
        lambda config, fold, split: list(range(0, 12, 2)) if split == "train" else [30, 32],
    )
    monkeypatch.setattr(train, "compute_fold_stats", _statistiche)
    monkeypatch.setattr(
        train, "build_reader", lambda config, layout, cache_size=None: LettoreSintetico(layout)
    )
    monkeypatch.setattr(
        train,
        "build_network",
        lambda config, uscite, canali, input_layout=None: ReteMinima(canali, uscite.total_channels),
    )
    monkeypatch.setattr(train, "data_fingerprint", lambda config, fold: {"finestre": "finte"})
    monkeypatch.setattr(
        train,
        "provenienza",
        lambda config: {"impronta_configurazione": impronta_configurazione(config)},
    )


def _config(radice: Path, cartella: str, **addestramento: object) -> Config:
    """default.yaml con le stazioni spente a caso in addestramento e tre lotti per epoca."""
    dati = Config.load(CONFIG_PATH, project_root=radice).model_dump()
    dati["features"]["include_stazioni"] = True
    dati["features"]["stazioni_spente_addestramento"] = 1.0
    dati["paths"]["models_subdir"] = cartella
    dati["training"].update({"samples_per_epoch": 3, "epochs": 2, **addestramento})
    return Config.model_validate(dati)


def _ferma_all_epoca(monkeypatch: pytest.MonkeyPatch, epoca: int) -> None:
    """Ferma la corsa dopo la validazione di `epoca`, prima che ne salvi il latest."""

    def salva_o_ferma(latest, rete, metadati, **stato) -> None:
        if stato["epoch"] == epoca:
            raise Interruzione
        SALVA_LATEST(latest, rete, metadati, **stato)

    monkeypatch.setattr(train, "_save_latest_checkpoint", salva_o_ferma)


def test_una_corsa_ripresa_arriva_agli_stessi_pesi_della_continua(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    continua = _config(tmp_path, "continua")
    train_fold(continua, 0, device="cpu", verbose=False)
    attesi, _ = load_model(continua.fold_dir(0) / LATEST_NAME)

    interrotta = _config(tmp_path, "interrotta")
    _ferma_all_epoca(monkeypatch, 1)
    with pytest.raises(Interruzione):
        train_fold(interrotta, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    assert load_model(interrotta.fold_dir(0) / LATEST_NAME)[1]["epoch"] == 0
    train_fold(interrotta, 0, device="cpu", verbose=False, resume=True)

    ripresi, metadati = load_model(interrotta.fold_dir(0) / LATEST_NAME)
    assert metadati["epoch"] == 1 and set(ripresi) == set(attesi)
    for nome, valori in attesi.items():
        assert np.array_equal(ripresi[nome], valori), nome


def _annota_le_validazioni(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Le perdite delle validazioni di `train_fold`, nell'ordine in cui le calcola."""
    vera = train.run_epoch
    perdite: list[float] = []

    def annotata(rete, loader, criterio, ottimizzatore, *altri, **nominali):
        esito = vera(rete, loader, criterio, ottimizzatore, *altri, **nominali)
        if ottimizzatore is None:
            perdite.append(esito[0])
        return esito

    monkeypatch.setattr(train, "run_epoch", annotata)
    return perdite


def test_solo_pesi_medi_salta_una_validazione_e_non_tocca_l_addestramento(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    perdite = _annota_le_validazioni(monkeypatch)
    comuni = {"epochs": 3, "early_stopping_patience": 0, "ema_decay": 0.9}
    entrambe = _config(tmp_path, "entrambe", **comuni)
    train_fold(entrambe, 0, device="cpu", verbose=False)
    assert len(perdite) == 6
    dei_medi = perdite[1::2]
    perdite.clear()

    sola = _config(tmp_path, "sola", **comuni)
    esito = train_fold(sola, 0, device="cpu", verbose=False, solo_pesi_medi=True)
    assert perdite == dei_medi == [record.val_loss for record in esito.history]
    attesi, _ = load_model(entrambe.fold_dir(0) / LATEST_NAME)
    ottenuti, _ = load_model(sola.fold_dir(0) / LATEST_NAME)
    assert all(np.array_equal(ottenuti[nome], valori) for nome, valori in attesi.items())
    assert load_model(sola.fold_dir(0))[1]["weights"] == "media_esponenziale"
    avanzamento = json.loads(
        (sola.fold_dir(0) / train.AVANZAMENTO_NAME).read_text(encoding="utf-8")
    )
    assert [fase["nome"] for fase in avanzamento["fasi"]] == ["addestramento", "validazione media"]
    assert (avanzamento["indice_fase"], avanzamento["fatti"]) == (1, avanzamento["totale"])


def test_solo_pesi_medi_si_accende_riprendendo_una_corsa(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, "corsa", epochs=4, early_stopping_patience=0, ema_decay=0.9)
    _ferma_all_epoca(monkeypatch, 2)
    with pytest.raises(Interruzione):
        train_fold(config, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    perdite = _annota_le_validazioni(monkeypatch)
    esito = train_fold(config, 0, device="cpu", verbose=False, resume=True, solo_pesi_medi=True)
    assert [record.epoch for record in esito.history] == [0, 1, 2, 3]
    assert perdite == [record.val_loss for record in esito.history[2:]]


def test_solo_pesi_medi_senza_la_media_si_rifiuta(tmp_path: Path, senza_dati: None) -> None:
    config = _config(tmp_path, "senza_media", ema_decay=0.0)
    with pytest.raises(TrainingError, match="ema_decay"):
        train_fold(config, 0, device="cpu", verbose=False, solo_pesi_medi=True)


def test_un_estensione_interrotta_si_riprende_col_migliore_ereditato(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sorgente = _config(tmp_path, "sorgente")
    train_fold(sorgente, 0, device="cpu", verbose=False)
    _, migliore_sorgente = load_model(sorgente.fold_dir(0))
    # Passo trascurabile: i pesi non si muovono e la validazione non fa un minimo nuovo.
    estesa = _config(tmp_path, "estesa", learning_rate=1e-30, epochs=5, early_stopping_patience=0)
    _ferma_all_epoca(monkeypatch, 3)
    with pytest.raises(Interruzione):
        train_fold(estesa, 0, device="cpu", verbose=False, extend_from=sorgente.fold_dir(0))
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    destinazione = estesa.fold_dir(0)
    pesi, migliore = load_model(destinazione)
    impronta = impronta_configurazione(estesa)
    assert migliore[CHIAVE_PROVENIENZA] == migliore_sorgente[CHIAVE_PROVENIENZA]
    assert migliore["epoch"] == migliore_sorgente["epoch"]
    assert migliore[CHIAVE_ESTENSIONE]["impronta_destinazione"] == impronta
    assert load_model(destinazione / LATEST_NAME)[1]["epoch"] == 2

    # Senza record, o col record di un'altra corsa, il migliore resta di un altro esperimento.
    record = migliore[CHIAVE_ESTENSIONE]
    senza_record = {
        chiave: valore for chiave, valore in migliore.items() if chiave != CHIAVE_ESTENSIONE
    }
    altro_record = migliore | {CHIAVE_ESTENSIONE: record | {"impronta_destinazione": "altra"}}
    for estraneo in (senza_record, altro_record):
        save_model(destinazione, pesi, estraneo)
        with pytest.raises(TrainingError, match="configurazione diversa"):
            train_fold(estesa, 0, device="cpu", verbose=False, resume=True)
    save_model(destinazione, pesi, migliore)
    diversa = _config(tmp_path, "estesa", learning_rate=2e-30, epochs=5, early_stopping_patience=0)
    with pytest.raises(TrainingError, match="configurazione diversa"):
        train_fold(diversa, 0, device="cpu", verbose=False, resume=True)

    # La ripresa non rilegge la sorgente: spostata altrove, l'estensione arriva in fondo.
    shutil.move(sorgente.fold_dir(0), tmp_path / "sorgente_spostata")
    esito = train_fold(estesa, 0, device="cpu", verbose=False, resume=True)
    assert [record.epoch for record in esito.history] == list(range(5))
    assert esito.best_epoch == migliore_sorgente["epoch"]
    assert load_model(destinazione)[1] == migliore
    latest = load_model(destinazione / LATEST_NAME)[1]
    assert latest["epoch"] == 4
    assert latest[CHIAVE_PROVENIENZA]["impronta_configurazione"] == impronta


def test_un_estensione_di_prima_del_record_si_riprende_ricostruendolo(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Estensioni avviate prima del record: con la sorgente com'era il record si ricostruisce una
    volta e la ripresa arriva in fondo; con la sorgente spostata o con un altro migliore la ripresa
    si ferma dicendo come procedere, e una corsa da capo resta rifiutata."""
    monkeypatch.setattr(
        train,
        "provenienza",
        lambda config: {
            "impronta_configurazione": impronta_configurazione(config),
            "cartella_dei_modelli": config.paths.models_subdir,
        },
    )
    sorgente = _config(tmp_path, "sorgente")
    train_fold(sorgente, 0, device="cpu", verbose=False)
    estesa = _config(tmp_path, "estesa", learning_rate=1e-30, epochs=5, early_stopping_patience=0)
    _ferma_all_epoca(monkeypatch, 3)
    with pytest.raises(Interruzione):
        train_fold(estesa, 0, device="cpu", verbose=False, extend_from=sorgente.fold_dir(0))
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    destinazione = estesa.fold_dir(0)
    pesi, migliore = load_model(destinazione)
    # Come le estensioni di prima: il migliore della sorgente copiato senza record.
    di_prima = {
        chiave: valore for chiave, valore in migliore.items() if chiave != CHIAVE_ESTENSIONE
    }
    save_model(destinazione, pesi, di_prima)

    spostata = tmp_path / "sorgente_spostata"
    shutil.move(sorgente.fold_dir(0), spostata)
    with pytest.raises(TrainingError, match="rimettere la sorgente"):
        train_fold(estesa, 0, device="cpu", verbose=False, resume=True)
    shutil.move(spostata, sorgente.fold_dir(0))
    pesi_sorgente, migliore_sorgente = load_model(sorgente.fold_dir(0))
    altri = {nome: valori + 1.0 for nome, valori in pesi_sorgente.items()}
    save_model(sorgente.fold_dir(0), altri, migliore_sorgente)
    with pytest.raises(TrainingError, match="rimettere la sorgente"):
        train_fold(estesa, 0, device="cpu", verbose=False, resume=True)
    with pytest.raises(TrainingError, match="configurazione diversa"):
        train_fold(estesa, 0, device="cpu", verbose=False)
    assert load_model(destinazione)[1] == di_prima

    save_model(sorgente.fold_dir(0), pesi_sorgente, migliore_sorgente)
    esito = train_fold(estesa, 0, device="cpu", verbose=False, resume=True)
    assert [record.epoch for record in esito.history] == list(range(5))
    _, ricostruito = load_model(destinazione)
    record = ricostruito.pop(CHIAVE_ESTENSIONE)
    assert ricostruito == di_prima
    assert record["sorgente"] == str(sorgente.fold_dir(0)) and "ricostruito_il" in record
    assert train.migliore_ereditato(
        ricostruito | {CHIAVE_ESTENSIONE: record}, impronta_configurazione(estesa)
    )


def _epoche_salvate(destinazione: Path) -> list[str]:
    return sorted(cartella.name for cartella in (destinazione / train.EPOCHE_NAME).iterdir())


@pytest.mark.skipif(os.name != "nt", reason="solo Windows rifiuta di cancellare un file aperto")
def test_un_epoca_vecchia_con_un_file_aperto_resta_e_si_toglie_dopo(tmp_path: Path) -> None:
    """nucleo-01: un file di un'epoca vecchia aperto da un altro processo (WinError 32) faceva
    cadere la corsa nella pulizia, dopo il migliore e prima di latest; ora l'epoca resta e si
    toglie al salvataggio dopo."""
    pesi = {"w": np.zeros(2, np.float32)}
    for epoca in range(train.EPOCHE_TENUTE):
        SALVA_PESI_EPOCA(tmp_path, epoca, pesi, {"epoch": epoca})
    aperto = tmp_path / train.EPOCHE_NAME / "epoca_000" / WEIGHTS_NAME
    with aperto.open("rb"):
        SALVA_PESI_EPOCA(tmp_path, train.EPOCHE_TENUTE, pesi, {"epoch": train.EPOCHE_TENUTE})
        assert aperto.is_file()
    assert _epoche_salvate(tmp_path)[0] == "epoca_000"
    SALVA_PESI_EPOCA(tmp_path, train.EPOCHE_TENUTE + 1, pesi, {"epoch": train.EPOCHE_TENUTE + 1})
    assert _epoche_salvate(tmp_path) == [
        f"epoca_{epoca:03d}" for epoca in range(2, train.EPOCHE_TENUTE + 2)
    ]


def test_una_pulizia_sempre_in_errore_non_ferma_la_corsa(
    tmp_path: Path,
    senza_dati: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """nucleo-01 come il 22/10 (WinError 5 nella pulizia, a ogni ripresa): con la pulizia sempre in
    errore la corsa arriva in fondo, con latest e migliore a ogni epoca."""

    def bloccata(cartella: Path) -> None:
        raise PermissionError(13, "Accesso negato", str(cartella))

    monkeypatch.setattr(train, "rimuovi_cartella", bloccata)
    epoche = train.EPOCHE_TENUTE + 2
    config = _config(tmp_path, "bloccata", epochs=epoche, early_stopping_patience=0)
    esito = train_fold(config, 0, device="cpu", verbose=False)
    destinazione = config.fold_dir(0)
    assert [record.epoch for record in esito.history] == list(range(epoche))
    assert load_model(destinazione / LATEST_NAME)[1]["epoch"] == epoche - 1
    assert load_model(destinazione)[1]["epoch"] == esito.best_epoch
    assert _epoche_salvate(destinazione) == [f"epoca_{epoca:03d}" for epoca in range(epoche)]
    # Una vecchia da togliere all'epoca 5, due all'epoca 6: ognuna si ritenta.
    assert capsys.readouterr().out.count("si ritenta") == 3


@pytest.mark.parametrize("ema", [0.0, 0.9])
def test_una_caduta_fra_migliore_e_latest_si_riprende_come_la_continua(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch, ema: float
) -> None:
    """Il migliore si salva prima di latest: dopo una caduta fra i due la ripresa lo tiene come
    riferimento e arriva ai pesi della corsa continua."""
    continua = _config(tmp_path, "continua", epochs=5, early_stopping_patience=0, ema_decay=ema)
    esito = train_fold(continua, 0, device="cpu", verbose=False)
    perdite = [record.val_loss for record in esito.history]
    caduta = next(epoca for epoca in range(1, 4) if perdite[epoca] < min(perdite[:epoca]))

    interrotta = _config(tmp_path, "interrotta", epochs=5, early_stopping_patience=0, ema_decay=ema)
    _ferma_all_epoca(monkeypatch, caduta)
    with pytest.raises(Interruzione):
        train_fold(interrotta, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    destinazione = interrotta.fold_dir(0)
    assert load_model(destinazione / LATEST_NAME)[1]["epoch"] == caduta - 1
    assert load_model(destinazione)[1]["epoch"] == caduta
    ripresa = train_fold(interrotta, 0, device="cpu", verbose=False, resume=True)
    assert (ripresa.best_epoch, ripresa.best_val_loss) == (esito.best_epoch, esito.best_val_loss)
    for cartella in (Path(), Path(LATEST_NAME)):
        attesi, _ = load_model(continua.fold_dir(0) / cartella)
        ottenuti, _ = load_model(destinazione / cartella)
        assert all(np.array_equal(ottenuti[nome], valori) for nome, valori in attesi.items())


def test_il_migliore_di_un_epoca_persa_non_si_sovrascrive_con_uno_peggiore(
    tmp_path: Path,
    senza_dati: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """nucleo-01: su XPU l'epoca rifatta dopo la caduta non e' identica a quella persa. Se il
    migliore salvato dall'epoca persa ha la perdita piu' bassa, ne' l'epoca rifatta ne' le
    successive lo sovrascrivono e l'arresto conta da lui; prima la ripresa ripartiva dal migliore
    dello stato e lo sovrascriveva."""
    config = _config(tmp_path, "persa", epochs=4, early_stopping_patience=0)
    _ferma_all_epoca(monkeypatch, 1)
    with pytest.raises(Interruzione):
        train_fold(config, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    destinazione = config.fold_dir(0)
    pesi, migliore = load_model(destinazione)
    persa = migliore | {"epoch": 1, "val_loss": migliore["val_loss"] - 100.0}
    save_model(destinazione, pesi, persa)
    esito = train_fold(config, 0, device="cpu", verbose=True, resume=True)
    assert "salvato prima della caduta" in capsys.readouterr().out
    assert (esito.best_epoch, esito.best_val_loss) == (1, persa["val_loss"])
    assert load_model(destinazione)[1] == persa
    stato = load_training_state(destinazione / LATEST_NAME)
    assert stato["epoch"] == 3
    assert (stato["best_epoch"], stato["best_val_loss"]) == (1, persa["val_loss"])


def test_un_migliore_incoerente_con_latest_si_rifiuta_alla_ripresa(
    tmp_path: Path, senza_dati: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un migliore che nessuna caduta lascia, qui due epoche oltre latest, ferma la ripresa."""
    config = _config(tmp_path, "incoerente", epochs=4)
    _ferma_all_epoca(monkeypatch, 1)
    with pytest.raises(Interruzione):
        train_fold(config, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_save_latest_checkpoint", SALVA_LATEST)
    destinazione = config.fold_dir(0)
    pesi, migliore = load_model(destinazione)
    save_model(destinazione, pesi, migliore | {"epoch": 2, "val_loss": migliore["val_loss"] - 1.0})
    with pytest.raises(TrainingError, match="la ripresa non sceglie da sola"):
        train_fold(config, 0, device="cpu", verbose=False, resume=True)


def test_stato_del_migliore_contro_lo_stato_di_latest(tmp_path: Path) -> None:
    cartella, pesi = tmp_path / "migliore", {"w": np.zeros(2, np.float32)}
    stato = train.stato_del_migliore
    # Assente, con la migliore all'epoca di latest: caduta prima di salvarlo dopo latest.
    assert stato(cartella, 4, 4, 0.5, ammessi=("indietro",)) == "indietro"
    save_model(cartella, pesi, {"epoch": 2, "val_loss": 0.5})
    assert stato(cartella, 4, 2, 0.5) == "coerente"
    assert stato(cartella, 4, 4, 0.4, ammessi=("indietro",)) == "indietro"
    # Dell'epoca dopo latest con una perdita minore: caduta dopo averlo salvato prima di latest.
    assert stato(cartella, 1, 1, 0.6, ammessi=("avanti",)) == "avanti"
    incoerenti = [
        (4, 4, 0.4, ()),  # caduta non ammessa da chi chiede
        (1, 1, 0.6, ("indietro",)),
        (4, 2, 0.6, ("avanti", "indietro")),  # un'altra perdita per la stessa epoca
        (4, 3, 0.4, ("avanti", "indietro")),  # un'altra epoca precedente
        (0, 0, 0.6, ("avanti", "indietro")),  # due epoche oltre latest
        (1, 1, 0.4, ("avanti", "indietro")),  # l'epoca dopo, ma con una perdita piu' alta
    ]
    for epoca, epoca_migliore, perdita, ammessi in incoerenti:
        with pytest.raises(TrainingError, match="la ripresa non sceglie da sola"):
            stato(cartella, epoca, epoca_migliore, perdita, ammessi=ammessi)
    with pytest.raises(TrainingError, match="assente"):
        stato(tmp_path / "vuota", 4, 2, 0.5, ammessi=("avanti", "indietro"))

@pytest.mark.parametrize(
    ("epoche", "fermata", "salvato", "lotti_letti", "epoca_parziale"),
    [
        (2, (1, 2), True, 1, 1),
        (2, (1, 2), False, 2, 1),
        (3, (2, 1), False, 3, 1),
        # Nell'epoca 0, senza latest ne' migliore: si riprende dal solo snapshot parziale.
        (2, (0, 1), True, 2 + 3, 0),
    ],
)
def test_una_caduta_a_meta_epoca_riprende_dallo_snapshot_parziale(
    tmp_path: Path,
    senza_dati: None,
    monkeypatch: pytest.MonkeyPatch,
    epoche: int,
    fermata: tuple[int, int],
    salvato: bool,
    lotti_letti: int,
    epoca_parziale: int,
) -> None:
    """nucleo-02: con lo snapshot dell'epoca in corso la ripresa salta i lotti fatti e arriva ai
    pesi e alle perdite della corsa continua; quello di un'epoca gia' chiusa (caduta al primo
    lotto dell'epoca 2, prima del suo snapshot) si ignora e l'epoca riparte da latest. Vale anche
    nell'epoca 0, quando latest non c'e' ancora."""
    monkeypatch.setattr(train, "PASSI_PARZIALE", 1)
    continua = _config(tmp_path, "continua", epochs=epoche, ema_decay=0.9)
    esito = train_fold(continua, 0, device="cpu", verbose=False)
    attesi, _ = load_model(continua.fold_dir(0) / LATEST_NAME)

    interrotta = _config(tmp_path, "interrotta", epochs=epoche, ema_decay=0.9)
    originale = train._salva_parziale

    def salva_e_ferma(cartella, rete, metadati, **stato) -> None:
        if salvato or (stato["epoch"], stato["passi_fatti"]) != fermata:
            originale(cartella, rete, metadati, **stato)
        if (stato["epoch"], stato["passi_fatti"]) == fermata:
            raise Interruzione

    monkeypatch.setattr(train, "_salva_parziale", salva_e_ferma)
    with pytest.raises(Interruzione):
        train_fold(interrotta, 0, device="cpu", verbose=False)
    monkeypatch.setattr(train, "_salva_parziale", originale)
    parziale = load_training_state(interrotta.fold_dir(0) / train.PARZIALE_NAME)
    assert parziale["epoch"] == epoca_parziale
    letti: list[int] = []
    leggi = LettoreSintetico.read_window
    monkeypatch.setattr(
        LettoreSintetico,
        "read_window",
        lambda self, start, length: letti.append(start) or leggi(self, start, length),
    )
    ripresa = train_fold(interrotta, 0, device="cpu", verbose=False, resume=True)

    ripresi, metadati = load_model(interrotta.fold_dir(0) / LATEST_NAME)
    assert metadati["epoch"] == epoche - 1 and set(ripresi) == set(attesi)
    for nome, valori in attesi.items():
        assert np.array_equal(ripresi[nome], valori), nome
    assert [record.train_loss for record in ripresa.history] == [
        record.train_loss for record in esito.history
    ]
    # Si leggono solo i lotti di train che mancano: partono prima dello slot 12, la validazione
    # dal 30. Con tre epoche l'ultima si rifa' intera.
    assert len([inizio for inizio in letti if inizio < 12]) == lotti_letti, letti


def test_il_campionatore_salta_i_lotti_solo_nel_giro_dopo() -> None:
    def campionatore() -> train.WindowBatchSampler:
        return train.WindowBatchSampler(
            n_windows=5, crops_per_window=1, batch_size=1, seed=3, chiavi=True
        )

    continuo, ripreso = campionatore(), campionatore()
    giri = [list(continuo) for _ in range(2)]
    ripreso.salta_lotti(3)
    assert list(ripreso) == giri[0][3:]
    assert list(ripreso) == giri[1]
    with pytest.raises(ValueError, match="negativi"):
        ripreso.salta_lotti(-1)
