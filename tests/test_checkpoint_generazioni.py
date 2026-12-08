"""Generazioni dei checkpoint (R11): pesi, metadati e stato si pubblicano insieme e chi legge
trova sempre tutti i file vecchi o tutti i nuovi, anche se la scrittura si ferma dopo qualunque
passo; le cartelle scritte prima delle generazioni si leggono come prima."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import dwf.persistence as persistence
from dwf.checkpoint import (
    STATE_ARRAYS_NAME,
    STATE_METADATA_NAME,
    CheckpointError,
    contenuti_dello_stato,
    load_training_state,
)
from dwf.data import features
from dwf.persistence import (
    GENERAZIONE_NAME,
    METADATA_NAME,
    NUOVA_GENERAZIONE,
    WEIGHTS_NAME,
    PersistenceError,
    load_model,
    metadati_in_byte,
    pesi_in_byte,
    salva_generazione,
)


class Interruzione(Exception):
    """Il processo che si ferma a meta' del salvataggio."""


def _generazione(epoca: int) -> dict[str, bytes]:
    """Pesi, metadati e stato di un'epoca, come `latest` di train.py."""
    torch.manual_seed(epoca)
    rete = torch.nn.Linear(3, 2)
    ottimizzatore = torch.optim.AdamW(rete.parameters(), lr=0.01)
    rete(torch.ones(1, 3)).sum().backward()
    ottimizzatore.step()
    pesi = {nome: valore.detach().numpy().copy() for nome, valore in rete.state_dict().items()}
    return {
        WEIGHTS_NAME: pesi_in_byte(pesi),
        METADATA_NAME: metadati_in_byte({"epoch": epoca}),
        **contenuti_dello_stato(
            epoch=epoca,
            best_epoch=epoca,
            best_val_loss=1.0 / (epoca + 1),
            history=[],
            completed=False,
            optimizer=ottimizzatore,
            scheduler=None,
            media=None,
        ),
    }


def _scrivi_alla_vecchia(cartella: Path, contenuti: dict[str, bytes]) -> None:
    """Come il codice di prima: i file al loro posto, nessun manifesto."""
    cartella.mkdir(parents=True, exist_ok=True)
    for nome, contenuto in contenuti.items():
        (cartella / nome).write_bytes(contenuto)


def _e_la_generazione(cartella: Path, epoca: int, contenuti: dict[str, bytes]) -> bool:
    """Pesi, metadati e stato letti sono tutti quelli di `contenuti`?"""
    pesi, metadati = load_model(cartella)
    stato = load_training_state(cartella)
    with np.load(io.BytesIO(contenuti[WEIGHTS_NAME])) as archivio:
        attesi = {nome: np.asarray(archivio[nome]) for nome in archivio.files}
    stessi_pesi = set(pesi) == set(attesi) and all(
        np.array_equal(pesi[nome], valori) for nome, valori in attesi.items()
    )
    return stessi_pesi and metadati["epoch"] == stato["epoch"] == epoca


@pytest.mark.parametrize("formato_di_prima", [True, False])
def test_interrotta_dopo_qualunque_passo_resta_tutta_vecchia_o_tutta_nuova(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formato_di_prima: bool
) -> None:
    """Ogni scrittura, rinomina e pulizia fallisce a turno: la lettura da' sempre una generazione
    intera, e il salvataggio dopo completa o scarta quella interrotta e pubblica la sua."""
    vecchia, nuova, dopo = _generazione(1), _generazione(2), _generazione(3)
    passi = ("_scrivi", "_rinomina", "rimuovi_cartella")
    originali = {nome: getattr(persistence, nome) for nome in passi}
    esiti = []
    passo = 0
    while True:
        passo += 1
        cartella = tmp_path / f"passo_{passo:02d}"
        if formato_di_prima:
            _scrivi_alla_vecchia(cartella, vecchia)
        else:
            salva_generazione(cartella, vecchia)
        fatti = 0

        def interrompi(funzione, passo=passo):
            def al_passo(*argomenti):
                nonlocal fatti
                fatti += 1
                if fatti == passo:
                    raise Interruzione
                return funzione(*argomenti)

            return al_passo

        for nome, funzione in originali.items():
            monkeypatch.setattr(persistence, nome, interrompi(funzione))
        try:
            salva_generazione(cartella, nuova)
            completata = True
        except Interruzione:
            completata = False
        monkeypatch.undo()
        if _e_la_generazione(cartella, 2, nuova):
            esiti.append("nuova")
        else:
            assert _e_la_generazione(cartella, 1, vecchia), passo
            esiti.append("vecchia")
        salva_generazione(cartella, dopo)
        assert _e_la_generazione(cartella, 3, dopo), passo
        assert not (cartella / NUOVA_GENERAZIONE).exists()
        if completata:
            break
    # 4 file e il manifesto scritti, 6 rinomine, la pulizia: 12 punti d'interruzione.
    assert passo == 13
    assert esiti == ["vecchia"] * 6 + ["nuova"] * 7


def test_un_manifesto_con_identificativo_e_impronte_di_tutti_i_file(tmp_path: Path) -> None:
    identificativo = salva_generazione(tmp_path, _generazione(1))
    manifesto = json.loads((tmp_path / GENERAZIONE_NAME).read_text(encoding="utf-8"))
    assert manifesto["id"] == identificativo
    assert set(manifesto["file"]) == {
        WEIGHTS_NAME,
        METADATA_NAME,
        STATE_ARRAYS_NAME,
        STATE_METADATA_NAME,
    }
    for nome, voce in manifesto["file"].items():
        contenuto = (tmp_path / nome).read_bytes()
        assert voce == {"byte": len(contenuto), "sha256": hashlib.sha256(contenuto).hexdigest()}
    assert not (tmp_path / NUOVA_GENERAZIONE).exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_un_file_cambiato_o_troncato_dopo_la_pubblicazione_si_rifiuta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rovinati davvero: si rifiutano dopo le riletture di `PAUSE_DI_RILETTURA`."""
    pause: list[float] = []
    monkeypatch.setattr(persistence.time, "sleep", pause.append)
    salva_generazione(tmp_path, _generazione(1))
    pesi = bytearray((tmp_path / WEIGHTS_NAME).read_bytes())
    pesi[100] ^= 0xFF
    (tmp_path / WEIGHTS_NAME).write_bytes(bytes(pesi))
    with pytest.raises(PersistenceError, match="SHA-256"):
        load_model(tmp_path)
    stato = (tmp_path / STATE_METADATA_NAME).read_bytes()
    (tmp_path / STATE_METADATA_NAME).write_bytes(stato[: len(stato) // 2])
    with pytest.raises(CheckpointError, match="non valido"):
        load_training_state(tmp_path)
    (tmp_path / GENERAZIONE_NAME).write_text('{"id": "troncato', encoding="utf-8")
    with pytest.raises(PersistenceError, match="Manifesto illeggibile"):
        load_model(tmp_path)
    assert pause == list(persistence.PAUSE_DI_RILETTURA) * 3


def test_una_preparazione_senza_manifesto_non_conta(tmp_path: Path) -> None:
    """Scrittura fermata prima del manifesto, con file e manifesto troncati: si legge la
    generazione di prima, e il salvataggio dopo riusa la cartella e la toglie."""
    vecchia, dopo = _generazione(1), _generazione(2)
    salva_generazione(tmp_path, vecchia)
    preparazione = tmp_path / NUOVA_GENERAZIONE
    preparazione.mkdir()
    (preparazione / WEIGHTS_NAME).write_bytes(b"troncato")
    (preparazione / f"{GENERAZIONE_NAME}.tmp").write_text('{"id": "a', encoding="utf-8")
    assert _e_la_generazione(tmp_path, 1, vecchia)
    salva_generazione(tmp_path, dopo)
    assert _e_la_generazione(tmp_path, 2, dopo)
    assert not preparazione.exists()


def test_una_rinomina_bloccata_per_qualche_istante_si_ripete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OneDrive e le scansioni tengono i file appena scritti (WinError 5): si riprova."""
    bloccate = []

    def bloccata(sorgente: Path, destinazione: Path) -> None:
        if len(bloccate) < 3:
            bloccate.append(destinazione)
            raise PermissionError(13, "Accesso negato", str(destinazione))
        os.replace(sorgente, destinazione)

    monkeypatch.setattr(features.time, "sleep", lambda secondi: None)
    monkeypatch.setattr(persistence, "_rinomina", features.ritenta_se_bloccato(bloccata))
    contenuti = _generazione(1)
    salva_generazione(tmp_path, contenuti)
    assert len(bloccate) == 3
    assert _e_la_generazione(tmp_path, 1, contenuti)


def test_le_cartelle_di_prima_si_leggono_come_prima(tmp_path: Path) -> None:
    """Senza manifesto si leggono i file com'erano: pesi identici byte per byte a `np.load`."""
    contenuti = _generazione(4)
    _scrivi_alla_vecchia(tmp_path, contenuti)
    pesi, metadati = load_model(tmp_path)
    with np.load(tmp_path / WEIGHTS_NAME, allow_pickle=False) as archivio:
        assert set(pesi) == set(archivio.files)
        for nome in archivio.files:
            assert pesi[nome].dtype == archivio[nome].dtype
            assert pesi[nome].shape == archivio[nome].shape
            assert pesi[nome].tobytes() == archivio[nome].tobytes()
    assert metadati == {"epoch": 4}
    assert load_training_state(tmp_path)["epoch"] == 4
    assert not (tmp_path / GENERAZIONE_NAME).exists()


def test_i_salvataggi_di_un_solo_file_coprono_solo_quel_file(tmp_path: Path) -> None:
    """`save_weights` dopo `save_model`: il manifesto nuovo copre i pesi, i metadati restano
    quelli di prima e si leggono com'erano."""
    persistence.save_model(tmp_path, {"w": np.zeros(2, np.float32)}, {"epoch": 1})
    persistence.save_weights(tmp_path, {"w": np.ones(2, np.float32)})
    pesi, metadati = load_model(tmp_path)
    assert pesi["w"].tolist() == [1.0, 1.0] and metadati == {"epoch": 1}
    manifesto = json.loads((tmp_path / GENERAZIONE_NAME).read_text(encoding="utf-8"))
    assert set(manifesto["file"]) == {WEIGHTS_NAME}


@pytest.mark.parametrize("dopo", ["_manifesto", "_impronta"])
def test_un_salvataggio_mentre_si_legge_non_da_errori_ne_generazioni_mescolate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dopo: str
) -> None:
    """Letture concorrenti: la generazione nuova si pubblica appena chi legge ha preso il
    manifesto (`_manifesto`) o il primo file (`_impronta`). Prima nel primo caso si aveva un
    errore di SHA-256, nel secondo i pesi di un salvataggio coi metadati dell'altro (e cosi' per i
    due file dello stato); ora si rilegge e tutto viene dalla generazione nuova."""
    vecchia, nuova = _generazione(1), _generazione(2)
    salva_generazione(tmp_path / "riferimento", nuova)
    atteso = load_training_state(tmp_path / "riferimento")["runtime"]["optimizer"]["state"]
    with np.load(io.BytesIO(nuova[WEIGHTS_NAME])) as archivio:
        pesi_attesi = {nome: np.asarray(archivio[nome]) for nome in archivio.files}
    pause: list[float] = []
    monkeypatch.setattr(persistence.time, "sleep", pause.append)
    originale = getattr(persistence, dopo)
    # La cartella in lettura, finche' il salvataggio concorrente non c'e' stato.
    in_lettura: list[Path] = []

    def poi_salva(argomento):
        risultato = originale(argomento)
        if in_lettura and (dopo == "_impronta" or argomento == in_lettura[0] / GENERAZIONE_NAME):
            salva_generazione(in_lettura.pop(), nuova)
        return risultato

    monkeypatch.setattr(persistence, dopo, poi_salva)
    for caricatore in (load_model, load_training_state):
        cartella = tmp_path / caricatore.__name__
        salva_generazione(cartella, vecchia)
        in_lettura.append(cartella)
        letto = caricatore(cartella)
        assert not in_lettura
        if caricatore is load_model:
            pesi, metadati = letto
            assert metadati == {"epoch": 2} and set(pesi) == set(pesi_attesi)
            assert all(np.array_equal(pesi[nome], valori) for nome, valori in pesi_attesi.items())
        else:
            stato = letto["runtime"]["optimizer"]["state"]
            assert letto["epoch"] == 2 and set(stato) == set(atteso)
            assert all(
                torch.equal(stato[indice][nome], valore)
                for indice, voci in atteso.items()
                for nome, valore in voci.items()
            )
    # Una rilettura per caricatore, dopo la prima pausa.
    assert pause == [persistence.PAUSE_DI_RILETTURA[0]] * 2
