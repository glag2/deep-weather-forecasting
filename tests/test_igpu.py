"""Strumenti di scripts/igpu, provati su CPU: riprese fini e lettura anticipata non cambiano i
risultati."""

from __future__ import annotations

import copy
import importlib
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from test_training_metrics import precipitation_case

import dwf.train as addestramento
from dwf.config import LossWeights
from dwf.models.losses import CompositeLoss
from dwf.models.window_gist.innesto import UsciteInnesto
from dwf.optim import MediaEsponenziale

IGPU = Path(__file__).resolve().parents[1] / "scripts" / "igpu"
ORIGINALE = addestramento.run_epoch
CPU = torch.device("cpu")


@pytest.fixture
def strumenti(monkeypatch, tmp_path):
    """I due moduli attivati come nell'involucro; alla fine dwf.train torna com'era."""
    monkeypatch.syspath_prepend(str(IGPU))
    anticipo = importlib.import_module("anticipo_xpu")
    riprese = importlib.import_module("riprese_fini_xpu")
    for nome in (
        "run_epoch",
        "precipitation_validation_totals",
        "readable_validation_metrics",
        "_errore_t2m_fine",
    ):
        monkeypatch.setattr(addestramento, nome, getattr(addestramento, nome))
    monkeypatch.setattr(riprese, "CARTELLA", tmp_path)
    monkeypatch.setattr(anticipo, "DISPOSITIVI", {"cpu"})
    riprese.attiva()
    anticipo.attiva()
    return riprese, anticipo


class Scala(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.peso = torch.nn.Parameter(torch.ones(1))
        self.chiamate = 0

    def forward(self, x):
        self.chiamate += 1
        return x * self.peso


class ConInnesto(Scala):
    def forward(self, x):
        self.chiamate += 1
        return UsciteInnesto(grossa=x * self.peso, fine=x[:, :1] * self.peso * 2)


class InnestoFinto:
    variabili = ("t2m", "u10")
    output_slots = 1

    def __call__(self, fine, batch):
        return fine.abs().mean(), {"innesto_t2m": fine.mean(), "innesto_u10": fine.abs().sum()}


class Loader:
    """Lotti in memoria con un campionatore che salta, come il DataLoader vero; puo' cadere."""

    def __init__(self, lotti, cade_a=None):
        self.lotti, self.cade_a, self.salto = lotti, cade_a, 0
        self.batch_sampler = self

    def salta_lotti(self, quanti):
        self.salto = quanti

    def __len__(self):
        return len(self.lotti)

    def __iter__(self):
        inizio, self.salto = self.salto, 0
        for indice in range(inizio, len(self.lotti)):
            if indice == self.cade_a:
                raise RuntimeError("UR_RESULT_ERROR_DEVICE_LOST simulato")
            yield self.lotti[indice]


def fasi(epoca, fase):
    """Come la chiusura di train_fold, da cui si leggono epoca e fase."""

    def segna(fatti):
        return (epoca, fase, fatti)

    return segna


@pytest.fixture
def prova():
    lotti = []
    for indice in range(7):
        layout, statistiche, previsione, bersagli = precipitation_case(1 + indice % 4, 1.0 + indice)
        lotti.append(dict(features=previsione + 0.01 * indice, **bersagli))
    return layout, statistiche, lotti, CompositeLoss(layout, LossWeights())


def valida(rete, prova, avanzamento=None, cade_a=None, **altro):
    layout, statistiche, lotti, criterio = prova
    funzione = ORIGINALE if avanzamento is None else addestramento.run_epoch
    return funzione(
        rete,
        Loader(lotti, cade_a),
        criterio,
        None,
        None,
        layout,
        readable_stats=statistiche,
        device=CPU,
        avanzamento=avanzamento,
        **altro,
    )


def identici(ottenuto, atteso):
    return ottenuto[0] == atteso[0] and list(ottenuto[1].items()) == list(atteso[1].items())


def uguali(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(uguali(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(uguali(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_validazione_identica_dopo_una_caduta(strumenti, prova):
    rete = Scala()
    with torch.no_grad():
        rete.peso.fill_(0.7)
    atteso = valida(rete, prova)
    with pytest.raises(RuntimeError, match="simulato"):
        valida(rete, prova, fasi(0, 1), cade_a=4)
    rete.chiamate = 0
    assert identici(valida(rete, prova, fasi(0, 1)), atteso)
    assert rete.chiamate == 3  # i primi quattro lotti non si rifanno
    assert not rete.training


def test_contributi_di_altri_pesi_non_si_usano(strumenti, prova):
    rete = Scala()
    valida(rete, prova, fasi(0, 1))
    with torch.no_grad():
        rete.peso.fill_(0.5)
    atteso = valida(rete, prova)
    rete.chiamate = 0
    assert identici(valida(rete, prova, fasi(0, 1)), atteso)
    assert rete.chiamate == 7


def test_validazione_con_innesto_identica_dopo_una_caduta(strumenti, prova, monkeypatch):
    riprese, _ = strumenti

    def errore_fine(fine, batch, innesto, statistiche):
        return float(fine.abs().sum(dtype=torch.float64)), int(fine.numel())

    monkeypatch.setitem(riprese._ORIGINALI, "_errore_t2m_fine", errore_fine)
    rete = ConInnesto()
    atteso = valida(rete, prova, innesto=InnestoFinto())
    assert "innesto_t2m_mae" in atteso[1] and "innesto_u10" in atteso[1]
    with pytest.raises(RuntimeError, match="simulato"):
        valida(rete, prova, fasi(1, 1), cade_a=5, innesto=InnestoFinto())
    rete.chiamate = 0
    assert identici(valida(rete, prova, fasi(1, 1), innesto=InnestoFinto()), atteso)
    assert rete.chiamate == 2


def stato_nuovo():
    torch.manual_seed(3)
    rete = Scala()
    ottimizzatore = torch.optim.AdamW(rete.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(ottimizzatore, step_size=2, gamma=0.5)
    return rete, ottimizzatore, scheduler, MediaEsponenziale(rete, 0.9)


def addestra(funzione, stato, prova, lotti=None, **altro):
    layout, _, tutti, criterio = prova
    rete, ottimizzatore, scheduler, media = stato
    return funzione(
        rete,
        Loader(tutti if lotti is None else lotti),
        criterio,
        ottimizzatore,
        1.0,
        layout,
        scheduler,
        media=media,
        rumore_ingresso=0.1,
        device=CPU,
        **altro,
    )


def fotografia(stato):
    rete, ottimizzatore, scheduler, media = stato
    return copy.deepcopy(
        (
            rete.state_dict(),
            ottimizzatore.state_dict(),
            scheduler.state_dict(),
            media.ombra,
            media.passi,
            torch.get_rng_state(),
        )
    )


def test_addestramento_anticipato_identico(strumenti, prova):
    atteso = stato_nuovo()
    riferimento = addestra(ORIGINALE, atteso, prova)
    fine = fotografia(atteso)
    ottenuto = stato_nuovo()
    assert uguali(
        addestra(addestramento.run_epoch, ottenuto, prova, avanzamento=fasi(2, 0)), riferimento
    )
    assert uguali(fotografia(ottenuto), fine)


def test_fine_addestramento_ripristinata_senza_rifare_i_passi(strumenti, prova, monkeypatch):
    monkeypatch.setattr(addestramento, "PASSI_PARZIALE", 2)
    istantanee = []
    stato = stato_nuovo()

    def salva(passi, perdite, nomi):
        istantanee.append((passi, copy.deepcopy(perdite), list(nomi), fotografia(stato)))

    riferimento = addestra(ORIGINALE, stato, prova, parziale=salva)
    fine = fotografia(stato)
    passi, perdite, nomi, ultima = istantanee[-1]
    assert passi == 6

    def riprende(ritocco=0.0):
        rete, ottimizzatore, scheduler, media = ripreso = stato_nuovo()
        pesi, stato_ott, stato_sch, ombra, passi_media, generatore = copy.deepcopy(ultima)
        rete.load_state_dict(pesi)
        ottimizzatore.load_state_dict(stato_ott)
        scheduler.load_state_dict(stato_sch)
        media.ombra, media.passi = ombra, passi_media
        torch.set_rng_state(generatore)
        with torch.no_grad():
            rete.peso.add_(ritocco)
        risultato = addestra(
            addestramento.run_epoch,
            ripreso,
            prova,
            lotti=prova[2][passi:],
            avanzamento=fasi(0, 0),
            ripresa=(passi, copy.deepcopy(perdite), nomi),
            parziale=lambda *_: None,
        )
        return rete, risultato, fotografia(ripreso)

    rete, risultato, _ = riprende()
    assert rete.chiamate == 1 and uguali(risultato, riferimento)
    rete, risultato, ritrovata = riprende()
    assert rete.chiamate == 0 and rete.training
    assert uguali(risultato, riferimento) and uguali(ritrovata, fine)
    rete, _, _ = riprende(ritocco=1e-6)  # un'altra traiettoria: i passi si rifanno
    assert rete.chiamate == 1


def test_anticipa_ordine_errori_e_chiusura(strumenti):
    _, anticipo = strumenti
    letti = []

    def sorgente(quanti, errore_a=None):
        for indice in range(quanti):
            if indice == errore_a:
                raise RuntimeError("lettura fallita")
            letti.append(indice)
            yield indice

    ottenuti = []
    for valore in anticipo.anticipa(sorgente(5), "prova"):
        time.sleep(0.02)
        assert len(letti) <= valore + 2  # quello in uso e il successivo
        ottenuti.append(valore)
    assert ottenuti == list(range(5))
    with pytest.raises(RuntimeError, match="lettura fallita"):
        list(anticipo.anticipa(sorgente(5, errore_a=2), "prova"))
    generatore = anticipo.anticipa(sorgente(100), "prova")
    next(generatore)
    generatore.close()
    for thread in threading.enumerate():
        if thread.name == "anticipo_prova":
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_opzioni_file_poi_ambiente_poi_predefinita(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(IGPU))
    opzioni = importlib.import_module("opzioni_xpu")
    diagnosi = importlib.import_module("diagnosi_xpu")
    monkeypatch.setattr(opzioni, "CARTELLA", tmp_path / "assente")
    for nome in opzioni.PREDEFINITE:
        monkeypatch.delenv(nome.upper(), raising=False)
    monkeypatch.setenv("UR_L0_SERIALIZE", "0")
    assert opzioni.opzione("passi_parziale_xpu") == "64"
    assert diagnosi.imposta_ambiente() == {"serializza"}
    assert diagnosi.os.environ["UR_L0_SERIALIZE"] == "2"
    monkeypatch.setenv("DIAGNOSI_XPU", "nessuna")
    assert diagnosi.voci() == set()
    monkeypatch.setattr(opzioni, "CARTELLA", tmp_path)
    (tmp_path / "diagnosi_xpu.txt").write_text("serializza1\nlog\n", encoding="utf-8")
    assert diagnosi.voci() == {"serializza1", "log"}


@pytest.mark.skipif(sys.platform != "win32", reason="script PowerShell")
def test_script_powershell_senza_errori_di_sintassi():
    comando = (
        "$tutti = @(); Get-ChildItem -LiteralPath $env:CARTELLA_IGPU -Filter *.ps1 |"
        " ForEach-Object {"
        " $errori = $null; $null = [Management.Automation.Language.Parser]::ParseFile("
        "$_.FullName, [ref]$null, [ref]$errori); $tutti += $errori }; $tutti.Count"
    )
    uscita = subprocess.run(
        ["powershell", "-NoProfile", "-Command", comando],
        env={**os.environ, "CARTELLA_IGPU": str(IGPU)},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert uscita.stdout.strip() == "0"


@pytest.mark.parametrize("file", sorted(IGPU.glob("*.ps1")), ids=lambda file: file.name)
def test_i_cicli_non_sovrascrivono_i_parametri(file):
    """In PowerShell $cartella e $Cartella sono la stessa variabile."""
    testo = file.read_text(encoding="ascii")
    inizio = testo.index("param(")
    parametri = (
        {
            nome.lower()
            for nome in re.findall(
                r"\](?:\[[^\]]*\])*\$(\w+)", testo[inizio : testo.index("$repo =", inizio)]
            )
        }
        if "$repo =" in testo
        else {"bersaglio", "uscita"}
    )
    assert parametri
    assert not parametri & {nome.lower() for nome in re.findall(r"foreach \(\$(\w+) in", testo)}
    assert not parametri & {nome.lower() for nome in re.findall(r"(?m)^\s*\$(\w+)\s*=", testo)}
