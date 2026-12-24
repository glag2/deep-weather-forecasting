"""Test di `scripts/valuta_innesto.py`: variazioni dell'innesto con l'intervallo condiviso e
regola (2) di D45 e D46 sulle due teste a 1 km."""

import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from test_dataset import stats_neutre
from test_ingressi_grezzi import (
    INIZI,
    LettoreIfsFinto,
    canali,
    config_con_correzione,
    dataset_di_valutazione,
    dati_ifs,
    senza_canali,
    variabili_di_stato,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwf.config import Config
from dwf.data.dataset import KEY_FEATURES
from dwf.data.features import GROUP_CORREZIONE_IFS, GROUP_PROVENIENZA_IFS, InputLayout
from dwf.data.inca import QUOTA_RIFERIMENTO_M
from dwf.data.ingressi_ifs import LettoreIngressiIfs
from dwf.osservazioni import Stazione
from dwf.valutazione_quota import intervallo_variazione_relativa
from scripts import valuta_innesto

BLOCCHI = np.arange(10)


def test_variazioni_dell_innesto_con_l_intervallo_jackknife_condiviso(capsys):
    generatore = np.random.default_rng(3)
    finestre, giorni = 40, 5
    forma = (finestre, giorni, len(valuta_innesto.SORGENTI), 1)
    somme = np.zeros((*forma, len(valuta_innesto.QUANTITA)))
    somme[..., 3] = generatore.integers(50, 100, size=forma)
    somme[..., 0] = somme[..., 3] * generatore.uniform(0.5, 2.0, size=forma)
    blocchi = np.arange(finestre) // 4

    righe = valuta_innesto.stampa_ambito("prova", somme, valuta_innesto.SORGENTI, ("t2m",), blocchi)

    uscita = capsys.readouterr().out.splitlines()
    assert len(righe) == len(valuta_innesto.SORGENTI) * (giorni + 1)
    for posizione, sorgente in enumerate(valuta_innesto.SORGENTI[1:], start=1):
        riga = next(r for r in uscita if r.split()[:2] == ["t2m", f"innesto/{sorgente}"])
        basso, alto = intervallo_variazione_relativa(
            somme[:, :, 0, 0][..., [0, 3]], somme[:, :, posizione, 0][..., [0, 3]], blocchi
        )
        for giorno, parte in enumerate(riga.split(" | ")):
            assert parte.endswith(f"[{100 * basso[giorno]:+.1f}, {100 * alto[giorno]:+.1f}]")


def _teste(variazioni: list[float], ampiezze: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Somme `(finestra, giorno, quantita')` delle due teste, una finestra per blocco: il rivale
    sbaglia 2 C su 50 coppie ovunque, il nuovo (1 + variazione) volte tanto, piu' e meno
    l'ampiezza a blocchi alterni (somma nulla: la variazione dei totali e' quella data)."""
    segni = np.where(BLOCCHI % 2 == 0, 1.0, -1.0)[:, None]
    rivale = np.zeros((BLOCCHI.size, len(variazioni), len(valuta_innesto.QUANTITA)))
    rivale[..., 3] = 50.0
    rivale[..., 0] = 100.0
    nuovo = rivale.copy()
    nuovo[..., 0] = 100.0 * (1.0 + np.asarray(variazioni)) + segni * np.asarray(ampiezze)
    return nuovo, rivale


def _voce(variazione: float, basso: float, alto: float) -> dict[str, float]:
    """Un confronto come lo da' `confronto_teste`, con stima e intervallo scelti."""
    return {
        "mae_nuovo": 2.0 * (1.0 + variazione),
        "mae_rivale": 2.0,
        "variazione": variazione,
        "basso": basso,
        "alto": alto,
        "coppie": 100,
    }


def test_l_uno_per_cento_si_giudica_sul_limite_superiore_compreso() -> None:
    tolleranza = valuta_innesto.TOLLERANZA_REGOLA
    giudica = valuta_innesto.giudica_insieme
    # Stima entro l'1% ma limite superiore oltre: non passa.
    oltre = giudica(_voce(0.005, -0.02, 0.03))
    assert not oltre["rispettata"]
    assert oltre["verdetto"] == "limite superiore +3.00% > +1.00%: oltre l'1%"
    entro = giudica(_voce(-0.01, -0.03, tolleranza))
    assert entro["rispettata"]
    assert entro["verdetto"] == "limite superiore +1.00% <= +1.00%: entro l'1%"
    assert not giudica(_voce(-0.01, -0.03, np.nextafter(tolleranza, 1.0)))["rispettata"]
    # Intervallo non stimabile: conta la stima, con lo stesso limite compreso.
    stima = giudica(_voce(tolleranza, np.nan, np.nan))
    assert stima["rispettata"] and not stima["stimabile"]
    assert stima["verdetto"] == "stima +1.00% <= +1.00%: entro l'1%"
    assert not giudica(_voce(0.02, np.nan, np.nan))["rispettata"]
    nessuna = giudica(_voce(np.nan, np.nan, np.nan))
    assert not nessuna["rispettata"] and nessuna["verdetto"].startswith("non valutabile")


def test_un_giorno_peggiora_solo_con_l_intervallo_o_la_stima_sopra_lo_zero() -> None:
    giudica = valuta_innesto.giudica_giorno
    # Un intervallo che tocca lo zero non lo esclude.
    for basso in (-0.001, 0.0):
        voce = giudica(_voce(0.03, basso, 0.06))
        assert voce["rispettata"] and voce["verdetto"] == "non peggiore"
    peggiore = giudica(_voce(0.03, 0.001, 0.06))
    assert not peggiore["rispettata"]
    assert peggiore["verdetto"] == "peggiore: limite inferiore +0.10% sopra lo zero"
    # Intervallo non stimabile: si giudica la stima, peggiore solo se sopra lo zero.
    assert giudica(_voce(0.0, np.nan, np.nan))["rispettata"]
    stima = giudica(_voce(0.001, np.nan, np.nan))
    assert not stima["rispettata"]
    assert stima["verdetto"] == "peggiore: stima +0.10% sopra lo zero"
    assert not giudica(_voce(np.nan, np.nan, np.nan))["rispettata"]


def test_regola_due_passa_e_riporta_i_giorni_4_e_5_senza_giudicarli(capsys) -> None:
    # I giorni 4 e 5 peggiorano molto e con certezza, ma la regola guarda i giorni 1-3.
    nuovo, rivale = _teste([-0.05, -0.05, -0.05, 0.5, 0.5], [1.0, 1.0, 1.0, 0.0, 0.0])
    esito = valuta_innesto.esito_regola_due(nuovo, rivale, BLOCCHI)
    assert esito["passa"] and esito["mancate"] == []
    insieme = esito["insieme"]
    assert insieme["variazione"] == pytest.approx(-0.05)
    assert (insieme["mae_nuovo"], insieme["mae_rivale"]) == (pytest.approx(1.9), 2.0)
    assert insieme["coppie"] == 3 * 50 * BLOCCHI.size
    basso, alto = intervallo_variazione_relativa(
        nuovo[:, :3].sum(axis=1)[:, [0, 3]], rivale[:, :3].sum(axis=1)[:, [0, 3]], BLOCCHI
    )
    assert (insieme["basso"], insieme["alto"]) == (float(basso), float(alto))
    assert insieme["limite"] == insieme["alto"] < 0.0
    assert len(esito["giorni"]) == valuta_innesto.GIORNI_REGOLA
    for giorno, voce in enumerate(esito["giorni"]):
        basso, alto = intervallo_variazione_relativa(
            nuovo[:, giorno, [0, 3]], rivale[:, giorno, [0, 3]], BLOCCHI
        )
        assert (voce["basso"], voce["alto"]) == (float(basso), float(alto))
        assert voce["rispettata"] and voce["limite"] == voce["basso"]
    assert [voce["variazione"] for voce in esito["riportati"]] == [pytest.approx(0.5)] * 2

    valuta_innesto.stampa_regola_due(esito, "grezzi", "innesto", [])
    righe = capsys.readouterr().out.splitlines()
    insieme_riga = next(riga for riga in righe if riga.startswith("giorni 1-3 insieme"))
    assert "stima -5.00%, IC 95% [" in insieme_riga
    assert insieme_riga.endswith(": entro l'1%")
    for numero in (1, 2, 3):
        riga = next(riga for riga in righe if riga.startswith(f"giorno {numero} "))
        assert "stima -5.00%, IC 95% [" in riga and riga.endswith("; non peggiore")
    for numero in (4, 5):
        riga = next(riga for riga in righe if riga.startswith(f"giorno {numero} "))
        assert "stima +50.00%" in riga and riga.endswith("; riportato, non giudicato")
    assert righe[-1] == "ESITO REGOLA (2): PASSA"
    valuta_innesto.stampa_regola_due(esito, "grezzi", "innesto", ["servono gli ingressi IFS"])
    uscita = capsys.readouterr().out
    assert "ESITO" not in uscita and "descrittivo" in uscita


def test_con_gli_intervalli_non_stimabili_si_giudicano_le_stime(capsys) -> None:
    # Un blocco solo: nessun intervallo, ma le stime rispettano la regola e la regola passa.
    un_blocco = np.zeros(BLOCCHI.size, dtype=np.int64)
    nuovo, rivale = _teste([-0.02, 0.0, -0.01], [10.0, 10.0, 10.0])
    esito = valuta_innesto.esito_regola_due(nuovo, rivale, un_blocco)
    assert esito["passa"]
    assert not esito["insieme"]["stimabile"]
    assert esito["insieme"]["limite"] == pytest.approx(-0.01)
    valuta_innesto.stampa_regola_due(esito, "grezzi", "innesto", [])
    righe = capsys.readouterr().out.splitlines()
    for titolo in ("giorni 1-3 insieme", "giorno 1 ", "giorno 2 ", "giorno 3 "):
        riga = next(riga for riga in righe if riga.startswith(titolo))
        assert "IC 95% non stimabile: si usa la stima" in riga
    assert righe[-1] == "ESITO REGOLA (2): PASSA"


@pytest.mark.parametrize(
    ("variazioni", "ampiezze", "blocchi", "mancata"),
    [
        # Stima entro l'1% sui giorni insieme, ma limite superiore oltre: non passa.
        (
            [0.005, 0.005, 0.005],
            [10.0, 10.0, 10.0],
            BLOCCHI,
            "giorni 1-3 insieme, limite superiore +8.",
        ),
        # Meglio sui giorni insieme, ma il giorno 2 peggiore con un intervallo sopra lo zero.
        (
            [-0.05, 0.08, -0.05],
            [1.0, 1.0, 1.0],
            BLOCCHI,
            "giorno 2, peggiore: limite inferiore +7.",
        ),
        # Un blocco solo: il giorno 2 si giudica sulla stima, sopra lo zero.
        (
            [-0.02, 0.003, -0.02],
            [10.0, 10.0, 10.0],
            np.zeros(10, dtype=np.int64),
            "giorno 2, peggiore: stima +0.30% sopra lo zero",
        ),
    ],
)
def test_regola_due_non_passa(
    variazioni: list[float], ampiezze: list[float], blocchi: np.ndarray, mancata: str, capsys
) -> None:
    nuovo, rivale = _teste(variazioni, ampiezze)
    esito = valuta_innesto.esito_regola_due(nuovo, rivale, blocchi)
    assert not esito["passa"]
    assert len(esito["mancate"]) == 1 and esito["mancate"][0].startswith(mancata)
    valuta_innesto.stampa_regola_due(esito, "grezzi", "innesto", [])
    ultima = capsys.readouterr().out.splitlines()[-1]
    assert ultima == f"ESITO REGOLA (2): NON PASSA ({esito['mancate'][0]})"


def test_si_giudica_solo_con_le_impostazioni_della_regola() -> None:
    regola = argparse.Namespace(
        ingressi_ifs=True, split="val", max_windows=None, giorni_per_blocco=5
    )
    assert valuta_innesto.fuori_dalla_regola(regola) == []
    for campo, valore in (
        ("ingressi_ifs", False),
        ("split", "test"),
        ("max_windows", 2),
        ("giorni_per_blocco", 10),
    ):
        diversa = argparse.Namespace(**{**vars(regola), campo: valore})
        assert len(valuta_innesto.fuori_dalla_regola(diversa)) == 1, campo


def test_ogni_testa_riceve_gli_ingressi_ifs_del_suo_modello(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Il nuovo modello con le analisi grezze e la correzione accanto (D46), la versione con INCA
    con quelle corrette dallo scarto medio, come oggi."""
    nuovo_config = config_con_correzione(tmp_path)
    layout = InputLayout.from_config(nuovo_config)
    scarto_medio = dati_ifs(nuovo_config, LettoreIfsFinto(layout), variabili_di_stato(layout))
    vecchia = senza_canali(nuovo_config)
    configs = {"grezzi.yaml": nuovo_config, "versione_inca.yaml": vecchia}

    def carica(modello: Config, fold: int) -> tuple:
        ingressi = InputLayout.from_config(modello)
        return torch.nn.Identity(), stats_neutre(ingressi), ingressi, None

    monkeypatch.setattr(
        valuta_innesto, "Config", SimpleNamespace(load=lambda percorso, **_: configs[percorso.name])
    )
    monkeypatch.setattr(valuta_innesto, "load_checkpoint", carica)
    monkeypatch.setattr(valuta_innesto, "build_reader", lambda _, layout: LettoreIfsFinto(layout))
    monkeypatch.setattr(valuta_innesto, "sample_starts", lambda *_: list(INIZI))
    args = argparse.Namespace(fold=94, split="val", max_windows=None, ingressi_ifs=True)

    nuovo = valuta_innesto.Modello(Path("grezzi.yaml"), args)
    assert nuovo.reader.percorso_correzione is None and nuovo.starts == INIZI
    campione = nuovo.dataset[0][KEY_FEATURES].numpy()
    assert (campione[canali(layout, GROUP_PROVENIENZA_IFS)] == 1.0).all()
    assert campione[canali(layout, GROUP_CORREZIONE_IFS)].all()

    # Con un'altra correzione mensile (il doppio) cambiano solo i suoi canali.
    mensile = nuovo_config.correzione_ifs_mensile_path
    with np.load(mensile) as dati:
        np.savez(mensile.with_name("altra.npz"), **{**dati, "scarto": 2.0 * dati["scarto"]})
    altro = valuta_innesto.Modello(Path("grezzi.yaml"), args, correzione_mensile="altra.npz")
    diverso = altro.dataset[0][KEY_FEATURES].numpy()
    di_correzione = canali(layout, GROUP_CORREZIONE_IFS)
    np.testing.assert_allclose(diverso[di_correzione], 2.0 * campione[di_correzione], rtol=1e-5)
    resto = np.setdiff1d(np.arange(len(campione)), di_correzione)
    np.testing.assert_array_equal(diverso[resto], campione[resto])

    rivale = valuta_innesto.Modello(Path("versione_inca.yaml"), args)
    assert rivale.reader.percorso_correzione == scarto_medio
    ingressi = InputLayout.from_config(vecchia)
    oggi = dataset_di_valutazione(
        vecchia,
        ingressi,
        LettoreIngressiIfs(
            LettoreIfsFinto(ingressi),
            vecchia.ifs_store_path,
            variabili_di_stato(ingressi),
            ingressi=21,
            correzione=scarto_medio,
        ),
    )
    for posizione in range(len(INIZI)):
        assert torch.equal(rivale.dataset[posizione][KEY_FEATURES], oggi[posizione][KEY_FEATURES])


class _RiquadroFinto:
    """Griglia 3 x 3 da 0,25 gradi con 2 x 2 pixel a 1 km a 1000 m; INCA sale di 0,1 C a slot."""

    def __init__(self) -> None:
        self.latitudes = np.array([47.0, 46.75, 46.5])
        self.longitudes = np.array([12.0, 12.25, 12.5])
        self.static = {"z": np.zeros((3, 3))}
        righe = np.array([[0.5, 0.5], [1.0, 1.0]])
        colonne = np.array([[0.5, 1.0], [0.5, 1.0]])
        self.geometria_inca = (righe, colonne, 0.7)
        self.statici_inca = np.full((2, 2, 2), (1000.0 - QUOTA_RIFERIMENTO_M) / 1000.0)

    def valid_time(self, slot: int) -> datetime:
        return datetime(2026, 2, 1) + timedelta(hours=6 * slot)

    def inca(self, start: int, length: int, variabili: tuple[str, ...]) -> dict[str, np.ndarray]:
        valori = 5.0 + 0.1 * np.arange(start, start + length)[:, None, None]
        return {nome: np.broadcast_to(valori, (length, 2, 2)).copy() for nome in variabili}


CONFIG_TESTE = SimpleNamespace(
    features=SimpleNamespace(include_inca=True, inca_bersagli=["t2m", "td2m", "u10", "v10"]),
    windows=SimpleNamespace(input_slots=4, output_slots=12),
    time=SimpleNamespace(slots_per_day=4),
)


class _TestaFinta:
    """Al posto di `Modello`: t2m a 1 km di 11,5 C per `nuovo.yaml`, 12 C per `rivale.yaml`."""

    def __init__(self, percorso: Path, args: argparse.Namespace) -> None:
        self.nome = percorso.stem
        self.config = CONFIG_TESTE
        self.reader = _RiquadroFinto()
        # T0 a sei giorni di distanza: due blocchi da 5 giorni.
        self.starts = [0, 24]
        self.t2m = {"nuovo": 11.5, "rivale": 12.0}[self.nome]

    def esegui(self, posizione: int) -> tuple:
        grossi = {nome: np.full((12, 3, 3), 4.0) for nome in valuta_innesto.VARIABILI_GROSSE}
        return {}, None, grossi

    def uscite_fini(self, campione, uscita, bersagli, n_uscita) -> dict[str, np.ndarray]:
        return {
            nome: np.full((n_uscita, 2, 2), self.t2m if nome == "t2m" else 1.0) for nome in bersagli
        }


def test_le_due_teste_si_giudicano_alle_arpav_con_la_t2m_all_istante(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # Medie orarie 10 C fino allo slot e 12 C nell'ora dopo: all'istante 11 C, nuovo 0,5 C sopra.
    ore = pd.date_range("2026-02-01", "2026-02-12", freq="h")
    tabella = pd.DataFrame(
        {
            "t2m_c": np.select([ore.hour % 6 == 0, ore.hour % 6 == 1], [10.0, 12.0], 11.0),
            "tp_mm": 0.0,
        },
        index=ore,
    )
    stazioni = {
        Stazione("arpav", "1", "ARPAV", 46.875, 12.125, 1000.0): tabella,
        Stazione("bolzano", "2", "Bolzano", 46.75, 12.25, 1000.0): tabella,
    }
    monkeypatch.setattr(valuta_innesto, "Modello", _TestaFinta)
    monkeypatch.setattr(valuta_innesto, "leggi_stazioni", lambda _: stazioni)
    monkeypatch.setattr(valuta_innesto, "fold_dir", lambda *_: tmp_path)
    monkeypatch.setattr(valuta_innesto, "load_metadata", lambda _: {"epoch": 52})
    monkeypatch.setattr(valuta_innesto.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "valuta_innesto.py",
            "--config",
            "nuovo.yaml",
            "--rivale-1km",
            "rivale.yaml",
            "--ingressi-ifs",
            "--stazioni",
            str(tmp_path),
        ],
    )

    valuta_innesto.main()

    uscita = capsys.readouterr().out
    assert "due teste a 1 km: nuovo epoca 52, rivale epoca 52" in uscita
    # 2 finestre x 12 scadenze alla sola stazione ARPAV; con la media oraria sarebbe 1,5 contro 2.
    assert "giorni 1-3 insieme   MAE 0.500 contro 1.000 C su 24 coppie: stima -50.00%" in uscita
    assert "ESITO REGOLA (2): PASSA" in uscita
    with np.load(tmp_path / "valutazione_innesto_val_ifs_contro_rivale.npz") as salvate:
        assert salvate["sorgenti_regola"].tolist() == ["innesto", "rivale"]
        totali = salvate["somme_regola"].sum(axis=(0, 1))
    np.testing.assert_allclose(totali[:, [0, 3]], [[12.0, 24.0], [24.0, 24.0]])
    with (tmp_path / "valutazione_innesto_val_ifs_contro_rivale.csv").open(
        encoding="utf-8"
    ) as file:
        righe = list(csv.DictReader(file))
    assert any(r["ambito"] == "stazioni/arpav" and r["sorgente"] == "rivale" for r in righe)
