"""Innesto a 1 km di WindowGist e lettura/costruzione degli ingressi INCA (senza rete)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from zarr.storage import MemoryStore

from dwf.config import Config
from dwf.data.features import NormStats
from dwf.data.inca import (
    LettoreInca,
    RaccordoInca,
    RaccordoIncaError,
    ancore_inca,
    bersagli_inca,
    chiave_inca,
    geometria_innesto,
    ingresso_inca,
    n_canali_inca,
    salva_raccordo,
    statici_inca,
)
from dwf.models.heads import OutputLayout
from dwf.models.losses import PerditaInnesto
from dwf.models.window_gist.innesto import (
    InnestoSpec,
    UsciteInnesto,
    blocco_innesto,
    uscita_grossa,
)
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec
from dwf.provenienza import impronta_configurazione

RADICE = Path(__file__).resolve().parents[1]


def test_perdita_fine_somma_l_ancora_e_rispetta_la_maschera():
    uscita = torch.zeros(1, 2 * 2 * 3, 2, 2)
    batch = {
        chiave_inca("ancora", "t2m"): torch.full((1, 3, 2, 2), 1.0),
        chiave_inca("bersaglio", "t2m"): torch.full((1, 3, 2, 2), 1.0),
        chiave_inca("maschera", "t2m"): torch.ones(1, 3, 2, 2),
        chiave_inca("ancora", "u10"): torch.zeros(1, 3, 2, 2),
        chiave_inca("bersaglio", "u10"): torch.full((1, 3, 2, 2), 5.0),
        chiave_inca("maschera", "u10"): torch.zeros(1, 3, 2, 2),
    }
    totale, termini = PerditaInnesto(("t2m", "u10"), 3, 2.0)(uscita, batch)
    # Media sull'ancora esatta e log-varianza 0: 0,5 log(2 pi); u10 tutto mascherato vale 0.
    assert float(termini["innesto_t2m"]) == pytest.approx(0.5 * np.log(2 * np.pi), rel=1e-5)
    assert float(termini["innesto_u10"]) == 0.0
    assert float(totale) == pytest.approx(float(termini["innesto_t2m"]), rel=1e-5)


def test_configurazione_dell_innesto_e_impronte_invariate():
    prova = Config.load(RADICE / "configs/h_6h_5g_innesto.yaml", project_root=RADICE)
    finale = Config.load(RADICE / "configs/h_6h_5g_finale.yaml", project_root=RADICE)
    assert impronta_configurazione(finale).startswith("750c26951e69")
    assert "tp6" not in prova.features.inca_variabili
    dati = prova.model_dump()
    dati["features"]["inca_bersagli"] = ["tp6"]
    with pytest.raises(ValueError, match="inca_bersagli"):
        Config.model_validate(dati)
    dati = prova.model_dump()
    dati["training"]["crop_size"] = 64
    with pytest.raises(ValueError, match="crop_size"):
        Config.model_validate(dati)


class _Bersaglio:
    def __init__(self, name: str, head: str) -> None:
        self.name, self.head = name, head


def _reti(seme: int = 0) -> tuple[WindowGistNet, WindowGistNet, int]:
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4)
    # Riquadro di 10 x 13 pixel fra le righe 9-11 e le colonne 12-15 di una griglia 24 x 32.
    righe, colonne = np.meshgrid(
        np.linspace(9.0, 11.0, 10), np.linspace(12.0, 15.0, 13), indexing="ij"
    )
    innesto = InnestoSpec(in_channels=5, out_channels=2 * 2, channels=8, patch=2, heads=2, window=4)
    torch.manual_seed(seme)
    base = WindowGistNet(spec, layout)
    torch.manual_seed(seme)
    con_innesto = WindowGistNet(
        spec, layout, innesto=innesto, geometria_innesto=(righe, colonne, 0.7)
    )
    return base, con_innesto, 5


def test_innesto_da_zero_lascia_identica_la_griglia_grossa():
    base, con_innesto, canali = _reti()
    mancanti = con_innesto.load_state_dict(base.state_dict(), strict=False)
    assert not mancanti.unexpected_keys
    assert all(chiave.startswith("innesto.") for chiave in mancanti.missing_keys)
    with torch.no_grad():
        for parametro in con_innesto.innesto.parameters():
            if parametro.ndim > 1:
                parametro.add_(0.1 * torch.randn_like(parametro))
        for scambio in con_innesto.innesto.al_grosso:
            scambio.output.weight.zero_()
            scambio.output.bias.zero_()
    caratteristiche = torch.randn(1, 3, 24, 32)
    inca = torch.randn(1, canali, 10, 13)
    with torch.no_grad():
        attesa = base(caratteristiche)
        uscita = con_innesto(caratteristiche, inca=inca)
    assert isinstance(uscita, UsciteInnesto)
    torch.testing.assert_close(uscita.grossa, attesa, rtol=0, atol=0)
    assert uscita.fine.shape == (1, 4, 10, 13)


def test_innesto_riceve_gradiente_e_chiede_il_suo_ingresso():
    _, con_innesto, canali = _reti()
    with pytest.raises(ValueError, match="INCA"):
        con_innesto(torch.randn(1, 3, 24, 32))
    torch.nn.init.normal_(con_innesto.innesto.testa.weight, std=0.1)
    uscita = con_innesto(torch.randn(1, 3, 24, 32), inca=torch.randn(1, canali, 10, 13))
    (uscita.grossa.sum() + uscita.fine.square().sum()).backward()
    assert con_innesto.innesto.embed.weight.grad.abs().sum() > 0
    assert con_innesto.innesto.al_grosso[0].output.weight.grad.abs().sum() > 0
    assert uscita_grossa(uscita) is uscita.grossa


def test_blocchi_della_testa_fine_seguono_variabili_e_componenti():
    uscita = torch.arange(2 * 2 * 3, dtype=torch.float32).view(1, 12, 1, 1)
    blocco = blocco_innesto(uscita, ("t2m", "u10"), 3, "u10", "log_var")
    assert blocco.flatten().tolist() == [9.0, 10.0, 11.0]


def _stats() -> NormStats:
    nomi = ("t2m", "d2m", "u10", "v10", "tp")
    return NormStats(
        mean={nome: 0.0 for nome in nomi} | {"t2m": 5.0},
        std={nome: 1.0 for nome in nomi} | {"t2m": 10.0},
        transform={nome: "identity" for nome in nomi},
        scale={nome: 1.0 for nome in nomi},
        computed_on_split="train",
    )


def test_ingresso_bersagli_e_ancore_inca():
    valori = {
        "t2m": np.full((3, 2, 2), 15.0, np.float32),
        "gl": np.full((3, 2, 2), 680.5, np.float32),
    }
    valori["t2m"][1, 0, 0] = np.nan
    statici = np.zeros((2, 2, 2), np.float32)
    ingresso = ingresso_inca(valori, ("t2m", "gl"), _stats(), statici)
    assert ingresso.shape == (n_canali_inca(("t2m", "gl"), 3), 2, 2)
    assert ingresso[1, 0, 0] == 0.0 and ingresso[6 + 1, 0, 0] == 0.0
    assert ingresso[0, 0, 0] == pytest.approx(1.0) and ingresso[3, 0, 0] == pytest.approx(0.5)
    bersaglio, maschera = bersagli_inca(valori, ("t2m",), _stats())["t2m"]
    assert maschera[1, 0, 0] == 0.0 and bersaglio[1, 0, 0] == 0.0 and bersaglio[0, 1, 1] == 1.0
    ancora = ancore_inca(valori, ("t2m",), _stats(), [2, 1, 2])["t2m"]
    assert ancora.shape == (3, 2, 2) and ancora[1, 0, 0] == 0.0 and ancora[0, 0, 0] == 1.0


def test_statici_e_geometria_sulla_griglia_del_modello():
    geometria = geometria_innesto(
        np.array([[46.5]]), np.array([[12.5]]), north=75.0, west=-40.0, grid=0.25
    )
    assert geometria.righe[0, 0] == pytest.approx(114.0) and geometria.colonne[
        0, 0
    ] == pytest.approx(210.0)
    geopotenziale = np.zeros((120, 220), np.float32)
    geopotenziale[114, 210] = 1500.0 * 9.80665
    statici = statici_inca(np.array([[951.0]], np.float32), geometria, geopotenziale)
    np.testing.assert_allclose(statici[:, 0, 0], [-0.049, -0.549], atol=1e-5)


def _store(valori: np.ndarray, *, quota: bool = True) -> MemoryStore:
    store = MemoryStore()
    slot = np.arange(valori.shape[0])
    tempi = np.datetime64("2002-01-01T00:00", "ns") + slot * np.timedelta64(6, "h")
    dati = {"t2m": (("slot", "y", "x"), valori)}
    if quota:
        dati["quota"] = (("y", "x"), np.full(valori.shape[1:], 900.0, np.float32))
    xr.Dataset(
        dati,
        coords={
            "slot": slot,
            "valid_time": ("slot", tempi),
            "y": [1000, 2000],
            "x": [5000, 6000, 7000],
            "lat": (("y", "x"), np.full(valori.shape[1:], 46.5, np.float32)),
            "lon": (("y", "x"), np.full(valori.shape[1:], 12.5, np.float32)),
        },
    ).to_zarr(store, consolidated=True, zarr_format=2)
    return store


def test_lettore_riempie_con_la_v2_raccordata_dove_manca_la_v1(tmp_path):
    v1 = np.full((8, 2, 3), 1.0, np.float32)
    v1[5:] = np.nan
    store_v1 = _store(v1)
    store_v2 = _store(np.full((8, 2, 3), 10.0, np.float32), quota=False)
    scarti = np.zeros((4, 2, 3), np.float32)
    scarti[1] = -2.0
    raccordo = RaccordoInca(
        metodi={
            "t2m": "scarto",
            "td2m": "nessuno",
            "u10": "nessuno",
            "v10": "nessuno",
            "tp6": "nessuno",
            "gl": "nessuno",
        },
        parametri={"t2m": scarti},
        y=np.array([1000, 2000]),
        x=np.array([5000, 6000, 7000]),
    )
    salva_raccordo(raccordo, tmp_path / "raccordo.npz")
    lettore = LettoreInca(store_v1, store_v2=store_v2, raccordo=tmp_path / "raccordo.npz")
    finestra = lettore.finestra(3, 7, ("t2m",))["t2m"][:, 0, 0]
    # Slot 3-4 dalla v1, 5-7 dalla v2 (slot 5 = 06 UTC: scarto -2), 8-9 oltre gli store.
    np.testing.assert_allclose(finestra[:5], [1.0, 1.0, 8.0, 10.0, 10.0])
    assert np.isnan(finestra[5:]).all()
    assert lettore.quota.shape == (2, 3)


def test_lettore_senza_quota_si_rifiuta():
    store = _store(np.zeros((4, 2, 3), np.float32), quota=False)
    with pytest.raises(RaccordoIncaError, match="orografia"):
        LettoreInca(store)
