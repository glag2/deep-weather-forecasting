"""INCA a 1 km dentro gli stessi blocchi di WindowGist (`inca_integrata`)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dwf.config import Config
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.inca_integrata import IncaIntegrata, rope_punti
from dwf.models.window_gist.innesto import InnestoSpec, UsciteInnesto
from dwf.models.window_gist.layers import build_rope2d
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec
from dwf.provenienza import impronta_configurazione

RADICE = Path(__file__).resolve().parents[1]


class _Bersaglio:
    def __init__(self, name: str, head: str) -> None:
        self.name, self.head = name, head


def _reti(seme: int = 0) -> tuple[WindowGistNet, WindowGistNet]:
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4)
    # Riquadro di 10 x 13 pixel fra le righe 9-11 e le colonne 12-15 di una griglia 24 x 32.
    righe, colonne = np.meshgrid(
        np.linspace(9.0, 11.0, 10), np.linspace(12.0, 15.0, 13), indexing="ij"
    )
    inca = InnestoSpec(
        in_channels=5, out_channels=2 * 2, channels=16, patch=2, heads=2, integrato=True
    )
    torch.manual_seed(seme)
    base = WindowGistNet(spec, layout)
    torch.manual_seed(seme)
    integrata = WindowGistNet(spec, layout, innesto=inca, geometria_innesto=(righe, colonne, 0.7))
    return base, integrata


def test_rope_per_punti_coincide_con_quella_della_griglia():
    coseno, seno = build_rope2d(3, 5, 8, torch.device("cpu"), torch.float32)
    righe, colonne = torch.meshgrid(torch.arange(3.0), torch.arange(5.0), indexing="ij")
    punti = torch.stack([righe, colonne], dim=-1).reshape(-1, 2)
    coseno_punti, seno_punti = rope_punti(punti, 8, torch.float32)
    torch.testing.assert_close(coseno_punti, coseno, rtol=0, atol=0)
    torch.testing.assert_close(seno_punti, seno, rtol=0, atol=0)


def test_posizioni_fini_in_token_grossi():
    spec = InnestoSpec(in_channels=1, out_channels=0, channels=8, patch=1, heads=2, integrato=True)
    # Il token grosso 0 copre le celle 0-3 (centro 1,5) e il token 1 le celle 4-7 (centro 5,5).
    modulo = IncaIntegrata(
        spec,
        canali=8,
        patch_grosso=4,
        compressione=4,
        righe=np.full((2, 3), 1.5),
        colonne=np.full((2, 3), 5.5),
    )
    torch.testing.assert_close(modulo.posizioni_fini, torch.tensor([[0.0, 1.0]] * 6))
    # Vicini con un token di margine: righe 0-1, colonne 0-2; poi un solo blocco compresso fine.
    assert modulo.vicini == (0, 2, 0, 3)
    assert modulo.posizioni_chiavi_aggiunte.shape == (2 * 3 + 1, 2)
    torch.testing.assert_close(modulo.posizioni_chiavi_aggiunte[-1], torch.tensor([0.0, 1.0]))


def test_griglia_grossa_nasce_come_senza_inca():
    base, integrata = _reti()
    assert isinstance(integrata.innesto, IncaIntegrata)
    stato = integrata.state_dict()
    for chiave, valore in base.state_dict().items():
        torch.testing.assert_close(stato[chiave], valore, rtol=0, atol=0)
    assert all(chiave in base.state_dict() or chiave.startswith("innesto.") for chiave in stato)


def test_le_due_griglie_passano_per_gli_stessi_pesi():
    _, integrata = _reti()
    with pytest.raises(ValueError, match="INCA"):
        integrata(torch.randn(1, 3, 24, 32))
    torch.nn.init.normal_(integrata.innesto.testa.weight, std=0.1)
    uscita = integrata(torch.randn(1, 3, 24, 32), inca=torch.randn(1, 5, 10, 13))
    assert isinstance(uscita, UsciteInnesto)
    assert uscita.grossa.shape == (1, integrata.layout.total_channels, 24, 32)
    assert uscita.fine.shape == (1, 4, 10, 13)
    # La sola perdita fine arriva ai pesi dei blocchi, all'ingresso grosso e a quello INCA.
    uscita.fine.square().sum().backward()
    for blocco in integrata.blocks:
        assert blocco.local_branch.qkv.weight.grad.abs().sum() > 0
        assert blocco.global_branch.key_value.weight.grad.abs().sum() > 0
        assert blocco.ffn_norm.weight.grad.abs().sum() > 0
    assert integrata.patch_embed.weight.grad.abs().sum() > 0
    assert integrata.innesto.embed.weight.grad.abs().sum() > 0
    assert integrata.innesto.risoluzione.grad.abs().sum() > 0
    assert integrata.output_norm.weight.grad.abs().sum() > 0


def test_la_griglia_grossa_legge_inca_fin_dall_inizio():
    _, integrata = _reti()
    torch.nn.init.normal_(integrata.head.weight, std=0.1)
    caratteristiche = torch.randn(1, 3, 24, 32)
    with torch.no_grad():
        spenta = integrata(caratteristiche, inca=torch.zeros(1, 5, 10, 13)).grossa
        accesa = integrata(caratteristiche, inca=torch.randn(1, 5, 10, 13)).grossa
    assert not torch.allclose(spenta, accesa)


def test_configurazione_integrata_e_impronte_invariate():
    integrata = Config.load(RADICE / "configs/h_6h_5g_inca_integrata.yaml", project_root=RADICE)
    innesto = Config.load(RADICE / "configs/h_6h_5g_innesto.yaml", project_root=RADICE)
    finale = Config.load(RADICE / "configs/h_6h_5g_finale.yaml", project_root=RADICE)
    assert impronta_configurazione(finale).startswith("750c26951e69")
    assert impronta_configurazione(innesto).startswith("46642dbde8d3")
    assert integrata.model.innesto_integrato
    # Stessa ricetta della versione INCA: cambiano solo l'architettura fine e i percorsi.
    dati_integrata, dati_innesto = integrata.model_dump(), innesto.model_dump()
    for dati in (dati_integrata, dati_innesto):
        dati.pop("paths")
        for campo in ("innesto_integrato", "innesto_canali", "innesto_teste"):
            dati["model"].pop(campo)
    assert dati_integrata == dati_innesto
    dati = finale.model_dump()
    dati["model"]["innesto_integrato"] = True
    with pytest.raises(ValueError, match="innesto_integrato"):
        Config.model_validate(dati)
