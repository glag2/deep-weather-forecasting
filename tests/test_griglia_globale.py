"""ERA5 globale a 2 gradi come terza griglia di token negli stessi blocchi (`griglia_globale`)."""

import numpy as np
import pytest
import torch

from dwf.models.heads import OutputLayout
from dwf.models.window_gist.griglia_globale import GlobaleSpec, GrigliaGlobale, blocco_condiviso
from dwf.models.window_gist.innesto import InnestoSpec, UsciteInnesto
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec

# Griglia grossa 24 x 32 (token 6 x 8); riquadro INCA di 10 x 13 pixel dentro; griglia globale
# di 10 x 18 celle che la contiene e la supera su ogni lato, come il globo il dominio di H.
FORMA_GROSSA = (24, 32)
FORMA_GLOBALE = (10, 18)
CANALI_GLOBALI = 7


class _Bersaglio:
    def __init__(self, name: str, head: str) -> None:
        self.name, self.head = name, head


def _geometria_inca() -> tuple[np.ndarray, np.ndarray, float]:
    righe, colonne = np.meshgrid(
        np.linspace(9.0, 11.0, 10), np.linspace(12.0, 15.0, 13), indexing="ij"
    )
    return righe, colonne, 0.7


def _geometria_globale() -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(
        np.linspace(-30.0, 60.0, FORMA_GLOBALE[0]),
        np.linspace(-60.0, 110.0, FORMA_GLOBALE[1]),
        indexing="ij",
    )


def _rete(
    *,
    inca: bool = True,
    globale: bool = True,
    seme: int = 0,
    pezzo: int | None = None,
    **opzioni: object,
) -> WindowGistNet:
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(
        in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4, **opzioni
    )
    torch.manual_seed(seme)
    return WindowGistNet(
        spec,
        layout,
        innesto=(
            InnestoSpec(
                in_channels=5, out_channels=4, channels=16, patch=2, heads=2, integrato=True
            )
            if inca
            else None
        ),
        geometria_innesto=_geometria_inca() if inca else None,
        globale=GlobaleSpec(
            in_channels=CANALI_GLOBALI, patch=4, compressione=2, interrogazioni_per_pezzo=pezzo
        )
        if globale
        else None,
        geometria_globale=_geometria_globale() if globale else None,
    )


def _ingressi(generatore: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "features": torch.randn(1, 3, *FORMA_GROSSA, generator=generatore),
        "inca": torch.randn(1, 5, 10, 13, generator=generatore),
        "globale": torch.randn(1, CANALI_GLOBALI, *FORMA_GLOBALE, generator=generatore),
    }


def test_posizioni_dei_token_e_delle_chiavi_globali_in_token_grossi():
    # Celle da 2 righe e 4 colonne della griglia grossa: con patch globale 2 il token (0, 0)
    # copre le celle grosse di righe 0-2 e colonne 0-4, centro (1, 2) -> (-0,125; 0,125) in
    # token grossi da 4 celle; il token (0, 1) ha centro in colonna 10 -> 2,125.
    righe, colonne = np.meshgrid(np.arange(4) * 2.0, np.arange(6) * 4.0, indexing="ij")
    modulo = GrigliaGlobale(
        GlobaleSpec(in_channels=1, patch=2, compressione=2),
        canali=8,
        patch_grosso=4,
        righe=righe,
        colonne=colonne,
    )
    assert modulo.griglia_token == (2, 3)
    torch.testing.assert_close(modulo.posizioni_token[0], torch.tensor([-0.125, 0.125]))
    torch.testing.assert_close(modulo.posizioni_token[1], torch.tensor([-0.125, 2.125]))
    # Raggruppati 2 x 2: due chiavi; l'ultima e' la media dei due soli token della colonna 2
    # (bordo): righe -0,125 e 0,875, colonna 4,125.
    assert modulo.posizioni_chiavi.shape == (2, 2)
    torch.testing.assert_close(modulo.posizioni_chiavi[1], torch.tensor([0.375, 4.125]))
    senza = GrigliaGlobale(
        GlobaleSpec(in_channels=1, patch=2), canali=8, patch_grosso=4, righe=righe, colonne=colonne
    )
    torch.testing.assert_close(senza.posizioni_chiavi, senza.posizioni_token)


def test_griglie_grossa_e_inca_nascono_come_senza_griglia_globale():
    base = _rete(globale=False)
    tre = _rete()
    stato = tre.state_dict()
    for chiave, valore in base.state_dict().items():
        torch.testing.assert_close(stato[chiave], valore, rtol=0, atol=0)
    assert {chiave for chiave in stato if chiave not in base.state_dict()} == {
        "griglia_globale.embed.weight",
        "griglia_globale.embed.bias",
        "griglia_globale.risoluzione",
    }


@pytest.mark.parametrize("addestramento", [False, True])
def test_con_la_sola_inca_il_blocco_condiviso_e_quello_di_inca_integrata(addestramento: bool):
    rete = _rete(
        globale=False,
        dropout=0.1,
        drop_path=0.3,
        layer_scale_init=0.5,
        attention_sink=True,
        gated_attention=True,
    )
    rete.train(addestramento)
    generatore = torch.Generator().manual_seed(2)
    grossi = torch.randn(2, 6, 8, 16, generator=generatore)
    fini = torch.randn(2, 5, 7, 16, generator=generatore)
    for blocco in rete.blocks:
        torch.manual_seed(7)
        attesi = rete.innesto.blocco(blocco, grossi, fini)
        torch.manual_seed(7)
        ottenuti = blocco_condiviso(blocco, grossi, inca=rete.innesto, fini=fini)
        assert torch.equal(ottenuti[0], attesi[0]) and torch.equal(ottenuti[1], attesi[1])
        assert ottenuti[2] is None


def test_le_tre_griglie_passano_per_gli_stessi_pesi():
    rete = _rete()
    torch.nn.init.normal_(rete.head.weight, std=0.1)
    torch.nn.init.normal_(rete.innesto.testa.weight, std=0.1)
    ingressi = _ingressi(torch.Generator().manual_seed(3))
    uscita = rete(ingressi["features"], inca=ingressi["inca"], globale=ingressi["globale"])
    assert isinstance(uscita, UsciteInnesto)
    assert uscita.grossa.shape == (1, rete.layout.total_channels, *FORMA_GROSSA)
    assert uscita.fine.shape == (1, 4, 10, 13)
    # La sola perdita grossa arriva all'ingresso globale: la griglia regionale lo legge.
    uscita.grossa.square().sum().backward()
    assert rete.griglia_globale.embed.weight.grad.abs().sum() > 0
    assert rete.griglia_globale.risoluzione.grad.abs().sum() > 0
    for blocco in rete.blocks:
        assert blocco.global_branch.key_value.weight.grad.abs().sum() > 0


def test_la_griglia_regionale_legge_quella_globale_fin_dall_inizio():
    for con_inca in (True, False):
        rete = _rete(inca=con_inca).eval()
        torch.nn.init.normal_(rete.head.weight, std=0.1)
        ingressi = _ingressi(torch.Generator().manual_seed(4))
        nominali = {"inca": ingressi["inca"]} if con_inca else {}
        with torch.no_grad():
            spenta = rete(
                ingressi["features"], globale=torch.zeros_like(ingressi["globale"]), **nominali
            )
            accesa = rete(ingressi["features"], globale=ingressi["globale"], **nominali)
        grossa_spenta = spenta.grossa if con_inca else spenta
        grossa_accesa = accesa.grossa if con_inca else accesa
        assert not torch.allclose(grossa_spenta, grossa_accesa)


def test_ingresso_globale_obbligatorio_e_controllato():
    rete = _rete(inca=False)
    caratteristiche = torch.randn(1, 3, *FORMA_GROSSA)
    with pytest.raises(ValueError, match="non ne ha ricevuto"):
        rete(caratteristiche)
    with pytest.raises(ValueError, match="Ingresso globale"):
        rete(caratteristiche, globale=torch.randn(1, CANALI_GLOBALI, 10, 17))
    with pytest.raises(ValueError, match="ne ha ricevuto l'ingresso"):
        _rete(inca=False, globale=False)(caratteristiche, globale=torch.randn(1, 7, 10, 18))


def test_combinazioni_non_implementate_si_rifiutano():
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4)
    globale = GlobaleSpec(in_channels=CANALI_GLOBALI)
    with pytest.raises(ValueError, match="vanno dati insieme"):
        WindowGistNet(spec, layout, globale=globale)
    with pytest.raises(ValueError, match="INCA integrata"):
        WindowGistNet(
            spec,
            layout,
            innesto=InnestoSpec(in_channels=5, out_channels=4, channels=8, patch=2, heads=2),
            geometria_innesto=_geometria_inca(),
            globale=globale,
            geometria_globale=_geometria_globale(),
        )
    with pytest.raises(ValueError, match="dense_mixing"):
        _rete(inca=False, dense_mixing=True)
    with pytest.raises(ValueError, match="positivi"):
        GlobaleSpec(in_channels=CANALI_GLOBALI, compressione=0)


def test_i_parametri_della_griglia_globale_vanno_ad_adamw():
    from dwf.optim import split_parameters

    rete = _rete()
    _, adamw = split_parameters(rete)
    identita = {id(parametro) for parametro in adamw}
    assert all(id(parametro) in identita for parametro in rete.griglia_globale.parameters())


def _rete_inca(raggruppamento: int | None, *, globale: bool) -> WindowGistNet:
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4)
    inca = InnestoSpec(
        in_channels=5,
        out_channels=4,
        channels=16,
        patch=2,
        heads=2,
        integrato=True,
        raggruppamento_chiavi=raggruppamento,
    )
    torch.manual_seed(0)
    return WindowGistNet(
        spec,
        layout,
        innesto=inca,
        geometria_innesto=_geometria_inca(),
        globale=GlobaleSpec(in_channels=CANALI_GLOBALI, patch=4) if globale else None,
        geometria_globale=_geometria_globale() if globale else None,
    )


@pytest.mark.parametrize("globale", [False, True])
def test_chiavi_inca_raggruppate_come_i_blocchi_o_una_per_token(globale: bool):
    ingressi = _ingressi(torch.Generator().manual_seed(5))
    nominali = {"inca": ingressi["inca"], **({"globale": ingressi["globale"]} if globale else {})}
    uscite = {}
    for raggruppamento in (None, 4, 1):
        rete = _rete_inca(raggruppamento, globale=globale).eval()
        torch.nn.init.normal_(rete.head.weight, std=0.1)
        torch.nn.init.normal_(rete.innesto.testa.weight, std=0.1)
        # Token grossi attorno al riquadro: 3 x 3; token fini 5 x 7, raggruppati 4 x 4 in 2 x 2.
        fini = 35 if raggruppamento == 1 else 4
        assert rete.innesto.posizioni_chiavi_aggiunte.shape == (9 + fini, 2)
        with torch.no_grad():
            uscite[raggruppamento] = rete(ingressi["features"], **nominali)
    # Le posizioni delle chiavi fini sono quelle dei token fini, una per una.
    torch.testing.assert_close(
        _rete_inca(1, globale=globale).innesto.posizioni_chiavi_aggiunte[9:],
        _rete_inca(1, globale=globale).innesto.posizioni_fini,
    )
    # None vale la compressione dei blocchi: uscite identiche bit per bit; 1 cambia le chiavi.
    for parte in (0, 1):
        assert torch.equal(uscite[None][parte], uscite[4][parte])
        assert uscite[1][parte].shape == uscite[None][parte].shape
    assert not torch.allclose(uscite[1].grossa, uscite[None].grossa)


def test_raggruppamento_solo_con_inca_integrata():
    with pytest.raises(ValueError, match="raggruppamento_chiavi"):
        InnestoSpec(in_channels=5, out_channels=4, channels=8, raggruppamento_chiavi=1)
    with pytest.raises(ValueError, match="raggruppamento_chiavi"):
        InnestoSpec(
            in_channels=5, out_channels=4, channels=8, integrato=True, raggruppamento_chiavi=0
        )


# Interrogazioni del ramo globale nelle reti minime: token grossi 6 x 8, fini 5 x 7, globali 3 x 5.
INTERROGAZIONI = 48 + 35 + 15


@pytest.mark.parametrize("pezzo", [1, 7, INTERROGAZIONI, 1000])
def test_attenzione_globale_a_pezzi_come_intera(pezzo: int, monkeypatch):
    import dwf.models.window_gist.griglia_globale as modulo

    opzioni = {"attention_sink": True, "gated_attention": True, "layer_scale_init": 0.5}
    intera = _rete(**opzioni)
    for testa in (intera.head, intera.innesto.testa):
        torch.nn.init.normal_(testa.weight, std=0.1)
    with torch.no_grad():
        for blocco in intera.blocks:
            blocco.global_branch.sink.normal_()
    a_pezzi = _rete(pezzo=pezzo, **opzioni)
    a_pezzi.load_state_dict(intera.state_dict())
    checkpoint_originale, pezzi = modulo.checkpoint, []

    def conta(*argomenti, **opzioni_checkpoint):
        pezzi.append(argomenti[1].shape[2])
        return checkpoint_originale(*argomenti, **opzioni_checkpoint)

    monkeypatch.setattr(modulo, "checkpoint", conta)
    ingressi = _ingressi(torch.Generator().manual_seed(6))
    uscite, gradienti = [], []
    for rete in (intera, a_pezzi):
        rete.train()
        uscita = rete(ingressi["features"], inca=ingressi["inca"], globale=ingressi["globale"])
        (uscita.grossa.square().mean() + uscita.fine.square().mean()).backward()
        uscite.append(uscita)
        gradienti.append({nome: parametro.grad for nome, parametro in rete.named_parameters()})
    # Ogni blocco divide le sue interrogazioni in pezzi, ognuno un checkpoint.
    attesi = [min(pezzo, INTERROGAZIONI - inizio) for inizio in range(0, INTERROGAZIONI, pezzo)]
    assert pezzi == attesi * len(intera.blocks)
    for parte in (0, 1):
        torch.testing.assert_close(uscite[1][parte], uscite[0][parte], rtol=1e-5, atol=1e-6)
    for nome, gradiente in gradienti[0].items():
        assert gradiente is not None, nome
        torch.testing.assert_close(gradienti[1][nome], gradiente, rtol=1e-4, atol=1e-6)
    # Senza gradiente i pezzi restano, i checkpoint no.
    pezzi.clear()
    nominali = {"inca": ingressi["inca"], "globale": ingressi["globale"]}
    with torch.no_grad():
        intera_eval = intera.eval()(ingressi["features"], **nominali)
        a_pezzi_eval = a_pezzi.eval()(ingressi["features"], **nominali)
    assert pezzi == []
    for parte in (0, 1):
        torch.testing.assert_close(a_pezzi_eval[parte], intera_eval[parte], rtol=1e-5, atol=1e-6)


def test_pezzi_dell_attenzione_globale_positivi():
    with pytest.raises(ValueError, match="interrogazioni_per_pezzo"):
        GlobaleSpec(in_channels=CANALI_GLOBALI, interrogazioni_per_pezzo=0)
