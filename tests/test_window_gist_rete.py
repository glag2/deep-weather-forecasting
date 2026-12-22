"""Contract tests for the isotropic WindowGist network."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from dwf.data.features import (  # noqa: E402
    GROUP_STATE,
    GROUP_STATIC,
    ChannelSpec,
    InputLayout,
)
from dwf.models.heads import OutputLayout  # noqa: E402
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec  # noqa: E402


@dataclass(frozen=True)
class FakeTarget:
    name: str
    head: str


def make_layout() -> OutputLayout:
    return OutputLayout.from_targets([FakeTarget("t2m", "gaussian")], output_slots=3)


def make_model() -> WindowGistNet:
    return WindowGistNet(
        WindowGistSpec(
            in_channels=12,
            token_channels=64,
            patch=4,
            blocks=2,
            heads=4,
        ),
        make_layout(),
    )


def make_input_layout() -> InputLayout:
    channels = (
        ChannelSpec(0, "t2m_t-1", GROUP_STATE, "t2m", 1, "identity", True),
        ChannelSpec(1, "t2m_t0", GROUP_STATE, "t2m", 0, "identity", True),
        ChannelSpec(2, "d2m_t-1", GROUP_STATE, "d2m", 1, "identity", True),
        ChannelSpec(3, "z", GROUP_STATIC, "z", -1, "identity", True),
    )
    return InputLayout(
        channels=channels,
        dynamic_variables=("t2m", "d2m"),
        static_variables=("z",),
        input_slots=2,
        tendency_lags=(),
        include_wind_speed=False,
    )


def test_forward_shape_on_odd_grid() -> None:
    model = make_model().eval()
    with torch.no_grad():
        output = model(torch.randn(2, 12, 37, 53))
    assert output.shape == (2, make_layout().total_channels, 37, 53)
    assert torch.isfinite(output).all()


def test_forward_rejects_wrong_input_channels() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="expects 12"):
        model(torch.randn(1, 11, 37, 53))


def test_gradients_are_finite() -> None:
    model = make_model()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    output = model(torch.randn(1, 12, 37, 53))
    output.square().mean().backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_compressed_global_branch_changes_result() -> None:
    model = make_model().eval()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    features = torch.randn(1, 12, 37, 53)
    with torch.no_grad():
        active = model(features)
        for block in model.blocks:
            for parameter in block.global_branch.parameters():
                parameter.zero_()
        without_global = model(features)
    assert not torch.allclose(active, without_global)


def test_optional_h_modules_are_disabled_without_parameter_or_output_change() -> None:
    input_layout = make_input_layout()
    base = WindowGistNet(
        WindowGistSpec(in_channels=4, token_channels=32, patch=4, blocks=1, heads=4),
        make_layout(),
    )
    explicit_off = WindowGistNet(
        WindowGistSpec(
            in_channels=4,
            token_channels=32,
            patch=4,
            blocks=1,
            heads=4,
            temporal_mixer=False,
            post_refinement=False,
        ),
        make_layout(),
        input_layout=input_layout,
    )
    explicit_off.load_state_dict(base.state_dict())
    features = torch.randn(1, 4, 17, 19)
    with torch.no_grad():
        expected = base(features)
        actual = explicit_off(features)
    assert base.n_parameters == explicit_off.n_parameters
    assert torch.equal(expected, actual)


def test_enabled_h_modules_change_result_and_keep_finite_gradients() -> None:
    model = WindowGistNet(
        WindowGistSpec(
            in_channels=4,
            token_channels=32,
            patch=4,
            blocks=1,
            heads=4,
            temporal_mixer=True,
            post_refinement=True,
        ),
        make_layout(),
        input_layout=make_input_layout(),
    )
    torch.nn.init.normal_(model.head.weight, std=0.02)
    torch.nn.init.normal_(model.temporal_mixer.projection.weight, std=0.02)
    torch.nn.init.normal_(model.post_refinement.weight, std=0.02)
    features = torch.randn(1, 4, 17, 19)
    output = model(features)
    output.square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert torch.isfinite(output).all()
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def _small_spec(**options) -> WindowGistSpec:
    return WindowGistSpec(in_channels=4, token_channels=32, patch=4, blocks=2, heads=4, **options)


def _with_weights_of(base: WindowGistNet, **options) -> WindowGistNet:
    model = WindowGistNet(_small_spec(**options), make_layout(), input_layout=make_input_layout())
    _, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    return model


def test_a_sink_with_a_very_negative_logit_leaves_attention_unchanged() -> None:
    base = WindowGistNet(_small_spec(), make_layout())
    torch.nn.init.normal_(base.head.weight, std=0.02)
    model = _with_weights_of(base, attention_sink=True)
    with torch.no_grad():
        for block in model.blocks:
            block.local_branch.sink.fill_(-1.0e4)
            block.global_branch.sink.fill_(-1.0e4)
    features = torch.randn(1, 4, 17, 19)
    with torch.no_grad():
        assert torch.allclose(base.eval()(features), model.eval()(features), atol=1e-5)


def test_a_sink_with_a_high_logit_absorbs_attention() -> None:
    base = WindowGistNet(_small_spec(), make_layout())
    model = _with_weights_of(base, attention_sink=True)
    attention = model.blocks[0].global_branch
    features = torch.randn(1, 5, 5, 32)
    with torch.no_grad():
        attention.sink.fill_(0.0)
        normal = attention(features).abs().mean()
        attention.sink.fill_(20.0)
        absorbed = attention(features).abs().mean()
    assert absorbed < normal * 1e-3


def test_layer_scale_of_one_is_the_identity_and_small_scale_changes_the_result() -> None:
    base = WindowGistNet(_small_spec(), make_layout())
    torch.nn.init.normal_(base.head.weight, std=0.02)
    features = torch.randn(1, 4, 17, 19)
    with torch.no_grad():
        expected = base.eval()(features)
        unit = _with_weights_of(base, layer_scale_init=1.0).eval()(features)
        small = _with_weights_of(base, layer_scale_init=1e-4).eval()(features)
    assert torch.allclose(expected, unit, atol=1e-6)
    assert not torch.allclose(expected, small, atol=1e-6)


def test_variable_embedding_keeps_the_contract_and_trains_every_group() -> None:
    model = WindowGistNet(
        _small_spec(variable_embedding=True), make_layout(), input_layout=make_input_layout()
    )
    assert model.patch_embed is None
    assert len(model.variable_embedding.embeddings) == 3
    torch.nn.init.normal_(model.head.weight, std=0.02)
    torch.nn.init.normal_(model.variable_embedding.query, std=0.5)
    output = model(torch.randn(1, 4, 17, 19))
    assert output.shape == (1, make_layout().total_channels, 17, 19)
    output.square().mean().backward()
    for embedding in model.variable_embedding.embeddings:
        assert embedding.weight.grad is not None
        assert torch.isfinite(embedding.weight.grad).all()
        assert embedding.weight.grad.abs().sum() > 0


def test_variable_embedding_requires_the_input_layout() -> None:
    with pytest.raises(ValueError, match="input_layout"):
        WindowGistNet(_small_spec(variable_embedding=True), make_layout())


def test_a_zero_gate_halves_each_attention_branch() -> None:
    base = WindowGistNet(_small_spec(), make_layout())
    torch.nn.init.normal_(base.head.weight, std=0.02)
    model = _with_weights_of(base, gated_attention=True)
    assert model.n_parameters - base.n_parameters == 2 * 2 * 32 * 32
    with torch.no_grad():
        for block in model.blocks:
            block.local_branch.gate.weight.zero_()
            block.global_branch.gate.weight.zero_()
        for block in base.blocks:
            block.local_branch.output.weight.mul_(0.5)
            block.global_branch.output.weight.mul_(0.5)
    features = torch.randn(1, 4, 17, 19)
    with torch.no_grad():
        assert torch.allclose(base.eval()(features), model.eval()(features), atol=1e-6)


def test_gated_attention_trains_the_gates() -> None:
    model = WindowGistNet(_small_spec(gated_attention=True), make_layout())
    torch.nn.init.normal_(model.head.weight, std=0.02)
    output = model(torch.randn(1, 4, 17, 19))
    output.square().mean().backward()
    for block in model.blocks:
        for gate in (block.local_branch.gate, block.global_branch.gate):
            assert torch.isfinite(gate.weight.grad).all()
            assert gate.weight.grad.abs().sum() > 0


def test_gated_attention_is_rejected_outside_window_gist() -> None:
    from dwf.config import Config

    root = Path(__file__).resolve().parents[1]
    dati = Config.load(root / "configs/h_lungo.yaml", project_root=root).model_dump()
    dati["model"].update({"architecture": "global", "gated_attention": True})
    with pytest.raises(ValueError, match="gated_attention"):
        Config.model_validate(dati)


@pytest.mark.parametrize("opzione", ["exclusive_attention", "dense_mixing"])
def test_new_options_start_as_the_base_network(opzione: str) -> None:
    """XSA con alpha=0 e miscela densa con i pesi iniziali non cambiano l'uscita."""
    base = WindowGistNet(_small_spec(), make_layout())
    torch.nn.init.normal_(base.head.weight, std=0.02)
    model = _with_weights_of(base, **{opzione: True})
    assert model.n_parameters > base.n_parameters
    features = torch.randn(1, 4, 17, 19)
    with torch.no_grad():
        assert torch.allclose(base.eval()(features), model.eval()(features), atol=1e-6)


@pytest.mark.parametrize("opzione", ["exclusive_attention", "dense_mixing"])
def test_new_options_receive_gradients(opzione: str) -> None:
    model = WindowGistNet(_small_spec(**{opzione: True}), make_layout())
    torch.nn.init.normal_(model.head.weight, std=0.02)
    model(torch.randn(1, 4, 17, 19)).square().mean().backward()
    if opzione == "exclusive_attention":
        nuovi = [block.local_branch.exclusive_alpha for block in model.blocks]
    else:
        nuovi = [model.dense_mixing.weights]
    for parametro in nuovi:
        assert parametro.grad is not None and parametro.grad.abs().sum() > 0


def test_dense_mixing_stays_with_adamw() -> None:
    from dwf.optim import split_parameters

    model = WindowGistNet(_small_spec(dense_mixing=True), make_layout())
    _, adamw = split_parameters(model)
    assert any(parametro is model.dense_mixing.bias for parametro in adamw)
    assert any(parametro is model.dense_mixing.weights for parametro in adamw)


def test_config_collega_embedding_e_preserva_impronta_precedente() -> None:
    from dwf.config import Config
    from dwf.provenienza import impronta_configurazione
    from dwf.train import build_network

    root = Path(__file__).resolve().parents[1]
    dati_base = Config.load(root / "configs/h_lungo.yaml", project_root=root).model_dump()
    dati_base["model"].update({
        "architecture": "window_gist", "patch": 4, "embed_channels": 32,
        "global_blocks": 1, "heads": 4,
    })
    config = Config.model_validate(dati_base)
    precedente = config.model_dump(mode="json")
    precedente.pop("project_root", None)
    precedente["model"].pop("variable_embedding")
    precedente["model"].pop("gated_attention")
    precedente["model"].pop("exclusive_attention")
    precedente["model"].pop("dense_mixing")
    precedente["model"].pop("ancora_solo_ingressi")
    precedente["features"].pop("include_slope_exposure")
    precedente["features"].pop("include_coast_distance")
    precedente["features"].pop("exclude_input_variables")
    precedente.pop("rifinitura")
    for campo in ("include_imerg", "imerg_store", "imerg_mascherati_addestramento",
                  "imerg_mascherati_valutazione", "include_nuvole_satellite", "nuvole_store",
                  "include_neve_satellite", "neve_store", "neve_ritardo_addestramento",
                  "neve_ritardo_valutazione", "include_stazioni", "stazioni_store",
                  "stazioni_spente_addestramento", "include_stazioni_puntuali",
                  "stazioni_punti_store", "include_inca", "inca_store", "inca_store_v2",
                  "inca_raccordo", "inca_variabili", "inca_bersagli",
                  "inca_spenta_addestramento", "correzione_ifs_canali",
                  "correzione_ifs_mensile", "include_era5_globale", "era5_globale_store"):
        precedente["features"].pop(campo)
    for campo in ("innesto_canali", "innesto_patch", "innesto_teste", "innesto_integrato",
                  "innesto_raggruppamento_chiavi", "globale_patch", "globale_compressione",
                  "globale_interrogazioni_per_pezzo"):
        precedente["model"].pop(campo)
    precedente["training"]["loss_weights"].pop("innesto")
    precedente["training"].pop("muon_per_testa")
    for campo in ("plateau_pazienza", "plateau_riduzione", "plateau_minimo"):
        precedente["training"].pop(campo)
    precedente["training"].pop("aumento_differenze_ifs")
    precedente["training"].pop("differenze_ifs_store")
    precedente["training"].pop("differenze_ifs_stagione_giorni")
    for campo in ("differenze_ifs_variabili", "differenze_ifs_probabilita",
                  "validazione_ingressi_ifs"):
        precedente["training"].pop(campo)
    precedente["training"].pop("input_noise_canali")
    precedente["training"].pop("soglie_neve_solo_terra")
    precedente["training"]["loss_weights"].pop("snow_thresholds")
    precedente["training"]["loss_weights"].pop("gaussian_form")
    precedente["training"]["loss_weights"].pop("innesto_per_target")
    for bersaglio in precedente["targets"]:
        bersaglio.pop("limiti")
        bersaglio.pop("soglie_24h_mm")
        bersaglio.pop("soglie_24h_frequenze")
    precedente["time"].pop("accum_alignment")
    impronta = hashlib.sha256(json.dumps(
        precedente, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    assert impronta_configurazione(config) == impronta
    dati = config.model_dump()
    dati["model"]["variable_embedding"] = True
    candidata = Config.model_validate(dati)
    assert impronta_configurazione(candidata) != impronta
    model = build_network(candidata, make_layout(), 4, input_layout=make_input_layout())
    assert model.variable_embedding is not None
    assert model.patch_embed is None
    assert model.temporal_mixer is None
    torch.nn.init.normal_(model.head.weight, std=0.02)
    output = model(torch.randn(1, 4, 17, 19))
    output.square().mean().backward()
    assert output.shape == (1, make_layout().total_channels, 17, 19)
    for embedding in model.variable_embedding.embeddings:
        assert embedding.weight.grad is not None
        assert torch.isfinite(embedding.weight.grad).all()
        assert embedding.weight.grad.abs().sum() > 0


SLOT_STAZIONI = 3


def _modello_con_stazioni() -> WindowGistNet:
    from dwf.data.features import n_caratteristiche_stazione

    torch.manual_seed(0)
    modello = WindowGistNet(
        WindowGistSpec(
            in_channels=12, token_channels=64, patch=4, blocks=2, heads=4,
            stazioni_caratteristiche=n_caratteristiche_stazione(SLOT_STAZIONI),
        ),
        make_layout(),
    )
    torch.nn.init.normal_(modello.head.weight, std=0.02)
    return modello


def _token(posizioni: list[tuple[float, float]], presenti: list[bool]) -> torch.Tensor:
    """Token come `token_stazioni`: geometria, descrittori, valori, disponibilita'."""
    from dwf.data.features import STAZIONE_DESCRITTORI, n_caratteristiche_stazione

    generatore = torch.Generator().manual_seed(1)
    token = torch.zeros(1, len(posizioni), n_caratteristiche_stazione(SLOT_STAZIONI))
    for indice, ((riga, colonna), presente) in enumerate(zip(posizioni, presenti, strict=True)):
        token[0, indice, :3] = torch.tensor([riga, colonna, 0.7])
        inizio = 3 + len(STAZIONE_DESCRITTORI)
        token[0, indice, 3:inizio] = torch.rand(inizio - 3, generator=generatore)
        if presente:
            token[0, indice, inizio : inizio + 2 * SLOT_STAZIONI] = torch.randn(
                2 * SLOT_STAZIONI, generator=generatore
            )
            token[0, indice, inizio + 2 * SLOT_STAZIONI :] = 1.0
    return token


def test_le_stazioni_puntuali_partono_spente_e_poi_agiscono_vicino() -> None:
    """Uscita del modulo a zero: all'inizio la rete e' quella senza stazioni. Con l'uscita
    accesa una stazione cambia i token dei patch attorno a se', non dall'altra parte del
    dominio; una stazione senza dati nella finestra non conta e l'ordine non conta."""
    modello = _modello_con_stazioni()
    campi = torch.randn(1, 12, 40, 160)
    con = _token([(5.0, 10.0), (30.0, 20.0)], [True, True])
    senza = _token([(5.0, 10.0), (30.0, 20.0)], [False, False])
    with torch.no_grad():
        assert torch.equal(modello(campi, con), modello(campi, senza))
        modulo = modello.stazioni_puntuali
        torch.nn.init.normal_(modulo.output.weight, std=0.1)
        token_patch = torch.randn(1, 10, 40, 64)
        differenza = (modulo(token_patch, con) - modulo(token_patch, senza)).abs().amax(dim=-1)
        assert differenza[0, :3, :4].max() > 1e-3
        assert differenza[0, :, 30:].max() < 1e-6 * differenza.max()
        assert torch.allclose(modello(campi, con), modello(campi, con.flip(1)), atol=1e-5)
        assert torch.allclose(
            modello(campi, _token([(5.0, 10.0), (30.0, 20.0)], [True, False])),
            modello(campi, con[:, :1]),
            atol=1e-5,
        )


def test_le_stazioni_puntuali_ricevono_il_gradiente_e_sono_obbligatorie() -> None:
    """Con l'uscita a zero impara prima l'uscita; appena si accende, anche il resto del modulo."""
    modello = _modello_con_stazioni()
    modulo = modello.stazioni_puntuali
    campi = torch.randn(1, 12, 17, 19)
    stazioni = _token([(8.0, 9.0)], [True])
    modello(campi, stazioni).square().mean().backward()
    assert modulo.output.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(modulo.output.weight, std=0.1)
    modello.zero_grad()
    modello(campi, stazioni).square().mean().backward()
    for parametro in (modulo.log_scala, modulo.query.weight, modulo.embed[0].weight):
        assert parametro.grad is not None and parametro.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="non le ha ricevute"):
        modello(campi)
    with pytest.raises(ValueError, match="Token di stazione"):
        modello(campi, torch.zeros(1, 2, 5))
    with pytest.raises(ValueError, match="non usa stazioni"):
        make_model()(campi, stazioni)


def test_i_parametri_delle_stazioni_puntuali_vanno_ad_adamw() -> None:
    from dwf.optim import split_parameters

    modello = _modello_con_stazioni()
    _, adamw = split_parameters(modello)
    identita = {id(parametro) for parametro in adamw}
    assert all(id(p) in identita for p in modello.stazioni_puntuali.parameters())
