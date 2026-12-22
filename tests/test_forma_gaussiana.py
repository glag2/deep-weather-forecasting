"""Forma della perdita gaussiana: CRPS in forma chiusa, limiti, impronta e metriche comuni."""

import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from dwf.config import Config, LossWeights, TargetConfig
from dwf.data.features import NormStats
from dwf.data.inca import chiave_inca
from dwf.models.heads import OutputLayout
from dwf.models.losses import (
    CompositeLoss,
    PerditaInnesto,
    gaussian_crps,
    gaussian_crps_punto,
    gaussian_nll,
    perdita_gaussiana,
)
from dwf.provenienza import impronta_configurazione
from dwf.train import gaussian_readable_metrics, readable_validation_metrics

RADICE = Path(__file__).resolve().parents[1]


def ripartizione(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.erfc(-z / math.sqrt(2.0))


def crps_dalla_definizione(
    media: float, log_var: float, osservato: float, limiti: tuple[float, float] | None
) -> float:
    """Integrale di (F(x) - 1{x >= y})^2, con F che salta ai limiti se la gaussiana e' censurata."""
    sigma = math.exp(0.5 * log_var)
    minimo, massimo = limiti or (media - 12.0 * sigma - 8.0, media + 12.0 * sigma + 8.0)
    # Due tratti: la funzione da integrare salta in `osservato`.
    totale = 0.0
    for a, b, gradino in ((minimo, osservato, 0.0), (osservato, massimo, 1.0)):
        x = torch.linspace(a, b, 40001, dtype=torch.float64)
        y = (ripartizione((x - media) / sigma) - gradino).square()
        totale += float(torch.trapezoid(y, x))
    return totale


@pytest.mark.parametrize("limiti", [None, (-1.3, 1.1)])
@pytest.mark.parametrize("media", [-2.5, 0.0, 0.4, 3.0])
@pytest.mark.parametrize("log_var", [-3.0, 0.0, 2.0])
@pytest.mark.parametrize("osservato", [-1.3, 0.2, 1.1])
def test_la_forma_chiusa_coincide_con_l_integrale(
    media: float, log_var: float, osservato: float, limiti: tuple[float, float] | None
) -> None:
    calcolato = gaussian_crps_punto(
        torch.tensor(media, dtype=torch.float64),
        torch.tensor(log_var, dtype=torch.float64),
        torch.tensor(osservato, dtype=torch.float64),
        limiti,
    )
    atteso = crps_dalla_definizione(media, log_var, osservato, limiti)
    # Il limite morbido sulla log-varianza sposta sigma di meno dello 0,1%.
    assert float(calcolato) == pytest.approx(atteso, rel=2e-3, abs=2e-5)


def test_il_minimo_sta_nella_media_e_nella_dispersione_vere() -> None:
    """Regola propria: su un campione gaussiano vince la distribuzione che lo ha generato."""
    campione = 0.7 + 1.5 * torch.randn(200_000, generator=torch.Generator().manual_seed(0))
    uno = torch.ones_like(campione)

    def valore(media: float, sigma: float) -> float:
        return float(gaussian_crps(media * uno, 2.0 * math.log(sigma) * uno, campione))

    giusto = valore(0.7, 1.5)
    assert giusto == pytest.approx(1.5 / math.sqrt(math.pi), rel=1e-2)
    for media, sigma in ((0.4, 1.5), (1.0, 1.5), (0.7, 1.1), (0.7, 2.0)):
        assert valore(media, sigma) > giusto


def test_uno_scarto_enorme_pesa_in_modo_lineare_e_non_quadratico() -> None:
    """Il difetto della NLL: con sigma troppo stretto pochi punti dominano la perdita."""
    zero, stretta = torch.zeros(1), torch.full((1,), -4.0)
    vicino, lontano = torch.full((1,), 2.0), torch.full((1,), 4.0)
    assert float(gaussian_nll(zero, stretta, lontano)) > 3.5 * float(
        gaussian_nll(zero, stretta, vicino)
    )
    assert float(gaussian_crps(zero, stretta, lontano)) < 2.1 * float(
        gaussian_crps(zero, stretta, vicino)
    )


@pytest.mark.parametrize("limiti", [None, (-1.3, 1.1)])
def test_il_gradiente_resta_finito_agli_estremi(limiti: tuple[float, float] | None) -> None:
    media = torch.tensor([-50.0, 0.0, 50.0, 0.0], requires_grad=True)
    log_var = torch.tensor([-30.0, 30.0, -30.0, 0.0], requires_grad=True)
    osservato = torch.tensor([1.1, -1.3, -1.3, 0.0])
    gaussian_crps_punto(media, log_var, osservato, limiti).sum().backward()
    assert torch.isfinite(media.grad).all() and torch.isfinite(log_var.grad).all()


def test_la_maschera_esclude_i_punti() -> None:
    bersaglio = torch.tensor([0.0, 100.0])
    zero = torch.zeros(2)
    solo_primo = gaussian_crps(zero, zero, bersaglio, torch.tensor([1.0, 0.0]))
    assert float(solo_primo) == pytest.approx(float(gaussian_crps(zero[:1], zero[:1], zero[:1])))


def test_una_forma_sconosciuta_ferma_tutto() -> None:
    with pytest.raises(ValueError, match="laplace"):
        perdita_gaussiana("laplace")
    with pytest.raises(ValidationError):
        LossWeights(gaussian_form="laplace")


def test_la_perdita_composta_usa_la_forma_scelta() -> None:
    layout = OutputLayout.from_targets(
        [TargetConfig(name="t2m", head="gaussian"), TargetConfig(name="u10", head="gaussian")], 2
    )
    generatore = torch.Generator().manual_seed(0)
    previsione = torch.randn(1, layout.total_channels, 4, 4, generator=generatore)
    lotto = {f"target_{n}": torch.randn(1, 2, 4, 4, generator=generatore) for n in ("t2m", "u10")}
    pesi = LossWeights(gaussian_form="crps", gaussian_per_target={"t2m": 4.0, "u10": 0.5})
    esito = CompositeLoss(layout, pesi)(previsione, lotto)
    assert set(esito.components) == {"t2m_crps", "u10_crps"}
    for nome in ("t2m", "u10"):
        attesa = gaussian_crps(
            layout.select(previsione, nome, "mean"),
            layout.select(previsione, nome, "log_var"),
            lotto[f"target_{nome}"],
        )
        assert torch.allclose(esito.components[f"{nome}_crps"], attesa)
    atteso = 4.0 * esito.components["t2m_crps"] + 0.5 * esito.components["u10_crps"]
    assert torch.allclose(esito.total, atteso)


def _statistiche(**valori: tuple[float, float]) -> NormStats:
    return NormStats(
        mean={nome: media for nome, (media, _) in valori.items()},
        std={nome: dev for nome, (_, dev) in valori.items()},
        transform=dict.fromkeys(valori, "identity"),
        scale=dict.fromkeys(valori, 1.0),
        computed_on_split="train",
    )


def test_i_limiti_dichiarati_arrivano_alla_perdita_in_unita_normalizzate() -> None:
    layout = OutputLayout.from_targets(
        [
            TargetConfig(name="t2m", head="gaussian"),
            TargetConfig(name="tcc", head="gaussian", limiti=(0.0, 1.0)),
        ],
        2,
    )
    assert layout.limiti == (("tcc", 0.0, 1.0),)
    generatore = torch.Generator().manual_seed(0)
    previsione = torch.randn(1, layout.total_channels, 4, 4, generator=generatore)
    lotto = {
        "target_t2m": torch.randn(1, 2, 4, 4, generator=generatore),
        "target_tcc": (torch.rand(1, 2, 4, 4, generator=generatore) - 0.5) / 0.4,
    }
    stats = _statistiche(t2m=(14.0, 12.0), tcc=(0.5, 0.4))
    criterio = CompositeLoss(layout, LossWeights(gaussian_form="crps"), stats=stats)
    assert criterio.limiti == {"tcc": (pytest.approx(-1.25), pytest.approx(1.25))}
    esito = criterio(previsione, lotto)
    for nome, limiti in (("t2m", None), ("tcc", (-1.25, 1.25))):
        attesa = gaussian_crps(
            layout.select(previsione, nome, "mean"),
            layout.select(previsione, nome, "log_var"),
            lotto[f"target_{nome}"],
            limiti=limiti,
        )
        assert torch.allclose(esito.components[f"{nome}_crps"], attesa)


def test_la_media_oltre_il_limite_si_legge_riportata_al_limite() -> None:
    layout = OutputLayout.from_targets(
        [
            TargetConfig(name="t2m", head="gaussian"),
            TargetConfig(name="tcc", head="gaussian", limiti=(0.0, 1.0)),
        ],
        1,
    )
    stats = _statistiche(t2m=(14.0, 12.0), tcc=(0.5, 0.4))
    previsione = torch.full((1, layout.total_channels, 2, 2), 3.0)
    assert float(layout.media_prevista(previsione, "t2m", stats).max()) == 3.0
    assert float(layout.media_prevista(previsione, "tcc", stats).max()) == pytest.approx(1.25)
    lotto = {"target_t2m": torch.zeros(1, 1, 2, 2), "target_tcc": torch.full((1, 1, 2, 2), 1.25)}
    metriche = readable_validation_metrics(previsione, lotto, layout, stats)
    assert metriche["tcc_mae_percentage_points"] == pytest.approx(0.0, abs=1e-4)
    assert metriche["tcc_out_of_bounds_percent"] == pytest.approx(0.0, abs=1e-4)
    assert "tcc_z2" not in metriche and "t2m_z2" in metriche


@pytest.mark.parametrize("limiti", [None, (-1.3, 1.1)])
def test_le_derivate_in_forma_chiusa_sono_quelle_numeriche(
    limiti: tuple[float, float] | None,
) -> None:
    generatore = torch.Generator().manual_seed(3)
    media, log_var, bersaglio = (
        2.0 * torch.randn(6, 7, generator=generatore, dtype=torch.float64) for _ in range(3)
    )
    # Molti bersagli cadono esattamente sui limiti, come il cielo sereno e quello coperto.
    bersaglio = bersaglio.clamp(-1.3, 1.1)
    assert int((bersaglio.abs() >= 1.1).sum()) > 10
    assert torch.autograd.gradcheck(
        lambda m, s: gaussian_crps_punto(m, s, bersaglio, limiti),
        (media.requires_grad_(), log_var.requires_grad_()),
    )


@pytest.mark.parametrize("limiti", [None, (-1.3, 1.1)])
def test_la_crps_non_conserva_piu_memoria_della_nll(limiti: tuple[float, float] | None) -> None:
    """Il margine sulla iGPU e' piccolo: la perdita nuova deve stare dove stava la vecchia."""
    generatore = torch.Generator().manual_seed(3)
    media, log_var, bersaglio = (torch.randn(2, 8, 9, generator=generatore) for _ in range(3))
    media.requires_grad_()
    log_var.requires_grad_()

    def conservati(perdita: Callable[[], torch.Tensor]) -> int:
        byte: dict[int, int] = {}

        def conserva(tensore: torch.Tensor) -> torch.Tensor:
            byte[tensore.untyped_storage().data_ptr()] = tensore.untyped_storage().nbytes()
            return tensore

        with torch.autograd.graph.saved_tensors_hooks(conserva, lambda tensore: tensore):
            valore = perdita()
        assert valore.requires_grad
        return sum(byte.values())

    nuova = conservati(lambda: gaussian_crps(media, log_var, bersaglio, limiti=limiti))
    assert 0 < nuova <= conservati(lambda: gaussian_nll(media, log_var, bersaglio))


def test_i_limiti_ignorati_fermano_la_costruzione() -> None:
    layout = OutputLayout.from_targets(
        [TargetConfig(name="tcc", head="gaussian", limiti=(0.0, 1.0))], 2
    )
    with pytest.raises(ValueError, match="limiti"):
        CompositeLoss(layout, LossWeights(gaussian_form="crps"))
    with pytest.raises(ValueError, match="limiti"):
        CompositeLoss(layout, LossWeights(), stats=_statistiche(tcc=(0.5, 0.4)))


def test_la_configurazione_controlla_i_limiti() -> None:
    with pytest.raises(ValidationError, match="gaussian"):
        TargetConfig(name="tp", head="hurdle", threshold=0.1, limiti=(0.0, 1.0))
    with pytest.raises(ValidationError, match="minimo"):
        TargetConfig(name="tcc", head="gaussian", limiti=(1.0, 0.0))
    config = Config.load(RADICE / "configs/h_6h_5g_finale.yaml", project_root=RADICE)
    dati = config.model_dump()
    nuvole = next(t for t in dati["targets"] if t["name"] == "tcc")
    nuvole["limiti"] = [0.0, 1.0]
    with pytest.raises(ValidationError, match="gaussian_form"):
        Config.model_validate(dati)
    dati["training"]["loss_weights"]["gaussian_form"] = "crps"
    nuova = Config.model_validate(dati)
    assert impronta_configurazione(nuova) != impronta_configurazione(config)


def test_la_censura_premia_chi_prevede_oltre_il_limite_quando_il_cielo_e_coperto() -> None:
    """Con il bersaglio al limite la gaussiana semplice punisce, quella censurata no."""
    al_limite, incerta = torch.ones(1), torch.zeros(1)
    oltre = torch.full((1,), 4.0)
    assert float(gaussian_crps(oltre, incerta, al_limite, limiti=(-1.0, 1.0))) < 1e-3
    assert float(gaussian_crps(oltre, incerta, al_limite)) > 2.0


def test_le_uscite_a_1_km_usano_la_stessa_forma_e_i_propri_pesi() -> None:
    generatore = torch.Generator().manual_seed(0)
    uscita = torch.randn(1, 2 * 2 * 3, 2, 2, generator=generatore)
    lotto = {}
    for nome in ("t2m", "u10"):
        lotto[chiave_inca("ancora", nome)] = torch.zeros(1, 3, 2, 2)
        lotto[chiave_inca("bersaglio", nome)] = torch.randn(1, 3, 2, 2, generator=generatore)
        lotto[chiave_inca("maschera", nome)] = torch.ones(1, 3, 2, 2)
    perdita = PerditaInnesto(("t2m", "u10"), 3, 2.0, forma="crps", pesi={"t2m": 3.0, "u10": 1.0})
    totale, termini = perdita(uscita, lotto)
    assert torch.allclose(
        totale, 2.0 * (3.0 * termini["innesto_t2m"] + termini["innesto_u10"]) / 2.0
    )
    _, vecchi = PerditaInnesto(("t2m", "u10"), 3, 2.0)(uscita, lotto)
    assert not torch.allclose(termini["innesto_t2m"], vecchi["innesto_t2m"])


def test_la_prova_della_perdita_cambia_solo_la_perdita() -> None:
    a27 = Config.load(RADICE / "configs/h_6h_5g_grezzi_globale.yaml", project_root=RADICE)
    prova = Config.load(RADICE / "configs/h_6h_5g_globale_crps.yaml", project_root=RADICE)
    assert impronta_configurazione(prova) != impronta_configurazione(a27)
    pesi = prova.training.loss_weights
    gaussiani = {t.name for t in prova.targets if t.head == "gaussian"}
    assert pesi.gaussian_form == "crps"
    # Con la CRPS un bersaglio senza peso conterebbe secondo le sue unita'.
    assert set(pesi.gaussian_per_target) == gaussiani
    assert set(pesi.innesto_per_target) == set(prova.features.inca_bersagli)
    dati, riferimento = prova.model_dump(), a27.model_dump()
    for campo in ("gaussian_form", "gaussian_per_target", "innesto_per_target"):
        dati["training"]["loss_weights"][campo] = riferimento["training"]["loss_weights"][campo]
    for campo in ("artifacts_subdir", "models_subdir"):
        assert dati["paths"][campo] != riferimento["paths"][campo]
        dati["paths"][campo] = riferimento["paths"][campo]
    limitati = [t["name"] for t in dati["targets"] if t.pop("limiti") is not None]
    for bersaglio in riferimento["targets"]:
        assert bersaglio.pop("limiti") is None
    assert limitati == ["tcc"]
    assert dati == riferimento


def test_i_pesi_a_1_km_vogliono_una_variabile_di_inca() -> None:
    config = Config.load(RADICE / "configs/h_6h_5g_innesto.yaml", project_root=RADICE)
    dati = config.model_dump()
    dati["training"]["loss_weights"]["innesto_per_target"] = {"t2m": 5.0}
    assert impronta_configurazione(Config.model_validate(dati)) != impronta_configurazione(config)
    dati["training"]["loss_weights"]["innesto_per_target"] = {"tcc": 5.0}
    with pytest.raises(ValidationError, match="inca_bersagli"):
        Config.model_validate(dati)


def test_la_forma_predefinita_non_cambia_l_impronta() -> None:
    config = Config.load(RADICE / "configs/h_6h_5g_finale.yaml", project_root=RADICE)
    assert impronta_configurazione(config).startswith("750c26951e69")
    dati = config.model_dump()
    dati["training"]["loss_weights"]["gaussian_form"] = "crps"
    assert impronta_configurazione(Config.model_validate(dati)) != impronta_configurazione(config)


def test_le_metriche_comuni_riconoscono_una_dispersione_troppo_stretta() -> None:
    bersaglio = torch.randn(100_000, generator=torch.Generator().manual_seed(0))
    zero = torch.zeros_like(bersaglio)
    giusta = gaussian_readable_metrics(zero, zero, bersaglio, "u10", 4.0)
    stretta = gaussian_readable_metrics(zero, zero - 2.0 * math.log(2.0), bersaglio, "u10", 4.0)
    assert giusta["u10_z2"] == pytest.approx(1.0, abs=0.02)
    assert giusta["u10_copertura_90"] == pytest.approx(0.90, abs=0.005)
    assert giusta["u10_crps_fisica"] == pytest.approx(4.0 / math.sqrt(math.pi), rel=1e-2)
    assert stretta["u10_z2"] == pytest.approx(4.0, abs=0.08)
    assert stretta["u10_copertura_90"] < 0.65
    assert stretta["u10_crps_fisica"] > giusta["u10_crps_fisica"]


def test_le_metriche_delle_nuvole_si_fermano_ai_limiti() -> None:
    """Cielo coperto previsto oltre 1 con poca incertezza: l'intervallo limitato lo contiene."""
    uno, media, stretta = torch.ones(10), torch.full((10,), 2.0), torch.full((10,), -4.0)
    limitate = gaussian_readable_metrics(media, stretta, uno, "tcc", 0.4, (-1.0, 1.0))
    assert "tcc_z2" not in limitate
    assert limitate["tcc_copertura_90"] == 1.0
    assert limitate["tcc_crps_fisica"] == pytest.approx(0.0, abs=1e-5)
    assert gaussian_readable_metrics(media, stretta, uno, "tcc", 0.4)["tcc_copertura_90"] == 0.0
