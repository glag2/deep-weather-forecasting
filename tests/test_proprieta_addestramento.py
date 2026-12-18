"""Proprieta' dell'addestramento (Hypothesis): campioni ammessi, campionatore, perdite, bersagli.

Ogni proprieta' confronta il codice con un oracolo scritto in modo indipendente (cicli espliciti
invece delle maschere vettoriali) oppure verifica un'invarianza che deve valere per costruzione.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dwf.data import dataset
from dwf.data.dataset import ChiaveCampione, TargetSpec, WindowBatchSampler
from dwf.data.features import NormStats
from dwf.models import losses

FINITI = st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False, width=32)
# La prima chiamata a torch costa centinaia di ms: la scadenza di Hypothesis non ha senso qui.
SENZA_SCADENZA = settings(deadline=None)

# --------------------------------------------------------------------------- #
# Inizi dei campioni: nessuna finestra esce dal blocco, tocca slot mancanti o il periodo escluso
# --------------------------------------------------------------------------- #


@st.composite
def asse_con_blocchi(draw):
    n_slot = draw(st.integers(1, 60))
    utilizzabili = np.array(draw(st.lists(st.booleans(), min_size=n_slot, max_size=n_slot)))
    # Per lo piu' utilizzabili, come nello store vero: i buchi sono rari.
    utilizzabili |= np.array(draw(st.lists(st.booleans(), min_size=n_slot, max_size=n_slot)))
    con_escluso = draw(st.booleans())
    escluso = None
    if con_escluso:
        inizio = draw(st.integers(0, n_slot))
        fine = draw(st.integers(inizio, n_slot))
        escluso = np.zeros(n_slot, dtype=bool)
        escluso[inizio:fine] = True
    # Il blocco puo' uscire dall'asse: folds.parquet e' calcolato su un catalogo piu' lungo.
    inizio_blocco = draw(st.integers(0, n_slot + 3))
    fine_blocco = draw(st.integers(inizio_blocco, n_slot + 5))
    ingressi = draw(st.integers(1, 6))
    uscite = draw(st.integers(1, 6))
    return utilizzabili, escluso, (inizio_blocco, fine_blocco), ingressi, uscite


def _config_finta(ingressi: int, uscite: int) -> SimpleNamespace:
    return SimpleNamespace(windows=SimpleNamespace(input_slots=ingressi, output_slots=uscite))


def _con_asse(monkeypatch, utilizzabili, escluso, confini) -> None:
    monkeypatch.setattr(dataset, "usable_mask", lambda config: utilizzabili)
    monkeypatch.setattr(dataset, "holdout_mask", lambda config: escluso)
    monkeypatch.setattr(dataset, "split_bounds", lambda config, fold, split: confini)


@given(asse_con_blocchi())
def test_gli_inizi_sono_tutte_e_sole_le_finestre_ammesse(caso):
    utilizzabili, escluso, confini, ingressi, uscite = caso
    with pytest.MonkeyPatch.context() as monkeypatch:
        _con_asse(monkeypatch, utilizzabili, escluso, confini)
        inizi = dataset.sample_starts(_config_finta(ingressi, uscite), 0, "train")
    finestra = ingressi + uscite
    attesi = []
    for inizio in range(len(utilizzabili)):
        slot = range(inizio, inizio + finestra)
        if (
            slot[-1] < len(utilizzabili)
            and confini[0] <= inizio and slot[-1] < confini[1]
            and all(utilizzabili[s] for s in slot)
            and (escluso is None or not any(escluso[s] for s in slot))
        ):
            attesi.append(inizio)
    assert inizi == attesi


@given(asse_con_blocchi())
def test_le_finestre_del_periodo_escluso_vi_stanno_dentro_per_intero(caso):
    utilizzabili, escluso, confini, ingressi, uscite = caso
    assume(escluso is not None)
    with pytest.MonkeyPatch.context() as monkeypatch:
        _con_asse(monkeypatch, utilizzabili, escluso, confini)
        inizi = dataset.sample_starts(_config_finta(ingressi, uscite), 0, dataset.HOLDOUT_SPLIT)
    finestra = ingressi + uscite
    for inizio in inizi:
        assert escluso[inizio : inizio + finestra].all()
        assert utilizzabili[inizio : inizio + finestra].all()
        assert inizio + finestra <= len(utilizzabili)


@given(asse_con_blocchi(), st.integers(0, 60))
def test_addestramento_e_validazione_di_blocchi_disgiunti_non_condividono_slot(caso, taglio):
    """Due blocchi contigui `[a, t)` e `[t, b)`: nessuno slot e' in finestre di entrambi."""
    utilizzabili, escluso, (inizio, fine), ingressi, uscite = caso
    taglio = min(max(taglio, inizio), fine)
    finestra = ingressi + uscite
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(dataset, "usable_mask", lambda config: utilizzabili)
        monkeypatch.setattr(dataset, "holdout_mask", lambda config: escluso)
        monkeypatch.setattr(
            dataset, "split_bounds",
            lambda config, fold, split: (inizio, taglio) if split == "train" else (taglio, fine),
        )
        config = _config_finta(ingressi, uscite)
        addestramento = dataset.sample_starts(config, 0, "train")
        validazione = dataset.sample_starts(config, 0, "val")
    visti = {s for i in addestramento for s in range(i, i + finestra)}
    assert visti.isdisjoint({s for i in validazione for s in range(i, i + finestra)})


# --------------------------------------------------------------------------- #
# Campionatore a lotti
# --------------------------------------------------------------------------- #

PARAMETRI_CAMPIONATORE = st.fixed_dictionaries({
    "n_windows": st.integers(0, 12),
    "crops_per_window": st.integers(1, 5),
    "batch_size": st.integers(1, 8),
    "windows_per_batch": st.integers(1, 4),
    "window_block": st.integers(1, 4),
    "shuffle": st.booleans(),
    "seed": st.integers(0, 2**16),
})


@given(PARAMETRI_CAMPIONATORE)
def test_un_epoca_consegna_ogni_ritaglio_una_volta_sola(parametri):
    campionatore = WindowBatchSampler(**parametri)
    lotti = list(campionatore)
    assert len(lotti) == len(campionatore)
    conteggio = Counter(indice for lotto in lotti for indice in lotto)
    assert set(conteggio) == set(range(parametri["n_windows"] * parametri["crops_per_window"]))
    assert set(conteggio.values()) <= {1}
    for lotto in lotti:
        assert lotto
        assert len(lotto) <= max(parametri["batch_size"], parametri["windows_per_batch"])
        finestre = {indice // parametri["crops_per_window"] for indice in lotto}
        assert len(finestre) <= parametri["windows_per_batch"]


@given(PARAMETRI_CAMPIONATORE, st.integers(0, 15))
def test_saltare_lotti_riprende_esattamente_dove_si_era_rimasti(parametri, salto):
    completo = list(WindowBatchSampler(**parametri, chiavi=True))
    ripreso = WindowBatchSampler(**parametri, chiavi=True)
    ripreso.salta_lotti(salto)
    assert list(ripreso) == completo[salto:]
    # Il salto vale per un giro solo: il giro dopo e' di nuovo completo, con l'epoca avanzata.
    secondo = list(ripreso)
    assert len(secondo) == len(completo)
    assert all(chiave.epoca == 1 for lotto in secondo for chiave in lotto)


@given(PARAMETRI_CAMPIONATORE, st.integers(1, 6))
def test_il_tetto_ai_lotti_e_rispettato_e_le_chiavi_contano_le_estrazioni(parametri, tetto):
    campionatore = WindowBatchSampler(**parametri, max_batches=tetto, chiavi=True)
    lotti = list(campionatore)
    assert len(lotti) == len(campionatore) <= tetto
    for lotto in lotti:
        assert all(isinstance(chiave, ChiaveCampione) and chiave.epoca == 0 for chiave in lotto)
        assert all(chiave.estrazione == 0 for chiave in lotto)


def test_saltare_lotti_negativi_si_rifiuta():
    with pytest.raises(ValueError, match="negativi"):
        WindowBatchSampler(3, 2, 2).salta_lotti(-1)


# --------------------------------------------------------------------------- #
# Media mascherata e perdite
# --------------------------------------------------------------------------- #

FORME_PERDITA = st.tuples(
    st.integers(1, 3), st.integers(2, 4), st.integers(2, 5), st.integers(2, 5)
)


@st.composite
def valori_e_pesi(draw, forma=FORME_PERDITA):
    dimensioni = draw(forma)
    valori = draw(arrays(np.float32, dimensioni, elements=FINITI))
    pesi = draw(arrays(np.float32, dimensioni, elements=st.sampled_from([0.0, 0.25, 1.0, 2.0])))
    return torch.from_numpy(valori), torch.from_numpy(pesi)


@SENZA_SCADENZA
@given(valori_e_pesi())
def test_la_media_mascherata_e_la_media_pesata_o_zero(caso):
    valori, pesi = caso
    media = losses.masked_mean(valori, pesi)
    totale = float(pesi.double().sum())
    if totale < losses.MIN_VALID_POINTS:
        assert float(media) == 0.0
    else:
        atteso = float((valori.double() * pesi.double()).sum()) / totale
        assert float(media) == pytest.approx(atteso, rel=1e-4, abs=1e-4)


@SENZA_SCADENZA
@given(valori_e_pesi(), st.floats(-1e4, 1e4, allow_nan=False, width=32))
def test_i_punti_a_peso_zero_non_contano_ne_per_valore_ne_per_gradiente(caso, disturbo):
    valori, pesi = caso
    disturbati = torch.where(pesi == 0, torch.full_like(valori, disturbo), valori)
    assert float(losses.masked_mean(disturbati, pesi)) == pytest.approx(
        float(losses.masked_mean(valori, pesi)), rel=1e-5, abs=1e-5
    )
    foglia = valori.clone().requires_grad_(True)
    losses.masked_mean(foglia, pesi).backward()
    assert torch.isfinite(foglia.grad).all()
    assert (foglia.grad[pesi == 0] == 0).all()


@SENZA_SCADENZA
@given(arrays(np.float32, st.integers(1, 40), elements=st.floats(-200, 200, width=32)))
def test_il_limite_morbido_resta_nell_intervallo_e_cresce_sempre(valori):
    ingresso = torch.from_numpy(np.sort(valori)).requires_grad_(True)
    limitati = losses.soft_clamp(ingresso)
    assert (limitati >= losses.MIN_LOG_VAR).all() and (limitati <= losses.MAX_LOG_VAR).all()
    assert (limitati.diff() >= 0).all()
    limitati.sum().backward()
    assert (ingresso.grad >= 0).all() and torch.isfinite(ingresso.grad).all()


@SENZA_SCADENZA
@given(valori_e_pesi(), st.floats(-3.0, 3.0))
def test_la_verosimiglianza_gaussiana_e_minima_sulla_media_giusta(caso, log_var):
    bersaglio, pesi = caso
    assume(float(pesi.sum()) >= losses.MIN_VALID_POINTS)
    varianza = torch.full_like(bersaglio, log_var)
    giusta = losses.gaussian_nll(bersaglio, varianza, bersaglio, pesi)
    spostata = losses.gaussian_nll(bersaglio + 0.5, varianza, bersaglio, pesi)
    assert torch.isfinite(giusta) and float(giusta) < float(spostata)


@SENZA_SCADENZA
@given(valori_e_pesi(), st.floats(-20, 20, allow_nan=False, width=32))
def test_gradiente_spaziale_e_tendenza_ignorano_una_costante_additiva(caso, costante):
    previsto, pesi = caso
    vero = previsto * 0.5
    for perdita in (losses.spatial_gradient_loss, losses.temporal_tendency_loss):
        base = float(perdita(previsto, vero, pesi))
        assert float(perdita(previsto + costante, vero, pesi)) == pytest.approx(
            base, rel=1e-3, abs=1e-3
        )
        assert float(perdita(vero, vero, pesi)) == 0.0


@SENZA_SCADENZA
@given(valori_e_pesi())
def test_bilancio_idrico_e_bias_per_quota_sono_nulli_su_una_previsione_esatta(caso):
    valori, pesi = caso
    assert float(losses.water_budget_loss(valori, valori.clone(), pesi)) == 0.0
    quota = torch.arange(valori.shape[-2] * valori.shape[-1], dtype=torch.float32).reshape(
        valori.shape[-2:]
    )
    assert float(losses.elevation_bias_loss(valori, valori.clone(), quota, pesi)) == 0.0


@given(st.lists(st.integers(0, 23), min_size=1, max_size=6, unique=True).map(sorted),
       st.integers(2, 12), st.integers(0, 10))
def test_gli_intervalli_fra_scadenze_sono_positivi_e_un_giorno_ne_somma_24(ore, uscite, fase):
    intervalli = losses.slot_interval_hours(ore, uscite, fase)
    assert len(intervalli) == uscite - 1 and all(ore > 0 for ore in intervalli)
    giorno = losses.slot_interval_hours(ore, len(ore) + 1, fase)
    assert sum(giorno) == 24.0


# --------------------------------------------------------------------------- #
# Bersagli
# --------------------------------------------------------------------------- #

STATS_BERSAGLI = NormStats(
    mean={"t2m": 280.0, "tp": 0.0, "sf": 0.0},
    std={"t2m": 10.0, "tp": 1.0, "sf": 1.0},
    transform={"t2m": "identity", "tp": "log1p", "sf": "log1p"},
    scale={"t2m": 1.0, "tp": 1000.0, "sf": 1000.0},
    computed_on_split="train",
)
PIOGGIA = st.floats(0.0, float(np.float32(0.05)), allow_nan=False, width=32)


@st.composite
def finestra_di_uscita(draw):
    forma = (draw(st.integers(4, 9)), draw(st.integers(1, 4)), draw(st.integers(1, 4)))
    tp = draw(arrays(np.float32, forma, elements=PIOGGIA))
    quota_neve = draw(arrays(np.float32, forma, elements=st.floats(0.0, 1.25, width=32)))
    return {
        "t2m": draw(arrays(np.float32, forma, elements=st.floats(220, 320, width=32))),
        "tp": tp,
        "sf": tp * quota_neve,
    }


@SENZA_SCADENZA
@given(finestra_di_uscita(), st.floats(0.0, float(np.float32(0.002)), width=32))
def test_i_bersagli_sono_finiti_e_le_maschere_seguono_la_soglia(finestra, soglia):
    specifiche = (
        TargetSpec("t2m", "gaussian", None, None),
        TargetSpec("tp", "hurdle", float(soglia), None),
        TargetSpec("sf", "fraction_of", None, "tp", soglie_24h_mm=(1.0, 5.0), slot_per_giorno=4),
    )
    bersagli = dataset.build_targets(specifiche, finestra, STATS_BERSAGLI)
    for nome, tensore in bersagli.items():
        assert torch.isfinite(tensore).all(), nome
        assert tensore.shape == finestra["tp"].shape, nome
    piove = finestra["tp"] > np.float32(soglia)
    np.testing.assert_array_equal(bersagli["target_tp_occurrence"].numpy(), piove)
    np.testing.assert_array_equal(bersagli["mask_tp_amount"].numpy(), piove)
    np.testing.assert_array_equal(bersagli["mask_sf_fraction"].numpy(), piove)
    frazione = bersagli["target_sf_fraction"].numpy()
    assert ((frazione >= 0) & (frazione <= 1)).all() and (frazione[~piove] == 0).all()
    # Le prime tre scadenze non hanno 24 ore previste alle spalle: fuori dalla maschera.
    maschera = bersagli["mask_sf_soglie"].numpy()
    assert (maschera[:3] == 0).all() and (maschera[3:] == 1).all()
    # Una soglia piu' alta non puo' essere superata dove non lo e' quella piu' bassa.
    bassa, alta = bersagli["target_sf_soglia_0"].numpy(), bersagli["target_sf_soglia_1"].numpy()
    assert (alta <= bassa).all()


@settings(max_examples=30, deadline=None)
@given(finestra_di_uscita())
def test_la_temperatura_normalizzata_si_riporta_ai_kelvin(finestra):
    bersagli = dataset.build_targets(
        (TargetSpec("t2m", "gaussian", None, None),), finestra, STATS_BERSAGLI
    )
    np.testing.assert_allclose(
        STATS_BERSAGLI.denormalize("t2m", bersagli["target_t2m"].numpy()), finestra["t2m"],
        rtol=0, atol=1e-3,
    )
