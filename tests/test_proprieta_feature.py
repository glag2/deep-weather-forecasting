"""Proprieta' di trasformazioni, normalizzazione e statistiche delle feature (Hypothesis)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dwf.data import features
from dwf.data.features import NormStats, SlotReader

FORME = st.tuples(st.integers(1, 6), st.integers(1, 5), st.integers(1, 5))
NON_NEGATIVI = st.floats(0.0, 0.5, allow_nan=False, width=32)
SCALE = st.sampled_from([1.0, 10.0, 1000.0])


@given(arrays(np.float32, FORME, elements=NON_NEGATIVI), SCALE)
def test_log1p_si_inverte(valori, scala):
    trasformati = features.apply_transform(valori.copy(), "log1p", scala)
    np.testing.assert_allclose(
        features.invert_transform(trasformati, "log1p", scala), valori, rtol=1e-4, atol=1e-6
    )


@given(
    arrays(np.float32, FORME, elements=st.floats(-0.0009765625, 0.5, allow_nan=False, width=32)),
    SCALE,
)
def test_log1p_non_tocca_l_ingresso_e_taglia_i_negativi(valori, scala):
    originale = valori.copy()
    trasformati = features.apply_transform(valori, "log1p", scala)
    np.testing.assert_array_equal(valori, originale)
    assert (trasformati >= 0).all()


@st.composite
def statistiche(draw):
    trasformazione = draw(st.sampled_from(["identity", "log1p"]))
    return NormStats(
        mean={"v": draw(st.floats(-10, 10))},
        std={"v": draw(st.floats(0.1, 10))},
        transform={"v": trasformazione},
        scale={"v": draw(SCALE) if trasformazione == "log1p" else 1.0},
        computed_on_split="train",
    )


@given(statistiche(), arrays(np.float32, FORME, elements=NON_NEGATIVI))
def test_normalizzare_non_modifica_l_ingresso_e_si_inverte(stats, valori):
    originale = valori.copy()
    normalizzati = stats.normalize("v", valori)
    np.testing.assert_array_equal(valori, originale)
    assert normalizzati is not valori
    np.testing.assert_allclose(stats.denormalize("v", normalizzati), valori, rtol=1e-3, atol=1e-5)


@given(statistiche())
def test_le_statistiche_tornano_uguali_dalla_tabella(stats):
    riletto = NormStats.from_table(stats.to_table())
    assert riletto.mean == stats.mean and riletto.std == stats.std
    assert riletto.transform == stats.transform and riletto.scale == stats.scale


@settings(max_examples=60, deadline=None)
@given(
    st.integers(4, 40),
    st.floats(-1e5, 1e5),
    st.floats(1.0, 50.0),
    st.integers(1, 9),
    st.data(),
)
def test_le_statistiche_a_blocchi_sono_quelle_dei_soli_slot_di_train(
    n, centro, ampiezza, blocco, dati
):
    generatore = np.random.default_rng(dati.draw(st.integers(0, 2**32 - 1)))
    campo = (centro + ampiezza * generatore.standard_normal((n, 4, 5))).astype(np.float32)
    buchi = generatore.random(campo.shape) < 0.1
    campo[buchi] = np.nan
    train = sorted(dati.draw(st.sets(st.integers(0, n - 1), min_size=2, max_size=n)))
    # Un valore enorme fuori dal train non deve entrare nelle statistiche.
    fuori = [k for k in range(n) if k not in train]
    if fuori:
        campo[fuori[0]] = 1e9
    stats = features.compute_norm_stats(
        SlotReader({"msl_prova": campo}), ["msl_prova"], train, batch_slots=blocco
    )
    usati = campo[train].astype(np.float64)
    usati = usati[np.isfinite(usati)]
    if usati.size == 0:
        return
    assert abs(stats.mean["msl_prova"] - usati.mean()) <= 1e-6 * max(1.0, abs(usati.mean()))
    attesa = max(usati.std(), features.MIN_STD)
    assert abs(stats.std["msl_prova"] - attesa) <= 1e-3 * attesa


@given(
    arrays(np.float32, FORME, elements=st.floats(-60, 60, allow_nan=False, width=32)),
    arrays(np.float32, FORME, elements=st.floats(-60, 60, allow_nan=False, width=32)),
)
def test_la_velocita_del_vento_e_la_norma_delle_componenti(u, v):
    if u.shape != v.shape:
        v = np.resize(v, u.shape)
    velocita = features.wind_speed(u, v)
    assert (velocita >= 0).all()
    np.testing.assert_allclose(
        velocita, np.sqrt(u.astype(np.float64) ** 2 + v**2), rtol=1e-5, atol=1e-5
    )


@given(st.lists(st.integers(0, 9), min_size=1, max_size=12))
def test_un_campo_statico_si_replica_su_ogni_slot_richiesto(indici):
    statico = np.arange(12, dtype=np.float32).reshape(3, 4)
    dinamico = np.zeros((10, 3, 4), dtype=np.float32)
    letti = SlotReader({"statico": statico, "d": dinamico}).read_slots(indici, ["statico"])
    assert letti["statico"].shape == (len(indici), 3, 4)
    assert all(np.array_equal(fetta, statico) for fetta in letti["statico"])


from dwf.data import inca  # noqa: E402

LIMITI_INCA = {
    "t2m": (-40, 40),
    "td2m": (-50, 30),
    "u10": (-40, 40),
    "v10": (-40, 40),
    "tp6": (0, 200),
}


@given(st.sampled_from(sorted(inca.NORMALIZZAZIONE_INCA)), st.data())
def test_la_normalizzazione_inca_si_inverte_e_lascia_i_nan(nome, dati):
    basso, alto = LIMITI_INCA[nome]
    valori = dati.draw(
        arrays(
            np.float32,
            st.integers(1, 20),
            elements=st.floats(basso, alto, allow_nan=False, width=32),
        )
    )
    valori[dati.draw(arrays(bool, valori.shape))] = np.nan
    variabile, _ = inca.NORMALIZZAZIONE_INCA[nome]
    trasformazione, scala = features.transform_of(variabile)
    stats = NormStats(
        {variabile: 0.3}, {variabile: 2.0}, {variabile: trasformazione}, {variabile: scala}, "train"
    )
    originale = valori.copy()
    normalizzati = inca.normalizza_inca(nome, valori, stats)
    np.testing.assert_array_equal(valori, originale)
    np.testing.assert_array_equal(np.isnan(normalizzati), np.isnan(valori))
    np.testing.assert_allclose(
        inca.denormalizza_inca(nome, normalizzati, stats), valori, rtol=2e-3, atol=2e-3
    )
