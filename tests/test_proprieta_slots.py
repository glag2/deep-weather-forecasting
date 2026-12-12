"""Proprieta' dell'algebra degli slot (Hypothesis): asse dei tempi, finestre, fold."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from dwf import slots

ORE_SLOT = st.lists(st.integers(0, 23), min_size=1, max_size=6, unique=True).map(sorted)
DATE = st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31))


@st.composite
def istante_di_slot(draw, ore=ORE_SLOT):
    ore_slot = draw(ore)
    giorno = draw(DATE)
    return datetime(
        giorno.year, giorno.month, giorno.day, draw(st.sampled_from(ore_slot)), tzinfo=UTC
    ), ore_slot


@given(st.integers(1, 24))
def test_la_finestra_centrata_ha_ore_consecutive_e_contiene_lo_slot(finestra):
    scarti = slots.accumulation_offsets(finestra)
    assert len(scarti) == finestra
    assert scarti == list(range(scarti[0], scarti[0] + finestra))
    assert 0 in scarti


@given(st.integers(0, 23), st.integers(1, 24))
def test_le_ore_centrate_restano_nel_giorno_o_si_rifiutano(ora, finestra):
    try:
        ore = slots.accumulation_hours(ora, finestra)
    except ValueError:
        scarti = slots.accumulation_offsets(finestra)
        assert ora + scarti[0] < 0 or ora + scarti[-1] > 23
        return
    assert ore[0] >= 0 and ore[-1] <= 23 and ora in ore


@given(
    st.datetimes(min_value=datetime(1990, 1, 1), max_value=datetime(2040, 1, 1)), st.integers(1, 24)
)
def test_la_finestra_precedente_copre_le_ore_che_finiscono_sullo_slot(momento, finestra):
    momento = momento.replace(minute=0, second=0, microsecond=0, tzinfo=UTC)
    istanti = slots.trailing_accumulation_times(momento, finestra)
    assert len(istanti) == finestra and istanti[-1] == momento
    assert all(b - a == timedelta(hours=1) for a, b in itertools.pairwise(istanti))
    # Convenzione ERA5: l'ora H vale (H-1, H], quindi la somma copre (slot - finestra, slot].
    assert istanti[0] - timedelta(hours=1) == momento - timedelta(hours=finestra)


@given(ORE_SLOT, st.integers(1, 24))
def test_le_ore_da_scaricare_contengono_ogni_ora_di_ogni_finestra_precedente(ore, finestra):
    richieste = set(slots.trailing_required_hours(ore, finestra))
    for ora in ore:
        fine = datetime(2020, 6, 15, ora, tzinfo=UTC)
        assert {t.hour for t in slots.trailing_accumulation_times(fine, finestra)} <= richieste


@given(DATE, st.integers(0, 800))
def test_mesi_e_giorni_ricoprono_esattamente_l_intervallo(inizio, durata):
    fine = inizio + timedelta(days=durata)
    mesi = slots.months_between(inizio, fine)
    assert mesi[0] == (inizio.year, inizio.month) and mesi[-1] == (fine.year, fine.month)
    giorni = [date(y, m, d) for y, m in mesi for d in slots.days_for_month(y, m, inizio, fine)]
    assert giorni == [inizio + timedelta(days=k) for k in range((fine - inizio).days + 1)]


@given(DATE, st.integers(0, 60), ORE_SLOT)
def test_gli_slot_di_un_intervallo_sono_contigui_e_senza_buchi(inizio, durata, ore):
    fine = inizio + timedelta(days=durata)
    tempi = slots.slot_times_between(inizio, fine, ore)
    assert len(tempi) == (durata + 1) * len(ore)
    assert all(a < b for a, b in itertools.pairwise(tempi))
    assert slots.find_gaps(tempi, ore) == []


@given(DATE, st.integers(2, 40), ORE_SLOT, st.data())
def test_un_buco_si_vede_sempre(inizio, durata, ore, dati):
    tempi = slots.slot_times_between(inizio, inizio + timedelta(days=durata), ore)
    tolto = dati.draw(st.integers(1, len(tempi) - 2))
    buchi = slots.find_gaps(tempi[:tolto] + tempi[tolto + 1 :], ore)
    assert buchi == [(tempi[tolto - 1], tempi[tolto + 1])]


@given(istante_di_slot(), st.integers(0, 50), st.integers(0, 50))
def test_avanzare_di_a_poi_b_e_avanzare_di_a_piu_b(partenza, a, b):
    momento, ore = partenza
    passo_a = slots.advance_slots(momento, a, ore)
    assert slots.advance_slots(passo_a, b, ore) == slots.advance_slots(momento, a + b, ore)
    assert passo_a.hour in ore and passo_a >= momento


@given(istante_di_slot(), st.integers(0, 30))
def test_avanzare_di_giorni_interi_conserva_l_ora(partenza, giorni):
    momento, ore = partenza
    assert slots.advance_slots(momento, giorni * len(ore), ore) == momento + timedelta(days=giorni)


@given(istante_di_slot(), st.integers(1, 40))
def test_avanzare_coincide_con_l_asse_degli_slot(partenza, passi):
    momento, ore = partenza
    asse = slots.slot_times_between(momento.date(), momento.date() + timedelta(days=45), ore)
    assert slots.advance_slots(momento, passi, ore) == asse[asse.index(momento) + passi]


@given(st.integers(0, 40), st.integers(1, 60), st.integers(1, 8))
def test_il_riferimento_diurno_e_l_ultima_osservazione_alla_stessa_ora(
    scadenza, ingressi, al_giorno
):
    try:
        indice = slots.diurnal_reference_index(scadenza, ingressi, al_giorno)
    except ValueError:
        # Rifiutato solo se la finestra osservata non arriva indietro di un giorno intero.
        assert ingressi + scadenza - (-(-(scadenza + 1) // al_giorno)) * al_giorno < 0
        return
    bersaglio = ingressi + scadenza
    assert 0 <= indice < ingressi, "il riferimento cadrebbe nel futuro"
    assert (bersaglio - indice) % al_giorno == 0
    assert indice + al_giorno >= ingressi, "esiste un'osservazione piu' recente alla stessa ora"


def _controlla_layout(layout: slots.SplitLayout) -> None:
    finestra = layout.total_window
    blocchi = [layout.bounds[nome] for nome in slots.SPLIT_NAMES]
    for (_, fine), (inizio, _) in itertools.pairwise(blocchi):
        assert fine <= inizio, "blocchi sovrapposti o fuori ordine"
    for nome, (inizio, fine) in layout.bounds.items():
        partenze = layout.sample_starts[nome]
        assert partenze, nome
        assert min(partenze) >= inizio and max(partenze) + finestra <= fine


@given(
    st.integers(30, 3000),
    st.floats(0.3, 0.8),
    st.floats(0.05, 0.3),
    st.integers(0, 20),
    st.integers(1, 12),
    st.integers(1, 12),
)
def test_lo_split_unico_non_mescola_i_blocchi(
    n, frazione_train, frazione_val, gap, ingressi, uscite
):
    try:
        layout = slots.build_split_layout(
            n,
            train_fraction=frazione_train,
            val_fraction=frazione_val,
            gap_slots=gap,
            input_slots=ingressi,
            output_slots=uscite,
        )
    except ValueError:
        return
    _controlla_layout(layout)
    assert layout.bounds["val"][0] - layout.bounds["train"][1] == gap
    assert layout.bounds["test"][0] - layout.bounds["val"][1] == gap
    etichette = slots.split_labels(n, layout)
    assert (etichette == "train").sum() == layout.bounds["train"][1]


@given(
    st.integers(100, 5000),
    st.integers(20, 400),
    st.integers(10, 200),
    st.integers(10, 200),
    st.integers(0, 30),
    st.integers(1, 300),
    st.integers(1, 10),
    st.integers(1, 10),
    st.booleans(),
)
def test_i_fold_mobili_restano_cronologici_e_avanzano_del_passo(
    n, train, val, test, gap, passo, ingressi, uscite, espansivo
):
    assume(val >= ingressi + uscite and test >= ingressi + uscite and train >= ingressi + uscite)
    try:
        fold = slots.build_rolling_folds(
            n,
            initial_train_slots=train,
            val_slots=val,
            test_slots=test,
            gap_slots=gap,
            step_slots=passo,
            input_slots=ingressi,
            output_slots=uscite,
            expanding=espansivo,
        )
    except ValueError:
        assert (
            slots.max_rolling_folds(
                n,
                initial_train_slots=train,
                val_slots=val,
                test_slots=test,
                gap_slots=gap,
                step_slots=passo,
            )
            == 0
        )
        return
    assert len(fold) == slots.max_rolling_folds(
        n,
        initial_train_slots=train,
        val_slots=val,
        test_slots=test,
        gap_slots=gap,
        step_slots=passo,
    )
    for numero, layout in enumerate(fold):
        _controlla_layout(layout)
        assert layout.bounds["test"][1] <= n
        assert layout.bounds["train"][0] == (0 if espansivo else numero * passo)
    for prima, dopo in itertools.pairwise(fold):
        assert dopo.bounds["test"][0] - prima.bounds["test"][0] == passo


@given(st.integers(0, 500))
def test_spostare_un_layout_sposta_ogni_campione(scarto):
    base = slots.build_split_layout(
        500, train_fraction=0.6, val_fraction=0.2, gap_slots=4, input_slots=4, output_slots=4
    )
    spostato = slots.shift_layout(base, scarto)
    for nome in slots.SPLIT_NAMES:
        assert spostato.sample_starts[nome] == tuple(p + scarto for p in base.sample_starts[nome])


@given(st.lists(istante_di_slot(st.just([0, 6, 12, 18])), min_size=1, max_size=20))
def test_la_codifica_del_tempo_sta_sul_cerchio(campioni):
    codifica = slots.time_encoding([m for m, _ in campioni], [0, 6, 12, 18])
    assert codifica.shape == (len(campioni), 4)
    np.testing.assert_allclose(codifica[:, 0] ** 2 + codifica[:, 1] ** 2, 1, atol=1e-6)
    np.testing.assert_allclose(codifica[:, 2] ** 2 + codifica[:, 3] ** 2, 1, atol=1e-6)


@given(st.integers(1, 9999), st.integers(1, 12))
def test_il_mese_si_rilegge_uguale(anno, mese):
    assert slots.parse_month(f"{anno:04d}-{mese:02d}") == (anno, mese)


@given(st.text(max_size=12))
def test_un_mese_scritto_male_si_rifiuta_con_valueerror(testo):
    try:
        anno, mese = slots.parse_month(testo)
    except ValueError:
        return
    assert 1 <= mese <= 12
    parti = testo.split("-")
    assert len(parti) == 2 and int(parti[0]) == anno


def test_lo_slot_fuori_dalle_ore_configurate_si_rifiuta():
    with pytest.raises(ValueError):
        slots.slot_of_day(datetime(2020, 1, 1, 7, tzinfo=UTC), [0, 6, 12, 18])
