"""Contratti per CrossHair sulle funzioni pure a tipi semplici dell'ingestione.

Ogni funzione chiama quella del progetto: gli ``assert`` iniziali sono le precondizioni, gli altri
le postcondizioni che CrossHair cerca di smentire esplorando gli ingressi in modo simbolico. Non e'
raccolto da pytest (il nome non inizia per ``test_``); si lancia con:

    python -m crosshair check --analysis_kind=asserts --per_condition_timeout=20 \
        tests/contratti_crosshair.py
"""

from __future__ import annotations

from datetime import date

from dwf import slots
from dwf.data import meteotrentino, operational


def finestra_centrata(ora: int, finestra: int) -> None:
    assert 0 <= ora <= 23 and 1 <= finestra <= 24
    try:
        ore = slots.accumulation_hours(ora, finestra)
    except ValueError:
        return
    assert len(ore) == finestra
    assert ora in ore
    assert ore == list(range(ore[0], ore[0] + finestra))
    assert ore[0] >= 0 and ore[-1] <= 23


def ore_finestra_precedente(ora: int, finestra: int) -> None:
    assert 0 <= ora <= 23 and 1 <= finestra <= 24
    ore = slots.trailing_required_hours([ora], finestra)
    assert len(ore) == finestra
    assert ora in ore
    assert all(0 <= h <= 23 for h in ore)


def riferimento_diurno(scadenza: int, ingressi: int, al_giorno: int) -> None:
    assert 0 <= scadenza <= 200 and 1 <= ingressi <= 200 and 1 <= al_giorno <= 24
    try:
        indice = slots.diurnal_reference_index(scadenza, ingressi, al_giorno)
    except ValueError:
        return
    assert 0 <= indice < ingressi
    assert (ingressi + scadenza - indice) % al_giorno == 0
    assert indice + al_giorno >= ingressi


def numero_di_fold(n: int, train: int, val: int, test: int, gap: int, passo: int) -> None:
    assert 0 <= n <= 10**6 and train >= 0 and val >= 0 and test >= 0 and gap >= 0 and passo >= 1
    k = slots.max_rolling_folds(
        n,
        initial_train_slots=train,
        val_slots=val,
        test_slots=test,
        gap_slots=gap,
        step_slots=passo,
    )
    assert k >= 0
    if k:
        # L'ultimo fold finisce dentro il periodo, uno in piu' no.
        fine = train + (k - 1) * passo + 2 * gap + val + test
        assert fine <= n
        assert fine + passo > n


def passi_del_giorno(ore: list[int]) -> None:
    assert 1 <= len(ore) <= 8 and len(set(ore)) == len(ore) and all(0 <= h <= 23 for h in ore)
    passi = slots.expected_steps(ore)
    assert sum(passi) == 24
    assert all(p > 0 for p in passi)


def mese_letto(testo: str) -> None:
    try:
        _anno, mese = slots.parse_month(testo)
    except ValueError:
        return
    assert 1 <= mese <= 12
    assert testo.count("-") == 1


def mesi_fra(a_anno: int, a_mese: int, b_anno: int, b_mese: int) -> None:
    assert 1900 <= a_anno <= 2100 and 1900 <= b_anno <= 2100
    assert 1 <= a_mese <= 12 and 1 <= b_mese <= 12
    assert (a_anno, a_mese) <= (b_anno, b_mese)
    inizio, fine = date(a_anno, a_mese, 1), date(b_anno, b_mese, 1)
    mesi = slots.months_between(inizio, fine)
    assert len(mesi) == (b_anno - a_anno) * 12 + b_mese - a_mese + 1
    assert mesi[0] == (a_anno, a_mese) and mesi[-1] == (b_anno, b_mese)


def range_di_byte(offset: int, lunghezza: int) -> None:
    voce = operational.IndexEntry("2t", "sfc", 0, None, offset, lunghezza)
    try:
        inizio, fine = operational.byte_range(voce)
    except ValueError:
        assert offset < 0 or lunghezza <= 0
        return
    assert fine - inizio + 1 == lunghezza
    assert inizio == offset >= 0


def stream_della_corsa(anno: int, mese: int, giorno: int, ora: int) -> None:
    assert 2020 <= anno <= 2030 and 1 <= mese <= 12 and 1 <= giorno <= 28 and ora in (0, 6, 12, 18)
    stream = operational.stream_for_run(date(anno, mese, giorno), ora)
    if ora in (0, 12):
        assert stream == "oper"
    if date(anno, mese, giorno) >= operational.SCDA_TO_OPER_DATE:
        assert stream == "oper"


def numero_meteotrentino(testo: str) -> None:
    """Un campo del servizio non deve mai far fallire la lettura dell'intero archivio."""
    valore = meteotrentino._numero(testo)
    assert valore != valore or float(int(valore)) == valore
