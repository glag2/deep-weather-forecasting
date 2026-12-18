"""Contratti per CrossHair sulle funzioni pure dell'ingestione: slot, fold, byte, stream, cumulate.

Regole seguite in tutto il file:

- Le precondizioni (``assert`` iniziali) fissano solo cio' che il chiamante non puo' violare,
  per esempio un'ora fra 0 e 23. Non restringono mai il dominio oltre quello reale.
- Dove la funzione deve sollevare, il contratto verifica che lo faccia se e solo se il caso
  e' davvero fuori dal dominio: un ``ValueError`` inatteso e' un controesempio, cosi' come
  qualunque altra eccezione.
- Le postcondizioni sono scritte indipendentemente dall'implementazione quando possibile (per
  esempio "il fold successivo non entra" invece di ricalcolare la formula), oppure verificano la
  stessa grandezza con un percorso diverso (per esempio le ore da ``datetime`` invece che da
  aritmetica modulare).

Non e' raccolto da pytest (il nome non inizia per ``test_``). Si lancia con PYTHONPATH=src:

    python -m crosshair check --analysis_kind=asserts --per_condition_timeout=20 \
        --per_path_timeout=4 tests/contratti_crosshair.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import numpy as np

from dwf import slots
from dwf.data import meteotrentino, operational
from dwf.data.dataset import WindowBatchSampler
from dwf.data.operational import IndexEntry
from dwf.models.losses import slot_interval_hours

# Data di partenza dei contratti sul calendario: copre anche la data di passaggio agli stream.
DATA_BASE = date(2020, 1, 1)


def solleva(chiamata: Callable[[], object]) -> bool:
    """Vero se la chiamata solleva ``ValueError``; ogni altra eccezione non viene catturata."""
    try:
        chiamata()
    except ValueError:
        return True
    return False


def _ore_valide(ore: list[int]) -> bool:
    return all(0 <= ora <= 23 for ora in ore) and len(set(ore)) == len(ore)


# --------------------------------------------------------------------------- #
# Finestre di accumulo
# --------------------------------------------------------------------------- #


def offset_finestra(finestra: int) -> None:
    """``accumulation_offsets``: ``finestra`` scarti consecutivi, centrati sullo slot."""
    assert isinstance(finestra, int)
    if not 1 <= finestra <= 24:
        assert solleva(lambda: slots.accumulation_offsets(finestra))
        return
    scarti = slots.accumulation_offsets(finestra)
    assert len(scarti) == finestra
    assert scarti == list(range(scarti[0], scarti[0] + finestra))
    assert 0 in scarti
    # Finestra dispari: scarti simmetrici, somma 0. Pari: il centro cade fra due ore, somma 1.
    assert scarti[0] + scarti[-1] == (0 if finestra % 2 else 1)


def ore_centrate(ora: int, finestra: int) -> None:
    """``accumulation_hours``: finestra centrata, con errore esatto quando sconfina dal giorno."""
    assert isinstance(ora, int) and isinstance(finestra, int)
    valida = 0 <= ora <= 23 and 1 <= finestra <= 24
    if not valida:
        assert solleva(lambda: slots.accumulation_hours(ora, finestra))
        return
    inizio = ora - (finestra - 1) // 2 if finestra % 2 else ora - finestra // 2 + 1
    if inizio < 0 or inizio + finestra - 1 > 23:
        assert solleva(lambda: slots.accumulation_hours(ora, finestra))
        return
    assert slots.accumulation_hours(ora, finestra) == list(range(inizio, inizio + finestra))


def copertura_ore(ore: list[int], finestra: int) -> None:
    """``accumulation_coverage`` e ``required_hours`` coerenti con le finestre dei singoli slot."""
    assert _ore_valide(ore)
    if any(solleva(lambda ora=ora: slots.accumulation_hours(ora, finestra)) for ora in ore):
        assert solleva(lambda: slots.accumulation_coverage(ore, finestra))
        return
    coperte_ore: set[int] = set()
    totale = 0
    for ora in ore:
        ore_finestra = slots.accumulation_hours(ora, finestra)
        coperte_ore.update(ore_finestra)
        totale += len(ore_finestra)
    coperte, ridondanti = slots.accumulation_coverage(ore, finestra)
    assert coperte == len(coperte_ore) == len(slots.required_hours(ore, finestra))
    assert ridondanti == totale - coperte


def ore_precedenti(ore: list[int], finestra: int) -> None:
    """``trailing_required_hours``: ore da scaricare per le finestre che finiscono sugli slot.

    Il controllo usa ``trailing_accumulation_times``, che lavora su ``datetime`` e attraversa
    la mezzanotte: un percorso diverso dall'aritmetica modulare della funzione.
    """
    assert all(0 <= ora <= 23 for ora in ore)
    if not 1 <= finestra <= 24:
        assert solleva(lambda: slots.trailing_required_hours(ore, finestra))
        return
    risultato = slots.trailing_required_hours(ore, finestra)
    atteso = {(ora - scarto) % 24 for ora in ore for scarto in range(finestra)}
    per_datetime = {
        istante.hour
        for ora in ore
        for istante in slots.trailing_accumulation_times(
            datetime(2025, 1, 1, ora, tzinfo=UTC), finestra
        )
    }
    assert set(risultato) == atteso == per_datetime
    assert risultato == sorted(atteso)


# --------------------------------------------------------------------------- #
# Riferimento diurno
# --------------------------------------------------------------------------- #


def riferimento_diurno(scadenza: int, ingressi: int, al_giorno: int) -> None:
    """``diurnal_reference_index``: l'ultima osservazione alla stessa ora, mai nel futuro.

    L'indice atteso e' il piu' grande ``i < ingressi`` congruente al bersaglio modulo
    ``al_giorno``: calcolato qui in forma chiusa, senza la formula della funzione.
    """
    assert isinstance(scadenza, int) and isinstance(ingressi, int) and isinstance(al_giorno, int)
    if scadenza < 0 or al_giorno <= 0:
        assert solleva(lambda: slots.diurnal_reference_index(scadenza, ingressi, al_giorno))
        return
    bersaglio = ingressi + scadenza
    atteso = (ingressi - 1) - ((ingressi - 1 - bersaglio) % al_giorno)
    if atteso < 0:
        assert solleva(lambda: slots.diurnal_reference_index(scadenza, ingressi, al_giorno))
        return
    indice = slots.diurnal_reference_index(scadenza, ingressi, al_giorno)
    assert indice == atteso
    assert 0 <= indice < ingressi
    assert (bersaglio - indice) % al_giorno == 0
    assert indice + al_giorno >= ingressi


# --------------------------------------------------------------------------- #
# Fold a finestra mobile
# --------------------------------------------------------------------------- #


def numero_di_fold(
    n: int, train: int, val: int, test: int, gap: int, passo: int
) -> None:
    """``max_rolling_folds`` e' il massimo: il fold di indice ``k-1`` entra, quello di indice ``k``
    no, anche quando nessun fold entra (``k == 0``)."""
    assert train >= 0 and val >= 0 and test >= 0 and gap >= 0
    kwargs = {
        "initial_train_slots": train,
        "val_slots": val,
        "test_slots": test,
        "gap_slots": gap,
        "step_slots": passo,
    }
    if passo <= 0:
        assert solleva(lambda: slots.max_rolling_folds(n, **kwargs))
        return
    k = slots.max_rolling_folds(n, **kwargs)
    assert k >= 0
    orizzonte = 2 * gap + val + test
    if k > 0:
        assert train + (k - 1) * passo + orizzonte <= n
    assert train + k * passo + orizzonte > n


def fold_costruiti(
    n: int,
    train: int,
    val: int,
    test: int,
    gap: int,
    passo: int,
    ingresso: int,
    uscita: int,
) -> None:
    """``build_rolling_folds``: solleva se e solo se nessun fold entra o un blocco e' troppo corto
    per un campione; altrimenti ogni fold rispetta ordine, gap e confini dei campioni."""
    assert train >= 0 and val >= 0 and test >= 0 and gap >= 0 and passo >= 1
    assert ingresso >= 1 and uscita >= 1
    finestra = ingresso + uscita
    k = slots.max_rolling_folds(
        n,
        initial_train_slots=train,
        val_slots=val,
        test_slots=test,
        gap_slots=gap,
        step_slots=passo,
    )
    # Con finestra espansa il blocco di train del primo fold e' il piu' corto: ha lunghezza `train`.
    if k == 0 or min(train, val, test) < finestra:
        assert solleva(
            lambda: slots.build_rolling_folds(
                n,
                initial_train_slots=train,
                val_slots=val,
                test_slots=test,
                gap_slots=gap,
                step_slots=passo,
                input_slots=ingresso,
                output_slots=uscita,
            )
        )
        return
    pieghe = slots.build_rolling_folds(
        n,
        initial_train_slots=train,
        val_slots=val,
        test_slots=test,
        gap_slots=gap,
        step_slots=passo,
        input_slots=ingresso,
        output_slots=uscita,
    )
    assert len(pieghe) == k
    for indice, piega in enumerate(pieghe):
        fine_train = train + indice * passo
        inizio_val, fine_val = piega.bounds["val"]
        inizio_test, fine_test = piega.bounds["test"]
        assert piega.bounds["train"] == (0, fine_train)
        assert fine_train + gap == inizio_val
        assert fine_val + gap == inizio_test
        assert fine_test <= n
        for nome, (inizio, fine) in piega.bounds.items():
            campioni = piega.sample_starts[nome]
            assert campioni
            assert campioni[0] >= inizio
            assert campioni[-1] + finestra <= fine


# --------------------------------------------------------------------------- #
# Sequenze di slot
# --------------------------------------------------------------------------- #


def passi_del_giorno(ore: list[int]) -> None:
    """``expected_steps``: distanze fra slot consecutivi, chiudendo il giro sul giorno dopo."""
    assert 1 <= len(ore) <= 24 and _ore_valide(ore)
    passi = slots.expected_steps(ore)
    ordinate = sorted(ore)
    successive = [*ordinate[1:], ordinate[0] + 24]
    attesi = [b - a for a, b in zip(ordinate, successive, strict=True)]
    assert passi == attesi
    assert sum(passi) == 24
    assert all(passo > 0 for passo in passi)


def slot_del_giorno(ora: int, ore: list[int]) -> None:
    """``slot_of_day``: posizione dello slot, o errore se l'ora non e' uno slot configurato."""
    assert 0 <= ora <= 23 and len(ore) >= 1 and _ore_valide(ore)
    if ora in ore:
        istante = datetime(2025, 1, 1, ora, tzinfo=UTC)
        assert slots.slot_of_day(istante, ore) == sorted(ore).index(ora)
    else:
        # Il ramo d'errore formatta l'istante con isoformat(): con un fuso orario simbolico
        # CrossHair non sa eseguire il calcolo dell'offset. L'esito non dipende dal fuso.
        assert solleva(lambda: slots.slot_of_day(datetime(2025, 1, 1, ora), ore))


def avanzamento_slot(ore: list[int], indice: int, giorni: int, passi: int) -> None:
    """``advance_slots``: avanzare di ``passi`` slot somma le distanze reali fra gli slot.

    Gli slot non sono equidistanti, quindi il risultato si verifica sommando le distanze
    di ciascun passo, non moltiplicando per una durata media.
    """
    assert len(ore) >= 1 and _ore_valide(ore)
    assert indice >= 0 and 0 <= giorni <= 3000 and 0 <= passi <= 10**5
    ordinate = sorted(ore)
    ora = ordinate[indice % len(ordinate)]
    momento = datetime(2025, 1, 1, ora, tzinfo=UTC) + timedelta(days=giorni)
    risultato = slots.advance_slots(momento, passi, ore)

    n_slot = len(ordinate)
    distanze = slots.expected_steps(ordinate)
    posizione = slots.slot_of_day(momento, ore)
    cicli, resto = divmod(passi, n_slot)  # un giro completo di slot dura esattamente 24 ore
    ore_percorse = cicli * 24 + sum(distanze[(posizione + i) % n_slot] for i in range(resto))
    assert risultato == momento + timedelta(hours=ore_percorse)
    assert slots.slot_of_day(risultato, ore) == (posizione + passi) % n_slot

    meta = passi // 2
    assert slots.advance_slots(slots.advance_slots(momento, meta, ore), passi - meta, ore) == (
        risultato
    )


def serie_senza_buchi(offset: int, durata: int, ore: list[int]) -> None:
    """``slot_times_between`` e ``days_for_month``: la serie copre ogni slot dell'intervallo."""
    assert 0 <= offset <= 3000 and 0 <= durata <= 400
    assert len(ore) >= 1 and _ore_valide(ore)
    inizio = DATA_BASE + timedelta(days=offset)
    fine = inizio + timedelta(days=durata)
    mesi = slots.months_between(inizio, fine)
    giorni = sum(len(slots.days_for_month(anno, mese, inizio, fine)) for anno, mese in mesi)
    assert giorni == durata + 1
    tempi = slots.slot_times_between(inizio, fine, ore)
    assert len(tempi) == (durata + 1) * len(ore)
    assert all(inizio <= istante.date() <= fine for istante in tempi)
    assert slots.find_gaps(tempi, ore) == []


def buco_nella_serie(offset: int, durata: int, ore: list[int], indice: int) -> None:
    """``find_gaps``: togliere uno slot interno produce esattamente una coppia di buco."""
    assert 0 <= offset <= 3000 and 1 <= durata <= 400
    assert len(ore) >= 2 and _ore_valide(ore) and indice >= 0
    inizio = DATA_BASE + timedelta(days=offset)
    tempi = slots.slot_times_between(inizio, inizio + timedelta(days=durata), ore)
    i = indice % (len(tempi) - 2) + 1  # slot interno: ha un precedente e un successivo
    senza = tempi[:i] + tempi[i + 1 :]
    assert slots.find_gaps(senza, ore) == [(tempi[i - 1], tempi[i + 1])]


def codifica_tempo(offset: int, ore: list[int]) -> None:
    """``time_encoding``: seno e coseno su cerchio unitario, con il ciclo giornaliero sugli slot."""
    assert 0 <= offset <= 3000
    assert len(ore) >= 1 and _ore_valide(ore)
    tempi = [datetime(2025, 1, 1, ora, tzinfo=UTC) + timedelta(days=offset) for ora in ore]
    codifica = slots.time_encoding(tempi, ore)
    assert codifica.shape == (len(tempi), 4)
    assert np.allclose(codifica[:, 0] ** 2 + codifica[:, 1] ** 2, 1.0, atol=1e-5)
    assert np.allclose(codifica[:, 2] ** 2 + codifica[:, 3] ** 2, 1.0, atol=1e-5)
    for riga, istante in enumerate(tempi):
        posizione = slots.slot_of_day(istante, ore)
        atteso = math.sin(2 * math.pi * posizione / len(ore))
        assert math.isclose(codifica[riga, 2], atteso, abs_tol=1e-5)


# --------------------------------------------------------------------------- #
# Mesi
# --------------------------------------------------------------------------- #


def _mese_accettato(testo: str) -> bool:
    """Specifica di ``YYYY-MM``: due parti, anno e mese interi, mese fra 1 e 12."""
    parti = testo.split("-")
    if len(parti) != 2:
        return False
    try:
        int(parti[0])
        mese = int(parti[1])
    except ValueError:
        return False
    return 1 <= mese <= 12


def mese_letto(testo: str) -> None:
    """``parse_month``: accetta esattamente le stringhe della specifica, ed errore altrimenti."""
    assert isinstance(testo, str)
    if not _mese_accettato(testo):
        assert solleva(lambda: slots.parse_month(testo))
        return
    _anno, mese = slots.parse_month(testo)
    assert 1 <= mese <= 12
    assert testo.count("-") == 1


def mese_di_andata_e_ritorno(anno: int, mese: int) -> None:
    """Un mese scritto come ``YYYY-MM`` si rilegge identico."""
    assert 0 <= anno <= 9999 and 1 <= mese <= 12
    assert slots.parse_month(f"{anno:04d}-{mese:02d}") == (anno, mese)


def mesi_fra(a_anno: int, a_mese: int, b_anno: int, b_mese: int) -> None:
    """``months_between``: tutti i mesi, estremi inclusi, senza salti ne' ripetizioni."""
    assert 1 <= a_anno <= 9999 and 1 <= b_anno <= 9999
    assert 1 <= a_mese <= 12 and 1 <= b_mese <= 12
    assert (a_anno, a_mese) <= (b_anno, b_mese)
    mesi = slots.months_between(date(a_anno, a_mese, 1), date(b_anno, b_mese, 1))
    primo = a_anno * 12 + a_mese - 1
    ultimo = b_anno * 12 + b_mese - 1
    assert len(mesi) == ultimo - primo + 1
    assert mesi[0] == (a_anno, a_mese)
    assert mesi[-1] == (b_anno, b_mese)
    centro = len(mesi) // 2
    assert mesi[centro] == ((primo + centro) // 12, (primo + centro) % 12 + 1)


# --------------------------------------------------------------------------- #
# Indice GRIB, stream e cumulate
# --------------------------------------------------------------------------- #


def intervallo_byte(offset: int, lunghezza: int) -> None:
    """``byte_range``: solleva se e solo se offset o lunghezza non sono validi."""
    assert isinstance(offset, int) and isinstance(lunghezza, int)
    voce = IndexEntry("2t", "sfc", 0, None, offset, lunghezza)
    if offset < 0 or lunghezza <= 0:
        assert solleva(lambda: operational.byte_range(voce))
        return
    inizio, fine = operational.byte_range(voce)
    assert inizio == offset
    assert fine == offset + lunghezza - 1
    assert fine - inizio + 1 == lunghezza


def stream_della_corsa(giorni: int, ora: int) -> None:
    """``stream_for_run``: ``scda`` solo per le corse 06 e 18 prima della data di passaggio."""
    assert 0 <= giorni <= 3000 and 0 <= ora <= 23
    data = DATA_BASE + timedelta(days=giorni)
    stream = operational.stream_for_run(data, ora)
    assert stream in ("oper", "scda")
    scda = ora in (6, 18) and data < operational.SCDA_TO_OPER_DATE
    assert (stream == "scda") == scda


def incremento_cumulato(precedente: float, corrente: float) -> None:
    """``cumulative_increment``: differenza fra cumulati finiti; cumulato decrescente non valido.

    Il caso NaN non e' qui: i cumulati mancanti arrivano come NaN e la funzione non li
    distingue, scelta da verificare a valle, non un contratto da fissare.
    """
    assert math.isfinite(precedente) and math.isfinite(corrente)
    if corrente < precedente:
        assert solleva(lambda: operational.cumulative_increment(precedente, corrente))
        return
    incremento = operational.cumulative_increment(precedente, corrente)
    assert incremento == corrente - precedente
    assert incremento >= 0.0


def passi_previsione(passi: list[int]) -> None:
    """``forecast_steps`` e ``has_hourly_forecast_steps``: solo i messaggi di superficie contano."""
    assert all(0 <= passo <= 40 for passo in passi)
    unici = set(passi)
    voci = tuple(IndexEntry("tp", "sfc", passo, None, 0, 1) for passo in passi)
    # Un messaggio a livelli di pressione con passo 99 non deve comparire fra i passi di superficie.
    voci += (IndexEntry("tp", "pl", 99, 500, 0, 1),)
    assert operational.forecast_steps(voci, "tp") == tuple(sorted(unici))
    assert operational.has_hourly_forecast_steps(voci, "tp") == any(
        passo + 1 in unici for passo in unici
    )


# --------------------------------------------------------------------------- #
# Archivio Meteotrentino
# --------------------------------------------------------------------------- #


def numero_meteotrentino(testo: str | None) -> None:
    """``_numero``: un intero con eventuale segno unico si legge, qualunque altro campo diventa NaN.

    Non solleva mai: un solo campo malformato non deve fermare la lettura dell'archivio.
    """
    assert testo is None or isinstance(testo, str)
    valore = meteotrentino._numero(testo)
    pulito = str(testo or "").strip()
    corpo = pulito[1:] if pulito.startswith("-") else pulito
    if corpo and corpo.isdecimal():
        assert valore == float(pulito)
    else:
        assert math.isnan(valore)


# --------------------------------------------------------------------------- #
# Addestramento: campionatore a lotti e intervalli fra scadenze
# --------------------------------------------------------------------------- #


def lotti_del_campionatore(
    finestre: int, ritagli: int, lotto: int, per_lotto: int, blocco: int, salto: int
) -> None:
    """``WindowBatchSampler`` senza mescolamento: ``len`` e' il numero di lotti consegnati, ogni
    ritaglio esce una volta sola, nessun lotto e' vuoto o mescola piu' di ``per_lotto`` finestre,
    e saltare ``salto`` lotti consegna esattamente la coda dello stesso giro."""
    assert finestre >= 0 and ritagli >= 1 and lotto >= 1 and per_lotto >= 1 and blocco >= 1
    assert salto >= 0
    parametri = {"shuffle": False, "windows_per_batch": per_lotto, "window_block": blocco}
    campionatore = WindowBatchSampler(finestre, ritagli, lotto, **parametri)
    try:
        lotti = list(campionatore)
    except (MemoryError, ValueError) as errore:
        # Oltre la memoria l'epoca non si costruisce: un errore rumoroso e' ammesso, un risultato
        # sbagliato no.
        assert isinstance(errore, MemoryError) or "size" in str(errore)
        return
    assert len(lotti) == len(campionatore)
    consegnati = [indice for gruppo in lotti for indice in gruppo]
    assert sorted(consegnati) == list(range(finestre * ritagli))
    for gruppo in lotti:
        assert gruppo
        assert len({indice // ritagli for indice in gruppo}) <= per_lotto
    ripreso = WindowBatchSampler(finestre, ritagli, lotto, **parametri)
    ripreso.salta_lotti(salto)
    assert list(ripreso) == lotti[salto:]


def intervalli_fra_scadenze(ore: list[int], uscite: int, fase: int) -> None:
    """``slot_interval_hours``: intervalli positivi; ``len(ore)`` intervalli consecutivi coprono
    un giorno esatto, qualunque sia la fase."""
    assert ore and _ore_valide(ore)
    if uscite < 2:
        assert solleva(lambda: slot_interval_hours(ore, uscite, fase))
        return
    intervalli = slot_interval_hours(ore, uscite, fase)
    assert len(intervalli) == uscite - 1
    assert all(intervallo > 0 for intervallo in intervalli)
    for inizio in range(len(intervalli) - len(ore) + 1):
        assert sum(intervalli[inizio : inizio + len(ore)]) == 24.0
