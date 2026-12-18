"""Proprieta' della pipeline dei dati (Hypothesis): GRIB della quota, richieste CDS, controllo
q700, statistiche delle differenze IFS-ERA5 e correzione mensile."""

from __future__ import annotations

import calendar
import itertools
import sys
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scarica_quota_era5 as scarica

from dwf.data import ingressi_ifs
from dwf.data.ifs_era5 import AccumulatoreDifferenze

SENZA_SCADENZA = settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])

# --------------------------------------------------------------------------- #
# Asse dello store e richieste CDS
# --------------------------------------------------------------------------- #


@st.composite
def asse_degli_slot(draw):
    """Istanti giorni x ore consecutivi, con mesi parziali possibili solo ai due estremi."""
    anno = draw(st.integers(1995, 2030))
    mese = draw(st.integers(1, 12))
    mesi = draw(st.integers(1, 80))
    ore = sorted(draw(st.lists(st.integers(0, 23), min_size=1, max_size=8, unique=True)))
    inizio = datetime(anno, mese, 1)
    fine_anno, fine_mese = divmod(mese - 1 + mesi, 12)
    fine = datetime(anno + fine_anno, fine_mese + 1, 1)
    inizio += timedelta(days=draw(st.integers(0, 27)))
    fine -= timedelta(days=draw(st.integers(0, 27)))
    assume(fine > inizio)
    giorni = (fine - inizio).days
    tempi = [
        np.datetime64(inizio + timedelta(days=giorno, hours=ora), "ns")
        for giorno in range(giorni) for ora in ore
    ]
    return np.array(tempi), ore


@given(asse_degli_slot())
def test_i_mesi_dello_store_ricoprono_l_asse_in_ordine(caso):
    tempi, ore = caso
    mesi = scarica.mesi_dello_store(tempi)
    assert mesi[0].inizio == 0 and mesi[-1].fine == len(tempi)
    for prima, dopo in itertools.pairwise(mesi):
        assert prima.fine == dopo.inizio
    minuti = scarica.minuti_da_epoca(tempi)
    for mese in mesi:
        assert mese.ore == tuple(ore)
        assert mese.minuti == tuple(int(valore) for valore in minuti[mese.inizio:mese.fine])
        assert {str(t)[:7] for t in tempi[mese.inizio:mese.fine]} == {mese.chiave}
    # Solo il primo e l'ultimo mese possono essere parziali.
    assert all(mese.completo for mese in mesi[1:-1])


@given(asse_degli_slot(), st.data())
def test_un_doppione_nell_asse_si_rifiuta(caso, dati):
    tempi, _ = caso
    posizione = dati.draw(st.integers(0, len(tempi) - 1))
    with pytest.raises(scarica.ErroreDati, match="crescente"):
        scarica.mesi_dello_store(np.insert(tempi, posizione, tempi[posizione]))


@given(asse_degli_slot(), st.data())
def test_un_ora_mancante_in_un_giorno_si_rifiuta(caso, dati):
    """Con piu' ore al giorno uno slot tolto lascia un mese che non e' giorni x ore."""
    tempi, ore = caso
    assume(len(ore) >= 2)
    posizione = dati.draw(st.integers(0, len(tempi) - 1))
    # In un mese di un giorno solo togliere un'ora la toglie dal mese: resta giorni x ore.
    stesso_mese = tempi.astype("datetime64[M]") == tempi[posizione].astype("datetime64[M]")
    assume(len(set(tempi[stesso_mese].astype("datetime64[D]"))) >= 2)
    with pytest.raises(scarica.ErroreDati, match="giorni x ore"):
        scarica.mesi_dello_store(np.delete(tempi, posizione))


@given(asse_degli_slot(), st.integers(1, 12), st.integers(1, 6))
def test_le_richieste_cds_chiedono_esattamente_gli_slot_dei_loro_mesi(caso, per_richiesta, anni):
    """Il CDS restituisce il prodotto anni x mesi x giorni x ore: ogni richiesta deve coincidere
    con i suoi slot, altrimenti arrivano campi in piu' (o il GRIB non copre i mesi)."""
    tempi, _ = caso
    mesi = scarica.mesi_dello_store(tempi)
    campi_per_slot = len(scarica.VARIABILI_CDS) * len(scarica.LIVELLI_CDS)
    try:
        richieste = scarica.raggruppa_richieste(mesi, per_richiesta, anni)
    except ValueError as errore:
        assert "limite CDS" in str(errore)
        return
    assert [mese for richiesta in richieste for mese in richiesta.mesi] == mesi
    griglia = scarica.Griglia(np.array([45.0, 44.75]), np.array([10.0, 10.25]))
    for richiesta in richieste:
        assert campi_per_slot * sum(m.fine - m.inizio for m in richiesta.mesi) <= (
            scarica.LIMITE_CAMPI_CDS
        )
        if len(richiesta.mesi) > 1:
            assert all(mese.completo for mese in richiesta.mesi)
        if len({mese.anno for mese in richiesta.mesi}) > 1:
            assert scarica.anni_interi(list(richiesta.mesi))
            assert len(richiesta.mesi) <= 12 * anni
        else:
            assert len(richiesta.mesi) <= per_richiesta
        modulo = scarica.richiesta_cds(richiesta, griglia)
        prodotto = set()
        for anno, mese, giorno, ora in itertools.product(
            modulo["year"], modulo["month"], modulo["day"], modulo["time"]
        ):
            if int(giorno) <= calendar.monthrange(int(anno), int(mese))[1]:
                istante = np.datetime64(f"{anno}-{mese}-{giorno}T{ora}", "m")
                prodotto.add(int(istante.astype(np.int64)))
        assert prodotto == {minuto for mese in richiesta.mesi for minuto in mese.minuti}


@given(asse_degli_slot(), st.integers(1, 12), st.integers(1, 6), st.data())
def test_portare_avanti_le_richieste_non_ne_perde_ne_aggiunge(caso, per_richiesta, anni, dati):
    tempi, _ = caso
    try:
        richieste = scarica.raggruppa_richieste(
            scarica.mesi_dello_store(tempi), per_richiesta, anni
        )
    except ValueError:
        return
    chiave = dati.draw(st.sampled_from([r.mesi[0].chiave for r in richieste] + ["1990-01"]))
    riordinate = scarica.prima_dal(richieste, chiave)
    assert sorted(r.nome for r in riordinate) == sorted(r.nome for r in richieste)
    davanti = [r for r in riordinate if r.mesi[0].chiave >= chiave]
    assert riordinate[: len(davanti)] == davanti


# --------------------------------------------------------------------------- #
# GRIB: indice per posizione cumulata e decodifica che verifica campo e istante
# --------------------------------------------------------------------------- #

LATITUDINI = np.array([46.0, 45.75, 45.5], dtype=np.float64)
LONGITUDINI = np.array([10.0, 10.25, 10.5, 10.75], dtype=np.float64)
GRIGLIA = scarica.Griglia(LATITUDINI, LONGITUDINI)
ISTANTI = [datetime(2023, 3, 1, ora) for ora in (0, 6, 12, 18)]
PARAMETRI = {"u": 131, "v": 132, "q": 133}


@cache
def messaggi_sintetici() -> dict[tuple[str, int], bytes]:
    """Un messaggio GRIB2 per campo e istante; il valore codifica campo e istante."""
    import eccodes

    risultato = {}
    for posizione_campo, (nome, (short_name, livello)) in enumerate(scarica.CAMPI_GRIB.items()):
        for posizione_istante, momento in enumerate(ISTANTI):
            gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
            try:
                for chiave, valore in (
                    ("Ni", len(LONGITUDINI)), ("Nj", len(LATITUDINI)),
                    ("latitudeOfFirstGridPointInDegrees", LATITUDINI[0]),
                    ("longitudeOfFirstGridPointInDegrees", LONGITUDINI[0]),
                    ("latitudeOfLastGridPointInDegrees", LATITUDINI[-1]),
                    ("longitudeOfLastGridPointInDegrees", LONGITUDINI[-1]),
                    ("iDirectionIncrementInDegrees", 0.25), ("jDirectionIncrementInDegrees", 0.25),
                    ("jScansPositively", 0), ("iScansNegatively", 0),
                    ("paramId", PARAMETRI[short_name]),
                    ("typeOfLevel", "isobaricInhPa"), ("level", livello),
                    ("dataDate", int(f"{momento:%Y%m%d}")), ("dataTime", momento.hour * 100),
                    ("bitsPerValue", 16),
                ):
                    eccodes.codes_set(gid, chiave, valore)
                codice = posizione_campo * 10 + posizione_istante
                valori = codice + 0.01 * np.arange(LATITUDINI.size * LONGITUDINI.size)
                eccodes.codes_set_values(gid, valori.astype(np.float64))
                risultato[(nome, posizione_istante)] = eccodes.codes_get_message(gid)
            finally:
                eccodes.codes_release(gid)
    return risultato


def _mese_sintetico() -> scarica.Mese:
    minuti = tuple(
        int(np.datetime64(momento, "m").astype(np.int64)) for momento in ISTANTI
    )
    return scarica.Mese("2023-03", 2023, 3, (1,), (0, 6, 12, 18), 0, len(ISTANTI), minuti)


@SENZA_SCADENZA
@given(st.permutations(list(itertools.product(scarica.CAMPI_GRIB, range(len(ISTANTI))))))
def test_ogni_campo_si_decodifica_dal_suo_messaggio_in_qualunque_ordine(tmp_path_factory, ordine):
    messaggi = messaggi_sintetici()
    grib = tmp_path_factory.mktemp("grib") / "ordine.grib"
    grib.write_bytes(b"".join(messaggi[chiave] for chiave in ordine))
    indice = scarica.indicizza_grib(grib, GRIGLIA)
    assert [m.posizione for m in indice] == list(
        itertools.accumulate((len(messaggi[c]) for c in ordine[:-1]), initial=0)
    )
    mese = _mese_sintetico()
    per_campo = scarica.messaggi_del_mese(indice, mese)
    for posizione_campo, nome in enumerate(scarica.CAMPI_GRIB):
        campo = scarica.decodifica(grib, per_campo[nome], mese, GRIGLIA.forma)
        for posizione_istante in range(len(ISTANTI)):
            atteso = posizione_campo * 10 + posizione_istante + 0.01 * np.arange(campo[0].size)
            np.testing.assert_allclose(
                campo[posizione_istante].ravel(), atteso, rtol=0, atol=2e-3
            )


@SENZA_SCADENZA
@given(st.integers(0, 23), st.binary(min_size=1, max_size=64), st.booleans())
def test_byte_estranei_fra_o_dopo_i_messaggi_si_rifiutano(
    tmp_path_factory, dove, estranei, in_coda
):
    assume(b"GRIB" not in estranei)
    blocchi = list(messaggi_sintetici().values())
    if in_coda:
        contenuto = b"".join(blocchi) + estranei
    else:
        dove = dove % len(blocchi) + 1
        contenuto = b"".join(blocchi[:dove]) + estranei + b"".join(blocchi[dove:])
    grib = tmp_path_factory.mktemp("grib") / "sporco.grib"
    grib.write_bytes(contenuto)
    with pytest.raises(scarica.ErroreDati, match=r"non contigui|dopo l'ultimo"):
        scarica.indicizza_grib(grib, GRIGLIA)


@SENZA_SCADENZA
@given(st.data())
def test_un_indice_che_punta_al_messaggio_sbagliato_non_decodifica(tmp_path_factory, dati):
    messaggi = messaggi_sintetici()
    grib = tmp_path_factory.mktemp("grib") / "indice.grib"
    grib.write_bytes(b"".join(messaggi.values()))
    indice = scarica.indicizza_grib(grib, GRIGLIA)
    mese = _mese_sintetico()
    nome = dati.draw(st.sampled_from(list(scarica.CAMPI_GRIB)))
    voci = list(scarica.messaggi_del_mese(indice, mese)[nome])
    bersaglio = dati.draw(st.integers(0, len(voci) - 1))
    altre = [m for m in indice if m.posizione != voci[bersaglio].posizione]
    altra = dati.draw(st.sampled_from(altre))
    voci[bersaglio] = scarica.Messaggio(
        altra.posizione, altra.lunghezza, voci[bersaglio].nome, voci[bersaglio].livello,
        voci[bersaglio].minuti, voci[bersaglio].passo, voci[bersaglio].expver,
    )
    with pytest.raises(scarica.ErroreDati, match="atteso"):
        scarica.decodifica(grib, voci, mese, GRIGLIA.forma)


# --------------------------------------------------------------------------- #
# Controllo di allineamento q700
# --------------------------------------------------------------------------- #

PASSO = 2.0**-22


@st.composite
def q700_archiviato(draw):
    forma = (draw(st.integers(2, 8)), draw(st.integers(1, 4)), draw(st.integers(1, 4)))
    seme = draw(st.integers(0, 2**32 - 1))
    valori = np.random.default_rng(seme).uniform(0.0005, 0.012, forma).astype(np.float32)
    return valori


@given(q700_archiviato(), st.integers(0, 2**32 - 1))
def test_q700_uguale_entro_l_impacchettamento_passa(archiviato, seme):
    rumore = np.random.default_rng(seme).uniform(-PASSO, PASSO, archiviato.shape)
    scaricato = (archiviato + rumore).astype(np.float32)
    esito = scarica.confronta_q700(scaricato, archiviato, PASSO)
    assert esito["slot_confrontati"] == len(archiviato)
    assert esito["scarto_massimo"] <= 2 * PASSO


@given(q700_archiviato(), st.integers(1, 7))
def test_q700_sfasato_di_qualunque_numero_di_slot_si_ferma(archiviato, sfasamento):
    assume(sfasamento < len(archiviato))
    with pytest.raises(scarica.ErroreDati):
        scarica.confronta_q700(np.roll(archiviato, sfasamento, axis=0), archiviato, PASSO)


@given(q700_archiviato(), st.data())
def test_gli_slot_non_scritti_si_saltano_e_un_mese_vuoto_non_si_confronta(archiviato, dati):
    vuoti = dati.draw(st.lists(st.booleans(), min_size=len(archiviato), max_size=len(archiviato)))
    con_buchi = archiviato.copy()
    con_buchi[np.array(vuoti)] = np.nan
    esito = scarica.confronta_q700(archiviato, con_buchi, PASSO)
    assert esito["slot_confrontati"] == len(archiviato) - sum(vuoti)
    if all(vuoti):
        assert "assente" in esito["nota"]


# --------------------------------------------------------------------------- #
# Statistiche appaiate IFS-ERA5
# --------------------------------------------------------------------------- #

VALORI_CON_BUCHI = st.one_of(
    st.floats(-60.0, 60.0, allow_nan=False, width=32), st.just(float("nan"))
)


@given(
    st.integers(1, 30).flatmap(lambda n: st.tuples(
        arrays(np.float32, n, elements=VALORI_CON_BUCHI),
        arrays(np.float32, n, elements=VALORI_CON_BUCHI),
        arrays(np.bool_, n),
        st.lists(st.integers(0, n), max_size=4),
    ))
)
def test_le_differenze_accumulate_a_pezzi_sono_quelle_calcolate_in_un_colpo(caso):
    era5, ifs, maschera, tagli = caso
    a_pezzi = AccumulatoreDifferenze()
    bordi = sorted({0, len(era5), *tagli})
    for inizio, fine in itertools.pairwise(bordi):
        a_pezzi.update(era5[inizio:fine], ifs[inizio:fine], maschera[inizio:fine])
    valido = maschera & np.isfinite(era5) & np.isfinite(ifs)
    metriche = a_pezzi.metrics()
    assert metriche["n"] == int(valido.sum())
    if not valido.any():
        assert np.isnan(metriche["rmse"]) and np.isnan(metriche["bias_ifs_minus_era5"])
        return
    a, b = era5[valido].astype(np.float64), ifs[valido].astype(np.float64)
    for chiave, atteso in (
        ("mean_era5", a.mean()), ("mean_ifs", b.mean()), ("bias_ifs_minus_era5", (b - a).mean()),
        ("mae", np.abs(b - a).mean()), ("rmse", np.sqrt(np.square(b - a).mean())),
        ("std_era5", a.std()), ("std_ifs", b.std()),
    ):
        assert metriche[chiave] == pytest.approx(atteso, rel=1e-6, abs=1e-6), chiave


# --------------------------------------------------------------------------- #
# Correzione mensile IFS -> ERA5
# --------------------------------------------------------------------------- #

FORMA_CORREZIONE = (2, 3)


def _scrivi_correzione(percorso: Path, mensili: np.ndarray) -> None:
    """Scarto (variabile, mese, ora, H, W) = valore del mese + 1000 x indice dell'ora."""
    ore = np.arange(0, 24, ingressi_ifs.PASSO_ORE)
    scarto = (
        mensili[None, :, None, None, None]
        + 1000.0 * np.arange(len(ore))[None, None, :, None, None]
        + np.zeros((1, 12, len(ore), *FORMA_CORREZIONE))
    )
    np.savez(percorso, variabili=np.array(["t2m"]), ore=ore, scarto=scarto.astype(np.float32))


@SENZA_SCADENZA
@given(
    arrays(np.float64, 12, elements=st.floats(-5.0, 5.0)),
    st.integers(1999, 2032), st.sampled_from([0, 6, 12, 18]),
)
def test_la_correzione_mensile_usa_le_ore_giuste_e_varia_con_continuita(
    tmp_path_factory, mensili, anno, ora
):
    percorso = tmp_path_factory.mktemp("correzione") / "correzione.npz"
    _scrivi_correzione(percorso, mensili)
    correzione = ingressi_ifs.CorrezioneMensileIfs(percorso, ["t2m"], FORMA_CORREZIONE)
    ore = list(range(0, 24, ingressi_ifs.PASSO_ORE))
    salto_massimo = float(np.abs(np.diff(np.r_[mensili, mensili[0]])).max())
    precedente = None
    giorno = datetime(anno, 1, 1, ora)
    while giorno.year == anno:
        valori = -correzione.correzione("t2m", giorno).astype(np.float64)
        for ritardo, campo in enumerate(valori):
            indice_ora = ore.index((ora - ingressi_ifs.PASSO_ORE * ritardo) % 24)
            mensile = campo - 1000.0 * indice_ora
            # Interpolazione fra due mesi: dentro l'intervallo dei valori mensili.
            assert mensili.min() - 1e-3 <= mensile.min() and mensile.max() <= mensili.max() + 1e-3
        if precedente is not None:
            # Un giorno sposta la posizione di 12/365,25 di mese: anche fra dicembre e gennaio.
            assert np.abs(valori[0] - precedente).max() <= salto_massimo * 12 / 365.25 + 1e-3
        precedente = valori[0]
        giorno += timedelta(days=1)


def test_una_correzione_di_forma_sbagliata_si_rifiuta(tmp_path):
    percorso = tmp_path / "correzione.npz"
    _scrivi_correzione(percorso, np.zeros(12))
    with pytest.raises(ingressi_ifs.IngressiIfsError, match="forma"):
        ingressi_ifs.CorrezioneMensileIfs(percorso, ["t2m"], (3, 3))
    with pytest.raises(ingressi_ifs.IngressiIfsError, match="non copre"):
        ingressi_ifs.CorrezioneMensileIfs(percorso, ["d2m"], FORMA_CORREZIONE)
