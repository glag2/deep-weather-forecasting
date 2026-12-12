"""Proprieta' dell'ingestione in tempo reale (Hypothesis): IMERG e sicurezza dei redirect, indice
degli open data IFS, archivio ARPAV, serie delle stazioni, rilievi Meteotrentino."""

from __future__ import annotations

import itertools
import urllib.parse
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dwf.data import imerg


@given(st.datetimes(min_value=datetime(2000, 6, 1), max_value=datetime(2030, 1, 1)))
def test_le_dodici_mezzore_coprono_le_sei_ore_dello_slot(slot):
    slot = slot.replace(minute=0, second=0, microsecond=0)
    mezzore = imerg.mezzore_dello_slot(slot)
    assert len(mezzore) == imerg.MEZZORE_PER_SLOT
    assert mezzore[0] == slot - timedelta(hours=6)
    assert mezzore[-1] + timedelta(minutes=30) == slot
    assert all(b - a == timedelta(minutes=30) for a, b in itertools.pairwise(mezzore))


@st.composite
def reticolo(draw):
    passo = draw(st.sampled_from([0.1, 0.25, 0.3, 0.5]))
    lat0 = draw(st.floats(-60, 60)).__round__(3)
    lon0 = draw(st.floats(-170, 160)).__round__(3)
    n_lat, n_lon = draw(st.integers(2, 6)), draw(st.integers(2, 6))
    latitudini = lat0 + passo * np.arange(n_lat)
    if draw(st.booleans()):
        latitudini = latitudini[::-1]
    return latitudini, lon0 + passo * np.arange(n_lon)


@given(reticolo())
def test_ogni_cella_di_h_e_coperta_per_intero_dai_pesi(griglia):
    ritaglio = imerg.Ritaglio.per_griglia(*griglia)
    np.testing.assert_allclose(ritaglio.pesi_lat.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(ritaglio.pesi_lon.sum(axis=1), 1.0, atol=1e-9)
    assert (ritaglio.pesi_lat >= 0).all() and (ritaglio.pesi_lon >= 0).all()


@given(reticolo(), st.floats(0, 80))
def test_un_campo_costante_resta_costante(griglia, valore):
    ritaglio = imerg.Ritaglio.per_griglia(*griglia)
    forma = (ritaglio.pesi_lon.shape[1], ritaglio.pesi_lat.shape[1])
    media = ritaglio.aggrega(np.full(forma, valore))
    assert media.shape == (len(griglia[0]), len(griglia[1]))
    np.testing.assert_allclose(media, valore, rtol=1e-9, atol=1e-9)


@given(reticolo(), st.data())
def test_la_media_resta_fra_minimo_e_massimo_o_e_nan_se_poco_coperta(griglia, dati):
    ritaglio = imerg.Ritaglio.per_griglia(*griglia)
    forma = (ritaglio.pesi_lon.shape[1], ritaglio.pesi_lat.shape[1])
    generatore = np.random.default_rng(dati.draw(st.integers(0, 2**32 - 1)))
    campo = generatore.uniform(0, 50, forma)
    campo[generatore.random(forma) < dati.draw(st.floats(0, 1))] = np.nan
    media = ritaglio.aggrega(campo)
    copertura = ritaglio.pesi_lon @ np.isfinite(campo).astype(float) @ ritaglio.pesi_lat.T
    np.testing.assert_array_equal(np.isnan(media), (copertura < imerg.FRAZIONE_VALIDA_MIN).T)
    finiti = media[np.isfinite(media)]
    if finiti.size:
        assert finiti.min() >= np.nanmin(campo) - 1e-9 and finiti.max() <= np.nanmax(campo) + 1e-9


@given(st.floats(0, 100), st.integers(0, 11))
def test_l_accumulo_e_in_metri_e_una_mezzora_mancante_lo_annulla(intensita, mancante):
    campi = [np.full((2, 3), intensita) for _ in range(imerg.MEZZORE_PER_SLOT)]
    np.testing.assert_allclose(
        imerg.accumulo_6h(campi), intensita * 6 / 1000, rtol=1e-6, atol=1e-12
    )
    campi[mancante] = np.full((2, 3), np.nan)
    assert np.isnan(imerg.accumulo_6h(campi)).all()
    with pytest.raises(imerg.ImergError):
        imerg.accumulo_6h(campi[:-1])


class _SessioneSpia:
    def __init__(self, rinvio: str) -> None:
        self.rinvio, self.chiamate = rinvio, []

    def get(self, url, auth, timeout, allow_redirects):
        self.chiamate.append((urllib.parse.urlsplit(url).hostname, auth))

        risposta = SimpleNamespace(status_code=302, headers={"Location": self.rinvio})
        return risposta


URL_OSTILI = st.one_of(
    st.builds(
        lambda h: f"https://{h}/x", st.from_regex(r"[a-z]{1,10}\.(com|org|net)", fullmatch=True)
    ),
    st.just(f"http://{imerg.HOST_LOGIN}/oauth"),
    st.just(f"https://{imerg.HOST_LOGIN}.evil.com/oauth"),
    st.just(f"https://evil.com@{imerg.HOST_DATI}/x").map(lambda u: u.replace("@", "@x.")),
    st.just("https://127.0.0.1/x"),
)


@given(URL_OSTILI)
def test_le_credenziali_non_seguono_mai_un_redirect_verso_altri_host(ostile):
    cliente = imerg.ClienteEarthdata("utente", "segreto")
    spia = _SessioneSpia(ostile)
    cliente._sessione = spia
    with pytest.raises(imerg.ImergError):
        cliente._segui(f"https://{imerg.HOST_DATI}/granulo")
    for host, credenziali in spia.chiamate:
        assert host in (imerg.HOST_DATI, imerg.HOST_LOGIN)
        assert credenziali is None or host == imerg.HOST_LOGIN


# --------------------------------------------------------------------------- indice IFS open data

from dwf.data import operational as op  # noqa: E402

VOCE = st.builds(
    op.IndexEntry,
    parameter=st.sampled_from(["2t", "msl", "z", "gh", "t", "tp", "10u"]),
    level_type=st.sampled_from(["sfc", "pl"]),
    step_hours=st.sampled_from([0, 3, 6]),
    level_hpa=st.one_of(st.none(), st.sampled_from([250, 500, 850])),
    offset=st.integers(0, 10**10),
    length=st.integers(1, 10**7),
)


@given(st.lists(VOCE, min_size=1, max_size=30))
def test_l_indice_si_rilegge_uguale(tmp_path_factory, voci):
    import json

    file = tmp_path_factory.mktemp("indice") / "r.index"
    righe = []
    for voce in voci:
        record = {
            "param": voce.parameter,
            "levtype": voce.level_type,
            "step": str(voce.step_hours),
            "_offset": voce.offset,
            "_length": voce.length,
        }
        if voce.level_hpa is not None:
            record["levelist"] = str(voce.level_hpa)
        righe.append(json.dumps(record))
    file.write_text("\n".join(righe) + "\n\n", encoding="utf-8")
    assert op.read_index(file) == tuple(voci)


@given(VOCE)
def test_il_range_copre_esattamente_il_messaggio(voce):
    inizio, fine = op.byte_range(voce)
    assert inizio == voce.offset and fine - inizio + 1 == voce.length


@given(st.lists(VOCE, max_size=30), st.sampled_from([0, 3, 6]))
def test_campi_presenti_e_mancanti_si_dividono_i_canali(voci, passo):
    voci = tuple(voci)
    mancanti = set(op.missing_analysis_fields(voci, passo))
    scelti = op.selected_analysis_entries(voci, passo)
    assert len(scelti) + len(mancanti) == len(op.ANALYSIS_FIELDS)
    assert [v.offset for v in scelti] == sorted(v.offset for v in scelti)
    for nome in op.ANALYSIS_FIELDS:
        voce = op.analysis_entry(voci, nome, passo)
        assert (voce is None) == (nome in mancanti)
        if voce is not None:
            assert voce.step_hours == passo


@given(st.integers(0, 10**9), st.integers(1, 10**6), st.booleans())
def test_z500_preferisce_z_e_ripiega_su_gh(offset, lunghezza, con_z):
    gh = op.IndexEntry("gh", "pl", 0, 500, offset, lunghezza)
    z = op.IndexEntry("z", "pl", 0, 500, offset + lunghezza, lunghezza)
    voci = (gh, z) if con_z else (gh,)
    assert op.analysis_entry(voci, "z500") == (z if con_z else gh)
    assert ("z500" in op.alternative_fields_used(voci)) == (not con_z)


@given(
    st.dates(min_value=date(2024, 1, 1), max_value=date(2030, 1, 1)),
    st.sampled_from([0, 6, 12, 18]),
    st.integers(0, 144),
    st.sampled_from(sorted(op.SOURCE_ROOTS)),
)
def test_indice_e_grib_di_una_corsa_stanno_nella_stessa_cartella(giorno, ora, passo, fonte):
    corsa = op.OperationalRun(giorno, ora, passo, op.stream_for_run(giorno, ora), fonte)
    assert corsa.index_url.removesuffix(".index") == corsa.grib_url.removesuffix(".grib2")
    assert corsa.grib_url.startswith(op.SOURCE_ROOTS[fonte] + "/")
    assert corsa.stream == ("scda" if ora in (6, 18) and giorno < op.SCDA_TO_OPER_DATE else "oper")


@given(st.floats(0, 1e3), st.floats(0, 1e3))
def test_l_incremento_dei_cumulati_non_e_mai_negativo(a, b):
    precedente, corrente = min(a, b), max(a, b)
    assert op.cumulative_increment(precedente, corrente) >= 0
    if corrente > precedente:
        with pytest.raises(ValueError):
            op.cumulative_increment(corrente, precedente)


# --------------------------------------------------------------------------- stazioni ARPAV e serie

import pandas as pd  # noqa: E402

from dwf import osservazioni  # noqa: E402
from dwf.data import arpav_tempo_reale, meteotrentino  # noqa: E402

TEMPERATURE = st.one_of(st.none(), st.floats(-30, 35, allow_nan=False))
PIOGGE = st.one_of(st.none(), st.floats(0, 40, allow_nan=False))


@st.composite
def tabella_oraria(draw, inizio=None):
    ore = draw(st.integers(1, 30))
    partenza = inizio or draw(st.integers(0, 48))
    indice = pd.date_range("2026-12-01", periods=ore, freq="h") + pd.Timedelta(hours=partenza)
    t2m = [draw(TEMPERATURE) for _ in range(ore)]
    tp = [draw(PIOGGE) for _ in range(ore)]
    return pd.DataFrame({"t2m_c": t2m, "tp_mm": tp}, index=indice, dtype=float)


@given(tabella_oraria(), tabella_oraria())
def test_l_archivio_del_tempo_reale_tiene_il_nuovo_e_non_perde_il_vecchio(
    tmp_path_factory, vecchia, nuova
):
    cartella = tmp_path_factory.mktemp("arpav")
    arpav_tempo_reale.aggiungi_all_archivio(cartella, "53", vecchia)
    unita = arpav_tempo_reale.aggiungi_all_archivio(cartella, "53", nuova)
    for colonna in ("t2m_c", "tp_mm"):
        for istante in vecchia.index.union(nuova.index):
            nuovo = nuova[colonna].get(istante, np.nan)
            atteso = nuovo if pd.notna(nuovo) else vecchia[colonna].get(istante, np.nan)
            assert np.isclose(unita.loc[istante, colonna], atteso, equal_nan=True)
    riletta = osservazioni.tabella_tempo_reale_arpav(
        cartella / osservazioni.CARTELLA_TEMPO_REALE_ARPAV / "53.csv"
    )
    pd.testing.assert_frame_equal(riletta, unita, check_freq=False, check_names=False)
    di_nuovo = arpav_tempo_reale.aggiungi_all_archivio(cartella, "53", nuova)
    pd.testing.assert_frame_equal(di_nuovo, unita, check_freq=False)


@given(st.lists(tabella_oraria(), min_size=1, max_size=4))
def test_unire_le_serie_da_istanti_unici_ordinati_e_valori_plausibili(blocchi):
    unita = osservazioni.unisci_serie(blocchi)
    assert unita.index.is_monotonic_increasing and unita.index.is_unique
    t2m, tp = unita["t2m_c"].dropna(), unita["tp_mm"].dropna()
    assert t2m.between(*osservazioni.LIMITI_T2M_C).all()
    assert tp.between(0, osservazioni.MAX_TP_ORARIA_MM).all()
    ultimo = blocchi[-1]
    comuni = ultimo.index
    np.testing.assert_array_equal(unita.loc[comuni, "t2m_c"].to_numpy(), ultimo["t2m_c"].to_numpy())


@given(tabella_oraria(inizio=0), st.integers(6, 29))
def test_la_pioggia_allo_slot_e_la_somma_delle_sei_ore_prima(tabella, posizione):
    if posizione >= len(tabella):
        return
    istante = tabella.index[posizione]
    t2m, tp = osservazioni.valori_agli_slot(tabella, [istante.to_pydatetime()])
    finestra = tabella["tp_mm"].iloc[posizione - 5 : posizione + 1]
    attesa = finestra.sum() if finestra.notna().all() and len(finestra) == 6 else np.nan
    assert np.isclose(tp[0], attesa, equal_nan=True)
    assert np.isclose(t2m[0], tabella["t2m_c"].iloc[posizione], equal_nan=True)


@given(
    st.lists(st.floats(-20, 30, allow_nan=False), min_size=6, max_size=6),
    st.lists(st.floats(0, 3, allow_nan=False), min_size=12, max_size=12),
)
def test_le_medie_orarie_arpav_cadono_nell_ora_che_finisce_all_indice(temperature, piogge):
    # Ora solare UTC+1 a fine intervallo: 01:10..02:00 locali sono 00:10..01:00 UTC -> ora 01 UTC.
    locali = pd.date_range("2026-12-10 01:10", periods=6, freq="10min")
    righe = [
        {"tipo": "TARIA2M", "dataora": str(t), "valore": v}
        for t, v in zip(locali, temperature, strict=True)
    ]
    cinque = pd.date_range("2026-12-10 01:05", periods=12, freq="5min")
    righe += [
        {"tipo": "PREC", "dataora": str(t), "valore": v}
        for t, v in zip(cinque, piogge, strict=True)
    ]
    serie = osservazioni.serie_arpav_tempo_reale(righe)
    ora = pd.Timestamp("2026-12-10 01:00")
    assert list(serie.index) == [ora]
    assert np.isclose(serie.loc[ora, "t2m_c"], np.mean(temperature))
    assert np.isclose(
        serie.loc[ora, "tp_mm"],
        min(sum(piogge), 150.0) if sum(piogge) <= 150 else np.nan,
        equal_nan=True,
    )


CODICI_HN = st.one_of(st.from_regex(r"[0-9]{1,3}", fullmatch=True), st.sampled_from(["///", ""]))


@given(
    CODICI_HN,
    CODICI_HN,
    st.one_of(st.from_regex(r"[0-9]{1,3}", fullmatch=True), st.sampled_from(["///", "", "-7"])),
)
def test_un_rilievo_meteotrentino_da_valori_coerenti(hn, hs, rho):
    voce = {
        "codice_campo": "1PRA",
        "DataRilievo": "2026-12-10T00:00:00",
        "Ora": "8",
        "HN": hn,
        "HNnum": hn.lstrip("0") or ("0" if hn else ""),
        "HS": hs,
        "rho": rho,
    }
    riga = meteotrentino.riga_da_osservazione(voce)
    assert riga["tracce"] == (hn in meteotrentino.CODICI_TRACCE)
    if riga["tracce"]:
        assert riga["hn_cm"] == 0.0
    if np.isfinite(riga["rho_kg_m3"]):
        lo, hi = meteotrentino.DENSITA_PLAUSIBILE
        assert lo <= riga["rho_kg_m3"] <= hi
    if np.isfinite(riga["hn_cm"]):
        densita = (
            riga["rho_kg_m3"]
            if np.isfinite(riga["rho_kg_m3"])
            else meteotrentino.DENSITA_PREDEFINITA
        )
        assert np.isclose(riga["swe_mm"], riga["hn_cm"] * densita / 100)
        assert riga["swe_stimata"] == (riga["hn_cm"] > 0 and not np.isfinite(riga["rho_kg_m3"]))


@given(
    st.dictionaries(
        st.sampled_from(["HN", "HNnum", "HS", "rho", "Ora", "pioggia"]),
        st.one_of(st.text(max_size=6), st.none(), st.integers(-5, 999)),
    )
)
def test_un_rilievo_malformato_non_ferma_la_lettura(campi):
    if "Ora" in campi and not str(campi["Ora"]).strip().lstrip("-").isdecimal():
        campi.pop("Ora")
    riga = meteotrentino.riga_da_osservazione(
        {"codice_campo": "1PRA", "DataRilievo": "2026-12-10", **campi}
    )
    assert riga["hn_cm"] != riga["hn_cm"] or riga["hn_cm"] == int(riga["hn_cm"])
