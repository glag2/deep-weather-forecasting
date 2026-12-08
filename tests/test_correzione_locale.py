"""Correzione locale sopra IFS: regressioni e scelta dei giorni dello storico."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pytest

from dwf.data.operational import OperationalRun
from scripts import correzione_locale as correzione
from scripts import scarica_storico_ifs as storico
from scripts.scarica_storico_ifs import giorni_da_fare, nome_corsa


def test_ridge_ritrova_i_coefficienti_e_salta_le_righe_mancanti() -> None:
    generatore = np.random.default_rng(0)
    x = np.column_stack([np.ones(200), generatore.normal(size=(200, 2))])
    y = x @ np.array([1.0, 2.0, -0.5]) + 0.01 * generatore.normal(size=200)
    y[:5] = np.nan
    coefficienti = correzione.regressione_ridge(x, y, ridge=1e-6)
    np.testing.assert_allclose(coefficienti, [1.0, 2.0, -0.5], atol=0.01)
    assert correzione.regressione_ridge(x[:10], y[:10]) is None


def test_logistica_ritrova_probabilita_note() -> None:
    generatore = np.random.default_rng(1)
    predittore = generatore.normal(size=20000)
    x = np.column_stack([np.ones_like(predittore), predittore])
    probabilita = 1.0 / (1.0 + np.exp(-(-1.0 + 2.0 * predittore)))
    y = (generatore.random(predittore.size) < probabilita).astype(float)
    np.testing.assert_allclose(
        correzione.regressione_logistica(x, y, ridge=1e-6), [-1.0, 2.0], atol=0.1
    )


def test_mediana_resiste_ai_valori_estremi() -> None:
    generatore = np.random.default_rng(2)
    predittore = generatore.uniform(0.0, 3.0, size=500)
    x = np.column_stack([np.ones_like(predittore), predittore])
    y = 0.5 + 1.5 * predittore + 0.05 * generatore.normal(size=500)
    y[:40] += 50.0
    np.testing.assert_allclose(correzione.regressione_mediana(x, y), [0.5, 1.5], atol=0.05)
    minimi_quadrati = np.linalg.lstsq(x, y, rcond=None)[0]
    assert abs(minimi_quadrati[0] - 0.5) > 1.0


def test_mesi_di_prova_solo_quelli_con_emissioni() -> None:
    giorni = [date(2025, 9, 3), date(2025, 9, 30), date(2025, 11, 1)]
    assert correzione.mesi_di_prova(giorni, date(2025, 9, 1), date(2025, 12, 31)) == [
        (date(2025, 9, 1), date(2025, 9, 30)),
        (date(2025, 11, 1), date(2025, 11, 30)),
    ]


def test_storico_dal_giorno_piu_recente_senza_i_fatti_e_gli_assenti(tmp_path) -> None:
    np.savez_compressed(tmp_path / nome_corsa(date(2026, 10, 4)), t2m=np.zeros(3))
    assenti = {date(2026, 10, 2): {"pc"}}
    assert giorni_da_fare(date(2026, 10, 1), date(2026, 10, 5), tmp_path, assenti, "pc") == [
        date(2026, 10, 5),
        date(2026, 10, 3),
        date(2026, 10, 1),
    ]


def test_la_copia_del_planetary_computer_ha_i_percorsi_di_aws_con_la_firma() -> None:
    corsa = OperationalRun(date(2025, 3, 1), 0, 6)
    indice, grib = storico.indirizzi(corsa, lambda: "sv=1&sig=x")
    percorso = "/20250301/00z/ifs/0p25/oper/20250301000000-6h-oper-fc"
    assert indice == f"{storico.COPIA_PC}{percorso}.index?sv=1&sig=x"
    assert grib == f"{storico.COPIA_PC}{percorso}.grib2?sv=1&sig=x"
    assert storico.indirizzi(corsa, None) == (corsa.index_url, corsa.grib_url)
    assert corsa.index_url.endswith(f"{percorso}.index")


def _indice(parametri: list[str], passo: int) -> str:
    return "\n".join(
        json.dumps(
            {"param": nome, "levtype": "sfc", "step": passo, "_offset": 100 * i, "_length": 100}
        )
        for i, nome in enumerate(parametri)
    )


def test_lo_step_senza_tcc_e_sf_scarica_i_campi_che_ha(tmp_path, monkeypatch) -> None:
    chiesti = []
    corsa = OperationalRun(date(2025, 3, 1), 0, 6)

    def indice_finto(url: str, destinazione: Path) -> int:
        destinazione.write_text(_indice(["10u", "10v", "2t", "msl", "tp"], 6), encoding="utf-8")
        return 1

    def messaggi_finti(url, voci, destinazione, passo, campi) -> int:
        chiesti.append(campi)
        return 400

    monkeypatch.setattr(storico, "download_atomic", indice_finto)
    monkeypatch.setattr(storico, "download_selected_atomic", messaggi_finti)
    esito = storico.scarica_step(corsa, ("indice", "grib"), tmp_path, (404,))
    assert esito == (tmp_path / f"{corsa.stem}.grib2", 400, ("t2m", "u10", "v10", "tp"))
    assert chiesti == [("t2m", "u10", "v10", "tp")]

    def indice_senza_tp(url: str, destinazione: Path) -> int:
        destinazione.write_text(_indice(["10u", "10v", "2t"], 6), encoding="utf-8")
        return 1

    monkeypatch.setattr(storico, "download_atomic", indice_senza_tp)
    assert storico.scarica_step(corsa, ("indice", "grib"), tmp_path, (404,)) is None
    assert len(chiesti) == 1


def test_il_massimo_vicino_allarga_un_picco_alle_celle_e_scadenze_accanto() -> None:
    campo = np.zeros((5, 4, 4))
    campo[2, 1, 1] = 3.0
    vicino = correzione.massimo_vicino(campo)
    assert (vicino[1:4, 0:3, 0:3] == 3.0).all()
    assert vicino[0].max() == 0.0 and vicino[4].max() == 0.0 and vicino[:, 3].max() == 0.0


def test_l_errore_del_giorno_prima_e_della_corsa_precedente_alla_stessa_ora() -> None:
    giorni = [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 4)]
    osservata = np.zeros((3, 20, 1))
    prevista = np.zeros((3, 20, 1))
    prevista[0, :4, 0] = [-1.0, -2.0, -3.0, -4.0]
    prevista[0, 4:, 0] = 99.0
    errore = correzione.errore_del_giorno_prima(giorni, osservata, prevista)
    assert np.isnan(errore[0]).all() and np.isnan(errore[2]).all()
    np.testing.assert_array_equal(errore[1, :, 0], np.tile([1.0, 2.0, 3.0, 4.0], 5))


def test_i_giorni_di_stima_non_vedono_le_osservazioni_del_mese_di_prova() -> None:
    giorni = np.array([date(2025, 2, 20) + timedelta(days=passo) for passo in range(20)])
    addestramento, prova = correzione.giorni_del_mese(giorni, date(2025, 3, 1), date(2025, 3, 31))
    assert giorni[addestramento].max() + timedelta(days=5) < date(2025, 3, 1)
    assert giorni[prova].min() == date(2025, 3, 1) and giorni[prova].max() == date(2025, 3, 11)


def test_un_intervallo_dentro_il_mese_prova_solo_i_suoi_giorni_col_refit_del_mese() -> None:
    giorni = np.array(
        [date(2026, 10, 20), date(2026, 10, 27), *(date(2026, 11, g) for g in (1, 15, 20, 30))]
    )
    mesi = correzione.mesi_di_prova(list(giorni), date(2026, 11, 15), date(2026, 11, 20))
    assert mesi == [(date(2026, 11, 15), date(2026, 11, 20))]
    addestramento, prova = correzione.giorni_del_mese(giorni, *mesi[0])
    assert [giorno.day for giorno in giorni[prova]] == [15, 20]
    # Il refit resta quello del mese: fuori il 27/10, le cui osservazioni arrivano a novembre.
    assert giorni[addestramento].tolist() == [date(2026, 10, 20)]
    assert correzione.mesi_di_prova(list(giorni), date(2026, 11, 2), date(2026, 11, 14)) == []


def test_mesi_interi_febbraio_bisestile_e_confini_nello_stesso_mese() -> None:
    giorni = [date(2024, 2, 1), date(2024, 2, 29), date(2024, 3, 1)]
    assert correzione.mesi_di_prova(giorni, date(2024, 2, 10), date(2024, 2, 29)) == [
        (date(2024, 2, 10), date(2024, 2, 29))
    ]
    # Mesi interi, come i default della prova D40: gli stessi limiti di prima.
    assert correzione.mesi_di_prova(giorni, date(2024, 1, 1), date(2024, 3, 31)) == [
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 31)),
    ]
    # Sviluppo e prova divisi a meta' settembre: selezioni disgiunte, refit dal primo del mese.
    settembre = np.array([date(2025, 8, 20), *(date(2025, 9, g) for g in (1, 14, 15, 30))])
    (sviluppo,) = correzione.mesi_di_prova(list(settembre), date(2025, 9, 1), date(2025, 9, 14))
    (prova,) = correzione.mesi_di_prova(list(settembre), date(2025, 9, 15), date(2025, 9, 30))
    stima_sviluppo, scelti_sviluppo = correzione.giorni_del_mese(settembre, *sviluppo)
    stima_prova, scelti_prova = correzione.giorni_del_mese(settembre, *prova)
    assert [giorno.day for giorno in settembre[scelti_sviluppo]] == [1, 14]
    assert [giorno.day for giorno in settembre[scelti_prova]] == [15, 30]
    assert stima_sviluppo.tolist() == stima_prova.tolist() == [0]


# 20 emissioni in 4 blocchi da 5 giorni.
BLOCCHI = np.repeat(np.arange(4), 5)


def _somme(rapporti: list[float], per_blocco: list[float] | None = None) -> dict:
    """Somme per emissione (emissione, 1 + giorno, gruppo, 2) di IFS (metrica 1) e della correzione
    (metrica `rapporti` per gruppo); `per_blocco` da' alla correzione sui giorni 1-5 di tutte le
    stazioni una metrica per blocco di `BLOCCHI`."""
    ifs = np.ones((BLOCCHI.size, 2, len(rapporti), 2))
    corretta = ifs.copy()
    corretta[..., 0] *= np.array(rapporti)
    if per_blocco is not None:
        corretta[:, 0, 0, 0] = np.repeat(per_blocco, 5)
    return {correzione.CORREZIONE: corretta, correzione.IFS: ifs}


def test_l_esito_della_regola_vuole_le_due_metriche_e_ogni_fascia_entro_il_2_per_cento() -> None:
    gruppi = (correzione.TUTTE, *correzione.NOMI_FASCE, correzione.VIGO)
    meglio = _somme([0.9] * len(gruppi))
    assert correzione.esito_della_regola(meglio, meglio, gruppi, BLOCCHI)

    rapporti = [0.9] * len(gruppi)
    rapporti[len(correzione.NOMI_FASCE)] = 1.03
    assert not correzione.esito_della_regola(_somme(rapporti), meglio, gruppi, BLOCCHI)

    rapporti[len(correzione.NOMI_FASCE)] = np.nan
    assert correzione.esito_della_regola(_somme(rapporti), meglio, gruppi, BLOCCHI)

    # -10% in media ma 0,5 / 1,3 / 0,6 / 1,2 nei blocchi: l'IC jackknife-t contiene lo zero.
    incerta = _somme([0.9] * len(gruppi), per_blocco=[0.5, 1.3, 0.6, 1.2])
    assert not correzione.esito_della_regola(meglio, incerta, gruppi, BLOCCHI)
    # Un solo blocco: intervallo non stimabile, la correzione non batte IFS.
    assert not correzione.esito_della_regola(meglio, meglio, gruppi, np.zeros(BLOCCHI.size))


def test_campi_neve_pod_e_far_non_definiti_senza_eventi(capsys) -> None:
    osservata = np.array([[0.0, 12.0, 15.0]])
    previsioni = {"secca": np.zeros((1, 3)), "bagnata": np.array([[0.0, 11.0, 2.0]])}
    correzione.stampa_neve(previsioni, osservata)
    righe = capsys.readouterr().out.splitlines()
    secca = next(riga for riga in righe if riga.split()[:1] == ["secca"])
    bagnata = next(riga for riga in righe if riga.split()[:1] == ["bagnata"])
    # Nessun evento previsto: FAR "-", non 1.00.
    assert ">= 10 mm POD 0.00 FAR - (eventi 2)" in secca
    assert ">= 10 mm POD 0.50 FAR 0.00 (eventi 2)" in bagnata
    correzione.stampa_neve({"secca": np.zeros((1, 2))}, np.array([[2.0, 0.0]]))
    assert ">= 10 mm POD - FAR - (eventi 0)" in capsys.readouterr().out


def test_un_grib_assente_dalla_copia_e_un_giorno_assente_non_un_errore(
    tmp_path, monkeypatch
) -> None:
    corsa = OperationalRun(date(2025, 1, 26), 0, 6)

    def indice_finto(url: str, destinazione: Path) -> int:
        destinazione.write_text(_indice(["10u", "10v", "2t", "tp"], 6), encoding="utf-8")
        return 1

    def grib_con_errore(codice: int):
        def messaggi(url, voci, destinazione, passo, campi) -> int:
            raise HTTPError(url, codice, "errore finto", None, None)

        return messaggi

    monkeypatch.setattr(storico, "download_atomic", indice_finto)
    monkeypatch.setattr(storico, "download_selected_atomic", grib_con_errore(404))
    assert storico.scarica_step(corsa, ("indice", "grib"), tmp_path, (404,)) is None
    monkeypatch.setattr(storico, "download_selected_atomic", grib_con_errore(503))
    with pytest.raises(HTTPError):
        storico.scarica_step(corsa, ("indice", "grib"), tmp_path, (404,))
