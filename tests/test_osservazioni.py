"""Test di `dwf.osservazioni`: fusi orari, aggregazioni, valori agli slot e verita' all'istante."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import dwf.data.arpav_tempo_reale as arpav_tempo_reale
from dwf.data.arpav_tempo_reale import aggiorna_archivio, aggiungi_all_archivio
from dwf.osservazioni import (
    FONTI_CON_MEDIE_ORARIE,
    leggi_arpav,
    leggi_bolzano,
    leggi_dwd,
    leggi_geosphere,
    leggi_meteoswiss,
    leggi_stazioni,
    serie_arpav_tempo_reale,
    serie_zip_dwd,
    tabella_meteoswiss,
    tabella_tempo_reale_arpav,
    valori_agli_slot,
    verita_agli_slot,
)


def _anagrafica(cartella: Path, stazioni) -> None:
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / "anagrafica.json").write_text(json.dumps({"stazioni": stazioni}), encoding="utf-8")


def test_arpav_ora_solare_a_fine_ora(tmp_path: Path) -> None:
    _anagrafica(
        tmp_path, [{"id": "59", "nome": "Domegge", "lat": 46.46, "lon": 12.41, "quota_m": 822.0}]
    )
    (tmp_path / "orari").mkdir()
    (tmp_path / "orari" / "59_2010.csv").write_text(
        "IDSTAZIONE;GIORNO;MESE;ANNO;ORA;TEMP_MED;PREC\n"
        "59;01;01;2010;01;0.7;0.0\n59;01;01;2010;02;>>;1.2\n59;02;01;2010;00;-3.0;0.0\n",
        encoding="utf-8",
    )
    tabella = next(iter(leggi_arpav(tmp_path).values()))
    assert tabella.index[0] == pd.Timestamp("2010-01-01 00:00")
    assert np.isnan(tabella.loc["2010-01-01 01:00", "t2m_c"])
    assert tabella.loc["2010-01-01 23:00", "t2m_c"] == -3.0


def _righe_api(tipo: str, inizio: str, passo_min: int, valori: list) -> list[dict]:
    """Righe di `meteo_meteogrammi_tabella`: `dataora` in ora solare a fine intervallo."""
    istanti = pd.date_range(inizio, periods=len(valori), freq=f"{passo_min}min")
    return [
        {"tipo": tipo, "dataora": f"{istante:%Y-%m-%dT%H:%M:%S}",
         "valore": None if valore is None else str(valore)}
        for istante, valore in zip(istanti, valori, strict=True)
    ]


def test_arpav_tempo_reale_media_oraria_in_utc_e_pioggia_solo_a_ore_complete() -> None:
    temperature = [1, 2, 3, 4, 5, 6, 7, None, None, None, None, 8]
    righe = (
        _righe_api("TARIA2M", "2026-11-12 00:10", 10, temperature)
        + _righe_api("TARIA5M", "2026-11-12 00:10", 10, [50] * 12)
        + _righe_api("PREC", "2026-11-12 00:05", 5, [0.1] * 12 + [0.2] * 11 + [None])
    )
    tabella = serie_arpav_tempo_reale(righe)
    # Ora solare 00:00-01:00 = UTC 23:00-00:00: etichetta a fine ora, 00:00 UTC.
    assert tabella.loc["2026-11-12 00:00", "t2m_c"] == pytest.approx(3.5)
    assert tabella.loc["2026-11-12 00:00", "tp_mm"] == pytest.approx(1.2)
    # Seconda ora: due temperature su sei e una pioggia mancante.
    assert pd.Timestamp("2026-11-12 01:00") not in tabella.dropna(how="all").index


def test_arpav_tempo_reale_riempie_solo_le_ore_che_lo_storico_non_ha(tmp_path: Path) -> None:
    _anagrafica(
        tmp_path,
        [
            {"id": "59", "nome": "Domegge", "lat": 46.46, "lon": 12.41, "quota_m": 822.0},
            {"id": "689", "nome": "Nuova", "lat": 46.57, "lon": 12.49, "quota_m": 1495.0},
        ],
    )
    (tmp_path / "orari").mkdir()
    (tmp_path / "orari" / "59_2026.csv").write_text(
        "IDSTAZIONE;GIORNO;MESE;ANNO;ORA;TEMP_MED;PREC\n"
        "59;01;01;2026;01;0.7;0.0\n59;01;01;2026;02;>>;1.2\n",
        encoding="utf-8",
    )
    (tmp_path / "tempo_reale").mkdir()
    (tmp_path / "tempo_reale" / "59.csv").write_text(
        "tempo,t2m_c,tp_mm\n2026-01-01 00:00:00,5.0,9.9\n2026-01-01 01:00:00,2.0,\n"
        "2026-01-01 02:00:00,3.0,0.4\n",
        encoding="utf-8",
    )
    (tmp_path / "tempo_reale" / "689.csv").write_text(
        "tempo,t2m_c,tp_mm\n2026-11-12 00:00:00,-1.0,0.0\n", encoding="utf-8"
    )
    serie = {stazione.id: tabella for stazione, tabella in leggi_arpav(tmp_path).items()}
    domegge = serie["59"]
    assert domegge.loc["2026-01-01 00:00"].tolist() == [0.7, 0.0]
    assert domegge.loc["2026-01-01 01:00"].tolist() == [2.0, 1.2]
    assert domegge.loc["2026-01-01 02:00"].tolist() == [3.0, 0.4]
    assert serie["689"].loc["2026-11-12 00:00", "t2m_c"] == -1.0


def test_archivio_tempo_reale_un_buco_nuovo_non_cancella_un_valore(tmp_path: Path) -> None:
    indice = pd.DatetimeIndex(["2026-11-12 00:00", "2026-11-12 01:00"])
    aggiungi_all_archivio(
        tmp_path, "59", pd.DataFrame({"t2m_c": [1.0, 2.0], "tp_mm": [0.5, np.nan]}, index=indice)
    )
    nuova = pd.DataFrame(
        {"t2m_c": [np.nan, 2.5, 3.0], "tp_mm": [np.nan, 0.3, 0.0]},
        index=pd.DatetimeIndex(["2026-11-12 00:00", "2026-11-12 01:00", "2026-11-12 02:00"]),
    )
    aggiungi_all_archivio(tmp_path, "59", nuova)
    tabella = tabella_tempo_reale_arpav(tmp_path / "tempo_reale" / "59.csv")
    assert tabella["t2m_c"].tolist() == [1.0, 2.5, 3.0]
    assert tabella["tp_mm"].tolist() == [0.5, 0.3, 0.0]


class _Risposta:
    def __init__(self, dati: dict, stato: int = 200) -> None:
        self.dati, self.stato = dati, stato
        self.status_code = stato

    def raise_for_status(self) -> None:
        if self.stato >= 400:
            raise requests.HTTPError(f"HTTP {self.stato}", response=self)

    def json(self) -> dict:
        return self.dati


class _SessioneArpav:
    """Elenco con Domegge (59) e Auronzo (53); la tabella di Auronzo risponde 500."""

    def get(self, url: str, params: dict, timeout: float) -> _Risposta:
        if url.endswith("meteo_meteogrammi"):
            return _Risposta({"data": [
                {"codice_stazione": 59, "codseqst": 300001062},
                {"codice_stazione": 53, "codseqst": 300000183},
            ]})
        if params["codseqst"] == "300000183":
            return _Risposta({}, stato=500)
        return _Risposta({"data": _righe_api("TARIA2M", "2026-11-12 00:10", 10, [4] * 6)})


def test_aggiorna_archivio_per_codice_con_richieste_fallite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(arpav_tempo_reale, "PAUSA_S", 0.0)
    (tmp_path / "tempo_reale").mkdir()
    (tmp_path / "tempo_reale" / "53.csv").write_text(
        "tempo,t2m_c,tp_mm\n2026-11-11 23:00:00,1.0,0.0\n", encoding="utf-8"
    )
    tabelle, fallite = aggiorna_archivio(_SessioneArpav(), tmp_path, ["59", "53", "11"])
    assert fallite == ["53"]
    # Auronzo resta con l'archivio che aveva; la stazione 11 non e' nel tempo reale.
    assert sorted(tabelle) == ["53", "59"]
    assert tabelle["59"].loc["2026-11-12 00:00", "t2m_c"] == 4.0
    assert (tmp_path / "tempo_reale" / "59.csv").exists()


def test_codici_sequenziali_ritenta_su_errore_tls_transitorio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(arpav_tempo_reale, "ATTESA_ELENCO_S", 0.0)
    chiamate = {"n": 0}

    class _SessioneBallerina:
        def get(self, url: str, params: dict, timeout: float) -> _Risposta:
            chiamate["n"] += 1
            if chiamate["n"] == 1:
                raise requests.exceptions.SSLError("EOF")
            return _Risposta({"data": [{"codice_stazione": 59, "codseqst": 300001062}]})

    codici = arpav_tempo_reale.codici_sequenziali(_SessioneBallerina())
    assert codici == {"59": "300001062"}
    assert chiamate["n"] == 3


def test_codici_sequenziali_non_ritenta_su_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arpav_tempo_reale, "ATTESA_ELENCO_S", 0.0)
    chiamate = {"n": 0}

    class _Sessione404:
        def get(self, url: str, params: dict, timeout: float) -> _Risposta:
            chiamate["n"] += 1
            return _Risposta({}, stato=404)

    with pytest.raises(requests.HTTPError):
        arpav_tempo_reale.codici_sequenziali(_Sessione404())
    assert chiamate["n"] == 1


def test_bolzano_fusi_e_somma_oraria(tmp_path: Path) -> None:
    _anagrafica(
        tmp_path, [{"id": "91510MS", "nome": "Sesto", "lat": 46.7, "lon": 12.35, "quota_m": 1322}]
    )
    (tmp_path / "10min").mkdir()
    minuti = ["00:10", "00:20", "00:30", "00:40", "00:50", "01:00"]
    righe = "".join(f"2022-01-01T{m}:00CET;0.5\n" for m in minuti)
    (tmp_path / "10min" / "91510MS_N.csv").write_text("DATE;VALUE\n" + righe, encoding="utf-8")
    (tmp_path / "10min" / "91510MS_LT.csv").write_text(
        "DATE;VALUE\n2022-07-01T14:00:00CEST;20.0\n2022-07-01T14:10:00CEST;21.0\n",
        encoding="utf-8",
    )
    tabella = next(iter(leggi_bolzano(tmp_path).values()))
    assert tabella.loc["2022-01-01 00:00", "tp_mm"] == 3.0
    assert tabella.loc["2022-07-01 12:00", "t2m_c"] == 20.0


def test_bolzano_pioggia_a_cinque_minuti(tmp_path: Path) -> None:
    _anagrafica(
        tmp_path, [{"id": "91510MS", "nome": "Sesto", "lat": 46.7, "lon": 12.35, "quota_m": 1322}]
    )
    (tmp_path / "10min").mkdir()
    minuti = [f"00:{m:02d}" for m in range(5, 60, 5)] + ["01:00", "01:05"]
    righe = "".join(f"2022-01-01T{m}:00CET;0.25\n" for m in minuti)
    (tmp_path / "10min" / "91510MS_N.csv").write_text("DATE;VALUE\n" + righe, encoding="utf-8")
    tabella = next(iter(leggi_bolzano(tmp_path).values()))
    assert tabella.loc["2022-01-01 00:00", "tp_mm"] == 3.0
    assert "2022-01-01 01:00" not in tabella["tp_mm"].dropna().index

def test_geosphere_utc_e_codice_senza_pioggia(tmp_path: Path) -> None:
    _anagrafica(
        tmp_path,
        {
            "klima-v2-1h": [
                {"id": 130, "name": "Lienz", "lat": 46.8, "lon": 12.8, "altitude": 659.0}
            ]
        },
    )
    (tmp_path / "klima-v2-1h").mkdir()
    (tmp_path / "klima-v2-1h" / "130.csv").write_text(
        "time,station,tl,rr\n2002-01-01T00:00+00:00,130,-11.4,-1\n", encoding="utf-8"
    )
    tabella = next(iter(leggi_geosphere(tmp_path).values()))
    assert tabella.loc["2002-01-01 00:00", "tp_mm"] == 0.0


def test_geosphere_stazione_senza_quota_saltata(tmp_path: Path, capsys) -> None:
    # 11808 Innsbruck / Olympisches Dorf, nell'anagrafica dal 02/12/2026 con `altitude` null:
    # prima ogni lettura dell'archivio GeoSphere cadeva su float(None).
    cartella = tmp_path / "geosphere"
    _anagrafica(
        cartella,
        {
            "klima-v2-1h": [
                {"id": 130, "name": "Lienz", "lat": 46.8, "lon": 12.8, "altitude": 659.0},
                {"id": 11808, "name": "Innsbruck", "lat": 47.26, "lon": 11.4, "altitude": None},
            ]
        },
    )
    (cartella / "klima-v2-1h").mkdir()
    for codice in (130, 11808):
        (cartella / "klima-v2-1h" / f"{codice}.csv").write_text(
            f"time,station,tl,rr\n2026-12-01T00:00+00:00,{codice},-1.5,0.2\n", encoding="utf-8"
        )
    for serie in (leggi_geosphere(cartella), leggi_stazioni(tmp_path)):
        assert [(stazione.id, stazione.quota_m) for stazione in serie] == [("130", 659.0)]
    assert "geosphere 11808: senza quota nell'anagrafica, saltata" in capsys.readouterr().out


def test_valori_agli_slot_richiedono_sei_ore() -> None:
    indice = pd.date_range("2026-02-01 00:00", periods=12, freq="h")
    tabella = pd.DataFrame({"t2m_c": np.arange(12.0), "tp_mm": np.ones(12)}, index=indice)
    tabella.loc["2026-02-01 08:00", "tp_mm"] = np.nan
    t2m, tp = valori_agli_slot(tabella, [datetime(2026, 2, 1, 6), datetime(2026, 2, 1, 11)])
    assert t2m.tolist() == [6.0, 11.0]
    assert tp[0] == 6.0 and np.isnan(tp[1])


def test_verita_all_istante_dalle_medie_orarie() -> None:
    # Ciclo diurno al minuto (massimo alle 12 UTC, ampiezza 5 C): la media dell'ora che finisce
    # allo slot (ARPAV `TEMP_MED`, MeteoSvizzera `tre200h0`) e' in ritardo di mezz'ora, la media
    # delle due ore attorno no (decisione dell'autore del 06/12/2026).
    minuti = pd.date_range("2026-04-15 00:01", "2026-04-18 00:00", freq="min")
    ore = (minuti.hour * 60 + minuti.minute).to_numpy() / 60.0
    temperatura = pd.Series(10.0 + 5.0 * np.sin(2 * np.pi * (ore - 6.0) / 24.0), index=minuti)
    tabella = pd.DataFrame({"t2m_c": temperatura.groupby(minuti.ceil("h")).mean(), "tp_mm": 0.5})
    istanti = list(pd.date_range("2026-04-15 06:00", "2026-04-17 18:00", freq="6h"))
    vere = temperatura.reindex(pd.DatetimeIndex(istanti)).to_numpy()
    ingressi, pioggia = valori_agli_slot(tabella, istanti)
    assert np.abs(ingressi - vere).max() > 0.6
    assert sorted(FONTI_CON_MEDIE_ORARIE) == ["arpav", "meteoswiss"]
    for fonte in sorted(FONTI_CON_MEDIE_ORARIE):
        stimate, tp = verita_agli_slot(tabella, istanti, fonte)
        assert np.abs(stimate - vere).max() < 0.07
        np.testing.assert_array_equal(tp, pioggia)
    # GeoSphere, Bolzano e DWD danno gia' il valore all'ora piena: restano come sono.
    for fonte in ("geosphere", "bolzano", "dwd"):
        np.testing.assert_array_equal(verita_agli_slot(tabella, istanti, fonte)[0], ingressi)
    # Senza l'ora dopo lo slot la verita' manca, anche se c'e' quella dello slot.
    senza = tabella.drop(pd.Timestamp("2026-04-15 07:00"))
    stimate = verita_agli_slot(senza, istanti, "arpav")[0]
    assert np.isnan(stimate[0]) and np.isfinite(stimate[1:]).all()
    assert np.isfinite(valori_agli_slot(senza, istanti)[0]).all()


def test_arpav_solo_gli_anni_chiesti(tmp_path: Path) -> None:
    # La prova D41 legge solo gli anni delle sue finestre; senza `anni` tutti, come prima.
    _anagrafica(
        tmp_path, [{"id": "59", "nome": "Domegge", "lat": 46.46, "lon": 12.41, "quota_m": 822.0}]
    )
    (tmp_path / "orari").mkdir()
    for nome, anno, valore in (("59_2025", 2025, 1.5), ("59_2026", 2026, 2.5), ("59_b", 2024, 0.5)):
        (tmp_path / "orari" / f"{nome}.csv").write_text(
            "IDSTAZIONE;GIORNO;MESE;ANNO;ORA;TEMP_MED;PREC\n"
            f"59;31;12;{anno};24;{valore};0.0\n",
            encoding="utf-8",
        )
    (tmp_path / "tempo_reale").mkdir()
    (tmp_path / "tempo_reale" / "59.csv").write_text(
        "tempo,t2m_c,tp_mm\n2027-01-02 00:00:00,-4.0,0.0\n", encoding="utf-8"
    )
    tutti = next(iter(leggi_arpav(tmp_path).values()))
    assert tutti["t2m_c"].dropna().index.year.tolist() == [2024, 2025, 2026, 2027]
    # ORA 24 del 31/12 (ora solare) sono le 23 UTC dello stesso giorno, nel file del suo anno; un
    # nome senza anno si legge comunque e il tempo reale sempre intero.
    solo = next(iter(leggi_arpav(tmp_path, anni=range(2026, 2027)).values()))
    assert solo["t2m_c"].dropna().to_dict() == {
        pd.Timestamp("2024-12-31 23:00"): 0.5,
        pd.Timestamp("2026-12-31 23:00"): 2.5,
        pd.Timestamp("2027-01-02 00:00"): -4.0,
    }


def test_meteoswiss_periodi_uniti_e_valori_impossibili(tmp_path: Path) -> None:
    cartella = tmp_path / "ogd-smn"
    _anagrafica(
        cartella, [{"id": "sia", "nome": "Segl-Maria", "lat": 46.43, "lon": 9.77, "quota_m": 1804}]
    )
    (cartella / "sia").mkdir()
    intestazione = "station_abbr;reference_timestamp;tre200h0;rre150h0\n"
    storico = "SIA;01.01.2026 00:00;-5.0;0.2\nSIA;01.01.2026 01:00;99.0;0.0\n"
    (cartella / "sia" / "ogd-smn_sia_h_historical_2020-2029.csv").write_bytes(
        (intestazione + storico).encode("latin-1")
    )
    (cartella / "sia" / "ogd-smn_sia_h_recent.csv").write_bytes(
        (intestazione + "SIA;01.01.2026 01:00;-4.0;0.1\n").encode("latin-1")
    )
    tabella = next(iter(leggi_meteoswiss(cartella).values()))
    assert tabella.loc["2026-01-01 00:00", "t2m_c"] == -5.0
    # Il file recente prevale; 99 C sarebbe comunque scartato dai limiti.
    assert tabella.loc["2026-01-01 01:00", "t2m_c"] == -4.0
    assert tabella.loc["2026-01-01 01:00", "tp_mm"] == 0.1


def test_meteoswiss_ore_synop_prima_del_2018_riportate_a_fine_ora(tmp_path: Path) -> None:
    cartella = tmp_path / "ogd-smn"
    _anagrafica(
        cartella, [{"id": "sia", "nome": "Segl-Maria", "lat": 46.43, "lon": 9.77, "quota_m": 1804}]
    )
    (cartella / "sia").mkdir()
    intestazione = "station_abbr;reference_timestamp;tre200h0;rre150h0\n"
    decennio = (
        "SIA;01.01.2010 00:00;6.0;0.0\nSIA;01.01.2010 01:00;9.0;0.6\n"
        "SIA;31.12.2017 22:00;0.0;0.0\nSIA;31.12.2017 23:00;3.0;0.9\n"
        "SIA;01.01.2018 00:00;-1.0;0.2\n"
    )
    (cartella / "sia" / "ogd-smn_sia_h_historical_2000-2009.csv").write_bytes(
        (intestazione + "SIA;31.12.2009 23:00;3.0;0.3\n").encode("latin-1")
    )
    (cartella / "sia" / "ogd-smn_sia_h_historical_2010-2019.csv").write_bytes(
        (intestazione + decennio).encode("latin-1")
    )
    tabella = next(iter(leggi_meteoswiss(cartella).values()))
    # (h-1 h, h] = ultimi 40' dell'ora SYNOP h-1 h, (h-80', h-20'], e primi 20' dell'ora SYNOP h.
    assert tabella.loc["2010-01-01 00:00", "t2m_c"] == pytest.approx(4.0)
    assert tabella.loc["2010-01-01 01:00", "t2m_c"] == pytest.approx(7.0)
    assert tabella.loc["2010-01-01 01:00", "tp_mm"] == pytest.approx(0.2)
    assert tabella.loc["2017-12-31 23:00", "tp_mm"] == pytest.approx(0.3)
    assert tabella.loc["2018-01-01 00:00"].tolist() == [-1.0, 0.2]
    # Senza l'ora SYNOP precedente l'ora resta mancante.
    assert np.isnan(tabella.loc["2009-12-31 23:00", "t2m_c"])
    assert np.isnan(tabella.loc["2017-12-31 22:00", "t2m_c"])
    # Un file da solo non ha l'ultima ora del decennio prima.
    sola = tabella_meteoswiss((intestazione + decennio).encode("latin-1"))
    assert np.isnan(sola.loc["2010-01-01 00:00", "t2m_c"])
    assert sola.loc["2010-01-01 01:00", "t2m_c"] == pytest.approx(7.0)


def test_meteoswiss_ore_synop_riportate_hanno_la_fase_delle_ore_dal_2018() -> None:
    # Ciclo diurno al minuto, massimo alle 15 UTC: le medie su (h-20', h+40'] lo anticipano di
    # 40' rispetto a quelle su (h-1 h, h], come il salto di fase a gennaio 2018 nei dati.
    minuti = pd.date_range("2017-07-01 00:01", "2017-07-11 00:00", freq="min")
    temperatura = pd.Series(
        -np.cos(2 * np.pi * (minuti.hour * 60 + minuti.minute - 180) / 1440), index=minuti
    )

    def medie_orarie(etichette: pd.DatetimeIndex) -> pd.Series:
        gruppi = temperatura.groupby(etichette)
        return gruppi.mean()[gruppi.count() == 60]

    def fase_minuti(serie: pd.Series) -> float:
        medie = serie.groupby(serie.index.hour).mean()
        angolo = 2 * np.pi * medie.index.to_numpy() / 24
        fase = np.arctan2((medie * np.sin(angolo)).sum(), (medie * np.cos(angolo)).sum())
        return float(np.degrees(fase) % 360 / 360 * 1440)

    synop = medie_orarie((minuti - pd.Timedelta(minutes=40)).ceil("h"))
    a_fine_ora = medie_orarie(minuti.ceil("h"))
    righe = "".join(f"SIA;{ora:%d.%m.%Y %H:%M};{valore:.6f};0.0\n" for ora, valore in synop.items())
    riportate = tabella_meteoswiss(
        ("station_abbr;reference_timestamp;tre200h0;rre150h0\n" + righe).encode("latin-1")
    )["t2m_c"].dropna()
    comuni = riportate.index.intersection(a_fine_ora.index)
    assert len(comuni) > 200
    assert np.abs(riportate[comuni] - a_fine_ora[comuni]).max() < 0.01
    assert np.abs(synop[comuni] - a_fine_ora[comuni]).max() > 0.15
    assert fase_minuti(riportate) == pytest.approx(fase_minuti(a_fine_ora), abs=1.0)
    assert fase_minuti(synop) == pytest.approx(fase_minuti(a_fine_ora) - 40.0, abs=1.0)


def _zip_dwd(colonna: str, righe: list[tuple[str, float]]) -> bytes:
    testo = f"STATIONS_ID;MESS_DATUM;  QN_9;{colonna};eor\n" + "".join(
        f"5792;{data};    1;{valore:6.1f};eor\n" for data, valore in righe
    )
    contenuto = io.BytesIO()
    with zipfile.ZipFile(contenuto, "w") as archivio:
        archivio.writestr("Metadaten_Geographie_05792.txt", "x")
        archivio.writestr("produkt_tu_stunde_05792.txt", testo)
    return contenuto.getvalue()


def test_dwd_orari_mancanti_e_pioggia(tmp_path: Path) -> None:
    radice = tmp_path / "dwd"
    stazione = [{"id": "5792", "nome": "Zugspitze", "lat": 47.42, "lon": 10.98, "quota_m": 2956}]
    _anagrafica(radice / "hourly_air_temperature", stazione)
    _anagrafica(radice / "hourly_precipitation", stazione)
    (radice / "hourly_air_temperature" / "stundenwerte_TU_05792_akt.zip").write_bytes(
        _zip_dwd("TT_TU", [("2026010100", -10.5), ("2026010101", -999.0)])
    )
    (radice / "hourly_precipitation" / "stundenwerte_RR_05792_akt.zip").write_bytes(
        _zip_dwd("R1", [("2026010101", 0.4)])
    )
    tabella = next(iter(leggi_dwd(radice).values()))
    assert tabella.loc["2026-01-01 00:00", "t2m_c"] == -10.5
    assert np.isnan(tabella.loc["2026-01-01 01:00", "t2m_c"])
    assert tabella.loc["2026-01-01 01:00", "tp_mm"] == 0.4


def test_dwd_stazioni_di_sola_pioggia_solo_entro_la_distanza(tmp_path: Path) -> None:
    radice = tmp_path / "dwd"
    con_t = {"id": "05792", "nome": "Zugspitze", "lat": 47.42, "lon": 10.98, "quota_m": 2956,
             "distanza_km": 150.0}
    vicina = {"id": "01001", "nome": "Vicina", "lat": 47.5, "lon": 11.0, "quota_m": 700,
              "distanza_km": 160.0}
    lontana = {"id": "01002", "nome": "Lontana", "lat": 53.5, "lon": 10.0, "quota_m": 10,
               "distanza_km": 800.0}
    _anagrafica(radice / "hourly_air_temperature", [con_t])
    _anagrafica(radice / "hourly_precipitation", [con_t, vicina, lontana])
    (radice / "hourly_air_temperature" / "stundenwerte_TU_05792_akt.zip").write_bytes(
        _zip_dwd("TT_TU", [("2026010100", -10.5)])
    )
    for numero in ("05792", "01001", "01002"):
        (radice / "hourly_precipitation" / f"stundenwerte_RR_{numero}_akt.zip").write_bytes(
            _zip_dwd("R1", [("2026010101", 0.4)])
        )
    assert [stazione.id for stazione in leggi_dwd(radice)] == ["05792"]
    serie = {stazione.id: tabella for stazione, tabella in leggi_dwd(radice, 400.0).items()}
    assert sorted(serie) == ["01001", "05792"]
    assert serie["01001"]["t2m_c"].isna().all()
    assert serie["01001"].loc["2026-01-01 01:00", "tp_mm"] == 0.4


def test_dwd_dieci_minuti() -> None:
    serie = serie_zip_dwd(
        _zip_dwd("TT_10", [("202601010000", 1.5), ("202601010010", 1.7)]), "TT_10",
        formato="%Y%m%d%H%M",
    )
    assert serie.index[1] == pd.Timestamp("2026-01-01 00:10")
    assert serie.tolist() == [1.5, 1.7]
