"""Test offline degli scaricatori di stazioni MeteoSvizzera, DWD, ARPAV e Bolzano."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scarica_stazioni_arpav as arpav
import scarica_stazioni_bolzano as bolzano
import scarica_stazioni_dwd as dwd
import scarica_stazioni_geosphere as geosphere
import scarica_stazioni_meteoswiss as meteoswiss

from dwf.data.stazioni import distanza_km, salva_atomico, scrivi_anagrafica

PDI = (46.5, 12.5)


def test_distanza_e_anagrafica_ordinata(tmp_path: Path) -> None:
    assert distanza_km(*PDI, *PDI) == 0.0
    assert distanza_km(46.0, 12.0, 47.0, 12.0) == pytest.approx(111.2, abs=0.1)
    salva_atomico(tmp_path / "a" / "b.txt", b"x")
    assert (tmp_path / "a" / "b.txt").read_bytes() == b"x"
    scrivi_anagrafica(
        tmp_path,
        fonte="f",
        licenza="l",
        punto=PDI,
        raggio_km=10,
        stazioni=[{"id": "b", "distanza_km": 5.0}, {"id": "a", "distanza_km": 1.0}],
    )
    dati = json.loads((tmp_path / "anagrafica.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in dati["stazioni"]] == ["a", "b"]


def test_meteoswiss_metadati_in_cp1252() -> None:
    testo = (
        "station_abbr;station_name;station_height_masl;station_data_since;"
        "station_coordinates_wgs84_lat;station_coordinates_wgs84_lon\n"
        "SMM;Sta. Maria, Val Müstair;1386;01.10.1900;46.6;10.43\n"
        "GVE;Genève;411;01.01.1864;46.25;6.13\n"
    )
    righe = meteoswiss.leggi_csv_meteoswiss(testo.encode("cp1252"))
    scelte = meteoswiss.stazioni_vicine(righe, *PDI, raggio_km=250)
    assert [s["id"] for s in scelte] == ["smm"]
    assert scelte[0]["nome"] == "Sta. Maria, Val Müstair"


def test_dwd_stazioni_e_file() -> None:
    testo = (
        "Stations_id von_datum bis_datum Stationshoehe geoBreite geoLaenge Stationsname "
        "Bundesland Abgabe\n----------- --------- ---------\n"
        "06103 20000606 20261010 923 47.4398 11.2565 Mittenwald/Obb. Bayern Frei\n"
        "04318 19710601 20011231 692 47.7 12.6 Ruhpolding Bayern Frei\n"
        "00001 19370101 20261010 478 47.8 8.8 Lontana Stazione Baden-Württemberg Frei\n"
    )
    scelte = dwd.stazioni_vicine(testo, *PDI, raggio_km=250)
    assert [s["id"] for s in scelte] == ["06103"]
    assert scelte[0]["nome"] == "Mittenwald/Obb."
    storici = [
        "tageswerte_KL_06103_20000606_20251231_hist.zip",
        "tageswerte_KL_06103_19500101_19991231_hist.zip",
        "tageswerte_KL_00001_19370101_20251231_hist.zip",
    ]
    recenti = ["tageswerte_KL_06103_akt.zip", "tageswerte_KL_00001_akt.zip"]
    assert dwd.file_da_scaricare(storici, recenti, {"06103"}) == [
        "historical/tageswerte_KL_06103_20000606_20251231_hist.zip",
        "recent/tageswerte_KL_06103_akt.zip",
    ]


def test_arpav_catalogo() -> None:
    xml = (
        b"<STAZIONI><STAZIONE><IDSTAZ>59</IDSTAZ><NOME>Domegge di Cadore</NOME>"
        b"<X>12.41035969</X><Y>46.46094955</Y><QUOTA>822.00</QUOTA><COMUNE>DOMEGGE</COMUNE>"
        b"<SENSORE><ID>3108</ID></SENSORE></STAZIONE>"
        b"<STAZIONE><IDSTAZ>1</IDSTAZ><NOME>Lontana</NOME><X>11.0</X><Y>45.0</Y>"
        b"<QUOTA>10</QUOTA><COMUNE>X</COMUNE><SENSORE><ID>1</ID></SENSORE></STAZIONE></STAZIONI>"
    )
    scelte = arpav.stazioni_del_catalogo(xml, *PDI, raggio_km=60)
    assert [(s["id"], s["sensore"]) for s in scelte] == [("59", "3108")]
    assert scelte[0]["distanza_km"] == pytest.approx(8.1, abs=0.1)


def test_bolzano_mesi_stazioni_e_csv() -> None:
    blocchi = bolzano.mesi(date(2021, 11, 15), date(2022, 2, 3))
    assert blocchi == [
        (date(2021, 11, 1), date(2021, 11, 30)),
        (date(2021, 12, 1), date(2021, 12, 31)),
        (date(2022, 1, 1), date(2022, 1, 31)),
        (date(2022, 2, 1), date(2022, 2, 3)),
    ]
    stazioni = {
        "features": [
            {
                "properties": {
                    "SCODE": "91510MS",
                    "NAME_I": "Sesto",
                    "LAT": 46.70,
                    "LONG": 12.35,
                    "ALT": 1322,
                }
            },
            {
                "properties": {
                    "SCODE": "91350PG",
                    "NAME_I": "Rio Sesto",
                    "LAT": 46.70,
                    "LONG": 12.35,
                    "ALT": 1307,
                }
            },
        ]
    }
    sensori = [
        {"SCODE": "91510MS", "TYPE": "LT"},
        {"SCODE": "91510MS", "TYPE": "N"},
        {"SCODE": "91350PG", "TYPE": "W"},
    ]
    scelte = bolzano.stazioni_vicine(stazioni, sensori, *PDI, raggio_km=60)
    assert [(s["id"], s["sensori"]) for s in scelte] == [("91510MS", ["LT", "N"])]
    testo = bolzano.serie_csv(
        [
            {"DATE": "2022-01-01T00:10:00CET", "VALUE": 1.0},
            {"DATE": "2022-01-01T00:00:00CET", "VALUE": 2.0},
            {"DATE": "2022-01-01T00:10:00CET", "VALUE": 1.0},
        ]
    ).decode()
    assert testo.splitlines() == [
        "DATE;VALUE",
        "2022-01-01T00:00:00CET;2.0",
        "2022-01-01T00:10:00CET;1.0",
    ]


def test_lontano_da_pdi_solo_temperatura_e_pioggia_orarie() -> None:
    tutti = meteoswiss.RETI["ogd-smn"]
    assert meteoswiss.suffissi_da_scaricare("ogd-smn", 100.0, 250.0) == tutti
    lontani = meteoswiss.suffissi_da_scaricare("ogd-smn", 300.0, 250.0)
    assert lontani and all(suffisso.startswith("_h_") for suffisso in lontani)
    assert meteoswiss.suffissi_da_scaricare("ogd-nime", 300.0, 250.0) == ()
    assert dwd.raggio_del_prodotto("daily/kl", 2000.0, 250.0) == 250.0
    assert dwd.raggio_del_prodotto("hourly/precipitation", 2000.0, 250.0) == 2000.0
    orari = geosphere.RISORSE["klima-v2-1h"]
    assert geosphere.parametri_da_scaricare("klima-v2-1h", 30.0, 60.0) == orari
    assert geosphere.parametri_da_scaricare("klima-v2-1h", 100.0, 60.0) == ("tl", "rr")
    assert geosphere.parametri_da_scaricare("klima-v2-1d", 100.0, 60.0) == ()
    lontana = {"distanza_km": 100.0, "sensori": ["HS", "LT", "N", "WG"]}
    assert bolzano.sensori_da_scaricare(lontana, 60.0) == ["LT", "N"]
    vicina = {**lontana, "distanza_km": 20.0}
    assert bolzano.sensori_da_scaricare(vicina, 60.0) == ["HS", "LT", "N", "WG"]


def test_aggiorna_riscarica_solo_i_file_che_possono_essere_cambiati(tmp_path: Path) -> None:
    copia = datetime(2026, 12, 2, 18, 50, tzinfo=UTC).timestamp()
    storico = tmp_path / "ogd-smn_lug_h_historical_2010-2019.csv"
    recente = tmp_path / "ogd-smn_lug_h_recent.csv"
    annuale = {"updated": "2026-02-18T18:31:13.170295Z"}
    assert meteoswiss.da_scaricare(storico.name, annuale, storico, aggiorna=False)
    for file in (storico, recente):
        file.write_bytes(b"x")
        os.utime(file, (copia, copia))
    assert not meteoswiss.da_scaricare(storico.name, annuale, storico, aggiorna=False)
    assert not meteoswiss.da_scaricare(recente.name, annuale, recente, aggiorna=False)
    assert meteoswiss.da_scaricare(recente.name, annuale, recente, aggiorna=True)
    assert not meteoswiss.da_scaricare(storico.name, annuale, storico, aggiorna=True)
    # Aggiornamento annuale dopo la copia, copia di meno di 2 ore dopo (cache), data ignota.
    for risorsa in ({"updated": "2027-02-17T09:00:00Z"}, {"updated": "2026-12-02T17:00:00Z"}, {}):
        assert meteoswiss.da_scaricare(storico.name, risorsa, storico, aggiorna=True)


class _RispostaStac:
    def __init__(self, contenuto: bytes = b"", dati: dict | None = None) -> None:
        self.content = contenuto
        self._dati = dati or {}

    def json(self) -> dict:
        return self._dati

    def raise_for_status(self) -> None:
        return None


def test_aggiorna_scarica_i_recenti_e_tiene_gli_storici(tmp_path: Path, monkeypatch) -> None:
    anagrafica = (
        "station_abbr;station_name;station_coordinates_wgs84_lat;"
        "station_coordinates_wgs84_lon;station_height_masl;station_data_since\n"
        "LUG;Lugano;46.0;8.96;273;01.01.1864\n"
    ).encode("cp1252")
    risorse = {
        "ogd-smn_lug_h_historical_2010-2019.csv": "2026-02-18T18:31:13Z",
        "ogd-smn_lug_h_recent.csv": "2026-12-05T03:04:26Z",
    }
    cartella = tmp_path / "ogd-smn" / "lug"
    cartella.mkdir(parents=True)
    copia = datetime(2026, 12, 2, 18, 50, tzinfo=UTC).timestamp()
    for nome in risorse:
        (cartella / nome).write_bytes(b"vecchio")
        os.utime(cartella / nome, (copia, copia))
    chiesti = []

    class Sessione:
        def get(self, url: str, timeout: float) -> _RispostaStac:
            chiesti.append(url)
            if url.endswith("_meta_stations.csv"):
                return _RispostaStac(anagrafica)
            if url.endswith("/items/lug"):
                elenco = {
                    nome: {"href": f"https://dati/{nome}", "updated": quando}
                    for nome, quando in risorse.items()
                }
                return _RispostaStac(dati={"assets": elenco})
            return _RispostaStac(b"nuovo")

    monkeypatch.setattr(meteoswiss.requests, "Session", Sessione)
    monkeypatch.setattr(meteoswiss.time, "sleep", lambda secondi: None)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "nessuno")
    monkeypatch.setattr(sys, "argv", ["x", "--destinazione", str(tmp_path), "--aggiorna"])
    meteoswiss.main()
    scaricati = [url for url in chiesti if url.startswith("https://dati/")]
    assert scaricati == ["https://dati/ogd-smn_lug_h_recent.csv"]
    assert (cartella / "ogd-smn_lug_h_recent.csv").read_bytes() == b"nuovo"
    assert (cartella / "ogd-smn_lug_h_historical_2010-2019.csv").read_bytes() == b"vecchio"


def test_il_catalogo_arpav_si_ritenta_se_il_server_chiude_la_connessione() -> None:
    # 11-12/12/2026 un catalogo chiuso senza risposta fermava tutto il giro dello storico.
    class Risposta:
        content = b"<CATALOGO/>"

        def raise_for_status(self) -> None:
            pass

    class Sessione:
        chiamate = 0

        def get(self, *_argomenti, **_opzioni):
            Sessione.chiamate += 1
            if Sessione.chiamate == 1:
                raise arpav.requests.ConnectionError("Remote end closed connection")
            return Risposta()

    assert arpav.scarica_catalogo(Sessione(), 2023, "PREC", dormi=lambda _s: None) == b"<CATALOGO/>"
    assert Sessione.chiamate == 2


def test_la_coda_riprova_i_falliti_finche_si_svuota_e_tiene_da_parte_i_rifiuti() -> None:
    import requests

    from dwf.data.stazioni import elabora_coda

    def rifiuto(codice: int) -> requests.HTTPError:
        risposta = requests.Response()
        risposta.status_code = codice
        return requests.HTTPError(response=risposta)

    fallimenti = {"a": 2, "b": 0}
    fatti: list[str] = []

    def esegui(lavoro: str) -> None:
        if lavoro == "c":
            raise rifiuto(404)
        if fallimenti[lavoro]:
            fallimenti[lavoro] -= 1
            raise requests.ConnectionError("rete giu'")
        fatti.append(lavoro)

    pause: list[float] = []
    rifiutati = elabora_coda(["a", "b", "c"], esegui, pausa_s=10.0, dormi=pause.append)
    assert sorted(fatti) == ["a", "b"] and rifiutati == ["c"]
    # Primo giro: "b" riesce, quindi pausa base; secondo giro: nessuno riesce, pausa doppia.
    assert pause == [10.0, 20.0]
