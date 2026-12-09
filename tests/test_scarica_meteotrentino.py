"""Raccolta Meteotrentino: fusione dei CSV e scelta delle stazioni, senza rete."""

from __future__ import annotations

from scripts import scarica_meteotrentino as raccolta


def test_fondi_righe_unisce_per_chiave_e_le_nuove_prevalgono() -> None:
    esistente = "datetime,ta\n2026-10-10T00:00:00+01,5.0\n2026-10-10T00:05:00+01,5.1\n"
    nuove = [
        {"datetime": "2026-10-10T00:05:00+01", "ta": "5.2", "hs(cm)": "3"},
        {"datetime": "2026-10-10T00:10:00+01", "ta": "5.3", "hs(cm)": ""},
    ]
    contenuto, aggiunte = raccolta.fondi_righe(esistente, nuove, ("datetime",))
    righe = contenuto.decode().splitlines()
    assert aggiunte == 1
    assert righe == [
        "datetime,ta,hs(cm)",
        "2026-10-10T00:00:00+01,5.0,",
        "2026-10-10T00:05:00+01,5.2,3",
        "2026-10-10T00:10:00+01,5.3,",
    ]


def test_fondi_righe_senza_file_esistente() -> None:
    contenuto, aggiunte = raccolta.fondi_righe(
        None, [{"idstaz": "T1", "giorno": "2026-10-06", "PrecTotale": "0.0"}], ("idstaz", "giorno")
    )
    assert aggiunte == 1
    assert contenuto.decode().splitlines()[0] == "idstaz,giorno,PrecTotale"


def test_stazioni_attive_scarta_chiuse_e_lontane() -> None:
    siti = [
        {"codice": "A", "nome": "vicina", "latitudine": 46.4, "longitudine": 12.0,
         "quota": 1000, "inizio": "2000-01-01", "fine": None},
        {"codice": "B", "nome": "chiusa", "latitudine": 46.4, "longitudine": 12.0,
         "quota": 1000, "inizio": "1921-01-01", "fine": "2005-06-22"},
        {"codice": "C", "nome": "lontana", "latitudine": 45.0, "longitudine": 10.0,
         "quota": 100, "inizio": "2000-01-01", "fine": None},
    ]
    scelte = raccolta.stazioni_attive(siti, 46.5, 12.47, 120.0)
    assert [stazione["id"] for stazione in scelte] == ["A"]


def test_righe_realtime_toglie_i_campi_costanti() -> None:
    collezione = {"features": [{"properties": {
        "idente": "PATUP", "staz": "Rovereto", "quota": "203 m", "code": "T0147",
        "datetime": "2026-10-12T16:30:00+01", "prec(mm)": "0.0", "hs(cm)": None,
    }}]}
    assert raccolta.righe_realtime(collezione) == [
        {"datetime": "2026-10-12T16:30:00+01", "prec(mm)": "0.0", "hs(cm)": ""}
    ]
