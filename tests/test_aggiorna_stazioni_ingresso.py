"""Aggiornamento delle stazioni d'ingresso: GeoSphere, Bolzano e DWD come li danno i servizi."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from dwf.data.stazioni_ingresso import StazioneCella
from scripts import aggiorna_stazioni_ingresso as aggiorna


class _Risposta:
    def __init__(self, dati: Any) -> None:
        self._dati = dati

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        return self._dati


class _Sessione:
    def __init__(self, dati: dict[str, Any]) -> None:
        self._dati = dati

    def get(self, url: str, params: dict[str, str], timeout: float) -> _Risposta:
        return _Risposta(self._dati)


def _stazione(codice: int, tl: list[float], rr: list[float]) -> dict[str, Any]:
    parametri = {"tl": {"data": tl}, "rr": {"data": rr}}
    return {"properties": {"station": codice, "parameters": parametri}}


def test_geosphere_scarta_solo_la_stazione_con_piu_valori_che_istanti(
    capsys: pytest.CaptureFixture[str],
) -> None:
    dati = {
        "timestamps": ["2026-12-01T00:00+00:00", "2026-12-01T01:00+00:00"],
        "features": [
            _stazione(1, [1.0, 2.0], [0.0, 0.5]),
            _stazione(15, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]),
        ],
    }
    serie, fallite, non_tentate = aggiorna.scarica_geosphere(
        _Sessione(dati), ["1", "15"], datetime(2026, 12, 1), datetime(2026, 12, 1, 1)
    )
    assert list(serie) == ["1"] and fallite == ["15"] and non_tentate == []
    assert serie["1"]["t2m_c"].tolist() == [1.0, 2.0]
    assert "scartate 1 stazioni" in capsys.readouterr().out


def test_bolzano_legge_la_pioggia_con_le_righe_dalla_piu_recente(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # L'API in tempo reale le da' cosi': dal 15/11/2026 la pioggia di Bolzano non entrava piu'.
    pioggia = [
        {"DATE": f"2026-12-01T{ora}:{minuto:02d}:00CET", "VALUE": 0.1}
        for ora in (11, 12)
        for minuto in range(0, 60, 5)
    ] + [{"DATE": "2026-12-01T13:00:00CET", "VALUE": 0.1}]
    temperatura = [{"DATE": f"2026-12-01T{ora}:00:00CET", "VALUE": 1.0} for ora in (11, 12, 13)]
    righe = {"N": pioggia[::-1], "LT": temperatura[::-1]}

    class _SessioneBolzano:
        def get(self, url: str, params: dict[str, str], timeout: float) -> _Risposta:
            return _Risposta(righe[params["sensor_code"]])

    monkeypatch.setattr(aggiorna, "_sessione_del_thread", _SessioneBolzano)
    monkeypatch.setattr(aggiorna, "PAUSA_S", 0.0)
    serie, _, _ = aggiorna.scarica_bolzano(
        None, ["01110MS"], datetime(2026, 12, 1), datetime(2026, 12, 1, 12)
    )
    # Ore UTC (10, 11] e (11, 12]: dodici valori a 5 minuti ciascuna.
    assert serie["01110MS"]["tp_mm"].dropna().to_dict() == {
        datetime(2026, 12, 1, 11): pytest.approx(1.2),
        datetime(2026, 12, 1, 12): pytest.approx(1.2),
    }


class _RispostaFile:
    def __init__(self, contenuto: bytes | None) -> None:
        self.content = contenuto or b""
        self.status_code = 404 if contenuto is None else 200

    def raise_for_status(self) -> None:
        pass


def _zip_dwd(colonna: str, righe: list[tuple[str, float]]) -> bytes:
    testo = f"STATIONS_ID;MESS_DATUM;{colonna};eor\n"
    testo += "".join(f"20;{istante};{valore};eor\n" for istante, valore in righe)
    contenitore = io.BytesIO()
    with zipfile.ZipFile(contenitore, "w") as archivio:
        archivio.writestr("produkt_20.txt", testo)
    return contenitore.getvalue()


def test_dwd_completa_l_ora_della_mezzanotte_coi_dieci_minuti_recent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Il giorno della previsione gli orari recent arrivano alle 23 e i 10 minuti now dalle 00.
    file = {
        "hourly/precipitation/recent/stundenwerte_RR_00020_akt.zip": _zip_dwd(
            "R1", [(f"20261201{ora}", 1.0) for ora in range(19, 24)]
        ),
        "10_minutes/precipitation/now/10minutenwerte_nieder_00020_now.zip": _zip_dwd(
            "RWS_10", [(f"2026120200{minuto:02d}", 0.1) for minuto in range(0, 60, 10)]
        ),
        "10_minutes/precipitation/recent/10minutenwerte_nieder_00020_akt.zip": _zip_dwd(
            "RWS_10",
            [
                (f"20261201{ora}{minuto:02d}", 0.2)
                for ora in (22, 23)
                for minuto in range(0, 60, 10)
            ],
        ),
    }

    class _SessioneDwd:
        def get(self, url: str, timeout: float, verify: str) -> _RispostaFile:
            return _RispostaFile(file.get(url.removeprefix(aggiorna.DWD)))

    monkeypatch.setattr(aggiorna, "_sessione_del_thread", _SessioneDwd)
    monkeypatch.setattr(aggiorna, "PAUSA_S", 0.0)
    serie, _, _ = aggiorna.scarica_dwd(
        None, ["20"], datetime(2026, 12, 1, 12), datetime(2026, 12, 2, 1)
    )
    pioggia = serie["20"]["tp_mm"]
    # 23:10-23:50 dai 10 minuti recent, 00:00 dai now; l'ora delle 23 resta quella pubblicata.
    assert pioggia[datetime(2026, 12, 2, 0)] == pytest.approx(5 * 0.2 + 0.1)
    assert pioggia[datetime(2026, 12, 1, 23)] == 1.0


def _tabella_o_errore(errori: dict[str, Exception]):
    """`scarica_una` finta: per i codici in `errori` solleva il loro errore, per gli altri una
    tabella."""

    def una(sessione: Any, codice: str) -> pd.DataFrame:
        if codice in errori:
            raise errori[codice]
        return pd.DataFrame({"t2m_c": [1.0]})

    return una


def test_una_stazione_in_timeout_toglie_solo_se_stessa(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggiorna, "PAUSA_RITENTATIVO_S", 0.0)
    tabelle, fallite, non_tentate = aggiorna._per_stazione(
        ["A", "B", "C"], _tabella_o_errore({"B": requests.Timeout("lenta")})
    )
    assert list(tabelle) == ["A", "C"] and fallite == ["B"] and non_tentate == []
    # Nessuna risposta, nemmeno ritentando: la rete non risponde, col primo errore come prima.
    tutte = {codice: requests.ConnectionError(codice) for codice in "ABC"}
    with pytest.raises(requests.ConnectionError, match="A"):
        aggiorna._per_stazione(["A", "B", "C"], _tabella_o_errore(tutte))
    # Una risposta che non si interpreta ferma la rete anche se l'errore viene da requests.
    illeggibile = requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)
    with pytest.raises(ValueError, match="Expecting value"):
        aggiorna._per_stazione(["A", "B", "C"], _tabella_o_errore({"B": illeggibile}))


def _errore_http(stato: int) -> requests.HTTPError:
    risposta = requests.Response()
    risposta.status_code = stato
    return requests.HTTPError(f"HTTP {stato}", response=risposta)


def test_gli_errori_transitori_si_ritentano_una_volta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggiorna, "PAUSA_RITENTATIVO_S", 0.0)
    # A: connessione caduta solo la prima volta; C: HTTP 503 due volte; D: 404; E: timeout.
    errori = {
        "A": [requests.ConnectionError("A")],
        "C": [_errore_http(503), _errore_http(503)],
        "D": [_errore_http(404)],
        "E": [requests.ReadTimeout("E")],
    }
    chiamate: Counter[str] = Counter()

    def una(sessione: Any, codice: str) -> pd.DataFrame:
        chiamate[codice] += 1
        if chiamate[codice] <= len(errori.get(codice, [])):
            raise errori[codice][chiamate[codice] - 1]
        return pd.DataFrame({"t2m_c": [1.0]})

    tabelle, fallite, non_tentate = aggiorna._per_stazione(list("ABCDE"), una)
    assert sorted(tabelle) == ["A", "B"] and fallite == ["C", "D", "E"] and non_tentate == []
    assert chiamate == {"A": 2, "B": 1, "C": 2, "D": 1, "E": 1}
    assert aggiorna._transitorio(requests.exceptions.ChunkedEncodingError("interrotta"))
    assert not aggiorna._transitorio(requests.exceptions.SSLError("certificato"))


class _FuturoInCoda(Future):
    """Parte solo quando se ne chiede l'esito, se nel frattempo non e' stato annullato."""

    def __init__(self, funzione: Any, codice: str) -> None:
        super().__init__()
        self._lavoro = (funzione, codice)

    def result(self, timeout: float | None = None) -> Any:
        if not self.done() and self.set_running_or_notify_cancel():
            funzione, codice = self._lavoro
            try:
                self.set_result(funzione(codice))
            except Exception as errore:
                self.set_exception(errore)
        return super().result(timeout)


class _EsecutoreInOrdine:
    """Al posto di ThreadPoolExecutor: ogni richiesta parte quando se ne chiede l'esito, quindi
    le successive restano in coda (annullabili); quelle di `gia_finite` finiscono subito, come
    stazioni gia' scaricate da altri thread."""

    def __init__(self, gia_finite: set[str]) -> None:
        self.gia_finite = gia_finite

    def __call__(self, max_workers: int) -> _EsecutoreInOrdine:
        return self

    def __enter__(self) -> _EsecutoreInOrdine:
        return self

    def __exit__(self, *errore: object) -> None:
        return None

    def submit(self, funzione: Any, codice: str) -> Future:
        futuro = _FuturoInCoda(funzione, codice)
        if codice in self.gia_finite:
            futuro.result()
        return futuro


def test_dopo_troppe_fallite_di_fila_le_restanti_non_si_tentano(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Quando C chiude la serie di fallite D e' gia' scaricata: resta buona; E e F non partono.
    monkeypatch.setattr(aggiorna, "ThreadPoolExecutor", _EsecutoreInOrdine({"D"}))
    monkeypatch.setattr(aggiorna, "FALLITE_DI_FILA", 2)
    errori = {codice: requests.ReadTimeout(codice) for codice in "BC"}
    tabelle, fallite, non_tentate = aggiorna._per_stazione(
        list("ABCDEF"), _tabella_o_errore(errori)
    )
    assert list(tabelle) == ["A", "D"] and fallite == ["B", "C"] and non_tentate == ["E", "F"]
    # Nessuna risposta fra le tentate e le altre annullate: la rete non risponde.
    tutte = {codice: requests.ReadTimeout(codice) for codice in "ABCD"}
    with pytest.raises(requests.ReadTimeout, match="A"):
        aggiorna._per_stazione(list("ABCD"), _tabella_o_errore(tutte))


def _voce(fonte: str, cella: int, variabili: tuple[str, ...] = ("t2m", "tp6")) -> StazioneCella:
    return StazioneCella(
        fonte=fonte,
        id=f"{fonte}{cella}",
        nome="",
        lat=46.5,
        lon=11.3,
        quota_m=1000.0,
        cella=cella,
        riga=0,
        colonna=cella,
        quota_cella_m=1000.0,
        variabili=variabili,
    )


def test_copertura_per_rete_negli_ultimi_slot() -> None:
    # Per stazione: tre stazioni, sei slot di cui contano gli ultimi quattro.
    stazioni = [_voce("dwd", 0), _voce("dwd", 1), _voce("arpav", 2)]
    valori = {nome: np.full((6, 3), np.nan) for nome in ("t2m", "tp6")}
    valori["t2m"][-4:, 0] = 1.0
    valori["t2m"][-1, 1] = 2.0
    valori["t2m"][0, 2] = 5.0
    # Pioggia zero: e' un valore, non un buco.
    valori["tp6"][-2:, 2] = 0.0
    assert aggiorna.valori_per_rete(stazioni, valori, punti=True) == {
        "dwd": {
            "colonne": {"t2m": 2, "tp6": 2},
            "con_valore": {"t2m": [1, 1, 1, 2], "tp6": [0, 0, 0, 0]},
        },
        "arpav": {
            "colonne": {"t2m": 1, "tp6": 1},
            "con_valore": {"t2m": [0, 0, 0, 0], "tp6": [0, 0, 1, 1]},
        },
    }
    # Per cella: la rete conta le celle a cui da' la variabile.
    celle = [_voce("dwd", 0, ("t2m",)), _voce("dwd", 0, ("tp6",)), _voce("arpav", 1)]
    valori = {nome: np.ones((4, 2)) for nome in ("t2m", "tp6")}
    valori["tp6"][:, 1] = np.nan
    assert aggiorna.valori_per_rete(celle, valori, punti=False) == {
        "dwd": {"colonne": {"t2m": 1, "tp6": 1}, "con_valore": {"t2m": [1] * 4, "tp6": [1] * 4}},
        "arpav": {"colonne": {"t2m": 1, "tp6": 1}, "con_valore": {"t2m": [1] * 4, "tp6": [0] * 4}},
    }


def test_buchi_delle_reti_in_intervalli_di_slot() -> None:
    stazioni = [_voce("dwd", 0), _voce("dwd", 1), _voce("arpav", 2)]
    valori = {nome: np.full((6, 3), np.nan) for nome in ("t2m", "tp6")}
    valori["t2m"][:, 0] = 1.0
    # Due buchi di tutta la rete DWD per t2m: il primo slot e il quarto.
    valori["t2m"][[0, 3], 0] = np.nan
    valori["tp6"][-2:, 2] = 0.0
    istanti = [datetime(2026, 12, 4) + timedelta(hours=6 * passo) for passo in range(6)]
    slot = [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in istanti]
    conteggi = aggiorna.valori_per_rete(stazioni, valori, punti=True, istanti=istanti)
    assert conteggi["dwd"]["buchi"] == {
        "t2m": [[slot[0], slot[0]], [slot[3], slot[3]]],
        "tp6": [[slot[0], slot[5]]],
    }
    assert conteggi["arpav"]["buchi"] == {"t2m": [[slot[0], slot[5]]], "tp6": [[slot[0], slot[3]]]}
    # Senza istanti come prima.
    assert "buchi" not in aggiorna.valori_per_rete(stazioni, valori, punti=True)["dwd"]


class _StoricoFinto:
    """Lo store storico come lo legge main(): slot, ultimo istante e attributi."""

    def __init__(self, fine: datetime) -> None:
        self.sizes = {"slot": 8}
        self.attrs: dict[str, Any] = {}
        self._fine = fine

    def __getitem__(self, nome: str) -> SimpleNamespace:
        return SimpleNamespace(values=np.array([np.datetime64(self._fine, "ns")]))

    def __enter__(self) -> _StoricoFinto:
        return self

    def __exit__(self, *errore: object) -> None:
        return None


@pytest.mark.parametrize(
    ("errori", "riga", "esito", "copertura"),
    [
        ({}, "bolzano: 3 stazioni su 3\n", 0, "completo"),
        (
            {"B": requests.Timeout("lenta")},
            "bolzano: 2 stazioni su 3, richieste fallite per 1: B\n",
            aggiorna.USCITA_PARZIALE,
            "parziale",
        ),
        (
            {codice: requests.Timeout("lenta") for codice in "ABC"},
            "bolzano: ERRORE Timeout: lenta\n",
            1,
            "reti ferme",
        ),
    ],
)
def test_il_riepilogo_della_rete_conta_le_stazioni_fallite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    errori: dict[str, Exception],
    riga: str,
    esito: int,
    copertura: str,
) -> None:
    celle = [
        StazioneCella(
            fonte="bolzano",
            id=codice,
            nome=codice,
            lat=46.5,
            lon=11.3,
            quota_m=1000.0,
            cella=indice,
            riga=0,
            colonna=indice,
            quota_cella_m=1000.0,
        )
        for indice, codice in enumerate("ABC")
    ]
    fine = aggiorna.ultimo_slot(datetime.now(UTC)) - timedelta(days=1)
    scritto: dict[str, Any] = {}

    def valori_alle_celle(serie: dict, celle: list, istanti: list) -> dict[str, np.ndarray]:
        scritto["serie"] = sorted(serie)
        return {nome: np.full((len(istanti), 3), np.nan) for nome in ("t2m", "tp6")}

    def scarica_bolzano(sessione: Any, ids: list[str], da: datetime, a: datetime) -> tuple:
        return aggiorna._per_stazione(ids, _tabella_o_errore(errori))

    monkeypatch.setattr(aggiorna, "celle_dello_store", lambda percorso: celle)
    monkeypatch.setattr(aggiorna.xr, "open_zarr", lambda *argomenti, **opzioni: _StoricoFinto(fine))
    monkeypatch.setattr(aggiorna, "leggi_recente", lambda *argomenti: None)
    monkeypatch.setattr(aggiorna, "SCARICATORI", {"bolzano": scarica_bolzano})
    monkeypatch.setattr(aggiorna, "valori_alle_celle", valori_alle_celle)
    monkeypatch.setattr(
        aggiorna, "scrivi_store", lambda *argomenti, **opzioni: scritto.update(opzioni)
    )
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "radici.pem"))
    storico = tmp_path / "stazioni_6h.zarr"
    monkeypatch.setattr(sys, "argv", ["aggiorna_stazioni_ingresso.py", "--storico", str(storico)])

    assert aggiorna.main() == esito
    assert riga in capsys.readouterr().out
    # Le stazioni che hanno risposto entrano comunque, e lo store si scrive con la copertura.
    assert scritto["serie"] == [("bolzano", codice) for codice in "ABC" if codice not in errori]
    registrata = json.loads(scritto["attributi"]["copertura"])
    assert registrata["esito"] == copertura
    assert registrata["aggiornato_utc"] == scritto["attributi"]["aggiornato"]
    assert registrata["asse"] == "cella" and len(registrata["slot_utc"]) == 4
    bolzano = registrata["reti"]["bolzano"]
    assert bolzano["stazioni"] == 3 and bolzano["colonne"] == {"t2m": 3, "tp6": 3}
    assert bolzano["con_valore"] == {"t2m": [0] * 4, "tp6": [0] * 4}
    if copertura == "reti ferme":
        assert bolzano["con_dati"] == 0 and bolzano["errore"] == "Timeout: lenta"
    else:
        assert bolzano["con_dati"] == 3 - len(errori)
        assert bolzano["fallite"] == sorted(errori) and bolzano["non_tentate"] == []


@pytest.mark.parametrize(
    ("lunghe", "esito", "copertura"),
    [({"15"}, aggiorna.USCITA_PARZIALE, "parziale"), ({"1", "15"}, 1, "reti ferme")],
)
def test_le_stazioni_geosphere_scartate_contano_fra_le_fallite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lunghe: set[str],
    esito: int,
    copertura: str,
) -> None:
    # Dal 26/11/2026 l'API da' a 7 stazioni piu' valori che istanti: era "completo" con uscita 0.
    celle = [
        StazioneCella(
            fonte="geosphere",
            id=codice,
            nome=codice,
            lat=47.0,
            lon=13.0,
            quota_m=1000.0,
            cella=indice,
            riga=0,
            colonna=indice,
            quota_cella_m=1000.0,
        )
        for indice, codice in enumerate(("1", "15"))
    ]

    def valori(codice: str) -> list[float]:
        return [0.0, 1.0, 2.0] if codice in lunghe else [0.0, 1.0]

    dati = {
        "timestamps": ["2026-12-01T00:00+00:00", "2026-12-01T01:00+00:00"],
        "features": [
            _stazione(int(codice), valori(codice), valori(codice)) for codice in ("1", "15")
        ],
    }
    fine = aggiorna.ultimo_slot(datetime.now(UTC)) - timedelta(days=1)
    scritto: dict[str, Any] = {}

    def valori_alle_celle(serie: dict, celle: list, istanti: list) -> dict[str, np.ndarray]:
        return {nome: np.full((len(istanti), 2), np.nan) for nome in ("t2m", "tp6")}

    def scarica_geosphere(sessione: Any, ids: list[str], da: datetime, a: datetime) -> tuple:
        return aggiorna.scarica_geosphere(_Sessione(dati), ids, da, a)

    monkeypatch.setattr(aggiorna, "celle_dello_store", lambda percorso: celle)
    monkeypatch.setattr(aggiorna.xr, "open_zarr", lambda *argomenti, **opzioni: _StoricoFinto(fine))
    monkeypatch.setattr(aggiorna, "leggi_recente", lambda *argomenti: None)
    monkeypatch.setattr(aggiorna, "SCARICATORI", {"geosphere": scarica_geosphere})
    monkeypatch.setattr(aggiorna, "valori_alle_celle", valori_alle_celle)
    monkeypatch.setattr(
        aggiorna, "scrivi_store", lambda *argomenti, **opzioni: scritto.update(opzioni)
    )
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "radici.pem"))
    storico = tmp_path / "stazioni_6h.zarr"
    monkeypatch.setattr(sys, "argv", ["aggiorna_stazioni_ingresso.py", "--storico", str(storico)])

    assert aggiorna.main() == esito
    uscita = capsys.readouterr().out
    registrata = json.loads(scritto["attributi"]["copertura"])
    assert registrata["esito"] == copertura
    geosphere = registrata["reti"]["geosphere"]
    if copertura == "parziale":
        assert "geosphere: 1 stazioni su 2, richieste fallite per 1: 15\n" in uscita
        assert geosphere["con_dati"] == 1 and geosphere["fallite"] == ["15"]
    else:
        assert "nessuna delle 2 serie allineata" in geosphere["errore"]
    # Nessun valore nello store: tutti i suoi slot, quelli ricalcolati, sono un buco della rete.
    assert geosphere["buchi"] == {nome: [registrata["finestra_utc"]] for nome in ("t2m", "tp6")}


def test_la_copertura_riporta_anche_i_buchi_prima_degli_slot_ricalcolati(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Come il 15/11/2026 00-06 UTC: un buco di tutte le stazioni oltre i giorni che si
    # riscaricano non si riempie piu' e prima non si vedeva.
    celle = [
        StazioneCella(
            fonte="bolzano",
            id=codice,
            nome=codice,
            lat=46.5,
            lon=11.3,
            quota_m=1000.0,
            cella=indice,
            riga=0,
            colonna=indice,
            quota_cella_m=1000.0,
        )
        for indice, codice in enumerate("AB")
    ]
    ultimo = aggiorna.ultimo_slot(datetime.now(UTC))
    fine = ultimo - timedelta(days=3)
    istanti = aggiorna.slot_tra(fine + aggiorna.PASSO_SLOT, ultimo)
    valori = {nome: np.ones((len(istanti), 2), dtype=np.float32) for nome in ("t2m", "tp6")}
    valori["t2m"][2] = np.nan
    scritto: dict[str, Any] = {}

    def valori_alle_celle(serie: dict, celle: list, slot: list) -> dict[str, np.ndarray]:
        return {nome: np.full((len(slot), 2), np.nan) for nome in ("t2m", "tp6")}

    def scarica_bolzano(sessione: Any, ids: list[str], da: datetime, a: datetime) -> tuple:
        return aggiorna.EsitoRete({codice: pd.DataFrame() for codice in ids}, [], [])

    monkeypatch.setattr(aggiorna, "celle_dello_store", lambda percorso: celle)
    monkeypatch.setattr(aggiorna.xr, "open_zarr", lambda *argomenti, **opzioni: _StoricoFinto(fine))
    monkeypatch.setattr(aggiorna, "leggi_recente", lambda *argomenti: (istanti, valori))
    monkeypatch.setattr(aggiorna, "SCARICATORI", {"bolzano": scarica_bolzano})
    monkeypatch.setattr(aggiorna, "valori_alle_celle", valori_alle_celle)
    monkeypatch.setattr(
        aggiorna, "scrivi_store", lambda *argomenti, **opzioni: scritto.update(opzioni)
    )
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "radici.pem"))
    storico = tmp_path / "stazioni_6h.zarr"
    argomenti = ["aggiorna_stazioni_ingresso.py", "--storico", str(storico), "--giorni", "1"]
    monkeypatch.setattr(sys, "argv", argomenti)

    assert aggiorna.main() == 0
    slot = [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in istanti]
    registrata = json.loads(scritto["attributi"]["copertura"])
    assert registrata["esito"] == "completo"
    assert registrata["finestra_utc"] == [slot[-5], slot[-1]]
    assert registrata["reti"]["bolzano"]["buchi"] == {"t2m": [[slot[2], slot[2]]], "tp6": []}
    assert f"bolzano: t2m senza valori in {slot[2]}..{slot[2]} (1 su 1 prima" in (
        capsys.readouterr().out
    )
