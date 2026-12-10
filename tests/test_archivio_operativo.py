"""Archivio IFS operativo: un indice salvato senza tutti i campi non blocca la corsa per sempre.

Senza rete: mirror finto con l'indice JSON Lines dei 15 campi e messaggi GRIB finti.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request

import pytest

from dwf.data import features
from dwf.data.operational import ANALYSIS_FIELDS, OperationalRun
from scripts import archivio_operativo as archivio

# La corsa del 30/11/2026 18z: ECMWF pubblico' prima l'indice con `sd` al posto di `sf`.
CORSA = OperationalRun(date(2026, 11, 30), 18, 0, "oper", "aws")
CHIAVE = "20261130/18z/0h"


def _corsa_finta(
    al_posto: dict[str, str] | None = None,
    aggiunti: tuple[tuple[str, str, int | None], ...] = (),
) -> tuple[str, bytes]:
    """Indice dei 15 campi a step 0, piu' i messaggi `aggiunti` in fondo, e GRIB remoto;
    `al_posto` cambia il `param` di qualcuno."""
    righe, blob = [], b""
    for numero, (parametro, tipo, livello) in enumerate([*ANALYSIS_FIELDS.values(), *aggiunti]):
        messaggio = b"GRIB" + bytes([numero]) * (20 + numero) + b"7777"
        voce = {
            "param": (al_posto or {}).get(parametro, parametro),
            "levtype": tipo,
            "step": "0",
            "_offset": len(blob),
            "_length": len(messaggio),
        }
        if livello is not None:
            voce["levelist"] = str(livello)
        righe.append(json.dumps(voce))
        blob += messaggio
    return "\n".join(righe) + "\n", blob


class _Risposta(io.BytesIO):
    def __init__(self, dati: bytes, intervallo: tuple[int, int] | None, totale: int) -> None:
        super().__init__(dati)
        self.status = 200 if intervallo is None else 206
        self.headers = {"Content-Length": str(len(dati))}
        if intervallo is not None:
            self.headers["Content-Range"] = f"bytes {intervallo[0]}-{intervallo[1]}/{totale}"


def _mirror(indice: str, blob: bytes, richieste: list[str]):
    """`open_with_retry` finta: l'indice senza Range, i messaggi del GRIB con Range."""

    def apri(richiesta: Request) -> _Risposta:
        intervallo = richiesta.get_header("Range")
        if intervallo is None:
            richieste.append("indice")
            return _Risposta(indice.encode("utf-8"), None, 0)
        richieste.append("grib")
        inizio, fine = (int(valore) for valore in intervallo.removeprefix("bytes=").split("-"))
        return _Risposta(blob[inizio : fine + 1], (inizio, fine), len(blob))

    return apri


def _archivia(radice: Path) -> None:
    argomenti = SimpleNamespace(root=radice, fields=None, stream=None, source="aws", dry_run=False)
    archivio.archive_date(argomenti, CORSA.run_date, [CORSA.run_hour], [0])


@pytest.mark.parametrize("taglio", [None, 40])
def test_indice_salvato_incompleto_si_mette_da_parte_e_si_riscarica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taglio: int | None
) -> None:
    vecchio, _ = _corsa_finta({"sf": "sd"})
    # Anche un indice troncato (riga JSON a meta') non si riusa.
    vecchio = vecchio[:taglio] if taglio else vecchio
    giusto, blob = _corsa_finta()
    cartella = tmp_path / CORSA.date_token / "18z"
    cartella.mkdir(parents=True)
    indice = cartella / f"{CORSA.stem}.index"
    indice.write_text(vecchio, encoding="utf-8")
    richieste: list[str] = []
    monkeypatch.setattr(archivio, "open_with_retry", _mirror(giusto, blob, richieste))

    _archivia(tmp_path)

    assert richieste.count("indice") == 1
    assert indice.read_text(encoding="utf-8") == giusto
    (da_parte,) = cartella.glob(f"{CORSA.stem}.index.incompleto-*")
    assert da_parte.read_text(encoding="utf-8") == vecchio
    voce = archivio.load_manifest(tmp_path / "manifest.json")[CHIAVE]
    assert voce["analysis_fields_missing"] == [] and voce["index_bytes"] == len(giusto)
    assert (cartella / f"{CORSA.stem}.selected.grib2").read_bytes() == blob


def test_finche_il_mirror_lo_da_incompleto_si_richiede_a_ogni_giro_senza_doppioni(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    incompleto, blob = _corsa_finta({"sf": "sd"})
    richieste: list[str] = []
    monkeypatch.setattr(archivio, "open_with_retry", _mirror(incompleto, blob, richieste))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Campi mancanti: sf"):
            _archivia(tmp_path)
    cartella = tmp_path / CORSA.date_token / "18z"
    assert richieste == ["indice", "indice"]
    assert not (cartella / f"{CORSA.stem}.index").exists()
    assert len(list(cartella.glob("*.incompleto-*"))) == 1
    assert not (tmp_path / "manifest.json").exists()
    # Quando ECMWF lo corregge, il giro dopo completa la corsa.
    giusto, blob = _corsa_finta()
    monkeypatch.setattr(archivio, "open_with_retry", _mirror(giusto, blob, richieste))
    _archivia(tmp_path)
    assert CHIAVE in archivio.load_manifest(tmp_path / "manifest.json")


def test_indice_salvato_completo_si_riusa_senza_chiederlo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Come quello copiato da scarica_campi_quota_ifs.py: niente richiesta dell'indice.
    giusto, blob = _corsa_finta()
    cartella = tmp_path / CORSA.date_token / "18z"
    cartella.mkdir(parents=True)
    (cartella / f"{CORSA.stem}.index").write_text(giusto, encoding="utf-8")
    richieste: list[str] = []
    monkeypatch.setattr(archivio, "open_with_retry", _mirror(giusto, blob, richieste))
    _archivia(tmp_path)
    assert richieste and "indice" not in richieste
    assert not list(cartella.glob("*.incompleto-*"))


def test_il_manifest_si_scrive_anche_col_file_bloccato_un_attimo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Raccoglitore del 23/10 e del 19/11: WinError 5 sostituendo manifest.json, giro perso.
    monkeypatch.setattr(features.time, "sleep", lambda secondi: None)
    sostituisci = Path.replace
    tentativi: list[str] = []

    def bloccato(self: Path, destinazione: Path) -> Path:
        tentativi.append(self.name)
        if len(tentativi) < 3:
            raise PermissionError(13, "Accesso negato")
        return sostituisci(self, destinazione)

    monkeypatch.setattr(Path, "replace", bloccato)
    archivio.write_manifest(tmp_path / "manifest.json", {CHIAVE: {"index_bytes": 7}})
    assert tentativi == ["manifest.json.part"] * 3
    assert archivio.load_manifest(tmp_path / "manifest.json") == {CHIAVE: {"index_bytes": 7}}


# I 6 campi della griglia globale prima di 50r1: gh al posto di z a 250 e 850 hPa.
GLOBALI = ("u250", "v250", "z250", "u500", "v500", "z850")
MESSAGGI_GLOBALI = (
    ("u", "pl", 250),
    ("v", "pl", 250),
    ("gh", "pl", 250),
    ("u", "pl", 500),
    ("v", "pl", 500),
    ("gh", "pl", 850),
)


def test_i_campi_della_griglia_globale_si_archiviano_a_parte_solo_se_chiesti(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    indice, blob = _corsa_finta(aggiunti=MESSAGGI_GLOBALI)
    voci = [json.loads(riga) for riga in indice.splitlines()]
    primo_globale = voci[len(ANALYSIS_FIELDS)]["_offset"]
    richieste: list[str] = []
    monkeypatch.setattr(archivio, "open_with_retry", _mirror(indice, blob, richieste))
    monkeypatch.setattr(sys, "argv", ["archivio_operativo.py", "--fields", *GLOBALI])
    assert archivio.parse_args().fields == list(GLOBALI)

    globale = tmp_path / "operational_archive_globale"
    argomenti = SimpleNamespace(
        root=globale, fields=GLOBALI, stream=None, source="aws", dry_run=False
    )
    archivio.archive_date(argomenti, CORSA.run_date, [CORSA.run_hour], [0])
    voce = archivio.load_manifest(globale / "manifest.json")[CHIAVE]
    assert voce["selected_fields"] == list(GLOBALI)
    assert voce["alternative_fields"] == ["z250", "z850"]
    assert voce["analysis_fields_missing"] == []
    cartella = globale / CORSA.date_token / "18z"
    assert (cartella / f"{CORSA.stem}.selected.grib2").read_bytes() == blob[primo_globale:]
    assert richieste.count("grib") == len(GLOBALI)

    # L'archivio dei 15 canali della stessa corsa non cambia: ne' i messaggi ne' le alternative.
    _archivia(tmp_path / "quindici")
    voce = archivio.load_manifest(tmp_path / "quindici" / "manifest.json")[CHIAVE]
    assert voce["selected_fields"] == list(ANALYSIS_FIELDS) and voce["alternative_fields"] == []
    cartella = tmp_path / "quindici" / CORSA.date_token / "18z"
    assert (cartella / f"{CORSA.stem}.selected.grib2").read_bytes() == blob[:primo_globale]


def test_la_copia_pc_si_firma_e_gli_altri_host_no(monkeypatch) -> None:
    monkeypatch.setattr(archivio, "_FIRMA_PC", lambda rinnova=False: "sv=1&sig=x")
    copia = OperationalRun(date(2025, 12, 1), 0, 0, "oper", "pc")
    assert archivio.firma_pc(copia.index_url) == f"{copia.index_url}?sv=1&sig=x"
    # Un token gia' in coda si sostituisce, non si accoda.
    assert archivio.firma_pc(f"{copia.grib_url}?sv=0&sig=vecchia") == f"{copia.grib_url}?sv=1&sig=x"
    assert archivio.firma_pc(CORSA.index_url) == CORSA.index_url


def test_un_403_della_copia_pc_rinnova_il_token_una_volta(monkeypatch) -> None:
    from urllib.error import HTTPError

    chiesti: list[bool] = []

    def firma(rinnova=False):
        chiesti.append(rinnova)
        return f"sig={len(chiesti)}"

    aperti: list[str] = []
    sempre_403 = False

    def apri(richiesta, timeout):
        aperti.append(richiesta.full_url)
        if sempre_403 or len(aperti) == 1:
            raise HTTPError(richiesta.full_url, 403, "scaduto", {}, io.BytesIO(b""))
        return io.BytesIO(b"ok")

    monkeypatch.setattr(archivio, "_FIRMA_PC", firma)
    monkeypatch.setattr(archivio, "urlopen", apri)
    url = OperationalRun(date(2025, 12, 1), 0, 0, "oper", "pc").index_url
    assert archivio.open_with_retry(Request(url)).read() == b"ok"
    assert chiesti == [False, True] and aperti == [f"{url}?sig=1", f"{url}?sig=2"]
    # Un 403 anche col token nuovo non e' un token scaduto: si propaga senza altri giri.
    aperti.clear()
    sempre_403 = True
    with pytest.raises(HTTPError):
        archivio.open_with_retry(Request(url))
    assert aperti == [f"{url}?sig=3", f"{url}?sig=4"]


def test_una_connessione_chiusa_senza_risposta_si_riprova(monkeypatch) -> None:
    from http.client import RemoteDisconnected
    from urllib.error import URLError

    pause: list[float] = []
    tentativi: list[int] = []

    def apri(richiesta, timeout):
        tentativi.append(1)
        if len(tentativi) == 1:
            raise RemoteDisconnected("chiusa")
        if len(tentativi) == 2:
            raise URLError("timed out")
        return io.BytesIO(b"ok")

    monkeypatch.setattr(archivio, "urlopen", apri)
    monkeypatch.setattr(archivio.time, "sleep", pause.append)
    assert archivio.open_with_retry(Request("https://esempio.invalid/x")).read() == b"ok"
    assert pause == [5.0, 10.0]
    # Oltre i tentativi consentiti l'errore si propaga.
    tentativi.clear()
    monkeypatch.setattr(archivio, "urlopen", lambda richiesta, timeout: (_ for _ in ()).throw(
        RemoteDisconnected("chiusa")))
    with pytest.raises(RemoteDisconnected):
        archivio.open_with_retry(Request("https://esempio.invalid/x"))
