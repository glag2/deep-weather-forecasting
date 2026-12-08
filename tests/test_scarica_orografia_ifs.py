"""Orografia IFS del rivale di D41 (`scripts/scarica_orografia_ifs.py`): dall'indice il solo
messaggio z al suolo con una richiesta HTTP Range, SHA-256 atteso, ritaglio sui nodi delle corse,
stessa orografia nella corsa di controllo, file con gli stessi byte a ogni esecuzione e mai
sovrascritto se diverso. Offline: mirror finto e GRIB sintetici scritti con eccodes."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from datetime import date
from pathlib import Path
from urllib.request import Request

import numpy as np
import pytest

from dwf.data.operational import GRAVITY_M_S2, OperationalRun
from scripts import archivio_operativo
from scripts import scarica_orografia_ifs as scarica

# Nodi delle corse IFS, latitudini da nord a sud come nell'archivio.
LAT_CORSE = np.round(np.arange(48.0, 45.2, -0.25), 2).astype(np.float32)
LON_CORSE = np.round(np.arange(10.5, 14.6, 0.25), 2).astype(np.float32)
# Griglia del GRIB sintetico, piu' larga del riquadro, da nord a sud e da ovest a est.
LAT_GRIB = np.arange(49.0, 44.6, -0.25)
LON_GRIB = np.arange(9.0, 16.1, 0.25)
GIORNI = (scarica.CORSA, scarica.CORSA_DI_CONTROLLO)


def _quota(lat, lon):
    return 1000.0 + 300.0 * (np.asarray(lat, np.float64) - 46.0) - 80.0 * (np.asarray(lon) - 12.0)


def _messaggio(giorno: date, *, scarto_m: float = 0.0, livello: str = "surface") -> bytes:
    """z (m2/s2) della corsa delle 00 UTC di `giorno` sulla griglia `LAT_GRIB` x `LON_GRIB` in un
    messaggio GRIB2; `scarto_m` alza il nodo 47,0 N 12,25 E."""
    import eccodes

    quota = _quota(LAT_GRIB[:, None], LON_GRIB[None, :])
    quota[np.isclose(LAT_GRIB, 47.0)[:, None] & np.isclose(LON_GRIB, 12.25)[None, :]] += scarto_m
    chiavi = {
        "Ni": LON_GRIB.size,
        "Nj": LAT_GRIB.size,
        "latitudeOfFirstGridPointInDegrees": float(LAT_GRIB[0]),
        "longitudeOfFirstGridPointInDegrees": float(LON_GRIB[0]),
        "latitudeOfLastGridPointInDegrees": float(LAT_GRIB[-1]),
        "longitudeOfLastGridPointInDegrees": float(LON_GRIB[-1]),
        "iDirectionIncrementInDegrees": 0.25,
        "jDirectionIncrementInDegrees": 0.25,
        "jScansPositively": 0,
        "iScansNegatively": 0,
        "paramId": 129,
        "typeOfLevel": livello,
        "dataDate": int(f"{giorno:%Y%m%d}"),
        "dataTime": 0,
        "step": 0,
        "bitsPerValue": 24,
    }
    if livello != "surface":
        chiavi["level"] = 500
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for chiave, valore in chiavi.items():
            eccodes.codes_set(gid, chiave, valore)
        eccodes.codes_set_values(gid, (GRAVITY_M_S2 * quota).ravel())
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def _corsa(messaggio: bytes, *, con_orografia: bool = True) -> tuple[str, bytes]:
    """Indice e GRIB remoto di una corsa: un altro campo, z a 500 hPa, poi z al suolo."""
    prima, quota_500 = b"GRIB" + b"m" * 40 + b"7777", b"GRIB" + b"q" * 30 + b"7777"
    voci = [
        {"param": "msl", "levtype": "sfc", "step": "0", "_length": len(prima)},
        {"param": "z", "levtype": "pl", "levelist": "500", "step": "0", "_length": len(quota_500)},
        {"param": "z", "levtype": "sfc", "step": "0", "_length": len(messaggio)},
    ]
    blob, righe = b"", []
    for voce, contenuto in zip(voci, (prima, quota_500, messaggio), strict=True):
        if con_orografia or (voce["param"], voce["levtype"]) != ("z", "sfc"):
            righe.append(json.dumps({**voce, "_offset": len(blob)}))
        blob += contenuto
    return "".join(f"{riga}\n" for riga in righe), blob


class _Risposta(io.BytesIO):
    def __init__(self, dati: bytes, stato: int, intestazioni: dict[str, str]) -> None:
        super().__init__(dati)
        self.status = stato
        self.headers = {"Content-Length": str(len(dati)), **intestazioni}


def _mirror(corse: dict[date, tuple[str, bytes]], richieste: list, *, rispetta_range: bool):
    """`open_with_retry` finta del mirror AWS: gli indici interi, del GRIB l'intervallo chiesto
    (tutto il file se non `rispetta_range`)."""
    remoti = {}
    for giorno, (indice, blob) in corse.items():
        corsa = OperationalRun(giorno, 0, 0)
        remoti[corsa.index_url] = ("indice", indice.encode("utf-8"))
        remoti[corsa.grib_url] = ("grib", blob)

    def apri(richiesta: Request) -> _Risposta:
        tipo, dati = remoti[richiesta.full_url]
        intervallo = richiesta.get_header("Range")
        richieste.append((tipo, intervallo))
        if intervallo is None or not rispetta_range:
            return _Risposta(dati, 200, {})
        inizio, fine = (int(valore) for valore in intervallo.removeprefix("bytes=").split("-"))
        contenuto = f"bytes {inizio}-{fine}/{len(dati)}"
        return _Risposta(dati[inizio : fine + 1], 206, {"Content-Range": contenuto})

    return apri


def _prepara(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    messaggi: dict[date, bytes],
    *,
    con_orografia: bool = True,
    rispetta_range: bool = True,
) -> tuple[list, Path]:
    """Archivio delle corse con i loro nodi, SHA-256 attesi dei `messaggi`, mirror finto e riga di
    comando; restituisce le richieste al mirror e il file da scrivere."""
    cartella = tmp_path / "corse"
    cartella.mkdir()
    np.savez(cartella / "2026020700_ifs_dolomiti.npz", latitudini=LAT_CORSE, longitudini=LON_CORSE)
    monkeypatch.setattr(scarica, "CARTELLA_CORSE_IFS", cartella)
    attesi = {
        giorno: hashlib.sha256(messaggio).hexdigest() for giorno, messaggio in messaggi.items()
    }
    monkeypatch.setattr(scarica, "SHA256_DEI_MESSAGGI", attesi)
    richieste: list = []
    corse = {
        giorno: _corsa(messaggio, con_orografia=con_orografia)
        for giorno, messaggio in messaggi.items()
    }
    finta = _mirror(corse, richieste, rispetta_range=rispetta_range)
    monkeypatch.setattr(scarica, "open_with_retry", finta)
    monkeypatch.setattr(archivio_operativo, "open_with_retry", finta)
    uscita = tmp_path / scarica.NOME_OROGRAFIA
    argomenti = ["scarica_orografia_ifs.py", "--fonte", "aws", "--uscita", str(uscita)]
    monkeypatch.setattr(sys, "argv", argomenti)
    return richieste, uscita


def test_salva_la_quota_ifs_sui_nodi_delle_corse_dal_solo_messaggio_z_al_suolo(
    tmp_path, monkeypatch, capsys
):
    messaggi = {giorno: _messaggio(giorno) for giorno in GIORNI}
    richieste, uscita = _prepara(tmp_path, monkeypatch, messaggi)
    scarica.main()
    # Di ogni corsa l'indice e il solo messaggio z al suolo, con un intervallo di byte.
    lunghezza = len(messaggi[scarica.CORSA])
    inizio = len(_corsa(messaggi[scarica.CORSA])[1]) - lunghezza
    assert richieste == [("indice", None), ("grib", f"bytes={inizio}-{inizio + lunghezza - 1}")] * 2
    sha256 = {giorno: hashlib.sha256(messaggi[giorno]).hexdigest() for giorno in GIORNI}
    with np.load(uscita, allow_pickle=False) as dati:
        assert set(dati.files) == {"latitudini", "longitudini", "quota_m", *scarica.PROVENIENZA}
        np.testing.assert_array_equal(dati["latitudini"], LAT_CORSE)
        np.testing.assert_array_equal(dati["longitudini"], LON_CORSE)
        attesa = _quota(LAT_CORSE[:, None], LON_CORSE[None, :])
        np.testing.assert_allclose(dati["quota_m"], attesa, atol=1e-3)
        assert str(dati["url"]) == OperationalRun(scarica.CORSA, 0, 0).grib_url
        assert str(dati["sha256_messaggio"]) == sha256[scarica.CORSA]
        assert sha256[scarica.CORSA_DI_CONTROLLO] in str(dati["controllo"])
    # Rieseguito: stessi byte, il file resta com'e'; uno diverso non si sovrascrive.
    contenuto = uscita.read_bytes()
    scarica.main()
    assert uscita.read_bytes() == contenuto
    assert "gia' presente e identico" in capsys.readouterr().out
    uscita.write_bytes(contenuto + b"altro")
    with pytest.raises(scarica.OrografiaError, match="altro contenuto"):
        scarica.main()
    assert uscita.read_bytes() == contenuto + b"altro"


@pytest.mark.parametrize(
    ("caso", "errore"),
    [
        ("sha256 diverso", "SHA-256"),
        ("orografia cambiata", "differisce"),
        ("indice senza z al suolo", "non ha il geopotenziale al suolo"),
        ("Range ignorato", "non ha rispettato Range"),
        ("z in quota", "non e' la z al suolo"),
        ("corsa di un altro giorno", "non e' la z al suolo"),
    ],
)
def test_senza_il_messaggio_giusto_o_la_stessa_orografia_non_scrive_nulla(
    tmp_path, monkeypatch, caso, errore
):
    messaggi = {giorno: _messaggio(giorno) for giorno in GIORNI}
    if caso == "orografia cambiata":
        messaggi[scarica.CORSA_DI_CONTROLLO] = _messaggio(scarica.CORSA_DI_CONTROLLO, scarto_m=10.0)
    elif caso == "z in quota":
        messaggi[scarica.CORSA] = _messaggio(scarica.CORSA, livello="isobaricInhPa")
    elif caso == "corsa di un altro giorno":
        messaggi[scarica.CORSA] = _messaggio(date(2026, 4, 16))
    _, uscita = _prepara(
        tmp_path,
        monkeypatch,
        messaggi,
        con_orografia=caso != "indice senza z al suolo",
        rispetta_range=caso != "Range ignorato",
    )
    if caso == "sha256 diverso":
        monkeypatch.setattr(scarica, "SHA256_DEI_MESSAGGI", dict.fromkeys(GIORNI, "0" * 64))
    with pytest.raises(scarica.OrografiaError, match=errore):
        scarica.main()
    assert not uscita.exists()


def test_il_file_ha_gli_stessi_byte_a_ogni_esecuzione():
    voci = {"quota_m": np.arange(6.0).reshape(2, 3), "url": np.array("https://esempio")}
    contenuto = scarica.npz_riproducibile(voci)
    assert scarica.npz_riproducibile(voci) == contenuto
    with zipfile.ZipFile(io.BytesIO(contenuto)) as archivio:
        assert {voce.date_time for voce in archivio.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    with np.load(io.BytesIO(contenuto), allow_pickle=False) as dati:
        np.testing.assert_array_equal(dati["quota_m"], voci["quota_m"])
        assert str(dati["url"]) == "https://esempio"
