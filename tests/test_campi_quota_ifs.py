"""Campi in quota delle analisi IFS (u/v 850-700, q850): mappatura, backfill, decodifica, store.

Senza rete e senza GRIB veri: indici JSON Lines e messaggi GRIB2 finti, gruppi cfgrib sintetici,
decodifica simulata nella conversione.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import archivio_operativo
import scarica_campi_quota_ifs as backfill
from converti_archivio_ifs import inizializza_store, scrivi_slot
from converti_campi_quota_ifs import controlla_destinazione, converti_quota

from dwf.data.archivio_ifs import (
    ConversioneIFSException,
    estrai_campi_gruppi,
    estrai_campi_quota,
)
from dwf.data.operational import (
    ANALYSIS_FIELDS,
    ARCHIVED_SOURCE,
    EXTENSION_FIELDS,
    IndexEntry,
    OperationalRun,
    missing_analysis_fields,
    selected_analysis_bytes,
    selected_analysis_entries,
)

CAMPI_QUOTA = ("u850", "v850", "q850", "u700", "v700")
QUINDICI = {
    "d2m": ("2d", "sfc", None), "msl": ("msl", "sfc", None), "q700": ("q", "pl", 700),
    "sd": ("sd", "sfc", None), "sf": ("sf", "sfc", None), "sp": ("sp", "sfc", None),
    "t2m": ("2t", "sfc", None), "t500": ("t", "pl", 500), "t850": ("t", "pl", 850),
    "tcc": ("tcc", "sfc", None), "tcwv": ("tcwv", "sfc", None), "tp": ("tp", "sfc", None),
    "u10": ("10u", "sfc", None), "v10": ("10v", "sfc", None), "z500": ("z", "pl", 500),
}
# Messaggi della corsa finta, nell'ordine del file: contratto, estensione e campi da ignorare.
MESSAGGI = (
    ("2t", "sfc", None), ("u", "pl", 500), ("u", "pl", 850), ("gh", "pl", 850),
    ("q", "pl", 850), ("w", "pl", 850), ("v", "pl", 850), ("q", "pl", 700),
    ("u", "pl", 700), ("t", "pl", 700), ("v", "pl", 700), ("r", "pl", 700),
)


def _messaggio(numero: int) -> bytes:
    corpo = bytes([numero]) * (37 + 11 * numero)
    lunghezza = 16 + len(corpo) + 4
    return b"GRIB\x00\x00\x00\x02" + lunghezza.to_bytes(8, "big") + corpo + b"7777"


def _corsa_finta(giorno: str = "20251121", ora: str = "0000", stream: str = "oper"):
    """GRIB remoto finto e righe del suo indice (stessa forma del mirror ECMWF)."""
    blob = b""
    righe = []
    for numero, (parametro, tipo, livello) in enumerate(MESSAGGI):
        messaggio = _messaggio(numero)
        voce = {
            "domain": "g", "date": giorno, "time": ora, "expver": "0001", "class": "od",
            "type": "fc", "stream": stream, "step": "0", "levtype": tipo, "param": parametro,
            "_offset": len(blob), "_length": len(messaggio),
        }
        if livello is not None:
            voce["levelist"] = str(livello)
        righe.append(json.dumps(voce))
        blob += messaggio
    return blob, "\n".join(righe) + "\n"


def _voci(righe: str) -> tuple[IndexEntry, ...]:
    return tuple(IndexEntry.from_record(json.loads(riga)) for riga in righe.splitlines())


# --------------------------------------------------------------------------- mappatura


def test_mappatura_estensione_e_15_canali_invariati() -> None:
    assert dict(ANALYSIS_FIELDS) == QUINDICI
    assert EXTENSION_FIELDS == {
        "u850": ("u", "pl", 850), "v850": ("v", "pl", 850), "q850": ("q", "pl", 850),
        "u700": ("u", "pl", 700), "v700": ("v", "pl", 700),
    }
    assert tuple(EXTENSION_FIELDS) == CAMPI_QUOTA
    assert not set(EXTENSION_FIELDS) & set(ANALYSIS_FIELDS)
    assert backfill.CAMPI_QUOTA == CAMPI_QUOTA


def test_selezione_dei_soli_cinque_messaggi_in_quota() -> None:
    _, righe = _corsa_finta()
    voci = _voci(righe)
    scelte = selected_analysis_entries(voci, 0, CAMPI_QUOTA)
    assert [(voce.parameter, voce.level_hpa) for voce in scelte] == [
        ("u", 850), ("q", 850), ("v", 850), ("u", 700), ("v", 700)
    ]
    assert [voce.offset for voce in scelte] == sorted(voce.offset for voce in scelte)
    assert selected_analysis_bytes(voci, 0, CAMPI_QUOTA) == sum(voce.length for voce in scelte)
    assert missing_analysis_fields(voci, 0, CAMPI_QUOTA) == ()
    # Di default restano i 15 canali del contratto: l'estensione non entra mai da sola.
    assert set(missing_analysis_fields(voci)) == set(ANALYSIS_FIELDS) - {"t2m", "q700"}
    assert {(voce.parameter, voce.level_hpa) for voce in selected_analysis_entries(voci)} == {
        ("2t", None), ("q", 700)
    }
    assert selected_analysis_entries(voci, 6, CAMPI_QUOTA) == ()

    senza = tuple(voce for voce in voci if (voce.parameter, voce.level_hpa) != ("u", 700))
    assert missing_analysis_fields(senza, 0, CAMPI_QUOTA) == ("u700",)
    with pytest.raises(ValueError, match="u700"):
        selected_analysis_bytes(senza, 0, CAMPI_QUOTA)


def test_archivio_operativo_accetta_i_campi_in_quota_solo_se_chiesti(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["archivio_operativo.py", "--fields", *CAMPI_QUOTA])
    assert archivio_operativo.parse_args().fields == list(CAMPI_QUOTA)
    monkeypatch.setattr(sys, "argv", ["archivio_operativo.py", "--fields", "t2m", "tp"])
    assert archivio_operativo.parse_args().fields == ["t2m", "tp"]
    monkeypatch.setattr(sys, "argv", ["archivio_operativo.py"])
    assert archivio_operativo.parse_args().fields is None


# --------------------------------------------------------------------------- backfill


class _RispostaRange:
    def __init__(self, url: str, dati: bytes, inizio: int, fine: int, totale: int) -> None:
        self.status = 206
        self.headers = {"Content-Range": f"bytes {inizio}-{fine}/{totale}"}
        self._url = url
        self._flusso = io.BytesIO(dati)

    def read(self, quanti: int = -1) -> bytes:
        return self._flusso.read(quanti)

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self._flusso.close()

    def __enter__(self) -> _RispostaRange:
        return self

    def __exit__(self, *errore) -> bool:
        return False


def _mirror_finto(blob: bytes, chieste: list[tuple[int, int]], guasta: bool = False):
    def apri(richiesta: Request):
        intervallo = richiesta.get_header("Range")
        assert intervallo is not None, f"richiesta senza Range: {richiesta.full_url}"
        inizio, fine = (int(valore) for valore in intervallo.removeprefix("bytes=").split("-"))
        chieste.append((inizio, fine))
        dati = blob[inizio : fine + 1]
        if guasta:
            dati = dati[:-4] + b"XXXX"
        return _RispostaRange(richiesta.full_url, dati, inizio, fine, len(blob))

    return apri


def _archivio_base(cartella: Path, righe: str, giorno: date = date(2025, 11, 21), ora: int = 0):
    """Archivio dei 15 canali finto con una corsa a step 0 e il suo indice."""
    corsa = OperationalRun(giorno, ora, 0, "oper", "aws")
    indice = cartella / corsa.date_token / f"{ora:02d}z" / f"{corsa.stem}.index"
    indice.parent.mkdir(parents=True, exist_ok=True)
    indice.write_text(righe, encoding="utf-8")
    chiave = f"{corsa.date_token}/{ora:02d}z/0h"
    voce = {
        "date": giorno.isoformat(), "hour": ora, "step_hours": 0, "stream": "oper",
        "source": "aws", "index": str(indice), "grib": str(indice.with_suffix(".grib2")),
        "analysis_fields_missing": [],
    }
    archivio_operativo.write_manifest(cartella / "manifest.json", {chiave: voce})
    return chiave


def test_backfill_chiede_solo_i_cinque_intervalli_e_li_archivia(tmp_path, monkeypatch) -> None:
    blob, righe = _corsa_finta()
    base, quota = tmp_path / "storico", tmp_path / "quota"
    chiave = _archivio_base(base, righe)
    chieste: list[tuple[int, int]] = []
    monkeypatch.setattr(archivio_operativo, "open_with_retry", _mirror_finto(blob, chieste))

    analisi = backfill.analisi_archiviate([base])
    assert [corsa for corsa, _ in backfill.corse_da_scaricare(analisi, quota)] == [chiave]
    backfill.scarica_corsa(chiave, analisi[chiave], quota)

    attese = selected_analysis_entries(_voci(righe), 0, CAMPI_QUOTA)
    assert chieste == [(voce.offset, voce.offset + voce.length - 1) for voce in attese]
    corsa = OperationalRun(date(2025, 11, 21), 0, 0, "oper", "aws")
    cartella = quota / corsa.date_token / "00z"
    scaricato = (cartella / f"{corsa.stem}.selected.grib2").read_bytes()
    assert scaricato == b"".join(blob[voce.offset : voce.offset + voce.length] for voce in attese)
    assert (cartella / f"{corsa.stem}.index").read_text(encoding="utf-8") == righe
    voce = archivio_operativo.load_manifest(quota / "manifest.json")[chiave]
    assert voce["selected_fields"] == list(CAMPI_QUOTA)
    assert voce["grib_bytes"] == len(scaricato)
    assert voce["stream"] == "oper" and voce["source"] == ARCHIVED_SOURCE
    assert backfill.corse_da_scaricare(analisi, quota) == []
    # L'archivio dei 15 canali non cambia.
    assert set(archivio_operativo.load_manifest(base / "manifest.json")) == {chiave}


def test_backfill_scarta_messaggi_non_grib_senza_lasciare_traccia(tmp_path, monkeypatch) -> None:
    blob, righe = _corsa_finta()
    base, quota = tmp_path / "storico", tmp_path / "quota"
    chiave = _archivio_base(base, righe)
    monkeypatch.setattr(
        archivio_operativo, "open_with_retry", _mirror_finto(blob, [], guasta=True)
    )
    analisi = backfill.analisi_archiviate([base])
    with pytest.raises(RuntimeError, match="non e' un GRIB2"):
        backfill.scarica_corsa(chiave, analisi[chiave], quota)
    assert not list(quota.rglob("*.grib2"))
    assert chiave not in archivio_operativo.load_manifest(quota / "manifest.json")
    assert len(backfill.corse_da_scaricare(analisi, quota)) == 1


def test_url_ammesse_solo_https_verso_i_due_mirror() -> None:
    for url in (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/20251121/00z/ifs/0p25/oper/x.index",
        "https://data.ecmwf.int/forecasts/20261102/00z/ifs/0p25/oper/x.index",
    ):
        assert backfill.controlla_url(url) == url
    for url in (
        "http://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/x",
        "https://example.com/x",
        "https://user:pw@data.ecmwf.int/x",
        "https://data.ecmwf.int:8443/x",
        "file:///C:/x",
    ):
        with pytest.raises(ValueError):
            backfill.controlla_url(url)
    corsa = OperationalRun(date(2026, 3, 1), 6, 0, "scda", "aws")
    assert backfill.controlla_url(corsa.grib_url).endswith(
        "/20260301/06z/ifs/0p25/scda/20260301060000-0h-scda-fc.grib2"
    )


def _errore_http(codice: int) -> HTTPError:
    return HTTPError("https://data.ecmwf.int/x", codice, "errore", {}, io.BytesIO(b""))


def _solleva(errore: Exception):
    def apri(_richiesta):
        raise errore

    return apri


def test_le_richieste_rallentate_si_ripetono_con_attese() -> None:
    url = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/x.index"
    esiti = [_errore_http(503), _errore_http(503), _RispostaRange(url, b"", 0, 0, 1)]
    attese: list[float] = []

    def apri(_richiesta):
        esito = esiti.pop(0)
        if isinstance(esito, Exception):
            raise esito
        return esito

    risposta = backfill.apri_con_pazienza(Request(url), apri=apri, attendi=attese.append)
    assert risposta.geturl() == url
    assert len(attese) == 2 and all(0 < attesa <= 2.5 for attesa in attese)
    # Dopo i tentativi a passo costante le attese raddoppiano.
    rapidi = backfill.TENTATIVI_RAPIDI
    esiti = [_errore_http(503) for _ in range(rapidi + 2)] + [_RispostaRange(url, b"", 0, 0, 1)]
    attese = []
    backfill.apri_con_pazienza(Request(url), apri=apri, attendi=attese.append)
    assert len(attese) == rapidi + 2 and max(attese[:rapidi]) < attese[-2] < attese[-1]
    with pytest.raises(HTTPError):
        backfill.apri_con_pazienza(Request(url), apri=_solleva(_errore_http(404)))
    fuori = _RispostaRange("https://example.com/x", b"", 0, 0, 1)
    with pytest.raises(ValueError):
        backfill.apri_con_pazienza(Request(url), apri=lambda _r: fuori)


def test_il_giro_riprova_i_rallentamenti_e_continua_dopo_un_404(tmp_path) -> None:
    chiamate: list[str] = []
    errori_da_dare = {"b": [_errore_http(503)], "c": [_errore_http(404)]}

    def scarica_una(chiave, _voce, _radice):
        chiamate.append(chiave)
        if errori_da_dare.get(chiave):
            raise errori_da_dare[chiave].pop(0)

    attese: list[float] = []
    corse = [("a", {}), ("b", {}), ("c", {}), ("d", {})]
    scaricate, errori = backfill.scarica(
        corse, tmp_path, pausa_s=0.0, scarica_una=scarica_una, attendi=attese.append,
        spazio=lambda _cartella: 100.0,
    )
    assert chiamate == ["a", "b", "b", "c", "d"]
    assert scaricate == 3 and errori == ["c: HTTP 404"]
    assert backfill.ATTESA_CORSA_INIZIALE_S in attese
    with pytest.raises(backfill.SpazioInsufficiente):
        backfill.scarica(corse, tmp_path, scarica_una=scarica_una, spazio=lambda _cartella: 1.0)


# --------------------------------------------------------------------------- decodifica

LAT_GRIB = np.array([1.0, 0.0, -1.0])
LON_GRIB = np.array([359.0, 0.0, 1.0, 2.0])
LAT_H = np.array([1.0, 0.0])
LON_H = np.array([-1.0, 0.0])
ISTANTE = np.datetime64("2025-11-21T00:00:00", "ns")


def _gruppi_quota() -> list[xr.Dataset]:
    base = np.tile(np.array([10.0, 20.0, 30.0, 40.0]), (3, 1)).astype(np.float32)
    comuni = {
        "latitude": LAT_GRIB, "longitude": LON_GRIB, "valid_time": ISTANTE,
        "step": np.timedelta64(0, "ns"),
    }
    venti = xr.Dataset(
        {
            "u": (("isobaricInhPa", "latitude", "longitude"),
                  np.stack([base + 1850, base + 1700])),
            "v": (("isobaricInhPa", "latitude", "longitude"),
                  np.stack([base + 2850, base + 2700])),
        },
        coords={"isobaricInhPa": [850.0, 700.0], **comuni},
    )
    umidita = xr.Dataset(
        {"q": (("latitude", "longitude"), base + 3850)}, coords={"isobaricInhPa": 850.0, **comuni}
    )
    return [venti, umidita]


def test_decodifica_dei_cinque_campi_ritaglia_e_riordina() -> None:
    campi = estrai_campi_quota(_gruppi_quota(), LAT_H, LON_H, ISTANTE)
    assert set(campi) == set(CAMPI_QUOTA)
    # Longitudine GRIB 359 diventa -1 ed e' la prima colonna del reticolo H.
    assert campi["u850"][0].tolist() == [1860.0, 1870.0]
    assert campi["u700"][0].tolist() == [1710.0, 1720.0]
    assert campi["v850"][1].tolist() == [2860.0, 2870.0]
    assert campi["v700"][0].tolist() == [2710.0, 2720.0]
    assert campi["q850"][0].tolist() == [3860.0, 3870.0]
    assert all(valori.shape == (2, 2) for valori in campi.values())


def test_decodifica_rifiuta_livelli_istanti_e_campi_mancanti() -> None:
    gruppi = _gruppi_quota()
    gruppi[1] = gruppi[1].assign_coords(isobaricInhPa=700.0)
    with pytest.raises(ConversioneIFSException, match="q850"):
        estrai_campi_quota(gruppi, LAT_H, LON_H, ISTANTE)
    gruppi = _gruppi_quota()
    gruppi[0] = gruppi[0].drop_vars("v")
    with pytest.raises(ConversioneIFSException, match="v700"):
        estrai_campi_quota(gruppi, LAT_H, LON_H, ISTANTE)
    with pytest.raises(ConversioneIFSException, match="valid_time"):
        estrai_campi_quota(_gruppi_quota(), LAT_H, LON_H, ISTANTE + np.timedelta64(6, "h"))
    # Il GRIB in quota non contiene i 15 canali: il decodificatore del contratto lo rifiuta.
    with pytest.raises(ConversioneIFSException, match="assenti"):
        estrai_campi_gruppi(_gruppi_quota(), LAT_H, LON_H, ISTANTE)


# --------------------------------------------------------------------------- conversione

INIZIO = datetime(2025, 11, 21)
FORMA = (2, 3)
OSSERVATI = ("d2m", "msl", "q700", "sd", "sp", "t2m", "t500", "t850", "tcc", "tcwv", "u10",
             "v10", "z500")


def _griglia() -> SimpleNamespace:
    latitudini = np.array([46.0, 45.75])
    longitudini = np.array([12.0, 12.25, 12.5])
    return SimpleNamespace(region=SimpleNamespace(
        latitudes=latitudini, longitudes=longitudini, n_lat=2, n_lon=3
    ))


def _chiave(slot: int) -> str:
    istante = INIZIO + timedelta(hours=6 * slot)
    return f"{istante:%Y%m%d}/{istante:%H}z/0h"


def _sha(percorso: Path) -> str:
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def _impianto(tmp_path: Path) -> SimpleNamespace:
    """Store IFS di 4 slot (scritti 0, 1, 3) e archivio in quota con i GRIB degli slot 0 e 1."""
    store_ifs = tmp_path / "ifs.zarr"
    manifest_ifs = tmp_path / "ifs_manifest.json"
    asse = [INIZIO + timedelta(hours=6 * slot) for slot in range(4)]
    inizializza_store(store_ifs, _griglia(), asse, overwrite=False)
    voci_ifs = {}
    for slot in (0, 1, 3):
        campi = {
            nome: np.full(FORMA, 100.0 * slot + numero, dtype=np.float32)
            for numero, nome in enumerate(OSSERVATI)
        }
        scrivi_slot(store_ifs, slot, campi)
        voci_ifs[_chiave(slot)] = {
            "slot_index": slot, "valid_time": asse[slot].isoformat() + "Z",
            "source_sha256": f"sha-ifs-{slot}", "source_stream": "oper",
            "source_grib": f"grib-{slot}", "fields_written": sorted(OSSERVATI),
            "fields_unavailable": ["tp", "sf"],
        }
    archivio_operativo.write_manifest(manifest_ifs, voci_ifs)
    archivio = tmp_path / "quota"
    voci_quota = {}
    for slot in (0, 1):
        istante = asse[slot]
        grib = archivio / f"{istante:%Y%m%d}" / f"{istante:%H}z" / f"q{slot}.selected.grib2"
        grib.parent.mkdir(parents=True, exist_ok=True)
        grib.write_bytes(bytes([slot]) * 10)
        voci_quota[_chiave(slot)] = {
            "date": istante.date().isoformat(), "hour": istante.hour, "step_hours": 0,
            "stream": "oper", "grib": str(grib), "grib_sha256": _sha(grib),
            "selected_fields": list(CAMPI_QUOTA), "analysis_fields_missing": [],
        }
    archivio_operativo.write_manifest(archivio / "manifest.json", voci_quota)
    return SimpleNamespace(
        store_ifs=store_ifs, manifest_ifs=manifest_ifs, archivio=archivio,
        store=tmp_path / "ifs_quota.zarr", manifest=tmp_path / "ifs_quota_manifest.json",
    )


def _decodifica_finta(chiamate: list):
    def decodifica(percorso, latitudini, longitudini, istante):
        chiamate.append((Path(percorso).name, istante))
        valore = float(Path(percorso).read_bytes()[0])
        return {
            nome: np.full((latitudini.size, longitudini.size), 1000.0 * (numero + 1) + valore,
                          dtype=np.float32)
            for numero, nome in enumerate(CAMPI_QUOTA)
        }

    return decodifica


def _impronte_store(store: Path) -> dict[str, str]:
    return {
        str(percorso.relative_to(store)): _sha(percorso)
        for percorso in sorted(store.rglob("*")) if percorso.is_file()
    }


def test_conversione_copia_i_campi_e_aggiunge_i_cinque(tmp_path) -> None:
    impianto = _impianto(tmp_path)
    prima = _impronte_store(impianto.store_ifs)
    manifest_prima = impianto.manifest_ifs.read_bytes()
    chiamate: list = []
    esito = converti_quota(
        impianto.store_ifs, impianto.manifest_ifs, impianto.archivio, impianto.store,
        impianto.manifest, decodifica=_decodifica_finta(chiamate),
        attendi_memoria_fn=lambda _soglia: None, min_libero_gb=0.0,
    )
    assert esito["scritti"] == 2 and esito["errori"] == []
    assert esito["senza_quota"] == [_chiave(3)]
    assert [istante for _, istante in chiamate] == [
        np.datetime64(INIZIO, "ns"), np.datetime64(INIZIO + timedelta(hours=6), "ns")
    ]

    with xr.open_zarr(impianto.store_ifs, consolidated=True) as base, xr.open_zarr(
        impianto.store, consolidated=True
    ) as nuovo:
        assert set(nuovo.data_vars) == set(base.data_vars) | set(CAMPI_QUOTA)
        assert np.array_equal(nuovo.valid_time.values, base.valid_time.values)
        assert np.array_equal(nuovo.latitude.values, base.latitude.values)
        for nome in (*base.data_vars, *CAMPI_QUOTA):
            riferimento = base["t2m"] if nome in CAMPI_QUOTA else base[nome]
            assert nuovo[nome].dims == riferimento.dims
            assert nuovo[nome].dtype == riferimento.dtype
            assert nuovo[nome].encoding["chunks"] == riferimento.encoding["chunks"]
        for slot in (0, 1):
            for nome in OSSERVATI:
                assert np.array_equal(nuovo[nome][slot].values, base[nome][slot].values)
            for numero, nome in enumerate(CAMPI_QUOTA):
                assert np.all(nuovo[nome][slot].values == 1000.0 * (numero + 1) + slot)
            assert np.isnan(nuovo["tp"][slot].values).all()
        # Slot 2 mai archiviato, slot 3 senza campi in quota: interamente NaN.
        for slot in (2, 3):
            assert all(np.isnan(nuovo[nome][slot].values).all() for nome in nuovo.data_vars)

    voci = json.loads(impianto.manifest.read_text(encoding="utf-8"))
    assert set(voci) == {_chiave(0), _chiave(1)}
    assert voci[_chiave(1)]["fields_written"] == sorted({*OSSERVATI, *CAMPI_QUOTA})
    assert voci[_chiave(1)]["source_sha256"] == "sha-ifs-1"
    # Stessa codifica: forma, blocchi, tipo, riempimento e compressore dello store IFS.
    zarray_ifs = json.loads((impianto.store_ifs / "t2m" / ".zarray").read_text(encoding="utf-8"))
    for nome in ("t2m", "sd", *CAMPI_QUOTA):
        zarray = json.loads((impianto.store / nome / ".zarray").read_text(encoding="utf-8"))
        assert zarray == zarray_ifs
    assert _impronte_store(impianto.store_ifs) == prima
    assert impianto.manifest_ifs.read_bytes() == manifest_prima


def test_conversione_riprende_e_riscrive_solo_cio_che_cambia(tmp_path) -> None:
    impianto = _impianto(tmp_path)
    argomenti = (impianto.store_ifs, impianto.manifest_ifs, impianto.archivio, impianto.store,
                 impianto.manifest)
    chiamate: list = []
    converti_quota(*argomenti, decodifica=_decodifica_finta(chiamate),
                   attendi_memoria_fn=lambda _soglia: None, min_libero_gb=0.0)
    esito = converti_quota(*argomenti, decodifica=_decodifica_finta(chiamate),
                           attendi_memoria_fn=lambda _soglia: None, min_libero_gb=0.0)
    assert esito["scritti"] == 0 and esito["gia_presenti"] == 2
    voci = json.loads((impianto.archivio / "manifest.json").read_text(encoding="utf-8"))
    grib = Path(voci[_chiave(1)]["grib"])
    grib.write_bytes(bytes([7]) * 10)
    voci[_chiave(1)]["grib_sha256"] = _sha(grib)
    archivio_operativo.write_manifest(impianto.archivio / "manifest.json", voci)
    soglie: list = []
    esito = converti_quota(*argomenti, decodifica=_decodifica_finta(chiamate),
                           soglia_impegno=92.0, attendi_memoria_fn=soglie.append,
                           min_libero_gb=0.0)
    assert esito["scritti"] == 1 and esito["gia_presenti"] == 1 and soglie == [92.0]
    with xr.open_zarr(impianto.store, consolidated=True) as nuovo:
        assert np.all(nuovo["u850"][1].values == 1007.0)


def test_conversione_scarta_un_grib_alterato(tmp_path) -> None:
    impianto = _impianto(tmp_path)
    voci = json.loads((impianto.archivio / "manifest.json").read_text(encoding="utf-8"))
    Path(voci[_chiave(0)]["grib"]).write_bytes(b"alterato")
    esito = converti_quota(
        impianto.store_ifs, impianto.manifest_ifs, impianto.archivio, impianto.store,
        impianto.manifest, decodifica=_decodifica_finta([]),
        attendi_memoria_fn=lambda _soglia: None, min_libero_gb=0.0,
    )
    assert esito["scritti"] == 1 and len(esito["errori"]) == 1
    assert "SHA-256" in esito["errori"][0]


def test_non_scrive_mai_nello_store_ifs_o_nel_suo_manifest(tmp_path) -> None:
    store_ifs, manifest_ifs = tmp_path / "ifs.zarr", tmp_path / "ifs_manifest.json"
    for store, manifest in (
        (store_ifs, tmp_path / "m.json"),
        (tmp_path / "q.zarr", manifest_ifs),
        (store_ifs / "dentro.zarr", tmp_path / "m.json"),
        (tmp_path / "q.zarr", store_ifs / "m.json"),
    ):
        with pytest.raises(ValueError, match="si leggono soltanto"):
            controlla_destinazione(store, manifest, store_ifs, manifest_ifs)
    controlla_destinazione(tmp_path / "q.zarr", tmp_path / "q.json", store_ifs, manifest_ifs)


def test_conversione_si_ferma_col_file_di_stop(tmp_path) -> None:
    impianto = _impianto(tmp_path)
    stop = tmp_path / "ferma.flag"
    stop.write_text("stop", encoding="utf-8")
    esito = converti_quota(
        impianto.store_ifs, impianto.manifest_ifs, impianto.archivio, impianto.store,
        impianto.manifest, file_stop=stop, decodifica=_decodifica_finta([]),
        attendi_memoria_fn=lambda _soglia: None, min_libero_gb=0.0,
    )
    assert esito["fermata"] and esito["scritti"] == 0
    assert json.loads(impianto.manifest.read_text(encoding="utf-8")) == {}


# --------------------------------------------------------------------------- esercizio


def test_corse_recenti_da_data_ecmwf_int_le_altre_dalla_copia_pc() -> None:
    voce = {"date": "2026-11-02", "hour": 18, "stream": "oper"}
    recente = backfill.corsa_di(voce, datetime(2026, 11, 3, 12))
    vecchia = backfill.corsa_di(voce, datetime(2026, 11, 5, 12))
    assert (recente.source, vecchia.source) == ("ecmwf", "pc")
    assert backfill.controlla_url(recente.grib_url).startswith(
        "https://data.ecmwf.int/forecasts/20261102/18z/ifs/0p25/oper/"
    )
    assert backfill.controlla_url(vecchia.index_url).startswith(
        "https://ai4edataeuwest.blob.core.windows.net/ecmwf/20261102/18z/"
    )
    # Il mirror AWS resta ammesso per chi lo chiede esplicitamente.
    aws = OperationalRun(date(2026, 11, 2), 18, 0, "oper", "aws")
    assert backfill.controlla_url(aws.index_url).startswith(
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/20261102/18z/"
    )
    assert recente.stem == vecchia.stem == "20261102180000-0h-oper-fc"


def test_il_token_pc_si_chiede_anche_con_apri_con_pazienza_al_posto_di_open_with_retry(
    monkeypatch,
) -> None:
    # Come in main: open_with_retry sostituita. La richiesta del token passa di li' e deve
    # superare il controllo degli host (11/12: ogni corsa vecchia falliva con URL non ammessa).
    chiesti: list[str] = []

    def apri(richiesta, timeout):
        chiesti.append(richiesta.full_url)
        if richiesta.full_url == archivio_operativo.TOKEN_PC:
            corpo = {"token": "sig=nuovo", "msft:expiry": "2099-01-01T00:00:00+00:00"}
            risposta = io.BytesIO(json.dumps(corpo).encode())
        else:
            risposta = io.BytesIO(b"ok")
        risposta.geturl = lambda: richiesta.full_url
        return risposta

    monkeypatch.setattr(archivio_operativo, "_FIRMA_PC", archivio_operativo.FirmaPC())
    monkeypatch.setattr(archivio_operativo, "urlopen", apri)
    monkeypatch.setattr(archivio_operativo, "open_with_retry", backfill.apri_con_pazienza)
    url = OperationalRun(date(2025, 12, 2), 18, 0, "oper", "pc").index_url
    assert backfill.apri_con_pazienza(Request(url)).read() == b"ok"
    assert chiesti == [archivio_operativo.TOKEN_PC, f"{url}?sig=nuovo"]


def test_il_giro_si_ferma_col_file_di_stop_e_prima_di_superare_la_scadenza(tmp_path) -> None:
    chiamate: list[str] = []
    stop = tmp_path / "ferma.flag"

    def scarica_una(chiave, _voce, _radice):
        chiamate.append(chiave)
        if chiave == "b":
            stop.write_text("stop", encoding="utf-8")

    corse = [("a", {}), ("b", {}), ("c", {})]
    esito = backfill.scarica(
        corse, tmp_path, pausa_s=0.0, file_stop=stop, scarica_una=scarica_una,
        attendi=lambda _secondi: None, spazio=lambda _cartella: 100.0,
    )
    assert chiamate == ["a", "b"] and esito == (2, [])

    def rallentata(_chiave, _voce, _radice):
        raise _errore_http(503)

    attese: list[float] = []
    esito = backfill.scarica(
        [("a", {})], tmp_path, scadenza=time.monotonic() + 60.0, scarica_una=rallentata,
        attendi=attese.append, spazio=lambda _cartella: 100.0,
    )
    # La prima attesa (120 s) supererebbe la scadenza: la corsa resta da scaricare.
    assert esito == (0, []) and attese == []


def test_incrementale_parte_dalla_corsa_piu_recente(tmp_path, monkeypatch, capsys) -> None:
    _, righe = _corsa_finta()
    storico, operativo = tmp_path / "storico", tmp_path / "operativo"
    _archivio_base(storico, righe)
    _archivio_base(operativo, righe, ora=6)
    monkeypatch.setattr(backfill, "ARCHIVI_ANALISI", (storico, operativo))
    radice = ["--root", str(tmp_path / "quota")]
    monkeypatch.setattr(sys, "argv", ["scarica", *radice, "--incrementale", "--prova"])
    backfill.main()
    elencate = [riga.split()[0] for riga in capsys.readouterr().out.splitlines()[1:3]]
    assert elencate == ["20251121/06z/0h", "20251121/00z/0h"]
    monkeypatch.setattr(sys, "argv", ["scarica", *radice, "--incrementale", "--da", "2025-11-21"])
    with pytest.raises(SystemExit):
        backfill.main()
