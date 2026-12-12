"""Store delle analisi IFS globali a 2 gradi (todo A27): asse, messaggi, scarico, medie, giro.

Senza rete: messaggi GRIB2 sintetici fatti con eccodes su reticoli globali grossolani, con la
prima longitudine a 180 come Open Data, e un mirror finto che risponde alle richieste Range.
"""

from __future__ import annotations

import io
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import costruisci_ifs_globale as ifs
from archivio_operativo import load_manifest

from dwf.data.era5_globale import LettoreEra5Globale
from dwf.data.operational import (
    ARCHIVED_SOURCE,
    GRAVITY_M_S2,
    IndexEntry,
    OperationalRun,
    read_index,
    stream_for_run,
)

eccodes = pytest.importorskip("eccodes")

# Reticolo a 4 gradi, globale, prima longitudine 180 come Open Data.
NJ, NI = 46, 90
# Messaggi della corsa finta con il loro valore: i 16 campi e alcuni da ignorare.
CORSA = {
    ("2t", None): 280.0,
    ("msl", None): 101000.0,
    ("tcwv", None): 12.0,
    ("10u", None): 3.0,
    ("10v", None): -2.0,
    ("sp", None): 98000.0,
    ("u", 250): 30.0,
    ("v", 250): 5.0,
    ("gh", 250): 10400.0,
    ("u", 500): 15.0,
    ("v", 500): 1.0,
    ("gh", 500): 5500.0,
    ("t", 500): 250.0,
    ("u", 850): 6.0,
    ("v", 850): 2.0,
    ("gh", 850): 1450.0,
    ("t", 850): 270.0,
    ("q", 700): 0.0,
    ("u", 700): 9.0,
}
QUINDICI = (
    ("2t", None),
    ("msl", None),
    ("tcwv", None),
    ("10u", None),
    ("10v", None),
    ("sp", None),
    ("gh", 500),
    ("t", 500),
    ("t", 850),
    ("q", 700),
)
QUOTA = (("u", 850), ("v", 850), ("u", 700))
SCARICATI = (("u", 250), ("v", 250), ("gh", 250), ("u", 500), ("v", 500), ("gh", 850))
SORGENTE_DEL_CAMPO = {
    "u250": ("u", 250),
    "v250": ("v", 250),
    "z250": ("gh", 250),
    "u500": ("u", 500),
    "v500": ("v", 500),
    "z500": ("gh", 500),
    "t500": ("t", 500),
    "u850": ("u", 850),
    "v850": ("v", 850),
    "z850": ("gh", 850),
    "t850": ("t", 850),
    "msl": ("msl", None),
    "t2m": ("2t", None),
    "tcwv": ("tcwv", None),
    "u10": ("10u", None),
    "v10": ("10v", None),
}
AZZERATI = {"z500", "t500", "u850", "v850", "t850", "msl", "t2m", "tcwv", "u10", "v10"}


def _messaggio_grib(parametro: str, livello: int | None, valori: np.ndarray) -> bytes:
    nj, ni = valori.shape
    campione = "regular_ll_sfc_grib2" if livello is None else "regular_ll_pl_grib2"
    messaggio = eccodes.codes_grib_new_from_samples(campione)
    try:
        passo = 360.0 / ni
        for chiave, valore in (
            ("Ni", ni),
            ("Nj", nj),
            ("latitudeOfFirstGridPointInDegrees", 90.0),
            ("latitudeOfLastGridPointInDegrees", -90.0),
            ("longitudeOfFirstGridPointInDegrees", 180.0),
            ("longitudeOfLastGridPointInDegrees", (180.0 + passo * (ni - 1)) % 360.0),
            ("iDirectionIncrementInDegrees", passo),
            ("jDirectionIncrementInDegrees", 180.0 / (nj - 1)),
        ):
            eccodes.codes_set(messaggio, chiave, valore)
        if livello is not None:
            eccodes.codes_set(messaggio, "typeOfLevel", "isobaricInhPa")
            eccodes.codes_set(messaggio, "level", livello)
        eccodes.codes_set(messaggio, "shortName", parametro)
        eccodes.codes_set_values(messaggio, np.asarray(valori, np.float64).ravel())
        return eccodes.codes_get_message(messaggio)
    finally:
        eccodes.codes_release(messaggio)


def _valore_atteso(campo: str, scarto: float) -> float:
    parametro, livello = SORGENTE_DEL_CAMPO[campo]
    valore = CORSA[(parametro, livello)] + scarto
    return valore * GRAVITY_M_S2 if parametro == "gh" else valore


def _archivi_finti(dati: Path, slot: int, scarto: float) -> tuple[OperationalRun, bytes]:
    """Archivi locali di uno slot (15 canali con l'indice completo, campi in quota) e il GRIB
    remoto della corsa; ogni campo vale la costante di `CORSA` piu' `scarto`."""
    istante = ifs.istante_di(slot)
    stream = stream_for_run(istante.date(), istante.hour)
    corsa = OperationalRun(istante.date(), istante.hour, 0, stream, ARCHIVED_SOURCE)
    messaggi = {
        chiave: _messaggio_grib(*chiave, np.full((NJ, NI), valore + scarto))
        for chiave, valore in CORSA.items()
    }
    remoto, righe = b"", []
    for (parametro, livello), messaggio in messaggi.items():
        record = {
            "param": parametro,
            "levtype": "sfc" if livello is None else "pl",
            "step": "0",
            "_offset": len(remoto),
            "_length": len(messaggio),
        }
        if livello is not None:
            record["levelist"] = str(livello)
        righe.append(json.dumps(record))
        remoto += messaggio
    cartella = Path(corsa.date_token) / f"{istante.hour:02d}z"
    base = dati / "operational_archive_storico" / cartella
    base.mkdir(parents=True)
    (base / f"{corsa.stem}.index").write_text("\n".join(righe) + "\n", encoding="utf-8")
    quindici = b"".join(messaggi[chiave] for chiave in QUINDICI)
    (base / f"{corsa.stem}.selected.grib2").write_bytes(quindici)
    in_quota = dati / "operational_archive_quota" / cartella
    in_quota.mkdir(parents=True)
    quota = b"".join(messaggi[chiave] for chiave in QUOTA)
    (in_quota / f"{corsa.stem}.selected.grib2").write_bytes(quota)
    return corsa, remoto


class _Risposta:
    def __init__(self, url: str, dati: bytes, intervallo: str) -> None:
        self.status = 206
        self.headers = {"Content-Range": intervallo}
        self._url = url
        self._flusso = io.BytesIO(dati)

    def read(self, quanti: int = -1) -> bytes:
        return self._flusso.read(quanti)

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self._flusso.close()

    def __enter__(self) -> _Risposta:
        return self

    def __exit__(self, *errore) -> bool:
        return False


class _Mirror:
    """Mirror finto: risponde alle richieste Range dai file dati, dopo gli errori in coda."""

    def __init__(self, file: dict[str, bytes], errori: list[Exception] | None = None) -> None:
        self.file = file
        self.errori = list(errori or [])
        self.chieste: list[tuple[str, int, int]] = []
        self.guasta = False

    def __call__(self, richiesta: Request, timeout: float) -> _Risposta:
        if self.errori:
            raise self.errori.pop(0)
        intervallo = richiesta.get_header("Range")
        inizio, fine = (int(valore) for valore in intervallo.removeprefix("bytes=").split("-"))
        self.chieste.append((richiesta.full_url, inizio, fine))
        dati = self.file[richiesta.full_url][inizio : fine + 1]
        if self.guasta:
            dati = dati[:-4] + b"XXXX"
        totale = len(self.file[richiesta.full_url])
        return _Risposta(richiesta.full_url, dati, f"bytes {inizio}-{fine}/{totale}")


def _errore_http(codice: int) -> HTTPError:
    return HTTPError("https://data.ecmwf.int/x", codice, "errore", {}, io.BytesIO(b""))


def _guardia(destinazione: Path, dormite: list[float], **altro) -> ifs.Guardia:
    return ifs.Guardia(
        destinazione,
        5.0,
        0.5,
        **{
            "adesso": lambda: datetime(2026, 12, 9, 12, tzinfo=UTC),
            "disco_libero_gb": lambda _cartella: 100.0,
            "memoria_gb": lambda: 0.1,
            "dormi": dormite.append,
            **altro,
        },
    )


# --------------------------------------------------------------------------- asse


def test_asse_degli_slot_come_negli_store_regionali(tmp_path) -> None:
    assert ifs.slot_di(datetime(2002, 1, 1)) == 0
    # Lo store regionale ha 35.956 slot regolari dal 01/01/2002 00 al 11/08/2026 18 UTC.
    assert ifs.slot_di(datetime(2026, 8, 11, 18)) == 35955
    # Il primo slot del blocco di validazione del fold 94.
    assert ifs.istante_di(35190) == datetime(2026, 2, 1, 12)
    for fuori in (datetime(2026, 2, 1, 13), datetime(2001, 12, 31, 18)):
        with pytest.raises(ValueError):
            ifs.slot_di(fuori)
    tempi = ifs.tempi_dell_asse(datetime(2002, 1, 2, 18))
    assert tempi.size == 8 and tempi[0] == np.datetime64("2002-01-01T00", "ns")
    assert np.all(np.diff(tempi) == np.timedelta64(6, "h"))
    assert ifs.istante_utc("2026-02-01T12:00+01:00") == datetime(2026, 2, 1, 11)
    assert ifs.istante_utc("2026-02-01T12") == datetime(2026, 2, 1, 12)

    elenco = tmp_path / "slot.txt"
    elenco.write_text("35191\n35190\n35191\n", encoding="utf-8")
    assert ifs.slot_richiesti(None, None, elenco) == [35190, 35191]
    assert ifs.slot_richiesti(datetime(2026, 2, 1, 12), datetime(2026, 2, 2), None) == [
        35190,
        35191,
        35192,
    ]
    with pytest.raises(ValueError):
        ifs.slot_richiesti(datetime(2026, 2, 1, 12), None, elenco)
    with pytest.raises(ValueError):
        ifs.slot_richiesti(datetime(2026, 2, 2), datetime(2026, 2, 1), None)


def test_i_sei_messaggi_da_scaricare_preferiscono_z_a_gh() -> None:
    def voce(parametro: str, livello: int, offset: int, step: int = 0) -> IndexEntry:
        return IndexEntry(parametro, "pl", step, livello, offset, 10)

    voci = [
        voce("u", 250, 0),
        voce("v", 250, 10),
        voce("gh", 250, 20),
        voce("z", 250, 30),
        voce("u", 500, 40, step=3),
        voce("u", 500, 50),
        voce("v", 500, 60),
        voce("gh", 850, 70),
    ]
    scelte = ifs.voci_da_scaricare(voci)
    assert list(scelte) == list(ifs.DA_SCARICARE)
    assert scelte["z250"].parameter == "z" and scelte["z850"].parameter == "gh"
    assert scelte["u500"].offset == 50
    with pytest.raises(ifs.CorsaIncompleta, match="v500"):
        ifs.voci_da_scaricare(
            [scelta for scelta in voci if (scelta.parameter, scelta.level_hpa) != ("v", 500)]
        )


# --------------------------------------------------------------------------- medie


def test_medie_conservative_sul_giro_delle_longitudini_e_gh_in_z(tmp_path) -> None:
    latitudini = np.linspace(90.0, -90.0, 181)
    longitudini = (180.0 + np.arange(360) + 180.0) % 360.0 - 180.0
    # A 1 grado: 1 alle longitudini 10 e 11, e a nord di 45 gradi.
    striscia = np.where(np.isin(longitudini, [10.0, 11.0]), 1.0, 0.0)[None, :].repeat(181, 0)
    nord = np.where(latitudini > 45.0, 1.0, 0.0)[:, None].repeat(360, 1)
    messaggi = [
        _messaggio_grib(parametro, livello, np.full((NJ, NI), valore))
        for (parametro, livello), valore in CORSA.items()
        if (parametro, livello) not in {("t", 850), ("t", 500)}
    ]
    messaggi += [_messaggio_grib("t", 850, striscia), _messaggio_grib("t", 500, nord)]
    grib = tmp_path / "corsa.grib2"
    grib.write_bytes(b"".join(messaggi))

    campi = ifs.leggi_campi([grib], ifs.Medie())
    assert set(campi) == set(ifs.MESSAGGI)
    assert all(
        valori.shape == (91, 180) and valori.dtype == np.float32 for valori in campi.values()
    )
    np.testing.assert_allclose(campi["z500"], 5500.0 * GRAVITY_M_S2, rtol=1e-6)
    np.testing.assert_allclose(campi["u250"], 30.0)
    # Cella a 2 gradi della longitudine 10 = [9, 11): mezza cella a 9, intera a 10, mezza a 11.
    colonne = {95: 0.75, 96: 0.25}
    for colonna in range(180):
        np.testing.assert_allclose(campi["t850"][:, colonna], colonne.get(colonna, 0.0), atol=1e-6)
    # Righe da nord: fino a 48 gradi tutto a nord di 45, da 44 tutto a sud.
    np.testing.assert_allclose(campi["t500"][:22], 1.0, atol=1e-6)
    assert 0.0 < campi["t500"][22, 0] < 1.0
    np.testing.assert_allclose(campi["t500"][23:], 0.0, atol=1e-6)

    doppio = tmp_path / "doppio.grib2"
    doppio.write_bytes(b"".join([*messaggi, messaggi[0]]))
    with pytest.raises(ifs.CorsaIncompleta, match="due volte"):
        ifs.leggi_campi([doppio], ifs.Medie())
    senza_t500 = tmp_path / "senza.grib2"
    senza_t500.write_bytes(b"".join(messaggi[:-1]))
    with pytest.raises(ifs.CorsaIncompleta, match="t500"):
        ifs.leggi_campi([senza_t500], ifs.Medie())


# --------------------------------------------------------------------------- scarico


def test_lo_scarico_guasto_non_lascia_file(tmp_path) -> None:
    corsa, remoto = _archivi_finti(tmp_path, 4, 0.0)
    indice = tmp_path / "operational_archive_storico" / "20020102" / "00z" / f"{corsa.stem}.index"
    voci = list(ifs.voci_da_scaricare(read_index(indice)).values())
    destinazione = tmp_path / "uscita" / "x.selected.grib2"
    mirror = _Mirror({corsa.grib_url: remoto})
    mirror.guasta = True
    with pytest.raises(RuntimeError, match="GRIB2"):
        ifs.scarica_messaggi(corsa.grib_url, voci, destinazione, ifs.Traffico(mirror), print)
    assert not list(destinazione.parent.iterdir())

    def intervallo_sbagliato(richiesta: Request, timeout: float) -> _Risposta:
        return _Risposta(richiesta.full_url, b"", "bytes 0-0/1")

    with pytest.raises(RuntimeError, match="Range"):
        ifs.scarica_messaggi(
            corsa.grib_url, voci, destinazione, ifs.Traffico(intervallo_sbagliato), print
        )
    assert not list(destinazione.parent.iterdir())


# --------------------------------------------------------------------------- giro


def test_il_giro_scrive_lo_store_e_riparte(tmp_path) -> None:
    dati = tmp_path / "datasets"
    remoti = {}
    for slot in (4, 5):
        corsa, remoto = _archivi_finti(dati, slot, float(slot - 4))
        remoti[corsa.grib_url] = remoto
    assert any("/scda/" in url for url in remoti)
    mirror = _Mirror(remoti, errori=[_errore_http(503)])
    traffico = ifs.Traffico(mirror)
    dormite: list[float] = []
    destinazione = dati / ifs.NOME_STORE
    fine_asse = datetime(2002, 1, 3, 18)
    esito = ifs.costruisci(
        dati,
        [4, 5, 6],
        _guardia(destinazione, dormite),
        fine_asse=fine_asse,
        pausa_s=0.0,
        traffico=traffico,
        adesso=lambda: datetime(2026, 12, 9, 12),
    )
    assert esito["scritti"] == 2 and esito["gia_scritti"] == 0
    assert list(esito["saltati"]) == [6] and "15 canali" in esito["saltati"][6]
    assert esito["rallentamenti"] == {503: 1} and esito["richieste"] == 13
    # Solo i 6 messaggi mancanti, a intervalli esatti dell'indice.
    for url in remoti:
        voci = [
            IndexEntry.from_record(json.loads(riga))
            for riga in _indice_di(dati, url).read_text(encoding="utf-8").splitlines()
        ]
        attese = sorted(
            (voce.offset, voce.offset + voce.length - 1)
            for voce in voci
            if (voce.parameter, voce.level_hpa) in SCARICATI
        )
        chieste = [(inizio, fine) for chiesta, inizio, fine in mirror.chieste if chiesta == url]
        assert sorted(chieste) == attese

    lettore = LettoreEra5Globale(
        destinazione, tempi_regionali=ifs.tempi_dell_asse(datetime(2002, 1, 2, 18))
    )
    assert lettore.tempi.size == 12
    assert lettore.scritti.tolist() == [False] * 4 + [True, True] + [False] * 6
    finestra = lettore.finestra(4, 2)
    for campo, valori in finestra.items():
        for indice, scarto in enumerate((0.0, 1.0)):
            atteso = np.full((91, 180), _valore_atteso(campo, scarto), np.float32)
            if campo in AZZERATI:
                atteso[lettore.riquadro] = 0.0
            np.testing.assert_allclose(valori[indice], atteso, rtol=5e-4, atol=0.05)

    manifest = load_manifest(dati / ifs.ARCHIVIO_GLOBALE / "manifest.json")
    assert sorted(manifest) == ["20020102/00z/0h", "20020102/06z/0h"]
    voce = manifest["20020102/06z/0h"]
    assert voce["stream"] == "scda" and voce["source"] == ARCHIVED_SOURCE
    assert voce["selected_fields"] == list(ifs.DA_SCARICARE)
    assert voce["alternative_fields"] == ["z250", "z850"]
    assert Path(voce["index"]).is_file() and Path(voce["grib"]).stat().st_size == voce["grib_bytes"]

    # Rilanciato: gli slot scritti si saltano senza rete.
    di_nuovo = ifs.Traffico(_Mirror(remoti))
    esito = ifs.costruisci(
        dati,
        [4, 5, 6],
        _guardia(destinazione, dormite),
        fine_asse=fine_asse,
        pausa_s=0.0,
        traffico=di_nuovo,
        adesso=lambda: datetime(2026, 12, 9, 12),
    )
    assert esito["gia_scritti"] == 2 and esito["scritti"] == 0 and di_nuovo.richieste == 0
    with pytest.raises(ValueError, match="fuori dall'asse"):
        ifs.costruisci(dati, [12], _guardia(destinazione, dormite), fine_asse=fine_asse)


def _indice_di(dati: Path, url: str) -> Path:
    stem = url.rsplit("/", 1)[1].removesuffix(".grib2")
    return next((dati / "operational_archive_storico").rglob(f"{stem}.index"))


def test_quel_che_la_raccolta_ha_archiviato_non_si_riscarica(tmp_path, monkeypatch) -> None:
    import archivio_operativo

    dati = tmp_path / "datasets"
    corsa, remoto = _archivi_finti(dati, 4, 0.0)
    indice = _indice_di(dati, corsa.grib_url).read_text(encoding="utf-8")

    def mirror(richiesta: Request) -> _Risposta:
        intervallo = richiesta.get_header("Range")
        if intervallo is None:
            return _Risposta(richiesta.full_url, indice.encode("utf-8"), "")
        inizio, fine = (int(valore) for valore in intervallo.removeprefix("bytes=").split("-"))
        dati_range = remoto[inizio : fine + 1]
        return _Risposta(richiesta.full_url, dati_range, f"bytes {inizio}-{fine}/{len(remoto)}")

    # La raccolta di P (raccogli_operativo.py -> archivio_operativo.py) con i 6 campi.
    monkeypatch.setattr(archivio_operativo, "open_with_retry", mirror)
    argomenti = SimpleNamespace(
        root=dati / ifs.ARCHIVIO_GLOBALE,
        fields=ifs.DA_SCARICARE,
        stream=None,
        source="aws",
        dry_run=False,
    )
    archivio_operativo.archive_date(argomenti, corsa.run_date, [corsa.run_hour], [0])

    def nessuna_rete(richiesta: Request, timeout: float) -> _Risposta:
        raise AssertionError(f"richiesta inattesa: {richiesta.full_url}")

    traffico = ifs.Traffico(nessuna_rete)
    esito = ifs.costruisci(
        dati,
        [4],
        _guardia(dati / ifs.NOME_STORE, []),
        fine_asse=datetime(2002, 1, 3, 18),
        pausa_s=0.0,
        traffico=traffico,
        adesso=lambda: datetime(2026, 12, 9, 12),
    )
    assert esito["scritti"] == 1 and traffico.richieste == 0
    lettore = LettoreEra5Globale(dati / ifs.NOME_STORE)
    np.testing.assert_allclose(
        lettore.finestra(4, 1)["z250"][0], _valore_atteso("z250", 0.0), rtol=5e-4
    )


def test_senza_rete_lo_slot_si_riprova_e_poi_ci_si_ferma(tmp_path) -> None:
    dati = tmp_path / "datasets"
    _archivi_finti(dati, 4, 0.0)
    errori = [URLError("rete assente") for _ in range(ifs.TENTATIVI_RETE)]
    dormite: list[float] = []
    with pytest.raises(ifs.Fermata, match="rete assente"):
        ifs.costruisci(
            dati,
            [4],
            _guardia(dati / ifs.NOME_STORE, dormite),
            fine_asse=datetime(2002, 1, 3, 18),
            pausa_s=0.0,
            traffico=ifs.Traffico(_Mirror({}, errori=errori)),
        )
    assert dormite == [120.0, 240.0, 480.0, 960.0, 1800.0]


def test_la_guardia_aspetta_fuori_da_p_e_si_ferma(tmp_path) -> None:
    destinazione = tmp_path / ifs.NOME_STORE
    for ora, in_pausa in (
        ("09:19", False),
        ("09:20", True),
        ("10:44", True),
        ("10:45", False),
        ("13:14", False),
        ("13:15", True),
        ("14:14", True),
        ("14:15", False),
    ):
        istante = datetime.combine(date(2026, 12, 9), datetime.strptime(ora, "%H:%M").time())
        assert ifs.in_pausa_p(istante) is in_pausa, ora
    orari = iter(
        [datetime(2026, 12, 9, 9, minuto, tzinfo=UTC) for minuto in (30, 31)]
        + [datetime(2026, 12, 9, 10, 50, tzinfo=UTC)]
    )
    dormite: list[float] = []
    _guardia(destinazione, dormite, adesso=lambda: next(orari), pause_p=True).fuori_da_p()
    assert dormite == [60.0]
    # P e' chiuso (D48): senza --pause-p la guardia non aspetta nemmeno alle 09:30.
    senza_pause: list[float] = []
    _guardia(
        destinazione, senza_pause, adesso=lambda: datetime(2026, 12, 9, 9, 30, tzinfo=UTC)
    ).fuori_da_p()
    assert senza_pause == []

    with pytest.raises(ifs.Fermata, match="disco"):
        _guardia(destinazione, [], disco_libero_gb=lambda _cartella: 4.0).controlla()
    guardia = _guardia(destinazione, [], memoria_gb=lambda: 0.6)
    with pytest.raises(ifs.Fermata, match="memoria"):
        guardia.controlla()
    assert guardia.memoria_di_picco_gb == 0.6
    destinazione.with_name(destinazione.name + ".ferma").touch()
    with pytest.raises(ifs.Fermata, match="ferma"):
        _guardia(destinazione, []).controlla()
