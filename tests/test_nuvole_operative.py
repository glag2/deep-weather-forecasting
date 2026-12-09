"""Nuvole Meteosat per P senza rete: slot, mancanti, codifica storica, store operativo, CLI."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import zlib
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import aggiorna_nuvole_meteosat as aggiorna
import costruisci_maschere_griglia as costruttore

from dwf.data import nuvole_operative as nuvole
from dwf.data.dataset import ZarrWindowReader, frazione_nuvolosa

CLASSI = np.array(["sereno_acqua", "sereno_terra", "nuvola", "senza_dato"], dtype=object)
# Chiavi vere dei GRIB CLM a 0 gradi: `dy` vale 3568 nel 2009 e 3610 dal 2013.
CHIAVI_2026 = {
    "Nr": 6610700, "Nx": 3712, "Ny": 3712, "XpInGridLengths": 1856.0, "YpInGridLengths": 1856.0,
    "dx": 3622, "dy": 3610, "iScansNegatively": 1, "jPointsAreConsecutive": 0,
    "jScansPositively": 1, "longitudeOfSubSatellitePointInDegrees": 0.0, "missingValue": 9999,
    "scaleFactorOfEarthMajorAxis": 4, "scaleFactorOfEarthMinorAxis": 4,
    "scaledValueOfEarthMajorAxis": 63781400, "scaledValueOfEarthMinorAxis": 63567550,
}
CHIAVI_2009 = {**CHIAVI_2026, "dy": 3568}
CHIAVI_9_5_EST = {**CHIAVI_2026, "longitudeOfSubSatellitePointInDegrees": 9.5}


def frazioni_finte(n_slot: int, altezza: int = 3, larghezza: int = 4, seme: int = 0) -> np.ndarray:
    """Frazioni in 255-esimi per cella, osservate per oltre l'80% salvo la cella (0, 0)."""
    generatore = np.random.default_rng(seme)
    pesi = generatore.random((n_slot, 4, altezza, larghezza))
    pesi[:, :3] = 0.3 + 0.7 * pesi[:, :3]
    pesi[:, 3] *= 0.2
    pesi[:, :, 0, 0] = (0.05, 0.05, 0.1, 0.8)
    return np.rint(pesi / pesi.sum(axis=1, keepdims=True) * 255.0).astype(np.uint8)


def store_nuvole(
    percorso: Path, inizio: str, frazioni: np.ndarray, osservato, primo_slot: int = 0
) -> Path:
    """Store con la forma di `msg_clm_griglia.zarr` su un reticolo piccolo."""
    n_slot, _, altezza, larghezza = frazioni.shape
    tempi = np.datetime64(inizio, "ns") + np.arange(n_slot) * np.timedelta64(6, "h")
    pixel = np.full((altezza, larghezza), 30, dtype=np.int32)
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
            "osservato": (("slot",), np.asarray(osservato, dtype=np.uint8)),
            "eta_minuti": (("slot",), np.zeros(n_slot, dtype=np.int16)),
            "pixel_per_cella": (("latitude", "longitude"), pixel),
        },
        coords={
            "slot": np.arange(primo_slot, primo_slot + n_slot, dtype=np.int32),
            "classe": CLASSI,
            "latitude": np.linspace(47.0, 46.5, altezza).astype(np.float32),
            "longitude": np.linspace(11.0, 11.75, larghezza).astype(np.float32),
            "valid_time": (("slot",), tempi),
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return percorso


def storico_finto(cartella: Path, osservato=(1,) * 8) -> Path:
    """Otto slot dal 10/08/2026 00 UTC: l'asse finisce l'11/08 alle 18 come quello vero."""
    return store_nuvole(
        cartella / "msg_clm_griglia.zarr", "2026-08-10T00", frazioni_finte(8), osservato
    )


# --------------------------------------------------------------------------- #
# Slot
# --------------------------------------------------------------------------- #


def test_slot_della_finestra_e_delle_emissioni() -> None:
    finestra = nuvole.slot_finestra(datetime(2026, 12, 1), 21)
    assert (finestra[0], finestra[-1], len(finestra)) == (
        datetime(2026, 11, 26), datetime(2026, 12, 1), 21
    )
    assert all(dopo - prima == timedelta(hours=6) for prima, dopo in pairwise(finestra))

    richiesti = nuvole.slot_richiesti(datetime(2026, 12, 3), 2, 21)
    assert (richiesti[0], richiesti[-1], len(richiesti)) == (
        datetime(2026, 11, 26), datetime(2026, 12, 3), 29
    )
    for giorno in (1, 2, 3):
        assert set(nuvole.slot_finestra(datetime(2026, 12, giorno), 21)) <= set(richiesti)

    assert nuvole.slot_finestra(datetime(2026, 12, 1, tzinfo=UTC), 2) == [
        datetime(2026, 11, 30, 18), datetime(2026, 12, 1)
    ]
    for errato in (datetime(2026, 12, 1, 3), datetime(2026, 12, 1, 6, 30)):
        with pytest.raises(nuvole.NuvoleError):
            nuvole.slot_finestra(errato, 21)
    with pytest.raises(nuvole.NuvoleError):
        nuvole.slot_richiesti(datetime(2026, 12, 1), -1, 21)


def test_mancanti_fra_storico_e_operativo(tmp_path: Path) -> None:
    storico = storico_finto(tmp_path, osservato=(1, 1, 0, 1, 1, 1, 1, 1))
    operativo = store_nuvole(
        tmp_path / "operativo.zarr", "2026-08-12T00", frazioni_finte(4), (1, 0, 1, 0), primo_slot=8
    )
    stati = [nuvole.leggi_stato(storico), nuvole.leggi_stato(operativo)]
    assert stati[0].ultimo_istante == datetime(2026, 8, 11, 18)
    istanti = [
        datetime(2026, 8, 10, 6),   # storico, osservato
        datetime(2026, 8, 10, 12),  # storico, non osservato
        datetime(2026, 8, 12, 0),   # operativo, osservato
        datetime(2026, 8, 12, 6),   # operativo, non osservato
        datetime(2026, 8, 13, 0),   # oltre l'asse operativo
        datetime(2026, 8, 9, 18),   # prima dell'asse storico
    ]
    assert nuvole.fonte_degli_istanti(istanti, stati) == [0, None, 1, None, None, None]
    assert nuvole.slot_mancanti(istanti, stati) == [istanti[i] for i in (1, 3, 4, 5)]
    # Uno store operativo ancora assente vale come vuoto.
    assert nuvole.leggi_stato(tmp_path / "assente.zarr") is None
    assert nuvole.fonte_degli_istanti(istanti[:3], [stati[0], None]) == [0, None, None]


# --------------------------------------------------------------------------- #
# Conversione: la codifica e' quella del convertitore storico
# --------------------------------------------------------------------------- #


def disco_finto() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classi CLM di un ritaglio 120 x 160 alla SEVIRI e la sua mappa sul reticolo vero di H.

    Blocchi di 6 x 5 pixel cadono nella stessa cella (30 pixel, come la mediana vera), una
    fascia e' fuori dal disco e un rettangolo e' senza dato.
    """
    griglia = costruttore.GRID
    generatore = np.random.default_rng(7)
    righe, colonne = 120, 160
    riga_cella = np.arange(righe)[:, None] // 6 + 100
    colonna_cella = np.arange(colonne)[None, :] // 5 + 200
    indice = (riga_cella * griglia.width + colonna_cella).astype(np.int32).reshape(-1)
    dentro = np.ones(righe * colonne, dtype=bool)
    dentro[: 6 * colonne] = False  # prima riga di celle fuori dal disco
    classi = generatore.integers(0, 3, size=(righe, colonne)).astype(np.uint8)
    classi[60:90, :50] = 3  # senza dato
    classi[30:36, 100:110] = np.array([3, 3, 3, 2, 2, 2, 1, 1, 0, 3], dtype=np.uint8)
    return classi, indice, dentro


def codifica_attesa(classi: np.ndarray, indice: np.ndarray, dentro: np.ndarray) -> np.ndarray:
    """Quota di ogni classe fra i pixel di ogni cella, in 255-esimi (calcolo in float32)."""
    griglia = costruttore.GRID
    conta = np.zeros((griglia.n_cells, 4), dtype=np.int64)
    np.add.at(conta, (indice[dentro], classi.reshape(-1)[dentro]), 1)
    totale = conta.sum(axis=1, keepdims=True)
    quote = np.where(totale > 0, conta / np.maximum(totale, 1), 0.0).astype(np.float32)
    scala = np.rint(quote * 255.0).astype(np.uint8)
    return scala.reshape(griglia.height, griglia.width, 4).transpose(2, 0, 1)


def test_conversione_uguale_al_convertitore_storico(tmp_path: Path, monkeypatch) -> None:
    classi, indice, dentro = disco_finto()
    monkeypatch.setattr(
        costruttore, "read_cloud_mask", lambda archivio: (classi, dict(CHIAVI_2026))
    )
    storiche = costruttore.frazioni_slot(Path("qualsiasi.zip"), indice, dentro)
    assert np.array_equal(storiche, codifica_attesa(classi, indice, dentro))

    pixel = np.bincount(indice[dentro], minlength=costruttore.GRID.n_cells)
    np.savez_compressed(
        tmp_path / "indice_seviri.npz", indice=indice, dentro=dentro,
        pixel_per_cella=pixel.reshape(costruttore.GRID.height, costruttore.GRID.width),
    )
    chiavi = {
        "riferimento.zip": CHIAVI_2009, "prodotto.zip": CHIAVI_2026, "rss.zip": CHIAVI_9_5_EST
    }
    monkeypatch.setattr(
        nuvole, "chiavi_geometria", lambda archivio: dict(chiavi[Path(archivio).name])
    )
    assert nuvole.firma_geometria(CHIAVI_2009) == nuvole.firma_geometria(CHIAVI_2026)
    assert nuvole.firma_geometria(CHIAVI_9_5_EST) != nuvole.firma_geometria(CHIAVI_2026)

    convertitore = nuvole.ConvertitoreStorico(
        tmp_path / "riferimento.zip", tmp_path / "indice_seviri.npz", tmp_path / "indici"
    )
    frazioni, geometria = convertitore.frazioni(tmp_path / "prodotto.zip")
    assert geometria == nuvole.GEOMETRIA_STORICA
    assert frazioni.dtype == np.uint8 and np.array_equal(frazioni, storiche)

    # Le celle tutte senza dato, fuori dal disco o senza pixel diventano NaN come in addestramento.
    campo = frazione_nuvolosa(frazioni[np.newaxis][:, :3], np.ones(1))[0]
    quote = codifica_attesa(classi, indice, dentro).astype(np.float32) / 255.0
    note = quote[:3].sum(axis=0) >= 0.5
    assert np.array_equal(np.isfinite(campo), note)
    assert np.isfinite(campo).sum() > 0 and (~np.isfinite(campo[100:120, 200:232])).sum() > 0
    nuvoloso = quote[2] / np.maximum(quote[:3].sum(axis=0), 1e-6)
    assert np.allclose(campo[note], nuvoloso[note], atol=1e-6)

    # Un'altra geometria (Meteosat a 9,5 E) non usa la mappa storica ma una propria.
    altra = indice.copy()
    altra[dentro] += 1
    firma = nuvole.firma_geometria(CHIAVI_9_5_EST)
    (tmp_path / "indici").mkdir()
    np.savez_compressed(
        tmp_path / "indici" / f"indice_seviri_{firma}.npz", indice=altra, dentro=dentro,
        pixel_per_cella=pixel.reshape(costruttore.GRID.height, costruttore.GRID.width),
    )
    frazioni_rss, geometria_rss = convertitore.frazioni(tmp_path / "rss.zip")
    assert geometria_rss == firma
    assert np.array_equal(frazioni_rss, costruttore.frazioni_slot(Path("x.zip"), altra, dentro))
    assert not np.array_equal(frazioni_rss, storiche)

    with pytest.raises(nuvole.NuvoleError):
        nuvole.ConvertitoreStorico(tmp_path / "riferimento.zip", tmp_path / "manca.npz", tmp_path)


# --------------------------------------------------------------------------- #
# Store operativo e lettura come in addestramento
# --------------------------------------------------------------------------- #


def test_lettura_uguale_al_lettore_di_addestramento(tmp_path: Path) -> None:
    storico = storico_finto(tmp_path, osservato=(1, 1, 0, 1, 1, 1, 1, 1))
    with xr.open_zarr(storico) as dati:
        tempi = dati["valid_time"].values
        griglia = {"latitude": dati["latitude"].values, "longitude": dati["longitude"].values}
    xr.Dataset(
        {"t2m": (("slot", "latitude", "longitude"), np.full((8, 3, 4), 270.0, dtype=np.float32))},
        coords={"slot": np.arange(8, dtype=np.int32), "valid_time": ("slot", tempi), **griglia},
    ).to_zarr(tmp_path / "era5.zarr", consolidated=True, zarr_format=2)
    finestra = ZarrWindowReader(
        tmp_path / "era5.zarr", ["t2m"], nuvole_path=storico
    ).read_window(0, 8)["nuvole_sat"]

    istanti = [np.datetime64(tempo, "us").item() for tempo in tempi]
    campo, disponibile = nuvole.nuvole_per_istanti(istanti, [storico, tmp_path / "manca.zarr"])
    assert np.array_equal(campo, finestra, equal_nan=True)
    assert np.array_equal(disponibile, np.isfinite(finestra))
    assert not disponibile[2].any() and not disponibile[:, 0, 0].any() and disponibile[0, 1, 1]


def test_store_operativo_scrive_rilegge_e_si_allunga_in_coda(tmp_path: Path) -> None:
    storico = storico_finto(tmp_path)
    operativo = tmp_path / "msg_clm_recente.zarr"
    stato = nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 12, 6))
    assert [np.datetime64(t, "h") for t in stato.tempi] == [
        np.datetime64("2026-08-12T00"), np.datetime64("2026-08-12T06")
    ]
    assert stato.slot.tolist() == [8, 9] and not stato.osservato.any()

    nuovo = frazioni_finte(1, seme=5)[0]
    posizione = nuvole.posizione_nello_store(stato, datetime(2026, 8, 12, 6))
    nuvole.scrivi_frazioni(operativo, posizione, nuovo, 30)
    istante = [datetime(2026, 8, 12, 6)]
    # Finche' `osservato` non e' scritto lo slot resta mancante.
    _, disponibile = nuvole.nuvole_per_istanti(istante, [storico, operativo])
    assert not disponibile.any()
    nuvole.segna_osservato(operativo, posizione)
    campo, disponibile = nuvole.nuvole_per_istanti(istante, [storico, operativo])
    atteso = frazione_nuvolosa(nuovo[np.newaxis][:, :3], np.ones(1))[0]
    assert np.array_equal(campo[0], atteso, equal_nan=True)
    assert np.array_equal(disponibile[0], np.isfinite(atteso)) and disponibile[0].any()

    stato = nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 13))
    assert stato.tempi.size == 5 and stato.slot.tolist() == [8, 9, 10, 11, 12]
    assert stato.osservato.tolist() == [False, True, False, False, False]
    with xr.open_zarr(operativo) as dati:
        assert np.array_equal(dati["frazioni"].isel(slot=posizione).values, nuovo)
        assert int(dati["eta_minuti"].values[posizione]) == 30
        assert int(dati["pixel_per_cella"].values[0, 0]) == 30
    # Un `fino_a` piu' vecchio non accorcia l'asse; lo storico non si scrive.
    assert nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 12)).tempi.size == 5
    with pytest.raises(nuvole.NuvoleError):
        nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 11, 18))
    with pytest.raises(nuvole.NuvoleError):
        nuvole.posizione_nello_store(stato, datetime(2026, 8, 14))

    # Uno store che non continua lo storico (parte uno slot dopo) viene rifiutato.
    sfasato = store_nuvole(
        tmp_path / "sfasato.zarr", "2026-08-12T06", frazioni_finte(2), (0, 0), primo_slot=8
    )
    with pytest.raises(nuvole.NuvoleError):
        nuvole.controlla_store_operativo(sfasato, storico)


def test_l_allungamento_dello_store_operativo_conserva_gli_attributi(tmp_path: Path) -> None:
    storico = storico_finto(tmp_path)
    operativo = tmp_path / "msg_clm_recente.zarr"
    nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 12, 6))
    with xr.open_zarr(operativo, consolidated=True) as dati:
        creati = dict(dati.attrs)
    assert creati["store_storico"] == "msg_clm_griglia.zarr"
    assert "255-esimi" in creati["descrizione"]
    # Con `append_dim` gli attributi globali diventerebbero quelli, vuoti, degli slot aggiunti.
    nuvole.prepara_store_operativo(operativo, storico, datetime(2026, 8, 13))
    for consolidato in (True, False):
        with xr.open_zarr(operativo, consolidated=consolidato) as dati:
            assert dati.sizes["slot"] == 5
            assert dict(dati.attrs) == creati


# --------------------------------------------------------------------------- #
# Client REST e CLI, con un Data Store finto
# --------------------------------------------------------------------------- #


class RispostaFinta:
    def __init__(self, contenuto: dict) -> None:
        self._contenuto = contenuto

    def json(self) -> dict:
        return self._contenuto


class SessioneFinta:
    """Due pagine di ricerca da due prodotti l'una."""

    def __init__(self) -> None:
        self.richieste: list[dict] = []

    def get(self, url: str, **opzioni):
        self.richieste.append(opzioni["params"])
        inizio = opzioni["params"]["si"]
        elementi = [
            {
                "id": f"MSG3-SEVI-MSGCLMK-0100-0100-2026120100{minuti:02d}00.000000000Z-NA",
                "properties": {"updated": "2026-12-01T00:14:00Z", "links": {"data": [
                    {"href": f"https://api.eumetsat.int/data/download/1.0.0/p{minuti}"}
                ]}},
            }
            for minuti in (15 * inizio, 15 * inizio + 15)
        ]
        return RispostaFinta({"totalResults": "4.0E0", "features": elementi if inizio < 4 else []})


def test_ricerca_rest_pagine_indirizzi_e_url_ammessi() -> None:
    sessione = SessioneFinta()
    collezione = aggiorna.CollezioneDataStore(sessione, "EO:EUM:DAT:MSG:CLM")
    prodotti = collezione.search(
        dtstart=datetime(2026, 11, 30, 23, 15, tzinfo=UTC),
        dtend=datetime(2026, 12, 1, 0, 45, tzinfo=UTC),
    )
    assert [p.url.rsplit("/", 1)[-1] for p in prodotti] == ["p0", "p15", "p30", "p45"]
    assert [r["si"] for r in sessione.richieste] == [0, 2]
    assert sessione.richieste[0]["dtstart"] == "2026-11-30T23:15:00Z"
    assert prodotti[0].pubblicato == "2026-12-01T00:14:00Z" and str(prodotti[0]).startswith("MSG3")

    assert aggiorna.controlla_url("https://api.eumetsat.int/token")
    for errato in (
        "http://api.eumetsat.int/token", "https://eumetsat.int.example.com/x",
        "https://example.com/api.eumetsat.int", "file:///C:/x",
    ):
        with pytest.raises(RuntimeError):
            aggiorna.controlla_url(errato)
    with pytest.raises(RuntimeError):
        aggiorna.ProdottoDataStore(sessione, "x", "https://altro.example.com/x", None)
    with pytest.raises(SystemExit):
        aggiorna.leggi_argomenti(["--fino-a", "2026-12-01T03"])


class ProdottoFinto:
    def __init__(self, istante: datetime, scaricati: list[str]) -> None:
        self.id = f"MSG3-SEVI-MSGCLMK-0100-0100-{istante:%Y%m%d%H%M%S}.000000000Z-NA"
        self._scaricati = scaricati

    def open(self):
        self._scaricati.append(self.id)
        return contextlib.nullcontext(io.BytesIO(f"zip finto {self.id}".encode()))


class CollezioneFinta:
    def __init__(self, istanti: list[datetime]) -> None:
        self.istanti = istanti
        self.scaricati: list[str] = []

    def search(self, dtstart: datetime, dtend: datetime) -> list[ProdottoFinto]:
        return [
            ProdottoFinto(istante, self.scaricati)
            for istante in self.istanti
            if dtstart <= istante <= dtend
        ]


class ConvertitoreFinto:
    """Frazioni ricavate dal nome del prodotto, sul reticolo dello store finto."""

    def __init__(self, *argomenti) -> None:
        pass

    def frazioni(self, archivio: Path) -> tuple[np.ndarray, str]:
        seme = zlib.crc32(Path(archivio).read_bytes())
        return frazioni_finte(1, seme=seme)[0], nuvole.GEOMETRIA_STORICA


def ogni_15_minuti(dal: datetime, al: datetime) -> list[datetime]:
    quanti = int((al - dal) / timedelta(minutes=15)) + 1
    return [dal + timedelta(minutes=15 * passo) for passo in range(quanti)]


def agosto(giorno: int, ora: int, minuti: int = 0) -> datetime:
    return datetime(2026, 8, giorno, ora, minuti, tzinfo=UTC)


def test_aggiornamento_scarica_scrive_ed_e_ripetibile(tmp_path: Path, monkeypatch, capsys) -> None:
    storico = storico_finto(tmp_path)
    operativo = tmp_path / "msg_clm_recente.zarr"
    # Nessun prodotto fra le 05:30 e le 13:00 del 12/08: lo slot delle 06 prende le 05:30 (-30
    # minuti), quello delle 12 resta senza prodotto (ne' entro 45 minuti ne' nelle 6 ore prima).
    collezione = CollezioneFinta(
        ogni_15_minuti(agosto(11, 12), agosto(12, 5, 30))
        + ogni_15_minuti(agosto(12, 13), agosto(13, 0))
    )
    monkeypatch.setattr(aggiorna, "SessioneDataStore", lambda chiave, segreto: None)
    monkeypatch.setattr(aggiorna, "CollezioneDataStore", lambda sessione, nome: collezione)
    monkeypatch.setattr(aggiorna, "ConvertitoreStorico", ConvertitoreFinto)
    monkeypatch.setattr(aggiorna, "registra_esecuzione", lambda nome: contextlib.nullcontext())
    monkeypatch.setenv("EUMETSAT_CONSUMER_KEY", "chiave-finta")
    monkeypatch.setenv("EUMETSAT_CONSUMER_SECRET", "segreto-finto")
    monkeypatch.setenv("TEMP", str(tmp_path))
    comando = [
        "--fino-a", "2026-08-13T00", "--slot-finestra", "8", "--attesa-minuti", "0",
        "--storico", str(storico), "--store", str(operativo), "--archivi", str(tmp_path / "zip"),
        "--env-file", str(tmp_path / "nessuno.env"),
    ]

    assert aggiorna.main(comando) == 1
    assert not operativo.exists() and not collezione.scaricati
    assert "mancanti: 5 (5 da scaricare" in capsys.readouterr().out

    assert aggiorna.main([*comando, "--scarica"]) == 1
    stato = nuvole.leggi_stato(operativo)
    assert stato.osservato.tolist() == [True, True, False, True, True]
    assert len(collezione.scaricati) == 4
    manifest = json.loads((tmp_path / "msg_clm_recente_manifest.json").read_text(encoding="utf-8"))
    assert manifest["20260812T1200Z"]["status"] == "unavailable"
    assert manifest["20260812T0600Z"]["source_offset_minutes"] == -30
    assert manifest["20260812T0600Z"]["slot"] == 9
    assert manifest["20260812T0600Z"]["geometria"] == nuvole.GEOMETRIA_STORICA
    with xr.open_zarr(operativo) as dati:
        assert dati["eta_minuti"].values.tolist() == [0, 30, 0, 0, 0]
    assert not (tmp_path / "msg_clm_recente.zarr.lock").exists()
    output = capsys.readouterr().out
    assert "chiave-finta" not in output and "segreto-finto" not in output

    # Ripetibile: ritenta solo lo slot senza prodotto, senza riscaricare gli altri.
    assert aggiorna.main([*comando, "--scarica"]) == 1
    assert len(collezione.scaricati) == 4

    # Interruzione fra manifest e `osservato`: lo zip integro si riusa senza riscaricarlo.
    xr.Dataset({"osservato": (("slot",), np.zeros(1, dtype=np.uint8))}).to_zarr(
        operativo, mode="r+", region={"slot": slice(0, 1)}, consolidated=False
    )
    collezione.istanti.append(agosto(12, 12))
    assert aggiorna.main([*comando, "--scarica"]) == 0
    assert len(collezione.scaricati) == 5
    assert nuvole.leggi_stato(operativo).osservato.all()
    _, disponibile = nuvole.nuvole_per_istanti(
        nuvole.slot_finestra(datetime(2026, 8, 13), 8), [storico, operativo]
    )
    assert disponibile[:, 1, 1].all() and not disponibile[:, 0, 0].any()
    assert aggiorna.main(comando) == 0
