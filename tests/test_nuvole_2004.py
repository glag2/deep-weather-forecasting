"""Nuvole Meteosat 2004-2008 senza rete: scaricamento, costruzione dello store nuovo, verifiche."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import zipfile
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import costruisci_nuvole_2004 as costruisci
import scarica_nuvole_2004 as scarica
import verifica_nuvole_2004 as verifica

CLASSI = np.array(["sereno_acqua", "sereno_terra", "nuvola", "senza_dato"], dtype=object)
INIZIO_ASSE = np.datetime64("2004-07-10T00", "ns")


def frazioni_finte(n_slot: int, altezza: int, larghezza: int, seme: int = 0) -> np.ndarray:
    """Frazioni in 255-esimi per cella, tutte osservate in buona parte."""
    pesi = np.random.default_rng(seme).random((n_slot, 4, altezza, larghezza))
    pesi[:, :3] = 0.3 + 0.7 * pesi[:, :3]
    pesi[:, 3] *= 0.2
    return np.rint(pesi / pesi.sum(axis=1, keepdims=True) * 255.0).astype(np.uint8)


def impronte(radice: Path) -> dict[str, tuple[str, int]]:
    return {
        p.relative_to(radice).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(),
                                           p.stat().st_mtime_ns)
        for p in radice.rglob("*") if p.is_file()
    }


def chiave(slot: int) -> str:
    momento = (INIZIO_ASSE + np.timedelta64(6 * slot, "h")).astype("datetime64[s]").item()
    return f"{momento:%Y%m%dT%H%MZ}"


# --------------------------------------------------------------------------- #
# Scaricamento
# --------------------------------------------------------------------------- #


class ProdottoFinto:
    def __init__(self, istante: datetime, scaricati: list[str]) -> None:
        self.id = f"MSG1-SEVI-MSGCLMK-0100-0100-{istante:%Y%m%d%H%M%S}.000000000Z-NA"
        self._scaricati = scaricati

    def open(self):
        self._scaricati.append(self.id)
        return contextlib.nullcontext(io.BytesIO(f"zip finto {self.id}".encode()))


class CollezioneFinta:
    def __init__(self, istanti: list[datetime]) -> None:
        self.istanti = istanti
        self.scaricati: list[str] = []

    def search(self, dtstart: datetime, dtend: datetime) -> list[ProdottoFinto]:
        return [ProdottoFinto(i, self.scaricati) for i in self.istanti if dtstart <= i <= dtend]


def ogni_15_minuti(dal: datetime, al: datetime) -> list[datetime]:
    return [dal + timedelta(minutes=15 * passo) for passo in range((al - dal) // timedelta(
        minutes=15) + 1)]


def luglio(giorno: int, ora: int, minuti: int = 0) -> datetime:
    return datetime(2004, 7, giorno, ora, minuti, tzinfo=UTC)


def test_scaricamento_regola_storica_ripartibile_e_fermo(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Prodotti fino alle 05:30 e dalle 13:00: le 06 prendono le 05:30 (-30 minuti), le 12 non
    # hanno nulla ne' entro 45 minuti ne' nelle 6 ore prima.
    collezione = CollezioneFinta(
        ogni_15_minuti(luglio(14, 23), luglio(15, 5, 30))
        + ogni_15_minuti(luglio(15, 13), luglio(15, 19))
    )
    monkeypatch.setattr(scarica, "SessioneDataStore", lambda chiave, segreto: None)
    monkeypatch.setattr(scarica, "CollezioneDataStore", lambda sessione, nome: collezione)
    monkeypatch.setattr(scarica, "registra_esecuzione", lambda nome: contextlib.nullcontext())
    monkeypatch.setattr(scarica, "priorita_bassa", lambda: None)
    monkeypatch.setenv("EUMETSAT_CONSUMER_KEY", "chiave-finta")
    monkeypatch.setenv("EUMETSAT_CONSUMER_SECRET", "segreto-finto")
    monkeypatch.setenv("TEMP", str(tmp_path))
    archivi = tmp_path / "zip"
    manifest = archivi / "manifest_prova.jsonl"
    comando = [
        "--da", "2004-07-15T00", "--a", "2004-07-15T18", "--archivi", str(archivi),
        "--manifest", str(manifest), "--thread", "2", "--disco-minimo-gb", "0",
        "--env-file", str(tmp_path / "nessuno.env"),
    ]

    assert scarica.main([*comando, "--prova"]) == 0
    assert not manifest.exists() and not collezione.scaricati

    assert scarica.main(comando) == 0
    record, fine = scarica.leggi_manifest(manifest)
    assert record["20040715T0000Z"]["source_offset_minutes"] == 0
    assert record["20040715T0600Z"]["source_offset_minutes"] == -30
    assert record["20040715T1200Z"]["status"] == "unavailable"
    assert record["20040715T1800Z"]["product_id"].endswith("20040715180000.000000000Z-NA")
    assert (fine["scaricati"], fine["non_disponibili"], fine["falliti"]) == (3, 1, 0)
    zip_06 = archivi / "2004" / "07" / "clm_full_20040715T0600Z.zip"
    assert hashlib.sha256(zip_06.read_bytes()).hexdigest() == record["20040715T0600Z"]["sha256"]
    assert not scarica.file_blocco(manifest).exists()
    assert len(collezione.scaricati) == 3

    # Ripartibile: niente da riscaricare, ma un nuovo giro chiuso da `fine`.
    assert scarica.main(comando) == 0
    assert len(collezione.scaricati) == 3
    assert scarica.leggi_manifest(manifest)[1] is not None

    # Disco sotto la soglia: si ferma prima di scaricare e senza `fine`.
    monkeypatch.setattr(scarica, "disco_libero_gb", lambda cartella: 10.0)
    altro = tmp_path / "altro.jsonl"
    fermo = [*comando[:6], "--manifest", str(altro), "--thread", "1", "--disco-minimo-gb", "25",
             *comando[12:]]
    assert scarica.main(fermo) == 2
    assert scarica.leggi_manifest(altro) == ({}, None)
    assert len(collezione.scaricati) == 3

    uscita = capsys.readouterr().out
    assert "chiave-finta" not in uscita and "segreto-finto" not in uscita
    with pytest.raises(SystemExit):
        scarica.leggi_argomenti(["--archivi", str(archivi), "--manifest",
                                 str(archivi / "manifest.jsonl")])


def test_manifest_avvio_annulla_la_fine_precedente(tmp_path: Path) -> None:
    manifest = tmp_path / "m.jsonl"
    righe = [
        {"avvio": "t0"},
        {"target_utc": "A", "status": "failed"},
        {"fine": "t1", "falliti": 1},
        {"avvio": "t2"},
        {"target_utc": "A", "status": "unavailable"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in righe) + "\n{rotta", encoding="utf-8")
    record, fine = scarica.leggi_manifest(manifest)
    assert fine is None and record["A"]["status"] == "unavailable"
    assert scarica.risolto(record["A"]) and not scarica.risolto({"status": "failed"})


# --------------------------------------------------------------------------- #
# Costruzione dello store nuovo
# --------------------------------------------------------------------------- #

N_SLOT, OSSERVATI_DA, ALTEZZA, LARGHEZZA = 64, 40, 3, 4
# Slot 20-39: il primo blocco da 16 comincia a meta' (16-19 restano vuoti), l'ultimo e' a
# meta' con lo storico (40-47 osservati), il blocco 48-63 non si tocca.
DA, A = "2004-07-15T00", "2004-07-19T18"


def store_storico(percorso: Path) -> Path:
    tempi = INIZIO_ASSE + np.arange(N_SLOT) * np.timedelta64(6, "h")
    frazioni = np.zeros((N_SLOT, 4, ALTEZZA, LARGHEZZA), dtype=np.uint8)
    frazioni[OSSERVATI_DA:] = frazioni_finte(N_SLOT - OSSERVATI_DA, ALTEZZA, LARGHEZZA, seme=3)
    osservato = (np.arange(N_SLOT) >= OSSERVATI_DA).astype(np.uint8)
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"), frazioni),
            "osservato": (("slot",), osservato),
            "eta_minuti": (("slot",), (15 * osservato).astype(np.int16)),
            "pixel_per_cella": (("latitude", "longitude"),
                                np.full((ALTEZZA, LARGHEZZA), 30, dtype=np.int32)),
        },
        coords={
            "slot": np.arange(N_SLOT, dtype=np.int32),
            "classe": CLASSI,
            "latitude": np.linspace(47.0, 46.5, ALTEZZA).astype(np.float32),
            "longitude": np.linspace(11.0, 11.75, LARGHEZZA).astype(np.float32),
            "valid_time": (("slot",), tempi),
        },
    ).to_zarr(
        percorso, consolidated=True, zarr_format=2,
        encoding={"frazioni": {"chunks": (16, 4, ALTEZZA, LARGHEZZA)}},
    )
    return percorso


def record_scaricati(cartella: Path, slot: range) -> list[dict]:
    """Zip finti e record come quelli di `download_target`: 25 senza prodotto, 33 fallito."""
    righe = []
    for s in slot:
        if s == 25:
            righe.append({"status": "unavailable", "target_utc": chiave(s)})
            continue
        if s == 33:
            righe.append({"status": "failed", "target_utc": chiave(s), "error": "rete"})
            continue
        archivio = cartella / f"clm_full_{chiave(s)}.zip"
        archivio.write_bytes(f"zip finto {s}".encode())
        righe.append({
            "status": "downloaded", "target_utc": chiave(s), "path": str(archivio),
            "size_bytes": archivio.stat().st_size,
            "sha256": hashlib.sha256(archivio.read_bytes()).hexdigest(),
            "product_id": f"MSG1-SEVI-MSGCLMK-0100-0100-{chiave(s)[:8]}120000.000000000Z-NA",
            "source_offset_minutes": -30 if s == 21 else 0, "source_kind": "nearest",
            "source_utc": chiave(s),
        })
    return righe


class ConvertitoreFinto:
    """Frazioni ricavate dai byte dello zip, con la forma del reticolo finto."""

    chiamate: ClassVar[list[str]] = []

    def __init__(self, *argomenti) -> None:
        pass

    def frazioni(self, archivio: Path) -> tuple[np.ndarray, str]:
        ConvertitoreFinto.chiamate.append(Path(archivio).name)
        seme = zlib.crc32(Path(archivio).read_bytes())
        return frazioni_finte(1, ALTEZZA, LARGHEZZA, seme=seme)[0], "storica"


def test_costruzione_copia_riempie_riprende_e_non_tocca_lo_storico(
    tmp_path: Path, monkeypatch
) -> None:
    storico = store_storico(tmp_path / "msg_clm_griglia.zarr")
    prima = impronte(storico)
    ConvertitoreFinto.chiamate.clear()
    destinazione = tmp_path / "msg_clm_griglia_2004.zarr"
    scaricati = tmp_path / "scaricati.jsonl"
    (tmp_path / "zip").mkdir()
    righe = record_scaricati(tmp_path / "zip", range(20, 40))
    monkeypatch.setattr(costruisci, "ConvertitoreStorico", ConvertitoreFinto)
    monkeypatch.setattr(costruisci, "registra_esecuzione", lambda nome: contextlib.nullcontext())
    monkeypatch.setattr(costruisci, "priorita_bassa", lambda: None)
    monkeypatch.setattr(costruisci, "PAUSA_SCARICAMENTO_S", 0)
    comando = [
        "--storico", str(storico), "--destinazione", str(destinazione),
        "--scaricati", str(scaricati), "--da", DA, "--a", A, "--soglia-memoria", "100",
        "--attesa-scaricamento-min", "0", "--cartella-indici", str(tmp_path / "indici"),
    ]

    # Scaricamento a meta' e fermo: si scrive il primo blocco, poi ci si ferma ad aspettare.
    for riga in righe[:12]:
        scarica.aggiungi_riga(scaricati, riga)
    with pytest.raises(SystemExit):
        costruisci.main(comando)
    parziale = tmp_path / "msg_clm_griglia_2004.zarr.part"
    assert parziale.exists() and not destinazione.exists()
    assert sorted(ConvertitoreFinto.chiamate) == sorted(
        f"clm_full_{chiave(s)}.zip" for s in range(20, 32) if s != 25
    )

    # Ripresa a scaricamento finito: solo il secondo blocco, poi verifica e rinomina.
    ConvertitoreFinto.chiamate.clear()
    for riga in righe[12:]:
        scarica.aggiungi_riga(scaricati, riga)
    scarica.aggiungi_riga(scaricati, {"fine": "t", "falliti": 1})
    monkeypatch.setattr(costruisci, "RITORNI_VERIFICA", 0)
    assert costruisci.main(comando) == 0
    assert sorted(ConvertitoreFinto.chiamate) == sorted(
        f"clm_full_{chiave(s)}.zip" for s in range(32, 40) if s != 33
    )
    assert destinazione.exists() and not parziale.exists()
    assert impronte(storico) == prima

    copiati = json.loads((tmp_path / "msg_clm_griglia_2004_copia.json").read_text("utf-8"))
    assert copiati["verificata"] and set(copiati["file"]) == set(prima)
    dopo = impronte(destinazione)
    for relativo in (".zmetadata", "frazioni/3.0.0.0", "valid_time/0", "pixel_per_cella/0.0"):
        assert dopo[relativo][0] == prima[relativo][0]

    with xr.open_zarr(storico) as vecchio, xr.open_zarr(destinazione) as nuovo:
        assert set(nuovo.variables) == set(vecchio.variables)
        assert nuovo["frazioni"].encoding["chunks"] == vecchio["frazioni"].encoding["chunks"]
        attesi = np.zeros(N_SLOT, dtype=np.uint8)
        attesi[20:40] = 1
        attesi[[25, 33]] = 0
        attesi[OSSERVATI_DA:] = 1
        assert nuovo["osservato"].values.tolist() == attesi.tolist()
        eta = nuovo["eta_minuti"].values
        assert eta[21] == 30 and eta[20] == 0 and (eta[OSSERVATI_DA:] == 15).all()
        frazioni = nuovo["frazioni"].values
        assert not frazioni[16:20].any() and not frazioni[[25, 33]].any()
        assert np.array_equal(frazioni[OSSERVATI_DA:], vecchio["frazioni"].values[OSSERVATI_DA:])
        seme = zlib.crc32(b"zip finto 22")
        assert np.array_equal(frazioni[22], frazioni_finte(1, ALTEZZA, LARGHEZZA, seme=seme)[0])

    voci = costruisci.leggi_righe(tmp_path / "msg_clm_griglia_2004_manifest.jsonl")
    per_slot = {v["slot"]: v for v in voci if "target_utc" in v}
    assert per_slot[25]["stato"] == "senza_prodotto"
    assert per_slot[33]["stato"] == "scaricamento_fallito"
    assert per_slot[21]["eta_minuti"] == 30 and per_slot[21]["satellite"] == "MSG1"
    assert voci[-1]["verifica"]["ok"] is True

    # Di nuovo, a store costruito: solo verifica, con le riconversioni.
    monkeypatch.setattr(costruisci, "RITORNI_VERIFICA", 4)
    assert costruisci.main(comando) == 0
    assert impronte(storico) == prima


def test_costruzione_rifiuta_lo_storico_come_destinazione_e_slot_gia_osservati(
    tmp_path: Path, monkeypatch
) -> None:
    storico = store_storico(tmp_path / "msg_clm_griglia.zarr")
    with pytest.raises(SystemExit):
        costruisci.leggi_argomenti(["--storico", str(storico), "--destinazione", str(storico)])
    with pytest.raises(SystemExit):
        costruisci.leggi_argomenti(
            ["--storico", str(storico), "--destinazione", str(storico / "dentro.zarr")]
        )
    monkeypatch.setattr(costruisci, "registra_esecuzione", lambda nome: contextlib.nullcontext())
    monkeypatch.setattr(costruisci, "priorita_bassa", lambda: None)
    prima = impronte(storico)
    with pytest.raises(SystemExit, match="gia' slot osservati"):
        costruisci.main([
            "--storico", str(storico), "--destinazione", str(tmp_path / "nuovo.zarr"),
            "--scaricati", str(tmp_path / "s.jsonl"), "--da", "2004-07-19T00",
            "--a", "2004-07-21T00", "--soglia-memoria", "100",
        ])
    assert impronte(storico) == prima


# --------------------------------------------------------------------------- #
# Verifiche
# --------------------------------------------------------------------------- #


def terra_mare(altezza: int, larghezza: int, seme: int = 1) -> np.ndarray:
    """Maschera terra/mare a macchie di 3 x 3 celle, senza periodicita'."""
    grezza = np.random.default_rng(seme).random((altezza // 3 + 1, larghezza // 3 + 1)) > 0.5
    return np.kron(grezza, np.ones((3, 3)))[:altezza, :larghezza].astype(np.float64)


def test_scansione_costa_trova_lo_spostamento() -> None:
    lsm = terra_mare(40, 90)
    costa = verifica.geolocalizzazione.maschera_costiera(lsm)
    sereno = np.full(lsm.shape, 3 * 255.0)
    esito = verifica.scansione_costa(sereno * lsm, sereno, lsm, costa)
    assert esito["r"] > 0.99 and (esito["migliore_dx"], esito["migliore_dy"]) == (0, 0)
    spostata = np.roll(lsm, -3, axis=1)  # il satellite vede in (i, j) la terra di (i, j + 3)
    esito = verifica.scansione_costa(sereno * spostata, sereno, lsm, costa)
    assert esito["migliore_dx"] == 3 and esito["r"] < 0.9
    poco_sereno = np.full(lsm.shape, 255.0)
    assert np.isnan(verifica.correlazione_costa(lsm, poco_sereno, lsm, costa, 0, 0)[0])


def test_coppie_tcc_e_formato_zip(tmp_path: Path) -> None:
    frazioni = np.zeros((4, 2, 2), dtype=np.uint8)
    frazioni[2] = [[255, 100], [0, 50]]
    frazioni[3] = [[0, 100], [255, 0]]
    pixel = np.array([[30, 30], [30, 5]])
    nuvola, tcc = verifica.coppie_tcc(frazioni, np.full((2, 2), 0.5, np.float32), pixel)
    assert np.allclose(nuvola, [1.0, 100 / 255]) and tcc.size == 2

    messaggio = b"GRIB" + b"\x00\x00\x00\x02" + (24).to_bytes(8, "big") + b"\x00" * 4 + b"7777"
    archivio = tmp_path / "prodotto.zip"
    with zipfile.ZipFile(archivio, "w") as contenuto:
        contenuto.writestr("MSG1-x.grb", b"\x00" * 272 + messaggio)
        contenuto.writestr("manifest.xml", b"<m/>")
    formato = verifica.formato_zip(archivio)
    assert (formato["prefisso_byte"], formato["edizione_grib"]) == (272, 2)
    assert (formato["lunghezza_messaggio"], formato["byte_dopo_il_messaggio"]) == (24, 0)


def test_tabella_per_anno_e_sezione_del_rapporto(tmp_path: Path, monkeypatch) -> None:
    altezza, larghezza, n_slot = 40, 90, 12
    lsm = terra_mare(altezza, larghezza)
    tempi = INIZIO_ASSE + np.arange(n_slot) * np.timedelta64(6, "h")
    griglia = {
        "latitude": np.linspace(60.0, 50.25, altezza).astype(np.float32),
        "longitude": np.linspace(0.0, 22.25, larghezza).astype(np.float32),
    }
    nuvola = np.random.default_rng(5).random((n_slot, altezza, larghezza))
    frazioni = np.stack(
        [(1 - nuvola) * (1 - lsm), (1 - nuvola) * lsm, nuvola, np.zeros_like(nuvola)], axis=1
    )
    xr.Dataset(
        {
            "frazioni": (("slot", "classe", "latitude", "longitude"),
                         np.rint(frazioni * 255).astype(np.uint8)),
            "osservato": (("slot",), np.ones(n_slot, dtype=np.uint8)),
            "eta_minuti": (("slot",), np.zeros(n_slot, dtype=np.int16)),
            "pixel_per_cella": (("latitude", "longitude"),
                                np.full((altezza, larghezza), 30, dtype=np.int32)),
        },
        coords={"slot": np.arange(n_slot, dtype=np.int32), "classe": CLASSI,
                "valid_time": (("slot",), tempi), **griglia},
    ).to_zarr(tmp_path / "nuvole.zarr", consolidated=True, zarr_format=2)
    xr.Dataset(
        {"tcc": (("slot", "latitude", "longitude"), nuvola.astype(np.float32))},
        coords={"slot": np.arange(n_slot, dtype=np.int32), "valid_time": (("slot",), tempi),
                **griglia},
    ).to_zarr(tmp_path / "era5.zarr", consolidated=True, zarr_format=2)
    xr.Dataset({"lsm": (("latitude", "longitude"), lsm.astype(np.float32))},
               coords=griglia).to_zarr(tmp_path / "statico.zarr", consolidated=True)
    rapporto = tmp_path / "rapporto.md"
    rapporto.write_text(
        f"# Titolo\n\nprima\n\n{verifica.MARCA_INIZIO}\nvecchia\n{verifica.MARCA_FINE}\n\ndopo\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(verifica, "registra_esecuzione", lambda nome: contextlib.nullcontext())
    monkeypatch.setattr(verifica, "priorita_bassa", lambda: None)

    assert verifica.main([
        "store", "--store", str(tmp_path / "nuvole.zarr"), "--era5", str(tmp_path / "era5.zarr"),
        "--statico", str(tmp_path / "statico.zarr"), "--raw", str(tmp_path),
        "--rapporto", str(rapporto), "--soglia-memoria", "100", "--campioni-per-anno", "6",
    ]) == 0
    testo = rapporto.read_text(encoding="utf-8")
    assert testo.startswith("# Titolo\n\nprima\n\n") and testo.endswith("\n\ndopo\n")
    assert "vecchia" not in testo and testo.count(verifica.MARCA_INIZIO) == 1
    riga = next(r for r in testo.splitlines() if r.startswith("| 2004 |"))
    celle = [c.strip() for c in riga.strip("|").split("|")]
    assert celle[1:3] == ["12", "12"] and celle[3].startswith("100.0%") and celle[6] == "6"
    assert float(celle[7]) > 0.95 and celle[8] == "(0, 0)" and float(celle[9]) > 0.95
    bande = [r for r in testo.splitlines() if r.startswith("| 2004 |")][1]
    assert bande.count("|") == 5 and "(0, 0)" in bande

    verifica.scrivi_sezione(tmp_path / "nuovo.md", "SEZIONE")
    assert (tmp_path / "nuovo.md").read_text(encoding="utf-8").endswith("\n\nSEZIONE\n")
