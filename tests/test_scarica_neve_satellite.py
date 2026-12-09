"""Lavoro giornaliero della neve da satellite: store operativo, ordine delle fonti, uscita."""

from __future__ import annotations

import io
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import xarray as xr

from dwf.data.neve_satellite import CAMPI_VIIRS, VERSIONI, NeveSatelliteError, leggi_cmg
from scripts import scarica_neve_satellite as scarica

OGGI = date(2026, 11, 2)
PRIMO = date(2026, 9, 1)
FINE_STORICO = date(2026, 10, 24)
BUCO = date(2026, 9, 5)
HOST = "data.nsidc.earthdatacloud.nasa.gov"


class _Calendario(date):
    """`date` del modulo con oggi fisso."""

    @classmethod
    def today(cls) -> _Calendario:
        return cls(OGGI.year, OGGI.month, OGGI.day)


def _giorni(primo: date, ultimo: date) -> list[date]:
    return [primo + timedelta(days=passo) for passo in range((ultimo - primo).days + 1)]


def test_i_blocchi_si_spezzano_oltre_il_salto() -> None:
    giorni = [
        *_giorni(date(2002, 3, 20), date(2002, 3, 27)),
        date(2002, 4, 15),
        date(2003, 12, 17),
        *_giorni(date(2026, 10, 25), date(2026, 11, 1)),
    ]
    assert scarica.blocchi_di_giorni(giorni) == [
        (date(2002, 3, 20), date(2002, 4, 15)),
        (date(2003, 12, 17), date(2003, 12, 17)),
        (date(2026, 10, 25), date(2026, 11, 1)),
    ]
    assert scarica.blocchi_di_giorni([]) == []


def test_classificazione_dei_giorni_senza_granulo() -> None:
    assenti = [date(2026, 11, 1), date(2026, 10, 12), date(2026, 10, 11), date(2002, 3, 20)]
    attesa, mai, ferma = scarica.classifica_assenti(assenti, date(2026, 10, 30), OGGI)
    # Un buco si aspetta 21 giorni: il 12/10 ancora, l'11/10 e il 2002 non usciranno piu'.
    assert attesa == [date(2026, 10, 12), date(2026, 11, 1)]
    assert mai == [date(2002, 3, 20), date(2026, 10, 11)]
    assert ferma == []
    # Dopo l'ultimo giorno pubblicato si aspettano 7 giorni, poi la fonte e' ferma.
    dopo = _giorni(date(2026, 10, 21), date(2026, 11, 1))
    attesa, mai, ferma = scarica.classifica_assenti(dopo, date(2026, 10, 20), OGGI)
    assert ferma == _giorni(date(2026, 10, 21), date(2026, 10, 25))
    assert attesa == _giorni(date(2026, 10, 26), date(2026, 11, 1))
    assert mai == []


def test_priorita_dei_prodotti_e_codici_di_fonte() -> None:
    # Lo storico resta com'era: VIIRS SNPP dal 19/01/2012, MODIS Terra prima e di riserva.
    assert scarica.prodotti_del_giorno(date(2010, 5, 1)) == ("MOD10C1",)
    assert scarica.prodotti_del_giorno(OGGI) == ("VNP10C1", "MOD10C1")
    # Store operativo: SNPP, poi i VIIRS di NOAA-20 e NOAA-21, Terra per ultimo; ognuno dal suo
    # primo giorno su NSIDC.
    assert scarica.prodotti_del_giorno(OGGI, operativo=True) == (
        "VNP10C1", "VJ110C1", "VJ210C1", "MOD10C1"
    )
    assert scarica.prodotti_del_giorno(date(2020, 1, 1), operativo=True) == (
        "VNP10C1", "VJ110C1", "MOD10C1"
    )
    assert scarica.prodotti_del_giorno(date(2010, 1, 1), operativo=True) == ("MOD10C1",)
    assert scarica.FONTI == {"MOD10C1": 1, "VNP10C1": 2, "VJ110C1": 3, "VJ210C1": 4}
    # Versioni nel catalogo NSIDC (CMR, 02/11/2026).
    assert {prodotto: VERSIONI[prodotto] for prodotto in scarica.FONTI} == {
        "MOD10C1": "61", "VNP10C1": "2", "VJ110C1": "2", "VJ210C1": "2"
    }


def _granulo_viirs(cartella: str, neve: int, sereno: int) -> bytes:
    contenuto = io.BytesIO()
    with h5py.File(contenuto, "w") as file:
        for nome, valore in (("Snow_Cover", neve), ("Clear_Index", sereno)):
            campo = np.full((3600, 7200), valore, dtype=np.uint8)
            file.create_dataset(f"{cartella}/{nome}", data=campo, compression="gzip")
    return contenuto.getvalue()


def test_i_viirs_di_noaa_20_e_21_si_leggono_come_vnp10c1() -> None:
    granulo = _granulo_viirs(CAMPI_VIIRS, 12, 34)
    attesi = leggi_cmg(granulo, "VNP10C1")
    for prodotto in ("VJ110C1", "VJ210C1"):
        for letto, atteso in zip(scarica.leggi_granulo(granulo, prodotto), attesi, strict=True):
            np.testing.assert_array_equal(letto, atteso)
    # Una griglia HDF-EOS con un altro nome e gli stessi campi.
    neve, sereno = scarica.leggi_granulo(
        _granulo_viirs("HDFEOS/GRIDS/NOAA20_Grid/Data Fields", 56, 78), "VJ110C1"
    )
    assert (neve.dtype, neve.shape, int(neve[0, 0]), int(sereno[0, 0])) == (
        np.uint8, (3600, 7200), 56, 78
    )
    senza_sereno = io.BytesIO()
    with h5py.File(senza_sereno, "w") as file:
        file.create_dataset(f"{CAMPI_VIIRS}/Snow_Cover", data=np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(NeveSatelliteError, match="Clear_Index"):
        scarica.leggi_granulo(senza_sereno.getvalue(), "VJ210C1")


@pytest.fixture
def lavoro(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Store storico fino al 24/10 e uno scaricatore senza rete con oggi il 02/11."""
    griglia = SimpleNamespace(
        region=SimpleNamespace(
            latitudes=np.array([46.5, 46.25], dtype=np.float32),
            longitudes=np.array([11.5, 11.75, 12.0], dtype=np.float32),
            n_lat=2,
            n_lon=3,
        )
    )
    stato = SimpleNamespace(
        griglia=griglia,
        store=tmp_path / "neve.zarr",
        manifest=tmp_path / "neve_manifest.json",
        registro=tmp_path / "neve_mai_pubblicati.json",
        operativo=tmp_path / "neve_recente.zarr",
        manifest_operativo=tmp_path / "neve_recente_manifest.json",
        registro_operativo=tmp_path / "neve_recente_mai_pubblicati.json",
        pubblicati={prodotto: set() for prodotto in scarica.FONTI},
        richieste=[],
    )
    scarica.inizializza_store(stato.store, griglia, _giorni(PRIMO, FINE_STORICO))

    def elenca(prodotto: str, inizio: date, fine: date) -> dict[date, str]:
        stato.richieste.append((prodotto, inizio, fine))
        return {
            giorno: f"https://{HOST}/{prodotto}.A{giorno:%Y%j}.h5"
            for giorno in stato.pubblicati[prodotto]
            if inizio <= giorno <= fine
        }

    campi = (np.full((2, 3), 0.4, dtype=np.float32), np.full((2, 3), 0.8, dtype=np.float32))
    monkeypatch.setattr(scarica, "date", _Calendario)
    monkeypatch.setattr(scarica, "Config", SimpleNamespace(load=lambda *a, **k: griglia))
    monkeypatch.setattr(scarica, "load_env_file", lambda percorso: None)
    monkeypatch.setattr(scarica, "elenca_granuli", elenca)
    monkeypatch.setattr(scarica, "ClienteNsidc", lambda *a: SimpleNamespace(scarica=str.encode))
    monkeypatch.setattr(scarica, "leggi_granulo", lambda contenuto, prodotto: (contenuto, prodotto))
    monkeypatch.setattr(scarica, "aggrega_su_h", lambda *a: campi)
    monkeypatch.setenv("EARTHDATA_USERNAME", "utente-di-prova")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "parola-di-prova")
    return stato


def _scritti(stato: SimpleNamespace, giorni: list[date]) -> None:
    voce = {"granulo": "prova.h5", "prodotto": "VNP10C1"}
    scarica.scrivi_manifest(stato.manifest, {giorno.isoformat(): voce for giorno in giorni})


def _impronta(store: Path) -> dict[str, tuple[int, int]]:
    """Dimensione e mtime di ogni file dello store: cambia se qualcosa si riscrive."""
    return {
        file.relative_to(store).as_posix(): (file.stat().st_size, file.stat().st_mtime_ns)
        for file in store.rglob("*")
        if file.is_file()
    }


def _argv(monkeypatch: pytest.MonkeyPatch, stato: SimpleNamespace, *opzioni: str) -> None:
    argv = ["scarica_neve_satellite.py", "--config", "prova.yaml", "--store", str(stato.store)]
    monkeypatch.setattr(sys, "argv", [*argv, "--workers", "1", *opzioni])


def _esegui(monkeypatch: pytest.MonkeyPatch, stato: SimpleNamespace, *opzioni: str) -> int:
    _argv(monkeypatch, stato, *opzioni)
    try:
        scarica.main()
    except SystemExit as uscita:
        return uscita.code if isinstance(uscita.code, int) else 1
    return 0


def test_incrementale_scrive_solo_lo_store_operativo_con_le_fonti_in_ordine(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _scritti(lavoro, [giorno for giorno in _giorni(PRIMO, FINE_STORICO) if giorno != BUCO])
    storico = _impronta(lavoro.store)
    manifest_storico = lavoro.manifest.read_bytes()
    lavoro.pubblicati["VNP10C1"] = set(_giorni(date(2026, 10, 25), date(2026, 10, 27)))
    lavoro.pubblicati["VJ110C1"] = {
        *_giorni(date(2026, 10, 25), date(2026, 10, 28)),
        date(2026, 11, 1),
    }
    lavoro.pubblicati["VJ210C1"] = {date(2026, 10, 28), date(2026, 10, 29)}
    lavoro.pubblicati["MOD10C1"] = set(_giorni(date(2026, 10, 28), date(2026, 10, 30)))

    assert _esegui(monkeypatch, lavoro, "--to", "2026-11-01", "--incrementale") == 0

    manifest = json.loads(lavoro.manifest_operativo.read_text(encoding="utf-8"))
    assert {giorno: voce["prodotto"] for giorno, voce in manifest.items()} == {
        "2026-10-25": "VNP10C1",
        "2026-10-26": "VNP10C1",
        "2026-10-27": "VNP10C1",
        "2026-10-28": "VJ110C1",
        "2026-10-29": "VJ210C1",
        "2026-10-30": "MOD10C1",
        "2026-11-01": "VJ110C1",
    }
    with xr.open_zarr(lavoro.operativo, consolidated=True) as letto:
        asse = letto.giorno.values.astype("datetime64[D]").tolist()
        assert asse == _giorni(FINE_STORICO + timedelta(days=1), date(2026, 11, 1))
        assert letto.fonte.values.tolist() == [2, 2, 2, 3, 4, 1, 0, 3]
        scritti = letto.fonte.values > 0
        assert np.all(letto.neve.values[scritti] == 40)
        assert np.isnan(letto.neve.values[~scritti]).all()
        assert letto.attrs["fonte"] == "0 nessuna, 1 MOD10C1, 2 VNP10C1, 3 VJ110C1, 4 VJ210C1"
        assert letto.attrs["store_storico"] == lavoro.store.name
    # Lo storico non si tocca: nessun file riscritto, il buco del 05/09 non si ritenta.
    assert _impronta(lavoro.store) == storico
    assert lavoro.manifest.read_bytes() == manifest_storico
    assert not lavoro.registro.exists() and not lavoro.registro_operativo.exists()
    assert sorted(lavoro.richieste) == sorted(
        (prodotto, date(2026, 10, 25), date(2026, 11, 1)) for prodotto in scarica.FONTI
    )
    uscita = capsys.readouterr().out
    assert "store operativo neve_recente.zarr: giorni dal 2026-10-25 al 2026-11-01" in uscita
    assert "in attesa di pubblicazione: 2026-10-31" in uscita
    assert uscita.rstrip().endswith("scritti 7, errori 0")

    # Il giorno scritto non si riscrive neanche quando esce il prodotto preferito.
    blocchi = {
        nome: valore
        for nome, valore in _impronta(lavoro.operativo).items()
        if nome.split("/")[0] in ("neve", "sereno") and not nome.split("/")[-1].startswith(".")
    }
    lavoro.pubblicati["VNP10C1"].add(date(2026, 10, 28))
    lavoro.pubblicati["MOD10C1"].add(date(2026, 10, 31))
    lavoro.richieste.clear()
    assert _esegui(monkeypatch, lavoro, "--incrementale") == 0
    manifest = json.loads(lavoro.manifest_operativo.read_text(encoding="utf-8"))
    assert (manifest["2026-10-28"]["prodotto"], manifest["2026-10-31"]["prodotto"]) == (
        "VJ110C1", "MOD10C1"
    )
    dopo = _impronta(lavoro.operativo)
    assert {nome: dopo[nome] for nome in blocchi} == blocchi
    assert "neve/6.0.0" in dopo and "neve/6.0.0" not in blocchi
    assert {(inizio, fine) for _, inizio, fine in lavoro.richieste} == {
        (date(2026, 10, 31), date(2026, 10, 31))
    }


def test_con_le_fonti_ferme_esce_con_errore_senza_registrare(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _scritti(lavoro, _giorni(PRIMO, FINE_STORICO))
    assert _esegui(monkeypatch, lavoro, "--to", "2026-11-01", "--incrementale") == 1
    assert not lavoro.registro_operativo.exists()
    uscita = capsys.readouterr().out
    # Nessun prodotto dopo lo storico: il 25/10 aspetta da 8 giorni, oltre i 7.
    assert (
        "errore 2026-10-25: nessun granulo e nessun giorno pubblicato dopo il 2026-10-24" in uscita
    )
    assert "errore 2026-10-26" not in uscita
    assert "in attesa di pubblicazione: 2026-10-26," in uscita


def test_la_prova_non_scrive_e_non_legge_le_credenziali(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _scritti(lavoro, [giorno for giorno in _giorni(PRIMO, FINE_STORICO) if giorno != BUCO])
    storico = _impronta(lavoro.store)
    prima = lavoro.manifest.read_bytes()
    lavoro.pubblicati["VNP10C1"] = {date(2026, 10, 25)}
    lavoro.pubblicati["VJ110C1"] = set(_giorni(date(2026, 10, 25), date(2026, 10, 26)))

    def vietato(*argomenti: object) -> None:
        raise AssertionError("credenziali lette in prova")

    monkeypatch.setattr(scarica, "load_env_file", vietato)
    monkeypatch.setattr(scarica, "ClienteNsidc", vietato)
    monkeypatch.delenv("EARTHDATA_USERNAME")
    monkeypatch.delenv("EARTHDATA_PASSWORD")

    assert _esegui(monkeypatch, lavoro, "--to", "2026-11-01", "--incrementale", "--prova") == 0

    assert _impronta(lavoro.store) == storico
    assert lavoro.manifest.read_bytes() == prima
    assert not lavoro.operativo.exists()
    assert not lavoro.manifest_operativo.exists() and not lavoro.registro_operativo.exists()
    uscita = capsys.readouterr().out
    assert "da scaricare 2026-10-25 VNP10C1 VNP10C1.A2026298.h5" in uscita
    assert "da scaricare 2026-10-26 VJ110C1 VJ110C1.A2026299.h5" in uscita
    assert "prova: nessun file scritto" in uscita


def test_lo_storico_resta_com_era_e_salta_i_giorni_registrati(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _scritti(lavoro, [giorno for giorno in _giorni(PRIMO, FINE_STORICO) if giorno != BUCO])
    storico = ("--from", PRIMO.isoformat(), "--to", FINE_STORICO.isoformat())
    # Senza registro il buco resta un errore, come prima.
    assert _esegui(monkeypatch, lavoro, *storico) == 1
    assert f"errore {BUCO}" in capsys.readouterr().out
    voce = {"prodotti": ["MOD10C1"], "registrato": "2026-10-26"}
    scarica.scrivi_manifest(lavoro.registro, {BUCO.isoformat(): voce})
    assert _esegui(monkeypatch, lavoro, *storico) == 0
    assert "0 giorni da scaricare" in capsys.readouterr().out


def test_lo_storico_non_si_allunga_dopo_lo_store_operativo(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scritti(lavoro, _giorni(PRIMO, FINE_STORICO))
    lavoro.pubblicati["VJ110C1"] = {date(2026, 10, 25)}
    assert _esegui(monkeypatch, lavoro, "--to", "2026-10-25", "--incrementale") == 0
    storico = _impronta(lavoro.store)
    _argv(monkeypatch, lavoro, "--from", PRIMO.isoformat(), "--to", "2026-11-01")
    with pytest.raises(SystemExit, match="non si allunga piu'"):
        scarica.main()
    _argv(monkeypatch, lavoro, "--from", PRIMO.isoformat(), "--incrementale")
    with pytest.raises(SystemExit, match="--from non vale con --incrementale"):
        scarica.main()
    assert _impronta(lavoro.store) == storico
    # Dentro l'asse storico si lavora come prima.
    entro = ("--from", PRIMO.isoformat(), "--to", FINE_STORICO.isoformat())
    assert _esegui(monkeypatch, lavoro, *entro) == 0


def test_uno_store_operativo_che_non_continua_lo_storico_ferma_il_lavoro(
    lavoro: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scritti(lavoro, _giorni(PRIMO, FINE_STORICO))
    giorni = _giorni(date(2026, 10, 27), date(2026, 10, 30))
    scarica.inizializza_store(lavoro.operativo, lavoro.griglia, giorni)
    prima = _impronta(lavoro.operativo)
    _argv(monkeypatch, lavoro, "--to", "2026-11-01", "--incrementale")
    with pytest.raises(SystemExit, match="deve partire dal 2026-10-25"):
        scarica.main()
    assert _impronta(lavoro.operativo) == prima


def test_l_allungamento_dell_asse_conserva_gli_attributi(tmp_path: Path) -> None:
    griglia = SimpleNamespace(
        region=SimpleNamespace(
            latitudes=np.array([46.5, 46.25], dtype=np.float32),
            longitudes=np.array([11.5, 11.75, 12.0], dtype=np.float32),
            n_lat=2,
            n_lon=3,
        )
    )
    store = tmp_path / "neve_recente.zarr"
    attributi = {"store_storico": "neve.zarr"}
    scarica.inizializza_store(store, griglia, _giorni(FINE_STORICO, OGGI), attributi)
    with xr.open_zarr(store, consolidated=True) as letto:
        creati = dict(letto.attrs)
    assert creati["fonte"] == "0 nessuna, 1 MOD10C1, 2 VNP10C1, 3 VJ110C1, 4 VJ210C1"
    assert creati["store_storico"] == "neve.zarr"
    # Con `append_dim` gli attributi globali diventerebbero quelli, vuoti, dei giorni aggiunti.
    giorni = _giorni(FINE_STORICO, OGGI + timedelta(days=3))
    scarica.inizializza_store(store, griglia, giorni, attributi)
    for consolidato in (True, False):
        with xr.open_zarr(store, consolidated=consolidato) as letto:
            assert letto.sizes["giorno"] == len(giorni)
            assert dict(letto.attrs) == creati
