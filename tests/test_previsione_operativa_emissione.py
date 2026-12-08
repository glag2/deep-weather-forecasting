"""Previsione operativa con --emissione: finestra, analisi mancanti, sovrascritture."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dwf.data.finestra_ifs import FinestraIncompleta, ultima_finestra
from dwf.predict import Forecast
from dwf.valutazione_quota import cerchio_di_focus
from scripts import controlla_archivi as controllo
from scripts import previsione_operativa as operativa

EMISSIONE = datetime(2026, 12, 1)


def _ogni_6_ore(inizio: datetime, quanti: int) -> list[datetime]:
    return [inizio + timedelta(hours=6 * passo) for passo in range(quanti)]


def test_la_finestra_finisce_all_emissione_anche_con_analisi_piu_recenti() -> None:
    disponibili = dict.fromkeys(_ogni_6_ore(EMISSIONE - timedelta(days=6), 40), Path("x"))
    istanti = operativa.finestra_emissione(disponibili, 21, EMISSIONE)
    assert istanti == _ogni_6_ore(EMISSIONE - timedelta(days=5), 21)
    # Senza --emissione si userebbe l'ultima finestra, quattro giorni dopo.
    assert ultima_finestra(disponibili, 21)[-1] == EMISSIONE + timedelta(days=3, hours=18)


def test_analisi_mancanti_fermano_senza_ripiego() -> None:
    finestra = _ogni_6_ore(EMISSIONE - timedelta(days=5), 21)
    disponibili = dict.fromkeys(_ogni_6_ore(EMISSIONE - timedelta(days=12), 49), Path("x"))
    del disponibili[finestra[3]], disponibili[EMISSIONE]
    # Un ripiego troverebbe la finestra completa che finisce prima del buco.
    assert ultima_finestra(disponibili, 21)[-1] == finestra[2]
    with pytest.raises(FinestraIncompleta) as errore:
        operativa.finestra_emissione(disponibili, 21, EMISSIONE)
    messaggio = str(errore.value)
    assert "mancano 2 analisi IFS su 21" in messaggio
    assert f"delle {finestra[3]:%Y-%m-%d %H}, {EMISSIONE:%Y-%m-%d %H} UTC" in messaggio


def test_emissione_da_riga_di_comando() -> None:
    assert operativa.istante_emissione("2026-12-01T00") == EMISSIONE
    assert operativa.istante_emissione("2026-12-01T18") == EMISSIONE + timedelta(hours=18)
    for sbagliata in ("2026-12-01", "2026-12-01T03", "2026-12-01T00:00", "01/12/2026T00"):
        with pytest.raises(argparse.ArgumentTypeError):
            operativa.istante_emissione(sbagliata)


def _temporanei(base: Path, contenuto: str, quanti: int = 4) -> list[Path]:
    """I primi `quanti` temporanei di una previsione con i campi a 1 km, nell'ordine di main().

    Restituisce i file definitivi, il JSON per ultimo.
    """
    definitivi = [
        base.with_suffix(".csv"),
        base.parent / f"{base.name}{operativa.SUFFISSO_DOLOMITI}",
        base.parent / f"{base.name}{operativa.SUFFISSO_1KM}",
        base.with_suffix(".json"),
    ]
    provenienza = {
        "modello": base.name.split("_", 1)[1],
        "contenuto": contenuto,
        "campi_dolomiti": {"file": definitivi[1].name},
        "uscite_1km": {"file": definitivi[2].name},
    }
    testi = [contenuto, contenuto, contenuto, json.dumps(provenienza)]
    for percorso, testo in list(zip(definitivi, testi, strict=True))[:quanti]:
        operativa.parziale(percorso).write_text(testo, encoding="utf-8")
    return definitivi


def _pubblicata(base: Path, contenuto: str) -> list[Path]:
    definitivi = _temporanei(base, contenuto)
    operativa.pubblica(base, definitivi)
    return definitivi


def _blocca_la_rinomina(monkeypatch: pytest.MonkeyPatch, bloccato: Path) -> None:
    """`os.replace` verso `bloccato` negato a ogni tentativo, come per un file tenuto aperto."""
    sostituisci = os.replace

    def bloccata(sorgente: Path, destinazione: Path) -> None:
        if Path(destinazione) == bloccato:
            raise PermissionError(f"bloccato: {destinazione}")
        sostituisci(sorgente, destinazione)

    monkeypatch.setattr(operativa.os, "replace", bloccata)
    monkeypatch.setattr(operativa, "PAUSA_SOSTITUZIONE_S", 0.0)


def test_non_sovrascrive_una_previsione_salvata(tmp_path: Path) -> None:
    base = tmp_path / "2026120100_modello"
    operativa.controlla_uscita_libera(base, sovrascrivi=False)
    _pubblicata(base, "prima")
    with pytest.raises(SystemExit, match="gia' salvata"):
        operativa.controlla_uscita_libera(base, sovrascrivi=False)
    operativa.controlla_uscita_libera(base, sovrascrivi=True)
    assert len(operativa.file_della_previsione(base)) == 4
    # Altro modello o altra emissione: liberi.
    operativa.controlla_uscita_libera(tmp_path / "2026120100_altro", sovrascrivi=False)
    operativa.controlla_uscita_libera(tmp_path / "2026120200_modello", sovrascrivi=False)
    assert not (tmp_path / operativa.QUARANTENA).exists()


@pytest.mark.parametrize("scritti", range(5))
def test_previsione_interrotta_prima_di_pubblicare(tmp_path: Path, scritti: int) -> None:
    """Processo fermato o disco pieno dopo `scritti` file: nulla risulta salvato; il tentativo
    dopo sposta i resti in quarantena, senza cancellarli, e pubblica la previsione intera."""
    base = tmp_path / "2026120100_modello"
    _temporanei(base, "interrotta", scritti)
    assert controllo.previsioni_salvate(tmp_path, "modello") == set()
    resti = sorted(percorso.name for percorso in operativa.file_della_previsione(base))
    operativa.controlla_uscita_libera(base, sovrascrivi=False)
    assert operativa.file_della_previsione(base) == []
    spostati = sorted(percorso.name for percorso in tmp_path.glob(f"{operativa.QUARANTENA}/*/*"))
    assert spostati == resti
    _pubblicata(base, "ricalcolata")
    assert controllo.previsioni_salvate(tmp_path, "modello") == {EMISSIONE}


@pytest.mark.parametrize("bloccato", range(4))
def test_rinomina_bloccata_lascia_la_previsione_incompleta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bloccato: int
) -> None:
    base = tmp_path / "2026120100_modello"
    definitivi = _temporanei(base, "nuova")
    _blocca_la_rinomina(monkeypatch, definitivi[bloccato])
    with pytest.raises(PermissionError, match="bloccato"):
        operativa.pubblica(base, definitivi)
    monkeypatch.undo()
    # Pubblicati i file prima del blocco, non il JSON: per il pianificatore non e' salvata.
    pubblicati = [percorso.exists() for percorso in definitivi]
    assert pubblicati == [True] * bloccato + [False] * (4 - bloccato)
    assert controllo.previsioni_salvate(tmp_path, "modello") == set()
    operativa.controlla_uscita_libera(base, sovrascrivi=False)
    assert operativa.file_della_previsione(base) == []
    _pubblicata(base, "ricalcolata")
    assert controllo.previsione_completa(base)


def test_sovrascrivere_conserva_intera_la_previsione_precedente(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path / "2026120100_modello"
    vecchi = _pubblicata(base, "vecchia")
    operativa.controlla_uscita_libera(base, sovrascrivi=True)
    nuovi = _temporanei(base, "nuova")
    _blocca_la_rinomina(monkeypatch, nuovi[1])
    with pytest.raises(PermissionError):
        operativa.pubblica(base, nuovi)
    monkeypatch.undo()
    # Nessun JSON valido accanto alla tabella nuova: la previsione e' incompleta...
    assert nuovi[0].read_text(encoding="utf-8") == "nuova"
    assert not controllo.previsione_completa(base)
    # ...e la precedente e' intera in quarantena.
    (cartella,) = (tmp_path / operativa.QUARANTENA).iterdir()
    assert controllo.previsione_completa(cartella / base.name)
    assert (cartella / vecchi[0].name).read_text(encoding="utf-8") == "vecchia"


def test_previsione_salvata_illeggibile_ferma_senza_quarantena(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Un JSON salvato che OneDrive o l'antivirus non lasciano leggere: si ritenta, poi errore;
    la previsione gia' emessa non si sposta e non si ricalcola."""
    base = tmp_path / "2026120100_modello"
    _pubblicata(base, "prima")
    leggi = Path.read_text
    letture = []

    def negata(percorso: Path, *argomenti, **opzioni) -> str:
        if percorso == base.with_suffix(".json"):
            letture.append(percorso)
            raise PermissionError(13, "Accesso negato", str(percorso))
        return leggi(percorso, *argomenti, **opzioni)

    monkeypatch.setattr(Path, "read_text", negata)
    monkeypatch.setattr(controllo, "PAUSA_LETTURA_S", 0.0)
    with pytest.raises(SystemExit, match="non si legge"):
        operativa.controlla_uscita_libera(base, sovrascrivi=False)
    assert len(letture) == controllo.TENTATIVI_LETTURA
    assert not (tmp_path / operativa.QUARANTENA).exists()
    assert len(operativa.file_della_previsione(base)) == 4


def test_json_di_un_altra_emissione_va_in_quarantena(tmp_path: Path) -> None:
    base = tmp_path / "2026120100_modello"
    _pubblicata(base, "prima")
    provenienza = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    provenienza["emissione_utc"] = "2026-11-30T00:00Z"
    base.with_suffix(".json").write_text(json.dumps(provenienza), encoding="utf-8")
    assert controllo.previsioni_salvate(tmp_path, "modello") == set()
    operativa.controlla_uscita_libera(base, sovrascrivi=False)
    assert operativa.file_della_previsione(base) == []
    assert len(list(tmp_path.glob(f"{operativa.QUARANTENA}/*/*"))) == 4


def test_campi_delle_dolomiti_nel_riquadro_del_cerchio() -> None:
    latitudini = np.arange(50.0, 43.0, -0.25)
    longitudini = np.arange(8.0, 17.0, 0.25)
    forma = (20, latitudini.size, longitudini.size)
    generatore = np.random.default_rng(0)

    def campo() -> np.ndarray:
        return generatore.random(forma).astype(np.float32)

    soglia = campo()
    soglia[:3] = np.nan
    previsione = Forecast(
        init_time=EMISSIONE,
        valid_times=tuple(_ogni_6_ore(EMISSIONE + timedelta(hours=6), 20)),
        latitudes=latitudini,
        longitudes=longitudini,
        t2m_mean=campo(), t2m_std=campo(), precip_probability=campo(),
        precip_amount=campo(), snow_probability=campo(), tcc_percent=campo(),
        u10=campo(), v10=None,
        snow_threshold_probability={1.0: soglia},
    )

    campi = operativa.campi_delle_dolomiti(previsione, 46.5, 12.5, 1.5)

    cerchio = cerchio_di_focus(latitudini, longitudini, center_lat=46.5, center_lon=12.5)
    prima_riga, ultima_riga, prima_colonna, ultima_colonna = campi["riquadro"].tolist()
    assert int(campi["cerchio"].sum()) == int(cerchio.sum())
    assert not cerchio[:prima_riga].any() and not cerchio[ultima_riga:].any()
    assert not cerchio[:, :prima_colonna].any() and not cerchio[:, ultima_colonna:].any()
    assert campi["latitudini"][0] == latitudini[prima_riga]
    assert campi["longitudini"][-1] == longitudini[ultima_colonna - 1]
    riquadro = (slice(None), slice(prima_riga, ultima_riga), slice(prima_colonna, ultima_colonna))
    np.testing.assert_array_equal(campi["t2m"], previsione.t2m_mean[riquadro])
    np.testing.assert_array_equal(campi["p_neve24_ge_1mm"], soglia[riquadro])
    assert "v10" not in campi and "u10" in campi
    assert campi["istanti_utc"][0] == "2026-12-01T06:00Z" and campi["istanti_utc"].size == 20


def test_provenienza_di_una_previsione_in_ritardo() -> None:
    puntuale = operativa.campi_emissione(EMISSIONE, datetime(2026, 12, 1, 8, 30, tzinfo=UTC))
    assert puntuale == {
        "emissione_utc": "2026-12-01T00:00Z",
        "calcolata_utc": "2026-12-01T08:30:00+00:00",
        "in_ritardo": False,
    }
    tardiva = operativa.campi_emissione(EMISSIONE, datetime(2026, 12, 4, 10, tzinfo=UTC))
    assert tardiva == {
        "emissione_utc": "2026-12-01T00:00Z",
        "calcolata_utc": "2026-12-04T10:00:00+00:00",
        "in_ritardo": True,
    }
    giusta_in_tempo = operativa.campi_emissione(EMISSIONE, datetime(2026, 12, 2, tzinfo=UTC))
    assert giusta_in_tempo["in_ritardo"] is False


def test_in_ritardo_nessun_avviso_di_ripiego_sulla_finestra_chiesta() -> None:
    disponibili = dict.fromkeys(_ogni_6_ore(EMISSIONE - timedelta(days=6), 40), Path("x"))
    istanti = operativa.finestra_emissione(disponibili, 21, EMISSIONE)
    # Con tutte le analisi di oggi la finestra chiesta sembrerebbe un ripiego.
    assert operativa.avvisi_ingressi(istanti, disponibili, 19)
    # main passa la finestra stessa come analisi disponibili all'emissione.
    assert operativa.avvisi_ingressi(istanti, istanti, 19) == []
