"""Controllo degli archivi: buchi oltre la latenza, comandi di recupero, piano di P."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from scripts import controlla_archivi as controllo

RADICE = Path(__file__).resolve().parents[1]


def _crea_step(archivio: Path, corsa: datetime, passi: Iterable[int]) -> None:
    cartella = archivio / f"{corsa:%Y%m%d}" / f"{corsa:%H}z"
    cartella.mkdir(parents=True, exist_ok=True)
    for passo in passi:
        radice = f"{corsa:%Y%m%d%H}0000-{passo}h-oper-fc"
        (cartella / f"{radice}.selected.grib2").write_bytes(b"")
        (cartella / f"{radice}.index").write_bytes(b"")


def test_istanti_attesi_alle_ore_indicate() -> None:
    inizio, fine = datetime(2026, 11, 20, 3), datetime(2026, 11, 21, 12)
    assert controllo.istanti_attesi(inizio, fine, (0, 12)) == [
        datetime(2026, 11, 20, 12),
        datetime(2026, 11, 21),
        datetime(2026, 11, 21, 12),
    ]


def test_buchi_oltre_la_latenza_per_fonte(monkeypatch, tmp_path: Path) -> None:
    inizio, adesso = datetime(2026, 11, 20), datetime(2026, 11, 23, 9)
    analisi = dict.fromkeys(controllo.istanti_attesi(inizio, adesso, controllo.ORE_ANALISI), "x")
    del analisi[datetime(2026, 11, 21, 6)]
    # Pubblicata da meno della latenza normale: non e' ancora un buco.
    del analisi[datetime(2026, 11, 23)]
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: analisi)
    asse = controllo.istanti_attesi(
        datetime(2026, 11, 1), datetime(2026, 11, 23, 18), controllo.ORE_ANALISI
    )
    vuoto = datetime(2026, 11, 20, 12)
    con_dati = {istante for istante in asse if istante <= datetime(2026, 11, 22)} - {vuoto}
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (asse, con_dati, {vuoto}))
    parziale = datetime(2026, 11, 21, 12)
    for corsa in controllo.istanti_attesi(inizio, datetime(2026, 11, 22), controllo.ORE_STEP):
        passi = controllo.PASSI_STEP[:-1] if corsa == parziale else controllo.PASSI_STEP
        _crea_step(tmp_path, corsa, passi)
    # Nella cartella della corsa mancante solo un file di un'altra corsa e uno temporaneo.
    altra = tmp_path / "20261122" / "12z"
    altra.mkdir(parents=True)
    (altra / "20261122000000-6h-oper-fc.selected.grib2").write_bytes(b"")
    (altra / "20261122120000-6h-oper-fc.selected.grib2.abc.part").write_bytes(b"")

    buchi = controllo.cerca_buchi(inizio, adesso, tmp_path)
    assert buchi.analisi == [datetime(2026, 11, 21, 6)]
    assert buchi.imerg == [vuoto, datetime(2026, 11, 22, 6)]
    assert buchi.imerg_vuoti == [vuoto]
    assert buchi.step == {
        parziale: [168],
        datetime(2026, 11, 22, 12): list(controllo.PASSI_STEP),
    }
    assert buchi.asse_imerg == (asse[0], asse[-1])
    assert not buchi.vuoto


def test_slot_imerg_con_dati_e_vuoti() -> None:
    manifest = {
        "2026-11-20T00:00:00": {"celle_nan": 0, "granuli": []},
        "2026-11-20T06:00:00": {"celle_nan": 120, "granuli": []},
        "2026-11-20T12:00:00": {"celle_nan": 400, "granuli": []},
    }
    con_dati, vuoti = controllo.slot_imerg(manifest, 400)
    assert con_dati == {datetime(2026, 11, 20), datetime(2026, 11, 20, 6)}
    assert vuoti == {datetime(2026, 11, 20, 12)}


def test_corse_incomplete() -> None:
    completa, parziale, assente = (
        datetime(2026, 11, 20),
        datetime(2026, 11, 20, 12),
        datetime(2026, 11, 21),
    )
    archiviati = {
        completa: set(controllo.PASSI_STEP),
        parziale: set(controllo.PASSI_STEP) - {6, 90},
        assente: set(),
    }
    assert controllo.corse_incomplete(archiviati) == {
        parziale: [6, 90],
        assente: list(controllo.PASSI_STEP),
    }


def test_comandi_di_recupero() -> None:
    buchi = controllo.Buchi(
        analisi=[
            datetime(2026, 11, 20, 6),
            datetime(2026, 11, 21, 6),
            datetime(2026, 11, 23, 12),
            datetime(2026, 11, 23, 18),
        ],
        imerg=[datetime(2026, 11, 22, 6)],
        imerg_vuoti=[],
        step={
            datetime(2026, 11, 21, 12): [168],
            datetime(2026, 11, 22): [6, 12],
            datetime(2026, 11, 22, 12): [6, 12],
        },
        asse_imerg=(datetime(2002, 1, 1), datetime(2026, 11, 24, 18)),
    )
    archivio = str(Path("scripts") / "archivio_operativo.py")
    step = [archivio, "--root", str(controllo.ARCHIVIO_STEP), "--fields", *controllo.CAMPI_STEP]
    aws = ["--source", "aws"]
    assert controllo.comandi_recupero(buchi, date(2026, 11, 23)) == [
        [archivio, "--date", "2026-11-20", "--fino", "2026-11-21", "--hours", "6", *aws],
        [archivio, "--date", "2026-11-23", "--hours", "12", "18", *aws],
        [*step, "--date", "2026-11-21", "--hours", "12", "--steps", "168", *aws],
        [*step, "--date", "2026-11-22", "--hours", "0", "12", "--steps", "6", "12", *aws],
        # Stesso --from dello store e --to non prima della sua fine.
        [
            str(Path("scripts") / "scarica_imerg.py"),
            "--config",
            str(controllo.CONFIG_IMERG),
            "--from",
            "2002-01-01",
            "--to",
            "2026-11-24",
            "--min-free-gb",
            "3",
        ],
    ]
    # Slot gia' nel manifest ma vuoti: scarica_imerg.py li salterebbe, nessun comando IMERG.
    buchi.imerg_vuoti = list(buchi.imerg)
    comandi = controllo.comandi_recupero(buchi, date(2026, 11, 23))
    assert all("scarica_imerg" not in comando[0] for comando in comandi)


def _completa(base: Path) -> None:
    """Previsione completa senza altri file elencati: tabella e JSON del modello del nome."""
    base.with_suffix(".csv").write_text("", encoding="utf-8")
    provenienza = {"modello": base.name.split("_", 1)[1]}
    base.with_suffix(".json").write_text(json.dumps(provenienza), encoding="utf-8")


def test_previsioni_salvate_del_modello(tmp_path: Path) -> None:
    for nome in ("2026112800_m", "2026113006_m", "2026113000_m_bis", "2026113000_altro"):
        _completa(tmp_path / nome)
    _completa(tmp_path / "2026139900_m")
    # Incomplete: JSON vuoto, sola tabella.
    for nome in ("2026112900_m.json", "2026113000_m.csv", "note.txt"):
        (tmp_path / nome).write_text("", encoding="utf-8")
    assert controllo.previsioni_salvate(tmp_path, "m") == {
        datetime(2026, 11, 28),
        datetime(2026, 11, 30, 6),
    }
    assert controllo.previsioni_salvate(tmp_path / "assente", "m") == set()


def test_previsione_completa_col_json_e_i_file_che_elenca(tmp_path: Path) -> None:
    base = tmp_path / "2026120300_m"
    # Il caso della revisione: la sola tabella non e' una previsione salvata.
    base.with_suffix(".csv").write_text("utc,t2m\n", encoding="utf-8")
    assert not controllo.previsione_completa(base)
    dolomiti = tmp_path / "2026120300_m_dolomiti.npz"
    testo = json.dumps({"modello": "m", "campi_dolomiti": {"file": dolomiti.name}})
    base.with_suffix(".json").write_text(testo[:-3], encoding="utf-8")
    assert not controllo.previsione_completa(base)
    base.with_suffix(".json").write_text(testo, encoding="utf-8")
    assert not controllo.previsione_completa(base)
    dolomiti.write_bytes(b"")
    assert controllo.previsione_completa(base)
    assert controllo.previsioni_salvate(tmp_path, "m") == {datetime(2026, 12, 3)}
    base.with_suffix(".csv").unlink()
    assert not controllo.previsione_completa(base)
    # Fino al 23/11 il JSON non elencava altri file: bastano tabella e JSON del modello.
    vecchia = tmp_path / "2026112000_m"
    _completa(vecchia)
    assert controllo.previsione_completa(vecchia)
    for sbagliato in (
        '{"modello": "altro"}',
        "[]",
        '"m"',
        '{"modello": "m", "campi_dolomiti": {"file": "../2026112000_m.csv"}}',
    ):
        vecchia.with_suffix(".json").write_text(sbagliato, encoding="utf-8")
        assert not controllo.previsione_completa(vecchia)


def test_previsione_completa_dell_emissione_del_nome(tmp_path: Path) -> None:
    base = tmp_path / "2026120300_m"
    base.with_suffix(".csv").write_text("", encoding="utf-8")

    def completa(provenienza: dict) -> bool:
        base.with_suffix(".json").write_text(json.dumps(provenienza), encoding="utf-8")
        return controllo.previsione_completa(base)

    assert completa({"modello": "m", "emissione_utc": "2026-12-03T00:00Z"})
    # Il JSON di un'altra emissione col nome di questa: non e' la sua previsione.
    assert not completa({"modello": "m", "emissione_utc": "2026-12-02T00:00Z"})
    assert not completa({"modello": "m", "emissione_utc": "2026-12-03"})
    # Le prime previsioni non avevano `emissione_utc`: vale l'ultima analisi d'ingresso.
    istanti = ["2026-12-02T18:00Z", "2026-12-03T00:00Z"]
    assert completa({"modello": "m", "ingressi": {"istanti_utc": istanti}})
    assert not completa({"modello": "m", "ingressi": {"istanti_utc": istanti[:1]}})
    assert not completa({"modello": "m", "ingressi": {"istanti_utc": []}})


def _nega(monkeypatch, bloccato: Path, metodo: str, volte: int) -> list[Path]:
    """`Path.<metodo>` di `bloccato` negato per le prime `volte` chiamate, come per un file tenuto
    aperto da OneDrive o dall'antivirus; restituisce le chiamate."""
    originale = getattr(Path, metodo)
    chiamate: list[Path] = []

    def negato(percorso: Path, *argomenti, **opzioni):
        if percorso == bloccato:
            chiamate.append(percorso)
            if len(chiamate) <= volte:
                raise PermissionError(13, "Accesso negato", str(percorso))
        return originale(percorso, *argomenti, **opzioni)

    monkeypatch.setattr(Path, metodo, negato)
    monkeypatch.setattr(controllo, "PAUSA_LETTURA_S", 0.0)
    return chiamate


def test_un_file_bloccato_si_ritenta_e_poi_ferma_senza_dirla_incompleta(
    monkeypatch, tmp_path: Path
) -> None:
    base = tmp_path / "2026120300_m"
    _completa(base)
    # Negato due volte: la terza lettura riesce e la previsione resta salvata.
    chiamate = _nega(monkeypatch, base.with_suffix(".json"), "read_text", 2)
    assert controllo.previsione_completa(base)
    assert len(chiamate) == 3
    monkeypatch.undo()
    # Negato sempre: errore esplicito, non "incompleta" (quarantena e ricalcolo).
    chiamate = _nega(monkeypatch, base.with_suffix(".json"), "read_text", 99)
    with pytest.raises(controllo.PrevisioneIlleggibile, match=r"2026120300_m\.json"):
        controllo.previsione_completa(base)
    assert len(chiamate) == controllo.TENTATIVI_LETTURA
    with pytest.raises(controllo.PrevisioneIlleggibile):
        controllo.previsioni_salvate(tmp_path, "m")
    # Per il piano: annotata col motivo, ne' salvata ne' incompleta.
    illeggibili: dict[datetime, str] = {}
    assert controllo.previsioni_salvate(tmp_path, "m", illeggibili) == set()
    assert list(illeggibili) == [datetime(2026, 12, 3)]
    assert "2026120300_m.json" in illeggibili[datetime(2026, 12, 3)]
    monkeypatch.undo()
    _nega(monkeypatch, base.with_suffix(".csv"), "is_file", 99)
    with pytest.raises(controllo.PrevisioneIlleggibile, match=r"2026120300_m\.csv"):
        controllo.previsione_completa(base)
    monkeypatch.undo()
    # Un JSON che manca non si ritenta: la previsione non c'e'.
    chiamate = _nega(monkeypatch, tmp_path / "2026120400_m.json", "read_text", 0)
    assert not controllo.previsione_completa(tmp_path / "2026120400_m")
    assert len(chiamate) == 1


def _inizio_di_p(monkeypatch, giorno: date) -> None:
    """Inizio di P fisso nelle prove del piano: quello vero dipende dal manifesto."""
    monkeypatch.setattr(controllo, "inizio_di_p", lambda: (giorno, "prova"))


def test_il_piano_salta_solo_la_previsione_illeggibile(monkeypatch, tmp_path: Path, capsys) -> None:
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    _completa(tmp_path / "2026113000_h_6h_prova_base40")
    illeggibile = tmp_path / "2026120100_h_6h_prova_base40"
    _completa(illeggibile)
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", tmp_path)
    _inizio_di_p(monkeypatch, date(2026, 11, 1))
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 20), datetime(2026, 12, 3), controllo.ORE_ANALISI
        )
    )
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: dict.fromkeys(analisi))
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(analisi), analisi, set()))
    # Il JSON del 01/12 c'e' ma non si legge mai (OneDrive, antivirus).
    _nega(monkeypatch, illeggibile.with_suffix(".json"), "read_text", 99)
    piano = controllo.stampa_piano

    def piano_al_03_12(configurazioni, prima, ora, adesso) -> None:
        piano(configurazioni, prima, ora, datetime(2026, 12, 3, 9))

    # Dalla riga di comando, come giornata_p.ps1: nessun errore (prima "piano non calcolato").
    monkeypatch.setattr(controllo, "stampa_piano", piano_al_03_12)
    monkeypatch.setattr(sys, "argv", ["controlla_archivi.py", "--piano", str(config)])
    controllo.main()
    uscita = capsys.readouterr().out
    # Nel piano solo le altre; quella illeggibile saltata con un avviso, i suoi file restano.
    assert [riga for riga in uscita.splitlines() if riga.startswith("DA_CALCOLARE")] == [
        "DA_CALCOLARE 0 2026-12-02T00",
        "DA_CALCOLARE 0 2026-12-03T00",
    ]
    assert "2026-12-01T00 saltata: " in uscita
    assert "2026120100_h_6h_prova_base40.json c'e' ma non si legge" in uscita
    assert "-Da 2026-12-01" in uscita
    assert illeggibile.with_suffix(".json").is_file() and illeggibile.with_suffix(".csv").is_file()


def test_emissioni_candidate() -> None:
    oggi = date(2026, 12, 3)
    salvate = {datetime(2026, 11, 29), datetime(2026, 11, 30, 6)}
    giorni = [datetime(2026, 11, 30) + timedelta(days=giorno) for giorno in range(4)]
    # Dal giorno dopo l'ultima delle 00 UTC: quella delle 06 non conta.
    assert controllo.emissioni_candidate(salvate, oggi, 0) == giorni
    # Al piu' 14 giorni indietro.
    vecchie = controllo.emissioni_candidate({datetime(2026, 10, 1)}, oggi, 0)
    assert (vecchie[0], vecchie[-1], len(vecchie)) == (datetime(2026, 11, 19), giorni[-1], 15)
    # Nessuna previsione salvata: solo oggi.
    assert controllo.emissioni_candidate(set(), oggi, 0) == [giorni[-1]]
    # Primo giorno esplicito: salta quelle gia' salvate.
    esplicite = controllo.emissioni_candidate(salvate, oggi, 0, date(2026, 11, 28))
    assert esplicite == [datetime(2026, 11, 28), *giorni]
    assert controllo.emissioni_candidate({giorni[-1]}, oggi, 0) == []


def test_un_emissione_fallita_prima_di_una_salvata_resta_candidata() -> None:
    # Il caso della revisione: 06/12 fallita e 07/12 salvata; l'08/12 il 06/12 si ritenta.
    salvate = {datetime(2026, 12, 5), datetime(2026, 12, 7)}
    assert controllo.emissioni_candidate(salvate, date(2026, 12, 8), 0) == [
        datetime(2026, 12, 6),
        datetime(2026, 12, 8),
    ]
    # Mai prima della prima previsione salvata del modello, l'inizio di P per lui.
    assert controllo.emissioni_candidate({datetime(2026, 12, 7)}, date(2026, 12, 8), 0) == [
        datetime(2026, 12, 8)
    ]


def test_inizio_di_p_dalla_prima_emissione_dopo_il_congelamento(tmp_path: Path) -> None:
    manifesto = tmp_path / "congelamento_p.json"
    for congelato, atteso in (
        ("2026-12-20T21:52:44+00:00", date(2026, 12, 21)),
        ("2026-12-21T00:00:00+00:00", date(2026, 12, 21)),
        # In UTC e' il 20/12 alle 23:30.
        ("2026-12-21T00:30:00+01:00", date(2026, 12, 21)),
    ):
        manifesto.write_text(json.dumps({"congelato_utc": congelato}), encoding="utf-8")
        giorno, origine = controllo.inizio_di_p(manifesto)
        assert giorno == atteso, congelato
        assert "congelamento" in origine and manifesto.name in origine
    # Senza manifesto la data di riserva di D43; un manifesto senza data ferma la verifica.
    giorno, origine = controllo.inizio_di_p(tmp_path / "assente.json")
    assert giorno == controllo.INIZIO_P_DI_RISERVA == date(2026, 12, 21)
    assert "riserva" in origine
    manifesto.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="congelato_utc"):
        controllo.inizio_di_p(manifesto)


def test_il_recupero_automatico_parte_dall_inizio_di_p() -> None:
    # Prove a secco salvate il 20-26/11 e il 02-05/12, mancanti il 27/11-01/12: il 06/12, senza
    # limite, il piano rifarebbe 5 previsioni vecchie; con P dal 03/12 solo quella di oggi.
    oggi = date(2026, 12, 6)
    salvate = {datetime(2026, 11, 20) + timedelta(days=giorno) for giorno in range(7)}
    salvate |= {datetime(2026, 12, 2) + timedelta(days=giorno) for giorno in range(4)}
    vecchie = [datetime(2026, 11, 27) + timedelta(days=giorno) for giorno in range(5)]
    assert controllo.emissioni_candidate(salvate, oggi, 0) == [*vecchie, datetime(2026, 12, 6)]
    assert controllo.emissioni_candidate(salvate, oggi, 0, inizio_p=date(2026, 12, 3)) == [
        datetime(2026, 12, 6)
    ]
    # Un inizio di P piu' vecchio non allarga la finestra (14 giorni, prima previsione salvata).
    assert controllo.primo_giorno_di_recupero(salvate, oggi, 0, date(2026, 10, 1)) == date(
        2026, 11, 22
    )
    # Inizio di P dopo oggi (manifesto assente: data di riserva): l'emissione di oggi resta.
    assert controllo.emissioni_candidate(salvate, oggi, 0, inizio_p=date(2026, 12, 21)) == [
        datetime(2026, 12, 6)
    ]
    # Un primo giorno esplicito (giornata_p.ps1 -Da) vale anche prima dell'inizio di P.
    assert controllo.emissioni_candidate(
        salvate, oggi, 0, date(2026, 11, 30), date(2026, 12, 3)
    ) == [datetime(2026, 11, 30), datetime(2026, 12, 1), datetime(2026, 12, 6)]


def test_il_piano_parte_dall_inizio_di_p(monkeypatch, tmp_path: Path, capsys) -> None:
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    previsioni = tmp_path / "previsioni"
    previsioni.mkdir()
    for giorno in range(20, 27):
        _completa(previsioni / f"202611{giorno}00_h_6h_prova_base40")
    for giorno in range(2, 6):
        _completa(previsioni / f"2026120{giorno}00_h_6h_prova_base40")
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", previsioni)
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 10), datetime(2026, 12, 6), controllo.ORE_ANALISI
        )
    )
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: dict.fromkeys(analisi))
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(analisi), analisi, set()))
    manifesto = tmp_path / "congelamento_p.json"
    congelamento = {"congelato_utc": "2026-12-02T21:52:44+00:00"}
    manifesto.write_text(json.dumps(congelamento), encoding="utf-8")
    inizio_di_p = controllo.inizio_di_p
    monkeypatch.setattr(controllo, "inizio_di_p", lambda: inizio_di_p(manifesto))

    def piano() -> list[str]:
        controllo.stampa_piano([config], None, 0, datetime(2026, 12, 6, 9, 30))
        righe = capsys.readouterr().out.splitlines()
        return [riga for riga in righe if riga.startswith(("inizio di P", "DA_CALCOLARE"))]

    # Congelato il 02/12 sera: P dal 03/12, le prove a secco del 27/11-01/12 non si rifanno.
    assert piano() == [
        "inizio di P 2026-12-03 (prima emissione delle 00 UTC dopo il congelamento del "
        "2026-12-02 21:52 UTC, congelamento_p.json): il recupero automatico non va prima",
        "DA_CALCOLARE 0 2026-12-06T00",
    ]
    # Senza manifesto (data di riserva, dopo oggi) l'emissione di oggi si calcola comunque.
    manifesto.unlink()
    assert piano()[1:] == ["DA_CALCOLARE 0 2026-12-06T00"]
    # Con P da prima, come senza il limite, il 06/12 rifarebbe le prove a secco mancanti.
    _inizio_di_p(monkeypatch, date(2026, 11, 1))
    assert piano()[1:] == [
        *(f"DA_CALCOLARE 0 2026-11-{giorno}T00" for giorno in range(27, 31)),
        "DA_CALCOLARE 0 2026-12-01T00",
        "DA_CALCOLARE 0 2026-12-06T00",
    ]


def test_recupero_imerg_con_la_soglia_del_supervisore() -> None:
    # Con 30 GB scarica_imerg.py non partiva mai su questo PC (13,6 GB liberi il 02/12).
    supervisore = (RADICE / "scripts" / "supervisore.ps1").read_text(encoding="utf-8")
    soglie = re.findall(r"scarica_imerg\.py [^\"]*--to \{oggi\} --min-free-gb (\d+)", supervisore)
    assert soglie == [str(controllo.LIBERO_MINIMO_IMERG_GB)]
    assert controllo.comando_imerg(None, date(2026, 12, 5))[-2:] == ["--min-free-gb", soglie[0]]


def test_ingressi_mancanti_della_finestra() -> None:
    emissione = datetime(2026, 12, 1)
    finestra = [emissione - timedelta(hours=6 * passo) for passo in range(21)][::-1]
    # Mancano gli ultimi 3 slot IMERG: 2 mascherati, uno visibile alla rete.
    assert controllo.ingressi_mancanti(emissione, 21, set(finestra), set(finestra[:-3]), 2) == (
        [],
        [finestra[-3]],
    )
    assert controllo.ingressi_mancanti(emissione, 21, set(finestra[1:]), None, 2) == (
        [finestra[0]],
        [],
    )


def test_piano_per_giornata_p(monkeypatch, tmp_path: Path, capsys) -> None:
    # Config reale (21 slot, IMERG, 2 mascherati): si legge solo lo YAML.
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    _completa(tmp_path / "2026113000_h_6h_prova_base40")
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", tmp_path)
    _inizio_di_p(monkeypatch, date(2026, 11, 1))
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 20), datetime(2026, 12, 3), controllo.ORE_ANALISI
        )
    )
    # Solo nella finestra del 01/12.
    analisi.discard(datetime(2026, 11, 26, 6))
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: dict.fromkeys(analisi))
    # Al 03/12 manca un solo slot IMERG visibile: tollerato.
    imerg = {istante for istante in analisi if istante <= datetime(2026, 12, 2, 6)}
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(imerg), imerg, set()))

    controllo.stampa_piano([config], None, 0, datetime(2026, 12, 3, 9))
    uscita = capsys.readouterr().out
    assert [riga for riga in uscita.splitlines() if riga.startswith("DA_CALCOLARE")] == [
        "DA_CALCOLARE 0 2026-12-02T00",
        "DA_CALCOLARE 0 2026-12-03T00",
    ]
    assert "2026-12-01T00 ingressi incompleti" in uscita
    assert "-Da 2026-12-01" in uscita


def test_il_piano_ritenta_un_emissione_fallita_prima_di_una_salvata(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    for nome in ("2026112800_h_6h_prova_base40", "2026113000_h_6h_prova_base40"):
        _completa(tmp_path / nome)
    # Il 29/11 la previsione si e' fermata a meta': c'e' solo la tabella.
    parziale = tmp_path / "2026112900_h_6h_prova_base40.csv"
    parziale.write_text("utc,t2m\n", encoding="utf-8")
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", tmp_path)
    _inizio_di_p(monkeypatch, date(2026, 11, 1))
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 20), datetime(2026, 12, 3), controllo.ORE_ANALISI
        )
    )
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: dict.fromkeys(analisi))
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(analisi), analisi, set()))

    controllo.stampa_piano([config], None, 0, datetime(2026, 12, 3, 9))
    uscita = capsys.readouterr().out
    # Dalla piu' vecchia; i file parziali li mette in quarantena il produttore, non il piano.
    assert [riga for riga in uscita.splitlines() if riga.startswith("DA_CALCOLARE")] == [
        "DA_CALCOLARE 0 2026-11-29T00",
        "DA_CALCOLARE 0 2026-12-01T00",
        "DA_CALCOLARE 0 2026-12-02T00",
        "DA_CALCOLARE 0 2026-12-03T00",
    ]
    assert parziale.is_file()
    # Senza un'analisi della sua finestra resta nel piano, con il giorno in cui ne esce.
    analisi.discard(datetime(2026, 11, 26, 6))
    controllo.stampa_piano([config], None, 0, datetime(2026, 12, 3, 9))
    uscita = capsys.readouterr().out
    assert "2026-11-29T00 ingressi incompleti" in uscita
    assert (
        "ATTENZIONE: 2026-11-29T00 non calcolata: il recupero automatico la ritenta fino al 13/12, "
        "poi calcolarla con -Da 2026-11-29 (giornata_p.ps1) quando gli ingressi sono archiviati"
    ) in uscita


def test_il_piano_segna_le_emissioni_con_ingressi_incompleti(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    # Il caso del 03/12: alle 09:30 l'analisi delle 00 UTC di oggi non e' ancora archiviata e la
    # giornata finiva con 0 senza la previsione del giorno.
    config = RADICE / "configs" / "h_6h_prova_base40.yaml"
    _completa(tmp_path / "2026113000_h_6h_prova_base40")
    monkeypatch.setattr(controllo, "CARTELLA_PREVISIONI", tmp_path)
    _inizio_di_p(monkeypatch, date(2026, 11, 1))
    analisi = set(
        controllo.istanti_attesi(
            datetime(2026, 11, 20), datetime(2026, 12, 3), controllo.ORE_ANALISI
        )
    )
    # Manca un'analisi della finestra del 01/12 e quella di oggi alle 00 UTC.
    analisi -= {datetime(2026, 11, 26, 6), datetime(2026, 12, 3)}
    monkeypatch.setattr(controllo, "analisi_disponibili", lambda archivi: dict.fromkeys(analisi))
    monkeypatch.setattr(controllo, "leggi_imerg", lambda store: (sorted(analisi), analisi, set()))

    def righe_per_la_giornata(ora: int) -> list[str]:
        controllo.stampa_piano([config], None, ora, datetime(2026, 12, 3, 9, 30))
        righe = capsys.readouterr().out.splitlines()
        return [riga for riga in righe if riga.startswith(("DA_CALCOLARE", "INCOMPLETA"))]

    # " oggi" solo per l'emissione di oggi gia' passata: giornata_p.ps1 esce con 1 se e' della
    # prima config.
    assert righe_per_la_giornata(0) == [
        "DA_CALCOLARE 0 2026-12-02T00",
        "INCOMPLETA 0 2026-12-01T00",
        "INCOMPLETA 0 2026-12-03T00 oggi",
    ]
    # Alle 09:30 l'emissione delle 12 UTC di oggi non e' ancora passata: incompleta, non " oggi".
    assert righe_per_la_giornata(12) == ["INCOMPLETA 0 2026-12-03T12"]
