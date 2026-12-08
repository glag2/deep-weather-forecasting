"""Verifica del congelamento di P: impronte uguali, cambiate, sparite e nuove; scrittura unica."""

from __future__ import annotations

import ast
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dwf.config import Config
from dwf.valutazione_quota import INDICE, QUANTITA, metriche_da_somme
from scripts import congela_p as congela

RADICE = Path(__file__).resolve().parents[1]
IMPRONTE = {
    "codice/src/dwf/punto.py": "1" * 64,
    "h_6h_5g_finale/weights.npz": "2" * 64,
    "ambiente/torch": "2.13.0",
}


def _manifesto(cartella: Path, impronte: dict[str, str]) -> Path:
    percorso = cartella / "congelamento_p.json"
    contenuto = {"commit": "a" * 40, "fold": congela.FOLD, "impronte": impronte}
    percorso.write_text(json.dumps(contenuto), encoding="utf-8")
    return percorso


def _esegui(monkeypatch, manifesto: Path, attuali: dict[str, str], *argomenti: str) -> int:
    monkeypatch.setattr(congela, "impronte", lambda: dict(attuali))
    monkeypatch.setattr(sys, "argv", ["congela_p.py", "--manifesto", str(manifesto), *argomenti])
    return congela.main()


def test_impronte_invariate_escono_con_zero(monkeypatch, tmp_path: Path, capsys) -> None:
    assert _esegui(monkeypatch, _manifesto(tmp_path, IMPRONTE), IMPRONTE) == 0
    assert "impronte del congelamento: 3 invariate" in capsys.readouterr().out


def test_impronte_cambiate_o_sparite_escono_con_uno(monkeypatch, tmp_path: Path, capsys) -> None:
    attuali = {**IMPRONTE, "h_6h_5g_finale/weights.npz": "3" * 64}
    del attuali["ambiente/torch"]
    assert _esegui(monkeypatch, _manifesto(tmp_path, IMPRONTE), attuali) == 1
    uscita = capsys.readouterr().out
    assert "CAMBIATA h_6h_5g_finale/weights.npz" in uscita
    assert "CAMBIATA ambiente/torch: registrata 2.13.0, ora assente" in uscita
    assert "impronte del congelamento: 2 cambiate su 3" in uscita


def test_un_file_di_codice_nuovo_si_elenca_soltanto(monkeypatch, tmp_path: Path, capsys) -> None:
    attuali = {**IMPRONTE, "codice/src/dwf/nuovo.py": "4" * 64}
    assert _esegui(monkeypatch, _manifesto(tmp_path, IMPRONTE), attuali) == 0
    assert "nuova, non registrata: codice/src/dwf/nuovo.py" in capsys.readouterr().out


def test_senza_manifesto_la_verifica_si_ferma(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="manca"):
        _esegui(monkeypatch, tmp_path / "assente.json", IMPRONTE)


def test_il_manifesto_si_scrive_ad_albero_pulito_una_volta(monkeypatch, tmp_path: Path) -> None:
    risposte = {("status", "--porcelain"): " M src/dwf/punto.py", ("rev-parse", "HEAD"): "f" * 40}
    monkeypatch.setattr(congela, "git", lambda *argomenti: risposte[argomenti])
    manifesto = tmp_path / "nuovo.json"
    with pytest.raises(SystemExit, match="modifiche"):
        _esegui(monkeypatch, manifesto, IMPRONTE, "--scrivi")
    assert not manifesto.exists()

    risposte[("status", "--porcelain")] = ""
    assert _esegui(monkeypatch, manifesto, IMPRONTE, "--scrivi") == 0
    scritto = json.loads(manifesto.read_text(encoding="utf-8"))
    assert scritto["impronte"] == IMPRONTE
    assert (scritto["commit"], scritto["fold"]) == ("f" * 40, congela.FOLD)
    with pytest.raises(SystemExit, match="una volta"):
        _esegui(monkeypatch, manifesto, IMPRONTE, "--scrivi")


def test_il_manifesto_registrato_copre_modelli_script_e_punto() -> None:
    manifesto = RADICE / "configs" / "congelamento_p.json"
    registrato = json.loads(manifesto.read_text(encoding="utf-8"))
    impronte = registrato["impronte"]
    assert registrato["fold"] == congela.FOLD
    voci = (*congela.FILE_DEL_MODELLO, "config", "impronta_configurazione", "correzione_ifs")
    voci += tuple(f"{nome}:limiti" for nome in congela.SOMME_DEI_LIMITI)
    for modello in ("h_6h_5g_finale", "h_6h_5g_base40"):
        for nome in voci:
            valore = impronte.get(f"{modello}/{nome}", congela.ASSENTE)
            assert valore not in (congela.ASSENTE, "nessuna")
    for script in congela.SCRIPT_DI_P:
        assert impronte.get(f"codice/{script}", congela.ASSENTE) != congela.ASSENTE
    assert any(chiave.startswith("dati/datasets/dem/") for chiave in impronte)


def test_la_correzione_registrata_e_quella_che_la_previsione_legge(tmp_path: Path) -> None:
    # Lo scarto medio `_quota` per la finale; la correzione mensile accanto per D46.
    finale = Config.load(RADICE / "configs" / "h_6h_5g_finale.yaml", project_root=tmp_path)
    attesa = finale.data_root / "correzione_ifs_era5_quota.npz"
    assert congela.correzione_letta(finale) == attesa
    grezzi = Config.load(RADICE / "configs" / "h_6h_5g_grezzi.yaml", project_root=tmp_path)
    assert congela.correzione_letta(grezzi) == grezzi.correzione_ifs_mensile_path


def _da_previsione_operativa(*nomi: str, **globali: object) -> dict[str, object]:
    """Costanti e funzioni di previsione_operativa.py eseguite dal sorgente (importarlo carica
    torch); `globali` sono i nomi che usano."""
    sorgente = (RADICE / "scripts" / "previsione_operativa.py").read_text(encoding="utf-8")
    scelti = []
    for nodo in ast.parse(sorgente).body:
        bersagli = {getattr(bersaglio, "id", None) for bersaglio in getattr(nodo, "targets", [])}
        if getattr(nodo, "name", None) in nomi or bersagli & set(nomi):
            scelti.append(nodo)
    spazio = dict(globali)
    exec(compile(ast.Module(scelti, []), "previsione_operativa.py", "exec"), spazio)
    return spazio


def _somme_di_validazione(percorso: Path, errori_dolomiti: float, impronta: str) -> None:
    """Somme come le salva valuta_per_quota.py, (finestra, scadenza, gruppo, quantita'): 10
    errori assoluti di t2m sulle Dolomiti che fanno `errori_dolomiti`; `impronta` e' la chiave."""
    somme = np.zeros((2, 3, 2, len(QUANTITA)))
    somme[0, 1, 1, [INDICE["t2m_abs"], INDICE["t2m_n"]]] = errori_dolomiti, 10.0
    somme[1, 2, 0, [INDICE["t2m_abs"], INDICE["t2m_n"]]] = 99.0, 3.0
    gruppi = np.array(["dominio/tutte", "dolomiti/tutte"])
    np.savez_compressed(percorso, somme=somme, gruppi=gruppi, impronta=np.array(impronta))


def test_le_impronte_dei_limiti_sono_il_mae_che_p_stampa(tmp_path: Path) -> None:
    # previsione_operativa.py scrive `limiti` dal MAE delle somme accanto ai pesi, che
    # valuta_per_quota.py riscrive a ogni chiave nuova: conta il MAE stampato, non i byte.
    p = _da_previsione_operativa(
        "VALUTAZIONI_DI_VALIDAZIONE",
        "GRUPPO_DOLOMITI",
        "mae_dolomiti_in_validazione",
        "testo_dei_limiti",
        np=np,
        zipfile=zipfile,
        metriche_da_somme=metriche_da_somme,
    )
    assert set(p["VALUTAZIONI_DI_VALIDAZIONE"].values()) == set(congela.SOMME_DEI_LIMITI)
    assert p["GRUPPO_DOLOMITI"] == congela.GRUPPO_DEI_LIMITI
    era5, ifs = (tmp_path / nome for nome in congela.SOMME_DEI_LIMITI)
    _somme_di_validazione(era5, 15.86, "chiave del 19/11")
    _somme_di_validazione(ifs, 17.94, "chiave del 19/11")
    assert (congela.mae_dei_limiti(era5), congela.mae_dei_limiti(ifs)) == ("1.59", "1.79")
    testo = p["testo_dei_limiti"](p["mae_dolomiti_in_validazione"](tmp_path))
    assert "resta 1,79 C contro 1,59 C con ingressi ERA5" in testo
    # Riscritte con un'altra chiave e le stesse somme nessun allarme; un MAE diverso si vede.
    _somme_di_validazione(ifs, 17.94, "chiave nuova")
    assert congela.mae_dei_limiti(ifs) == "1.79"
    _somme_di_validazione(ifs, 18.06, "chiave nuova")
    assert congela.mae_dei_limiti(ifs) == "1.81"


def _script_riferiti(percorso: Path) -> set[str]:
    """Script di scripts/ che `percorso` importa o lancia (nome del file intero in una stringa)."""
    testo = percorso.read_text(encoding="utf-8-sig")
    nomi: set[str] = set()
    if percorso.suffix == ".ps1":
        nomi.update(re.findall(r"scripts\\(\w+\.(?:py|ps1))", testo, flags=re.IGNORECASE))
    else:
        for nodo in ast.walk(ast.parse(testo)):
            if isinstance(nodo, ast.Import):
                nomi.update(f"{alias.name}.py" for alias in nodo.names)
            elif isinstance(nodo, ast.ImportFrom) and nodo.module and not nodo.level:
                nomi.add(f"{nodo.module.removeprefix('scripts.')}.py")
                if nodo.module == "scripts":
                    nomi.update(f"{alias.name}.py" for alias in nodo.names)
            elif isinstance(nodo, ast.Constant) and isinstance(nodo.value, str):
                trovato = re.fullmatch(r"(?:scripts[\\/])?(\w+\.(?:py|ps1))", nodo.value)
                if trovato:
                    nomi.add(trovato.group(1))
    return {f"scripts/{nome}" for nome in nomi if (RADICE / "scripts" / nome).is_file()}


def test_gli_script_di_p_comprendono_cio_che_importano_e_lanciano(tmp_path: Path) -> None:
    mancanti = sorted(
        f"{riferito} (da {script})"
        for script in congela.SCRIPT_DI_P
        for riferito in _script_riferiti(RADICE / script)
        if riferito not in congela.SCRIPT_DI_P
    )
    assert mancanti == []
    # Il controllo vede un import locale, uno da scripts., uno script lanciato e la giornata.
    prova = tmp_path / "prova.py"
    prova.write_text(
        "import archivio_operativo\nfrom scripts.controlla_archivi import piano\n"
        'comando = [str(Path("scripts") / "scarica_imerg.py")]\n',
        encoding="utf-8",
    )
    assert _script_riferiti(prova) == {
        "scripts/archivio_operativo.py",
        "scripts/controlla_archivi.py",
        "scripts/scarica_imerg.py",
    }
    giornata = tmp_path / "prova.ps1"
    giornata.write_text("$codice = Join-Path $radice 'scripts\\congela_p.py'\n", encoding="utf-8")
    assert _script_riferiti(giornata) == {"scripts/congela_p.py"}


# Chiamate con cui un modulo carica codice da un file invece che con `import`.
CARICATORI = frozenset(
    {"spec_from_file_location", "SourceFileLoader", "run_path", "import_module"}
)


def _script_caricati(percorso: Path) -> set[str]:
    """Script che un modulo carica da file: quelli che nomina, se chiama un caricatore.

    Non contano gli script lanciati in un altro processo (`dwf.runs.avvia` lancia
    train_model.py): sono dell'addestramento, non della giornata.
    """
    albero = ast.parse(percorso.read_text(encoding="utf-8-sig"))
    nomi = {
        nodo.attr if isinstance(nodo, ast.Attribute) else nodo.id
        for nodo in ast.walk(albero)
        if isinstance(nodo, ast.Attribute | ast.Name)
    }
    return _script_riferiti(percorso) if nomi & CARICATORI else set()


def test_gli_script_caricati_dai_moduli_di_src_dwf_sono_di_p(tmp_path: Path) -> None:
    caricati = {
        modulo.relative_to(RADICE).as_posix(): _script_caricati(modulo)
        for modulo in sorted((RADICE / "src" / "dwf").rglob("*.py"))
    }
    mancanti = sorted(
        f"{script} (da {modulo})"
        for modulo, script_del_modulo in caricati.items()
        for script in script_del_modulo
        if script not in congela.SCRIPT_DI_P
    )
    assert mancanti == []
    # Le nuvole di P si convertono con le funzioni dello script storico, caricato da file.
    assert caricati["src/dwf/data/nuvole_operative.py"] == {
        "scripts/costruisci_maschere_griglia.py"
    }
    carica = tmp_path / "carica.py"
    carica.write_text(
        "import importlib.util\n"
        'SCRIPT = RADICE / "scripts" / "archivio_operativo.py"\n'
        'specifica = importlib.util.spec_from_file_location("archivio", SCRIPT)\n',
        encoding="utf-8",
    )
    assert _script_caricati(carica) == {"scripts/archivio_operativo.py"}
    lancia = tmp_path / "lancia.py"
    lancia.write_text('comando = [str(RADICE / "scripts" / "train_model.py")]\n', encoding="utf-8")
    assert _script_caricati(lancia) == set()
