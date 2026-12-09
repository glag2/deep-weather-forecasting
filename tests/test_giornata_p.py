"""Giornata di P (`scripts/giornata_p.ps1`): attesa della memoria, precedenza
sull'addestramento D45, riga di fine e codice d'uscita.

Le funzioni dello script si caricano dal sorgente col parser di PowerShell; processi, memoria,
arresti e pause sono funzioni finte con lo stesso nome dei comandi: nessun processo vero si tocca.
La giornata intera gira su una copia dello script con Python, attese e download finti.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

GIORNATA = Path(__file__).resolve().parents[1] / "scripts" / "giornata_p.ps1"
POWERSHELL = shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="serve Windows PowerShell")

ARMATURA = r"""
$ErrorActionPreference = 'Stop'
# Se mancasse un finto, Stop-Process vero girerebbe solo in prova.
$PSDefaultParameterValues = @{ 'Stop-Process:WhatIf' = $true }
$token = $null
$errori = $null
$analizzatore = [System.Management.Automation.Language.Parser]
$albero = $analizzatore::ParseFile('@GIORNATA@', [ref]$token, [ref]$errori)
if ($errori.Count -gt 0) { throw "giornata_p.ps1 non si analizza: $($errori[0])" }
$funzioni = $albero.FindAll({
        param($nodo)
        $nodo -is [System.Management.Automation.Language.FunctionDefinitionAst]
    }, $false)
foreach ($funzione in $funzioni) { . ([scriptblock]::Create($funzione.Extent.Text)) }

$t0 = [datetime]'2026-12-06T09:00:00'
$script:processi = @(
@PROCESSI@
)
$script:fermati = New-Object System.Collections.Generic.List[int]
$script:pause = 0

function Get-CimInstance {
    param([Parameter(ValueFromRemainingArguments = $true)]$Resto)
    $script:processi | Where-Object { $script:fermati -notcontains $_.ProcessId }
}
function Stop-Process {
    [CmdletBinding()] param([int[]]$Id, [switch]$Force)
    foreach ($codice in $Id) { $script:fermati.Add($codice) }
}
function Wait-Process {
    [CmdletBinding()] param([int[]]$Id, [int]$Timeout)
    # Una ripresa che scrive il suo blocco mentre P aspetta la fine dei processi fermati.
    if ('@DOPO_ARRESTO@') { [System.IO.File]::WriteAllText($bloccoRifinitura, '@DOPO_ARRESTO@') }
}
function Start-Sleep { [CmdletBinding()] param([int]$Seconds) $script:pause++ }
function MemoriaImpegnata {
    $corsa = @($script:processi | Where-Object {
            $_.ProcessId -in 100, 101 -and $script:fermati -notcontains $_.ProcessId
        })
    if ($corsa.Count -gt 0) { return @CON_CORSA@ }
    return @SENZA_CORSA@
}
foreach ($nome in 'Get-CimInstance', 'Stop-Process', 'Wait-Process', 'Start-Sleep') {
    if ((Get-Command $nome).CommandType -ne 'Function') { throw "manca il finto di $nome" }
}

$SogliaMemoria = 85
$attesaMassima = New-TimeSpan -Seconds 0
$log = '@LOG@'
$bloccoRifinitura = '@BLOCCO@'
if ('@BLOCCO_PRIMA@') { [System.IO.File]::WriteAllText($bloccoRifinitura, '@BLOCCO_PRIMA@') }
$esito = AttendiMemoria 'la previsione 2026-12-06T00'
$bloccoDopo = '<assente>'
if (Test-Path -LiteralPath $bloccoRifinitura) {
    $bloccoDopo = [System.IO.File]::ReadAllText($bloccoRifinitura)
}
$righe = "esito=$esito", "fermati=$($script:fermati -join ',')", "pause=$($script:pause)"
$righe += "blocco=$bloccoDopo"
[System.IO.File]::WriteAllText('@USCITA@', ($righe -join "`n"))
"""


def _processo(nome: str, codice: int, padre: int, secondi: int, comando: str) -> str:
    """Un processo come lo da' Get-CimInstance Win32_Process, nato `secondi` dopo $t0."""
    comando = comando.replace("'", "''")
    return (
        f"[pscustomobject]@{{ Name = '{nome}'; ProcessId = {codice}; ParentProcessId = {padre}; "
        f"CreationDate = $t0.AddSeconds({secondi}); CommandLine = '{comando}' }}"
    )


# D45 come la lancia l'attivita' oraria: cmd -> lanciatore del venv -> interprete -> operaio.
SCRIPT_D45 = (
    r"-u scripts\train_model.py --config configs\h_6h_5g_inca_integrata.yaml --fold 94 "
    r"--device xpu --num-workers 0 --resume"
)
D45 = [
    _processo("cmd.exe", 50, 40, 0, rf'cmd.exe /c ".venv-xpu\Scripts\python.exe {SCRIPT_D45}"'),
    _processo("python.exe", 100, 50, 1, rf".venv-xpu\Scripts\python.exe  {SCRIPT_D45}"),
    _processo("python.exe", 101, 100, 2, rf'"C:\uv\cpython-3.12\python.exe"   {SCRIPT_D45}'),
    _processo("python.exe", 102, 101, 3, 'python.exe -c "from multiprocessing.spawn import x"'),
]
ALTRI = [
    _processo("python.exe", 200, 1, 0, r"python.exe scripts\train_model.py --config c.yaml"),
    _processo("python.exe", 201, 1, 0, r"python.exe -m pytest tests\test_inca_integrata.py"),
    _processo(
        "python.exe",
        202,
        1,
        0,
        r"python.exe scripts\valuta_innesto.py --config configs\h_6h_5g_inca_integrata.yaml",
    ),
    # Figlio di un processo morto il cui PID ora e' dell'interprete D45: nato prima, non e' suo.
    _processo("python.exe", 300, 101, -3600, r"python.exe scripts\aggiorna_stazioni_ingresso.py"),
]


def _attendi_memoria(
    tmp_path: Path,
    processi: list[str],
    con_corsa: float,
    senza_corsa: float,
    blocco: str = "",
    dopo_arresto: str = "",
) -> dict[str, str]:
    """`AttendiMemoria` della giornata coi finti: esito, PID fermati in ordine, pause, log e
    testo finale del blocco della rifinitura, scritto prima (`blocco`) o all'arresto."""
    uscita, log = tmp_path / "esito.txt", tmp_path / "giornata_p.log"
    percorsi = {
        "@GIORNATA@": GIORNATA,
        "@LOG@": log,
        "@USCITA@": uscita,
        "@BLOCCO@": tmp_path / ".addestramento_in_corso",
    }
    sostituzioni = {nome: str(percorso).replace("'", "''") for nome, percorso in percorsi.items()}
    sostituzioni |= {
        "@PROCESSI@": "\n".join(processi),
        "@CON_CORSA@": str(con_corsa),
        "@SENZA_CORSA@": str(senza_corsa),
        "@BLOCCO_PRIMA@": blocco,
        "@DOPO_ARRESTO@": dopo_arresto,
    }
    testo = ARMATURA
    for segnaposto, valore in sostituzioni.items():
        testo = testo.replace(segnaposto, valore)
    armatura = tmp_path / "armatura.ps1"
    armatura.write_text(testo, encoding="utf-8")
    comando = [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    esito = subprocess.run(
        [*comando, "-File", str(armatura)], capture_output=True, text=True, timeout=120, check=False
    )
    assert esito.returncode == 0, esito.stdout + esito.stderr
    valori = dict(riga.split("=", 1) for riga in uscita.read_text(encoding="utf-8").splitlines())
    valori["log"] = log.read_text(encoding="utf-8") if log.exists() else ""
    return valori


def test_p_ferma_l_addestramento_d45_e_nient_altro(tmp_path: Path) -> None:
    esito = _attendi_memoria(tmp_path, [*D45, *ALTRI], con_corsa=95.0, senza_corsa=80.0)
    # Prima si aspettava fino alla scadenza e la giornata si fermava senza previsioni.
    assert (esito["esito"], esito["pause"]) == ("True", "0")
    # Prima l'operaio, poi l'interprete, poi il lanciatore del venv; il cmd e gli altri restano.
    assert esito["fermati"] == "102,101,100"
    assert "P ha la precedenza, fermo l'addestramento D45 (PID 100, 101, 102)" in esito["log"]
    assert "addestramento D45 fermato" in esito["log"]


# Il blocco dell'interprete D45 (101) come lo scrive train_model: "pid istante di avvio".
BLOCCO_D45 = "101 1796466909.6213317"


@pytest.mark.parametrize(
    ("blocco", "dopo_arresto", "resta", "riga"),
    [
        (BLOCCO_D45, "", "<assente>", "blocco dell'addestramento D45 tolto (PID 101 fermato)"),
        # Una ripresa ha gia' scritto il suo blocco: resta.
        (
            BLOCCO_D45,
            "555 1796470000.25",
            "555 1796470000.25",
            "blocco dell'addestramento D45 cambiato dopo l'arresto: lasciato",
        ),
        # Il PID del blocco non e' fra quelli fermati: resta.
        (
            "999 1796466909.6213317",
            "",
            "999 1796466909.6213317",
            "blocco dell'addestramento D45 lasciato: il PID 999 non e' fra quelli fermati",
        ),
    ],
)
def test_p_toglie_solo_il_blocco_della_rifinitura_che_ha_fermato(
    tmp_path: Path, blocco: str, dopo_arresto: str, resta: str, riga: str
) -> None:
    esito = _attendi_memoria(
        tmp_path,
        [*D45, *ALTRI],
        con_corsa=95.0,
        senza_corsa=80.0,
        blocco=blocco,
        dopo_arresto=dopo_arresto,
    )
    assert esito["fermati"] == "102,101,100"
    assert riga in esito["log"]
    assert esito["blocco"] == resta


def test_sotto_soglia_la_rifinitura_continua(tmp_path: Path) -> None:
    esito = _attendi_memoria(tmp_path, [*D45, *ALTRI], con_corsa=70.0, senza_corsa=60.0)
    assert (esito["esito"], esito["fermati"], esito["log"]) == ("True", "", "")


def test_senza_rifinitura_l_attesa_resta_quella_di_prima(tmp_path: Path) -> None:
    esito = _attendi_memoria(tmp_path, ALTRI, con_corsa=95.0, senza_corsa=95.0)
    assert (esito["esito"], esito["fermati"]) == ("False", "")
    assert "dopo 2 h: mi fermo prima di la previsione 2026-12-06T00" in esito["log"]


# La giornata intera su una copia dello script: prima del corpo (ANCORA) Python, attese e download
# diventano finti; il python del venv e' un file vuoto e il log va nella TEMP della prova.
ANCORA = 'if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "manca $python" }'
FINTI = r"""
$PSDefaultParameterValues = @{ 'Stop-Process:WhatIf' = $true }
function AttendiMemoria([string]$Prima) { return $true }
function AttendiDownloadQuota { return $true }
function EseguiPython([string[]]$Argomenti) {
    $script:uscita = New-Object System.Collections.Generic.List[string]
    if ($Argomenti -notcontains '--piano') { return 0 }
    foreach ($riga in @(@PIANO@)) {
        $script:uscita.Add($riga)
        [System.IO.File]::AppendAllText($log, "  $riga" + [Environment]::NewLine)
    }
    return 0
}
function EseguiPythonEntro([string[]]$Argomenti, [double]$Minuti, [string]$Nome) {
    $script:scaduto = $Nome -eq 'quota' -and @QUOTA_SCADUTA@
    if ($Nome -eq 'quota') { return @QUOTA@ }
    return 3
}
"""
# Finale e versione con INCA hanno i campi in quota; tutte e tre le stazioni d'ingresso.
QUOTA = "variables:\n  pressure:\n    - variable: u_component_of_wind\n      level: 850\n"
STAZIONI = "features:\n  include_stazioni_puntuali: true\n"
CONFIG_FINTE = {"finale": QUOTA + STAZIONI, "base40": STAZIONI, "innesto": QUOTA + STAZIONI}


def _giornata(
    tmp_path: Path, piano: list[str], codice_quota: int = 0, quota_scaduta: bool = False
) -> tuple[int, list[str]]:
    """`giornata_p.ps1` intera coi finti e il `piano` come righe di controlla_archivi: codice
    d'uscita e righe del log senza l'ora."""
    sorgente = GIORNATA.read_text(encoding="utf-8")
    assert sorgente.count(ANCORA) == 1
    finti = (
        FINTI.replace("@PIANO@", ", ".join(f"'{riga}'" for riga in piano))
        .replace("@QUOTA_SCADUTA@", "$true" if quota_scaduta else "$false")
        .replace("@QUOTA@", str(codice_quota))
    )
    copia = tmp_path / "scripts" / "giornata_p.ps1"
    copia.parent.mkdir()
    copia.write_text(sorgente.replace(ANCORA, finti + ANCORA), encoding="utf-8")
    python = tmp_path / ".venv-local" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (tmp_path / "configs").mkdir()
    for nome, testo in CONFIG_FINTE.items():
        (tmp_path / "configs" / f"{nome}.yaml").write_text(testo, encoding="utf-8")
    argomenti = ["-Config", r"configs\finale.yaml", "-ConfigSicurezza", r"configs\base40.yaml"]
    argomenti += ["-ConfigAggiuntiva", r"configs\innesto.yaml"]
    comando = [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    # Il log della giornata va in %TEMP%\dwf_bench: quella della prova.
    ambiente = os.environ | {"TEMP": str(tmp_path), "TMP": str(tmp_path)}
    esito = subprocess.run(
        [*comando, "-File", str(copia), *argomenti],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=ambiente,
    )
    log = tmp_path / "dwf_bench" / "giornata_p.log"
    assert log.is_file(), esito.stdout + esito.stderr
    righe = log.read_text(encoding="utf-8").splitlines()
    return esito.returncode, [riga[20:] if riga[:4].isdigit() else riga for riga in righe]


def test_l_emissione_di_oggi_della_config_incompleta_fa_uscire_con_uno(tmp_path: Path) -> None:
    # Il 03/12 alle 09:30 l'analisi delle 00 UTC non era archiviata: la giornata finiva con 0,
    # "0 previsioni calcolate, 0 fallite, 0 non tentate", senza la previsione del giorno.
    oggi = [f"INCOMPLETA {indice} 2026-12-03T00 oggi" for indice in range(3)]
    codice, righe = _giornata(tmp_path, [*oggi, "INCOMPLETA 0 2026-12-01T00"])
    assert codice == 1
    assert (
        "ATTENZIONE: emissione di oggi 2026-12-03T00 di finale non calcolata: ingressi incompleti "
        "(dettagli sopra); la ritenta il giro successivo"
    ) in righe
    assert righe[-1] == (
        "fine: 0 previsioni calcolate, 0 fallite, 0 non tentate, 4 con ingressi incompleti, "
        "emissione di oggi 2026-12-03T00 di finale non calcolata"
    )


def test_le_altre_emissioni_incomplete_si_contano_soltanto(tmp_path: Path) -> None:
    piano = [
        "DA_CALCOLARE 0 2026-12-03T00",
        "DA_CALCOLARE 2 2026-12-03T00",
        "INCOMPLETA 0 2026-12-01T00",
        # Oggi manca solo quella del modello di sicurezza: la previsione di P c'e'.
        "INCOMPLETA 1 2026-12-03T00 oggi",
    ]
    codice, righe = _giornata(tmp_path, piano)
    assert codice == 0
    assert righe[-1] == (
        "fine: 2 previsioni calcolate, 0 fallite, 0 non tentate, 2 con ingressi incompleti"
    )
    # Gli altri aggiornamenti non tolgono emissioni dal piano: il loro testo resta quello di prima.
    assert (
        "aggiornamento delle stazioni d'ingresso: uscita 3 (mancanti o errore, dettagli sopra); "
        "le previsioni girano lo stesso e registrano gli ingressi mancanti"
    ) in righe


@pytest.mark.parametrize(
    ("codice_quota", "scaduta", "esito"),
    [(3, False, "uscita 3 (mancanti o errore, dettagli sopra)"), (1, True, "fermato dopo 30 min")],
)
def test_senza_campi_in_quota_il_log_non_promette_le_previsioni(
    tmp_path: Path, codice_quota: int, scaduta: bool, esito: str
) -> None:
    # Prima diceva "le previsioni girano lo stesso", ma il piano lascia fuori quelle emissioni.
    _, righe = _giornata(tmp_path, [], codice_quota=codice_quota, quota_scaduta=scaduta)
    seguito = "le emissioni senza campi in quota restano fuori dal piano (ingressi incompleti)"
    assert f"download dei campi in quota IFS: {esito}; {seguito}" in righe
    assert not [riga for riga in righe if "previsioni girano lo stesso" in riga]
