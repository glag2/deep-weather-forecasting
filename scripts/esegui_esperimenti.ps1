# Esegue i bracci sperimentali in sequenza. Documentazione: docs\ESPERIMENTI.md
#
# In sequenza e non in parallelo: la macchina ha 8 core logici, torch ne usa 4, e un download
# ERA5 sta occupando banda e un core. Due addestramenti insieme si contenderebbero i thread e
# falserebbero i tempi per epoca, che sono proprio il numero con cui si fanno i confronti a
# pari tempo di calcolo.
#
# Braccio A: regolarizzazione a dati fissi, fold 0, gli stessi 961 campioni del riferimento.
# Braccio B: ricetta invariata su 4471 campioni, fold 13.
# Tenere separate le due cose e' voluto: muoverle insieme darebbe un risultato non
# interpretabile.

$ErrorActionPreference = "Continue"
$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice ".venv\Scripts\python.exe"
$addestra = Join-Path $radice "scripts\train_model.py"

$bracci = @(
    @{ Nome = "A regolarizzazione (fold 0)"; Config = "configs\exp_regolarizzazione.yaml"; Fold = 0 },
    @{ Nome = "B piu dati (fold 13)";        Config = "configs\exp_piu_dati.yaml";         Fold = 13 },
    @{ Nome = "C peso della neve (fold 0)";  Config = "configs\exp_neve.yaml";             Fold = 0 }
)

Write-Output "inizio $(Get-Date -Format s)"

foreach ($braccio in $bracci) {
    $nome = $braccio.Nome
    Write-Output ""
    Write-Output "=== braccio $nome | $(Get-Date -Format s)"
    & $python $addestra --config (Join-Path $radice $braccio.Config) --fold $braccio.Fold
    $esito = $LASTEXITCODE
    if ($esito -ne 0) {
        Write-Output "=== braccio $nome terminato con codice ${esito}"
    } else {
        Write-Output "=== braccio $nome completato | $(Get-Date -Format s)"
    }
}

Write-Output ""
Write-Output "fine $(Get-Date -Format s)"
