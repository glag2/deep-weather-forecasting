# Lancia un addestramento in una finestra VISIBILE, mostrando l'avanzamento e scrivendolo
# anche su file.
#
# Perche' esiste. Le prime corse erano state lanciate con la finestra nascosta e l'uscita
# rediretta su file: Python bufferizza l'uscita quando non e' un terminale, quindi il log e'
# rimasto vuoto per 55 minuti mentre il processo consumava 4420 secondi di CPU. Non si
# distingueva una corsa che avanza da una bloccata.
#
# Due accorgimenti, entrambi necessari:
#   -u                 disattiva il buffering di Python;
#   Tee-Object         mostra a schermo e scrive su file nello stesso momento, quindi si
#                      guarda la corsa senza perdere l'archivio.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts\lancia_addestramento.ps1 -Config configs\exp_neve.yaml -Fold 0
#   powershell -ExecutionPolicy Bypass -File scripts\lancia_addestramento.ps1 -Config configs\exp_neve.yaml -Fold 0 -Etichetta neve
#   powershell -ExecutionPolicy Bypass -File scripts\lancia_addestramento.ps1 -Config configs\exp_neve.yaml -Fold 0 -Resume

param(
    [Parameter(Mandatory = $true)][string]$Config,
    [int]$Fold = 0,
    [string]$Etichetta = "",
    [switch]$Resume
)

$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice ".venv\Scripts\python.exe"
$addestra = Join-Path $radice "scripts\train_model.py"

if (-not (Test-Path $python)) { throw "Interprete non trovato: $python" }
$percorsoConfig = if ([System.IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $radice $Config }
if (-not (Test-Path $percorsoConfig)) { throw "Configurazione non trovata: $percorsoConfig" }

if ([string]::IsNullOrWhiteSpace($Etichetta)) {
    $Etichetta = [System.IO.Path]::GetFileNameWithoutExtension($percorsoConfig)
}
$cartellaLog = Join-Path $radice "logs"
if (-not (Test-Path $cartellaLog)) { New-Item -ItemType Directory $cartellaLog | Out-Null }
$log = Join-Path $cartellaLog "$Etichetta`_fold$Fold.log"

Write-Host "=== addestramento $Etichetta | fold $Fold | $(Get-Date -Format s)" -ForegroundColor Cyan
Write-Host "=== configurazione: $percorsoConfig" -ForegroundColor Cyan
Write-Host "=== log: $log" -ForegroundColor Cyan
Write-Host ""

# 2>&1 unisce l'errore standard: le barre di avanzamento e gli avvisi di torch escono da la',
# e senza questo non si vedrebbero nel file.
$runLog = Join-Path $cartellaLog "$Etichetta`_fold$Fold.run.log"
$inizio = Get-Date
"start=$inizio launcher_pid=$PID config=$percorsoConfig log=$log" | Tee-Object -FilePath $runLog -Append
$argomenti = @("--config", $percorsoConfig, "--fold", $Fold)
if ($Resume) { $argomenti += "--resume" }
& $python -u $addestra @argomenti 2>&1 | Tee-Object -FilePath $log
$codice = $LASTEXITCODE
$fine = Get-Date
"end=$fine exit_code=$codice" | Tee-Object -FilePath $runLog -Append

Write-Host ""
Write-Host "=== terminato con codice ${LASTEXITCODE} | $(Get-Date -Format s)" -ForegroundColor Cyan
