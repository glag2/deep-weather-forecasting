# Addestramento di A27, fold 94. Predefinito: configs\h_6h_5g_grezzi_globale.yaml sulla iGPU (.venv-xpu,
# ripiego di dwf.ripiego_xpu, segmenti espandibili con tetto 0,69). Se cade riprende dopo 30 s dallo
# snapshot latest o latest_parziale (fine epoca o ogni 64 passi sulla iGPU, anche nell'epoca 0), fino a
# 1000 volte. Sulla iGPU passa per addestra_xpu_con_tetto.py (train_model.py invariato); le leve e i
# loro valori collaudati sono in opzioni_xpu.py.
# Log in ztemp\log\<Nome>.log (uscita di ogni tentativo in <Nome>.log.<n>.out/.err), PID del lanciatore
# in ztemp\log\<Nome>.pid, memoria ogni 5 s in ztemp\log\<Nome>_memoria.csv.<n>. Il collaudo usa lo
# stesso lanciatore con un'altra config.
param(
    [string]$Config = 'configs\h_6h_5g_grezzi_globale.yaml',
    [string]$Cartella = 'models\h_6h_5g_grezzi_globale',
    [ValidateSet('xpu', 'cpu')][string]$Device = 'xpu',
    [string]$Nome = 'a27_addestramento',
    [string]$Fold = '94'
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONPATH = Join-Path $repo 'src'
# $sotto e non $cartella: PowerShell non distingue le maiuscole, sarebbe il parametro.
foreach ($sotto in 'log', 'tmp', 'cache\neo', 'cache\sycl') {
    New-Item -ItemType Directory -Force (Join-Path $repo "ztemp\$sotto") | Out-Null
}
$env:TEMP = Join-Path $repo 'ztemp\tmp'
$env:TMP = $env:TEMP
# Kernel compilati per la iGPU: cache persistente, altrimenti ogni avvio ricompila per minuti.
$env:SYCL_CACHE_PERSISTENT = '1'
$env:NEO_CACHE_DIR = Join-Path $repo 'ztemp\cache\neo'
$env:SYCL_CACHE_DIR = Join-Path $repo 'ztemp\cache\sycl'
$python = if ($Device -eq 'xpu') { '.venv-xpu\Scripts\python.exe' } else { '.venv\Scripts\python.exe' }
# Sulla iGPU train_model.py parte dall'involucro con il tetto all'allocatore (vedi il suo docstring).
$script = if ($Device -eq 'xpu') { 'scripts\igpu\addestra_xpu_con_tetto.py' } else { 'scripts\train_model.py' }
$env:PYTORCH_ALLOC_CONF = 'expandable_segments:True'
$env:FRAZIONE_XPU = '0.69'
$env:OSSERVA_XPU_SECONDI = '60'
$log = Join-Path $repo "ztemp\log\$Nome.log"
$csv = Join-Path $repo "ztemp\log\${Nome}_memoria.csv"
"$PID" | Out-File (Join-Path $repo "ztemp\log\$Nome.pid") -Encoding ascii
$stato = Join-Path $repo "$Cartella\fold_$Fold\latest\training_state.json"
# Nell'epoca 0 c'e' solo lo snapshot parziale (latest arriva a fine epoca): anche quello vale una ripresa.
$statoParziale = Join-Path $repo "$Cartella\fold_$Fold\latest_parziale\training_state.json"
for ($tentativo = 1; $tentativo -le 1000; $tentativo++) {
    $argomenti = @('-u', $script, '--config', $Config, '--fold', $Fold, '--device', $Device)
    if ((Test-Path $stato) -or (Test-Path $statoParziale)) { $argomenti += '--resume' }
    "$(Get-Date -Format s) avvio, tentativo $tentativo, $($argomenti -join ' ')" | Out-File $log -Append -Encoding utf8
    $processo = Start-Process -FilePath $python -ArgumentList $argomenti -NoNewWindow -PassThru `
        -RedirectStandardOutput "$log.$tentativo.out" -RedirectStandardError "$log.$tentativo.err"
    $null = $processo.Handle  # senza handle ExitCode resta vuoto
    & (Join-Path $PSScriptRoot 'campiona_sistema.ps1') -Bersaglio $processo.Id -Uscita "$csv.$tentativo"
    $processo.WaitForExit()
    $codice = $processo.ExitCode
    "$(Get-Date -Format s) addestramento uscito con $codice" | Out-File $log -Append -Encoding utf8
    if ($codice -eq 0) { break }
    Start-Sleep -Seconds 30
}
