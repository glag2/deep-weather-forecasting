# Verifica A10 (campi neve Meteotrentino, scripts\verifica_neve_campi.py) di una corsa appena chiusa:
# aspetta che la corsa sia finita e che non restino code, guardie, addestramenti o valutazioni vive
# (due controlli liberi di fila), poi la verifica con ingressi IFS e, come controllo, ERA5. Log in
# %TEMP%\dwf_bench\verifica_neve_dopo.log, esiti in %TEMP%\dwf_bench\verifica_neve_<corsa>_<ifs|era5>.log.
# Per la finale (todo A10):
#   cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\verifica_neve_dopo.ps1 -Dopo h_6h_5g_finale -Config configs\h_6h_5g_finale.yaml' -WindowStyle Hidden

param(
    [Parameter(Mandatory = $true)][string]$Dopo,
    [Parameter(Mandatory = $true)][string]$Config,
    [int]$Fold = 94,
    [int]$Threads = 8,
    [int]$OgniMinuti = 10
)

$radice = Split-Path -Parent $PSScriptRoot
$banco = Join-Path $env:TEMP "dwf_bench"
$log = Join-Path $banco "verifica_neve_dopo.log"
$python = Join-Path $radice ".venv-local\Scripts\python.exe"
$occupanti = 'coda_prove\.ps1|guardia_coda\.ps1|(train_model|rifinisci_modello|misura_norme_perdita|ricerca_perdita|valuta_per_quota|verifica_neve_campi)\.py'

function Scrivi([string]$testo) {
    Add-Content -Path $log -Value ("{0:dd/MM HH:mm} {1}" -f (Get-Date), $testo) -Encoding UTF8
}

function Finita([string]$nome) {
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold)
    return (Test-Path $ultimo) -and [bool](Get-Content $ultimo -Raw | ConvertFrom-Json).completed
}

function Occupanti {
    try { $processi = @(Get-CimInstance Win32_Process -ErrorAction Stop) }
    catch { return @("elenco dei processi non leggibile") }
    return @($processi | Where-Object { $_.CommandLine -and $_.ProcessId -ne $PID -and $_.CommandLine -match $occupanti } |
        ForEach-Object { $_.ProcessId })
}

if (-not (Test-Path (Join-Path $radice $Config))) { Scrivi "config $Config inesistente, esco"; exit 1 }
$altro = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match 'verifica_neve_dopo\.ps1' -and $_.CommandLine -match [regex]::Escape($Dopo)
} | Select-Object -First 1
if ($altro) { exit 0 }

Scrivi "in attesa (PID $PID): verifica A10 di $Dopo quando e' finita e non restano code, guardie, addestramenti o valutazioni"
$liberi = 0
while ($liberi -lt 2) {
    Start-Sleep -Seconds ($OgniMinuti * 60)
    if ((Finita $Dopo) -and -not (Occupanti).Count) { $liberi += 1 } else { $liberi = 0 }
}
# Senza questo numpy impegnerebbe centinaia di MB di buffer OpenBLAS per processo.
$env:OPENBLAS_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
Set-Location -LiteralPath $radice
foreach ($ingressi in 'ifs', 'era5') {
    $argomenti = @('-u', 'scripts\verifica_neve_campi.py', '--config', $Config, '--fold', "$Fold", '--threads', "$Threads")
    if ($ingressi -eq 'ifs') { $argomenti += '--ingressi-ifs' }
    $uscita = Join-Path $banco ("verifica_neve_{0}_{1}.log" -f $Dopo, $ingressi)
    Scrivi "verifica A10 di $Dopo con ingressi $ingressi"
    & $python @argomenti *> $uscita
    Scrivi ("verifica A10 di {0} con ingressi {1}: uscita {2}, esito in {3}" -f $Dopo, $ingressi, $LASTEXITCODE, $uscita)
}
