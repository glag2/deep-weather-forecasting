<#
.SYNOPSIS
Rilancia la ricetta della finale e tiene i pesi di ogni epoca, per la GIF dell'addestramento.

.DESCRIPTION
Parte solo con abbastanza RAM libera (la XPU integrata usa la RAM: una corsa ne occupa ~16 GB
con 2 processi di caricamento), copia ogni cartella `epoche/epoca_NNN` in `istantanee/` prima
che la rotazione la cancelli e ferma la corsa dopo l'ultima epoca chiesta (contata da 0, come nei
log: -UltimaEpoca 11 = 12 epoche) o all'ora di fine, per lasciare la memoria alla giornata di P
delle 09:30 UTC. Orari nell'ora della macchina (UTC).

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\presentazione\istantanee_addestramento.ps1
#>
param(
    [int]$UltimaEpoca = 11,
    [double]$MemoriaMinimaGB = 16,
    [string]$UltimoAvvio = '22:30',
    [string]$OraFine = '08:15'
)

$ErrorActionPreference = 'Stop'
$radice = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $radice
$cartellaLog = Join-Path $env:TEMP 'dwf_bench'
New-Item -ItemType Directory -Force -Path $cartellaLog | Out-Null
$log = Join-Path $cartellaLog 'istantanee_addestramento.log'
$config = 'configs\h_6h_5g_finale_istantanee.yaml'
$cartellaFold = Join-Path $radice 'models\h_6h_5g_finale_istantanee\fold_94'
$sorgente = Join-Path $cartellaFold 'epoche'
$destinazione = Join-Path $cartellaFold 'istantanee'

function Scrivi([string]$testo) {
    Add-Content -LiteralPath $log -Encoding utf8 -Value ('[{0:yyyy-MM-dd HH:mm:ss}] {1}' -f (Get-Date), $testo)
}

function MemoriaLiberaGB {
    (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024
}

function CopiaEpocheNuove {
    if (-not (Test-Path -LiteralPath $sorgente)) { return }
    New-Item -ItemType Directory -Force -Path $destinazione | Out-Null
    foreach ($cartella in Get-ChildItem -LiteralPath $sorgente -Directory -Filter 'epoca_*') {
        $copia = Join-Path $destinazione $cartella.Name
        if (Test-Path -LiteralPath $copia) { continue }
        $file = @(Get-ChildItem -LiteralPath $cartella.FullName -File)
        $completa = ($file.Name -contains 'weights.npz') -and ($file.Name -contains 'metadata.json')
        # Una cartella appena scritta puo' essere ancora aperta: si copia al giro dopo.
        $ferma = $completa -and (($file | Measure-Object LastWriteTime -Maximum).Maximum -lt (Get-Date).AddSeconds(-60))
        if ($ferma) {
            Copy-Item -LiteralPath $cartella.FullName -Destination $copia -Recurse
            Scrivi "copiata $($cartella.Name)"
        }
    }
}

$adesso = Get-Date
$limiteAvvio = $adesso.Date.Add([TimeSpan]::Parse($UltimoAvvio))
$fine = $limiteAvvio.Date.AddDays(1).Add([TimeSpan]::Parse($OraFine))
Scrivi "avvio: epoche 0-$UltimaEpoca, almeno $MemoriaMinimaGB GB liberi entro le $UltimoAvvio, fine entro $($fine.ToString('yyyy-MM-dd HH:mm'))"

$altre = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_model\.py|rifinisci_modello\.py' })
if ($altre.Count -gt 0) {
    Scrivi "gia' in corso un addestramento (pid $($altre.ProcessId -join ', ')): esco"
    exit 1
}

while ((MemoriaLiberaGB) -lt $MemoriaMinimaGB) {
    if ((Get-Date) -gt $limiteAvvio) {
        Scrivi ('memoria insufficiente fino alle {0} ({1:N1} GB liberi): non parto' -f $UltimoAvvio, (MemoriaLiberaGB))
        exit 2
    }
    Start-Sleep -Seconds 120
}

$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$argomenti = @('-u', 'scripts\train_model.py', '--config', $config, '--fold', '94', '--device', 'xpu', '--num-workers', '2')
$corsa = Start-Process -FilePath (Join-Path $radice '.venv-xpu\Scripts\python.exe') -ArgumentList $argomenti `
    -WorkingDirectory $radice -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $cartellaLog 'istantanee_train.out') `
    -RedirectStandardError (Join-Path $cartellaLog 'istantanee_train.err')
Scrivi ('addestramento partito, pid {0}, {1:N1} GB liberi' -f $corsa.Id, (MemoriaLiberaGB))

$ultima = Join-Path $destinazione ('epoca_{0:000}' -f $UltimaEpoca)
while ($true) {
    Start-Sleep -Seconds 60
    CopiaEpocheNuove
    if (Test-Path -LiteralPath $ultima) { Scrivi "raggiunta l'epoca $UltimaEpoca"; break }
    if ($corsa.HasExited) { Scrivi "l'addestramento si e' chiuso da solo (codice $($corsa.ExitCode))"; break }
    if ((Get-Date) -gt $fine) { Scrivi "ora di fine raggiunta"; break }
}

if (-not $corsa.HasExited) {
    # Albero intero: i processi di caricamento sono figli della corsa.
    & taskkill.exe /PID $corsa.Id /T /F | Out-Null
    Scrivi "addestramento fermato"
}
CopiaEpocheNuove
$copiate = @(Get-ChildItem -LiteralPath $destinazione -Directory -ErrorAction SilentlyContinue).Count
Scrivi "fine: $copiate epoche in $destinazione"
