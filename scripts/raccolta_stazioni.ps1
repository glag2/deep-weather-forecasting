# Raccolta delle stazioni che i servizi tengono online per poco: ARPAV in tempo reale (~2,5 giorni)
# a ogni giro, Meteotrentino (ultime 168 ore) se l'ultimo giro riuscito ha piu' di 20 ore.
# La lancia ogni 6 ore l'attivita' pianificata \dwf\raccolta_stazioni; registrarla (una volta):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\raccolta_stazioni.ps1 -Installa
# Log e stato in ztemp\log\raccolta_stazioni (ztemp e' fuori da git).

param([switch]$Installa, [switch]$Rimuovi)

$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice '.venv\Scripts\python.exe'
$cartellaLog = Join-Path $radice 'ztemp\log\raccolta_stazioni'
$nomeAttivita = 'raccolta_stazioni'
$percorsoAttivita = '\dwf\'

if ($Installa) {
    $azione = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $radice `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`""
    $innesco = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddHours((Get-Date).Hour + 1) `
        -RepetitionInterval (New-TimeSpan -Hours 6)
    $impostazioni = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $nomeAttivita -TaskPath $percorsoAttivita -Action $azione `
        -Trigger $innesco -Settings $impostazioni -Force `
        -Description 'deep-weather-forecasting: stazioni ARPAV in tempo reale e Meteotrentino' | Out-Null
    Write-Host "Attivita' $percorsoAttivita$nomeAttivita registrata: ogni 6 ore."
    return
}
if ($Rimuovi) {
    Unregister-ScheduledTask -TaskName $nomeAttivita -TaskPath $percorsoAttivita -Confirm:$false
    Write-Host "Attivita' $percorsoAttivita$nomeAttivita rimossa."
    return
}

New-Item -ItemType Directory -Force -Path $cartellaLog | Out-Null
Set-Location $radice
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONPATH = Join-Path $radice 'src'
# Radici TLS di certifi del venv, uguali per tutti gli script lanciati da qui.
$env:REQUESTS_CA_BUNDLE = Join-Path $radice '.venv\Lib\site-packages\certifi\cacert.pem'
# Cede la banda al browser quando serve, senza fermare i download.
. (Join-Path $PSScriptRoot 'avvia_precedenza_rete.ps1')
$logGiro = Join-Path $cartellaLog 'giri.log'
$statoTrentino = Join-Path $cartellaLog 'meteotrentino_ultimo_ok.txt'

function Write-Giro([string]$testo) {
    Add-Content -Encoding utf8 $logGiro "$(Get-Date -Format s) $testo"
}

function Invoke-Raccolta([string]$nome, [string[]]$argomenti) {
    # Due copie dello stesso script fonderebbero gli stessi CSV insieme: se e' gia' vivo, si salta.
    $script = [regex]::Escape((Split-Path -Leaf $argomenti[0]))
    $vivo = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match $script }
    if ($vivo) {
        Write-Giro "$nome saltato: gia' in esecuzione (PID $($vivo[0].ProcessId))"
        return -1
    }
    $uscita = Join-Path $cartellaLog "$nome.log"
    & $python -u @argomenti *>> $uscita
    Write-Giro "$nome uscito con $LASTEXITCODE"
    return $LASTEXITCODE
}

Write-Giro 'inizio giro'
if (Test-Path (Join-Path $radice 'datasets\stazioni\arpav\anagrafica.json')) {
    Invoke-Raccolta 'arpav_tempo_reale' @('scripts\scarica_arpav_tempo_reale.py') | Out-Null
} else {
    Write-Giro "arpav_tempo_reale saltato: manca l'anagrafica (scarica_stazioni_arpav.py)"
}
$ultimo = if (Test-Path $statoTrentino) { [datetime](Get-Content $statoTrentino) } else { [datetime]::MinValue }
if ((Get-Date) - $ultimo -gt (New-TimeSpan -Hours 20)) {
    if ((Invoke-Raccolta 'meteotrentino' @('scripts\scarica_meteotrentino.py')) -eq 0) {
        Set-Content $statoTrentino (Get-Date -Format s)
    }
}
Write-Giro 'fine giro'
