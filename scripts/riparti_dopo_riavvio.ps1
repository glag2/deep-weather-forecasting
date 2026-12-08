# Ripartenza dopo un riavvio del PC: supervisore (rilancia da solo le raccolte IFS e i lavori
# periodici), controllo della giornata di P pianificata e quadro. Rieseguibile: avvia solo cio' che
# non e' gia' vivo. -Prova elenca soltanto; -SenzaQuadro non apre il quadro.
#   cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\riparti_dopo_riavvio.ps1
param([switch]$Prova, [switch]$SenzaQuadro)

$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
# Ogni python figlio eredita questi valori: senza, numpy impegna ~0,7 GB per processo (03/11).
$env:OPENBLAS_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
$banco = Join-Path $env:TEMP 'dwf_bench'
New-Item -ItemType Directory -Force -Path $banco | Out-Null
$log = Join-Path $banco 'riparti_dopo_riavvio.log'

function Scrivi([string]$testo) {
    $riga = "{0:dd/MM HH:mm:ss} {1}{2}" -f (Get-Date), $(if ($Prova) { '[prova] ' } else { '' }), $testo
    Add-Content -LiteralPath $log -Value $riga
    Write-Host $riga
}

$processi = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine })
function Vivo([string]$firma, [string]$esclusa = '^$') {
    return [bool]($processi | Where-Object { $_.CommandLine -match $firma -and $_.CommandLine -notmatch $esclusa } |
        Select-Object -First 1)
}

function Avvia([string]$nome, [string]$argomenti, [string]$finestra) {
    if ($Prova) { Scrivi "avvierei $nome"; return }
    Start-Process powershell -ArgumentList $argomenti -WindowStyle $finestra -WorkingDirectory $repo
    Scrivi "$nome avviato"
}

# Dopo un riavvio il PID di un blocco del formato di prima (solo il PID) puo' essere di un altro
# processo: train_model lo crederebbe vivo. I blocchi "pid avvio" li giudica gia' train_model
# (pid_del_blocco) e restano; con un addestramento o una rifinitura vivi non si tocca nulla.
if (-not (Vivo '(train_model|rifinisci_modello|rifinisci_corse_ifs)\.py')) {
    Get-ChildItem -Path (Join-Path $repo 'models\*\fold_*\.addestramento_in_corso') -Force -ErrorAction SilentlyContinue |
        ForEach-Object {
            $blocco = $_.FullName
            $testo = ''
            try { $testo = [System.IO.File]::ReadAllText($blocco) } catch { }
            if ($testo -notmatch '^\s*\d+\s*$') { return }
            if (-not $Prova) { Remove-Item -LiteralPath $blocco -Force }
            Scrivi "blocco orfano tolto: $($blocco.Substring($repo.Length + 1))"
        }
}

if (Vivo 'supervisore\.ps1' '-Quadro') { Scrivi "supervisore gia' vivo" }
else { Avvia 'supervisore' '-NoProfile -ExecutionPolicy Bypass -File scripts\supervisore.ps1' 'Hidden' }

$servizio = New-Object -ComObject Schedule.Service
$servizio.Connect()
try { $attivita = $servizio.GetFolder('\dwf').GetTask('giornata_p') } catch { $attivita = $null }
if (-not $attivita) {
    Scrivi "ATTENZIONE: manca l'attivita' pianificata \dwf\giornata_p (docs\OPERATIVITA.md, sezione 5)"
} elseif (-not $attivita.Enabled) {
    Scrivi "ATTENZIONE: l'attivita' pianificata \dwf\giornata_p e' disabilitata"
} else {
    # Una giornata saltata a PC spento parte da sola all'accesso (recupero all'accensione).
    Scrivi ("giornata di P pianificata: ultima {0:dd/MM HH:mm} con esito {1}, prossima {2:dd/MM HH:mm}" -f
        $attivita.LastRunTime, $attivita.LastTaskResult, $attivita.NextRunTime)
}

if ($SenzaQuadro) { }
elseif (Vivo 'supervisore\.ps1.*-Quadro -Segui') { Scrivi "quadro gia' aperto" }
else { Avvia 'quadro' '-NoProfile -ExecutionPolicy Bypass -File scripts\supervisore.ps1 -Quadro -Segui' 'Normal' }
