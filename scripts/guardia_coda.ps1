# Guardia di una coda di prove: se la coda e' ferma (per esempio caduta per memoria esaurita) e
# l'elenco ha ancora corse non finite e non abbandonate, la rilancia quando la memoria impegnata
# scende sotto soglia. Esce quando non resta niente da fare; una seconda guardia sullo stesso
# elenco non parte. Log in %TEMP%\dwf_bench\guardia_<elenco>.log. -Worker, -Fold, -AttendiXpu, -ValutaIfs e
# -Riferimento (la corsa contro cui la coda valuta) passano alla coda rilanciata. Per la coda di D
# (todo A15) e per quella a 5 giorni (todo A17), valutata contro la sua base:
#   cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_de.txt -Worker 2 -AttendiXpu -ValutaIfs' -WindowStyle Hidden
#   cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_5g.txt -Worker 2 -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_base40' -WindowStyle Hidden

param(
    [string]$Elenco = "scripts\coda_sat.txt",
    [int]$Worker = 2,
    [int]$Fold = 94,
    [int]$MassimoFallimenti = 2,
    [double]$SogliaMemoria = 85,
    [int]$OgniMinuti = 5,
    [string]$Riferimento = "h_6h_prova_base40",
    [switch]$AttendiXpu,
    [switch]$ValutaIfs
)

$radice = Split-Path -Parent $PSScriptRoot
$banco = Join-Path $env:TEMP "dwf_bench"
$stato = Join-Path $banco "supervisore"
$elencoPieno = Join-Path $radice $Elenco
$nomeElenco = [IO.Path]::GetFileNameWithoutExtension($elencoPieno)
$log = Join-Path $banco "guardia_$nomeElenco.log"
$argomentiCoda = "-NoProfile -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco $Elenco -Worker $Worker -Fold $Fold"
if ($AttendiXpu) { $argomentiCoda += " -AttendiXpu" }
if ($ValutaIfs) { $argomentiCoda += " -ValutaIfs" }
$argomentiCoda += " -Riferimento $Riferimento"

function Scrivi([string]$testo) {
    Add-Content -Path $log -Value ("{0:dd/MM HH:mm} {1}" -f (Get-Date), $testo) -Encoding UTF8
}

function Prove {
    return @(Get-Content $elencoPieno | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") })
}

function Completata([string]$nome) {
    if (Test-Path (Join-Path $stato "fermata_$nome.txt")) { return $true }
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold)
    if (-not (Test-Path $ultimo)) { return $false }
    return [bool](Get-Content $ultimo -Raw | ConvertFrom-Json).completed
}

function Fallimenti([string]$nome) {
    $file = Join-Path $stato "coda_$nome.fallimenti"
    if (Test-Path $file) { return [int](Get-Content $file -Raw) }
    return 0
}

function MemoriaImpegnata {
    $campioni = (Get-Counter '\Memory\Committed Bytes', '\Memory\Commit Limit').CounterSamples.CookedValue
    return 100 * $campioni[0] / $campioni[1]
}

$altra = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match 'guardia_coda\.ps1' -and $_.CommandLine -match [regex]::Escape($nomeElenco)
} | Select-Object -First 1
if ($altra) { exit 0 }

Scrivi "guardia avviata (PID $PID) per $Elenco, rilancio con: $argomentiCoda"
while ($true) {
    $daFare = @(Prove | Where-Object {
        (Test-Path (Join-Path $radice "configs\$_.yaml")) -and -not (Completata $_) -and (Fallimenti $_) -lt $MassimoFallimenti
    })
    if (-not $daFare.Count) {
        Scrivi "niente da riprendere in ${Elenco}, esco"
        break
    }
    $codaViva = Get-CimInstance Win32_Process |
        Where-Object { $_.CommandLine -match ('coda_prove\.ps1.*' + [regex]::Escape($nomeElenco)) } | Select-Object -First 1
    if (-not $codaViva) {
        $memoria = MemoriaImpegnata
        if ($memoria -le $SogliaMemoria) {
            Scrivi ("coda ferma con da fare {0}, memoria impegnata {1:N0}%: la rilancio" -f ($daFare -join ", "), $memoria)
            Start-Process powershell -ArgumentList $argomentiCoda `
                -WindowStyle Hidden -WorkingDirectory $radice | Out-Null
            Start-Sleep -Seconds 600
            continue
        }
        Scrivi ("coda ferma, memoria impegnata {0:N0}% sopra il {1}%: aspetto" -f $memoria, $SogliaMemoria)
    }
    Start-Sleep -Seconds ($OgniMinuti * 60)
}
