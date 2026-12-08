# Avvia la guardia di una coda quando una corsa precedente e' chiusa (finita o abbandonata) e non
# restano code, guardie o addestramenti vivi: due code con -AttendiXpu vive insieme si aspettano a
# vicenda. Servono due controlli liberi di fila; poi la guardia lancia la coda appena la memoria lo
# permette. Log in %TEMP%\dwf_bench\avvia_dopo.log. Per la coda a 5 giorni dopo D (todo A17):
#   cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\avvia_dopo.ps1 -Dopo h_6h_prova_reg40 -Elenco scripts\coda_5g.txt -Riferimento h_6h_5g_base40' -WindowStyle Hidden

param(
    [Parameter(Mandatory = $true)][string]$Dopo,
    [Parameter(Mandatory = $true)][string]$Elenco,
    [string]$Riferimento = "h_6h_prova_base40",
    [int]$Worker = 2,
    [int]$Fold = 94,
    [int]$MassimoFallimenti = 2,
    [int]$OgniMinuti = 5
)

$radice = Split-Path -Parent $PSScriptRoot
$banco = Join-Path $env:TEMP "dwf_bench"
$stato = Join-Path $banco "supervisore"
$log = Join-Path $banco "avvia_dopo.log"
$nomeElenco = [IO.Path]::GetFileName($Elenco)
$occupanti = 'coda_prove\.ps1|guardia_coda\.ps1|(train_model|rifinisci_modello|rifinisci_corse_ifs|misura_norme_perdita|ricerca_perdita)\.py'

function Scrivi([string]$testo) {
    Add-Content -Path $log -Value ("{0:dd/MM HH:mm} {1}" -f (Get-Date), $testo) -Encoding UTF8
}

function Chiusa([string]$nome) {
    # Fermata apposta (fermata_<corsa>.txt): chiusa, come per la guardia.
    if (Test-Path (Join-Path $stato "fermata_$nome.txt")) { return $true }
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold)
    if ((Test-Path $ultimo) -and [bool](Get-Content $ultimo -Raw | ConvertFrom-Json).completed) { return $true }
    $file = Join-Path $stato "coda_$nome.fallimenti"
    return [bool]((Test-Path $file) -and [int](Get-Content $file -Raw) -ge $MassimoFallimenti)
}

function Occupanti {
    try { $processi = @(Get-CimInstance Win32_Process -ErrorAction Stop) }
    catch { return @("elenco dei processi non leggibile") }
    return @($processi | Where-Object { $_.CommandLine -and $_.ProcessId -ne $PID -and $_.CommandLine -match $occupanti } |
        ForEach-Object { $_.ProcessId })
}

if (-not (Test-Path (Join-Path $radice $Elenco))) { Scrivi "elenco $Elenco inesistente, esco"; exit 1 }
$altro = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match 'avvia_dopo\.ps1' -and $_.CommandLine -match [regex]::Escape($nomeElenco)
} | Select-Object -First 1
if ($altro) { exit 0 }

Scrivi "in attesa (PID $PID): $Elenco parte quando $Dopo e' chiusa e non restano code, guardie o addestramenti"
$liberi = 0
while ($liberi -lt 2) {
    Start-Sleep -Seconds ($OgniMinuti * 60)
    if ((Chiusa $Dopo) -and -not (Occupanti).Count) { $liberi += 1 } else { $liberi = 0 }
}
$argomenti = "-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco $Elenco -Worker $Worker -Fold $Fold -AttendiXpu -ValutaIfs -Riferimento $Riferimento"
Start-Process powershell -ArgumentList $argomenti -WindowStyle Hidden -WorkingDirectory $radice | Out-Null
Scrivi "condizioni soddisfatte: avviata la guardia ($argomenti)"
