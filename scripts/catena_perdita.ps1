# Catena della prova C (todo A14): aspetta la coda satellite, valuta A e B con ingressi IFS sulla CPU,
# misura le norme dei termini di perdita, cerca termine e peso sulla validazione
# (scripts\ricerca_perdita.py) e, se c'e' un vincitore, lancia la prova C con
# coda_prove.ps1 -Elenco scripts\coda_loss.txt.
#
# Parte staccata (chiudere il terminale non la ferma) e a priorita' bassa: il processo torna a
# priorita' normale solo per le fasi sulla XPU, come le corse della coda. Un solo comando,
# rilanciabile in qualunque momento e dopo ogni riavvio del PC: riprende da dove era (le corse
# finite non si ripetono). Stato in logs\ricerca_perdita_h.json, log in
# %TEMP%\dwf_bench\ricerca_perdita.log (uscita e errori in ricerca_perdita.out.log / .err.log).
#   cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\catena_perdita.ps1
# Per ripetere le corse fallite (anche quelle del primo giro) e riprendere una ricerca finita senza
# vincitore (rifiutato se c'e' gia' un vincitore):
#   cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\catena_perdita.ps1 -RiprovaFallite
# Per provare senza lanciare nulla: .venv-local\Scripts\python.exe scripts\ricerca_perdita.py --a-secco

param([switch]$RiprovaFallite)

$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice ".venv-local\Scripts\python.exe"
$banco = Join-Path $env:TEMP "dwf_bench"
New-Item -ItemType Directory -Force -Path $banco | Out-Null

$viva = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'scripts\\ricerca_perdita\.py' } | Select-Object -First 1
if ($viva) {
    Write-Host "La catena e' gia' attiva (PID $($viva.ProcessId)): esco."
    exit 0
}

# Il processo si abbassa da solo la priorita' (--catena); queste variabili le eredita.
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$argomenti = @("-u", "scripts\ricerca_perdita.py", "--catena")
if ($RiprovaFallite) { $argomenti += "--riprova-fallite" }
$processo = Start-Process -FilePath $python -ArgumentList $argomenti `
    -WorkingDirectory $radice -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $banco "ricerca_perdita.out.log") `
    -RedirectStandardError (Join-Path $banco "ricerca_perdita.err.log")
Write-Host "Catena avviata (PID $($processo.Id)). Log: $(Join-Path $banco 'ricerca_perdita.log')"
