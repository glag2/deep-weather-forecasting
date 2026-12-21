# Sorveglianza notturna di A27, indipendente dalla sessione che l'ha avviata. Ogni minuto:
# - addestramento vivo ma senza avanzamento da <MinutiBlocco> min: lo termina (il lanciatore riprende);
# - lanciatore chiuso, corsa non finita e nessun addestramento vivo: riavvia il lanciatore;
# - chiede a Windows di non sospendere il sistema finche' gira (SetThreadExecutionState, nessuna
#   impostazione cambiata).
# Con il file ztemp\log\a27_FERMA non riavvia nulla ed esce. Registro in ztemp\log\a27_sorveglianza.log.
param(
    [string]$Config = 'configs\h_6h_5g_grezzi_globale.yaml',
    [string]$Cartella = 'models\h_6h_5g_grezzi_globale',
    [string]$Nome = 'a27_addestramento',
    [string]$Fold = '94',
    [int]$MinutiBlocco = 20
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $repo
$nomeConfig = [IO.Path]::GetFileNameWithoutExtension($Config)
New-Item -ItemType Directory -Force (Join-Path $repo 'ztemp\log') | Out-Null
$registro = Join-Path $repo 'ztemp\log\a27_sorveglianza.log'
$battito = Join-Path $repo 'ztemp\log\a27_sorveglianza.battito'
$ferma = Join-Path $repo 'ztemp\log\a27_FERMA'
$logLanciatore = Join-Path $repo "ztemp\log\$Nome.log"
$filePid = Join-Path $repo "ztemp\log\$Nome.pid"
$fileAvanzamento = Join-Path $repo "$Cartella\fold_$Fold\avanzamento.json"
$lanciatore = Join-Path $PSScriptRoot 'addestramento.ps1'

Add-Type -Namespace Sorveglianza -Name Energia -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
'@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED: niente sospensione per inattivita', lo schermo puo' spegnersi.
$null = [Sorveglianza.Energia]::SetThreadExecutionState([uint32]2147483649)

function Write-Registro([string]$testo) {
    "$(Get-Date -Format s) $testo" | Out-File $registro -Append -Encoding utf8
}

function Get-Addestramenti {
    # Processi python dell'involucro (lanciatore del venv e figlio vero) su questa configurazione.
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like '*addestra_xpu_con_tetto*' -or $_.CommandLine -like "*train_model.py*$nomeConfig*" })
}

Write-Registro "sorveglianza avviata (pid $PID, blocco dopo $MinutiBlocco min)"
while ($true) {
    if (Test-Path $ferma) { Write-Registro 'trovato a27_FERMA: esco senza riavviare nulla'; break }
    (Get-Date -Format s) | Out-File $battito -Encoding ascii
    $ultimaRiga = if (Test-Path $logLanciatore) { @(Get-Content $logLanciatore -Encoding utf8)[-1] } else { '' }
    if ($ultimaRiga -match 'uscito con 0$') { Write-Registro 'addestramento finito (uscita 0): esco'; break }

    $pidLanciatore = if (Test-Path $filePid) { [int](Get-Content $filePid -TotalCount 1) } else { 0 }
    $lanciatoreVivo = [bool]($pidLanciatore -and (Get-Process -Id $pidLanciatore -ErrorAction SilentlyContinue))
    $vivi = Get-Addestramenti

    if ($vivi.Count) {
        $avvio = ($vivi | Sort-Object CreationDate | Select-Object -First 1).CreationDate
        $ultimo = if (Test-Path $fileAvanzamento) { (Get-Item $fileAvanzamento).LastWriteTime } else { $avvio }
        $riferimento = if ($ultimo -gt $avvio) { $ultimo } else { $avvio }
        $fermo = ((Get-Date) - $riferimento).TotalMinutes
        if ($fermo -gt $MinutiBlocco) {
            Write-Registro ("addestramento senza avanzamento da {0:N0} min: lo termino (pid {1})" -f $fermo, (($vivi | ForEach-Object ProcessId) -join ','))
            $vivi | Sort-Object CreationDate -Descending | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
        }
    } elseif (-not $lanciatoreVivo) {
        Write-Registro "lanciatore chiuso, corsa non finita: lo riavvio (ultima riga: $ultimaRiga)"
        Start-Process powershell -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$lanciatore`"",
            '-Config', $Config, '-Cartella', $Cartella, '-Nome', $Nome, '-Fold', $Fold) `
            -WorkingDirectory $repo -WindowStyle Minimized | Out-Null
        Start-Sleep -Seconds 60  # il tempo di scrivere il nuovo pid
    }
    Start-Sleep -Seconds 60
}
$null = [Sorveglianza.Energia]::SetThreadExecutionState([uint32]2147483648)
