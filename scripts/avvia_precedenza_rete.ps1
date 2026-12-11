# Da includere con il punto (". scripts\avvia_precedenza_rete.ps1") prima di lanciare i download:
# avvia, se non gia' attivo, il controllore scripts\precedenza_rete.py e imposta nella sessione
# PYTHONPATH e DWF_PRECEDENZA_RETE, cosi' ogni processo Python figlio cede la banda al browser
# in modo dinamico (vedi scripts\avvio_rete\dwf_ritmo_rete.py). Stato e log in ztemp.

$radicePrecedenza = Split-Path -Parent $PSScriptRoot
$statoPrecedenza = Join-Path $radicePrecedenza 'ztemp\rete\stato.json'
$cartellaAvvioRete = Join-Path $radicePrecedenza 'scripts\avvio_rete'

$attivo = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'precedenza_rete\.py' }
if (-not $attivo) {
    New-Item -ItemType Directory -Force (Split-Path -Parent $statoPrecedenza) | Out-Null
    # Il controllore non deve rallentare se stesso: niente variabile nel suo ambiente.
    $variabileSalvata = $env:DWF_PRECEDENZA_RETE
    $env:DWF_PRECEDENZA_RETE = $null
    Start-Process -FilePath (Join-Path $radicePrecedenza '.venv\Scripts\python.exe') `
        -ArgumentList @('scripts\precedenza_rete.py', '--stato', $statoPrecedenza) `
        -WorkingDirectory $radicePrecedenza -WindowStyle Hidden `
        -RedirectStandardError (Join-Path $radicePrecedenza 'ztemp\log\precedenza_rete.err') | Out-Null
    $env:DWF_PRECEDENZA_RETE = $variabileSalvata
}

$percorsi = @($cartellaAvvioRete)
if ($env:PYTHONPATH) { $percorsi += $env:PYTHONPATH -split ';' | Where-Object { $_ -and $_ -ne $cartellaAvvioRete } }
$env:PYTHONPATH = $percorsi -join ';'
$env:DWF_PRECEDENZA_RETE = $statoPrecedenza
