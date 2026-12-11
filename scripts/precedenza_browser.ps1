# Precedenza al browser sulla rete: quando Chrome scarica, i download Python del progetto gli cedono
# la linea; quando Chrome resta quieto per -QuieteSecondi, se la riprendono a piena velocita'.
# Nessun tetto fisso: fuori da quei momenti Python usa tutta la linea.
#
# L'attivita' di Chrome si misura sui byte di I/O (lettura + altro, cioe' i socket) dei suoi processi
# "network service", letti da Win32_Process. Con Chrome attivo i download restano sospesi (default,
# -QuotaPython 0): un'intermittenza breve non basta, perche' i buffer di ricezione dei socket (MB per
# connessione con l'auto-tuning di Windows) continuano a incassare dati durante la pausa e il server
# non rallenta. Con -QuotaPython fra 0 e 1 i download vanno a intermittenza su cicli di -CicloMs (piu'
# lunghi sono, piu' l'intermittenza morde). Le connessioni sospese a lungo possono scadere: gli script
# le riprovano. Fascia a pieno carico opzionale, in cui Chrome non conta: -NotteDa e -NotteA (ore).
# Si toccano solo i processi Python con uno script di download del progetto nella riga di comando.
# I PID controllati stanno in ztemp\log\precedenza_sospesi.txt: un avvio successivo li riprende per
# primi (anche dopo una chiusura forzata).
#
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\precedenza_browser.ps1
#      [-SogliaKBs 64] [-QuieteSecondi 15] [-QuotaPython 0] [-CicloMs 10000]
#      [-NotteDa 23 -NotteA 9] [-SoloRiprendi]

param(
    [double]$SogliaKBs = 64,
    [int]$QuieteSecondi = 15,
    [double]$IntervalloSecondi = 1,
    [double]$QuotaPython = 0,
    [int]$CicloMs = 10000,
    [int]$NotteDa = -1,
    [int]$NotteA = -1,
    [switch]$SoloRiprendi
)
if ($QuotaPython -lt 0 -or $QuotaPython -ge 1 -or $CicloMs -lt 200) {
    throw '-QuotaPython fra 0 (incluso) e 1 (escluso), -CicloMs almeno 200'
}

function Test-Notte([datetime]$istante) {
    if ($NotteDa -lt 0 -or $NotteA -lt 0) { return $false }
    $ora = $istante.Hour
    if ($NotteDa -gt $NotteA) { return $ora -ge $NotteDa -or $ora -lt $NotteA }
    return $ora -ge $NotteDa -and $ora -lt $NotteA
}

$radice = Split-Path -Parent $PSScriptRoot
$cartellaLog = Join-Path $radice 'ztemp\log'
New-Item -ItemType Directory -Force -Path $cartellaLog | Out-Null
$logFile = Join-Path $cartellaLog 'precedenza_browser.log'
$fileSospesi = Join-Path $cartellaLog 'precedenza_sospesi.txt'
$firmaDownload = 'scripts\\(scarica_|aggiorna_accumulo|aggiorna_nuvole|aggiorna_stazioni|archivio_operativo|raccogli_operativo)|riprendi_job_cds'

Add-Type -Namespace Dwf -Name Processi -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern System.IntPtr OpenProcess(uint accesso, bool eredita, uint pid);
[DllImport("kernel32.dll")]
public static extern bool CloseHandle(System.IntPtr maniglia);
[DllImport("ntdll.dll")]
public static extern int NtSuspendProcess(System.IntPtr maniglia);
[DllImport("ntdll.dll")]
public static extern int NtResumeProcess(System.IntPtr maniglia);
'@

function Write-Registro([string]$testo) {
    Add-Content -Encoding utf8 $logFile "$(Get-Date -Format s) $testo"
}

function Set-Sospensione([int]$id, [bool]$sospendi) {
    $maniglia = [Dwf.Processi]::OpenProcess(0x0800, $false, [uint32]$id)  # PROCESS_SUSPEND_RESUME
    if ($maniglia -eq [IntPtr]::Zero) { return $false }
    try {
        $stato = if ($sospendi) { [Dwf.Processi]::NtSuspendProcess($maniglia) } else { [Dwf.Processi]::NtResumeProcess($maniglia) }
        return $stato -eq 0
    } finally {
        [Dwf.Processi]::CloseHandle($maniglia) | Out-Null
    }
}

# PID -> istante di avvio: un PID riusato da un altro processo dopo la fine del nostro non si tocca.
$sospesi = @{}

function Save-Sospesi {
    # WriteAllLines svuota il file anche senza righe (Set-Content da una pipeline vuota non lo tocca).
    [System.IO.File]::WriteAllLines($fileSospesi, [string[]]@($sospesi.GetEnumerator() | ForEach-Object { "$($_.Key) $($_.Value)" }))
}

function Resume-Tutti([string]$motivo) {
    if ($sospesi.Count -eq 0) { return }
    $vivi = @{}
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object { $vivi[[int]$_.ProcessId] = $_.CreationDate.ToString('o') }
    $ripresi = 0
    foreach ($voce in @($sospesi.GetEnumerator())) {
        if ($vivi[[int]$voce.Key] -eq $voce.Value -and (Set-Sospensione $voce.Key $false)) { $ripresi++ }
    }
    $sospesi.Clear()
    Save-Sospesi
    Write-Registro "ripresi $ripresi processi ($motivo)"
}

# Avanzi di un giro precedente chiuso senza riprendere.
if (Test-Path $fileSospesi) {
    foreach ($riga in Get-Content $fileSospesi) {
        $parti = $riga -split ' ', 2
        if ($parti.Count -eq 2) { $sospesi[[int]$parti[0]] = $parti[1] }
    }
    Resume-Tutti 'avanzi di un avvio precedente'
}
if ($SoloRiprendi) { return }

$mutex = New-Object System.Threading.Mutex($false, 'Local\dwf_precedenza_browser')
try { $acquisito = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $acquisito = $true }
if (-not $acquisito) { Write-Host "Gia' attivo: esco."; return }

Write-Registro "avvio: soglia $SogliaKBs KB/s, quiete $QuieteSecondi s, intervallo $IntervalloSecondi s"
$precedenti = @{}
$ultimaAttivita = [datetime]::MinValue
$ultimaMisura = Get-Date
$limitato = $false
$attivoMs = [int]($CicloMs * $QuotaPython)
try {
    while ($true) {
        $ora = Get-Date
        $secondi = [Math]::Max(0.1, ($ora - $ultimaMisura).TotalSeconds)
        $ultimaMisura = $ora
        $byte = 0.0
        $correnti = @{}
        Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" |
            Where-Object { $_.CommandLine -match 'network\.mojom\.NetworkService' } |
            ForEach-Object {
                $totale = [double]$_.ReadTransferCount + [double]$_.OtherTransferCount
                $correnti[[int]$_.ProcessId] = $totale
                if ($precedenti.ContainsKey([int]$_.ProcessId)) {
                    $byte += [Math]::Max(0, $totale - $precedenti[[int]$_.ProcessId])
                }
            }
        $precedenti = $correnti
        $kbs = $byte / 1KB / $secondi
        if (Test-Notte $ora) {
            if ($limitato) {
                $limitato = $false
                Resume-Tutti 'notte: pieno carico'
            }
            Start-Sleep -Milliseconds ([int]($IntervalloSecondi * 1000))
            continue
        }
        if ($kbs -ge $SogliaKBs) {
            $ultimaAttivita = $ora
            if (-not $limitato) {
                $limitato = $true
                Write-Registro ("Chrome a {0:N0} KB/s: download attivi al {1:P0} del tempo" -f $kbs, $QuotaPython)
            }
        } elseif ($limitato -and ($ora - $ultimaAttivita).TotalSeconds -ge $QuieteSecondi) {
            $limitato = $false
            Resume-Tutti ("Chrome quieto da {0} s, piena velocita'" -f $QuieteSecondi)
        }
        if (-not $limitato) {
            Start-Sleep -Milliseconds ([int]($IntervalloSecondi * 1000))
            continue
        }
        # Un ciclo: download attivi per $attivoMs, fermi per il resto. A finestra TCP chiusa il server
        # rallenta, quindi la banda dei download scende circa in proporzione, senza interromperli.
        # La misura di Chrome e l'elenco dei processi (centinaia di ms) cadono nella fase di pausa:
        # i download restano sospesi dalla fine del ciclo prima e la pausa si accorcia di altrettanto.
        $cambiati = $false
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match $firmaDownload -and -not $sospesi.ContainsKey([int]$_.ProcessId) } |
            ForEach-Object {
                if (Set-Sospensione $_.ProcessId $true) {
                    $sospesi[[int]$_.ProcessId] = $_.CreationDate.ToString('o'); $cambiati = $true
                }
            }
        if ($cambiati) { Save-Sospesi }
        if ($attivoMs -le 0) {
            # Cessione completa: restano sospesi; al giro dopo si rimisura Chrome e si cercano
            # download nuovi.
            Start-Sleep -Milliseconds ([int]($IntervalloSecondi * 1000))
            continue
        }
        $speso = ((Get-Date) - $ora).TotalMilliseconds
        Start-Sleep -Milliseconds ([int][Math]::Max(0, $CicloMs - $attivoMs - $speso))
        foreach ($id in @($sospesi.Keys)) { Set-Sospensione $id $false | Out-Null }
        Start-Sleep -Milliseconds $attivoMs
        foreach ($id in @($sospesi.Keys)) {
            if (-not (Set-Sospensione $id $true)) { $sospesi.Remove($id); Save-Sospesi }
        }
    }
} finally {
    Resume-Tutti 'uscita'
    $mutex.ReleaseMutex()
}
