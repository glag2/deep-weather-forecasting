# Precedenza al browser sulla rete: quando Chrome scarica, i download Python del progetto si
# sospendono; quando Chrome resta quieto per -QuieteSecondi, riprendono. Nessun tetto di velocita':
# Python usa tutta la linea finche' Chrome non la chiede.
#
# L'attivita' di Chrome si misura sui byte di I/O (lettura + altro, cioe' i socket) dei suoi processi
# "network service", letti da Win32_Process ogni -IntervalloSecondi. Si sospendono solo i processi
# Python con uno script di download del progetto nella riga di comando, e si riprendono solo quelli
# sospesi da qui. I PID sospesi stanno in ztemp\log\precedenza_sospesi.txt: un avvio successivo li
# riprende per primi (anche dopo una chiusura forzata).
#
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\precedenza_browser.ps1
#      [-SogliaKBs 64] [-QuieteSecondi 15] [-IntervalloSecondi 2] [-SoloRiprendi]

param(
    [double]$SogliaKBs = 64,
    [int]$QuieteSecondi = 15,
    [double]$IntervalloSecondi = 2,
    [switch]$SoloRiprendi
)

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
try {
    while ($true) {
        $ora = Get-Date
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
        $kbs = $byte / 1KB / $IntervalloSecondi
        if ($kbs -ge $SogliaKBs) {
            $ultimaAttivita = $ora
            $nuovi = 0
            Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                Where-Object { $_.CommandLine -match $firmaDownload -and -not $sospesi.ContainsKey([int]$_.ProcessId) } |
                ForEach-Object {
                    if (Set-Sospensione $_.ProcessId $true) {
                        $sospesi[[int]$_.ProcessId] = $_.CreationDate.ToString('o')
                        $nuovi++
                    }
                }
            if ($nuovi -gt 0) {
                Save-Sospesi
                Write-Registro ("Chrome a {0:N0} KB/s: sospesi {1} processi (in tutto {2})" -f $kbs, $nuovi, $sospesi.Count)
            }
        } elseif ($sospesi.Count -gt 0 -and ($ora - $ultimaAttivita).TotalSeconds -ge $QuieteSecondi) {
            Resume-Tutti ("Chrome quieto da {0} s" -f $QuieteSecondi)
        }
        Start-Sleep -Milliseconds ([int]($IntervalloSecondi * 1000))
    }
} finally {
    Resume-Tutti 'uscita'
    $mutex.ReleaseMutex()
}
