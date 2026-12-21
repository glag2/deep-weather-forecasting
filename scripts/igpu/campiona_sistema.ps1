# Ogni 5 s, finche' vive il processo <Bersaglio>: RAM disponibile, lista modificata, compressione della
# memoria, memoria condivisa della iGPU (tutti gli adattatori), residente/privata del processo. CSV in <Uscita>.
param([int]$Bersaglio, [string]$Uscita)
$inv = [Globalization.CultureInfo]::InvariantCulture
"ora,disponibile,libera_zero,modificata,compressione,igpu_condivisa,proc_residente,proc_privata" | Out-File $Uscita -Encoding ascii
while ($true) {
    $radice = Get-Process -Id $Bersaglio -ErrorAction SilentlyContinue
    if (-not $radice) { break }
    # python.exe del venv e' un lanciatore: la memoria sta nel figlio.
    $figli = Get-CimInstance Win32_Process -Filter "ParentProcessId=$Bersaglio" | ForEach-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
    $proc = [pscustomobject]@{
        WorkingSet64 = (@($radice) + @($figli) | Measure-Object WorkingSet64 -Sum).Sum
        PrivateMemorySize64 = (@($radice) + @($figli) | Measure-Object PrivateMemorySize64 -Sum).Sum
    }
    $m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory
    $gpu = (Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object SharedUsage -Sum).Sum
    $comp = (Get-Process 'Memory Compression' -ErrorAction SilentlyContinue).WorkingSet64
    [string]::Format($inv, "{0},{1:F2},{2:F2},{3:F2},{4:F2},{5:F2},{6:F2},{7:F2}", (Get-Date -Format HH:mm:ss),
        ($m.AvailableBytes / 1GB), ($m.FreeAndZeroPageListBytes / 1GB), ($m.ModifiedPageListBytes / 1GB),
        ($comp / 1GB), ($gpu / 1GB), ($proc.WorkingSet64 / 1GB), ($proc.PrivateMemorySize64 / 1GB)) |
        Out-File $Uscita -Append -Encoding ascii
    Start-Sleep -Seconds 5
}
