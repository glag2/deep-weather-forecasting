# Coda delle corse sulla XPU, nell'ordine di scripts\coda_prove.txt.
#
# Una corsa finita si salta, una interrotta riprende (le rifiniture ricominciano da capo),
# una che fallisce non ferma le successive e dopo 2 fallimenti non si ritenta piu'. Dopo ogni
# corsa riuscita, prima della successiva, la valutazione per quota contro T0 sulla CPU. Quando ogni
# corsa e' finita o abbandonata scrive `coda_finita.flag` con l'elenco servito: il supervisore
# rilancia la coda se l'elenco cambia.
#
# Di solito la lancia `scripts\supervisore.ps1 -ConCoda`; a mano:
#   powershell -ExecutionPolicy Bypass -File scripts\coda_prove.ps1
# Due code in parallelo, una per terminale, ciascuna col proprio elenco: -Elenco scripts\coda_a.txt
# (log anche in %TEMP%\dwf_bench\coda_a.log, letto dal quadro del supervisore) e -Worker 2.
# Rilanciare lo stesso comando riprende da dove si era fermata.
# -AttendiXpu: prima di ogni addestramento aspetta la XPU libera (catena della ricerca, code con un
# altro elenco partite prima o al lavoro, addestramenti, misura delle norme: fra due code in attesa
# passa la piu' vecchia). -ValutaIfs: dopo la valutazione di una corsa
# anche quella con ingressi IFS contro il riferimento, come la catena. Coda di D ed E (todo A15):
#   Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_de.txt -Worker 2 -AttendiXpu -ValutaIfs' -WindowStyle Hidden

param(
    [int]$Fold = 94,
    [int]$MassimoFallimenti = 2,
    [string]$Riferimento = "h_6h_prova_base40",
    [string]$Elenco = "",
    [int]$Worker = 4,
    [int]$RipreseMemoria = 6,
    [double]$SogliaMemoria = 85,
    [switch]$AttendiXpu,
    [switch]$ValutaIfs
)

$radice = Split-Path -Parent $PSScriptRoot
# numpy con OpenBLAS a 22 thread impegna ~0,7 GB per processo (misura del 03/11): ne basta uno.
$env:OPENBLAS_NUM_THREADS = "1"
$python = Join-Path $radice ".venv-xpu\Scripts\python.exe"
$pythonCpu = Join-Path $radice ".venv-local\Scripts\python.exe"
$banco = Join-Path $env:TEMP "dwf_bench"
$stato = Join-Path $banco "supervisore"
New-Item -ItemType Directory -Force -Path $stato | Out-Null
$elencoPredefinito = Join-Path $PSScriptRoot "coda_prove.txt"
if (-not $Elenco) { $Elenco = $elencoPredefinito }
$Elenco = (Resolve-Path $Elenco).Path
# La coda del supervisore scrive gia' su coda_prove.log tramite cmd: un secondo scrittore no.
$logCoda = if ($Elenco -ne $elencoPredefinito) {
    Join-Path $banco ([IO.Path]::GetFileNameWithoutExtension($Elenco) + ".log")
} else { $null }
$esiti = @()
$daRifare = 0
# Errori di una corsa fatta cadere dalla memoria del PC, non dalla corsa (27-29/10; Level Zero e XPU 03/11).
$firmaMemoria = 'MemoryError|bad allocation|error code: <1455>|not enough memory|Unable to allocate|OUT_OF_HOST_MEMORY|out of memory|built for 1 devices'

function Scrivi([string]$testo) {
    Write-Host $testo
    if ($logCoda) { Add-Content -Path $logCoda -Value $testo -Encoding UTF8 }
}

function MemoriaImpegnata {
    $campioni = (Get-Counter '\Memory\Committed Bytes', '\Memory\Commit Limit').CounterSamples.CookedValue
    return 100 * $campioni[0] / $campioni[1]
}

function AttendiMemoria {
    # Al piu' un'ora, poi si riprova comunque.
    $limite = (Get-Date).AddHours(1)
    while ((MemoriaImpegnata) -gt $SogliaMemoria -and (Get-Date) -lt $limite) { Start-Sleep -Seconds 120 }
}

function ElencoDi([string]$riga) {
    # Elenco di una coda dalla sua riga di comando; senza -Elenco e' coda_prove.txt.
    if ($riga -match '-Elenco[:\s]+(?:"(?<valore>[^"]+)"|''(?<valore>[^'']+)''|(?<valore>[^\s"''<>|]+))') {
        return ($Matches.valore -split '[\\/]')[-1]
    }
    return "coda_prove.txt"
}

function MotiviXpu {
    # Si guarda prima di lanciare un addestramento: nessuno di questi processi e' nostro. Un'altra coda
    # conta se e' partita prima di questa (passa la piu' vecchia) o se ha un lavoro Python vivo: una piu'
    # giovane che aspetta soltanto non conta, altrimenti due code in attesa si bloccano a vicenda.
    $nostro = ($Elenco -split '[\\/]')[-1]
    try { $processi = @(Get-CimInstance Win32_Process -ErrorAction Stop) }
    catch { return @("elenco dei processi non leggibile") }
    $questaCoda = $processi | Where-Object { $_.ProcessId -eq $PID } | Select-Object -First 1
    $motivi = @()
    foreach ($processo in @($processi | Where-Object { $_.CommandLine -and $_.ProcessId -ne $PID })) {
        $riga = $processo.CommandLine
        if ($riga -match 'scripts[\\/]ricerca_perdita\.py') {
            $motivi += "catena della ricerca"
        } elseif ($riga -match 'coda_prove\.ps1') {
            $altro = ElencoDi $riga
            if ($altro -eq $nostro) { continue }
            $piuVecchia = -not $questaCoda -or $processo.CreationDate -lt $questaCoda.CreationDate -or
                ($processo.CreationDate -eq $questaCoda.CreationDate -and $processo.ProcessId -lt $PID)
            # Addestramento, media o valutazione della coda; un PID riciclato non fa da padre.
            $alLavoro = [bool]($processi | Where-Object {
                $_.ParentProcessId -eq $processo.ProcessId -and $_.CreationDate -ge $processo.CreationDate -and
                $_.CommandLine -match '\.py\b' } | Select-Object -First 1)
            if ($piuVecchia -or $alLavoro) { $motivi += "coda $altro" }
        } elseif ($riga -match '(train_model|rifinisci_modello|rifinisci_corse_ifs|misura_norme_perdita)\.py') {
            $motivi += $Matches[0]
        }
    }
    return @($motivi | Sort-Object -Unique)
}

function AttendiXpuLibera([string]$nome) {
    # Due controlli liberi di fila a 120 s: la catena lancia la coda di C poco prima di uscire.
    $liberi = 0
    $inAttesa = $false
    while ($liberi -lt 2) {
        $motivi = @(MotiviXpu)
        if ($motivi.Count) {
            if (-not $inAttesa) {
                Scrivi "   $nome in attesa della XPU libera dal $(Get-Date -Format 'dd/MM HH:mm') (controllo ogni 5 min): $($motivi -join ', ')"
            }
            $inAttesa = $true
            $liberi = 0
            Start-Sleep -Seconds 300
        } else {
            $liberi += 1
            if ($liberi -lt 2) { Start-Sleep -Seconds 120 }
        }
    }
    if ($inAttesa) { Scrivi "   XPU libera il $(Get-Date -Format 'dd/MM HH:mm'): parte $nome" }
}

function Prove {
    return @(Get-Content $Elenco | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") })
}

function CorsaViva([string]$nome) {
    # Solo la config dopo --config: un'estensione ha anche quella della sorgente in --estendi-da.
    $firma = "(train_model|rifinisci_modello)\.py.*--config\s+\S*" + [regex]::Escape("$nome.yaml")
    return [bool](Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $firma } | Select-Object -First 1)
}

function Completata([string]$nome) {
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold)
    if (-not (Test-Path $ultimo)) { return $false }
    return [bool](Get-Content $ultimo -Raw | ConvertFrom-Json).completed
}

function EpocaSalvata([string]$nome) {
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold)
    if (-not (Test-Path $ultimo)) { return -1 }
    return [int](Get-Content $ultimo -Raw | ConvertFrom-Json).epoch
}

function SegnoValutazione([string]$prefisso, [object[]]$argomenti) {
    # Segno di successo di un confronto preciso: argomenti dell'evaluator (config in ordine, fold, split,
    # ingressi), impronta dei pesi del fold di ogni config e versione delle metriche. Nel nome del file
    # va un'impronta dell'identita', nella prima riga l'identita' intera. I vecchi valuta_<nome>.ok e
    # valuta_ifs_<nome>.ok hanno solo una data, non il confronto: non valgono, la valutazione si rifa'.
    $evaluator = Join-Path $radice "scripts\valuta_per_quota.py"
    $metriche = (Select-String -Path $evaluator -Pattern '^VERSIONE_METRICHE\s*=' | Select-Object -First 1).Line
    if (-not $metriche) { $metriche = (Get-FileHash $evaluator).Hash }
    $testi = @($argomenti | ForEach-Object { "$_" })
    $pesi = @()
    for ($indice = 0; $indice -lt $testi.Count - 1; $indice++) {
        if ($testi[$indice] -ne "--config") { continue }
        # configs\<nome>.yaml ha i pesi in models\<nome>; la config della media sta nella cartella dei suoi.
        $cartella = if ($testi[$indice + 1] -match '[\\/]config\.yaml$') { Split-Path $testi[$indice + 1] -Parent } else {
            Join-Path $radice ("models\" + [IO.Path]::GetFileNameWithoutExtension($testi[$indice + 1])) }
        $pesiFold = Join-Path $cartella ("fold_{0:D2}\weights.npz" -f $Fold)
        $pesi += $(if (Test-Path $pesiFold) { (Get-FileHash $pesiFold).Hash } else { "assente" })
    }
    $identita = [ordered]@{ argomenti = $testi; pesi = $pesi; metriche = $metriche } | ConvertTo-Json -Compress
    $byte = [Text.Encoding]::UTF8.GetBytes($identita)
    $impronta = (Get-FileHash -InputStream ([IO.MemoryStream]::new($byte))).Hash.Substring(0, 16)
    $percorso = Join-Path $stato ("{0}_fold{1:D2}_{2}.ok" -f $prefisso, $Fold, $impronta)
    $fatto = (Test-Path $percorso) -and ((Get-Content $percorso -TotalCount 1) -ceq $identita)
    return [pscustomobject]@{ Percorso = $percorso; Identita = $identita; Fatto = $fatto }
}

function Valuta([string]$nome, [bool]$rifinitura) {
    # In fila, non in parallelo: accanto all'addestramento la RAM (31 GB) finisce (16/10).
    $configs = @("--config", "configs\$Riferimento.yaml")
    if ($rifinitura) {
        $configs += @("--config", "configs\$nome.yaml", "--ingressi-ifs")
    } elseif ($nome -ne $Riferimento) {
        $configs += @("--config", "configs\$nome.yaml")
    }
    $media = Join-Path $radice "models\$($nome)_media\config.yaml"
    # media_pesi_epoche.py scrive la media di un fold: entra solo se c'e' per il fold della coda.
    $pesiMedia = Join-Path $radice ("models\$($nome)_media\fold_{0:D2}\weights.npz" -f $Fold)
    if (-not $rifinitura -and (Test-Path $pesiMedia)) { $configs += @("--config", $media) }
    $configs += @("--fold", $Fold, "--split", "val")
    $segno = SegnoValutazione "valuta_$nome" $configs
    if ($segno.Fatto) { return }
    $log = Join-Path $banco "valuta_$nome.log"
    Scrivi "   valutazione di $nome sulla CPU (log $log)"
    Push-Location $radice
    & $pythonCpu -u scripts\valuta_per_quota.py @configs --threads 4 *>> $log
    $codice = $LASTEXITCODE
    Pop-Location
    if ($codice -eq 0) { Set-Content -Path $segno.Percorso -Value $segno.Identita, (Get-Date -Format s) }
}

function ValutaConIngressiIfs([string]$nome, [bool]$rifinitura) {
    # Come la catena (ifs_evaluation_command in ricerca_perdita.py): stesso comando, col fold della coda,
    # e stesso log; il segno e' per confronto (SegnoValutazione), quello della catena qui non vale.
    if (-not $ValutaIfs -or $rifinitura -or $nome -eq $Riferimento) { return }
    $configs = @("--config", "configs\$Riferimento.yaml", "--config", "configs\$nome.yaml", "--ingressi-ifs",
                 "--fold", $Fold, "--split", "val")
    $segno = SegnoValutazione "valuta_ifs_$nome" $configs
    if ($segno.Fatto) { return }
    $log = Join-Path $banco "valuta_ifs_$nome.log"
    Scrivi "   valutazione con ingressi IFS di $nome contro $Riferimento sulla CPU (log $log)"
    Push-Location $radice
    & $pythonCpu -u scripts\valuta_per_quota.py @configs --threads 4 *>> $log
    $codice = $LASTEXITCODE
    Pop-Location
    if ($codice -eq 0) { Set-Content -Path $segno.Percorso -Value $segno.Identita, (Get-Date -Format s) }
}

$servite = Prove
foreach ($nome in $servite) {
    $config = Join-Path $radice "configs\$nome.yaml"
    if (-not (Test-Path $config)) {
        Scrivi "== ${nome}: config assente, salto"
        $esiti += "$nome config assente"
        continue
    }
    $rifinitura = [bool](Select-String -Path $config -Pattern '^rifinitura:' -Quiet)
    $fileFallimenti = Join-Path $stato "coda_$nome.fallimenti"
    $fallimenti = 0
    if (Test-Path $fileFallimenti) { $fallimenti = [int](Get-Content $fileFallimenti -Raw) }
    if (CorsaViva $nome) {
        Scrivi "== $nome gia' in corso in un altro processo: attendo che finisca"
        while (CorsaViva $nome) { Start-Sleep -Seconds 300 }
    }
    if (Completata $nome) {
        Scrivi "== $nome gia' finita, salto"
        $esiti += "$nome finita"
        Valuta $nome $rifinitura
        ValutaConIngressiIfs $nome $rifinitura
        continue
    }
    if ($fallimenti -ge $MassimoFallimenti) {
        Scrivi "== $nome abbandonata dopo $fallimenti fallimenti (cancellare $fileFallimenti per ritentare)"
        $esiti += "$nome abbandonata"
        continue
    }
    # Percorso relativo nella riga di comando: con gli spazi di OneDrive il quadro non lo leggerebbe.
    $relativo = "configs\$nome.yaml"
    $ripresa = 0
    $epocaPrima = EpocaSalvata $nome
    while ($true) {
        if ($AttendiXpu) { AttendiXpuLibera $nome }
        if ($rifinitura) {
            $argomenti = @("-u", "scripts\rifinisci_modello.py", "--config", $relativo, "--fold", $Fold,
                           "--device", "xpu", "--num-workers", $Worker)
        } else {
            $argomenti = @("-u", "scripts\train_model.py", "--config", $relativo, "--fold", $Fold,
                           "--device", "xpu", "--num-workers", $Worker)
            if (Test-Path (Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $Fold))) {
                $argomenti += "--resume"
            }
        }
        Scrivi "== $nome $(Get-Date -Format 'dd/MM HH:mm') $($argomenti -join ' ')"
        $uscita = New-Object System.Collections.Generic.List[string]
        Push-Location $radice
        & $python @argomenti 2>&1 | ForEach-Object { $riga = "$_"; Scrivi $riga; $uscita.Add($riga) }
        $codice = $LASTEXITCODE
        Pop-Location
        $ultime = ($uscita | Select-Object -Last 80) -join "`n"
        # Codice negativo = processo abbattuto dal sistema (es. 0xC0000005 il 29/10, con la memoria al limite).
        $ripetibile = ($ultime -match $firmaMemoria) -or ($codice -lt 0)
        # Contano solo le cadute di fila senza un'epoca nuova salvata: chi avanza non e' in un ciclo.
        $epocaOra = EpocaSalvata $nome
        if ($epocaOra -gt $epocaPrima) { $ripresa = 0 }
        $epocaPrima = $epocaOra
        if ($codice -eq 0 -or $ripresa -ge $RipreseMemoria -or -not $ripetibile) { break }
        $ripresa += 1
        Scrivi "   $nome caduta (uscita $codice, memoria esaurita o crash del processo; $ripresa di fila su $RipreseMemoria, epoca salvata $epocaOra): riparte quando la memoria impegnata scende sotto il $SogliaMemoria%"
        AttendiMemoria
    }
    $esiti += "$nome uscita $codice"
    if ($codice -eq 0) {
        if (-not $rifinitura) {
            Push-Location $radice
            & $python scripts\media_pesi_epoche.py --config $config --fold $Fold 2>&1 | ForEach-Object { Scrivi "$_" }
            Pop-Location
        }
        Valuta $nome $rifinitura
        ValutaConIngressiIfs $nome $rifinitura
    } else {
        Set-Content -Path $fileFallimenti -Value ($fallimenti + 1)
        $daRifare += 1
    }
}

Scrivi ""
Scrivi "== Riepilogo $(Get-Date -Format 'dd/MM HH:mm')"
$esiti | ForEach-Object { Scrivi "  $_" }
if ($daRifare -eq 0 -and $Elenco -eq $elencoPredefinito) {
    Set-Content -Path (Join-Path $stato "coda_finita.flag") -Value ($servite -join ",")
}
