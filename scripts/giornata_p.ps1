# Giornata di P: controlla gli archivi, aggiorna gli ingressi da satellite e calcola le previsioni
# quotidiane del modello congelato e, se indicato, del modello di sicurezza che gira ogni giorno accanto
# (agent/todo.md, fase A, punto 6). Scarica solo gli ingressi da satellite dei modelli che li usano e
# non riscrive previsioni gia' salvate.
#
# Uso, dalla radice del progetto, dopo l'archiviazione dell'analisi delle 00 UTC (circa 08 UTC):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\giornata_p.ps1 -Config configs\<modello_P>.yaml
#   opzioni: -ConfigSicurezza configs\<modello_sicurezza>.yaml
#            -ConfigAggiuntiva configs\<altro_modello>.yaml   gira ogni giorno dopo gli altri due, fuori
#                               da P (02/12: l'innesto INCA a 1 km accanto alla finale)
#            -Da 2026-12-01     primo giorno da calcolare (default: le emissioni degli ultimi 14 giorni
#                               senza previsione completa, non prima della prima previsione salvata
#                               del modello ne' dell'inizio di P (inizio_di_p di controlla_archivi.py:
#                               la prima emissione delle 00 UTC non prima del congelamento); senza
#                               previsioni salvate, solo oggi)
#            -OraEmissione 0    ora UTC dell'emissione, cioe' dell'ultima analisi della finestra
#            -SogliaMemoria 85  memoria impegnata massima (%) per avviare un processo Python
#
# 1. scripts\congela_p.py verifica le impronte del congelamento (configs\congelamento_p.json, se c'e'):
#    se qualcosa e' cambiato le previsioni girano lo stesso, ma la giornata esce con 1.
#    Poi scripts\controlla_archivi.py: buchi negli archivi IFS e IMERG e comandi di recupero (solo log).
#    Poi, se -Config o -ConfigSicurezza hanno fra gli ingressi i campi in quota (u/v 850-700 e q850 in
#    variables.pressure): scripts\scarica_campi_quota_ifs.py --incrementale (al piu' 30 min), con l'uscita
#    anche in %TEMP%\dwf_bench\giornata_p_quota.out/.err. Se fallisce la giornata continua: il piano
#    segna le emissioni senza campi in quota come ingressi incompleti.
# 2. scripts\controlla_archivi.py --piano: emissioni da -Da a oggi senza previsione salvata e con gli
#    ingressi archiviati; quelle con ingressi incompleti si contano nella riga di fine.
# 3. Se una config del piano accende include_nuvole_satellite o include_neve_satellite:
#    scripts\aggiorna_nuvole_meteosat.py --fino-a <ultima emissione> --giorni <arco> --scarica (al piu'
#    30 min) e scripts\scarica_neve_satellite.py --config <config> --incrementale (al piu' 60 min), con
#    l'uscita anche in %TEMP%\dwf_bench\giornata_p_<nuvole|neve>.out/.err. Un aggiornamento fallito o
#    fermato non ferma la giornata: le previsioni girano e la provenienza registra gli ingressi mancanti.
#    Se una config del piano accende include_stazioni: scripts\aggiorna_stazioni_ingresso.py --config
#    <la prima di quelle> (al piu' 20 min), stesse regole.
# 4. Per ogni emissione, prima -Config, poi -ConfigSicurezza e -ConfigAggiuntiva:
#    scripts\previsione_operativa.py --emissione <giorno>T<ora> con .venv-local (CPU).
# Prima di ogni processo Python aspetta che la memoria impegnata scenda sotto -SogliaMemoria, al piu'
# 2 h, poi si ferma. Se intanto gira l'addestramento D45 (train_model.py con la config
# h_6h_5g_inca_integrata), P ha la precedenza: lo ferma, toglie il blocco lasciato nella sua
# cartella e lo scrive nel log; riprende dall'ultimo snapshot con la sua attivita' oraria
# \dwf\addestra_inca_integrata. Nessun
# altro processo si ferma. Log in %TEMP%\dwf_bench\giornata_p.log. Esce con 1 se una previsione
# fallisce, se il piano non si calcola, se l'attesa della memoria scade o se l'emissione di oggi di
# -Config resta senza previsione per ingressi incompleti (la ritenta il giro successivo).

param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$ConfigSicurezza,
    [string]$ConfigAggiuntiva,
    [string]$Da,
    [ValidateSet('0', '6', '12', '18')][int]$OraEmissione = 0,
    [ValidateRange(1, 100)][double]$SogliaMemoria = 85
)

# Le righe di stderr di Python passano nella pipeline (2>&1) e non devono fermare lo script.
$ErrorActionPreference = 'Continue'
$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice '.venv-local\Scripts\python.exe'
$controllo = Join-Path $radice 'scripts\controlla_archivi.py'
$previsione = Join-Path $radice 'scripts\previsione_operativa.py'
$banco = Join-Path $env:TEMP 'dwf_bench'
New-Item -ItemType Directory -Force -Path $banco | Out-Null
$log = Join-Path $banco 'giornata_p.log'
$attesaMassima = New-TimeSpan -Hours 2
$aggiornaNuvole = Join-Path $radice 'scripts\aggiorna_nuvole_meteosat.py'
$aggiornaNeve = Join-Path $radice 'scripts\scarica_neve_satellite.py'
$scaricaQuota = Join-Path $radice 'scripts\scarica_campi_quota_ifs.py'
$aggiornaStazioni = Join-Path $radice 'scripts\aggiorna_stazioni_ingresso.py'
$congela = Join-Path $radice 'scripts\congela_p.py'
$manifesto = Join-Path $radice 'configs\congelamento_p.json'
# Blocco della cartella dell'addestramento D45 (fold 94 della sua config, nome del blocco di
# train_model): un arresto forzato lo lascia indietro (TogliBloccoRifinitura).
$bloccoRifinitura = Join-Path $radice 'models\h_6h_5g_inca_integrata\fold_94\.addestramento_in_corso'
$minutiNuvole = 30
$minutiNeve = 60
$minutiQuota = 30
$minutiStazioni = 20
# Disco libero minimo per gli aggiornamenti incrementali, che scrivono pochi MB (soglie degli script: 20 GB).
$minimoLiberoGb = 3
# Come il supervisore: dietro un proxy HTTPS vuole le radici di Windows (NASA, EUMETSAT).
$radiciWindows = Join-Path $banco 'windows_roots.pem'
if (-not $env:REQUESTS_CA_BUNDLE -and (Test-Path -LiteralPath $radiciWindows -PathType Leaf)) {
    $env:REQUESTS_CA_BUNDLE = $radiciWindows
}

function Scrivi([string]$Testo) {
    $riga = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $Testo
    Write-Host $riga
    [System.IO.File]::AppendAllText($log, $riga + [Environment]::NewLine)
}

function MemoriaImpegnata {
    $contatori = '\Memory\Committed Bytes', '\Memory\Commit Limit'
    $campioni = (Get-Counter -Counter $contatori -ErrorAction Stop).CounterSamples
    return 100.0 * $campioni[0].CookedValue / $campioni[1].CookedValue
}

# Processi Python dell'addestramento D45 (train_model.py con la sua config nella riga di comando,
# non test_* o altri script)
# con i loro discendenti Python nati dopo di loro (interprete dietro il lanciatore del venv, operai).
function ProcessiRifinitura {
    $tutti = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' })
    $scelti = @($tutti | Where-Object { $_.CommandLine -match '(^|[\\/\s"''])train_model\.py\s.*h_6h_5g_inca_integrata\.yaml' })
    do {
        $nuovi = @($tutti | Where-Object {
                $figlio = $_
                $scelti.ProcessId -notcontains $figlio.ProcessId -and @($scelti | Where-Object {
                        $_.ProcessId -eq $figlio.ParentProcessId -and $_.CreationDate -le $figlio.CreationDate
                    }).Count -gt 0
            })
        $scelti += $nuovi
    } while ($nuovi.Count -gt 0)
    return $scelti
}

# Testo del blocco dell'addestramento D45 ($bloccoRifinitura), $null se non c'e' o non si legge.
function TestoBloccoRifinitura {
    if (-not $bloccoRifinitura) { return $null }
    if (-not (Test-Path -LiteralPath $bloccoRifinitura -PathType Leaf)) { return $null }
    try { return [System.IO.File]::ReadAllText($bloccoRifinitura) } catch { return $null }
}

# L'arresto forzato lascia il blocco col PID morto, e se quel PID passa a un altro processo la
# ripresa oraria si rifiuta: lo toglie se e' ancora quello letto prima dell'arresto ($Testo) e il
# suo PID e' fra quelli fermati ($Fermati).
function TogliBloccoRifinitura([string]$Testo, $Fermati) {
    if (-not ($Testo -match '^\s*(\d{1,9})\b')) { return }
    $proprietario = [int]$Matches[1]
    if ($Fermati -notcontains $proprietario) {
        Scrivi ("blocco dell'addestramento D45 lasciato: il PID {0} non e' fra quelli fermati" -f $proprietario)
        return
    }
    if ((TestoBloccoRifinitura) -cne $Testo) {
        Scrivi "blocco dell'addestramento D45 cambiato dopo l'arresto: lasciato"
        return
    }
    Remove-Item -LiteralPath $bloccoRifinitura -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $bloccoRifinitura) {
        Scrivi ("blocco dell'addestramento D45 non tolto: {0}" -f $bloccoRifinitura)
    } else {
        Scrivi ("blocco dell'addestramento D45 tolto (PID {0} fermato)" -f $proprietario)
    }
}

# P ha la precedenza sull'addestramento D45: con la memoria oltre soglia lo ferma, figli per primi
# (riprende dall'ultimo snapshot con l'attivita' oraria \dwf\addestra_inca_integrata), e toglie il
# blocco che lascia (TogliBloccoRifinitura). Vero se l'ha fermato; nessun altro processo si tocca.
function FermaRifinitura([double]$Impegnata, [string]$Prima) {
    $processi = @(ProcessiRifinitura)
    if ($processi.Count -eq 0) { return $false }
    $codici = @($processi | ForEach-Object { $_.ProcessId })
    $blocco = TestoBloccoRifinitura
    Scrivi ("memoria impegnata {0:N0}% oltre {1}% prima di {2}: P ha la precedenza, fermo l'addestramento D45 (PID {3}), che riprendera' dall'ultimo snapshot con l'attivita' oraria \dwf\addestra_inca_integrata" -f $Impegnata, $SogliaMemoria, $Prima, ($codici -join ', '))
    foreach ($processo in @($processi | Sort-Object CreationDate -Descending)) {
        Stop-Process -Id $processo.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Wait-Process -Id $codici -Timeout 60 -ErrorAction SilentlyContinue
    $vivi = @(ProcessiRifinitura | Where-Object { $codici -contains $_.ProcessId })
    if ($vivi.Count -gt 0) {
        Scrivi ("addestramento D45 non fermato (PID {0} ancora vivi): attendo la memoria come sempre" -f (($vivi | ForEach-Object { $_.ProcessId }) -join ', '))
        return $false
    }
    Scrivi 'addestramento D45 fermato'
    $null = TogliBloccoRifinitura $blocco $codici
    return $true
}

# Vero appena la memoria impegnata scende sotto soglia, falso se non succede entro $attesaMassima.
# Se intanto gira l'addestramento D45 lo ferma (FermaRifinitura) e rimisura subito.
function AttendiMemoria([string]$Prima) {
    $scadenza = (Get-Date) + $attesaMassima
    $annunciata = $false
    while ($true) {
        $impegnata = MemoriaImpegnata
        if ($impegnata -lt $SogliaMemoria) { return $true }
        if (FermaRifinitura $impegnata $Prima) { continue }
        if ((Get-Date) -ge $scadenza) {
            Scrivi ("memoria impegnata {0:N0}% ancora oltre {1}% dopo 2 h: mi fermo prima di {2}" -f $impegnata, $SogliaMemoria, $Prima)
            return $false
        }
        if (-not $annunciata) {
            Scrivi ("memoria impegnata {0:N0}% oltre {1}%: attendo, al piu' 2 h, prima di {2}" -f $impegnata, $SogliaMemoria, $Prima)
            $annunciata = $true
        }
        Start-Sleep -Seconds 120
    }
}

# Esegue Python con l'uscita a schermo e nel log; le righe restano in $script:uscita.
function EseguiPython([string[]]$Argomenti) {
    $script:uscita = New-Object System.Collections.Generic.List[string]
    & $python -u @Argomenti 2>&1 | ForEach-Object {
        $riga = "$_"
        $script:uscita.Add($riga)
        Write-Host "  $riga"
        [System.IO.File]::AppendAllText($log, "  $riga" + [Environment]::NewLine)
    }
    return $LASTEXITCODE
}

function PercorsoConfig([string]$Percorso) {
    if (-not [System.IO.Path]::IsPathRooted($Percorso)) { $Percorso = Join-Path $radice $Percorso }
    if (-not (Test-Path -LiteralPath $Percorso -PathType Leaf)) { throw "config non trovata: $Percorso" }
    return (Resolve-Path -LiteralPath $Percorso).ProviderPath
}

# Vero se la config accende l'ingresso da satellite $Nome (nuvole, neve) nella sezione features.
function UsaSatellite([string]$Percorso, [string]$Nome) {
    $modello = '(?im)^\s*include_{0}_satellite\s*:\s*(true|yes|on)\s*(#.*)?$' -f $Nome
    return [System.IO.File]::ReadAllText($Percorso) -match $modello
}

# Vero se la config chiede u/v su livelli di pressione o q a 850 hPa (variables.pressure): campi
# in quota. Il controllo esatto lo fanno controlla_archivi.py e previsione_operativa.py.
function UsaQuota([string]$Percorso) {
    $modello = '(?im)^\s*-?\s*\{?\s*variable\s*:\s*[''"]?([uv]_component_of_wind\b|specific_humidity[''"]?\s*,\s*level\s*:\s*850\b)'
    return [System.IO.File]::ReadAllText($Percorso) -match $modello
}

# Vero se la config accende le stazioni in tempo reale come ingresso (features.include_stazioni).
function UsaStazioni([string]$Percorso) {
    return [System.IO.File]::ReadAllText($Percorso) -match '(?im)^\s*include_stazioni(_puntuali)?\s*:\s*(true|yes|on)\s*(#.*)?$'
}

# Argomenti dell'aggiornamento delle nuvole: le finestre dalla prima all'ultima emissione delle voci.
function ArgomentiNuvole($Voci) {
    $emissioni = @($Voci | ForEach-Object { $_.Emissione } | Sort-Object -Unique)
    $formato = "yyyy-MM-dd'T'HH"
    $cultura = [System.Globalization.CultureInfo]::InvariantCulture
    $prima = [datetime]::ParseExact($emissioni[0], $formato, $cultura)
    $ultima = [datetime]::ParseExact($emissioni[-1], $formato, $cultura)
    $giorni = [int][math]::Ceiling(($ultima - $prima).TotalDays)
    return @($aggiornaNuvole, '--fino-a', $emissioni[-1], '--giorni', "$giorni", '--scarica')
}

# Esegue Python al piu' $Minuti minuti, poi lo ferma; l'uscita va a schermo e nel log a processo
# finito. Restituisce il codice d'uscita; $script:scaduto dice se e' stato fermato.
function EseguiPythonEntro([string[]]$Argomenti, [double]$Minuti, [string]$Nome) {
    $fileUscita = Join-Path $banco ('giornata_p_{0}.out' -f $Nome)
    $fileErrori = Join-Path $banco ('giornata_p_{0}.err' -f $Nome)
    # Start-Process unisce gli argomenti con spazi: quelli con spazi vanno fra virgolette.
    $comando = (@('-u') + $Argomenti | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }) -join ' '
    $processo = Start-Process -FilePath $python -ArgumentList $comando -WorkingDirectory $radice -NoNewWindow `
        -PassThru -RedirectStandardOutput $fileUscita -RedirectStandardError $fileErrori
    # Senza leggere l'handle prima della fine, PowerShell 5.1 lascia vuoto ExitCode.
    $null = $processo.Handle
    $script:scaduto = $false
    if (-not $processo.WaitForExit([int]($Minuti * 60000))) {
        $script:scaduto = $true
        # Il python del venv e' un lanciatore: l'interprete vero e' suo figlio, si ferma per primo.
        Get-CimInstance Win32_Process -Filter ('ParentProcessId={0}' -f $processo.Id) |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Stop-Process -Id $processo.Id -Force -ErrorAction SilentlyContinue
        $processo.WaitForExit()
    }
    foreach ($file in @($fileUscita, $fileErrori)) {
        if (-not (Test-Path -LiteralPath $file)) { continue }
        # Lettura condivisa: un figlio appena fermato puo' tenere aperto il file ancora un attimo.
        $flusso = [System.IO.File]::Open($file, 'Open', 'Read', 'ReadWrite')
        try { $contenuto = (New-Object System.IO.StreamReader($flusso)).ReadToEnd() }
        finally { $flusso.Dispose() }
        if (-not $contenuto.Trim()) { continue }
        foreach ($testo in ($contenuto.TrimEnd() -split '\r?\n')) {
            Write-Host "  $testo"
            [System.IO.File]::AppendAllText($log, "  $testo" + [Environment]::NewLine)
        }
    }
    return $processo.ExitCode
}

function RegistraAggiornamento([string]$Cosa, $Codice, [double]$Minuti,
    [string]$Seguito = 'le previsioni girano lo stesso e registrano gli ingressi mancanti') {
    if ($script:scaduto) { Scrivi ("{0}: fermato dopo {1} min; {2}" -f $Cosa, $Minuti, $Seguito) }
    elseif ($Codice -eq 0) { Scrivi ("{0}: completo" -f $Cosa) }
    else { Scrivi ("{0}: uscita {1} (mancanti o errore, dettagli sopra); {2}" -f $Cosa, $Codice, $Seguito) }
}

# Vero quando nessun download dei campi in quota e' in corso (il supervisore ne lancia uno ogni 6 ore
# e scrive lo stesso manifest); falso se dopo $minutiQuota minuti e' ancora vivo.
function AttendiDownloadQuota {
    $scadenza = (Get-Date).AddMinutes($minutiQuota)
    while ($true) {
        $vivo = Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'scarica_campi_quota_ifs\.py' }
        if (-not $vivo) { return $true }
        if ((Get-Date) -ge $scadenza) { return $false }
        Start-Sleep -Seconds 30
    }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "manca $python" }
$configurazioni = @(PercorsoConfig $Config)
if ($ConfigSicurezza) { $configurazioni += PercorsoConfig $ConfigSicurezza }
if ($ConfigAggiuntiva) { $configurazioni += PercorsoConfig $ConfigAggiuntiva }
Scrivi ("giornata P, emissioni alle {0:D2} UTC: {1}" -f $OraEmissione, ($configurazioni -join ', '))

$fermata = $false
$impronteCambiate = $false
$piano = @()
$conIngressiIncompleti = 0
$oggiIncompleta = $null
$calcolate = 0
$fallite = 0

if (AttendiMemoria 'il controllo degli archivi') {
    if (Test-Path -LiteralPath $manifesto) {
        $blasPrima = $env:OPENBLAS_NUM_THREADS
        $env:OPENBLAS_NUM_THREADS = '1'
        $codice = EseguiPython -Argomenti @($congela)
        $env:OPENBLAS_NUM_THREADS = $blasPrima
        if ($codice -ne 0) {
            $impronteCambiate = $true
            Scrivi 'ATTENZIONE: impronte del congelamento cambiate (dettagli sopra): le previsioni di oggi non sono del modello congelato'
        }
    }
    $codice = EseguiPython -Argomenti @($controllo)
    if ($codice -eq 0) { Scrivi 'controllo archivi: nessun buco oltre la latenza normale' }
    else { Scrivi "controllo archivi: uscita $codice (buchi o errore, dettagli sopra)" }
} else { $fermata = $true }

# Campi in quota delle config che li usano, prima del piano che li controlla: un download fallito o
# fermato non ferma la giornata.
$conQuota = @($configurazioni | Where-Object { UsaQuota $_ })
if (-not $fermata -and $conQuota.Count -gt 0) {
    if (-not (AttendiDownloadQuota)) {
        Scrivi ("download dei campi in quota del supervisore ancora in corso dopo {0} min: il piano usa l'archivio com'e'" -f $minutiQuota)
    } elseif (AttendiMemoria 'il download dei campi in quota IFS') {
        # Lavoro di rete: senza questo numpy impegnerebbe centinaia di MB di buffer OpenBLAS.
        $blasPrima = $env:OPENBLAS_NUM_THREADS
        $env:OPENBLAS_NUM_THREADS = '1'
        $codice = EseguiPythonEntro -Argomenti @($scaricaQuota, '--incrementale', '--min-libero-gb', "$minimoLiberoGb") -Minuti $minutiQuota -Nome 'quota'
        $env:OPENBLAS_NUM_THREADS = $blasPrima
        RegistraAggiornamento 'download dei campi in quota IFS' $codice $minutiQuota 'le emissioni senza campi in quota restano fuori dal piano (ingressi incompleti)'
    } else { $fermata = $true }
}

if (-not $fermata) {
    if (AttendiMemoria 'il piano delle emissioni') {
        $argomenti = @($controllo, '--piano') + $configurazioni + @('--ora-emissione', "$OraEmissione")
        if ($Da) { $argomenti += @('--prima-emissione', $Da) }
        $codice = EseguiPython -Argomenti $argomenti
        if ($codice -eq 0) {
            foreach ($riga in $script:uscita) {
                if ($riga -match '^DA_CALCOLARE (\d+) (\d{4}-\d{2}-\d{2}T\d{2})$') {
                    $piano += [pscustomobject]@{ Config = $configurazioni[[int]$Matches[1]]; Emissione = $Matches[2] }
                } elseif ($riga -match '^INCOMPLETA (\d+) (\d{4}-\d{2}-\d{2}T\d{2})( oggi)?$') {
                    $conIngressiIncompleti++
                    if ([int]$Matches[1] -eq 0 -and $Matches[3]) {
                        $oggiIncompleta = '{0} di {1}' -f $Matches[2], [System.IO.Path]::GetFileNameWithoutExtension($configurazioni[0])
                    }
                }
            }
            Scrivi ("{0} previsioni da calcolare" -f $piano.Count)
            if ($oggiIncompleta) {
                Scrivi "ATTENZIONE: emissione di oggi $oggiIncompleta non calcolata: ingressi incompleti (dettagli sopra); la ritenta il giro successivo"
            }
        } else {
            Scrivi "piano delle emissioni fallito (uscita $codice): nessuna previsione"
            $fermata = $true
        }
    } else { $fermata = $true }
}

# Ingressi da satellite dei modelli del piano che li usano: un aggiornamento fallito non ferma nulla.
$conNuvole = @($piano | Where-Object { UsaSatellite $_.Config 'nuvole' })
$conNeve = @($piano | Where-Object { UsaSatellite $_.Config 'neve' })
if (-not $fermata -and $conNuvole.Count -gt 0) {
    if (AttendiMemoria "l'aggiornamento delle nuvole Meteosat") {
        $codice = EseguiPythonEntro -Argomenti (ArgomentiNuvole $conNuvole) -Minuti $minutiNuvole -Nome 'nuvole'
        RegistraAggiornamento 'aggiornamento delle nuvole Meteosat' $codice $minutiNuvole
    } else { $fermata = $true }
}
if (-not $fermata -and $conNeve.Count -gt 0) {
    if (AttendiMemoria "l'aggiornamento della neve da satellite") {
        $argomenti = @($aggiornaNeve, '--config', $conNeve[0].Config, '--incrementale', '--min-free-gb', "$minimoLiberoGb")
        $codice = EseguiPythonEntro -Argomenti $argomenti -Minuti $minutiNeve -Nome 'neve'
        RegistraAggiornamento 'aggiornamento della neve da satellite' $codice $minutiNeve
    } else { $fermata = $true }
}
$conStazioni = @($piano | Where-Object { UsaStazioni $_.Config })
if (-not $fermata -and $conStazioni.Count -gt 0) {
    if (AttendiMemoria "l'aggiornamento delle stazioni") {
        # Lavoro di rete: come per i campi in quota, OpenBLAS a un thread.
        $blasPrima = $env:OPENBLAS_NUM_THREADS
        $env:OPENBLAS_NUM_THREADS = '1'
        $codice = EseguiPythonEntro -Argomenti @($aggiornaStazioni, '--config', $conStazioni[0].Config) -Minuti $minutiStazioni -Nome 'stazioni'
        $env:OPENBLAS_NUM_THREADS = $blasPrima
        RegistraAggiornamento "aggiornamento delle stazioni d'ingresso" $codice $minutiStazioni
    } else { $fermata = $true }
}

foreach ($voce in $piano) {
    if ($fermata) { break }
    if (-not (AttendiMemoria ("la previsione {0} di {1}" -f $voce.Emissione, $voce.Config))) { $fermata = $true; break }
    Scrivi ("previsione {0} UTC con {1}" -f $voce.Emissione, $voce.Config)
    $codice = EseguiPython -Argomenti @($previsione, '--config', $voce.Config, '--emissione', $voce.Emissione)
    if ($codice -eq 0) { $calcolate++ }
    else {
        $fallite++
        Scrivi ("previsione {0} con {1} fallita (uscita {2})" -f $voce.Emissione, $voce.Config, $codice)
    }
}

$nonTentate = $piano.Count - $calcolate - $fallite
$coda = if ($fermata) { ', giornata fermata' } else { '' }
if ($impronteCambiate) { $coda += ', impronte del congelamento cambiate' }
if ($oggiIncompleta) { $coda += ", emissione di oggi $oggiIncompleta non calcolata" }
Scrivi ("fine: {0} previsioni calcolate, {1} fallite, {2} non tentate, {3} con ingressi incompleti{4}" -f $calcolate, $fallite, $nonTentate, $conIngressiIncompleti, $coda)
if ($fermata -or $fallite -gt 0 -or $impronteCambiate -or $oggiIncompleta) { exit 1 }
exit 0
