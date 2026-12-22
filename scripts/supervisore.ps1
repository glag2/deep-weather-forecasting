# Supervisore: tiene vive le raccolte 24/7 e lancia i lavori periodici; la coda delle prove solo
# con -ConCoda (di norma le code girano a mano, una per terminale: vedi coda_prove.ps1).
#
# Un solo comando, rilanciabile in qualunque momento (anche dopo un riavvio):
#   cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\supervisore.ps1
# Ogni giro (5 min) controlla i processi dalla riga di comando e riavvia quelli caduti; i
# lavori sono staccati, quindi chiudere questo terminale non li ferma. Un secondo supervisore
# non parte. Log dei lavori in %TEMP%\dwf_bench, stato in %TEMP%\dwf_bench\supervisore.
# Avvio automatico all'accesso a Windows: aggiungere -InstallaAvvioAutomatico (una volta).
# Solo il quadro dello stato, senza avviare nulla (anche col supervisore attivo): -Quadro;
# con -Quadro -Segui si ridisegna ogni 30 s in un terminale dedicato, con barre di avanzamento e in
# fondo il verdetto (tutto ok / torna in chat / problema), ripetuto nel titolo della finestra:
#   cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\supervisore.ps1 -Quadro -Segui
# Per ogni corsa (fold compreso) la validazione delle ultime epoche da latest\training_state.json e
# le voci della perdita che la spostano rispetto all'epoca migliore. Una corsa fermata apposta per
# riprenderla dopo si segna con %TEMP%\dwf_bench\supervisore\pausa_<corsa>_<fold>.txt (prima riga:
# epoca salvata, poi il motivo): finche' resta a quell'epoca il quadro la mostra in pausa.

param(
    [int]$IntervalloMinuti = 5,
    [switch]$UnGiro,
    [switch]$Quadro,
    [switch]$Segui,
    [int]$OgniSecondi = 30,
    [switch]$ConCoda,
    [switch]$InstallaAvvioAutomatico,
    [switch]$RimuoviAvvioAutomatico
)

$radice = Split-Path -Parent $PSScriptRoot
$banco = Join-Path $env:TEMP "dwf_bench"
$stato = Join-Path $banco "supervisore"
New-Item -ItemType Directory -Force -Path $stato | Out-Null
$pythonCpu = Join-Path $radice ".venv-local\Scripts\python.exe"
$nomeAttivita = "dwf_supervisore"

if ($InstallaAvvioAutomatico) {
    $azione = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $radice `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    $innesco = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    Register-ScheduledTask -TaskName $nomeAttivita -Action $azione -Trigger $innesco -Force `
        -Description "deep-weather-forecasting: raccolte 24/7 e coda delle prove" | Out-Null
    Write-Host "Attivita' '$nomeAttivita' registrata: il supervisore parte a ogni accesso."
    return
}
if ($RimuoviAvvioAutomatico) {
    Unregister-ScheduledTask -TaskName $nomeAttivita -Confirm:$false
    Write-Host "Attivita' '$nomeAttivita' rimossa."
    return
}

if (-not $Quadro) {
    $mutex = New-Object System.Threading.Mutex($false, "Local\dwf_supervisore")
    try { $acquisito = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $acquisito = $true }
    if (-not $acquisito) {
        Write-Host "Un supervisore e' gia' attivo su questo PC: esco."
        exit 0
    }
}

$passiStep = (1..28 | ForEach-Object { $_ * 6 }) -join " "

# Sempre vivi: si riavviano se cadono.
$servizi = @(
    @{ Nome = "analisi IFS"; Firma = "raccogli_operativo\.py --max-attempts";
       Argomenti = "scripts\raccogli_operativo.py --max-attempts 4"; Log = "raccogli_operativo.out.log" },
    @{ Nome = "step IFS"; Firma = "raccogli_operativo\.py --root datasets\\operational_forecast_steps";
       Argomenti = "scripts\raccogli_operativo.py --root datasets\operational_forecast_steps --hours 0 12 --steps $passiStep --fields t2m tcc u10 v10 tp sf --interval-minutes 30 --max-attempts 4";
       Log = "raccogli_step_ifs.out.log" },
    # Dal ricongelamento di P: i 6 campi della griglia globale (todo A27) delle stesse analisi, u e v
    # a 250 e 500 hPa, z a 250 e 850, in un archivio a parte che scripts\costruisci_ifs_globale.py
    # legge senza riscaricarli.
    @{ Nome = "analisi IFS globali"; Firma = "raccogli_operativo\.py --root datasets\\operational_archive_globale";
       Argomenti = "scripts\raccogli_operativo.py --root datasets\operational_archive_globale --fields u250 v250 z250 u500 v500 z850 --max-attempts 4";
       Log = "raccogli_globale.out.log" }
)

# Si rieseguono a intervalli; il successo si registra solo con uscita 0. Meteotrentino ogni
# giorno perche' il servizio senza chiave tiene solo le ultime 168 h delle stazioni; le altre
# reti tengono lo storico online, quindi basta una volta a settimana.
$periodici = @(
    @{ Nome = "Meteotrentino"; Firma = "scarica_meteotrentino\.py"; Ore = 24;
       Argomenti = "scripts\scarica_meteotrentino.py"; Log = "meteotrentino.log" },
    # Tutta la rete dal 14/11: con piu' di 2 esportazioni insieme il server ARPAV ne rifiuta alcune.
    @{ Nome = "ARPAV"; Firma = "scarica_stazioni_arpav\.py"; Ore = 168;
       Argomenti = "scripts\scarica_stazioni_arpav.py --aggiorna --paralleli 2"; Log = "stazioni_arpav.log" },
    # Le stazioni ARPAV sono ingressi di H dal 14/11 e l'API in tempo reale tiene ~2,5 giorni:
    # ogni 6 ore l'archivio datasets\stazioni\arpav\tempo_reale si allunga senza buchi.
    @{ Nome = "ARPAV tempo reale"; Firma = "scarica_arpav_tempo_reale\.py"; Ore = 6;
       Argomenti = "scripts\scarica_arpav_tempo_reale.py"; Log = "arpav_tempo_reale.log" },
    @{ Nome = "MeteoSvizzera"; Firma = "scarica_stazioni_meteoswiss\.py"; Ore = 168;
       Argomenti = "scripts\scarica_stazioni_meteoswiss.py --aggiorna"; Log = "stazioni_meteoswiss.log" },
    @{ Nome = "DWD"; Firma = "scarica_stazioni_dwd\.py"; Ore = 168;
       Argomenti = "scripts\scarica_stazioni_dwd.py --aggiorna"; Log = "stazioni_dwd.log" },
    @{ Nome = "GeoSphere"; Firma = "scarica_stazioni_geosphere\.py"; Ore = 168;
       Argomenti = "scripts\scarica_stazioni_geosphere.py"; Log = "stazioni_geosphere.log" },
    @{ Nome = "Bolzano"; Firma = "scarica_stazioni_bolzano\.py"; Ore = 168;
       Argomenti = "scripts\scarica_stazioni_bolzano.py"; Log = "stazioni_bolzano.log" },
    # Allunga lo store fino a oggi; gli slot non ancora pubblicati (~15 h) si ritentano dopo.
    # Un giro scrive pochi MB: con 30 GB IMERG era fermo dall'08/11, col disco a 15 GB; con 8 GB dal
    # 02/12 sera, col disco a 3,9 GB. Ora 3 GB come la giornata di P (decisione dell'autore, 03/12).
    @{ Nome = "IMERG recente"; Firma = "scarica_imerg\.py"; Ore = 6; DopoImerg = $true;
       Argomenti = "scripts\scarica_imerg.py --config configs\h_6h_base.yaml --from 2002-01-01 --to {oggi} --min-free-gb 3";
       Log = "imerg_recente.log" },
    # Analisi IFS archiviate -> store nel formato di H, per rifinitura e verifica.
    @{ Nome = "Conversione IFS"; Firma = "converti_archivio_ifs\.py"; Ore = 6;
       Argomenti = "scripts\converti_archivio_ifs.py"; Log = "converti_ifs.log" },
    # Campi IFS in quota (u/v 850-700, q850): se nessuno li raccoglie l'archivio resta indietro e la
    # giornata di P (30 min di download) non recupera le 21 analisi della finestra.
    @{ Nome = "Quota IFS"; Firma = "scarica_campi_quota_ifs\.py"; Ore = 6;
       Argomenti = "scripts\scarica_campi_quota_ifs.py --incrementale --min-libero-gb 3"; Log = "quota_ifs.log" }
)

$imerg = @{ Nome = "IMERG"; Firma = "scarica_imerg\.py"; Log = "imerg.log";
            Argomenti = "scripts\scarica_imerg.py --config configs\h_6h_base.yaml --from 2002-01-01 --to 2026-10-10" }

# Catene che preparano i dati di una corsa e poi ne lanciano la guardia: finche' sono vive la coda e'
# in arrivo. Nel log ogni passo scrive "[hh:mm:ss] == <passo>" all'inizio e "<passo>: uscita N" alla fine.
$preparazioni = @(
    @{ Nome = "preparazione A23"; Firma = "catena_tutte\.ps1"; Log = "catena_tutte.log";
       Elenco = "coda_5g_stazioni_punti.txt"; Inizio = "attesa della fine degli scarichi";
       Passi = @("ARPAV file mancanti", "tempo reale ARPAV", "store per stazione", "store recente", "pre-volo") }
)
$flagImerg = Join-Path $stato "imerg_fatto.flag"
$flagCoda = Join-Path $stato "coda_finita.flag"
$logCoda = Join-Path $banco "coda_prove.log"
$foldCoda = 94
$ultimoAvvio = @{}

# Lavori lunghi che scrivono "fatti/totale ... in X min": se ne stima la fine; oltre `Silenzio`
# minuti senza righe nuove il lavoro e' probabilmente bloccato.
$lunghi = @(
    @{ Nome = "neve satellite"; Firma = "scarica_neve_satellite\.py"; Log = "neve_satellite.log"; Silenzio = 15;
       Inizio = '^(\d+) giorni da scaricare su (\d+)'; Controllo = "controllo_neve_satellite.log";
       Avanzamento = '^(\d+)/(\d+) giorni in ([\d.]+) min, errori (\d+)'; Fine = '^scritti \d+, errori \d+' }
)

# Fine di P (contratto, D7; FINE_P di verifica_p.py) e giornata di P pianificata (docs/OPERATIVITA.md,
# sezione 5); l'inizio di P viene dal manifesto del congelamento (InizioDiP).
$manifestoCongelamento = Join-Path $radice "configs\congelamento_p.json"
$fineP = [datetime]::new(2027, 4, 30)
$cartellaAttivitaP = "\dwf\"
$nomeAttivitaP = "giornata_p"
$cartellaPrevisioni = Join-Path $radice "datasets\previsioni"
# Catene lanciate in chat che portano avanti piu' passi da sole: se ne mostra l'ultima riga del log
# finche' sono vive e per un giorno dopo; ferme prima di scrivere "catena finita" sono un problema.
$catene = @(
    @{ Nome = "estensione della finale"; Firma = "catena_estesa\.ps1"; Log = "catena_estesa.log" }
)
# Rifinitura D41 (scripts\rifinisci_corse_ifs.py, fuori dalle code): si mostra come le altre corse;
# senza --config nella riga di comando lo script usa questa config.
$configRifinituraIfs = "h_6h_5g_innesto_corse_ifs.yaml"
$fineCorse = @{}
$corseMostrate = @{}
$segnali = @{}
$titoli = @()
$prossimoAppuntamento = $null
$livello = ""
$macchina = @{}

function Scrivi([string]$testo) {
    Write-Host "[$(Get-Date -Format 'dd/MM HH:mm')] $testo"
}

function Avvia([string]$nome, [string]$riga, [string]$flagSuccesso) {
    # Tramite cmd per accodare l'output al log e scrivere il flag solo con uscita 0.
    if ($flagSuccesso) { $riga = "$riga && echo ok> `"$flagSuccesso`"" }
    Start-Process -FilePath "cmd.exe" -ArgumentList "/d /s /c `"$riga`"" `
        -WorkingDirectory $radice -WindowStyle Hidden | Out-Null
    $script:ultimoAvvio[$nome] = [datetime]::UtcNow
    Scrivi "avviato: $nome"
}

function RigaPython([hashtable]$lavoro) {
    $argomenti = $lavoro.Argomenti.Replace("{oggi}", [datetime]::UtcNow.ToString("yyyy-MM-dd"))
    return "`"$pythonCpu`" -u $argomenti >> `"$(Join-Path $banco $lavoro.Log)`" 2>&1"
}

function Vivo($processi, [string]$firma) {
    return [bool]($processi | Where-Object { $_.CommandLine -match $firma } | Select-Object -First 1)
}

function AppenaAvviato([string]$nome, [int]$minuti) {
    # Evita di rilanciare a raffica un lavoro che cade subito.
    return $ultimoAvvio.ContainsKey($nome) -and ([datetime]::UtcNow - $ultimoAvvio[$nome]).TotalMinutes -lt $minuti
}

function UltimaRiga([string]$percorso, [string]$filtro) {
    if (-not (Test-Path $percorso)) { return "" }
    $riga = Get-Content $percorso -Tail 200 | Where-Object { $_ -match $filtro } | Select-Object -Last 1
    if ($riga) { return $riga.Trim() } else { return "" }
}

function FermoPerDisco([string]$percorso) {
    # Rifiuto o arresto per disco nell'ultimo giro di uno scarico con soglia, dalle ultime righe non rientrate
    # del log (scarica_imerg.py, scarica_campi_quota_ifs.py); l'ora e' quella dell'ultima scrittura del log.
    if (-not (Test-Path $percorso)) { return $null }
    $righe = @(Get-Content $percorso -Tail 60 | Where-Object { $_ -match '^\S' })
    if (-not $righe.Count) { return $null }
    $quando = "{0:dd/MM HH:mm}" -f (Get-Item $percorso).LastWriteTime
    if ($righe[-1] -match '^Meno di ([\d.]+) GB liberi') { return "rifiutato per disco il ${quando}: meno di $($Matches[1]) GB liberi" }
    if ($righe[-1] -match '^FERMO: disco libero ([\d.]+) GB < ([\d.]+) GB') {
        return "fermato per disco il ${quando}: $($Matches[1]) GB liberi, soglia $($Matches[2]) GB"
    }
    if ($righe[-1] -match '^scritti \d+, errori \d+' -and $righe.Count -ge 2 -and $righe[-2] -match '^fermo: meno di ([\d.]+) GB liberi') {
        return "fermato per disco il ${quando}: meno di $($Matches[1]) GB liberi"
    }
    return $null
}

function ElencoCoda([string]$percorso = (Join-Path $PSScriptRoot "coda_prove.txt")) {
    if (-not (Test-Path $percorso)) { return @() }
    return @(Get-Content $percorso |
        ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith("#") })
}

function CodaServita {
    # Il flag della coda contiene l'elenco servito: se coda_prove.txt cambia, si riparte.
    if (-not (Test-Path $flagCoda)) { return $false }
    return (Get-Content $flagCoda -Raw).Trim() -eq ((ElencoCoda) -join ",")
}

function Testo([string]$testo, [string]$colore) {
    if ($colore) { Write-Host $testo -NoNewline -ForegroundColor $colore } else { Write-Host $testo -NoNewline }
}

function Riga([string]$etichetta, [string]$testo, [string]$colore) {
    Testo ("  {0,-10}" -f $etichetta) "DarkCyan"
    Testo $testo $colore
    Write-Host ""
}

function Durata([double]$secondi) {
    $minuti = [int][math]::Round($secondi / 60)
    if ($minuti -lt 100) { return "$minuti min" }
    if ($minuti -lt 2880) { return "{0}h{1:D2}" -f [int][math]::Floor($minuti / 60), ($minuti % 60) }
    return "{0}g {1}h" -f [int][math]::Floor($minuti / 1440), [int][math]::Floor(($minuti % 1440) / 60)
}

function Barra([double]$frazione) {
    $frazione = [math]::Min(1.0, [math]::Max(0.0, $frazione))
    $piene = [int][math]::Floor($frazione * 30)
    return "[{0}{1}] {2,3}%" -f ([string][char]0x2588 * $piene), ([string][char]0x2591 * (30 - $piene)), [int][math]::Floor(100 * $frazione)
}

function Prossimo([datetime]$quando) {
    if ($quando -le (Get-Date)) { return "al prossimo giro del supervisore" }
    return "{0:dd/MM HH:mm} (tra {1})" -f $quando, (Durata ($quando - (Get-Date)).TotalSeconds)
}

# Ogni sezione segnala problemi, appuntamenti e avvisi: il verdetto in fondo li riassume.
function Segnala([string]$tipo, [string]$testo) {
    $script:segnali[$tipo] += @($testo)
}

function Numero($valore, [string]$formato) {
    if ($null -eq $valore) { return "-" }
    return ([double]$valore).ToString($formato)
}

function NomeBreve([string]$nome) {
    return $nome -replace '^h_6h_(prova_)?', ''
}

function ValoreConfig([string]$config, [string]$chiave) {
    if (-not (Test-Path $config)) { return $null }
    $trovato = Select-String -Path $config -Pattern "^\s*${chiave}:\s*(\d+)" | Select-Object -First 1
    if ($trovato) { return [int]$trovato.Matches[0].Groups[1].Value }
    return $null
}

function Fermata([string]$nome) {
    # Corsa fermata a mano di proposito: il file contiene data e motivo.
    return Test-Path (Join-Path $script:stato "fermata_$nome.txt")
}

function Completata([string]$nome, [int]$fold = $foldCoda) {
    if (Fermata $nome) { return $true }
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $fold)
    if (-not (Test-Path $ultimo)) { return $false }
    return [bool](Get-Content $ultimo -Raw | ConvertFrom-Json).completed
}

function AvanzamentoEpoca([string]$nome, [int]$epoca, [int]$fold = $foldCoda) {
    # Batch fatti nell'epoca in corso: train.py riscrive avanzamento.json a ogni fase e ogni ~20 s.
    $file = Join-Path $radice ("models\$nome\fold_{0:D2}\avanzamento.json" -f $fold)
    if (-not (Test-Path $file) -or ((Get-Date) - (Get-Item $file).LastWriteTime).TotalMinutes -gt 5) { return $null }
    try { $dati = Get-Content $file -Raw | ConvertFrom-Json } catch { return $null }
    if ([int]$dati.epoca -ne $epoca) { return $null }
    $totali = @($dati.fasi | ForEach-Object { [int]$_.totale })
    $fatti = [int]$dati.fatti
    for ($fase = 0; $fase -lt [int]$dati.indice_fase; $fase++) { $fatti += $totali[$fase] }
    return [pscustomobject]@{
        Frazione = $fatti / [math]::Max(1, ($totali | Measure-Object -Sum).Sum)
        Testo = "{0} {1}/{2} (fase {3} di {4})" -f $dati.fase, $dati.fatti, $dati.totale, ([int]$dati.indice_fase + 1), $totali.Count
    }
}

function SecondiConLaPausaP($storia, [int]$epoche, [double]$durata, [double]$inCorso, [datetime]$adesso = [datetime]::UtcNow) {
    # Rifinitura D41 (rifinisci_corse_ifs.py): prima di ogni epoca esce se adesso piu' la piu' lunga
    # delle ultime 5 piu' 30 min tocca le 09:00-10:30 UTC; il lanciatore orario la riprende alle 10:35.
    if ($epoche -le 0) { return 0 }
    $misurate = @($storia | Where-Object { [int]$_.epoch -ge 1 } | Select-Object -Last 5 | ForEach-Object { [double]$_.seconds })
    $attesa = if ($misurate.Count) { ($misurate | Measure-Object -Maximum).Maximum + 1800 } else { 5400 }
    $quando = $adesso.AddSeconds([math]::Max(0.0, $durata - $inCorso))
    for ($epoca = 1; $epoca -lt $epoche; $epoca++) {
        $fineAttesa = $quando.AddSeconds($attesa)
        for ($giorno = $quando.Date.AddDays(-1); $giorno -le $fineAttesa.Date; $giorno = $giorno.AddDays(1)) {
            if ($quando -lt $giorno.AddHours(10.5) -and $fineAttesa -gt $giorno.AddHours(9)) {
                $quando = $giorno.AddMinutes(635)
                break
            }
        }
        $quando = $quando.AddSeconds($durata)
    }
    return ($quando - $adesso).TotalSeconds
}

function FoldDi([string]$riga) {
    if ($riga -match '--fold\s+(\d+)') { return [int]$Matches[1] }
    return $foldCoda
}

function EpocaSalvata([string]$nome, [int]$fold) {
    $ultimo = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\metadata.json" -f $fold)
    if (-not (Test-Path $ultimo)) { return -1 }
    try { return [int](Get-Content $ultimo -Raw | ConvertFrom-Json).epoch } catch { return -1 }
}

function MotivoPausa([string]$nome, [int]$fold) {
    # Vale finche' la corsa resta all'epoca scritta nella prima riga: dopo una ripresa si ignora.
    $file = Join-Path $script:stato ("pausa_{0}_{1}.txt" -f $nome, $fold)
    if (-not (Test-Path $file)) { return $null }
    $righe = @(Get-Content $file)
    if (-not $righe.Count -or $righe[0].Trim() -notmatch '^\d+$' -or [int]$righe[0].Trim() -ne (EpocaSalvata $nome $fold)) { return $null }
    return (@($righe | Select-Object -Skip 1) -join " ").Trim()
}

function CorsaViva($processi, [string]$config, [int]$fold) {
    # Solo la config dopo --config: un'estensione ha anche quella della sorgente in --estendi-da.
    $foglia = Split-Path $config -Leaf
    $firma = "(train_model|rifinisci_modello|rifinisci_corse_ifs)\.py.*--config\s+\S*" + [regex]::Escape($foglia)
    if ($foglia -eq $configRifinituraIfs) { $firma += "|rifinisci_corse_ifs\.py(?!.*--config)" }
    # Con --cartella rifinisci_corse_ifs.py scrive altrove: e' una prova, non la corsa.
    return [bool]($processi | Where-Object {
        $_.CommandLine -match $firma -and ($_.CommandLine -notmatch '--fold' -or $_.CommandLine -match "--fold\s+$fold\b") -and
        $_.CommandLine -notmatch 'rifinisci_corse_ifs\.py.*--cartella\s'
    } | Select-Object -First 1)
}

function LeggiStatoCorsa([string]$nome, [int]$fold) {
    # Riscritto a fine epoca: cronologia completa (anche prima delle riprese) ed epoca migliore.
    $file = Join-Path $radice ("models\$nome\fold_{0:D2}\latest\training_state.json" -f $fold)
    if (-not (Test-Path $file)) { return $null }
    try { return Get-Content $file -Raw | ConvertFrom-Json } catch { return $null }
}

function TestoConfig([string]$config, [string]$chiave) {
    if (-not (Test-Path $config)) { return $null }
    $trovato = Select-String -Path $config -Pattern "^\s*${chiave}:\s*([^#\s]+)" | Select-Object -First 1
    if ($trovato) { return $trovato.Matches[0].Groups[1].Value }
    return $null
}

function PesiPerdita([string]$config) {
    $pesi = @{ gaussian = 1.0; precip_occurrence = 1.0; precip_amount = 1.0; snow_fraction = 1.0; snow_thresholds = 1.0 }
    foreach ($chiave in @($pesi.Keys)) {
        $valore = TestoConfig $config $chiave
        if ($valore) { $pesi[$chiave] = [double]::Parse($valore, [Globalization.CultureInfo]::InvariantCulture) }
    }
    $pesi.bersagli = PesiBersaglio $config
    return $pesi
}

function PesiBersaglio([string]$config) {
    # gaussian_per_target, su una riga o in blocco: sostituisce `gaussian` per i bersagli elencati.
    $pesi = @{}
    if (-not (Test-Path $config)) { return $pesi }
    $testo = (Get-Content -Raw -LiteralPath $config) -replace '#[^\r\n]*', '' -replace '\r', ''
    if ($testo -match '(?m)^([ ]*)gaussian_per_target:[ ]*(\{[^}]*\}|\n(?:\1[ ]+[^\n]*(?:\n|\z))+)') {
        foreach ($coppia in [regex]::Matches($Matches[2], '(\w+):\s*([\d.]+)')) {
            $pesi[$coppia.Groups[1].Value] = [double]::Parse($coppia.Groups[2].Value, [Globalization.CultureInfo]::InvariantCulture)
        }
    }
    return $pesi
}

function VoceGaussiana($componenti, $pesi, [string]$nome) {
    # La voce si chiama come la forma della perdita: <bersaglio>_nll oppure <bersaglio>_crps.
    $peso = $pesi.gaussian
    if ($pesi['bersagli'] -and $pesi['bersagli'].ContainsKey($nome)) { $peso = $pesi['bersagli'][$nome] }
    $forma = if ($componenti.PSObject.Properties["${nome}_crps"]) { 'crps' } else { 'nll' }
    return $peso * [double]$componenti."${nome}_$forma"
}

function VociPerdita($componenti, $pesi) {
    # Come CompositeLoss: la perdita di validazione e' la somma pesata di queste voci.
    $soglie = 0.0
    foreach ($voce in $componenti.PSObject.Properties) { if ($voce.Name -match '^sf_soglia_\d+$') { $soglie += [double]$voce.Value } }
    return [ordered]@{
        T = VoceGaussiana $componenti $pesi 't2m'
        vento = (VoceGaussiana $componenti $pesi 'u10') + (VoceGaussiana $componenti $pesi 'v10')
        nuvole = VoceGaussiana $componenti $pesi 'tcc'
        pioggia = $pesi.precip_occurrence * [double]$componenti.tp_occurrence + $pesi.precip_amount * [double]$componenti.tp_amount
        neve = $pesi.snow_fraction * [double]$componenti.sf_fraction + $pesi.snow_thresholds * $soglie
    }
}

function LeggiMacchina {
    # Prima di pulire lo schermo: i contatori chiedono un secondo di misura. CPU e RAM libera dai
    # contatori: le query CIM equivalenti costavano ~3 s a ogni ridisegno.
    if (-not $script:ramTotaleGb) {
        Add-Type -AssemblyName Microsoft.VisualBasic
        $script:ramTotaleGb = (New-Object Microsoft.VisualBasic.Devices.ComputerInfo).TotalPhysicalMemory / 1GB
    }
    $dati = @{ Contatori = $null }
    try {
        $contatori = @{}
        (Get-Counter '\Memory\Committed Bytes', '\Memory\Commit Limit', '\Memory\Pages/sec', '\Memory\Available MBytes',
            '\Processor(_Total)\% Processor Time' -ErrorAction Stop).CounterSamples |
            ForEach-Object { $contatori[($_.Path -split '\\')[-1]] = $_.CookedValue }
        $dati.Contatori = $contatori
    } catch { }
    return $dati
}

function StatoMacchina($processi) {
    $contatori = $macchina.Contatori
    $discoGb = (Get-PSDrive -Name ($radice.Substring(0, 1))).Free / 1GB
    $liberaGb = if ($contatori) { $contatori["available mbytes"] / 1024 } else { $null }
    $testo = "RAM libera {0} di {1:N1} GB, CPU {2}%, disco {3:N0} GB liberi" -f `
        (Numero $liberaGb "N1"), $script:ramTotaleGb, (Numero $(if ($contatori) { $contatori["% processor time"] }) "N0"), $discoGb
    Riga "macchina" $testo $(if (($null -ne $liberaGb -and $liberaGb -lt 3) -or $discoGb -lt 30) { "Yellow" })
    # Le soglie dei lavori sono a 3 GB (03/12): problema sotto i 4 GB liberi, avviso sotto i 10.
    if ($discoGb -lt 4) { Segnala "Problemi" ("disco quasi pieno: {0:N0} GB liberi" -f $discoGb) }
    elseif ($discoGb -lt 10) { Segnala "Avvisi" ("disco: {0:N0} GB liberi" -f $discoGb) }
    # Oltre il limite d'impegno (RAM + file di paging) l'addestramento muore con MemoryError.
    if ($contatori) {
        $quota = 100 * $contatori["committed bytes"] / $contatori["commit limit"]
        $testo = "memoria impegnata {0:N0}% ({1:N1} di {2:N1} GB, da tenere sotto il 90%), {3:N0} pagine/s" -f `
            $quota, ($contatori["committed bytes"] / 1GB), ($contatori["commit limit"] / 1GB), $contatori["pages/sec"]
        Riga "" $testo $(if ($quota -ge 95) { "Red" } elseif ($quota -ge 90 -or $contatori["pages/sec"] -gt 10000) { "Yellow" })
        if ($quota -ge 95) { Segnala "Problemi" ("memoria impegnata al {0:N0}%: rischio MemoryError, chiudere i programmi che non servono" -f $quota) }
        elseif ($quota -ge 90) { Segnala "Avvisi" ("memoria impegnata al {0:N0}%: chiudere i programmi che non servono" -f $quota) }
    } else {
        Riga "" "contatori della memoria non leggibili" "DarkGray"
    }
    # La GPU integrata usa la stessa RAM: ogni altro programma pesante rallenta le epoche. I
    # worker dei DataLoader non hanno il percorso del progetto: si riconoscono dal padre; il
    # Python base lanciato dal venv ha solo scripts\ nella riga di comando.
    $nostri = @($processi | Where-Object { $_.CommandLine -match 'deep-weather-forecasting|\sscripts\\' } | ForEach-Object { $_.ProcessId })
    $processi | Where-Object { $_.PrivatePageCount -gt 2GB -and $_.ProcessId -notin $nostri -and $_.ParentProcessId -notin $nostri } |
        Sort-Object PrivatePageCount -Descending | Select-Object -First 3 | ForEach-Object {
            Riga "" ("programma esterno al progetto: {0} usa {1:N1} GB di RAM" -f $_.Name, ($_.PrivatePageCount / 1GB)) "Yellow"
        }
}

function StatoRaccolte($processi) {
    $supervisore = $processi | Where-Object { $_.CommandLine -match 'supervisore\.ps1' -and $_.CommandLine -notmatch '-Quadro' } |
        Select-Object -First 1
    if ($supervisore) {
        Riga "raccolte" ("{0,-12} attivo dal {1:dd/MM HH:mm}" -f "supervisore", $supervisore.CreationDate)
    } else {
        Riga "raccolte" ("{0,-12} FERMO" -f "supervisore") "Red"
        Segnala "Problemi" "supervisore fermo: rilanciarlo col comando in testa a scripts\supervisore.ps1"
    }
    $etichetta = ""
    foreach ($servizio in $servizi) {
        $testo = "{0,-12}" -f $servizio.Nome
        if (-not (Vivo $processi $servizio.Firma)) {
            Riga $etichetta "$testo FERMA" "Red"
            Segnala "Problemi" "raccolta $($servizio.Nome) ferma (log $($servizio.Log))"
        } else {
            $ultimoGiro = UltimaRiga (Join-Path $banco $servizio.Log) '^giro UTC'
            $testo += " attiva"
            $colore = $null
            if ($ultimoGiro -match '^giro UTC (\S+): \d+ tentativi, (\d+) errori') {
                $quando = [datetimeoffset]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture).LocalDateTime
                $errori = [int]$Matches[2]
                $testo += ", ultimo giro {0:dd/MM HH:mm}, errori: {1}" -f $quando, $errori
                if ($errori -gt 0) {
                    $colore = "Yellow"
                    Segnala "Avvisi" "raccolta $($servizio.Nome): $errori errori nell'ultimo giro (log $($servizio.Log))"
                }
            }
            Riga $etichetta $testo $colore
        }
        $etichetta = ""
    }
}

function LogDelleCode {
    # Un log per coda (coda_<x>.txt -> coda_<x>.log); di ogni corsa e fold conta il log piu' recente.
    $viste = @{}
    $recenti = Get-ChildItem $banco -Filter "coda_*.log" |
        Where-Object { $_.LastWriteTime -gt (Get-Date).AddDays(-2) } | Sort-Object LastWriteTime -Descending
    foreach ($log in $recenti) {
        $intestazione = Get-Content $log.FullName -Tail 400 |
            Where-Object { $_ -match '^== \S+ \d\d/\d\d \d\d:\d\d .*--config' } | Select-Object -Last 1
        if (-not $intestazione -or $intestazione -notmatch '^== (\S+) ') { continue }
        $chiave = "{0}|{1}" -f $Matches[1], (FoldDi $intestazione)
        if ($viste.ContainsKey($chiave)) { continue }
        $viste[$chiave] = $true
        $log
    }
}

function StatoProva($processi, $fileLog) {
    $logCorsa = $fileLog.FullName
    $righe = @(Get-Content $logCorsa -Tail 400)
    $inizio = -1
    for ($indice = $righe.Count - 1; $indice -ge 0; $indice--) {
        if ($righe[$indice] -match '^== (\S+) (\d\d/\d\d \d\d:\d\d) .*--config (.+?\.yaml)') { $inizio = $indice; break }
    }
    if ($inizio -lt 0) { return }
    $nome, $avvio, $config = $Matches[1], $Matches[2], $Matches[3]
    $fold = FoldDi $righe[$inizio]
    # Una corsa finita da piu' di 12 ore non serve piu' nel quadro.
    if ((Completata $nome $fold) -and ((Get-Date) - $fileLog.LastWriteTime).TotalHours -gt 12) { return }
    $seguito = if ($inizio -lt $righe.Count - 1) { $righe[($inizio + 1)..($righe.Count - 1)] } else { @() }
    $script:corseMostrate["$nome|$fold"] = $true
    MostraCorsa $processi "corsa" $logCorsa $nome $avvio $config $fold $seguito ("coda " + ($fileLog.BaseName -replace '^coda_', ''))
    MostraCoda $processi $fileLog $fold
}

function MostraValidazione($storia, $migliore, $pesi, $tipica, [string]$monitor = "val_loss") {
    # Ultime epoche dalla cronologia di latest\training_state.json: perdite, scarto dalla migliore e
    # metriche leggibili (MAE di temperatura, vento e nuvole, Brier della pioggia, MAE della neve).
    # Con monitor val_1km (rifinitura D41, parte grossa congelata) c'e' la colonna della perdita a 1 km e
    # lo scarto e' su quella; la colonna T e' la MAE di t2m a 1 km (3 decimali: cambia poco fra le epoche)
    # e la scomposizione ha la voce "1 km".
    $formato = "{0,4} {1,6} {2,6} {3,7} {4,5} {5,5} {6,5} {7,6} {8,5}  {9}"
    if ($monitor -eq "val_1km") { $formato = "{0,4} {1,6} {2,6} {10,7} {3,7} {4,5} {5,5} {6,5} {7,6} {8,5}  {9}" }
    $temperatura, $titoloT, $cifreT = if ($monitor -eq "val_1km") { "t2m_mae_1km_celsius", "T1km", "N3" } else { "t2m_mae_celsius", "T C", "N2" }
    Riga "" ($formato -f "ep", "train", "val", "da migl", $titoloT, "vento", "nuv", "Brier", "neve", "durata", "1 km") "DarkGray"
    $riferimento = if ($migliore) { $migliore.Val } else { ($storia | ForEach-Object { [double]$_.$monitor } | Measure-Object -Minimum).Minimum }
    foreach ($voce in ($storia | Select-Object -Last 6)) {
        $valori = $voce.val_components
        $eMigliore = $migliore -and [int]$voce.epoch -eq $migliore.Epoca
        $lenta = $tipica -and [double]$voce.seconds -gt 1.5 * $tipica
        $testo = $formato -f $voce.epoch, (Numero $voce.train_loss "N3"), (Numero $voce.val_loss "N4"),
            ("{0:+0.0000;-0.0000;0}" -f ([double]$voce.$monitor - $riferimento)), (Numero $valori.$temperatura $cifreT),
            (Numero $valori.wind_speed_mae_m_s "N2"), (Numero $valori.tcc_mae_percentage_points "N1"),
            (Numero $valori.tp_brier "N4"), (Numero $valori.sf_fraction_mae "N3"), (Durata $voce.seconds), (Numero $voce.val_1km "N5")
        if ($eMigliore) { $testo += "  migliore" }
        if ($lenta) { $testo += "  LENTA" }
        Riga "" $testo $(if ($lenta) { "Yellow" } elseif ($eMigliore) { "Green" })
    }
    # Da dove viene lo scarto: voci della perdita dell'ultima epoca contro la migliore (o la precedente).
    $ultima = $storia[-1]
    $confronto = $null
    if ($migliore -and [int]$ultima.epoch -ne $migliore.Epoca) {
        $confronto = $storia | Where-Object { [int]$_.epoch -eq $migliore.Epoca } | Select-Object -First 1
    } elseif ($storia.Count -ge 2) {
        $confronto = $storia[-2]
    }
    if ($confronto -and $ultima.val_components -and $confronto.val_components) {
        $ora = VociPerdita $ultima.val_components $pesi
        $prima = VociPerdita $confronto.val_components $pesi
        $parti = @(foreach ($chiave in $ora.Keys) { "{0} {1:+0.000;-0.000;0}" -f $chiave, ($ora[$chiave] - $prima[$chiave]) })
        if ($monitor -eq "val_1km") { $parti += "1 km {0:+0.000;-0.000;0}" -f ([double]$ultima.val_1km - [double]$confronto.val_1km) }
        $cosa = if ($migliore -and [int]$confronto.epoch -eq $migliore.Epoca) { "migliore" } else { "precedente" }
        Riga "" ("epoca {0} contro la {1} ({2}): val {3:+0.0000;-0.0000;0}, per voce della perdita:" -f `
            $ultima.epoch, $cosa, $confronto.epoch, ([double]$ultima.val_loss - [double]$confronto.val_loss))
        Riga "" ("  " + ($parti -join ", "))
    }
}

function MostraCorsa($processi, [string]$etichetta, [string]$logCorsa, [string]$nome, [string]$avvio, [string]$config, [int]$fold, $seguito, [string]$origine) {
    if (-not [IO.Path]::IsPathRooted($config)) { $config = Join-Path $radice $config }
    $epoche = @(foreach ($riga in $seguito) {
        if ($riga -notmatch '^\s+epoca\s+(-?\d+)\s+train_loss\s+\S+\s+val_loss\s+([\d.]+).*\s([\d.]+) s( \*)?$') { continue }
        $voce = @{ Epoca = [int]$Matches[1]; Val = [double]$Matches[2]; Secondi = [double]$Matches[3]; Migliore = [bool]$Matches[4] }
        foreach ($campo in @(@("T", '\smae ([\d.]+) C'), @("Vento", 'wind-mae ([\d.]+)'), @("Neve", 'sf-fraction-mae ([\d.]+)'))) {
            if ($riga -match $campo[1]) { $voce[$campo[0]] = [double]$Matches[1] }
        }
        [pscustomobject]$voce
    })
    $statoCorsa = LeggiStatoCorsa $nome $fold
    $storia = @(if ($statoCorsa) { $statoCorsa.history })
    # Validazione che decide migliore e arresto: "monitor" di training_state.json, val_1km per la
    # rifinitura D41 (lo scrive dal 04/12; prima aveva gia' val_1km nella cronologia), se no val_loss.
    $monitor = if ($statoCorsa -and $statoCorsa.monitor) { [string]$statoCorsa.monitor }
        elseif ($storia.Count -and $null -ne $storia[-1].val_1km) { "val_1km" } else { "val_loss" }

    $totale = ValoreConfig $config "epochs"
    $pazienza = ValoreConfig $config "early_stopping_patience"
    $attiva = CorsaViva $processi $config $fold
    $fatte = if ($epoche.Count) { $epoche[-1].Epoca + 1 } else { 0 }
    if ($storia.Count) { $fatte = [math]::Max($fatte, [int]$storia[-1].epoch + 1) }
    $ripresa = $seguito | Where-Object { $_ -match '^\s+(ripresa|estensione di .+) da epoca (\d+)' } | Select-Object -Last 1
    if ($ripresa -match ' da epoca (\d+)') { $fatte = [math]::Max($fatte, [int]$Matches[1]) }
    $durate = @($epoche | Where-Object { $_.Epoca -ge 0 } | ForEach-Object { $_.Secondi } | Sort-Object)
    if (-not $durate.Count -and $storia.Count) { $durate = @($storia | Select-Object -Last 5 | ForEach-Object { [double]$_.seconds } | Sort-Object) }
    $tipica = if ($durate.Count) { $durate[[int][math]::Floor(($durate.Count - 1) / 2)] } else { $null }
    $inCorso = ((Get-Date) - (Get-Item $logCorsa).LastWriteTime).TotalSeconds
    # Il migliore dallo stato salvato vale anche dopo le riprese, che il log vede solo a pezzi.
    $migliore = $epoche | Where-Object { $_.Migliore } | Select-Object -Last 1
    if ($statoCorsa -and $null -ne $statoCorsa.best_epoch -and [int]$statoCorsa.best_epoch -ge 0) {
        $migliore = [pscustomobject]@{ Epoca = [int]$statoCorsa.best_epoch; Val = [double]$statoCorsa.best_val_loss }
    }
    # Senza un nuovo migliore train.py si ferma dopo l'epoca migliore + pazienza (deve_fermarsi).
    $previste = $totale
    if ($totale -and $pazienza -and $migliore -and ($migliore.Epoca + $pazienza + 1) -lt $totale) {
        $previste = $migliore.Epoca + $pazienza + 1
    }

    $finita = (-not $attiva) -and (Completata $nome $fold)
    # Cartella spostata dopo qualche epoca: corsa messa da parte.
    if (-not $attiva -and -not $finita -and $fatte -gt 0 -and -not (Test-Path (Join-Path $radice "models\$nome"))) {
        Riga $etichetta "$(NomeBreve $nome) fold ${fold}: messa da parte dopo $fatte epoche (avviata $avvio)" "DarkGray"
        return
    }
    $pausa = if (-not $attiva -and -not $finita) { MotivoPausa $nome $fold } else { $null }
    # rifinisci_corse_ifs.py si ferma da sola per la giornata di P e lo scrive dopo l'ultima epoca.
    $ultimoEvento = $seguito | Where-Object { $_ -match '^(epoca\s+\d+\s|pausa per P)' } | Select-Object -Last 1
    if (-not $attiva -and -not $finita -and -not $pausa -and $ultimoEvento -match '^pausa per P') {
        $pausa = "per la giornata di P (09:00-10:30 UTC), si riprende dopo le 10:30"
    }
    $testo = "$(NomeBreve $nome) fold $fold"
    if ($origine) { $testo += " ($origine)" }
    $testo += ", avviata $avvio, $fatte/$totale epoche"
    $colore = $null
    if ($attiva) {
        $testo += "; epoca $fatte in corso da $(Durata $inCorso)"
        if ($tipica -and $inCorso -gt 1.5 * $tipica) {
            $testo += " (tipica $(Durata $tipica))"
            $colore = "Yellow"
            Segnala "Avvisi" "$(NomeBreve $nome) fold ${fold}: epoca $fatte lenta ($(Durata $inCorso) contro ~$(Durata $tipica)): RAM piena o altri programmi?"
        }
    } elseif ($finita) {
        $testo += $(if (Fermata $nome) { "; fermata a mano" } else { "; finita" })
        $colore = "Green"
    } elseif ($pausa) {
        $testo += "; in pausa: $pausa"
        $colore = "DarkGray"
    } else {
        $testo += "; ferma"
        $colore = "Red"
        $errore = $seguito | Where-Object { $_ -match 'Traceback|Error|esito\s+fallit' -and $_ -notmatch '^statistiche:' } |
            Select-Object -Last 1
        $motivo = if ($errore) { ": " + $errore.Trim().Substring(0, [math]::Min(100, $errore.Trim().Length)) } else { "" }
        Segnala "Problemi" "$(NomeBreve $nome) fold $fold ferma all'epoca $fatte/$totale senza finire$motivo (log $(Split-Path $logCorsa -Leaf))"
    }
    Riga $etichetta $testo $colore
    $avanzamentoReale = if ($attiva) { AvanzamentoEpoca $nome $fatte $fold } else { $null }
    if ($totale -and $attiva) {
        $parteEpoca = if ($avanzamentoReale) { [math]::Min(0.99, $avanzamentoReale.Frazione) }
            elseif ($tipica) { [math]::Min(0.99, $inCorso / $tipica) } else { 0 }
        $frazione = ($fatte + $parteEpoca) / $previste
        $testo = "{0} corsa, {1}/{2} epoche" -f (Barra $frazione), $fatte, $previste
        if ($previste -lt $totale) { $testo += " se non migliora (arresto anticipato; al massimo $totale)" }
        Riga "" $testo $colore
        if ($avanzamentoReale) {
            $testo = "{0} epoca {1}: {2}, da {3}" -f (Barra $avanzamentoReale.Frazione), $fatte, $avanzamentoReale.Testo, (Durata $inCorso)
            if ($tipica) { $testo += " (tipica ~$(Durata $tipica))" }
            Riga "" $testo $colore
        } elseif ($tipica) {
            Riga "" ("{0} epoca {1}: {2} di ~{3}" -f (Barra ($inCorso / $tipica)), $fatte, (Durata $inCorso), (Durata $tipica)) $colore
        }
        $script:titoli += "$(NomeBreve $nome) f$fold $([int][math]::Floor(100 * $frazione))%"
    }

    if ($storia.Count) {
        MostraValidazione $storia $migliore (PesiPerdita $config) $tipica $monitor
    } elseif ($epoche.Count) {
        Riga "" ("{0,4} {1,8} {2,7} {3,7} {4,7}  {5}" -f "ep", "val", "T (C)", "vento", "neve", "durata") "DarkGray"
        foreach ($voce in ($epoche | Select-Object -Last 5)) {
            $lenta = $durate.Count -ge 3 -and $voce.Secondi -gt 1.5 * $tipica
            $testo = "{0,4} {1,8} {2,7} {3,7} {4,7}  {5,-7}" -f $voce.Epoca, (Numero $voce.Val "N3"), (Numero $voce.T "N2"),
                (Numero $voce.Vento "N2"), (Numero $voce.Neve "N3"), (Durata $voce.Secondi)
            if ($voce.Migliore) { $testo += " migliore" }
            if ($lenta) { $testo += " LENTA" }
            Riga "" $testo $(if ($lenta) { "Yellow" })
        }
    }
    if ($migliore) {
        $testo = "migliore: epoca $($migliore.Epoca), val $(Numero $migliore.Val 'N4')"
        if ($monitor -eq "val_1km") { $testo = "migliore: epoca $($migliore.Epoca), val 1 km $(Numero $migliore.Val 'N5')" }
        $senza = ($fatte - 1) - $migliore.Epoca
        if ($senza -gt 0) { $testo += "; $senza epoche senza miglioramento" + $(if ($pazienza) { " su $pazienza" } else { "" }) }
        $riduzione = $seguito | Where-Object { $_ -match 'passo ridotto a .+\(([\d.e+-]+)\)' } | Select-Object -Last 1
        if ($riduzione -match '\(([\d.e+-]+)\)') { $testo += "; passo $($Matches[1])" }
        elseif ((TestoConfig $config "lr_schedule") -eq "constant") { $testo += "; passo costante $(TestoConfig $config 'learning_rate')" }
        Riga "" $testo
    }
    if ($attiva -and $tipica -and $totale) {
        $restanti = [math]::Max(0, ($previste - $fatte) * $tipica - $inCorso)
        $massimo = [math]::Max(0, ($totale - $fatte) * $tipica - $inCorso)
        $durataEpoca = $tipica
        $conPausa = ""
        if ((Split-Path $config -Leaf) -eq $configRifinituraIfs) {
            # D41: epoche lunghe come quella in corso (avanzamento.json, da un decimo fatto) e pause per P.
            if ($avanzamentoReale -and $avanzamentoReale.Frazione -ge 0.1) {
                $durataEpoca = $inCorso / [math]::Min(1.0, $avanzamentoReale.Frazione)
            }
            $restanti = SecondiConLaPausaP $storia ($previste - $fatte) $durataEpoca $inCorso
            $massimo = SecondiConLaPausaP $storia ($totale - $fatte) $durataEpoca $inCorso
            $conPausa = ", pause per P comprese"
        }
        $script:fineCorse["$(NomeBreve $nome) fold $fold"] = (Get-Date).AddSeconds($restanti)
        if ($previste -lt $totale) {
            Riga "" ("fine ~{0:dd/MM HH:mm} (tra {1}) se non migliora: arresto dopo l'epoca {2}; al piu' tardi ~{3:dd/MM HH:mm} ({4} epoche){5}" -f `
                (Get-Date).AddSeconds($restanti), (Durata $restanti), ($previste - 1), (Get-Date).AddSeconds($massimo), $totale, $conPausa)
        } else {
            Riga "" ("fine ~{0:dd/MM HH:mm} (tra {1}) con epoche da {2}{3}" -f (Get-Date).AddSeconds($restanti), (Durata $restanti), (Durata $durataEpoca), $conPausa)
        }
    }
    if (Vivo $processi 'valuta_per_quota\.py') { Riga "" "valutazione per quota in corso (log valuta_*.log)" }
    if (Vivo $processi 'media_pesi_epoche\.py') { Riga "" "media dei pesi delle ultime epoche in corso" }
}

function MostraCoda($processi, $fileLog, [int]$fold) {
    $elenco = $fileLog.BaseName
    $nomeCoda = $elenco -replace '^coda_', ''
    $vivi = @()
    if (Vivo $processi ('guardia_coda\.ps1.*' + [regex]::Escape($elenco))) { $vivi += "guardia" }
    if (Vivo $processi ('coda_prove\.ps1.*' + [regex]::Escape($elenco))) { $vivi += "coda" }
    $etichetta = "coda"
    foreach ($voce in (ElencoCoda (Join-Path $PSScriptRoot "$elenco.txt"))) {
        $fileFallimenti = Join-Path $script:stato "coda_$voce.fallimenti"
        $fallimenti = if (Test-Path $fileFallimenti) { [int](Get-Content $fileFallimenti -Raw) } else { 0 }
        $colore = $null
        $finita = Completata $voce $fold
        if ($finita) {
            $esito = "finita"
            # Segni della coda per confronto e fold (SegnoValutazione in coda_prove.ps1): ne basta uno.
            # I vecchi valuta_<nome>.ok non dicono fold e confronto: la coda li rifa', qui non contano.
            if (Test-Path (Join-Path $script:stato ("valuta_{0}_fold{1:D2}_*.ok" -f $voce, $fold))) { $esito += ", valutata" }
            $colore = "Green"
        } elseif (CorsaViva $processi "$voce.yaml" $fold) {
            $esito = "in corso"
        } elseif ($fallimenti -ge 2) {
            $esito = "abbandonata dopo $fallimenti fallimenti"
            $colore = "Red"
        } elseif (MotivoPausa $voce $fold) {
            $esito = "in pausa"
            $colore = "DarkGray"
        } else {
            $esito = "in attesa"
            if ($fallimenti) { $esito += " ($fallimenti fallimento su 2)"; $colore = "Yellow" }
        }
        if (-not $finita) { $esito += $(if ($vivi.Count) { "; " + ($vivi -join " e ") + " attive" } else { "; guardia e coda ferme" }) }
        Riga $etichetta ("{0}: {1} {2}" -f $nomeCoda, (NomeBreve $voce), $esito) $colore
        $etichetta = ""
    }
    if ($elenco -eq "coda_prove" -and (CodaServita)) { Riga "" "coda servita per intero" "Green" }
}

function StatoCorseDirette($processi) {
    # Corse lanciate fuori dalle code: train_model scrive registro\<data>_<ora>_<pid>_train_model.log.
    $pidAttivi = @($processi | Where-Object { $_.CommandLine -match '(train_model|rifinisci_modello|rifinisci_corse_ifs)\.py' } |
        ForEach-Object { [int]$_.ProcessId })
    $registri = @(foreach ($filtro in "*_train_model.log", "*_rifinisci_modello.log", "*_rifinisci_corse_ifs.log") {
        Get-ChildItem (Join-Path $radice "registro") -Filter $filtro -ErrorAction SilentlyContinue })
    $registri = @($registri | Where-Object { $_.Name -match '^\d{8}_\d{6}_\d+_(train_model|rifinisci_modello|rifinisci_corse_ifs)\.log$' } |
        Sort-Object LastWriteTime -Descending)
    $scelti = @($registri | Where-Object { $pidAttivi -contains [int]($_.Name.Split('_')[2]) })
    if (-not $scelti.Count) {
        $scelti = @($registri | Where-Object { $_.LastWriteTime -gt (Get-Date).AddDays(-2) } | Select-Object -First 1)
    }
    foreach ($registro in $scelti) {
        $comando = Get-Content $registro.FullName -TotalCount 12 | Where-Object { $_ -match '^comando\s' } | Select-Object -First 1
        if ($comando -match 'rifinisci_corse_ifs\.py.*--cartella\s') { continue }
        if ($comando -match '--config\s+(.+?\.yaml)') { $config = $Matches[1] }
        elseif ($comando -match 'rifinisci_corse_ifs\.py') { $config = "configs\$configRifinituraIfs" }
        else { continue }
        $fold = FoldDi $comando
        $nome = [IO.Path]::GetFileNameWithoutExtension($config)
        if ($script:corseMostrate.ContainsKey("$nome|$fold")) { continue }
        if ((Completata $nome $fold) -and ((Get-Date) - $registro.LastWriteTime).TotalHours -gt 12) { continue }
        $script:corseMostrate["$nome|$fold"] = $true
        $avvio = [datetime]::ParseExact($registro.Name.Substring(0, 15), "yyyyMMdd_HHmmss", $null).ToString("dd/MM HH:mm")
        MostraCorsa $processi "corsa" $registro.FullName $nome $avvio $config $fold @(Get-Content $registro.FullName -Tail 600) "fuori coda"
    }
}

function StatoLunghi($processi) {
    $etichetta = "download"
    foreach ($lavoro in $lunghi) {
        $log = Join-Path $banco $lavoro.Log
        if (-not (Test-Path $log)) { continue }
        $attivo = Vivo $processi $lavoro.Firma
        $silenzio = ([datetime]::UtcNow - (Get-Item $log).LastWriteTimeUtc).TotalSeconds
        $fine = UltimaRiga $log $lavoro.Fine
        if (-not $attivo -and $fine) {
            if ($silenzio -gt 2 * 86400) { continue }
            $controllo = if ($lavoro.Controllo) { Join-Path $banco $lavoro.Controllo } else { $null }
            $controllato = $controllo -and (Test-Path $controllo) -and (
                (Get-Item $controllo).LastWriteTimeUtc -gt (Get-Item $log).LastWriteTimeUtc)
            Riga $etichetta ("{0,-15} finito: {1}{2}" -f $lavoro.Nome, $fine, $(if ($controllato) { ", dati controllati" })) "Green"
            if (-not $controllato) { Segnala "QuandoVuoi" "$($lavoro.Nome) finito ($fine): controllo dei dati" }
            $etichetta = ""
            continue
        }
        # Una ripresa riparte dal manifest: la prima riga dice quanti giorni restavano su quanti.
        $giaFatti, $storico = 0, $null
        $intestazione = Get-Content $log -TotalCount 5 | Where-Object { $_ -match $lavoro.Inizio } | Select-Object -First 1
        if ($intestazione -match $lavoro.Inizio) { $giaFatti, $storico = ([int]$Matches[2] - [int]$Matches[1]), [int]$Matches[2] }
        $colore = $null
        $barra = if ($storico) { Barra ($giaFatti / $storico) } else { $null }
        if ((UltimaRiga $log $lavoro.Avanzamento) -match $lavoro.Avanzamento) {
            $fatti, $totale, $minuti, $errori = [int]$Matches[1], [int]$Matches[2], [double]$Matches[3], [int]$Matches[4]
            $tutti = if ($storico) { $storico } else { $totale }
            $testo = "{0,-15} {1}/{2}, errori {3}" -f $lavoro.Nome, ($giaFatti + $fatti), $tutti, $errori
            if ($attivo -and $fatti -gt 0) {
                $restanti = ($totale - $fatti) * $minuti * 60 / $fatti
                $testo += ", fine ~{0:dd/MM HH:mm} (tra {1})" -f (Get-Date).AddSeconds($restanti), (Durata $restanti)
            }
            $barra = Barra (($giaFatti + $fatti) / $tutti)
            $script:titoli += "$($lavoro.Nome) $([int][math]::Floor(100 * ($giaFatti + $fatti) / $tutti))%"
        } else {
            $testo = "{0,-15} in avvio" -f $lavoro.Nome
        }
        if ($attivo -and $silenzio -gt 60 * $lavoro.Silenzio) {
            $testo += "; nessun avanzamento da $(Durata $silenzio)"
            $colore = "Red"
            Segnala "Problemi" "$($lavoro.Nome) senza avanzamento da $(Durata $silenzio): bloccato? (log $($lavoro.Log))"
        } elseif (-not $attivo) {
            $testo += "; FERMO"
            $colore = "Red"
            Segnala "Problemi" "$($lavoro.Nome) fermo senza finire (log $($lavoro.Log))"
        }
        Riga $etichetta $testo $colore
        if ($barra) { Riga "" $barra $colore }
        $etichetta = ""
    }
}

function StatoPreparazioni($processi) {
    foreach ($preparazione in $preparazioni) {
        $log = Join-Path $banco $preparazione.Log
        if (-not (Test-Path $log) -or ((Get-Date) - (Get-Item $log).LastWriteTime).TotalDays -gt 2) { continue }
        # Solo l'ultimo avvio della catena: il log si allunga a ogni rilancio.
        $righe = @(Get-Content $log)
        $partenza = 0
        for ($i = $righe.Count - 1; $i -ge 0; $i--) { if ($righe[$i] -match $preparazione.Inizio) { $partenza = $i; break } }
        $righe = @($righe[$partenza..($righe.Count - 1)])
        $fatti = @($righe | ForEach-Object { if ($_ -match '^\[[\d:]+\] (.+): uscita (-?\d+) in') { $Matches[1] } })
        $falliti = @($righe | ForEach-Object { if ($_ -match '^\[[\d:]+\] (.+): uscita (-?[1-9]\d*) in') { $Matches[1] } })
        $marcate = @($righe | Where-Object { $_ -match '^\[\d\d:\d\d:\d\d\] ' })
        $ultima = [string]($marcate | Select-Object -Last 1)
        $avvioPasso = [string]($marcate | Where-Object { $_ -match '\] == ' } | Select-Object -Last 1)
        $riferimento = if ($avvioPasso) { $avvioPasso } else { $ultima }
        $ora = if ($riferimento -match '^\[(\d\d:\d\d:\d\d)\] ') { [datetime]::ParseExact($Matches[1], "HH:mm:ss", $null) } else { Get-Date }
        $mancanti = @($preparazione.Passi | Where-Object { $_ -notin $fatti })
        $passo = $null
        if (Vivo $processi $preparazione.Firma) {
            if ($avvioPasso -match '\] == (.+)$') {
                $passo = $Matches[1]
                $numero = [array]::IndexOf($preparazione.Passi, $passo) + 1
                $testo = "passo {0}/{1}: {2} da {3}" -f $numero, $preparazione.Passi.Count, $passo, (Durata ((Get-Date) - $ora).TotalSeconds)
                $script:titoli += "$($preparazione.Nome) $numero/$($preparazione.Passi.Count)"
            } else {
                $testo = "in attesa della fine degli scarichi delle stazioni (dalle {0:HH:mm})" -f $ora
            }
            $silenzio = ((Get-Date) - (Get-Item $log).LastWriteTime).TotalSeconds
            if ($silenzio -gt 600) { $testo += "; log fermo da $(Durata $silenzio)" }
            $poi = @($mancanti | Where-Object { $_ -ne $passo }) + @("guardia della corsa")
            Riga "dati" ("{0}, {1}" -f $preparazione.Nome, $testo)
            if ($fatti.Count) { Riga "" ("fatti: " + ($fatti -join ", ")) "Green" }
            Riga "" ("poi: " + ($poi -join ", ") + "; la corsa parte da sola")
            # L'ultima riga del log dice a che punto e' il passo (es. la rete appena letta).
            $messaggio = ([string]($righe | Select-Object -Last 1)).Trim().Replace("$radice\", "")
            if ($messaggio -and $messaggio -ne $ultima.Trim()) {
                if ($messaggio.Length -gt 110) { $messaggio = $messaggio.Substring(0, 107) + "..." }
                Riga "" ("ultimo messaggio: " + $messaggio) "DarkGray"
            }
        } elseif ($ultima -match 'guardia .+ lanciata|catena finita') {
            if (((Get-Date) - $ora).TotalHours -gt 6) { continue }
            Riga "dati" ("{0} finita: dati pronti, guardia della corsa lanciata" -f $preparazione.Nome) "Green"
        } else {
            $motivo = if ($ultima -match 'ERRORE: (.+)$') { $Matches[1] -replace ':? ?mi fermo$', '' } else { "" }
            if (-not $motivo) { $motivo = if ($falliti.Count) { "$($falliti[-1]) uscito con errore" } else { "interrotta" } }
            Riga "dati" ("{0} ferma: {1}" -f $preparazione.Nome, $motivo) "Red"
            Segnala "Problemi" "$($preparazione.Nome) ferma ($motivo; log $($preparazione.Log)): la corsa non partira' da sola"
        }
        if ($falliti.Count) { Segnala "Avvisi" "$($preparazione.Nome): passi con uscita diversa da 0: $($falliti -join ', ')" }
    }
}

function StatoCatene($processi) {
    foreach ($catena in $catene) {
        $log = Join-Path $banco $catena.Log
        if (-not (Test-Path $log)) { continue }
        $viva = Vivo $processi $catena.Firma
        if (-not $viva -and ((Get-Date) - (Get-Item $log).LastWriteTime).TotalHours -gt 24) { continue }
        $ultima = ([string](Get-Content $log -Tail 1)).Trim()
        $finita = $ultima -match 'catena finita'
        if ($viva) { $esito, $colore = "attiva", $null }
        elseif ($finita) { $esito, $colore = "finita", "Green" }
        else {
            $esito, $colore = "FERMA", "Red"
            Segnala "Problemi" "catena $($catena.Nome) ferma prima della fine (log $($catena.Log))"
        }
        Riga "catena" ("{0} {1}, ultima riga del log:" -f $catena.Nome, $esito) $colore
        Riga "" ("  " + $ultima) $colore
    }
}

function InizioDiP([string]$manifesto) {
    # Regola di inizio_di_p (controlla_archivi.py, per piano e verifiche): prima emissione delle 00 UTC
    # non prima di congelato_utc. Senza manifesto $null; manifesto illeggibile: eccezione.
    if (-not (Test-Path -LiteralPath $manifesto)) { return $null }
    $testo = [string](Get-Content -LiteralPath $manifesto -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop).congelato_utc
    $congelato = [datetimeoffset]::Parse($testo, [Globalization.CultureInfo]::InvariantCulture,
        [Globalization.DateTimeStyles]::AssumeUniversal).UtcDateTime
    $inizio = if ($congelato.TimeOfDay.Ticks) { $congelato.Date.AddDays(1) } else { $congelato.Date }
    return [pscustomobject]@{ Congelato = $congelato; Inizio = $inizio }
}

function StatoP($processi, [datetime]$adesso = [datetime]::UtcNow) {
    # In UTC come piano e giornata; attivita' pianificata e log danno l'ora della macchina, con l'ora legale.
    $oggi = $adesso.Date
    # Senza manifesto P non e' congelato: ogni giornata e' prova a secco. Illeggibile, il piano si ferma.
    $calendario, $illeggibile = $null, $false
    try { $calendario = InizioDiP $manifestoCongelamento } catch { $illeggibile = $true }
    $inizioP = if ($calendario) { $calendario.Inizio }
    $inP = $inizioP -and $oggi -ge $inizioP -and $oggi -le $fineP
    if ($illeggibile) {
        $testo = "configs\congelamento_p.json illeggibile (congelato_utc): il piano di P si ferma"
        Segnala "Problemi" "manifesto del congelamento di P illeggibile (configs\congelamento_p.json): il piano si ferma"
    } elseif (-not $inizioP) {
        $testo = "P non congelato (manca configs\congelamento_p.json): ogni giornata e' prova a secco"
    } elseif ($oggi -lt $inizioP) {
        $testo = "congelato il {0:dd/MM HH:mm} UTC; P dal {1:dd/MM} al {2:dd/MM}, prima prove a secco" -f `
            $calendario.Congelato, $inizioP, $fineP
    } elseif ($inP) {
        $testo = "P al giorno {0} di {1} (dal {2:dd/MM} al {3:dd/MM}, congelato il {4:dd/MM HH:mm} UTC)" -f `
            (($oggi - $inizioP).Days + 1), (($fineP - $inizioP).Days + 1), $inizioP, $fineP, $calendario.Congelato
    } else {
        $testo = "P finita il {0:dd/MM/yyyy}" -f $fineP
    }
    Riga "P" $testo $(if ($illeggibile) { "Red" } elseif (-not $inizioP) { "Yellow" })
    # Da inizio di P un giro mancato o fallito e' un problema; prima e' prova a secco.
    $tipo = if ($inP) { "Problemi" } else { "Avvisi" }
    # Un giro di prima dell'inizio di P resta prova a secco anche dopo (la notte del primo giorno di P).
    $tipoDelGiorno = { param($giorno) if ($inP -and $giorno -ge $inizioP) { "Problemi" } else { "Avvisi" } }
    $modelli = @()
    # Via COM: i cmdlet ScheduledTasks costano ~3 s a ogni ridisegno.
    $attivita = $null
    try {
        $servizio = New-Object -ComObject Schedule.Service
        $servizio.Connect()
        $attivita = $servizio.GetFolder($cartellaAttivitaP.TrimEnd('\')).GetTask($nomeAttivitaP)
    } catch { $attivita = $null }
    if (-not $attivita) {
        Riga "" "giornata NON pianificata: manca l'attivita' $cartellaAttivitaP$nomeAttivitaP" "Yellow"
        Segnala $tipo "giornata di P non pianificata (docs/OPERATIVITA.md, sezione 5)"
    } else {
        $codice = [int64]$attivita.LastTaskResult
        # 267011 = mai eseguita, 267009 = in esecuzione (codici dell'Utilita' di pianificazione).
        $esito = switch ($codice) { 0 { "riuscita" } 267011 { "mai eseguita" } 267009 { "in corso" } default { "uscita $codice" } }
        $ultima = if ($attivita.LastRunTime.Year -ge 2020) { "{0:dd/MM HH:mm}, {1}" -f $attivita.LastRunTime, $esito } else { "mai" }
        $prossima = if ($attivita.NextRunTime.Year -ge 2020) { Prossimo $attivita.NextRunTime } else { "nessuna" }
        $disattivata = $attivita.State -eq 1
        $problema = $disattivata -or $codice -notin @(0, 267011, 267009)
        Riga "" ("giornata pianificata: prossima {0}; ultima {1}" -f $prossima, $ultima) $(if ($problema) { "Yellow" })
        if ($disattivata) { Segnala $tipo "attivita' della giornata di P disattivata" }
        elseif ($problema) { Segnala (& $tipoDelGiorno $attivita.LastRunTime.ToUniversalTime().Date) "ultima giornata di P uscita con $codice (log giornata_p.log)" }
        $modelli = @([regex]::Matches([string]$attivita.Definition.Actions.Item(1).Arguments, '-Config(?:Sicurezza)?\s+\S*?([\w.-]+)\.yaml') |
            ForEach-Object { $_.Groups[1].Value })
    }
    # Ultimo giro dal log della giornata: esito, aggiornamento e numero delle stazioni viste dalla finale.
    $log = Join-Path $banco "giornata_p.log"
    if (Test-Path $log) {
        # Coda allargata (al piu' 25600 righe) finche' contiene l'inizio dell'ultimo giro e di quello con le
        # stazioni: un giorno di recupero passa le 400 righe (~130 per emissione dei tre modelli).
        $coda = 400
        while ($true) {
            $righe = @(Get-Content $log -Tail $coda)
            $giri = @(for ($indice = 0; $indice -lt $righe.Count; $indice++) {
                if ($righe[$indice] -match '^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d giornata P, emissioni') { $indice }
            })
            # Stazioni dall'ultimo giro che le ha aggiornate: il giro delle 13:30 di solito trova gia'
            # salvate le previsioni del giorno e non le aggiorna.
            $conStazioni = -1
            for ($numero = $giri.Count - 1; $numero -ge 0 -and $conStazioni -lt 0; $numero--) {
                $fineDelGiro = if ($numero -lt $giri.Count - 1) { $giri[$numero + 1] - 1 } else { $righe.Count - 1 }
                if (@(@($righe[$giri[$numero]..$fineDelGiro]) -match "aggiornamento delle stazioni d'ingresso: ").Count) { $conStazioni = $numero }
            }
            if ($conStazioni -ge 0 -or $righe.Count -lt $coda -or $coda -ge 25600) { break }
            $coda *= 4
        }
        if ($giri.Count) {
            $inizio = $giri[-1]
            $partenza = [datetime]::ParseExact($righe[$inizio].Substring(0, 16), "yyyy-MM-dd HH:mm", $null)
            $giro = @($righe[$inizio..($righe.Count - 1)])
            $fine = [string]($giro | Where-Object { $_ -match '^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d fine: ' } | Select-Object -Last 1)
            if ($fine -match '^\d{4}-\d\d-\d\d (\d\d:\d\d):\d\d fine: (.+)$') {
                # Gruppi copiati subito: il -match del colore, quando riesce, riscrive $Matches.
                $oraFine, $esitoGiro = $Matches[1], $Matches[2]
                $colore = if ($esitoGiro -match '[1-9]\d* fallite|[1-9]\d* non tentate|impronte del congelamento cambiate|non calcolata') { "Yellow" } else { $null }
                Riga "" ("ultimo giro {0:dd/MM HH:mm}-{1}: {2}" -f $partenza, $oraFine, $esitoGiro) $colore
                if ($colore) { Segnala (& $tipoDelGiorno $partenza.ToUniversalTime().Date) "giornata di P del $($partenza.ToString('dd/MM')): $esitoGiro" }
            } elseif (Vivo $processi 'giornata_p\.ps1') {
                Riga "" ("giro in corso dalle {0:HH:mm}: {1}" -f $partenza, ([string]$giro[-1]).Trim())
            } else {
                Riga "" ("ultimo giro {0:dd/MM HH:mm} interrotto: {1}" -f $partenza, ([string]$giro[-1]).Trim()) "Yellow"
            }
            # Se non e' l'ultimo giro (anche di un altro giorno) la riga delle stazioni ne dice data e ora.
            $giroStazioni, $quandoStazioni, $partenzaStazioni = $giro, "", $partenza
            if ($conStazioni -ge 0 -and $conStazioni -lt $giri.Count - 1) {
                $giroStazioni = @($righe[$giri[$conStazioni]..($giri[$conStazioni + 1] - 1)])
                $partenzaStazioni = [datetime]::ParseExact($giroStazioni[0].Substring(0, 16), "yyyy-MM-dd HH:mm", $null)
                $quandoStazioni = " (giro del {0:dd/MM HH:mm})" -f $partenzaStazioni
            }
            $stazioni = [string]($giroStazioni | Where-Object { $_ -match "aggiornamento delle stazioni d'ingresso: ([^;]+)" } | Select-Object -Last 1)
            $aggiornamento = if ($stazioni -match "aggiornamento delle stazioni d'ingresso: ([^;]+)") { $Matches[1].Trim() } else { $null }
            $viste = [string]($giroStazioni | Where-Object { $_ -match "stazioni nell'ultimo slot: (.+)$" } | Select-Object -First 1)
            $conteggio = if ($viste -match "stazioni nell'ultimo slot: (.+)$") { $Matches[1].Trim() } else { $null }
            $senza = @($giroStazioni | Where-Object { $_ -match 'ATTENZIONE: nessuna stazione' }).Count
            if ($aggiornamento -or $conteggio) {
                $testo = "stazioni${quandoStazioni}: aggiornamento " + $(if ($aggiornamento) { $aggiornamento } else { "-" })
                if ($conteggio) { $testo += "; nell'ultimo slot " + $conteggio }
                $colore = if ($senza -or ($aggiornamento -and $aggiornamento -ne "completo")) { "Yellow" } else { $null }
                Riga "" $testo $colore
                if ($senza) { Segnala (& $tipoDelGiorno $partenzaStazioni.ToUniversalTime().Date) "l'ultima giornata di P ha previsto senza stazioni in alcuni slot (log giornata_p.log)" }
            }
        }
    }
    $parti = @(foreach ($modello in $modelli) {
        $ultimo = Get-ChildItem $cartellaPrevisioni -Filter "*_$modello.json" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
        if ($ultimo -and $ultimo.Name -match '^(\d{8})(\d\d)_') {
            $emissione = [datetime]::ParseExact($Matches[1] + $Matches[2], "yyyyMMddHH", $null)
            "{0} {1:dd/MM} {2} UTC" -f (NomeBreve $modello), $emissione, $Matches[2]
            # Alle 11 UTC la giornata delle 09:30 UTC dovrebbe essere finita.
            if ($inP -and $emissione.Date -lt $oggi -and $adesso.Hour -ge 11) { Segnala "Problemi" "manca la previsione di oggi di $(NomeBreve $modello)" }
        } else {
            "{0} nessuna" -f (NomeBreve $modello)
        }
    })
    if ($parti.Count) { Riga "" ("ultime previsioni: " + ($parti -join ", ")) }
}

function StatoPeriodici($processi, [datetime]$adesso = [datetime]::UtcNow) {
    # Le reti di stazioni settimanali stanno su una riga sola.
    $etichetta = "periodici"
    $settimanali = @()
    foreach ($lavoro in $periodici) {
        $flag = Join-Path $stato "$($lavoro.Nome).ok"
        $ultimo = if (Test-Path $flag) { (Get-Item $flag).LastWriteTime } else { $null }
        $vivo = Vivo $processi $lavoro.Firma
        $inRitardo = $ultimo -and -not $vivo -and ($adesso - $ultimo.ToUniversalTime()).TotalHours -gt 2 * $lavoro.Ore
        # Scarichi con soglia di disco (--min-free-gb, --min-libero-gb): rifiuto o arresto per disco dal log.
        $disco = if (-not $vivo -and $lavoro.Argomenti -match '--min-(free|libero)-gb ') { FermoPerDisco (Join-Path $banco $lavoro.Log) }
        if ($disco) {
            $successo = if ($ultimo) { ", ultimo successo il {0:dd/MM HH:mm}" -f $ultimo }
            Segnala "Avvisi" "$($lavoro.Nome) $disco$successo (log $($lavoro.Log))"
        } elseif ($inRitardo) { Segnala "Avvisi" "$($lavoro.Nome): ultimo successo il $($ultimo.ToString('dd/MM HH:mm')) (log $($lavoro.Log))" }
        if ($lavoro.Ore -ge 168) {
            $settimanali += @{ Ultimo = $ultimo; Vivo = $vivo; Ore = $lavoro.Ore; Ritardo = $inRitardo }
            continue
        }
        $colore = $(if ($inRitardo -or $disco) { "Yellow" })
        if ($vivo) {
            $quando = "in corso"
        } elseif ($ultimo) {
            $quando = "ultimo {0:dd/MM HH:mm}, prossimo {1}" -f $ultimo, (Prossimo $ultimo.ToUniversalTime().AddHours($lavoro.Ore).ToLocalTime())
        } else {
            $quando = "mai"
            $colore = "Yellow"
        }
        if ($disco) {
            $quando += "; $disco"
        } elseif ($lavoro.Nome -eq "IMERG recente") {
            $esito = UltimaRiga (Join-Path $banco $lavoro.Log) '^scritti \d+, errori \d+'
            if ($esito -match 'errori (\d+)' -and [int]$Matches[1] -gt 0) { $quando += ", $($Matches[1]) slot non ancora pubblicati" }
        }
        Riga $etichetta ("{0,-15} {1}" -f $lavoro.Nome, $quando) $colore
        $etichetta = ""
    }
    if ($settimanali.Count) {
        $date = @($settimanali | Where-Object { $_.Ultimo } | ForEach-Object { $_.Ultimo } | Sort-Object)
        $colore = $(if (@($settimanali | Where-Object { $_.Ritardo }).Count) { "Yellow" })
        if (@($settimanali | Where-Object { $_.Vivo }).Count) {
            $quando = "in corso"
        } elseif ($date.Count -lt $settimanali.Count) {
            $quando = "qualcuna mai riuscita"
            $colore = "Yellow"
        } else {
            $quando = "ultimo {0:dd/MM}, prossimo {1}" -f $date[-1], (Prossimo $date[0].ToUniversalTime().AddHours($settimanali[0].Ore).ToLocalTime())
        }
        Riga $etichetta ("{0,-15} {1} ({2} reti)" -f "stazioni", $quando, $settimanali.Count) $colore
    }
    if (-not (Test-Path $flagImerg)) {
        $logImerg = Get-ChildItem $banco -Filter "imerg*.log" | Sort-Object LastWriteTime | Select-Object -Last 1
        if ($logImerg) { Riga "IMERG" "download storico: $(UltimaRiga $logImerg.FullName '^\s*\d{4}-\d{2}:')" }
    }
}

function MostraVerdetto {
    $problemi, $ora = $segnali["Problemi"], $segnali["Ora"]
    if ($problemi.Count) {
        $script:livello, $colore, $titolo = "PROBLEMA", "Red", "PROBLEMA: torna in chat e incolla queste righe"
    } elseif ($ora.Count) {
        $script:livello, $colore, $titolo = "TORNA IN CHAT", "Cyan", "E' ORA DI TORNARE IN CHAT"
    } else {
        $script:livello, $colore, $titolo = "TUTTO OK", "Green", "TUTTO OK: niente da fare adesso"
    }
    Write-Host ""
    Write-Host ("  " + "=" * 76) -ForegroundColor $colore
    Write-Host "  $titolo" -ForegroundColor $colore
    foreach ($voce in $problemi) { Write-Host "  - $voce" -ForegroundColor Red }
    foreach ($voce in $ora) { Write-Host "  - $voce" -ForegroundColor Cyan }
    if (-not $problemi.Count -and -not $ora.Count -and $prossimoAppuntamento) {
        Write-Host "  prossimo appuntamento in chat: $prossimoAppuntamento" -ForegroundColor Green
    }
    foreach ($voce in $segnali["Avvisi"]) { Write-Host "  da tenere d'occhio: $voce" -ForegroundColor Yellow }
    foreach ($voce in $segnali["QuandoVuoi"]) { Write-Host "  in chat quando vuoi: $voce" -ForegroundColor Gray }
    Write-Host ("  " + "=" * 76) -ForegroundColor $colore
}

function MostraStato($processi, [switch]$Pulisci) {
    $script:macchina = LeggiMacchina
    $script:fineCorse = @{}
    $script:corseMostrate = @{}
    $script:segnali = @{ Problemi = @(); Ora = @(); Avvisi = @(); QuandoVuoi = @() }
    $script:titoli = @()
    $script:prossimoAppuntamento = $null
    if ($Pulisci) { Clear-Host }
    Write-Host ""
    Write-Host "---- stato $(Get-Date -Format 'dd/MM HH:mm') " -NoNewline -ForegroundColor Cyan
    Write-Host ("-" * 60) -ForegroundColor Cyan
    StatoMacchina $processi
    StatoRaccolte $processi
    foreach ($fileLog in @(LogDelleCode)) { StatoProva $processi $fileLog }
    StatoCorseDirette $processi
    if (-not $script:corseMostrate.Count) { Riga "corsa" "nessuna corsa in corso o finita nelle ultime 12 ore" }
    StatoCatene $processi
    StatoP $processi
    StatoLunghi $processi
    StatoPeriodici $processi
    StatoPreparazioni $processi
    $prima = $script:fineCorse.GetEnumerator() | Sort-Object Value | Select-Object -First 1
    if ($prima) { $script:prossimoAppuntamento = "~{0:dd/MM HH:mm}, a fine {1}" -f $prima.Value, $prima.Key }
    MostraVerdetto
}

if ($Quadro) {
    do {
        $processi = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine })
        MostraStato $processi -Pulisci:$Segui
        if ($Segui) {
            $Host.UI.RawUI.WindowTitle = "DWF: $livello | " + ($titoli -join " | ")
            Write-Host "  si aggiorna ogni $OgniSecondi s; Ctrl+C chiude solo il quadro, i lavori continuano" -ForegroundColor DarkGray
            Start-Sleep -Seconds $OgniSecondi
        }
    } while ($Segui)
    return
}

Scrivi "supervisore attivo (giro ogni $IntervalloMinuti min, Ctrl+C per fermarlo; i lavori avviati restano vivi)"
$giro = 0
while ($true) {
    $processi = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine })

    foreach ($servizio in $servizi) {
        if (-not (Vivo $processi $servizio.Firma) -and -not (AppenaAvviato $servizio.Nome 10)) {
            Avvia $servizio.Nome (RigaPython $servizio) $null
        }
    }

    foreach ($lavoro in $periodici) {
        if ($lavoro.DopoImerg -and -not (Test-Path $flagImerg)) { continue }
        $flag = Join-Path $stato "$($lavoro.Nome).ok"
        $scaduto = (-not (Test-Path $flag)) -or `
            (([datetime]::UtcNow - (Get-Item $flag).LastWriteTimeUtc).TotalHours -ge $lavoro.Ore)
        if ($scaduto -and -not (Vivo $processi $lavoro.Firma) -and -not (AppenaAvviato $lavoro.Nome 60)) {
            Avvia $lavoro.Nome (RigaPython $lavoro) $flag
        }
    }

    if (-not (Test-Path $flagImerg) -and -not (Vivo $processi $imerg.Firma) -and -not (AppenaAvviato $imerg.Nome 30)) {
        Avvia $imerg.Nome (RigaPython $imerg) $flagImerg
    }

    # La coda parte solo con IMERG completo (lo leggono le statistiche) e la XPU libera, anche dalla
    # catena della prova C; si rilancia se l'elenco in coda_prove.txt non e' quello gia' servito.
    $xpuOccupata = Vivo $processi '(train_model|rifinisci_modello|rifinisci_corse_ifs|ricerca_perdita|misura_norme_perdita)\.py|coda_prove\.ps1'
    if ($ConCoda -and (Test-Path $flagImerg) -and -not (CodaServita) -and -not $xpuOccupata -and -not (AppenaAvviato "coda" 30)) {
        $riga = "powershell -NoProfile -ExecutionPolicy Bypass -File `"$radice\scripts\coda_prove.ps1`" >> `"$logCoda`" 2>&1"
        Avvia "coda" $riga $null
    }

    if ($giro % 6 -eq 0) { MostraStato $processi }
    $giro += 1
    if ($UnGiro) { break }
    Start-Sleep -Seconds ($IntervalloMinuti * 60)
}
