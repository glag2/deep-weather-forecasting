# Cruscotto di A27 in un terminale. Dall'alto in basso risponde a: e' viva? quando finisce? sta
# imparando? il computer regge? se cade, riparte? Legge soltanto, con i file aperti in condivisione
# completa: non puo' ostacolare l'addestramento, che li sostituisce mentre gira.
# Fonti: <Cartella>\fold_<Fold> (avanzamento.json, latest, latest_parziale, cambio_perdita.json) e i
# registri ztemp\log\<Nome>*. Se la corsa ne prosegue un'altra con una perdita diversa
# (scripts\cambia_perdita.py), mostra anche le epoche di quella.
# Un solo colore per i dati; verde, arancio e vermiglio dicono lo stato, sempre con una parola o un
# simbolo accanto.
# Ctrl+C chiude solo la finestra. -UnaVolta stampa il riepilogo in testo semplice; con
# -Dimensione 120x30 stampa invece un fotogramma del cruscotto.
param(
    [string]$Cartella = 'models\h_6h_5g_globale_crps',
    [string]$Fold = '94',
    [string]$Nome = 'a27_addestramento',
    [int]$Secondi = 10,
    [switch]$UnaVolta,
    [string]$Dimensione = '',
    [string]$Radice = ''
)
$ErrorActionPreference = 'Stop'
if (-not $Radice) {
    # La prima cartella, salendo da qui, con configs e src: vale in ztemp e in scripts\igpu.
    $Radice = $PSScriptRoot
    while (-not ((Test-Path "$Radice\configs") -and (Test-Path "$Radice\src"))) { $Radice = Split-Path $Radice }
}
$cartellaCorsa = Join-Path $Radice "$Cartella\fold_$Fold"
$cartellaLog = Join-Path $Radice 'ztemp\log'
$fileLog = Join-Path $cartellaLog "$Nome.log"
$fileAvanzamento = Join-Path $cartellaCorsa 'avanzamento.json'
$italiano = [Globalization.CultureInfo]::GetCultureInfo('it-IT')
$neutra = [Globalization.CultureInfo]::InvariantCulture
Add-Type -AssemblyName Microsoft.VisualBasic
$computer = New-Object Microsoft.VisualBasic.Devices.ComputerInfo

# --- Testo, simboli e tinte (il sorgente resta ASCII) ---------------------------------------------
$esc = [string][char]27
$fine = "${esc}[0m"
$ansi = "${esc}\[[0-9;]*m"
$segno = @{
    pieno = [string][char]0x25CF; mezzo = [string][char]0x25D0; quadro = [string][char]0x25A0
    su = [string][char]0x25B2; rombo = [string][char]0x25C6; spunta = [string][char]0x2713
    puntini = [string][char]0x2026; meno = [string][char]0x2212
    tratti = [string][char]0x2504; taglio = [string][char]0x250A; filo = [string][char]0x2500
    lato = [string][char]0x2502; blocco = [string][char]0x2588; gradi = "$([char]0xB0)C"
}
# Azzurro, verde, arancio e vermiglio della tavolozza Okabe-Ito, distinguibili anche dai daltonici.
$tinte = @{
    normale = ''; forte = "${esc}[1m"; tenue = "${esc}[38;2;138;146;156m"; bordo = "${esc}[38;2;64;72;82m"
    dato = "${esc}[38;2;86;180;233m"; bene = "${esc}[1;38;2;0;158;115m"
    attenzione = "${esc}[1;38;2;230;159;0m"; allarme = "${esc}[1;38;2;0;0;0;48;2;213;94;0m"
}
$fondoBarra = "${esc}[48;2;38;44;52m"
$bitBraille = 0x01, 0x02, 0x04, 0x40, 0x08, 0x10, 0x20, 0x80

function Format-Tinta([string]$tinta, [string]$testo) {
    if ($testo -and $tinte[$tinta]) { return $tinte[$tinta] + $testo + $fine }
    return $testo
}

function ConvertTo-Accenti([string]$testo) {
    # "e'" e "piu'" diventano lettere accentate; l'apostrofo di "l'epoca" resta.
    $testo = [regex]::Replace($testo, "(?<=ch)e'(?!\w)", [string][char]0xE9)
    foreach ($coppia in @(('a', 0xE0), ('e', 0xE8), ('i', 0xEC), ('o', 0xF2), ('u', 0xF9))) {
        $testo = [regex]::Replace($testo, "$($coppia[0])'(?!\w)", [string][char]$coppia[1])
    }
    return $testo
}

function Set-Larghezza([string]$testo, [int]$larghezza) {
    # Riempie o taglia contando solo i caratteri visibili.
    $visibili = ($testo -replace $ansi, '').Length
    if ($visibili -le $larghezza) { return $testo + (' ' * ($larghezza - $visibili)) }
    $uscita = New-Object Text.StringBuilder
    $scritti = 0
    foreach ($pezzo in [regex]::Matches($testo, "$ansi|.")) {
        if ($pezzo.Value[0] -eq [char]27) { [void]$uscita.Append($pezzo.Value); continue }
        if ($scritti -lt $larghezza - 1) { [void]$uscita.Append($pezzo.Value) }
        elseif ($scritti -eq $larghezza - 1) { [void]$uscita.Append($segno.puntini) }
        $scritti++
    }
    return $uscita.ToString()
}

function Join-Estremi([string]$sinistra, [string]$destra, [int]$larghezza) {
    $spazio = $larghezza - ($destra -replace $ansi, '').Length
    return (Set-Larghezza $sinistra $spazio) + $destra
}

function Format-Numero([double]$valore, [int]$decimali) { $valore.ToString("N$decimali", $italiano) }

function Format-Segno([double]$valore, [int]$decimali) {
    # Con il segno sempre scritto; il meno tipografico e' largo quanto il piu'.
    $testo = Format-Numero ([math]::Abs($valore)) $decimali
    if ([double]::Parse($testo, $italiano) -eq 0) { return $testo }
    if ($valore -lt 0) { return $segno.meno + $testo }
    return "+$testo"
}

function Format-Durata([double]$secondi) {
    # Stima, non cronometro: arrotondata a 5 minuti, a giorni interi oltre le 48 ore.
    if ($secondi -ge 172800) { return '{0} giorni' -f [int][math]::Round($secondi / 86400) }
    $minuti = [int][math]::Max(5, 5 * [math]::Round($secondi / 300))
    if ($minuti -lt 60) { return "$minuti minuti" }
    return '{0} h {1:00} min' -f [int][math]::Floor($minuti / 60), ($minuti % 60)
}

function Format-Orario([datetime]$ora) { $ora.ToString('H:mm', $italiano) }

function Format-Cadute { if ($memoria.cadute.Count -eq 1) { '1 caduta' } else { "$($memoria.cadute.Count) cadute" } }

# --- Lettura dei file -----------------------------------------------------------------------------
function Open-Condiviso([string]$percorso) {
    New-Object IO.FileStream($percorso, [IO.FileMode]::Open, [IO.FileAccess]::Read,
        [IO.FileShare]'ReadWrite, Delete')
}

function Read-Testo([string]$percorso) {
    if (-not (Test-Path -LiteralPath $percorso)) { return '' }
    $flusso = Open-Condiviso $percorso
    try { return (New-Object IO.StreamReader($flusso, [Text.Encoding]::UTF8)).ReadToEnd() }
    finally { $flusso.Dispose() }
}

function Read-Json([string]$percorso) {
    $testo = Read-Testo $percorso
    if ($testo) { return $testo | ConvertFrom-Json }
}

function Get-Firma([string]$percorso) {
    $file = New-Object IO.FileInfo $percorso
    if ($file.Exists) { return '{0}/{1};' -f $file.LastWriteTimeUtc.Ticks, $file.Length }
    return '-;'
}

function Read-Nuovo($coda, [string]$percorso, [long]$massimo) {
    # Le righe intere aggiunte dall'ultima lettura; la prima volta parte dagli ultimi <massimo> byte.
    if (-not (Test-Path -LiteralPath $percorso)) { return }
    $flusso = Open-Condiviso $percorso
    try {
        if ($coda.percorso -ne $percorso -or $flusso.Length -lt $coda.posizione) {
            $coda.percorso = $percorso; $coda.resto = ''
            $coda.posizione = [math]::Max([long]0, $flusso.Length - $massimo)
        }
        [void]$flusso.Seek($coda.posizione, [IO.SeekOrigin]::Begin)
        $testo = $coda.resto + (New-Object IO.StreamReader($flusso, [Text.Encoding]::UTF8)).ReadToEnd()
        $coda.posizione = $flusso.Position
    } finally { $flusso.Dispose() }
    $righe = $testo -split "`r?`n"
    $coda.resto = $righe[-1]
    if ($righe.Count -gt 1) { $righe[0..($righe.Count - 2)] }
}

# --- Dati: riletti solo quando i file cambiano ----------------------------------------------------
$misure = @(
    @{ nome = 'Temperatura'; chiave = 't2m_mae_celsius'; unita = $segno.gradi; decimali = 2; fattore = 1 }
    @{ nome = 'Temperatura a 1 km'; chiave = 'innesto_t2m_mae'; unita = $segno.gradi; decimali = 2; fattore = 1 }
    @{ nome = 'Vento'; chiave = 'wind_speed_mae_m_s'; unita = 'm/s'; decimali = 2; fattore = 1 }
    @{ nome = 'Nuvole'; chiave = 'tcc_mae_percentage_points'; unita = 'punti'; decimali = 1; fattore = 1 }
    @{ nome = "Pioggia, si' o no"; chiave = 'tp_brier'; unita = 'Brier'; decimali = 3; fattore = 1 }
    @{ nome = "Pioggia, quantita'"; chiave = 'tp_amount_mae_mm'; unita = 'mm'; decimali = 2; fattore = 1 }
    @{ nome = 'Quota di neve'; chiave = 'sf_fraction_mae'; unita = 'punti'; decimali = 1; fattore = 100 }
)
$memoria = @{
    firmaStoria = ''; storia = @(); migliore = 0
    firmaParziale = ''; salvataggio = $null; lossParziale = $null
    firmaLog = ''; avvii = 0; tentativo = 0; primoAvvio = $null; cadute = @(); ultimaRiga = ''
    codaLog = @{}; ritmoAperto = $false; precedente = $null; attesa = $null; gpu = $null; tettoGpu = $null
    fineAddestramento = ''
    ritmi = @{ addestramento = New-Object System.Collections.Generic.List[double]
        validazione = New-Object System.Collections.Generic.List[double] }
    codaRam = @{}; ram = New-Object System.Collections.Generic.List[double]
    processo = $null; oraSensori = [datetime]::MinValue; watt = $null; gradi = $null
}
$testoConfig = Read-Testo (Join-Path $Radice "configs\$(Split-Path $Cartella -Leaf).yaml")
$epocheTotali = if ($testoConfig -match '(?m)^\s*epochs:\s*(\d+)') { [int]$Matches[1] } else { 200 }
$pazienza = if ($testoConfig -match 'early_stopping_patience:\s*(\d+)') { [int]$Matches[1] } else { 30 }

function ConvertTo-Epoca($record, [int]$corsa) {
    $validazione = $record.val_components
    $valori = @{}
    foreach ($misura in $misure) { $valori[$misura.chiave] = $validazione.($misura.chiave) }
    [pscustomobject]@{ numero = [int]$record.epoch + 1; corsa = $corsa; loss = [double]$record.train_loss
        val = [double]$record.val_loss; valori = $valori }
}

function Update-Storia {
    $fileStato = Join-Path $cartellaCorsa 'latest\training_state.json'
    $fileCambio = Join-Path $cartellaCorsa 'cambio_perdita.json'
    $firma = (Get-Firma $fileStato) + (Get-Firma $fileCambio)
    if ($firma -eq $memoria.firmaStoria) { return }
    $epoche = New-Object System.Collections.Generic.List[object]
    $cambio = Read-Json $fileCambio
    if ($cambio) {
        $origine = Read-Json (Join-Path $cambio.sorgente 'latest\training_state.json')
        foreach ($record in @($origine.history)) {
            if ($record -and $record.epoch -le $cambio.epoca) { $epoche.Add((ConvertTo-Epoca $record 0)) }
        }
    }
    $stato = Read-Json $fileStato
    foreach ($record in @($stato.history)) { if ($record) { $epoche.Add((ConvertTo-Epoca $record 1)) } }
    $memoria.storia = $epoche.ToArray()
    $memoria.migliore = if (@($stato.history).Count -and $null -ne $stato.best_epoch) { $stato.best_epoch + 1 } else { 0 }
    $memoria.firmaStoria = $firma
}

function Update-Salvataggio {
    $parziale = Join-Path $cartellaCorsa 'latest_parziale\training_state.json'
    $finale = Join-Path $cartellaCorsa 'latest\training_state.json'
    $firma = (Get-Firma $parziale) + (Get-Firma $finale)
    if ($firma -eq $memoria.firmaParziale) { return }
    $salvataggio = $null; $loss = $null
    if (Test-Path -LiteralPath $finale) {
        $salvataggio = @{ ora = (Get-Item -LiteralPath $finale).LastWriteTime; epoca = 0; passi = 0 }
    }
    $testo = Read-Testo $parziale
    if ($testo -match '"passi_fatti":\s*(\d+)') {
        $passi = [int]$Matches[1]
        $ora = (Get-Item -LiteralPath $parziale).LastWriteTime
        if (-not $salvataggio -or $ora -gt $salvataggio.ora) {
            $epoca = [int][regex]::Match($testo, '"epoch":\s*(\d+)').Groups[1].Value + 1
            $salvataggio = @{ ora = $ora; epoca = $epoca; passi = $passi }
            # In ogni passo il primo numero e' la perdita totale, gli altri i suoi termini.
            $inizio = $testo.IndexOf('"perdite_passo"')
            $totali = [regex]::Matches($testo.Substring($inizio), '\[\s*(-?\d[\d.eE+-]*)\s*,')
            if ($totali.Count) {
                $somma = 0.0
                foreach ($totale in $totali) { $somma += [double]::Parse($totale.Groups[1].Value, $neutra) }
                $loss = @{ epoca = $epoca; passi = $totali.Count; media = $somma / $totali.Count }
            }
        }
    }
    $memoria.salvataggio = $salvataggio; $memoria.lossParziale = $loss; $memoria.firmaParziale = $firma
}

function Update-Registro {
    $firma = Get-Firma $fileLog
    if ($firma -eq $memoria.firmaLog) { return }
    $righe = @((Read-Testo $fileLog) -split "`r?`n" | Where-Object { $_ })
    $memoria.avvii = 0; $memoria.primoAvvio = $null
    $cadute = foreach ($riga in $righe) {
        if ($riga -match '^(\S+) avvio, tentativo (\d+)') {
            $memoria.avvii++; $memoria.tentativo = [int]$Matches[2]
            if (-not $memoria.primoAvvio) { $memoria.primoAvvio = [datetime]$Matches[1] }
        } elseif ($riga -match '^(\S+) addestramento uscito con (-?\d+)' -and $Matches[2] -ne '0') {
            [datetime]$Matches[1]
        }
    }
    $memoria.cadute = @($cadute)
    $memoria.ultimaRiga = if ($righe.Count) { $righe[-1] } else { '' }
    $memoria.firmaLog = $firma
}

function Add-RigaRitmo([string]$riga) {
    # Secondi a lotto di ogni tratto da 64, dalle ore delle righe [anticipo ...].
    if ($riga -match '^\[anticipo (\d\d:\d\d:\d\d)\] (addestramento|validazione)( finita)?: (\d+) lotti.* attesa media ([\d.]+) s') {
        $ora = [TimeSpan]$Matches[1]; $fase = $Matches[2]; $lotti = [int]$Matches[4]; $finita = [bool]$Matches[3]
        if ($fase -eq 'addestramento') { $memoria.attesa = [double]::Parse($Matches[5], $neutra) }
        $prima = $memoria.precedente
        if ($prima -and $prima.fase -eq $fase -and -not $finita -and $lotti - $prima.lotti -eq 64) {
            $durata = ($ora - $prima.ora).TotalSeconds
            if ($durata -lt 0) { $durata += 86400 }
            $memoria.ritmi[$fase].Add($durata / 64)
        }
        # Finita una fase, la successiva riparte da zero lotti.
        if ($finita) { $fase = if ($fase -eq 'addestramento') { 'validazione' } else { 'addestramento' }; $lotti = 0 }
        $memoria.precedente = @{ fase = $fase; lotti = $lotti; ora = $ora }
    } elseif ($riga -match '^\[riprese (\d\d:\d\d:\d\d)\] .*fine addestramento salvato') {
        $memoria.precedente = @{ fase = 'validazione'; lotti = 0; ora = [TimeSpan]$Matches[1] }
        $memoria.fineAddestramento = Format-Orario ([datetime]$Matches[1])
    }
}

function Update-Ritmo {
    $attuale = "$fileLog.$($memoria.tentativo).err"
    if (-not $memoria.ritmoAperto) {
        # All'apertura valgono anche i tratti misurati nei tentativi e nelle corse precedenti.
        $memoria.ritmoAperto = $true
        $prima = if (Test-Path $cartellaLog) {
            [IO.Directory]::GetFiles($cartellaLog, "$Nome.log.*.err", 'AllDirectories') |
                Where-Object { $_ -ne $attuale } | ForEach-Object { [IO.FileInfo]$_ } |
                Sort-Object LastWriteTime | Select-Object -Last 3
        }
        foreach ($file in $prima) {
            $memoria.precedente = $null
            foreach ($riga in Read-Nuovo @{} $file.FullName 1MB) { if (-not $riga.StartsWith('[xpu')) { Add-RigaRitmo $riga } }
        }
    }
    if ($memoria.codaLog.percorso -ne $attuale) { $memoria.precedente = $null }
    $rigaGpu = ''
    foreach ($riga in Read-Nuovo $memoria.codaLog $attuale 1MB) {
        if (-not $riga.StartsWith('[xpu')) { Add-RigaRitmo $riga; continue }
        $rigaGpu = $riga
        if ($riga -match 'tetto allocatore ([\d.]+)') { $memoria.tettoGpu = [double]::Parse($Matches[1], $neutra) }
    }
    if ($rigaGpu -match 'picco allocata ([\d.]+)') { $memoria.gpu = [double]::Parse($Matches[1], $neutra) }
}

function Update-Ram {
    foreach ($riga in Read-Nuovo $memoria.codaRam (Join-Path $cartellaLog "${Nome}_memoria.csv.$($memoria.tentativo)") 40KB) {
        $campi = $riga.Split(',')
        if ($campi.Count -gt 2 -and $campi[0] -match '^\d\d:') { $memoria.ram.Add([double]::Parse($campi[1], $neutra)) }
    }
    if ($memoria.ram.Count -gt 720) { $memoria.ram.RemoveRange(0, $memoria.ram.Count - 720) }
}

function Update-Sensori {
    # Potenza e temperatura spiegano i rallentamenti; una lettura al minuto. Senza sensori restano vuote.
    if (((Get-Date) - $memoria.oraSensori).TotalSeconds -lt 60) { return }
    $memoria.oraSensori = Get-Date; $memoria.watt = $null; $memoria.gradi = $null
    try {
        $potenza = Get-CimInstance Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter -Filter "Name LIKE '%PKG'" |
            Measure-Object Power -Maximum
        if ($potenza.Maximum) { $memoria.watt = $potenza.Maximum / 1000 }
        $calore = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation |
            Measure-Object HighPrecisionTemperature -Maximum
        if ($calore.Maximum) { $memoria.gradi = $calore.Maximum / 10 - 273.15 }
    } catch { return }
}

function Get-Processo {
    # Riusa il processo gia' trovato finche' e' vivo: chiederlo a CIM ogni volta costa molto di piu'.
    $noto = $memoria.processo
    if ($noto) {
        $vivo = Get-Process -Id $noto.id -ErrorAction SilentlyContinue
        if ($vivo -and $vivo.ProcessName -like 'python*') { return $noto }
        $memoria.processo = $null
    }
    if (-not $script:lanciatore) { return $null }
    $figlio = Get-CimInstance Win32_Process -Filter "ParentProcessId=$script:lanciatore AND Name='python.exe'" |
        Select-Object -First 1
    if ($figlio) { $memoria.processo = @{ id = [int]$figlio.ProcessId; avvio = $figlio.CreationDate } }
    return $memoria.processo
}

function Get-Intervallo($ritmi) {
    # Ritmo tipico (ultimi 8 tratti) e intervallo: minimo e massimo delle medie a coppie sugli ultimi
    # 24. Sui 180 tratti registrati da A27 fino al 22/12/2026 il ritmo vero delle 1-3 ore seguenti cade
    # nell'intervallo circa 8 volte su 10.
    if (-not $ritmi.Count) { return $null }
    $ultimi = @($ritmi | Select-Object -Last 24)
    $coppie = @(for ($i = 1; $i -lt $ultimi.Count; $i++) { ($ultimi[$i - 1] + $ultimi[$i]) / 2 })
    if (-not $coppie.Count) { $coppie = @($ultimi[0]) }
    $estremi = $coppie | Measure-Object -Minimum -Maximum
    @{ tipico = ($ultimi | Select-Object -Last 8 | Measure-Object -Average).Average
        basso = $estremi.Minimum; alto = $estremi.Maximum; tratti = [double[]]$ultimi
        ore = ($ultimi | Measure-Object -Sum).Sum * 64 / 3600 }
}

function Get-Stato($d) {
    # Dal processo vero (figlio del lanciatore), dall'eta' dell'avanzamento e dal registro.
    $eta = if ($d.aggiornato) { ($d.adesso - $d.aggiornato).TotalSeconds } else { [double]::PositiveInfinity }
    $minuti = [int][math]::Floor([math]::Min(1e6, $eta / 60))
    if ($d.processo) {
        if ($d.aggiornato -lt $d.processo.avvio) {
            return @{ parola = 'IN AVVIO'; simbolo = $segno.mezzo; tinta = 'attenzione'
                dettaglio = "prepara dati e GPU dalle $(Format-Orario $d.processo.avvio), di solito bastano 6 minuti" }
        }
        if ($eta -le 120) {
            return @{ parola = 'ATTIVA'; simbolo = $segno.pieno; tinta = 'bene'; viva = $true
                dettaglio = 'ultimo avanzamento {0:N0} s fa' -f [math]::Max(0, $eta) }
        }
        $poi = if ($d.sorveglianza) { 'a 20 la sorveglianza la riavvia' } else { 'con la sorveglianza spenta non riparte' }
        return @{ parola = 'ATTIVA MA FERMA'; simbolo = $segno.su; tinta = $(if ($eta -lt 1200) { 'attenzione' } else { 'allarme' })
            dettaglio = "nessun avanzamento da $minuti minuti: $poi" }
    }
    if ($memoria.ultimaRiga -match 'uscito con 0$') {
        return @{ parola = 'FINITA'; simbolo = $segno.spunta; tinta = 'bene'; dettaglio = 'addestramento completato' }
    }
    if ($d.lanciatore -and $memoria.ultimaRiga -match '^(\S+) addestramento uscito con (-?\d+)') {
        $caduta = [datetime]$Matches[1]
        $attesa = [math]::Max(0, 30 - ($d.adesso - $caduta).TotalSeconds)
        return @{ parola = 'CADUTA'; simbolo = $segno.su; tinta = 'attenzione'
            dettaglio = 'alle {0} (codice {1}), riparte da sola{2}' -f (Format-Orario $caduta), $Matches[2], $(if ($attesa) { ' fra {0:N0} s' -f $attesa }) }
    }
    if ($d.lanciatore) {
        return @{ parola = 'IN PARTENZA'; simbolo = $segno.mezzo; tinta = 'attenzione'; dettaglio = 'il lanciatore avvia un tentativo' }
    }
    if ($d.pausa) {
        return @{ parola = 'IN PAUSA'; simbolo = $segno.quadro; tinta = 'forte'; dettaglio = 'fermata apposta, non riparte da sola' }
    }
    $poi = if ($d.sorveglianza) { 'la sorveglianza lo riavvia entro un minuto' } else { 'nessuno la riavvia' }
    return @{ parola = 'FERMA'; simbolo = $segno.quadro; tinta = 'allarme'; dettaglio = "lanciatore chiuso: $poi" }
}

function Get-Dati {
    Update-Registro; Update-Storia; Update-Salvataggio; Update-Ritmo; Update-Ram; Update-Sensori
    $adesso = Get-Date
    $filePid = Join-Path $cartellaLog "$Nome.pid"
    $script:lanciatore = 0
    $numero = 0
    if ([int]::TryParse((Read-Testo $filePid).Trim([char]0xFEFF, ' ', "`r", "`n"), [ref]$numero)) {
        $chi = Get-Process -Id $numero -ErrorAction SilentlyContinue
        if ($chi -and $chi.ProcessName -like 'powershell*') { $script:lanciatore = $numero }
    }
    $battito = New-Object IO.FileInfo (Join-Path $cartellaLog 'a27_sorveglianza.battito')
    $d = @{
        adesso = $adesso; lanciatore = $script:lanciatore; processo = Get-Processo
        pausa = Test-Path (Join-Path $cartellaLog 'a27_FERMA')
        sorveglianza = $battito.Exists -and ($adesso - $battito.LastWriteTime).TotalSeconds -lt 180
        ramLibera = $computer.AvailablePhysicalMemory / 1GB; ramTotale = $computer.TotalPhysicalMemory / 1GB
        disco = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Radice))).AvailableFreeSpace / 1GB
        ritmo = Get-Intervallo $memoria.ritmi.addestramento; ritmoVal = Get-Intervallo $memoria.ritmi.validazione
        aggiornato = $null; avviso = @()
    }
    $avanzamento = $null
    if (Test-Path -LiteralPath $fileAvanzamento) {
        $avanzamento = Read-Json $fileAvanzamento
        $d.aggiornato = (Get-Item -LiteralPath $fileAvanzamento).LastWriteTime
    }
    $d.stato = Get-Stato $d
    if ($avanzamento) {
        # Ogni fase pesa il suo tempo: lotti per secondi a lotto. Senza misure la validazione vale meta'.
        $secondiAdd = if ($d.ritmo) { $d.ritmo.tipico } else { 1.0 }
        $secondiVal = if ($d.ritmo -and $d.ritmoVal) { $d.ritmoVal.tipico } else { 0.5 * $secondiAdd }
        $tempi = @(foreach ($fase in $avanzamento.fasi) {
            $fase.totale * $(if ($fase.nome -eq 'addestramento') { $secondiAdd } else { $secondiVal }) })
        $fatto = 0.0
        for ($i = 0; $i -lt $avanzamento.indice_fase; $i++) { $fatto += $tempi[$i] }
        $fatto += $tempi[$avanzamento.indice_fase] * $avanzamento.fatti / [math]::Max(1, $avanzamento.totale)
        $durata = ($tempi | Measure-Object -Sum).Sum
        $d.epoca = [int]$avanzamento.epoca + 1
        $d.addestra = $avanzamento.fase -eq 'addestramento'
        $d.fatti = [int]$avanzamento.fatti; $d.totale = [int]$avanzamento.totale
        $d.fase = [int]$avanzamento.indice_fase + 1; $d.fasi = @($avanzamento.fasi).Count
        $d.parteEpoca = $fatto / $durata; $d.quotaAddestramento = $tempi[0] / $durata
        $d.parteCorsa = ($avanzamento.epoca + $d.parteEpoca) / $epocheTotali
        if ($d.ritmo -and $d.stato.viva) {
            $resto = $durata - $fatto
            $restoCorsa = $resto + ($epocheTotali - $d.epoca) * $durata
            $d.restoEpoca = $resto; $d.restoCorsa = $restoCorsa
            $veloce = $d.ritmo.basso / $d.ritmo.tipico; $lento = $d.ritmo.alto / $d.ritmo.tipico
            $passo = [TimeSpan]::FromMinutes(5).Ticks
            $prima = $d.aggiornato.AddSeconds($resto * $veloce); $dopo = $d.aggiornato.AddSeconds($resto * $lento)
            $d.fineEpoca = @((New-Object datetime ([long][math]::Floor($prima.Ticks / $passo) * $passo)),
                (New-Object datetime ([long][math]::Ceiling($dopo.Ticks / $passo) * $passo)))
            $d.fineCorsa = $adesso.AddSeconds($restoCorsa)
        }
    }
    $d.chiuse = if ($memoria.storia.Count) { $memoria.storia[-1].numero } else { 0 }
    $d.senza = if ($memoria.migliore) { $d.chiuse - $memoria.migliore } else { 0 }
    $salvataggio = $memoria.salvataggio
    if ($salvataggio -and $avanzamento) {
        $salvati = if ($salvataggio.epoca -eq $d.epoca) { $salvataggio.passi } else { 0 }
        # In validazione si riprende dalla fine dell'addestramento: nessun passo a rischio.
        $d.aRischio = if ($d.addestra) { [math]::Max(0, $d.fatti - $salvati) } else { 0 }
    }
    $recenti = @($memoria.cadute | Where-Object { ($adesso - $_).TotalMinutes -lt 60 }).Count
    # Meno di 0,5 GB liberi: e' successo in un campione su mille fra il 19 e il 22/12.
    if ($d.ramLibera -lt 0.5) { $d.avviso += "RAM quasi finita ($(Format-Numero $d.ramLibera 1) GB): l'addestramento rallenta" }
    if ($d.disco -lt 5) { $d.avviso += "disco quasi pieno ($(Format-Numero $d.disco 1) GB)" }
    # In corsa ne usa 22-27; a coperchio chiuso, o troppo caldo, Windows lo tiene a 10.
    if ($d.stato.viva -and $d.addestra -and $memoria.watt -and $memoria.watt -lt 13) {
        $d.avviso += "processore limitato a $(Format-Numero $memoria.watt 0) W: coperchio chiuso o troppo caldo"
    }
    if ($recenti -ge 3) { $d.avviso += "$recenti cadute nell'ultima ora" }
    if ($d.processo -and -not $d.sorveglianza) { $d.avviso += 'sorveglianza spenta: un blocco non verrebbe riavviato' }
    return $d
}

# --- Elementi grafici -----------------------------------------------------------------------------
function Format-Barra([double]$parte, [int]$larghezza) {
    # Ottavi di blocco sul fondo della pista: si muove ogni 1/8 di carattere.
    $ottavi = [int][math]::Floor([math]::Min(1.0, [math]::Max(0.0, $parte)) * $larghezza * 8)
    $testo = $segno.blocco * [int][math]::Floor($ottavi / 8)
    if ($ottavi % 8) { $testo += [string][char](0x2590 - $ottavi % 8) }
    return $tinte.dato + $fondoBarra + $testo + (' ' * ($larghezza - $testo.Length)) + $fine
}

function New-Linea([double[]]$valori, [int]$larghezza, [int]$altezza, [double]$taglio = -1) {
    # Spezzata in braille, 2x4 punti per carattere. <taglio>: posizione, in indici dei valori, della
    # riga verticale. Alta piu' di una riga, la linea e' spessa due punti e l'ultimo valore ha un cerchio.
    $celle = New-Object 'int[]' ($larghezza * $altezza)
    $estremi = $valori | Measure-Object -Minimum -Maximum
    $ampiezza = [math]::Max($estremi.Maximum - $estremi.Minimum, 1e-9)
    $passoX = if ($valori.Count -gt 1) { (2.0 * $larghezza - 1) / ($valori.Count - 1) } else { 0.0 }
    $spessore = if ($altezza -gt 1) { 2 } else { 1 }
    $xPrima = -1; $yPrima = 0
    for ($i = 0; $i -lt $valori.Count; $i++) {
        $x = [int][math]::Round($i * $passoX)
        $y = [int][math]::Round(($estremi.Maximum - $valori[$i]) / $ampiezza * (4 * $altezza - $spessore))
        if ($xPrima -lt 0) { $xPrima = $x; $yPrima = $y }
        $passi = [math]::Max(1, [math]::Max([math]::Abs($x - $xPrima), [math]::Abs($y - $yPrima)))
        for ($k = 0; $k -le $passi; $k++) {
            $px = [int][math]::Round($xPrima + ($x - $xPrima) * $k / $passi)
            $py = [int][math]::Round($yPrima + ($y - $yPrima) * $k / $passi)
            for ($s = 0; $s -lt $spessore; $s++) {
                $cella = (($py + $s) -shr 2) * $larghezza + ($px -shr 1)
                $celle[$cella] = $celle[$cella] -bor $bitBraille[($px -band 1) * 4 + (($py + $s) -band 3)]
            }
        }
        $xPrima = $x; $yPrima = $y
    }
    $cellaFinale = if ($altezza -gt 1) { ($yPrima -shr 2) * $larghezza + ($xPrima -shr 1) } else { -1 }
    $colonnaTaglio = if ($taglio -ge 0) { [int][math]::Round($taglio * $passoX) -shr 1 } else { -1 }
    for ($r = 0; $r -lt $altezza; $r++) {
        $riga = New-Object Text.StringBuilder
        for ($c = 0; $c -lt $larghezza; $c++) {
            $cella = $r * $larghezza + $c
            if ($cella -eq $cellaFinale) { [void]$riga.Append($tinte.forte + $segno.pieno + $fine) }
            elseif ($celle[$cella]) { [void]$riga.Append([char](0x2800 + $celle[$cella])) }
            elseif ($c -eq $colonnaTaglio) { [void]$riga.Append("$fine$($tinte.tenue)$($segno.taglio)$fine$($tinte.dato)") }
            else { [void]$riga.Append(' ') }
            if ($cella -eq $cellaFinale) { [void]$riga.Append($tinte.dato) }
        }
        $tinte.dato + $riga.ToString() + $fine
    }
}

function New-Riquadro([string]$titolo, [string]$nota, $righe, [int]$larghezza, [int]$altezza) {
    # <altezza> conta le righe interne; il titolo e la nota stanno nel bordo e non ne occupano.
    $coda = if ($nota) { ' ' + (Format-Tinta 'tenue' $nota) + ' ' + (Format-Tinta 'bordo' $segno.filo) } else { '' }
    $filo = $larghezza - 5 - $titolo.Length - $(if ($nota) { $nota.Length + 3 } else { 0 })
    (Format-Tinta 'bordo' ([string][char]0x256D + $segno.filo)) + ' ' + (Format-Tinta 'forte' $titolo) + ' ' +
        (Format-Tinta 'bordo' ($segno.filo * [math]::Max(0, $filo))) + $coda + (Format-Tinta 'bordo' ([string][char]0x256E))
    $lato = Format-Tinta 'bordo' $segno.lato
    for ($i = 0; $i -lt $altezza; $i++) {
        $testo = if ($i -lt @($righe).Count) { @($righe)[$i] } else { '' }
        "$lato $(Set-Larghezza $testo ($larghezza - 4)) $lato"
    }
    Format-Tinta 'bordo' ([string][char]0x2570 + ($segno.filo * ($larghezza - 2)) + [string][char]0x256F)
}

function Join-Affiancati($primo, $secondo) {
    for ($i = 0; $i -lt $primo.Count; $i++) { "$($primo[$i]) $($secondo[$i])" }
}

# --- Riquadri -------------------------------------------------------------------------------------
function Get-RigheAvanzamento($d, [int]$larghezza) {
    if (-not $d.epoca) { return "in attesa del primo avanzamento dell'addestramento" }
    # Sotto gli 80 caratteri niente colonna di destra: l'ora di fine prende il posto del dettaglio.
    $destra = if ($larghezza -ge 80) { 36 } else { 0 }
    $lunga = [math]::Max(4, $larghezza - 18 - $destra)
    # La barra dell'epoca ha due tratti, addestramento e validazione, lunghi quanto il tempo che prendono.
    $primo = [int][math]::Round(($lunga - 1) * $d.quotaAddestramento)
    $barra = (Format-Barra ($d.parteEpoca / $d.quotaAddestramento) $primo) + ' ' +
        (Format-Barra (($d.parteEpoca - $d.quotaAddestramento) / (1 - $d.quotaAddestramento)) ($lunga - 1 - $primo))
    $passo = '{0} di {1}' -f (Format-Numero $d.fatti 0), (Format-Numero $d.totale 0)
    $fase = if ($d.addestra) { "addestramento, passo $passo; poi la validazione" } else { "validazione, lotto $passo; addestramento finito" }
    if ($lunga -lt 46) { $fase = $fase.Split(';')[0] }
    $fineEpoca = ''; $fineCorsa = ''; $restoEpoca = ''; $restoCorsa = ''
    if ($d.fineEpoca) {
        $fineEpoca = 'fine fra le {0} e le {1}' -f (Format-Orario $d.fineEpoca[0]), (Format-Orario $d.fineEpoca[1])
        $fineCorsa = "epoca $epocheTotali verso il $($d.fineCorsa.ToString('d MMMM', $italiano))"
        $restoEpoca = 'mancano circa ' + (Format-Durata $d.restoEpoca)
        $restoCorsa = "mancano $(Format-Durata $d.restoCorsa), senza pause"
    } elseif ($d.stato.viva) { $fineEpoca = 'stima dopo i primi 64 passi' }
    $chiuse = "$($d.chiuse) epoche chiuse su $epocheTotali"
    if ($lunga -ge 58) { $chiuse += "; si ferma dopo $pazienza senza migliorare (ora $($d.senza))" }
    if (-not $destra) {
        if ($fineEpoca) { $fase = $fineEpoca; $chiuse = $fineCorsa }
        $fineEpoca = ''; $fineCorsa = ''; $restoEpoca = ''; $restoCorsa = ''
    }
    (Set-Larghezza (Format-Tinta 'forte' "Epoca $($d.epoca)") 10) + $barra +
        ('{0,6}  ' -f ('{0:N0}%' -f [math]::Floor(100 * $d.parteEpoca))) + (Format-Tinta 'forte' $fineEpoca)
    (' ' * 10) + (Set-Larghezza (Format-Tinta 'tenue' $fase) ($lunga + 8)) + (Format-Tinta 'tenue' $restoEpoca)
    (Set-Larghezza (Format-Tinta 'forte' 'Corsa') 10) + (Format-Barra $d.parteCorsa $lunga) +
        ('{0,6}  ' -f ((Format-Numero (100 * $d.parteCorsa) 1) + '%')) + (Format-Tinta 'forte' $fineCorsa)
    (' ' * 10) + (Set-Larghezza (Format-Tinta 'tenue' $chiuse) ($lunga + 8)) + (Format-Tinta 'tenue' $restoCorsa)
}

function Format-Variazione($nuovo, $vecchio) {
    # Gli errori scendono quando il modello migliora: il colore segnala solo i peggioramenti.
    if ($null -eq $nuovo -or -not $vecchio) { return '' }
    $percento = 100 * ($nuovo / $vecchio - 1)
    $testo = '{0,11}' -f ((Format-Segno $percento 1) + '%')
    if ([math]::Round($percento, 1) -gt 0) { return Format-Tinta 'attenzione' ('{0,11}' -f "$($segno.su) $((Format-Segno $percento 1))%") }
    return $testo
}

function Add-Ingrandimento($linea, [double[]]$valori, [int]$larghezza) {
    # La discesa iniziale schiaccia le ultime epoche: si ridisegnano ingrandite nell'angolo in alto a
    # destra, ma solo dove la curva lascia libero lo spazio.
    $quante = 10
    $largo = [int][math]::Floor($larghezza * 0.44)
    if ($valori.Count -lt 2 * $quante -or $largo -lt 20) { return $linea }
    $da = $larghezza - $largo
    $nude = @($linea | ForEach-Object { $_ -replace $ansi, '' })
    $libere = 0
    while ($libere -lt $nude.Count -and -not $nude[$libere].Substring($da - 1).Trim()) { $libere++ }
    # Una riga di titolo, almeno tre di curva e una vuota che la stacca da quella sotto.
    $alto = [math]::Min(7, $libere - 2)
    if ($alto -lt 3) { return $linea }
    $ultimi = [double[]]@($valori | Select-Object -Last $quante)
    $estremi = $ultimi | Measure-Object -Minimum -Maximum
    $dettaglio = @(New-Linea $ultimi ($largo - 6) $alto)
    for ($r = 0; $r -lt $nude.Count; $r++) {
        if ($r -gt $alto) { $linea[$r]; continue }
        $sinistra = $nude[$r].Substring(0, $da).Replace($segno.taglio, "$fine$($tinte.tenue)$($segno.taglio)$fine$($tinte.dato)")
        $destra = if ($r -eq 0) { Format-Tinta 'tenue' "      ultime $quante epoche" } else {
            $scala = if ($r -eq 1) { Format-Numero $estremi.Maximum 2 } elseif ($r -eq $alto) { Format-Numero $estremi.Minimum 2 } else { '' }
            (Format-Tinta 'tenue' ('{0,4}  ' -f $scala)) + $dettaglio[$r - 1]
        }
        $tinte.dato + $sinistra + $fine + $destra
    }
}

function Get-RigheErrori([int]$larghezza, [int]$altezza) {
    $storia = $memoria.storia
    if (-not $storia.Count) { return 'le misure arrivano alla fine della prima epoca' }
    $ultima = $storia[-1]; $penultima = if ($storia.Count -gt 1) { $storia[-2] } else { $null }
    $tabella = New-Object System.Collections.Generic.List[string]
    $testa = '{0,-19}{1,14}' -f '', 'ultima'
    if ($penultima) { $testa += '{0,11}{1,11}' -f "dalla $($penultima.numero)", "dalla $($storia[0].numero)" }
    # Nello spazio a destra delle colonne, l'andamento recente di ogni misura.
    $recenti = @($storia | Select-Object -Last 10)
    $traccia = [math]::Min(20, $larghezza - 57)
    if ($recenti.Count -lt 3 -or $traccia -lt 5) { $traccia = 0 }
    if ($traccia) { $testa += '  ' + $(if ($traccia -ge 9) { "ultime $($recenti.Count)" } else { "ult. $($recenti.Count)" }) }
    $tabella.Add((Format-Tinta 'tenue' $testa))
    foreach ($misura in $misure) {
        $valore = $ultima.valori[$misura.chiave]
        if ($null -eq $valore) { continue }
        $riga = '{0,-19}{1,8} {2,-5}' -f (ConvertTo-Accenti $misura.nome), (Format-Numero ($valore * $misura.fattore) $misura.decimali), $misura.unita
        if ($penultima) {
            $riga += (Format-Variazione $valore $penultima.valori[$misura.chiave]) +
                (Format-Variazione $valore $storia[0].valori[$misura.chiave])
        }
        $serie = @($recenti | ForEach-Object { $_.valori[$misura.chiave] } | Where-Object { $null -ne $_ })
        if ($traccia -and $serie.Count -gt 2) { $riga += '  ' + (New-Linea ([double[]]$serie) $traccia 1) }
        $tabella.Add($riga)
    }
    # Il grafico prende le righe che restano: senza almeno tre non si leggerebbe.
    $alto = [math]::Min(22, $altezza - $tabella.Count - 1)
    $viste = @($storia | Where-Object { $null -ne $_.valori.t2m_mae_celsius } | Select-Object -Last $pazienza)
    if ($alto -ge 3 -and $viste.Count -gt 1) {
        $valori = [double[]]@($viste | ForEach-Object { $_.valori.t2m_mae_celsius })
        $taglio = -1
        for ($i = 1; $i -lt $viste.Count; $i++) { if ($viste[$i].corsa -ne $viste[$i - 1].corsa) { $taglio = $i - 0.5 } }
        $estremi = $valori | Measure-Object -Minimum -Maximum
        $linea = @(New-Linea $valori ($larghezza - 6) $alto $taglio)
        $linea = @(Add-Ingrandimento $linea $valori ($larghezza - 6))
        for ($r = 0; $r -lt $alto; $r++) {
            $scala = if ($r -eq 0) { Format-Numero $estremi.Maximum 2 } elseif ($r -eq $alto - 1) { Format-Numero $estremi.Minimum 2 } else { '' }
            (Format-Tinta 'tenue' ('{0,4}  ' -f $scala)) + $linea[$r]
        }
        $didascalia = "temperatura, $($segno.gradi)"
        if ($taglio -ge 0) { $didascalia += "   $($segno.taglio) cambio di perdita" }
        Format-Tinta 'tenue' ('      ' + (Join-Estremi "epoca $($viste[0].numero)   $didascalia" "$($viste[-1].numero)" ($larghezza - 6)))
    }
    $tabella
}

function Get-RigheEpoche($d, [int]$altezza, [int]$larghezza = 0) {
    $storia = $memoria.storia
    $righe = New-Object System.Collections.Generic.List[string]
    if ($storia.Count) {
        $ultima = $storia[-1]
        $nuove = @($storia | Where-Object { $_.corsa -eq $ultima.corsa }).Count
        $verdetto = if ($ultima.corsa -eq 0) { "La $($ultima.numero) e' l'ultima con la perdita vecchia" }
        elseif ($ultima.numero -ne $memoria.migliore) { "L'ultima, la $($ultima.numero), non e' la migliore: resta la $($memoria.migliore)" }
        elseif ($nuove -eq 1 -and $storia.Count -gt 1) { "$($segno.rombo) La $($ultima.numero) apre la perdita nuova: fa da riferimento" }
        else { "$($segno.rombo) L'ultima, la $($ultima.numero), e' la migliore finora" }
        $righe.Add((Format-Tinta 'forte' (ConvertTo-Accenti $verdetto)))
    }
    # Se c'e' posto, anche vento e nuvole (47 caratteri di base, 3 per il rombo).
    $altre = @(if ($larghezza -ge 61) { @{ titolo = 'vento m/s'; largo = 11; misura = $misure[2] } }
        if ($larghezza -ge 70) { @{ titolo = 'nuvole'; largo = 9; misura = $misure[3] } })
    $testa = '{0,5}{1,9}{2,10}{3,12}{4,11}' -f 'epoca', 'loss', 'val loss', 'differenza', "temp. $($segno.gradi)"
    foreach ($colonna in $altre) { $testa += $colonna.titolo.PadLeft($colonna.largo) }
    $righe.Add((Format-Tinta 'tenue' $testa))
    $parziale = $memoria.lossParziale
    if ($d.epoca -and (-not $storia.Count -or $d.epoca -gt $storia[-1].numero)) {
        $corso = if ($parziale -and $parziale.epoca -eq $d.epoca) {
            '{0,9}  in corso, media di {1} passi' -f (Format-Numero $parziale.media 3), $parziale.passi
        } else { '{0,9}  in corso' -f '' }
        $righe.Add((Format-Tinta 'tenue' ('{0,5}{1}' -f $d.epoca, $corso)))
    }
    for ($i = $storia.Count - 1; $i -ge 0 -and $righe.Count -lt $altezza; $i--) {
        $epoca = $storia[$i]
        $prima = if ($i -gt 0) { $storia[$i - 1] } else { $null }
        $confrontabile = $prima -and $prima.corsa -eq $epoca.corsa
        $differenza = if ($confrontabile) { Format-Segno ($epoca.val - $prima.val) 3 } else { '-' }
        $peggiora = $confrontabile -and [math]::Round($epoca.val - $prima.val, 3) -gt 0
        $gradi = if ($null -ne $epoca.valori.t2m_mae_celsius) { Format-Numero $epoca.valori.t2m_mae_celsius 3 } else { '' }
        $riga = '{0,5}{1,9}{2,10}' -f $epoca.numero, (Format-Numero $epoca.loss 3), (Format-Numero $epoca.val 3)
        $riga += if ($peggiora) { Format-Tinta 'attenzione' ('{0,12}' -f "$($segno.su) $differenza") } else { '{0,12}' -f $differenza }
        $riga += '{0,11}' -f $gradi
        foreach ($colonna in $altre) {
            $valore = $epoca.valori[$colonna.misura.chiave]
            $riga += $(if ($null -ne $valore) { Format-Numero $valore $colonna.misura.decimali } else { '' }).PadLeft($colonna.largo)
        }
        if ($epoca.numero -eq $memoria.migliore) { $riga += '  ' + (Format-Tinta 'dato' $segno.rombo) }
        $righe.Add($riga)
        if ($prima -and -not $confrontabile -and $righe.Count -lt $altezza) {
            $righe.Add((Format-Tinta 'tenue' "$($segno.tratti * 2) perdita cambiata: loss non confrontabili $($segno.tratti * 2)"))
        }
    }
    $righe
}

function Get-RigheRitmo($d, [int]$larghezza) {
    if (-not $d.ritmo) { return 'misura dopo i primi 64 passi' }
    $testo = "$(Format-Numero $d.ritmo.tipico 1) s a passo"
    $traccia = [math]::Min(24, $larghezza - 17)
    $linea = if ($traccia -ge 4 -and $d.ritmo.tratti.Count -gt 1) { New-Linea $d.ritmo.tratti $traccia 1 } else { '' }
    Join-Estremi (Format-Tinta 'forte' $testo) $linea $larghezza
    $estremi = $d.ritmo.tratti | Measure-Object -Minimum -Maximum
    'da {0} a {1} in {2:N0} ore' -f (Format-Numero $estremi.Minimum 1), (Format-Numero $estremi.Maximum 1), [math]::Max(2, $d.ritmo.ore)
    if ($null -ne $memoria.attesa) { "la GPU aspetta i dati $(Format-Numero $memoria.attesa 2) s" }
}

function Get-RigheComputer($d, [int]$larghezza) {
    $traccia = $larghezza - 27
    $linea = ''
    if ($traccia -ge 4 -and $memoria.ram.Count -ge 2 * $traccia) {
        # Il minimo di ogni gruppo di campioni: contano i momenti in cui la RAM manca.
        $gruppo = $memoria.ram.Count / (2.0 * $traccia)
        $minimi = [double[]]@(for ($i = 0; $i -lt 2 * $traccia; $i++) {
            $da = [int][math]::Floor($i * $gruppo)
            ($memoria.ram.GetRange($da, [math]::Max(1, [int][math]::Floor(($i + 1) * $gruppo) - $da)) | Measure-Object -Minimum).Minimum })
        $linea = New-Linea $minimi $traccia 1
    }
    Join-Estremi (Format-Tinta $(if ($d.ramLibera -lt 0.5) { 'attenzione' } else { 'forte' }) "RAM libera $(Format-Numero $d.ramLibera 1) su $(Format-Numero $d.ramTotale 1) GB") $linea $larghezza
    $disco = Format-Tinta $(if ($d.disco -lt 5) { 'attenzione' } else { 'normale' }) "disco libero $(Format-Numero $d.disco 1) GB"
    if ($memoria.gpu) {
        $tetto = if ($memoria.tettoGpu) { " su $(Format-Numero $memoria.tettoGpu 1)" } else { '' }
        $disco += ", GPU $(Format-Numero $memoria.gpu 1)$tetto"
    }
    $disco
    $sensori = @(if ($memoria.watt) { "$(Format-Numero $memoria.watt 0) W" }
        if ($memoria.gradi) { "$(Format-Numero $memoria.gradi 0) $($segno.gradi)" })
    if ($sensori.Count) { "processore $($sensori -join ', ')" }
}

function Get-RigheSicurezza($d) {
    $nomi = foreach ($coppia in @(('lanciatore', $d.lanciatore), ('sorveglianza', $d.sorveglianza))) {
        $genere = if ($coppia[0] -eq 'lanciatore') { 'attivo', 'chiuso' } else { 'attiva', 'spenta' }
        if ($coppia[1]) { "$($coppia[0]) $($genere[0])" } else { Format-Tinta 'attenzione' "$($coppia[0]) $($genere[1])" }
    }
    $nomi -join ', '
    if ($memoria.salvataggio) {
        # In validazione vale lo stato di fine addestramento, scritto da riprese_fini_xpu.
        $ora = if (-not $d.addestra -and $memoria.fineAddestramento) { $memoria.fineAddestramento } else { Format-Orario $memoria.salvataggio.ora }
        $rischio = if (-not $d.aRischio) { 'nulla a rischio' }
        elseif ($d.ritmo) { 'a rischio {0:N0} min' -f [math]::Ceiling($d.aRischio * $d.ritmo.tipico / 60) }
        else { "a rischio $($d.aRischio) passi" }
        "salvata alle $ora, $rischio"
    }
    if ($memoria.primoAvvio) {
        '{0}, tentativo {1} dal {2}' -f (Format-Cadute), $memoria.avvii, $memoria.primoAvvio.ToString('dd/MM H:mm', $neutra)
    }
}

# --- Le due viste ---------------------------------------------------------------------------------
function Get-Cruscotto($d, [int]$colonne, [int]$altezza, [string]$errore = '') {
    $larghezza = [math]::Min($colonne, 160)
    $schermo = New-Object System.Collections.Generic.List[string]
    $stato = (Format-Tinta $d.stato.tinta " $($d.stato.simbolo) $($d.stato.parola) ") + ' ' + (ConvertTo-Accenti $d.stato.dettaglio)
    $schermo.Add((Join-Estremi $stato (Format-Tinta 'tenue' "A27  $($d.adesso.ToString('ddd d MMM, H:mm', $italiano)) ") $larghezza))
    # La riga degli avvisi c'e' solo quando serve: altrimenti il posto va al grafico e alle epoche.
    if ($d.avviso.Count) { $schermo.Add(' ' + (Format-Tinta 'attenzione' "$($segno.su) $(ConvertTo-Accenti ($d.avviso -join '; '))")) }
    foreach ($riga in New-Riquadro 'Avanzamento' '' @(Get-RigheAvanzamento $d ($larghezza - 4)) $larghezza 4) { $schermo.Add($riga) }
    $libere = $altezza - $schermo.Count - 1
    $basso = ConvertTo-Accenti "piu' basso e' meglio"
    if ($larghezza -ge 118 -and $libere -ge 15) {
        $sinistra = [int][math]::Floor($larghezza * 0.52); $destra = $larghezza - $sinistra - 1
        # Oltre le righe utili (grafico da 22 o tutte le epoche) lo spazio resta vuoto in fondo.
        $interne = [math]::Min($libere - 7, [math]::Max($misure.Count + 24, $memoria.storia.Count + 4))
        # Grafico e tabelle cambiano solo a ogni salvataggio: si ridisegnano allora, non a ogni giro.
        $chiave = "$($memoria.firmaStoria)$($memoria.firmaParziale)$($d.epoca);${larghezza}x$interne"
        if ($memoria.chiaveCentro -ne $chiave) {
            $errori = @(New-Riquadro 'Errore in validazione' $basso @(Get-RigheErrori ($sinistra - 4) $interne) $sinistra $interne)
            $epoche = @(New-Riquadro 'Epoche' '' @(Get-RigheEpoche $d $interne ($destra - 4)) $destra $interne)
            $memoria.centro = @(Join-Affiancati $errori $epoche); $memoria.chiaveCentro = $chiave
        }
        foreach ($riga in $memoria.centro) { $schermo.Add($riga) }
        $uno = [int][math]::Floor(($larghezza - 2) * 0.28); $due = [int][math]::Floor(($larghezza - 2) * 0.36)
        $ritmo = @(New-Riquadro 'Ritmo' '' @(Get-RigheRitmo $d ($uno - 4)) $uno 3)
        $pc = @(New-Riquadro 'Computer' '' @(Get-RigheComputer $d ($due - 4)) $due 3)
        $sicura = @(New-Riquadro 'Se cade' $(if ($d.lanciatore -or $d.sorveglianza) { 'riparte da sola' } else { 'non riparte' }) @(Get-RigheSicurezza $d) ($larghezza - 2 - $uno - $due) 3)
        foreach ($riga in Join-Affiancati @(Join-Affiancati $ritmo $pc) $sicura) { $schermo.Add($riga) }
    } else {
        # Finestra piccola: una colonna, prima le epoche, poi gli errori se c'e' posto, infine una riga.
        $errori = @(Get-RigheErrori ($larghezza - 4) 0)
        $conErrori = $libere -ge $errori.Count + 9
        $perEpoche = $libere - 3 - $(if ($conErrori) { $errori.Count + 2 } else { 0 })
        if ($perEpoche -ge 3) {
            $interne = [math]::Min($perEpoche, $memoria.storia.Count + 4)
            foreach ($riga in New-Riquadro 'Epoche' '' @(Get-RigheEpoche $d $interne ($larghezza - 4)) $larghezza $interne) { $schermo.Add($riga) }
        }
        if ($conErrori) { foreach ($riga in New-Riquadro 'Errore in validazione' $basso $errori $larghezza $errori.Count) { $schermo.Add($riga) } }
        $ritmo = if ($d.ritmo) { "$(Format-Numero $d.ritmo.tipico 1) s a passo, " } else { '' }
        if ($schermo.Count -lt $altezza - 1) {
            $schermo.Add(" ${ritmo}RAM libera $(Format-Numero $d.ramLibera 1) GB, disco $(Format-Numero $d.disco 0) GB, $(Format-Cadute)")
        }
    }
    while ($schermo.Count -lt $altezza - 1) { $schermo.Add('') }
    $piede = if ($errore) { Format-Tinta 'attenzione' " $($segno.su) lettura non riuscita, riprovo: $errore" }
    else { Format-Tinta 'tenue' " aggiornato alle $($d.adesso.ToString('H:mm:ss', $neutra)), ogni $Secondi s; Ctrl+C chiude solo questa finestra" }
    $schermo.Add($piede)
    foreach ($riga in $schermo.GetRange(0, [math]::Min($schermo.Count, $altezza))) { Set-Larghezza $riga $colonne }
}

function Get-Riepilogo($d) {
    # Testo semplice, per i controlli automatici.
    $vuoto = { param($righe) @($righe) | ForEach-Object { ($_ -replace $ansi, '').Trim() } | Where-Object { $_ } }
    "STATO: $($d.stato.parola) - $(ConvertTo-Accenti $d.stato.dettaglio)"
    "Avvisi: $(if ($d.avviso.Count) { ConvertTo-Accenti ($d.avviso -join '; ') } else { 'nessuno' })"
    if ($d.epoca) {
        "Epoca $($d.epoca) di ${epocheTotali}: $(Format-Numero (100 * $d.parteEpoca) 1)%, fase $($d.fase) di $($d.fasi), " +
            "$(if ($d.addestra) { 'addestramento, passo' } else { 'validazione, lotto' }) $($d.fatti) di $($d.totale), scritto alle $($d.aggiornato.ToString('H:mm:ss', $neutra))"
        if ($d.fineEpoca) {
            "  fine fra le $(Format-Orario $d.fineEpoca[0]) e le $(Format-Orario $d.fineEpoca[1]), mancano circa $(Format-Durata $d.restoEpoca)"
            "Corsa: $(Format-Numero (100 * $d.parteCorsa) 2)%, epoca $epocheTotali verso il $($d.fineCorsa.ToString('d MMMM', $italiano)); epoche senza migliorare $($d.senza) su $pazienza"
        }
    }
    'Ritmo: ' + ((& $vuoto @(Get-RigheRitmo $d 17 | ForEach-Object { $_ -replace '[\u2800-\u28FF]', '' })) -join '; ')
    'Computer: ' + ((& $vuoto @(Get-RigheComputer $d 28 | ForEach-Object { $_ -replace '[\u2800-\u28FF]', '' })) -join '; ')
    'Se cade: ' + ((& $vuoto @(Get-RigheSicurezza $d)) -join '; ')
    'Epoche:'
    @(Get-RigheEpoche $d 9) | ForEach-Object { '  ' + ($_ -replace $ansi, '') }
    'Errore in validazione:'
    @(Get-RigheErrori 58 0) | ForEach-Object { '  ' + ($_ -replace $ansi, '') }
}

if ($UnaVolta) {
    $d = Get-Dati
    if ($Dimensione -match '^(\d+)x(\d+)$') { Get-Cruscotto $d ([int]$Matches[1]) ([int]$Matches[2]) } else { Get-Riepilogo $d }
    return
}

# Schermo alternativo (la cronologia della finestra resta pulita) e ogni fotogramma fra i segnali di
# uscita sincronizzata: Windows Terminal lo mostra intero, senza sfarfallio.
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
$campanella = [string][char]7
$d = $null; $ripulita = ''
try {
    [Console]::Write("${esc}[?1049h${esc}[?25l")
    while ($true) {
        # Un errore di lettura o di disegno non chiude la finestra: si vede in fondo e si riprova.
        $errore = ''; $righe = @()
        $colonne = [Console]::WindowWidth; $altezza = [Console]::WindowHeight
        try { $d = Get-Dati } catch { $errore = $_.Exception.Message -replace '\s+', ' ' }
        try { if ($d) { $righe = @(Get-Cruscotto $d $colonne $altezza $errore) } } catch { $errore = $_.Exception.Message -replace '\s+', ' ' }
        if (-not $righe.Count) { $righe = @(Set-Larghezza " lettura non riuscita, riprovo: $errore" $colonne) }
        $quadro = New-Object Text.StringBuilder
        [void]$quadro.Append("${esc}[?2026h")
        for ($n = 0; $n -lt $righe.Count; $n++) { [void]$quadro.Append("${esc}[$($n + 1);1H$($righe[$n])") }
        if ($d) {
            # Percentuale dell'epoca nel titolo e nell'icona sulla barra delle applicazioni.
            $percento = [int][math]::Floor(100 * [double]$d.parteEpoca)
            $tipo = if ($d.stato.tinta -eq 'allarme') { 2 } elseif ($d.stato.tinta -eq 'bene') { 1 } else { 4 }
            [void]$quadro.Append("${esc}]0;A27 $percento% - avanzamento$campanella${esc}]9;4;$tipo;$percento$campanella")
        }
        [void]$quadro.Append("${esc}[?2026l")
        [Console]::Write($quadro.ToString())
        # I file di stato pesano qualche MB una volta letti: liberati subito, la RAM serve ad A27.
        if ($ripulita -ne $memoria.firmaParziale) { $ripulita = $memoria.firmaParziale; [GC]::Collect() }
        # Se la finestra cambia misura ridisegna subito, senza aspettare il giro successivo.
        $prossimo = (Get-Date).AddSeconds($Secondi)
        while ((Get-Date) -lt $prossimo) {
            Start-Sleep -Milliseconds 400
            if ([Console]::WindowWidth -ne $colonne -or [Console]::WindowHeight -ne $altezza) { [Console]::Write("${esc}[2J"); break }
        }
    }
} finally {
    [Console]::Write("${esc}]9;4;0;0$campanella${esc}[?25h${esc}[?1049l")
}
