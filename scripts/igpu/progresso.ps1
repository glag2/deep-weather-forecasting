# Avanzamento di A27 in un terminale: barra generale (tutte le epoche) e barra dell'epoca in corso.
# Legge soltanto: <Cartella>\fold_<Fold>\avanzamento.json (scritto da train_model.py) e i log del lanciatore
# ztemp\log\<Nome>.log*. Aggiorna ogni <Secondi> s; si chiude con Ctrl+C senza toccare l'addestramento.
param(
    [string]$Cartella = 'models\h_6h_5g_grezzi_globale',
    [int]$Epoche = 200,
    [string]$Nome = 'a27_addestramento',
    [string]$Fold = '94',
    [int]$Secondi = 10,
    [int]$EpocheMostrate = 10,
    [switch]$UnaVolta
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$fileAvanzamento = Join-Path $repo "$Cartella\fold_$Fold\avanzamento.json"
$log = Join-Path $repo "ztemp\log\$Nome.log"
$filePid = Join-Path $repo "ztemp\log\$Nome.pid"
# Peso di un lotto per fase, in proporzione al tempo (collaudo 19/12: ~10 s in addestramento, ~5,5 in validazione).
$pesi = @{ 'addestramento' = 1.0; 'validazione' = 0.55; 'validazione media' = 0.55 }
$fileStato = Join-Path $repo "$Cartella\fold_$Fold\latest\training_state.json"
$statoCorsa = $null; $statoLetto = $null
$dimensionePrecedente = ''; $righePrecedenti = 0
$storia = New-Object System.Collections.Generic.List[object]
$host.UI.RawUI.WindowTitle = "A27 - avanzamento"

function Format-Barra([double]$frazione, [int]$larghezza) {
    # 1.0 e 0.0, non 1 e 0: con due interi [math]::Min arrotonda la frazione (0,52 -> 1).
    $frazione = [math]::Min(1.0, [math]::Max(0.0, $frazione))
    $pieni = [int][math]::Floor($frazione * $larghezza)
    return ([string][char]0x2588 * $pieni) + ([string][char]0x2591 * ($larghezza - $pieni))
}

function Format-Durata([double]$secondi) {
    if ($secondi -lt 0 -or [double]::IsNaN($secondi) -or [double]::IsInfinity($secondi)) { return '?' }
    $t = [TimeSpan]::FromSeconds($secondi)
    if ($t.TotalDays -ge 1) { return '{0}g {1}h {2:00}m' -f [int][math]::Floor($t.TotalDays), $t.Hours, $t.Minutes }
    return '{0}h {1:00}m' -f [int][math]::Floor($t.TotalHours), $t.Minutes
}

while ($true) {
    $adesso = Get-Date
    $righe = New-Object System.Collections.Generic.List[string]
    # La riga generale ha ~38 caratteri oltre alla barra: con meno spazio andrebbe a capo.
    $colonne = $host.UI.RawUI.WindowSize.Width
    $larghezza = [math]::Max(10, [math]::Min(80, $colonne - 40))

    # Stato del lanciatore: ultima riga del log, tentativi e uscite non nulle.
    $registro = @(if (Test-Path $log) { Get-Content $log -Encoding utf8 })
    $avvii = @($registro | Where-Object { $_ -match 'avvio, tentativo' })
    $cadute = @($registro | Where-Object { $_ -match 'uscito con' -and $_ -notmatch 'uscito con 0$' })
    $ultimaRiga = if ($registro.Count) { $registro[-1] } else { 'lanciatore non ancora partito' }
    $attivo = $registro.Count -and $ultimaRiga -match 'avvio, tentativo'

    # Avvio del tentativo in corso, per riconoscere un avanzamento rimasto dalla corsa precedente.
    $pidL = if (Test-Path $filePid) { [int](Get-Content $filePid -TotalCount 1) } else { 0 }
    $avvioCorsa = if ($pidL) { (Get-CimInstance Win32_Process -Filter "ParentProcessId=$pidL AND Name='python.exe'" | Select-Object -First 1).CreationDate }
    $avanzamento = $null
    if (Test-Path $fileAvanzamento) {
        try { $avanzamento = Get-Content $fileAvanzamento -Raw | ConvertFrom-Json } catch { }
    }
    if ($avanzamento) {
        $totaleEpoca = 0.0; $fattoEpoca = 0.0
        foreach ($fase in $avanzamento.fasi) {
            $peso = if ($pesi.ContainsKey($fase.nome)) { $pesi[$fase.nome] } else { 1.0 }
            $totaleEpoca += $peso * $fase.totale
        }
        for ($i = 0; $i -lt $avanzamento.indice_fase; $i++) {
            $fase = $avanzamento.fasi[$i]
            $fattoEpoca += $pesi[$fase.nome] * $fase.totale
        }
        $fattoEpoca += $pesi[$avanzamento.fase] * $avanzamento.fatti
        $frazioneEpoca = if ($totaleEpoca -gt 0) { $fattoEpoca / $totaleEpoca } else { 0 }
        $frazioneTotale = ($avanzamento.epoca + $frazioneEpoca) / $Epoche
        $storia.Add([pscustomobject]@{ ora = $adesso; frazione = $frazioneTotale })
        while ($storia.Count -gt 2 -and ($adesso - $storia[0].ora).TotalHours -gt 3) { $storia.RemoveAt(0) }

        # Velocita' sulle ultime 3 ore di osservazione (comprende cadute e riprese).
        $velocita = 0.0
        if ($storia.Count -ge 2) {
            $dt = ($storia[-1].ora - $storia[0].ora).TotalSeconds
            $df = $storia[-1].frazione - $storia[0].frazione
            if ($dt -gt 60 -and $df -gt 0) { $velocita = $df / $dt }
        }
        $restoTotale = if ($velocita -gt 0) { (1 - $frazioneTotale) / $velocita } else { [double]::NaN }
        $restoEpoca = if ($velocita -gt 0) { (1 - $frazioneEpoca) / $Epoche / $velocita } else { [double]::NaN }

        $righe.Add('')
        $righe.Add(('  Generale  {0} {1,6:N2}%   epoca {2} di {3}' -f (Format-Barra $frazioneTotale $larghezza), (100 * $frazioneTotale), ($avanzamento.epoca + 1), $Epoche))
        $righe.Add(('             tempo restante stimato: {0}' -f (Format-Durata $restoTotale)))
        $righe.Add('')
        $righe.Add(('  Epoca {0,-4}{1} {2,6:N2}%' -f ($avanzamento.epoca + 1), (Format-Barra $frazioneEpoca $larghezza), (100 * $frazioneEpoca)))
        $righe.Add(('             fase: {0} ({1} di {2}), {3} di {4} lotti; restante stimato: {5}' -f $avanzamento.fase, ($avanzamento.indice_fase + 1), $avanzamento.fasi.Count, $avanzamento.fatti, $avanzamento.totale, (Format-Durata $restoEpoca)))
        $aggiornato = (Get-Item $fileAvanzamento).LastWriteTime
        $righe.Add(('             ultimo aggiornamento dell''addestramento: {0:HH:mm:ss}{1}' -f $aggiornato, $(if ($avvioCorsa -and $aggiornato -lt $avvioCorsa) { ' (corsa precedente: la nuova e'' in avvio)' })))
    } else {
        $righe.Add(''); $righe.Add('  in attesa del primo avanzamento dell''addestramento...')
    }

    $righe.Add('')
    $righe.Add(('  Tentativi {0}, cadute {1}' -f $avvii.Count, $cadute.Count))
    $righe.Add(('  Lanciatore: {0}' -f ($ultimaRiga -replace ', -u .*$', '')))
    # Cronologia delle epoche chiuse dallo stato di latest (riletto solo quando cambia).
    if (Test-Path $fileStato) {
        $scrittoStato = (Get-Item $fileStato).LastWriteTime
        if ($scrittoStato -ne $statoLetto) {
            try { $statoCorsa = Get-Content $fileStato -Raw | ConvertFrom-Json; $statoLetto = $scrittoStato } catch { }
        }
    }
    if ($statoCorsa -and @($statoCorsa.history).Count) {
        $cronologia = @($statoCorsa.history)
        $righe.Add('')
        $righe.Add('  Epoca   train_loss   val_loss   delta val   mae t2m')
        $precedente = $null
        $daMostrare = [math]::Min($cronologia.Count, $EpocheMostrate)
        $inizio = $cronologia.Count - $daMostrare
        if ($inizio -gt 0) { $precedente = $cronologia[$inizio - 1].val_loss }
        for ($i = $inizio; $i -lt $cronologia.Count; $i++) {
            $record = $cronologia[$i]
            $delta = if ($null -ne $precedente) { '{0,9:+0.0000;-0.0000}' -f ($record.val_loss - $precedente) } else { '        -' }
            $mae = $record.val_components.t2m_mae_celsius
            $marca = if ($record.epoch -eq $statoCorsa.best_epoch) { '  <- migliore' } else { '' }
            $righe.Add(('  {0,5}   {1,10:N4}   {2,8:N4}   {3}   {4,5:N3} C{5}' -f ($record.epoch + 1), $record.train_loss, $record.val_loss, $delta, $mae, $marca))
            $precedente = $record.val_loss
        }
        $ultimaEpoca = $cronologia[-1]
        if ($ultimaEpoca.epoch -eq $statoCorsa.best_epoch) {
            $righe.Add(('  Ultima epoca ({0}): MIGLIORE finora (val_loss {1:N4})' -f ($ultimaEpoca.epoch + 1), $ultimaEpoca.val_loss))
        } else {
            $righe.Add(('  Ultima epoca ({0}): non migliore - la migliore resta la {1} (val_loss {2:N4}), {3} epoche senza miglioramento' -f ($ultimaEpoca.epoch + 1), ($statoCorsa.best_epoch + 1), $statoCorsa.best_val_loss, ($ultimaEpoca.epoch - $statoCorsa.best_epoch)))
        }
    }
    $fileBattito = Join-Path $repo 'ztemp\log\a27_sorveglianza.battito'
    $sorveglianza = if ((Test-Path $fileBattito) -and (($adesso - (Get-Item $fileBattito).LastWriteTime).TotalSeconds -lt 180)) { 'attiva (riavvia da sola cadute, blocchi e lanciatore chiuso)' } else { 'NON attiva' }
    $righe.Add(('  Sorveglianza: {0}' -f $sorveglianza))
    $sistema = Get-CimInstance Win32_OperatingSystem
    $righe.Add(('  RAM disponibile: {0:N1} GB su {1:N1}' -f ($sistema.FreePhysicalMemory / 1MB), ($sistema.TotalVisibleMemorySize / 1MB)))
    $righe.Add(''); $righe.Add(('  {0:HH:mm:ss}, aggiornamento ogni {1} s; Ctrl+C chiude solo questa finestra.' -f $adesso, $Secondi))

    # Riga di stato: dal processo vero (figlio del lanciatore), dall'eta' dell'avanzamento e dal log.
    $pidLanciatore = if (Test-Path $filePid) { [int](Get-Content $filePid -TotalCount 1) } else { 0 }
    $lanciatoreVivo = [bool]($pidLanciatore -and (Get-Process -Id $pidLanciatore -ErrorAction SilentlyContinue))
    $corsa = if ($lanciatoreVivo) {
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$pidLanciatore AND Name='python.exe'" | Select-Object -First 1
    }
    $eta = if (Test-Path $fileAvanzamento) { ($adesso - (Get-Item $fileAvanzamento).LastWriteTime).TotalSeconds } else { [double]::PositiveInfinity }
    if ($corsa) {
        $dalle = $corsa.CreationDate
        if ($eta -gt ($adesso - $dalle).TotalSeconds) {
            $statoTesto = 'ATTIVA - in avvio dalle {0:HH:mm} (dati e kernel, ~5 min)' -f $dalle; $colore = 'Yellow'
        } elseif ($eta -le 120) {
            $statoTesto = 'ATTIVA - si allena (ultimo avanzamento {0:N0} s fa)' -f $eta; $colore = 'Green'
        } else {
            $statoTesto = 'ATTIVA MA FERMA - nessun avanzamento da {0:N0} min: possibile blocco' -f ($eta / 60); $colore = 'Red'
        }
    } elseif ($lanciatoreVivo -and $ultimaRiga -match '^(\S+) addestramento uscito con (-?\d+)') {
        $caduta = [datetime]::ParseExact($Matches[1], 's', $null)
        $attesa = [math]::Max(0, 30 - ($adesso - $caduta).TotalSeconds)
        $statoTesto = 'FERMA - caduta alle {0:HH:mm} (codice {1}), ripresa automatica fra {2:N0} s' -f $caduta, $Matches[2], $attesa; $colore = 'Yellow'
    } elseif ($lanciatoreVivo) {
        $statoTesto = 'IN PARTENZA - il lanciatore sta avviando un tentativo'; $colore = 'Yellow'
    } elseif ($ultimaRiga -match 'uscito con 0$') {
        $statoTesto = 'FINITA - addestramento completato'; $colore = 'Cyan'
    } else {
        $statoTesto = 'FERMA - lanciatore chiuso: nessuna ripresa automatica'; $colore = 'Red'
    }

    if ($UnaVolta) {
        Write-Host ''
        Write-Host ('  STATO: {0}' -f $statoTesto) -ForegroundColor $colore
        $righe | ForEach-Object { Write-Host $_ }
        break
    }
    # Sovrascrive sul posto invece di cancellare lo schermo: niente sfarfallio. Ogni riga e' tagliata
    # e riempita alla larghezza della finestra (una riga piu' lunga andrebbe a capo e sposterebbe le
    # altre); le righe in piu' del giro precedente si svuotano. Se la finestra cambia, si ridisegna.
    $utile = [math]::Max(20, $colonne - 1)
    $adatta = { param($testo) $testo = [string]$testo; if ($testo.Length -gt $utile) { $testo.Substring(0, $utile) } else { $testo.PadRight($utile) } }
    $dimensione = '{0}x{1}' -f $colonne, $host.UI.RawUI.WindowSize.Height
    if ($dimensione -ne $dimensionePrecedente) { Clear-Host; $dimensionePrecedente = $dimensione; $righePrecedenti = 0 }
    [Console]::CursorVisible = $false
    [Console]::SetCursorPosition(0, 0)
    Write-Host (& $adatta '')
    Write-Host (& $adatta ('  STATO: {0}' -f $statoTesto)) -ForegroundColor $colore
    $righe | ForEach-Object { Write-Host (& $adatta $_) }
    for ($i = $righe.Count; $i -lt $righePrecedenti; $i++) { Write-Host (& $adatta '') }
    $righePrecedenti = $righe.Count
    Start-Sleep -Seconds $Secondi
}
