<#
.SYNOPSIS
Presentazione in PowerPoint, anteprime delle diapositive e PDF delle note.

.DESCRIPTION
-Pptx: apre con PowerPoint (sola lettura, senza finestra) l'ODP intermedio scritto da
costruisci_presentazione.py in docs/presentazione/anteprime, applica le transizioni di
transizioni.json (Morph per oggetto; gli oggetti con lo stesso nome "!!..." si trasformano l'uno
nell'altro) e l'entrata a cascata degli oggetti "cascata NN", poi lo salva come
docs/presentazione/deep_weather_forecasting.pptx, il file da usare.
-Diapositive: esporta dal PPTX ogni diapositiva in PNG in docs/presentazione/anteprime (anteprime
per le note e controllo visivo dell'impaginazione).
-Pdf: stampa in PDF A4 l'HTML delle note con Edge senza finestra (headless, autorizzato), con un
profilo temporaneo separato da quello dell'utente. Word non va bene qui: nell'istanza
d'automazione la richiesta obbligatoria dell'etichetta di riservatezza resta invisibile e il
salvataggio in PDF non finisce mai.
-Html e -PercorsoPdf: con -Pdf stampano un altro HTML in un altro PDF (per esempio il punto della
situazione di punto_della_situazione.py); i percorsi relativi partono dalla cartella corrente.
PowerPoint chiude solo le presentazioni che apre e si chiude se non ha altri documenti aperti.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\presentazione\esporta.ps1 -Pptx -Diapositive -Pdf
#>
param(
    [switch]$Pptx,
    [switch]$Diapositive,
    [switch]$Pdf,
    [string]$PercorsoPptx = '',
    [string]$Html = '',
    [string]$PercorsoPdf = ''
)

$ErrorActionPreference = 'Stop'
$radice = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$cartella = Join-Path $radice 'docs\presentazione'
$anteprime = Join-Path $cartella 'anteprime'
$odp = Join-Path $anteprime 'deep_weather_forecasting.odp'
if (-not $PercorsoPptx) { $PercorsoPptx = Join-Path $cartella 'deep_weather_forecasting.pptx' }
# Le variabili di PowerShell non distinguono le maiuscole: $html e $percorsoPdf sono i parametri.
if ($Html) { $Html = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Html) }
else { $Html = Join-Path $anteprime 'speaker_notes.html' }
if ($PercorsoPdf) { $PercorsoPdf = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PercorsoPdf) }
else { $PercorsoPdf = Join-Path $cartella 'deep_weather_forecasting_speaker_notes.pdf' }
New-Item -ItemType Directory -Force -Path $anteprime | Out-Null

if ($Pptx -or $Diapositive) {
    $powerpoint = New-Object -ComObject PowerPoint.Application
    try {
        if ($Pptx) {
            if (-not (Test-Path -LiteralPath $odp)) { throw "manca ${odp}: prima costruisci_presentazione.py" }
            $transizioni = Get-Content -LiteralPath (Join-Path $anteprime 'transizioni.json') -Raw | ConvertFrom-Json
            if (Test-Path -LiteralPath $percorsoPptx) { Remove-Item -LiteralPath $percorsoPptx }
            # Sola lettura, senza titolo nuovo, senza finestra; 24 = ppSaveAsOpenXMLPresentation.
            $presentazione = $powerpoint.Presentations.Open($odp, -1, 0, 0)
            try {
                foreach ($voce in $transizioni) {
                    $diapositiva = $presentazione.Slides.Item([int]$voce.diapositiva)
                    # 3954 = Morph per oggetto, 3849 = dissolvenza morbida: valori verificati scrivendo un PPTX di prova.
                    $diapositiva.SlideShowTransition.EntryEffect = $(if ($voce.effetto -eq 'morph') { 3954 } else { 3849 })
                    $diapositiva.SlideShowTransition.Duration = [double]$voce.durata
                    $cascata = @($diapositiva.Shapes | Where-Object { $_.Name -like 'cascata *' } | Sort-Object Name)
                    foreach ($forma in $cascata) {
                        # 10 = dissolvenza in entrata, 0 = tutto l'oggetto, 3 = dopo l'effetto precedente.
                        $effetto = $diapositiva.TimeLine.MainSequence.AddEffect($forma, 10, 0, 3)
                        $effetto.Timing.Duration = 0.5
                        $effetto.Timing.TriggerDelayTime = 0.1
                    }
                    $legati = @($diapositiva.Shapes | Where-Object { $_.Name -like '!!*' }).Count
                    "diapositiva $($voce.diapositiva): $($voce.effetto) $($voce.durata) s, $legati oggetti Morph, $($cascata.Count) in cascata"
                }
                $presentazione.SaveAs($percorsoPptx, 24)
            } finally {
                $presentazione.Close()
            }
            "salvato $percorsoPptx"
        }
        if ($Diapositive) {
            $presentazione = $powerpoint.Presentations.Open($percorsoPptx, -1, 0, 0)
            try {
                foreach ($diapositiva in $presentazione.Slides) {
                    $file = Join-Path $anteprime ('slide_{0:00}.png' -f $diapositiva.SlideIndex)
                    $diapositiva.Export($file, 'PNG', 1600, 900)
                }
                "esportate $($presentazione.Slides.Count) diapositive in $anteprime"
            } finally {
                $presentazione.Close()
            }
        }
    } finally {
        if ($powerpoint.Presentations.Count -eq 0) { $powerpoint.Quit() }
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($powerpoint)
        # Senza raccolta il processo resta vivo finche' il terminale tiene le diapositive esportate.
        $presentazione = $diapositiva = $powerpoint = $null
        [GC]::Collect()
        [GC]::WaitForPendingFinalizers()
    }
}

if ($Pdf) {
    $edge = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe')
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $edge) { throw 'Microsoft Edge non trovato' }
    if (-not (Test-Path -LiteralPath $html)) { throw "manca ${html}: prima lo script che lo scrive (note_relatore.py)" }
    $profilo = Join-Path $env:TEMP 'dwf_bench\edge_pdf'
    if (Test-Path -LiteralPath $percorsoPdf) { Remove-Item -LiteralPath $percorsoPdf }
    # Start-Process unisce gli argomenti senza virgolette: i percorsi con spazi vanno quotati qui.
    $argomenti = @(
        '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
        '--disable-sync', '--disable-extensions',
        '--no-pdf-header-footer', "`"--user-data-dir=$profilo`"", "`"--print-to-pdf=$percorsoPdf`"",
        ([System.Uri]$html).AbsoluteUri
    )
    $processo = Start-Process -FilePath $edge -ArgumentList $argomenti -WindowStyle Hidden -PassThru
    try {
        if (-not $processo.WaitForExit(180000)) { throw 'Edge non ha finito entro 3 minuti' }
    } finally {
        # Chiude ogni processo rimasto del profilo temporaneo, mai le finestre Edge dell'utente.
        Get-CimInstance Win32_Process -Filter "Name = 'msedge.exe'" |
            Where-Object { $_.CommandLine -and $_.CommandLine.Contains($profilo) } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    if (-not (Test-Path -LiteralPath $percorsoPdf)) { throw "Edge non ha scritto $percorsoPdf" }
    "salvato $percorsoPdf"
}
