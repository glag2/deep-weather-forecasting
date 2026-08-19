# Scarica ERA5 dal 2021 al 2002, un anno per volta, a ritroso.
#
# Perche' a ritroso. Le finestre di addestramento hanno bisogno di una serie contigua: 21
# slot di storico e 9 di previsione senza buchi. I dati dal 2022 al 2026 sono gia' presenti,
# quindi ogni anno completato a ritroso estende subito il periodo utilizzabile, mentre
# partire dal 2002 lascerebbe per giorni un blocco staccato che non serve a nulla. Se il
# download si interrompe a metà, con questo ordine cio' che è arrivato è già usabile.
#
# Il download e' ripartibile: i file presenti e non vuoti vengono saltati, quindi rilanciare
# questo script riprende da dove si era fermato senza riscaricare nulla.
#
# Costi misurati il 19 agosto 2026 sul manifest delle 216 richieste gia' registrate:
#   5,30 GB e circa 4 ore per anno, cioe' circa 106 GB e 80 ore per i venti anni.
# Il CDS accetta una richiesta per volta, quindi la sequenzialita' non e' una scelta.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts\scarica_storico.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\scarica_storico.ps1 -DaAnno 2015 -AAnno 2010
#
# Lo spazio libero viene controllato prima di ogni anno: sotto la soglia lo script si ferma
# invece di riempire il disco di sistema, che su Windows significa un sistema che non parte.

param(
    [int]$DaAnno = 2021,
    [int]$AAnno = 2002,
    [int]$MargineMinimoGB = 35
)

$ErrorActionPreference = "Stop"
$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice ".venv\Scripts\python.exe"
$configurazione = Join-Path $radice "configs\storico.yaml"

if (-not (Test-Path $python)) { throw "Interprete non trovato: $python" }
if (-not (Test-Path $configurazione)) { throw "Configurazione non trovata: $configurazione" }

Write-Output "inizio $(Get-Date -Format s) | anni da $DaAnno a $AAnno | margine minimo ${MargineMinimoGB} GB"

foreach ($anno in $DaAnno..$AAnno) {
    $libero = [math]::Round((Get-PSDrive -Name ($radice.Substring(0,1))).Free / 1GB, 1)
    if ($libero -lt $MargineMinimoGB) {
        Write-Output "FERMATO: liberi ${libero} GB, sotto la soglia di ${MargineMinimoGB} GB. Anno $anno non scaricato."
        break
    }
    Write-Output ""
    Write-Output "=== anno $anno | liberi ${libero} GB | $(Get-Date -Format s)"
    & $python (Join-Path $radice "scripts\download_era5.py") `
        --config $configurazione `
        --from-month "$anno-01" `
        --to-month "$anno-12"
    if ($LASTEXITCODE -ne 0) {
        Write-Output "anno $anno terminato con codice ${LASTEXITCODE} - alcune richieste sono fallite, verranno riprovate al prossimo lancio"
    }
}

Write-Output ""
Write-Output "fine $(Get-Date -Format s)"
