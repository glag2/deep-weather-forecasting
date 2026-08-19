# Esegue i bracci sperimentali in sequenza. Documentazione: docs\ESPERIMENTI.md
#
# In sequenza e non in parallelo: la macchina ha 8 core logici, torch ne usa 4, e un download
# ERA5 sta occupando banda e un core. Due addestramenti insieme si contenderebbero i thread e
# falserebbero i tempi per epoca, che sono proprio il numero con cui si fanno i confronti a
# pari tempo di calcolo.
#
# Prima di addestrare viene eseguito scripts\verifica_campagna.py, che carica le
# configurazioni, costruisce rete e perdita, legge le tabelle dei fold e controlla che le
# cartelle di destinazione siano libere e distinte. Serve perche' i bracci durano ore in
# sequenza: senza il controllo, un errore nella configurazione del terzo braccio si scopre a
# notte inoltrata, dopo che i primi due hanno occupato la macchina per niente.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts\esegui_esperimenti.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\esegui_esperimenti.ps1 -Bracci C,E
#   powershell -ExecutionPolicy Bypass -File scripts\esegui_esperimenti.ps1 -SoloVerifica

param(
    # Le lettere dei bracci da eseguire. Vuoto significa tutti quelli non ancora avviati.
    [string[]]$Bracci = @(),
    [switch]$SoloVerifica
)

$ErrorActionPreference = "Continue"
$radice = Split-Path -Parent $PSScriptRoot
$python = Join-Path $radice ".venv\Scripts\python.exe"
$addestra = Join-Path $radice "scripts\train_model.py"
$verifica = Join-Path $radice "scripts\verifica_campagna.py"

# Tenere allineato con CAMPAGNA in verifica_campagna.py e con docs\ESPERIMENTI.md.
$catalogo = @(
    @{ Lettera = "A"; Nome = "regolarizzazione (fold 0)";  Config = "configs\exp_regolarizzazione.yaml"; Fold = 0 },
    @{ Lettera = "B"; Nome = "piu dati (fold 13)";         Config = "configs\exp_piu_dati.yaml";         Fold = 13 },
    @{ Lettera = "C"; Nome = "peso della neve (fold 0)";   Config = "configs\exp_neve.yaml";             Fold = 0 },
    @{ Lettera = "E"; Nome = "vento e pressione (fold 0)"; Config = "configs\exp_dinamica.yaml";         Fold = 0 }
)

# Invocando lo script con -File, PowerShell non interpreta gli array: "-Bracci C,E" arriva come
# un unico elemento "C,E". Si divide qui, cosi' funzionano sia "C,E" che "C","E".
$Bracci = @(
    $Bracci | ForEach-Object { $_ -split "[,;\s]+" } | Where-Object { $_ } | ForEach-Object { $_.ToUpper() }
)

if ($Bracci.Count -gt 0) {
    $scelti = $catalogo | Where-Object { $Bracci -contains $_.Lettera }
    $ignoti = $Bracci | Where-Object { $catalogo.Lettera -notcontains $_ }
    if ($ignoti) {
        Write-Output "Bracci non riconosciuti: $($ignoti -join ', '). Disponibili: $($catalogo.Lettera -join ', ')"
        exit 2
    }
} else {
    $scelti = $catalogo
}

Write-Output "inizio $(Get-Date -Format s)"
Write-Output "bracci scelti: $(($scelti | ForEach-Object { $_.Lettera }) -join ', ')"

# Controllo preliminare, un braccio alla volta, cosi' il messaggio dice quale non va.
Write-Output ""
Write-Output "=== controllo preliminare"
$bloccati = @()
foreach ($braccio in $scelti) {
    $percorso = Join-Path $radice $braccio.Config
    & $python $verifica --config $percorso --fold $braccio.Fold | ForEach-Object { "   $_" }
    if ($LASTEXITCODE -ne 0) { $bloccati += $braccio.Lettera }
}

if ($bloccati.Count -gt 0) {
    Write-Output ""
    Write-Output "Bracci non lanciabili: $($bloccati -join ', '). Nessun addestramento avviato."
    Write-Output "Una destinazione occupata di solito significa che quel braccio e' gia' stato"
    Write-Output "eseguito o e' in corso: spostare la cartella o cambiare paths.models_subdir."
    exit 1
}

if ($SoloVerifica) {
    Write-Output ""
    Write-Output "Solo verifica richiesta: tutti i bracci scelti sono lanciabili."
    exit 0
}

foreach ($braccio in $scelti) {
    $nome = "$($braccio.Lettera) $($braccio.Nome)"
    Write-Output ""
    Write-Output "=== braccio $nome | $(Get-Date -Format s)"
    # -u disattiva il buffering: senza, con l'uscita rediretta su file Python accumula le
    # righe in un blocco e il log resta vuoto per ore, quindi non si distingue una corsa che
    # avanza da una bloccata. Verificato: la prima corsa lanciata senza -u non ha scritto
    # nulla per 55 minuti pur consumando 4298 secondi di CPU.
    & $python -u $addestra --config (Join-Path $radice $braccio.Config) --fold $braccio.Fold
    $esito = $LASTEXITCODE
    if ($esito -ne 0) {
        # Non si interrompe la campagna: un braccio fallito non rende inutili gli altri, e
        # fermarsi sprecherebbe la notte. Il codice resta scritto nel log.
        Write-Output "=== braccio $nome TERMINATO CON ERRORE, codice ${esito}"
    } else {
        Write-Output "=== braccio $nome completato | $(Get-Date -Format s)"
    }
}

Write-Output ""
Write-Output "fine $(Get-Date -Format s)"
Write-Output "Per rileggere che cosa ha prodotto ogni corsa: python scripts\elenca_corse.py --dettaglio"
