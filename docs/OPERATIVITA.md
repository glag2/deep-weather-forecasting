# Esercizio: dati in tempo reale, raccolte 24/7, coda delle corse

Stato al 23/11/2026 per le sezioni 1 e 3-6, con aggiornamenti datati: il quadro della sezione 1 e
la sezione 5 sono al 06/12/2026 (P ricongelato il 06/12 alle 19:35 UTC: conta dall'emissione delle
00 UTC del 07/12/2026 al 30/04/2027); le sezioni 2 e 2bis sono storiche. Il modello e'
descritto in [WINDOWGIST.md](WINDOWGIST.md); calendario e decisioni in
[agent/todo.md](../agent/todo.md). Per riprendere il lavoro da zero:
[agent/HANDOFF.md](../agent/HANDOFF.md).

## 1. Un solo comando

```powershell
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\supervisore.ps1
```

Si lancia quando si vuole e dopo ogni riavvio del PC; un secondo supervisore non parte. Ogni
5 minuti:

| Lavoro | Regola |
|---|---|
| Raccolta analisi IFS (`raccogli_operativo.py`) | sempre viva, riavviata se cade |
| Raccolta previsioni IFS +6...+168 h (corse 00/12) | sempre viva, riavviata se cade |
| Download IMERG fino al 10/10/2026 | ripreso finche' non termina senza errori |
| IMERG recente (store allungato fino a oggi) | ogni 6 h, dopo il download storico |
| Conversione IFS (archivi -> `era5_slots_ifs_oper.zarr`) | ogni 6 h |
| Campi IFS in quota (`scarica_campi_quota_ifs.py --incrementale`) | ogni 6 h |
| Meteotrentino | ogni 24 h |
| ARPAV in tempo reale (`scarica_arpav_tempo_reale.py`) | ogni 6 h |
| ARPAV, MeteoSvizzera, DWD, GeoSphere, Bolzano | ogni 7 giorni |
| Coda delle corse sulla XPU (`coda_prove.ps1`) | solo con `-ConCoda`, IMERG completo e XPU libera; rilanciata se `coda_prove.txt` cambia. Dal 18/10 le code girano a mano (sezione 2) |

Ogni 30 minuti stampa un quadro dello stato: RAM, CPU e disco (con gli altri programmi che
occupano piu' di 2 GB, perche' la GPU integrata usa la stessa RAM), raccolte IFS, corsa in
corso con le ultime epoche (val, T, vento, neve, durata; in giallo le epoche lente) e la
stima di fine, stato di ogni corsa della coda, ultimi successi dei lavori periodici. Lo
stesso quadro, una volta sola e senza avviare nulla, con `-Quadro` (anche a supervisore
attivo); con `-Quadro -Segui` si ridisegna ogni 30 secondi in un terminale dedicato e mostra
anche le corse lanciate a mano (log in `registro\`), i download lunghi con la fine stimata
(in rosso se fermi da 15 minuti), il prossimo giro dei lavori periodici, la memoria
impegnata e la sezione di P (sotto), con barre di avanzamento. In fondo un verdetto: TUTTO OK
(con il prossimo appuntamento in chat) o PROBLEMA con l'elenco (fra cui corsa ferma senza finire,
raccolta o supervisore fermi, download bloccato, memoria impegnata dal 95%, disco sotto 4 GB,
problemi di P); poi gli avvisi da tenere d'occhio (fra cui disco sotto 10 GB, memoria dal 90%,
avvisi di P e dei lavori periodici). Il verdetto E' ORA DI TORNARE IN CHAT non ha piu' segnali
dal 21/11, quando il programma della fase A e' uscito dal quadro. Con `-Segui` il verdetto va
anche nel titolo della finestra. I lavori girano staccati: chiudere il terminale non li
ferma. Con `-InstallaAvvioAutomatico` (una volta) il supervisore parte da solo a ogni
accesso a Windows; `-RimuoviAvvioAutomatico` lo toglie; `-UnGiro` fa un solo giro (prova).

La sezione di P prende l'inizio dal manifesto del congelamento (`congelato_utc` di
`configs/congelamento_p.json`) con la regola di `controlla_archivi.inizio_di_p`, prima emissione
delle 00 UTC non prima del congelamento: "congelato il gg/MM hh:mm UTC; P dal gg/MM al 30/04,
prima prove a secco", poi "P al giorno N di M". Senza manifesto scrive "P non congelato (manca
configs\congelamento_p.json): ogni giornata e' prova a secco" e tiene tutto fra gli avvisi,
mentre piano e verifiche contano P dal 21/12/2026 (sezione 5); un manifesto illeggibile e' un
problema (il piano si ferma). Seguono l'attivita' della giornata (prossimo e ultimo avvio),
l'ultimo giro dal log, le stazioni dell'ultimo giro che le ha aggiornate (con la data del giro,
se non e' l'ultimo) e le ultime previsioni salvate. Da inizio di P sono problemi la giornata non
pianificata o disattivata, un avvio uscito con errore, un giro con previsioni fallite o non
tentate, impronte del congelamento cambiate o emissione di oggi non calcolata, previsioni senza
stazioni e, dalle 11 UTC, "manca la previsione di oggi"; prima, e per i giri di prima
dell'inizio, sono avvisi. IMERG recente e campi IFS in quota rifiutati o fermati per disco (sotto
i 3 GB liberi dei due scarichi) hanno la riga gialla e un avviso, "rifiutato per disco il gg/MM
hh:mm: meno di 3.0 GB liberi" o "fermato per disco il gg/MM hh:mm: X GB liberi, soglia 3 GB"; un
lavoro periodico senza successo da piu' di due intervalli e' un avviso. Giorni di P, ora della
"previsione di oggi", giorno dei giri ed eta' dei file degli scarichi sono in UTC, come piano,
giornata e inneschi delle attivita'; le ore scritte nel quadro (tranne quella del congelamento) e
nel log della giornata sono della macchina, che ha il fuso GMT Standard Time: dal 28/03/2027, con
l'ora legale (UTC+1), i giri delle 09:30 e delle 13:30 UTC vi compaiono alle 10:30 e alle 14:30.

Log in `%TEMP%\dwf_bench\` (`raccogli_operativo.out.log`, `raccogli_step_ifs.out.log`,
`imerg.log`, `imerg_recente.log`, `quota_ifs.log`, `converti_ifs.log`, `meteotrentino.log`,
`arpav_tempo_reale.log`, `stazioni_*.log`, `coda_prove.log`, `valuta_<corsa>.log`);
stato in `%TEMP%\dwf_bench\supervisore\` (`<lavoro>.ok` = ultimo successo,
`imerg_fatto.flag`, `coda_finita.flag`, `coda_<corsa>.fallimenti`).

## 2. La coda delle corse (storico: in P non gira nessuna coda)

`scripts/coda_prove.txt` elenca le config in ordine, una per riga. Per ciascuna
`coda_prove.ps1`:

- salta le corse finite (`models/<nome>/fold_94/latest/metadata.json` con `completed`);
- riprende quelle interrotte (`--resume`); le rifiniture ricominciano da capo;
- usa `train_model.py` o, se la config ha la sezione `rifinitura:`, `rifinisci_modello.py`;
- dopo 2 fallimenti abbandona la corsa (cancellare `coda_<nome>.fallimenti` per ritentare);
- dopo ogni corsa riuscita crea la media delle ultime epoche e fa, prima della corsa
  successiva, la valutazione per quota contro T0 sulla CPU (`valuta_<nome>.log`).

Per aggiungere una corsa: creare la config, aggiungerne il nome a `coda_prove.txt`; il
supervisore con `-ConCoda` rilancia la coda appena la XPU e' libera.

**Due code in parallelo** (dal 18/10), una per terminale, ciascuna col proprio elenco e 2
processi di caricamento per contenere la RAM:

```powershell
# terminale A
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_a.txt -Worker 2
# terminale B
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_b.txt -Worker 2
```

L'uscita va a schermo e in `%TEMP%\dwf_bench\coda_a.log` / `coda_b.log`, che il quadro del
supervisore mostra una per blocco. Se una corsa dell'elenco gira gia' in un altro processo,
la coda aspetta che finisca invece di lanciarla una seconda volta. Dopo un'interruzione si
rilancia lo stesso comando.

**Mentre una corsa gira**, i processi di caricamento dei dati leggono il codice dal disco
all'avvio e alla prima validazione: niente modifiche a `src/dwf` nei ~30-50 minuti dopo ogni
riga `== <corsa>` del log, finche' non compare la prima riga `epoca`. Le corse successive
caricano il codice nuovo: ogni modifica deve lasciare invariato il comportamento a opzioni
spente.

**Corse lanciate a mano** (come fa l'autore dal 18/10): un terminale PowerShell normale per
corsa (non Windows Terminal), comando diretto:

```powershell
cd "<cartella del repo>"; .\.venv-xpu\Scripts\python.exe -u scripts\train_model.py --config configs\h_6h_prova_mudd40.yaml --fold 94 --device xpu --num-workers 2 --resume
cd "<cartella del repo>"; .\.venv-xpu\Scripts\python.exe -u scripts\rifinisci_modello.py --config configs\h_6h_rif_f0.yaml --fold 94 --device xpu --num-workers 2
```

Dopo lo spostamento in OneDrive (21/10) e ogni volta che lo store IMERG si e' allungato, la
prima partenza ricalcola le statistiche di normalizzazione (~50 min, molta RAM): in quella fase
meglio una corsa sola.

**Memoria.** Il PC ha 31 GB e la Intel Arc e' integrata (la memoria della XPU e' RAM). Una
corsa occupa ~21 GB (processo principale ~11 GB, 4 processi di caricamento ~2,4 GB l'uno).
Mentre gira niente lavori pesanti sulla CPU (valutazioni, test completi, previsioni): il
16/10 una corsa e' morta per `MemoryError` e la successiva andava a un terzo della velocita'
in swap. Le valutazioni stanno nella coda, una dopo l'altra.

Il 21/10 sera T2 e' morta quattro volte per `MemoryError` durante il ricalcolo delle
statistiche. Dalle 22:59 un servizio di ricerca file di VS Code lanciava ~2 processi `rg.exe`
al secondo senza chiuderli (~6.600 in un'ora, ~43 GB di memoria impegnata su un limite di
~91). Controllo: `@(Get-Process rg -ErrorAction SilentlyContinue).Count`; se sono piu' di
pochi, chiudere VS Code prima di lanciare una corsa.

## 2bis. La catena della prova C (dal 27/10; storico: ricerca finita il 01/11 senza vincitore)

La prova C (todo A14) parte da sola, con termine e peso della perdita scelti dal codice e non
a mano. Un comando, staccato e a priorita' bassa (chiudere il terminale non lo ferma); un
secondo lancio non parte:

```powershell
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\catena_perdita.ps1
```

Va lanciato entro il 29/10 sera (lanciato il 27/10 alle 12:26). Dopo un riavvio del PC si
rilancia lo stesso comando: riprende da dove era (le corse finite non si ripetono, una corsa a
meta' riparte da capo perche' dura ~47 min). Una corsa ha due tentativi: se fallisce ancora il
candidato esce (un controllo che fallisce ferma invece la catena in errore); rilanciando il
comando, le corse fallite che possono ancora contare per la decisione riprovano. Per vedere cosa
farebbe, senza lanciare nulla:
`.\.venv-local\Scripts\python.exe scripts\ricerca_perdita.py --a-secco` (con `--misura <file>`
per usare una misura diversa da `logs\norme_perdita_h_t0.json`).

In ordine, la catena:

1. **aspetta la coda satellite**: nessun `coda_prove.ps1` con `coda_sat` vivo, e A e B finite,
   fermate a mano (`fermata_<nome>.txt`) o abbandonate dopo 2 fallimenti. Se la coda cade con
   A o B a meta' resta in attesa (il quadro la segnala);
2. **valuta A e poi B con ingressi IFS contro T0, sulla CPU, una dopo l'altra**
   (`valuta_per_quota.py --config configs/h_6h_prova_base40.yaml --config configs/<prova>.yaml --ingressi-ifs --threads 4`).
   Sta qui perche' durante un addestramento la RAM non basta. Una prova abbandonata si salta; un
   fallimento (2 tentativi) e' un avviso nel quadro e non ferma la catena; flag
   `valuta_ifs_<prova>.ok` in `%TEMP%\dwf_bench\supervisore`;
3. **misura le norme dei gradienti** dei cinque termini sulla XPU (`misura_norme_perdita.py`,
   ~1 h), saltata se `logs\norme_perdita_h_t0.json` esiste;
4. **cerca termine e peso** sulla validazione (sotto);
5. **se c'e' un vincitore** scrive `configs\h_6h_prova_loss40.yaml` (= T0 piu' quel peso, unica
   differenza oltre alle cartelle), controlla con `verifica_campagna.py` che sia lanciabile e
   lancia `coda_prove.ps1 -Elenco scripts\coda_loss.txt -Worker 4`: la coda fa la corsa C da zero
   (40 epoche, ~30 h), la riprende se cade e la valuta contro T0. **Senza vincitore la prova C
   non si fa.**

Prima di ogni lancio sulla XPU la catena controlla che non giri `train_model.py`,
`rifinisci_modello.py`, `valuta_per_quota.py` o `misura_norme_perdita.py`, e aspetta. Resta a
priorita' bassa mentre aspetta e torna normale per le fasi di calcolo, come le corse della coda.

**La ricerca.** Peso = quota obiettivo / quota misurata a peso 1, per le quote 3%, 10% e 30% del
gradiente guida e i cinque termini (`spectral`, `gradient`, `tendency`, `water_budget`,
`elevation_bias`): 15 candidati, piu' due controlli a peso 0 (il secondo con un altro seme
dell'ordine dei dati: il loro scarto e' il rumore). Ogni corsa estende T0 **di una sola epoca**
(`train_model.py --estendi-da`, passo costante 3e-5, EMA spenta, niente arresto anticipato) e
dura ~48 min; con passi da una epoca ogni interruzione costa al massimo una corsa e non serve
mai `--resume`. Primo giro: 17 corse. Secondo giro: i migliori 4 e i controlli ricevono altre 2
epoche, ognuno dalla propria corsa; se il migliore di un termine cade al bordo della griglia e
batte i controlli, si aggiunge il passo oltre (1% o 100% di quota, 3 epoche). Il tetto di 24 h
(`--ore-massime`) taglia gli entranti del secondo giro, mai i controlli.

Punteggio all'ultima epoca comune: perdita di validazione **senza** il termine aggiunto
(`val_components` sono senza peso: `val_loss - peso x somma delle componenti del termine`)
contro la media dei controlli. Vince solo chi migliora piu' di
max(scarto fra i controlli, 0,1%) senza peggiorare oltre l'1% nessuna metrica leggibile (MAE di
T, vento e nuvole; Brier e MAE della pioggia; frazione e soglie della neve). A pari merito
(entro 0,1%) vince la quota minore, poi il peso minore. Se vince `water_budget`, l'unita' e' la
somma dei valori `log1p` normalizzati, non mm.

**Dove si vede e cosa resta.** Il quadro del supervisore ha la riga `catena` (attesa,
valutazioni IFS, misura, giro e corsa, fine stimata, vincitore o "nessun vincitore"): gialla se
la catena non e' viva mentre A e B non sono finite o se un avviso e' aperto, rossa se una corsa
fallisce, se si ferma a meta' o se va in errore. Stato completo in `logs\ricerca_perdita_h.json`
(candidati, pesi, quote, metriche, decisione), riassunto per il quadro in
`logs\ricerca_perdita_h_quadro.json`, riassunto leggibile in `agent\research\<data>_ricerca_perdita_h.md`,
log in `%TEMP%\dwf_bench\ricerca_perdita.log` (uscita ed errori in `.out.log` e `.err.log`),
una corsa per file in `%TEMP%\dwf_bench\ricerca_perdita\`, configurazioni e cartelle delle corse
in `models\ricerca_perdita_h\`. A fine ricerca si cancellano i pesi dei candidati scartati e
restano cronologie e metriche. Per rifare la ricerca da capo: fermare la catena e cancellare
`logs\ricerca_perdita_h.json` e `models\ricerca_perdita_h`.

## 3. Fonti di dati

| Fonte | Uso | Ritardo | Store / cartella | Raccolta |
|---|---|---|---|---|
| ERA5 (Copernicus CDS) | storia per l'addestramento, bersaglio | ~5 giorni | `datasets/era5_slots_g_6h.zarr` (2002 -> 31/07/2026: l'asse arriva all'11/08/2026, ma dal 01/08 ci sono solo `tp` e `sf`) | a mano, `aggiorna_accumulo_6h.py` (solo a XPU ferma: cambia lo store che le corse leggono) |
| Analisi IFS (ECMWF open data) | ingressi in esercizio | ~6-11 h | `datasets/operational_archive*/`, nel formato di WindowGist `datasets/era5_slots_ifs_oper.zarr` (dal 21/11/2025, allungato ogni 6 h) | supervisore (raccolta e conversione) |
| Campi IFS in quota (u/v 850 e 700 hPa, q 850 hPa) | ingressi della ricetta in quota | ~6-11 h | `datasets/operational_archive_quota/` | supervisore ogni 6 h (dal 10/11) e `giornata_p.ps1` |
| Stazioni d'ingresso come punti: DWD, GeoSphere, MeteoSvizzera, Bolzano, ARPAV (1.470 attive) | ingressi della finale congelata | ~0,2-1 h (ARPAV in diretta ~20 min) | `datasets/stazioni_punti_6h.zarr` (storico) e `stazioni_punti_recente.zarr` | `giornata_p.ps1` (`aggiorna_stazioni_ingresso.py`); ARPAV in diretta archiviato dal supervisore ogni 6 h |
| Previsioni IFS +6...+168 h | concorrente da battere | poche ore | `datasets/operational_forecast_steps/` (dal 12/10/2026) | supervisore |
| IMERG Late V07 (NASA) | pioggia osservata in ingresso | ~15 h | `datasets/imerg_late_6h.zarr` (dal 2002, allungato ogni 6 h) | supervisore |
| Nuvole Meteosat (EUMETSAT, CLM MSG a 0 gradi) | nuvole in ingresso | ~15 min (misurato il 25/10: prodotto delle 12:15 visibile alle 12:31; `agent/research/2026-10-25_piano_ingressi_satellite.md`, sezione 3) | `datasets/msg_clm_griglia_2004.zarr` (storico) e `msg_clm_recente.zarr` | `giornata_p.ps1` (`aggiorna_nuvole_meteosat.py --scarica`) |
| Neve da satellite (NASA NSIDC, VIIRS di NOAA-20 `VJ110C1` in esercizio) | neve in ingresso | non misurato per NOAA-20 (`VJ110C1`). Il ~1 giorno e' stato misurato il 25/10 su `VNP10C1`, lo stesso VIIRS su Suomi NPP, prodotto dismesso (fermo dal 02/11/2026): giorno 24/10 pubblicato il 25/10 alle 10:21 (`agent/research/2026-10-25_piano_ingressi_satellite.md`, sezione 3). Di NOAA-20 si sa solo che nel 2026 l'84% dei giorni e' uscito in tempo per la regola D-2 (`agent/todo.md`) | `datasets/neve_satellite.zarr` (storico) e `neve_satellite_recente.zarr` | `giornata_p.ps1` (`scarica_neve_satellite.py --incrementale`) |
| Meteotrentino | campi neve (neve fresca, densita'), stazioni | ore | `datasets/stazioni/meteotrentino/` | supervisore, ogni giorno |
| ARPAV, Bolzano, GeoSphere, MeteoSvizzera, DWD | verifica al punto e per quota | 1 giorno | `datasets/stazioni/<rete>/` | supervisore, ogni settimana |

Prima del 21/11/2025 gli open data IFS non hanno `tcc`, `sd` e `sf`: per questo lo store IFS
completo parte da li'.

**Perche' Meteotrentino ogni giorno e le altre reti ogni settimana.** Il servizio senza
chiave di Meteotrentino tiene le misure delle stazioni solo per le ultime 168 ore: un buco
piu' lungo e' perso (lo storico richiede una chiave). Le altre reti tengono lo storico online
e si possono scaricare anche dopo mesi. I rilievi dei campi neve Meteotrentino sono invece
disponibili dal 2003 e si riscaricano gli ultimi 7 giorni, che l'ente corregge.

Licenze: ERA5 Copernicus; IFS open data CC BY 4.0; IMERG NASA (account Earthdata in `.env`);
Meteotrentino, ARPAV, GeoSphere, MeteoSvizzera, DWD CC BY; Bolzano CC0.

## 4. Previsione operativa

```powershell
.\.venv-local\Scripts\python.exe scripts\previsione_operativa.py --config configs\h_6h_5g_finale.yaml
```

In P la lancia la giornata (sezione 5) con `--emissione` per ogni giorno da calcolare; a mano
serve solo per prove. Prende le ultime 21 analisi IFS consecutive dagli archivi, le corregge con
lo scarto medio IFS - ERA5 per variabile, ora UTC e cella (`datasets/correzione_ifs_era5.npz`,
con i campi in quota il `_quota` accanto, da `stima_correzione_ifs.py`; `--senza-correzione` per
toglierla; un modello con `features.correzione_ifs_canali`, D46, le riceve invece grezze con
accanto la correzione mensile della config, `datasets/correzione_ifs_era5_mensile.npz`, e la
provenienza 1, come nella validazione dell'addestramento, e per lui le due opzioni non valgono),
aggiunge IMERG agli stessi istanti (NaN dove non ancora pubblicato; gli ultimi 2 slot
si mascherano come in validazione), nuvole, neve da satellite e stazioni, esegue il modello e
salva in `datasets/previsioni/` la serie al punto (PDI per default) con la temperatura
riportata alla quota reale (DEM Copernicus), la neve fresca attesa per giorno, le probabilita'
delle teste per soglia (neve fresca a 24 h >= 1/10/20 mm, da +24 h) e la provenienza.
L'orizzonte e' quello del modello (20 scadenze = 5 giorni per la ricetta congelata). Le
probabilita' di soglia al punto sono quelle della cella, non corrette per la quota reale.
Accanto salva `<emissione>_<modello>_dolomiti.npz` (~0,2 MB): i campi della previsione nel
riquadro del cerchio delle Dolomiti dei gruppi `dolomiti/*` (160 celle), con la maschera del
cerchio e il riquadro negli indici della griglia, per verificare P contro ERA5 come R (dal 23/11
sera, decisione dell'autore).

## 5. Regole dell'esercizio P

> **11/12/2026 (D48): il P congelato il 06/12 e' chiuso senza emissioni verificate.** I pesi dei
> modelli congelati non sono disponibili; la prossima verifica prospettica parte con A27, dopo il
> suo giudizio, con un congelamento nuovo. Le regole sotto restano il riferimento per quel P.

- Verifica prospettica P dalla prima emissione delle 00 UTC non prima del congelamento al
  **30/04/2027**: col ricongelamento del 06/12/2026 alle 19:35 UTC (D43, dopo le correzioni della
  revisione del 03/12 e della revisione avversaria) P conta dall'emissione del **07/12/2026**; le
  previsioni dal 02/12 al 06/12 sono prove a secco. Ogni modifica a un file elencato nel manifesto
  (`configs/congelamento_p.json`) richiede un nuovo ricongelamento, che sposta l'inizio di P alla
  prima emissione delle 00 UTC dopo di esso (`controlla_archivi.inizio_di_p`). Si fa ad albero
  pulito e con `.venv-local`, l'interprete della giornata (il manifesto registra python e pacchetti
  di chi lo scrive): commit "Unfreeze" con `git rm configs/congelamento_p.json`, poi
  `.\.venv-local\Scripts\python.exe scripts\congela_p.py --scrivi`, la verifica
  `.\.venv-local\Scripts\python.exe scripts\congela_p.py` (deve dire "impronte del congelamento: N
  invariate") e il commit "Refreeze".
- Le previsioni si possono calcolare in ritardo purche' i dati di partenza di ogni giorno
  siano archiviati (analisi IFS e slot IMERG): per questo le raccolte devono restare vive.
- Al congelamento `scripts/congela_p.py --scrivi` registra in `configs/congelamento_p.json` le
  impronte SHA-256 di codice (moduli di `src/dwf` e script della giornata), config, pesi, metadati
  e statistiche dei due modelli, correzioni IFS, statici, DEM del punto, elenco delle stazioni
  d'ingresso e pacchetti dell'ambiente, col commit del codice; da li' nulla di cio' che cambia
  l'uscita si tocca. La giornata le verifica a ogni avvio: se una e' cambiata le previsioni girano
  lo stesso, ma la giornata esce con 1 e log e quadro lo dicono. Un modulo nuovo in `src/dwf` si
  elenca soltanto; modificare uno esistente fa fallire la verifica. Congelamento del 23/11
  (`61ac345`), rifatto il 23/11 sera (`0658be8`, codice `e9cfd41`) quando la previsione ha
  cominciato a salvare i campi delle Dolomiti: cambiata solo l'impronta di
  `previsione_operativa.py`. Rifatto il 26/11 (`490444c`, codice della fonte INCA spento nei
  modelli congelati) e il 02/12 (`29e4868`, codice `2729c26`) quando la giornata ha cominciato a
  calcolare anche la versione con INCA: cambiate solo le impronte di `previsione_operativa.py` e
  `giornata_p.ps1`, uscite di finale e sicurezza identiche. Di nuovo il 02/12 (`94f5a0a`, codice
  `e56df00`) per la correzione GeoSphere di `aggiorna_stazioni_ingresso.py`, e ancora (`16e832e`,
  codice `90c8138`) per la pioggia di Bolzano e DWD nello stesso script, e il 02/12 sera (`2af614b`,
  codice `78dcfa8`) per la soglia di disco degli aggiornamenti della giornata, scesa da 8 a 3 GB. Il
  06/12, dopo le correzioni del 05-06/12 (D43), tolto (`e09bf94`) e rifatto alle 19:35 UTC
  (`38fd619`, codice `e09bf94`): 128 impronte invece di 119, cambiate le 17 del codice corretto e
  aggiunte quelle di tre script di P (`archivio_operativo.py`, `costruisci_maschere_griglia.py`,
  `download_meteosat_cloud_masks_direct.py`), dei due moduli `corse_ifs.py` di D41 in `src/dwf` e le
  quattro voci `:limiti` dei due modelli.
- La giornata di P parte da sola ogni giorno alle 09:30 UTC (decisione dell'autore del 21/11) e,
  dal 07/12, di nuovo alle 13:30 UTC (decisione dell'autore del 06/12: il 02 e il 03/12 il giro
  delle 09:30 aveva trovato incompleti gli ingressi dell'emissione del giorno, poi calcolata a mano):
  attivita' pianificata `\dwf\giornata_p` dell'utente, solo con l'utente collegato, recuperata
  all'accensione se saltata; i giorni persi li calcola il giro dopo (fino a 14 giorni, segnati in
  ritardo): dal 05/12 il piano (`controlla_archivi.py --piano`) ripropone ogni emissione senza
  previsione completa dalla piu' tarda fra la prima previsione salvata del modello, la prima emissione
  di P (`controlla_archivi.inizio_di_p`) e 14 giorni prima di oggi, anche
  se dopo ce n'e' una salvata; una previsione salvata illeggibile si salta, con l'indicazione `-Da`
  per ricalcolarla quando si legge. Esegue `scripts\giornata_p.ps1 -Config configs\h_6h_5g_finale.yaml -ConfigSicurezza
  configs\h_6h_5g_base40.yaml -ConfigAggiuntiva configs\h_6h_5g_innesto.yaml`, log
  `%TEMP%\dwf_bench\giornata_p.log`. Dal 02/12 (decisione dell'autore, D39) calcola dopo i due
  modelli di P anche la versione con INCA, fuori da P: stessi file piu'
  `<emissione>_h_6h_5g_innesto_1km.npz` (t2m, td2m, u10, v10 e deviazione di t2m sul riquadro
  INCA, ~4,8 MB al giorno) e le colonne `*_1km` nella tabella. Controllo:
  `Get-ScheduledTaskInfo -TaskPath '\dwf\' -TaskName giornata_p` (LastRunTime, LastTaskResult).
  Il giro delle 13:30 salta le previsioni gia' salvate e calcola solo quelle rimaste indietro; se
  quello delle 09:30 gira ancora, non parte (istanze multiple: ignora la nuova). Dal 06/12 la
  giornata esce con 1 anche quando l'emissione di oggi del modello di P (`-Config`) resta senza
  previsione per ingressi incompleti, e la riga `fine` del log conta le emissioni con ingressi
  incompleti; il quadro mostra l'ultimo giro e le stazioni dell'ultimo giro che le ha aggiornate.
- Verifica contro ERA5, a inizio mese per il mese finito (ERA5 esce con ~5 giorni di ritardo e un
  mese si ingerisce solo intero; il CDS vuole una richiesta per volta):

  ```powershell
  .\.venv-local\Scripts\python.exe scripts\download_era5.py --config configs\verifica_era5_p.yaml --from-month AAAA-MM --to-month AAAA-MM
  .\.venv-local\Scripts\python.exe scripts\ingest_era5.py --config configs\verifica_era5_p.yaml --month AAAA-MM
  .\.venv-local\Scripts\python.exe -u scripts\verifica_p.py --a AAAA-MM-GG
  ```

  Lo store `datasets/verifica_era5_p.zarr` copre il riquadro del cerchio delle Dolomiti dal
  19/11/2026 al 05/05/2027; `verifica_p.py` confronta i `_dolomiti.npz` dei due modelli con
  ERA5, la corsa IFS delle 00 UTC alle stesse scadenze (dagli step archiviati; ~11 s a emissione
  la prima volta, poi da `datasets/tables_verifica_p/ifs`), la persistenza e la climatologia del
  fold 94 (la prima volta la calcola, ~10 min). IFS verificata su ERA5 paga la diversa orografia e
  il non essere addestrata su ERA5: il confronto con IFS e' indicativo.

  Alle stazioni e ai campi neve (contratto, annotazione del 24/11), dopo lo stesso scarico di
  ERA5 (senza lo store di verifica gira senza il riferimento ERA5):

  ```powershell
  .\.venv-local\Scripts\python.exe -u scripts\verifica_p_stazioni.py --a AAAA-MM-GG
  ```

  Usa le 382 stazioni d'ingresso del cerchio delle Dolomiti che cadono nel riquadro (osservazioni
  dallo store recente, che la giornata di P allunga ogni mattina) e i 55 campi neve Meteotrentino
  (rilievi scaricati dal supervisore ogni giorno). Se il PC resta spento piu' di 6 giorni, le
  osservazioni di quei giorni mancano: le coppie restano fuori. Per le ARPAV (164 delle 382), che
  pubblicano medie orarie, dal 06/12 la t2m vera e la climatologia sono il valore all'istante,
  (m(t) + m(t + 1 h)) / 2, dagli archivi orari di `datasets/stazioni/arpav` letti per intero (tutti
  gli anni, ~1,4 GB su disco; stima ~3 min e ~0,7 GB di memoria in piu' a ogni esecuzione; se OneDrive
  li ha resi solo online si riscaricano); la persistenza usa solo cio' che c'e' all'emissione (allo
  slot dell'emissione il valore dello store). Decisione dell'autore del 06/12 (D43).

  Senza `--da` i due script partono dalla prima emissione delle 00 UTC dopo il congelamento
  (`controlla_archivi.inizio_di_p`, da `congelato_utc` di `configs/congelamento_p.json`; senza manifesto il
  21/12/2026). Dal 05/12 le variazioni % appaiate hanno intervalli al 95% jackknife-t
  (`dwf.valutazione_quota.intervallo_variazione_relativa`, la stessa di `valuta_per_quota.py`,
  `correzione_locale.py`, `valuta_innesto.py` e del confronto con IFS; con meno di due blocchi non si
  stimano). I blocchi sono di 10 giorni di emissione, contati dalla prima emissione verificata, anche
  per gli intervalli bootstrap delle metriche di una sola previsione (D44: a 5 giorni i blocchi vicini
  risultano correlati e l'intervallo troppo stretto); le valutazioni gia' pubblicate restano coi
  blocchi di 5 giorni e `--giorni-per-blocco` cambia la lunghezza solo per le prove. Il percentile
  del bootstrap usato prima (`intervallo_percentile_storico`) resta solo per rifare i numeri passati.

## 6. Dopo un riavvio o un problema

1. Dopo un riavvio del PC, un solo comando:

   ```powershell
   cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\riparti_dopo_riavvio.ps1
   ```

   Rilancia il supervisore se non e' vivo (che a sua volta riavvia raccolte IFS e lavori
   periodici), toglie i blocchi delle corse del formato di prima (il solo PID, che dopo un riavvio
   puo' essere di un altro processo) quando non e' vivo nessun addestramento o rifinitura (i
   blocchi vivi restano; quelli "PID e istante di avvio" li giudica `train_model.py`); controlla
   che la giornata di P sia pianificata e apre il quadro; si puo' rieseguire, `-Prova` elenca
   soltanto, log in
   `%TEMP%\dwf_bench\riparti_dopo_riavvio.log`. La giornata di P non va rilanciata: se e' stata
   saltata a PC spento parte da sola all'accesso. Le stazioni ARPAV in tempo reale restano
   online ~2,5 giorni: dopo uno spegnimento piu' lungo i giorni mancanti li copre solo
   l'archivio pubblicato, che arriva con 8-9 giorni di ritardo.
2. Se una corsa e' stata interrotta, la coda la riprende da sola dall'ultimo snapshot.
3. Se VS Code ha risalvato copie vecchie dei file (successo il 13/10 e il 14/10):
   `git status`; i file modificati senza motivo si salvano in `%TEMP%\dwf_bench\` e si
   ripristinano con `git restore`.
