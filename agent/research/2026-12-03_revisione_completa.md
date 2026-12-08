# Revisione del progetto WindowGist - 03/12/2026

## Perimetro e metodo

Revisione del codice senza modifiche al modello, agli script congelati di P, alle
configurazioni, ai pesi o ai dati. Base Git della prima passata: `333d8ea`; nella seconda
sono comparsi `b159804` e `d764423`, con documentazione e stato aggiornati dall'autore, branch
`sposta-su-onedrive`. Le modifiche gia' presenti nel worktree sono conservate e non
attribuite a questa revisione. Particolare attenzione agli aggiornamenti del
24/11-03/12: sorgente INCA e uscite a 1 km, stazioni, D40 e gestione quotidiana di P.

**Riprodotto** indica un controllo eseguibile su dati sintetici o file temporanei;
**da codice** indica un percorso verificato, senza riproduzione operativa.
Le opportunita' di prestazioni non equivalgono a miglioramenti di accuratezza misurati.
Le raccomandazioni non autorizzano modifiche durante l'esperimento congelato P.

## Il report soddisfa la richiesta?

**La prima edizione la soddisfaceva in parte, non in senso esaustivo.** Copriva i percorsi
centrali, gli aggiornamenti recenti, prestazioni, logica, struttura e pipeline; ogni rilievo
conteneva gia' una raccomandazione. Non dimostrava pero' una verifica di tutto il progetto:
453 test mirati non sono la suite completa, mancava una matrice esplicita di copertura e
le raccomandazioni non erano ancora piani di correzione con criteri di accettazione.

**L'edizione integrata risponde alla richiesta come revisione ampia e documentata**, non
come certificazione. Include modello, pipeline, aggiornamenti recenti, orchestrazione,
packaging, prestazioni e idee di correzione con test. La seconda analisi esercita anche
l'intera suite offline: 1789 test in 111 moduli, con un fallimento filesystem descritto
sotto e poi non riprodotto al retry mirato. Non e' corretto sintetizzarla come
"suite interamente verde al primo tentativo".

Restano distinte tre cose: difetti riprodotti, rischi motivati dal codice e ipotesi da
misurare. Una revisione, anche estesa a tutti i test, non puo' certificare l'assenza di
altri errori o di margini di prestazioni: le aree non verificate restano dichiarate.

## Copertura della seconda analisi

La copertura distingue lettura mirata del codice, test offline, simulazioni e misure.
"Suite completa" significa tutti i test presenti, non ogni comportamento possibile.

| Area | Verifiche effettive | Cosa non dimostrano |
|---|---|---|
| WindowGist e teste | Percorsi locali/globali, padding, RoPE, mixer, stazioni, sorgente INCA; test di rete, gradienti, cache e loss | Superiorita' meteo o stabilita' di un nuovo training lungo |
| Architetture legacy e fusione satellite | Suite dei modelli, contratti del dataset e della fusione, controlli statici | Rivalidazione scientifica di tutte le varianti storiche |
| Training, EMA, optimizer e scheduler | Lettura dei percorsi di training/resume; test CMuon, EMA, plateau, checkpoint, sampler; prove R04/R05/R11 | Equivalenza end-to-end di un resume XPU reale |
| ERA5, accumuli, split e normalizzazione | Test di ingestione, finestre, gap, unita', holdout e cache; griglie ostili di R19 | Contenuto integrale degli store; due test GRIB reali sono saltati |
| IFS, IMERG e satelliti | Lettori, accumuli e allineamenti esercitati con fixture; cache e input/output verificati | Disponibilita' e correttezza attuale di ogni servizio remoto |
| Stazioni | Test GeoSphere, Bolzano, DWD, ARPAV, serie e token; simulazione del guasto parziale R08 | Qualita' attuale dei sensori o indipendenza dalle analisi assimilanti |
| INCA v1/v2 e raccordo | Lettori, aggregazione, cambi mese, attributi store, normalizzazione e CV sintetica | Validita' stagionale del raccordo o rifacimento della prova A24 |
| Inferenza e prodotti | Test di previsione, emissione, punto e serializzazione; casi parziali e overflow | Nuovo dry run completo su dati live o XPU |
| Verifiche P/R/D40 | Lettura dei protocolli e dei chiamanti; test delle metriche e casi di maschere, date e bootstrap | Nuova apertura di R/D40, nuovi risultati meteorologici o nuovi criteri post hoc |
| Giorno P e ripartenza | Lettura degli script e parser PowerShell; controllo in sola lettura delle impronte | Prova di riavvio macchina, task pianificato e servizi reali |
| Code e guardie | AST, funzioni isolate con processi finti e argomenti dei chiamanti; R17/R18 | Stress test multiprocesso reale o collaudo di tutti i percorsi di errore |
| Dashboard ed esecuzioni | Test completi, API delle config e stato delle corse simulato; R20/R21 | Collaudo visuale/browser o sicurezza di un servizio esposto |
| Packaging, Docker e dipendenze | Manifesti letti, import e entry point verificati, scansione statica di pattern rischiosi | Build Docker/installazione pulita, vulnerability scan remoto o penetration test |
| Prestazioni | Costo algebrico dei tensori e microbenchmark CPU O01 | Tempi end-to-end o guadagni su XPU delle ottimizzazioni proposte |
| Documentazione e presentazione | Diff recenti di nomi/etichette/testi, senza sovrascrivere il lavoro dell'autore | Render e controllo visuale di tutte le pagine/slides/GIF |

Le modifiche documentali `b159804` e `d764423` e quelle in corso nella presentazione sono
esterne alla revisione e sono state lasciate intatte. La lettura dello stato D40 serve
solo a riconoscere il protocollo corrente: qui non si riottimizzano le varianti dopo il risultato.

## Sintesi per priorita'

**21 rilievi software: 3 P1, 16 P2, 2 P3.** Non ho riscontrato un motivo per modificare
di nascosto la ricetta congelata o riaprire i risultati riservati. Esistono pero' difetti
nel recupero, nella riproducibilita' e nella verifica che richiedono interventi espliciti.

| Priorita' | ID | Rilievo | Area |
|---|---|---|---|
| P1 | R01 | Prodotto parziale considerato completo e non recuperato | P, persistenza |
| P1 | R03 | MAE neve confrontato su popolazioni diverse, possibile graduatoria invertita | Verifica P |
| P1 | R04 | Resume dell'estensione rifiutato prima di un nuovo minimo | Training |
| P2 | R02 | Intervalli D40 allargati ai mesi interi | D40, nuovo |
| P2 | R05 | RNG di dataset/worker e XPU non ripristinati | Riproducibilita' |
| P2 | R06 | Cache non legata a tutte le dipendenze numeriche | Valutazione, INCA |
| P2 | R07 | Ore precedenti al mese perse nella ripresa INCA | Dati, nuovo |
| P2 | R08 | Guasto di una stazione annulla i successi della rete | Ingressi operativi |
| P2 | R09 | Date senza nessuna previsione omesse dalle esclusioni | Copertura di P |
| P2 | R10 | Sigma pubblicata diversa dalla sigma della loss | Inferenza |
| P2 | R11 | Checkpoint non transazionale: pesi nuovi con stato vecchio accettati | Persistenza |
| P2 | R12 | Overflow int16 nelle uscite a 1 km | Inferenza, nuovo |
| P2 | R13 | Helper operativi fuori dal manifesto del congelamento | Integrita' di P |
| P2 | R14 | Un solo blocco produce comunque un IC a larghezza zero | Statistica |
| P2 | R15 | CLI inesistente e dipendenza runtime opzionale | Packaging |
| P3 | R16 | Cache IFS ignora il numero di scadenze richiesto | API di verifica |
| P2 | R17 | Coda addestra un fold ma valuta sempre il default 94 | Orchestrazione |
| P2 | R18 | Due code in attesa si bloccano reciprocamente | Orchestrazione |
| P2 | R19 | Ingestione accetta griglie traslate o longitudini invertite | Dati |
| P2 | R20 | Parametri dashboard aggirano i vincoli globali della config | API, struttura |
| P3 | R21 | Early stopping completato mostrato come interruzione | Dashboard legacy |

P1 = possibile blocco del flusso o conclusione scientifica errata su un percorso corrente;
P2 = difetto di correttezza, robustezza o contratto con un trigger circoscritto;
P3 = difetto latente non attivato dai default correnti. La gravita' non e' una misura
della frequenza osservata: nessuna corruzione di pesi reali e' stata dimostrata qui.

## Difetti verificati

### R01 - P1: previsione parziale considerata completa e non recuperabile automaticamente

- **Stato:** riprodotto; percorso operativo attivo, antecedente alle ultime modifiche INCA.
- **Codice:** [pianificatore](../../scripts/controlla_archivi.py#L303),
  [blocco del rilancio](../../scripts/previsione_operativa.py#L246),
  [scritture finali](../../scripts/previsione_operativa.py#L966).
- **Problema:** il produttore scrive prima CSV, poi campi Dolomiti, eventuali campi a 1 km
  e infine JSON, direttamente nei percorsi definitivi. Il pianificatore accetta la sola
  esistenza del CSV oppure del JSON come emissione salvata. Il produttore rifiuta il
  normale rilancio se esiste anche uno solo degli artefatti.
- **Prova:** in una directory temporanea, un CSV contenente solo `utc,t2m` e nessun JSON/NPZ
  e' restituito da `previsioni_salvate` come emissione del 03/12 gia' salvata;
  `controlla_uscita_libera(..., False)` rifiuta il rilancio.
- **Impatto:** disco pieno, interruzione o errore OneDrive dopo il CSV possono lasciare un
  prodotto incompleto, escluso dalle esecuzioni automatiche successive. Il rischio e'
  concreto con circa 4,6 GB liberi osservati all'inizio della revisione.
- **Raccomandazione:** salvare in staging, validare tutti gli artefatti richiesti dalla config
  e pubblicare un manifesto di completamento per ultimo. Pianificatore e produttore devono
  usare lo stesso contratto di completezza. Testare interruzioni fra ogni scrittura, senza
  promuovere gli artefatti parziali a risultati di P.

### R02 - P2: D40 estende gli intervalli richiesti ai mesi interi

- **Stato:** riprodotto; nuovo percorso D40.
- **Codice:** [selezione di mesi e giorni](../../scripts/correzione_locale.py).
- **Problema:** `mesi_di_prova` usa `da`/`a` per scegliere quali mesi visitare, ma restituisce
  primo e ultimo giorno del mese; `giorni_del_mese` include poi tutte le emissioni del mese.
  Il percorso e' usato sia per lo sviluppo sia per la prova.
- **Prova:** richiesta 15-20/11/2026 con emissioni sintetiche 01, 15, 20 e 30/11: vengono
  selezionate tutte e quattro, non solo il 15 e il 20.
- **Impatto:** finestre parziali non rispettano il perimetro dichiarato; confini di sviluppo
  e prova nello stesso mese possono sovrapporsi anche se il controllo degli argomenti passa.
  I default attuali, entrambi su mesi interi, non sono affetti da questo sconfinamento.
- **Raccomandazione:** intersecare il mese con i limiti richiesti mantenendo separato il
  cutoff dell'addestramento al primo giorno del mese. Testare confini interni allo stesso mese.

### R03 - P1: il confronto del MAE nei giorni nevosi usa campioni diversi per modello

- **Stato:** riprodotto; verifica corrente di P ai campi neve, non D40.
- **Codice:** [aggregazione per modello](../../scripts/verifica_p_stazioni.py#L700),
  [selezione dei giorni nevosi](../../src/dwf/neve24.py#L107).
- **Problema:** `stampa_campi` chiama `somme_campi` separatamente per ogni previsione.
  `errore_giorni_nevosi` seleziona osservata >= 1 mm OPPURE la previsione del singolo metodo
  >= 1 mm. Gli errori inizialmente appaiati per disponibilita' vengono quindi mediati su
  sottoinsiemi diversi prima di confrontarne il rapporto e gli intervalli.
- **Prova:** osservato `[2, 0]`, metodo A `[0, 0]`, metodo B `[1, 2]`.
  Il codice produce MAE A = 2 su un caso, B = 1,5 su due casi: A sembra peggiore.
  Sull'unione comune dei giorni nevosi A = 1 e B = 1,5: il giudizio si inverte.
- **Impatto:** il rapporto di MAE non e' un confronto appaiato sulla stessa popolazione;
  il bootstrap non corregge la diversa selezione. POD/FAR/SEDI hanno un percorso distinto:
  questo rilievo non implica che anche quelle contingenze siano sbagliate.
- **Raccomandazione:** scegliere una maschera comune, osservazioni oppure unione esplicita di
  tutti i metodi, e mantenerla identica per tutte le somme e repliche bootstrap. Aggiungere
  il caso con inversione di graduatoria. D40 usa gia' un'unione comune in `stampa_neve`.

### R04 - P1: ripresa di un'estensione bloccata dal checkpoint migliore della sorgente

- **Stato:** riprodotta la combinazione di metadati che il percorso reale produce.
- **Codice:** [guardia iniziale](../../src/dwf/train.py#L1291),
  [copia del migliore della sorgente](../../src/dwf/train.py#L1439).
- **Problema:** `--estendi-da` copia il best della sorgente con la sua provenienza nella
  destinazione. Se le nuove epoche non migliorano il minimo, quel best resta della config
  sorgente, mentre `latest` appartiene all'estensione. Al successivo `--resume` la guardia
  controlla prima il best con l'impronta dell'estensione e lo rifiuta, prima di leggere
  lo snapshot valido di `latest`.
- **Prova:** directory temporanea con best di impronta `source` e latest di impronta
  `extension`: la guardia su latest passa; quella iniziale sulla radice solleva `TrainingError`.
- **Impatto:** una corsa lunga estesa e interrotta prima di un nuovo minimo puo' non riprendere
  dalla coda. Non e' un problema delle sole corse di ricerca a un'epoca.
- **Raccomandazione:** separare la provenienza del best ereditato dall'identita' della corsa
  destinazione e validare la ripresa sul suo latest. Testare estensione, epoca senza
  miglioramento, interruzione e resume; non aggirare la guardia per tutte le corse.

### R05 - P2: la ripresa non ripristina gli RNG del dataset e della XPU

- **Stato:** riprodotto il riavvio dell'RNG del dataset; assenza dello stato XPU verificata da codice.
- **Codice:** [stato runtime](../../src/dwf/checkpoint.py#L79),
  [generatori degli aumenti](../../src/dwf/data/dataset.py#L1044),
  [avanzamento del solo campionatore](../../src/dwf/train.py#L1448).
- **Problema:** lo snapshot salva gli RNG globali torch CPU, NumPy e Python. Gli aumenti
  usano invece `np.random.default_rng` propri del dataset e per worker: mascheratura IMERG,
  ritardo neve, spegnimento stazioni/INCA e differenze IFS non sono nello snapshot.
  Avanzare il batch sampler non consuma le estrazioni del dataset. Non viene inoltre
  salvato/ripristinato lo stato dei generatori torch XPU.
- **Prova:** un generatore delle stazioni consuma due blocchi; ricreando il dataset con lo
  stesso seme, il blocco ottenuto e' identico al primo e diverso dalla continuazione.
- **Impatto:** stesso seme e stesso ordine delle finestre non implicano continuazione
  numericamente equivalente dopo un'interruzione. Dropout e rumore sul device aggiungono
  un'altra fonte di divergenza; non quantificata qui sui checkpoint reali.
- **Raccomandazione:** RNG deterministici per epoca/campione/occorrenza oppure snapshot
  completo per worker e device. Verificare una corsa interrotta contro una continua, con
  aumenti effettivamente accesi e con il numero operativo di worker.

### R06 - P2: cache di valutazione incompleta rispetto agli ingressi effettivi

- **Stato:** riprodotto sul cambio delle statistiche; ulteriori omissioni verificate da codice.
- **Codice:** [chiave della cache](../../scripts/valuta_per_quota.py#L296).
- **Problema:** la chiave contiene pesi, config e, con IFS, correzione e metadati/manifest
  di quello store. Non contiene `norm_stats.parquet`, i dati delle stazioni, INCA, il
  raccordo v2 -> v1, IMERG, i satelliti o una versione del codice delle metriche.
  Stessi inizi e nomi dei gruppi non dimostrano che le somme siano ancora valide.
- **Prova:** con config INCA e pesi fissi in un progetto temporaneo, sostituire i byte di
  `norm_stats.parquet` lascia identica `chiave_cache(config, 94, False)`.
- **Impatto:** correggere uno store o ristimare il raccordo senza cambiare il percorso puo'
  restituire somme della vecchia versione come se fossero attuali. Rilevante alla ristima
  del raccordo gia' prevista a fine v1. Non e' stata dichiarata invalida una cache reale
  senza verificarne la storia.
- **Raccomandazione:** manifesto delle dipendenze numeriche e della versione delle metriche;
  distinguere aggiornamenti oltre il periodo usato da correzioni delle finestre valutate.
  Testare l'invalidazione cambiando una dipendenza alla volta.

### R07 - P2: ripresa INCA senza le ore a cavallo del mese

- **Stato:** riprodotta l'aggregazione; il ramo di ripresa e' verificato da codice.
- **Codice:** [aggregazione a sei ore](../../scripts/scarica_inca.py#L149),
  [salto dei mesi completi](../../scripts/scarica_inca.py#L406).
- **Problema:** per lo slot 00 del primo giorno, somma/media richiedono le ore 19-23 del
  mese precedente. Il flusso le conserva solo se quel mese viene letto nello stesso run;
  se e' gia' nel manifest lo salta e imposta `coda = None`. Riscaricare il mese corrente
  riscrive quindi il primo slot aggregato come NaN, anche se prima era completo.
- **Prova:** sette valori orari unitari dal 01/12 00 alle 06 danno NaN per lo slot 00;
  aggiungendo le cinque ore precedenti lo stesso accumulo vale 6.
- **Impatto:** buchi o regressioni di copertura mensili in `tp6` e `gl`; `gl` e' un ingresso
  della configurazione INCA. Le variabili istantanee non hanno questo difetto.
- **Raccomandazione:** recuperare sempre le cinque ore antecedenti al primo mese lavorato,
  oppure preservare l'aggregato precedente se la riscrittura ha dati incompleti.
  Testare download continuo contro ripresa con mese precedente gia' completo.

### R08 - P2: un timeout di una stazione annulla il risultato dell'intera rete

- **Stato:** riprodotto senza rete.
- **Codice:** [parallelismo per stazione](../../scripts/aggiorna_stazioni_ingresso.py#L92),
  [gestione dell'errore per rete](../../scripts/aggiorna_stazioni_ingresso.py#L353).
- **Problema:** `list(executor.map(...))` propaga l'eccezione di un solo task.
  Il chiamante intercetta al livello della rete e scarta anche le risposte gia' riuscite.
  Il recente conserva i vecchi valori, ma negli slot nuovi quella rete resta indisponibile.
- **Prova:** tre stazioni sintetiche, due valide e una con `requests.Timeout`: `_per_stazione`
  solleva e non restituisce alcuna delle due risposte valide.
- **Impatto:** un problema locale puo' togliere centinaia di stazioni dai nuovi ingressi.
  L'avviso e' nel log dell'updater; il riepilogo della previsione segnala soprattutto slot
  completamente vuoti, non la perdita parziale di una rete.
- **Raccomandazione:** raccogliere esiti/errori per stazione, mantenere i successi e registrare
  copertura e stazioni fallite nella provenienza. Testare una rete parzialmente guasta.

### R09 - P2: la verifica di P non elenca i giorni totalmente privi di previsioni

- **Stato:** riprodotto.
- **Codice:** [inventario delle emissioni](../../scripts/verifica_p.py#L118).
- **Problema:** il calendario viene costruito dai file trovati, non dai giorni richiesti.
  Se per una data non esiste nessun file Dolomiti, la data non entra nemmeno fra le escluse.
- **Prova:** intervallo 01-03/12 con entrambi i modelli presenti solo il 02/12:
  una emissione completa e `escluse = []`, senza menzione del 01 e 03/12.
- **Impatto:** il report delle esclusioni non descrive tutta la disponibilita' di P e puo'
  nascondere la perdita di giorni meteorologicamente difficili. Non modifica da solo le
  metriche sui giorni presenti, ma ne cambia la rappresentativita'.
- **Raccomandazione:** calendario atteso esplicito, con stato per giorno/modello e motivi
  separati per mancata emissione, prodotto parziale, IFS mancante ed ERA5 non ancora disponibile.

### R10 - P2: l'incertezza di temperatura pubblicata non usa la trasformazione della loss

- **Stato:** riprodotta la differenza numerica fra le trasformazioni.
- **Codice:** [NLL gaussiana](../../src/dwf/models/losses.py#L114),
  [sigma operativa grossa](../../src/dwf/predict.py#L206),
  [sigma fine coerente con la loss](../../src/dwf/predict.py#L322).
- **Problema:** la loss usa `soft_clamp(log_var)`, mentre la griglia grossa pubblica sigma
  con `np.clip(log_var, -10, 10)`. La nuova uscita fine usa invece `soft_clamp`.
- **Prova:** a log-varianza grezza 10 la sigma pubblicata e' 1,414214 volte quella usata
  dalla NLL; a 7 il rapporto e' 1,024591, vicino a 0 e' circa 1.
- **Impatto:** intervalli della griglia grossa e fine non hanno la stessa semantica; la
  distorsione puo' contare sulle varianze estreme. Non e' stata misurata la frequenza di
  questi valori nel modello congelato, quindi non e' una stima del suo errore medio.
- **Raccomandazione:** un'unica trasformazione per loss, valutazione e pubblicazione;
  verificare coperture per scadenza e quota prima di un eventuale cambiamento dopo P.

### R11 - P2: atomicita' per file, non per generazione del checkpoint

- **Stato:** riprodotto con un checkpoint temporaneo minimo.
- **Codice:** [pesi e metadati](../../src/dwf/persistence.py#L158),
  [stato runtime](../../src/dwf/checkpoint.py#L69),
  [sequenza di salvataggio](../../src/dwf/train.py#L1099).
- **Problema:** le rinomine proteggono il singolo file, ma pesi, metadati e array/stato JSON
  sono pubblicati in passi distinti. Se si interrompe dopo la sostituzione dei pesi e prima
  dei metadati, questi ultimi e lo stato possono entrambi riferire l'epoca vecchia: il
  controllo di uguaglianza delle epoche passa, senza verificare la generazione dei pesi.
- **Prova:** salvataggio di pesi e stato all'epoca 0, sostituzione dei soli pesi con valori
  della generazione successiva, poi `load_model` e `load_training_state`: entrambi riescono,
  metadati e runtime dicono epoca 0, ma i pesi caricati sono quelli nuovi.
- **Impatto:** una ripresa puo' usare pesi e momenti dell'ottimizzatore di passi diversi.
  E' una finestra di interruzione, non la prova che un checkpoint esistente sia corrotto.
- **Raccomandazione:** generazioni immutabili con ID/checksum comune e puntatore finale
  atomico; conservare l'ultima generazione completa. Testare fault injection fra ogni
  pubblicazione, anche fra array e JSON dello stato.

### R12 - P2: la quantizzazione a 1 km puo' trasformare sigma positive in valori negativi

- **Stato:** riprodotto sulla funzione operativa.
- **Codice:** [conversione in centesimi int16](../../scripts/previsione_operativa.py#L619).
- **Problema:** `campi_1km` arrotonda e converte con `astype(np.int16)` senza controllo
  dell'intervallo. Il formato riserva -32768 come mancante e rappresenta al massimo 327,67.
  Una sigma consentita dalla trasformazione della NLL puo' superare questo massimo.
- **Prova:** sigma float 400,0 viene salvata come intero -25536 e riletta come circa
  -255,36, non come mancante o valore saturato. Le medie fuori intervallo hanno lo stesso rischio.
- **Impatto:** un prodotto a 1 km puo' contenere un'incertezza negativa pur essendo un NPZ
  formalmente valido. La frequenza sui campi gia' prodotti non e' stata misurata.
- **Raccomandazione:** range check con errore/flag esplicito, scala dedicata alla sigma o
  formato piu' ampio. Non saturare silenziosamente senza dichiarare la perdita informativa.
  Testare limiti, sentinella, NaN e round trip di valori estremi consentiti dal modello.

### R13 - P2: il manifesto congelato non copre tutti gli helper operativi importati

- **Stato:** da codice e controllo delle liste; verifica del manifesto attuale riuscita.
- **Codice:** [elenco coperto](../../scripts/congela_p.py#L37),
  [helper IFS](../../scripts/scarica_campi_quota_ifs.py#L38),
  [helper nuvole](../../scripts/aggiorna_nuvole_meteosat.py#L36).
- **Problema:** vengono inclusi tutti i moduli tracciati sotto `src/dwf` e un elenco manuale
  di script. Restano fuori helper numericamente rilevanti importati da questi script:
  [archivio IFS](../../scripts/archivio_operativo.py) e
  [download Meteosat](../../scripts/download_meteosat_cloud_masks_direct.py), fra gli altri.
  I primi sono usati da raccolte e campi in quota; il secondo prepara le nuvole operative.
- **Prova:** entrambi i percorsi sono assenti da `SCRIPT_DI_P` e non stanno sotto `src/dwf`.
  Il verificatore corrente dice **119 impronte invariate**, exit 0: cio' dimostra integrita'
  dell'insieme registrato, non chiusura transitiva di tutte le dipendenze del flusso.
- **Impatto:** una modifica a selezione/download/interpretazione in questi helper puo'
  cambiare gli ingressi senza produrre un allarme del congelamento.
- **Raccomandazione:** manifesto esplicito della chiusura delle dipendenze e test che lo
  confronti con gli import/chiamanti effettivi. Qualsiasi ampliamento del congelamento
  durante P va registrato e deciso, non eseguito implicitamente dalla revisione.

### R14 - P2: il bootstrap non rifiuta l'assenza di repliche indipendenti

- **Stato:** riprodotto.
- **Codice:** [pesi per emissione](../../scripts/verifica_p_stazioni.py#L357),
  [stampa dell'intervallo](../../scripts/verifica_p_stazioni.py#L395),
  [quantili senza controllo dei blocchi](../../scripts/verifica_neve_campi.py#L484).
- **Problema:** con un solo blocco tutte le estrazioni bootstrap sono la stessa osservazione
  aggregata. Il codice non distingue questo caso da un intervallo stimato su piu' blocchi.
- **Prova:** tre emissioni nello stesso blocco, errori medi 1/2/3: la stampa e'
  `2.000 [2.000, 2.000]`. E' l'assenza di variazione del ricampionamento, non certezza sul MAE.
- **Impatto:** prove corte possono sembrare certe e il confronto puo' stampare differenze
  sempre negative senza una base sufficiente per un giudizio di superiorita'. I test con
  mesi completi e molti blocchi non hanno questo specifico difetto.
- **Raccomandazione:** esporre numero di emissioni/blocchi ed evitare IC o decisioni con
  un solo blocco; definire un requisito minimo per i giudizi e riportare la sensibilita'
  alla dimensione del blocco. Testare esplicitamente 0, 1 e pochi blocchi.

### R15 - P2: l'interfaccia installabile non corrisponde al package distribuito

- **Stato:** verificato nell'ambiente installato e nel manifesto.
- **Codice:** [entry point e dipendenze](../../pyproject.toml#L45),
  [import runtime](../../scripts/train_model.py#L21).
- **Problemi:** `dwf` e' registrato come `dwf.cli:main`, ma il modulo `dwf.cli` non esiste.
  Inoltre `psutil` e' importato incondizionatamente dal training, mentre e' dichiarato solo
  nell'extra `dashboard`. L'ambiente attuale lo ha, ma il contratto di installazione base
  non lo garantisce; non e' corretto affidarsi ad extra o dipendenze transitive accidentali.
- **Prova:** `find_spec('dwf.cli')` restituisce None; i metadati installati dichiarano
  soltanto `psutil>=6.0; extra == 'dashboard'`.
- **Impatto:** comando pubblicato inutilizzabile e setup minimo non autosufficiente per
  gli entry point di training. I lanci diretti nell'ambiente corrente non sono bloccati.
- **Raccomandazione:** implementare o rimuovere consapevolmente l'entry point e allineare
  le dipendenze ai percorsi supportati. Testare wheel/installazione pulita e `dwf --help`.
  Manifesti e dipendenze non sono stati modificati da questa revisione.

### R16 - P3: una cache IFS restituisce un numero di scadenze diverso da quello richiesto

- **Stato:** riprodotto; default operativo attuale a 20 scadenze non affetto.
- **Codice:** [riuso della corsa IFS](../../scripts/verifica_p.py#L205).
- **Problema:** `campi_ifs` controlla soltanto latitudini/longitudini del NPZ prima di
  riusarlo. Il numero di scadenze richiesto non viene confrontato ne' applicato come taglio.
- **Prova:** cache sintetica di 20 scadenze, richiesta di 4: vengono restituite tutte e 20.
- **Impatto:** confronti con altri orizzonti possono fallire o disallinearsi; il cache hit
  non rispetta il contratto del parametro `scadenze`.
- **Raccomandazione:** validare forma, scadenze e versione dello schema, tagliare solo quando
  semanticamente valido o cambiare chiave. Testare cache piu' corta e piu' lunga della richiesta.

### R17 - P2: la coda non passa il fold alle valutazioni e condivide i flag fra confronti

- **Stato:** chiamanti verificati nell'AST PowerShell e default verificato nel programma chiamato.
- **Codice:** [valutazioni della coda](../../scripts/coda_prove.ps1#L150),
  [default dell'evaluator](../../scripts/valuta_per_quota.py#L633).
- **Problema:** il training e la media pesi ricevono `-Fold`, ma `Valuta` e
  `ValutaConIngressiIfs` non passano `--fold`. L'evaluator usa quindi 94 anche se la coda
  ha addestrato, per esempio, il fold 82. I flag `valuta_<nome>.ok` e
  `valuta_ifs_<nome>.ok` non distinguono fold, riferimento, pesi o versione delle metriche.
- **Prova:** estrazione delle due funzioni: entrambi i comandi invocati hanno
  `PASSES_FOLD=False`; il parser Python dichiara `default=94`.
- **Impatto:** con fold diversi dal default si valuta un altro checkpoint, se esiste,
  oppure la valutazione fallisce. Un successo vecchio puo' inoltre saltare un confronto
  nuovo. Non implica che le valutazioni esistenti sul fold 94 siano tutte sbagliate.
- **Correzione proposta:** inoltrare `--fold $Fold` a entrambi i comandi. Sostituire il flag
  temporale con un record di job completo: candidata/riferimento, fold, split, ingressi,
  impronte dei checkpoint e chiave delle metriche. Flag legacy non verificabili = da valutare.
- **Test/accettazione:** harness PowerShell con evaluator finto che registra argv, fold
  82 e 94, due riferimenti e due versioni dei pesi. Nessun caso deve riusare l'ok di un
  altro job. Non lanciare valutazioni di R come test della correzione.

### R18 - P2: attesa della XPU con dipendenza circolare fra due code

- **Stato:** riprodotto eseguendo solo funzioni estratte, con processi simulati.
- **Codice:** [ricerca dei bloccanti](../../scripts/coda_prove.ps1#L78).
- **Problema:** `MotiviXpu` tratta una qualunque coda con elenco diverso come occupante
  della risorsa, anche se sta solo aspettando. Se A e B usano entrambe `-AttendiXpu`,
  nessuna puo' partire o uscire mentre vede l'altra.
- **Prova:** senza alcun processo di training, A restituisce `coda b.txt` come bloccante
  e B restituisce `coda a.txt`. Non sono state lanciate code vere o attese temporizzate.
- **Impatto:** due orchestratori vivi, XPU inattiva e progresso nullo senza un errore
  esplicito. Caso gia' noto nell'operativita' storica, ancora presente nel codice.
- **Correzione proposta:** acquisizione atomica di un lock per lavoro pesante, con owner
  e rilascio in `finally`; le code soltanto in attesa non devono risultare occupanti.
  Se serve ordinamento, renderlo esplicito e non costruirlo dalla reciproca presenza.
  Gestire lock abbandonati tramite identita' del processo, non solo PID riciclabile.
- **Test/accettazione:** due e tre code simulate: al massimo un job ammesso, almeno uno
  progredisce se la risorsa e' libera, il successivo entra dopo rilascio o crash dell'owner.
  Includere la fase CPU di valutazione nel budget di memoria, non solo il device XPU.

### R19 - P2: la validazione della griglia di ingestione controlla la forma, non le coordinate

- **Stato:** riprodotto con dataset Xarray in memoria.
- **Codice:** [check_grid](../../src/dwf/data/ingest.py#L104),
  [scrittura sul reticolo configurato](../../src/dwf/data/ingest.py#L476).
- **Problema:** vengono controllati numero di righe/colonne e verso decrescente della
  latitudine. Non si verifica l'uguaglianza degli assi alle coordinate attese, ne' il
  verso della longitudine. Le letture diventano array privi delle coordinate originali
  e sono scritte sotto gli assi dello store di destinazione.
- **Prova:** config sintetica con lat `[47,46]`, lon `[12,13,14]`: passano sia un dataset
  traslato con lat `[48,47]`, lon `[13,14,15]`, sia uno con lon `[14,13,12]`.
- **Impatto:** un input con griglia sbagliata ma stessa forma puo' essere etichettato con
  coordinate errate, senza errore di forma. Non e' la prova di un disallineamento degli
  store storici correnti: i test su GRIB reali sono saltati per assenza dei file di fixture.
- **Correzione proposta:** confrontare entrambi gli assi completi col reticolo configurato,
  con tolleranza esplicita solo per arrotondamento, e controllare monotonia, unicita' e
  dimensioni dei campi. Un diverso dominio va rifiutato, non reinterpretato per posizione.
- **Test/accettazione:** stessa forma con dominio traslato, passo diverso, asse invertito,
  coordinate duplicate e piccoli arrotondamenti leciti. I dati errati devono essere
  rifiutati prima di scrivere qualunque regione dello store. Il modulo e' congelato in P.

### R20 - P2: costruzione delle config dalla dashboard senza validazione globale

- **Stato:** riprodotto senza eseguire un modello.
- **Codice:** [config_con_parametri](../../src/dwf/runs.py#L178),
  [invariante globale INCA](../../src/dwf/config.py#L996).
- **Problema:** la funzione rivalida training e modello separatamente, ma ricompone
  `Config` con `model_copy`, che non esegue i validator tra sezioni. La promessa di usare
  lo stesso schema della CLI non vale per i vincoli globali.
- **Prova:** base INCA valida + `crop_size=64`: `config_con_parametri` restituisce una config
  con INCA e crop 64. `Config.model_validate` sullo stesso dump la rifiuta perche' INCA
  richiede il dominio intero. Non e' stato lanciato un training con questi parametri.
- **Impatto:** un chiamante puo' ricevere una config impossibile e scoprirlo solo dopo
  preparazione dati/avvio, oppure applicare una combinazione non supportata. Il trigger
  richiede una base con vincoli tra sezioni; la dashboard legacy di default puo' non usarla.
- **Correzione proposta:** assemblare gli aggiornamenti in un dump della config completa
  e chiamare una sola volta `Config.model_validate`, conservando `project_root`. Validare
  prima della creazione della cartella o di `Popen`, senza allargare la lista dei parametri ammessi.
- **Test/accettazione:** INCA+crop, soglie solo terra senza statici e override normali; gli
  input illegali devono fallire prima di effetti sul filesystem/processi. Modulo congelato.

### R21 - P3: una corsa conclusa con early stopping risulta interrotta nella dashboard legacy

- **Stato:** riprodotto; percorso legacy, non la giornata P.
- **Codice:** [stato delle esecuzioni](../../src/dwf/runs.py#L80).
- **Problema:** a processo finito si confronta il numero delle righe di history con le
  epoche richieste, ignorando `latest/metadata.json.completed`. Una conclusione anticipata
  lecita resta sotto il limite. Se le epoche erano quelle di default, possono inoltre
  mancare nel dizionario dei soli parametri sovrascritti.
- **Prova:** due epoche, latest con `completed=true`, richiesta di 40: stato
  `interrotta a 2/40 epoche` invece di conclusa per early stopping.
- **Impatto:** allarme fuorviante e rischio di riavviare o reinterpretare una corsa gia'
  chiusa. E' un debito storico riconfermato, non una regressione della nuova sorgente INCA.
- **Correzione proposta:** usare lo stato di completamento validato del checkpoint e la
  config effettiva salvata, mantenendo distinti completata, early stop, arresto manuale,
  errore e snapshot incompleto. Non dedurre il successo dalla sola assenza del processo.
- **Test/accettazione:** early stopping, fine al limite, stop manuale, default non presenti
  negli override, metadati temporaneamente illeggibili e latest parziale. Modulo congelato.

## Prestazioni lasciate disponibili

### O01 - Priorita' alta: assorbire il mixer temporale nel patch embedding in inferenza

- **Percorso:** [mixer lineare](../../src/dwf/models/window_gist/rete.py#L117) e successiva
  convoluzione `patch_embed`. Fra le due non c'e' una non linearita'.
- La config congelata ha 687 canali, griglia 261 x 401: la sola convoluzione 1x1 densa del
  mixer richiede circa **49,397 GMAC per forward**. La maschera moltiplicata ai pesi non
  trasforma `conv2d` in un'operazione sparsa. L'attivazione intermedia a piena risoluzione
  occupa circa 274 MiB in float32.
- Per inferenza con pesi fissi, il mixer `A = I + W * maschera` puo' essere assorbito in
  `patch_embed` contraendo il suo asse d'ingresso con A. Il padding a zero resta dopo il
  mixer nel riferimento e prima della convoluzione fusa: linearita' e assenza di bias nel
  mixer consentono lo stesso risultato matematico. Il costo di fusione si paga una volta.
- **Prova reale del blocco, non del checkpoint:** classe `_TemporalMixer`, layout vero,
  687 ingressi/256 uscite, input sintetico `(1, 687, 41, 61)`, pesi casuali non nulli,
  float32, CPU a un thread, due warmup e sette misure alternate. Mediane **72,663 ms**
  contro **29,354 ms**, **2,475x sul blocco**; differenza assoluta massima **1,17e-5**,
  `allclose(rtol=1e-4, atol=1e-5)` passa.
- Non e' un guadagno end-to-end misurato e non e' bit-identico. Caricamento, fusione,
  resto della rete, I/O e XPU non sono inclusi. Prima di promuoverlo: confronto completo
  su CPU/XPU, tolleranze concordate, metriche/prodotti invariati entro tali tolleranze;
  non attivarlo nella P congelata.

### O02 - Priorita' alta: evitare le matrici dense esplicite dell'attenzione alle stazioni

- **Percorso:** [attenzione delle stazioni](../../src/dwf/models/window_gist/rete.py#L165) e
  [scambio con la griglia fine](../../src/dwf/models/window_gist/innesto.py#L69).
- La config corrente produce 6666 token grossi e usa 8 teste. Con 1470 stazioni, una sola
  matrice float32 `(1, 8, 6666, 1470)` e' **299 MiB**. Logit, bias di distanza, concatenazione
  della chiave nulla, softmax e grafo di backward fanno salire il picco ben oltre il solo
  tensore dei punteggi. Si calcolano anche stazioni assenti o molto lontane prima della maschera.
- **Candidati da misurare:** SDPA fusa con bias di distanza e chiave/valore nulli, oppure
  chunking delle query che mantiene tutte le chiavi e la normalizzazione esatta. Eliminare
  chiavi interamente indisponibili puo' ridurre il costo senza scartare osservazioni valide.
- Non e' stato misurato un guadagno XPU. Un semplice top-k geografico o un raggio duro
  cambiano invece la funzione del modello e richiedono una prova di accuratezza, non sono
  ottimizzazioni automaticamente equivalenti. Verificare anche la politica dei kernel col bias.

### O03 - Priorita' media: accumulare le metriche leggibili senza sincronizzare per batch

- **Percorso:** [metriche della validazione](../../src/dwf/train.py#L963).
- La loss rimanda gia' la lettura delle riduzioni a fine epoca, ma le metriche leggibili
  fanno ancora piu' conversioni `float(...)`, letture di conteggi e copie `.cpu().numpy()`
  per batch. Le quantita' della pioggia vengono denormalizzate sulla CPU. Su XPU questi
  attraversamenti sincronizzano ripetutamente il produttore delle metriche con il device;
  si ripetono anche nella validazione EMA e per la temperatura fine.
- Accumulare somme/conteggi sul device e trasferire alla fine della fase riduce le barriere.
  Mantenere formule, maschere, precisione delle somme e conteggi identici; misurare separatamente
  tempi di I/O, forward e metriche. Il tempo end-to-end risparmiabile non e' misurato qui.

### O04 - Priorita' media: scaricare DWD e INCA in funzione della copertura necessaria

- **Percorsi:** [DWD recente](../../scripts/aggiorna_stazioni_ingresso.py#L224) e
  [download INCA mensile](../../scripts/scarica_inca.py#L406).
- DWD richiede sempre anche il file a dieci minuti `recent` per ogni stazione, poi lo filtra
  localmente, anche se le ore necessarie sono gia' complete. INCA riscarica interi file mensili
  per aggiornare il mese in corso. Sono scelte robuste ma costose in banda e disco temporaneo.
- Prima ottimizzazione da verificare: misurare richieste/byte, chiedere il fallback DWD solo
  per ore ancora mancanti, e riusare file con una politica di freschezza esplicita. Per INCA
  valutare letture remote parziali solo dopo aver verificato il supporto del server/formato.
  Non ridurre la finestra o saltare il recupero a cavallo del mese per risparmiare traffico.

## Limiti scientifici e di struttura

Questi punti non sono tutti nuovi bug. Vanno tenuti separati dalle regressioni software e
dalle decisioni gia' prese dall'autore.

1. **Quantita' robuste non sono automaticamente valori attesi fisici.** La testa amount
   minimizza Huber sul `log1p` normalizzato dei casi bagnati, poi
   [l'inferenza](../../src/dwf/predict.py#L214) applica l'inversa e moltiplica per p(pioggia).
   L'inversa di una stima centrale nel log non e' in generale la media in mm. Anche il
   prodotto separato di quantita' e frazione non identifica la loro attesa congiunta.
   Questo puo' contribuire a code e accumuli sottostimati: non e' un fattore correttivo
   stimato qui. Prima di chiamare il prodotto "atteso", verificarlo su tutte le coppie
   e sugli estremi o modellare esplicitamente la distribuzione/attesa fisica dopo P.
2. **Frazione di neve diversa dalla probabilita' che nevichi.** La BCE della testa sf
   apprende una frazione continua `sf/tp`, non l'indicatore di un evento neve.
   `prob_neve = p(pioggia) * frazione` e' un peso/frazione attesa, non una probabilita'
   di evento identificata dal training. Le teste dedicate alle soglie SWE a 24 h sono
   invece supervisionate su indicatori: non confondere i due prodotti o calibrarli come
   se avessero lo stesso bersaglio.
3. **Coerenza fra soglie e fra temperatura/rugiada non imposta.** I logit delle soglie
   sono indipendenti e le uscite gaussiane a 1 km non vincolano td2m <= t2m. Il codice
   non garantisce p(SWE>=20) <= p(SWE>=10) <= p(SWE>=1). Non ho misurato quante violazioni
   esistano nelle previsioni reali. Aggiungere diagnostiche prima di proporre loss o
   parametrizzazioni monotone/congiunte: cambierebbero il modello e richiedono esperimenti.
4. **Riferimento INCA e indipendenza delle stazioni.** Migliorare contro INCA o stazioni
   assimilate da INCA non dimostra lo stesso guadagno su osservazioni indipendenti.
   La valutazione ARPAV separata e' quindi essenziale. La perdita della griglia grossa
   con la sorgente INCA e il bias caldo vicino a Vigo sono gia' documentati in
   [D38/A24](2026-12-02_innesto_inca_esito.md): non sono nuovi rilievi di questa revisione.
   Non cambiare l'accoppiamento del modello congelato per correggerli senza una nuova prova.
5. **Bootstrap e selezione ripetuta.** Finestre e scadenze sovrapposte, pochi eventi neve,
   molte varianti scelte sulla stessa validazione e molti gruppi/scadenze confrontati
   limitano il significato di un singolo IC al 95%. I blocchi per emissione da cinque
   giorni non dimostrano indipendenza degli istanti verificati. Servono analisi di
   sensibilita', conteggio dei giorni con evento e giudizi pre-registrati; non riaprire
   R o D40 scegliendo nuove impostazioni dopo averne visto il risultato.
6. **Percorso legacy di rifinitura.** [inizi_rifinitura](../../src/dwf/rifinitura.py#L99)
   esclude la validazione piu' il gap, ma prende finestre anche dopo la validazione e non
   applica `holdout_mask`. Il test del fold non va trattato come indipendente per quei
   modelli; un futuro uso con holdout deve applicarlo esplicitamente. E' un limite gia'
   noto del percorso F, non una dimostrazione di contaminazione del modello P attuale.
7. **Osservabilita' insufficiente delle sorgenti.** Gli avvisi distinguono bene alcuni
   slot mancanti ma i conteggi sintetici non bastano per perdita parziale di una rete,
   copertura spaziale INCA o cambio v1/v2. Conservare per emissione copertura per
   rete/variabile/slot, fonte INCA per slot e impronta del raccordo e degli artefatti usati.
   Non basta il percorso di un file che puo' essere riscritto.
8. **Documentazione e automazioni in TEMP.** L'onboarding storico mescola vecchie corse e
  comandi con lo stato corrente; alcuni lanci a lunga durata dipendono da script in TEMP.
  Durante la seconda passata l'autore ha aggiornato onboarding e stato: il punto non va
  letto come una critica alla versione nuova senza rileggerla. Il report non modifica
  quei documenti. Resta da collaudare la ripartenza da un ambiente pulito e rendere
  versionate le sole automazioni ancora necessarie.

## Idee per i limiti del modello

Sono esperimenti proposti, non correzioni gia' validate. Richiedono confronto separato,
dati di sviluppo e criteri fissati prima di vedere nuovi risultati; P non cambia.

| Limite/ipotesi | Esperimento minimo proposto | Controllo e criterio |
|---|---|---|
| Accoppiamento della sorgente INCA e peggioramento della griglia grossa gia' documentato | Misurare i gradienti delle due loss sui parametri condivisi; confrontare il flusso attuale con una versione senza retroazione fine -> grossa e con griglia grossa congelata | Stesse finestre, budget e inizializzazione dove applicabile; verificare se la griglia grossa resta identica alla baseline congelata e se la qualita' a 1 km si conserva. Non attribuire la causa ai gradienti senza misurarli |
| Bias caldo nelle valli | Verificare per quota/scadenza/regime se il bias e' nell'analisi INCA, nella correzione di quota o nel residuo appreso; solo dopo valutare un residuo locale dipendente dalla stagione | Stazioni indipendenti e mesi tenuti fuori; confrontare con il semplice bias costante. Nessuna correzione ottenuta guardando le stesse emissioni usate come prova |
| Quantita' in log diversa dall'attesa in mm | Confrontare la testa robusta attuale con una testa condizionale positiva dotata di media fisica esplicita, oppure una previsione diretta della quantita' attesa; usare una likelihood adatta dopo diagnosi delle code | Piu' di MAE: bias di accumulo, estremi, Brier e score probabilistici se disponibili, distinti per neve/pioggia e quota. Non applicare un fattore globale dedotto dal test |
| Frazione di neve presentata come probabilita' | Mantenere la frazione per il bilancio SWE e aggiungere, in una variante, un indicatore neve esplicito solo se serve un prodotto di evento; in alternativa correggere nomenclatura e documentazione | Chiarire evento, soglia e denominatore. Verificare calibrazione su osservazioni coerenti, senza confondere le teste SWE a 24 h con la frazione a 6 h |
| Probabilita' di soglie non monotone | In una variante, probabilita' annidate o modello ordinale invece di logit indipendenti; usare come baseline diagnostica una proiezione monotona dichiarata | Misurare prima il tasso delle violazioni e il loro impatto; dopo, zero violazioni e score per soglia non peggiorati. La proiezione cambia il prodotto e non va applicata in silenzio a P |
| Rug 2 m maggiore della temperatura a 1 km | Parametrizzare un deficit di saturazione non negativo, per esempio `td2m = t2m - softplus(delta)`, oppure studiare una variabile di umidita' fisicamente consistente | Controllare compatibilita' delle definizioni temporali di INCA e stazioni; MAE e calibrazione di entrambe le temperature, non soltanto il numero di violazioni |
| Stazioni intermittenti e distribuzioni diverse fra train e tempo reale | Ablazione per rete e spegnimenti realistici per durata, periodo e quota; logging della copertura per emissione | Skill condizionato alla disponibilita', settimane e reti indipendenti dove possibile; non inferire utilita' dai soli pesi dell'attenzione |
| Validazione riutilizzata per molte scelte | Registrare ipotesi e metrica primaria di ogni prova, fissare budget e confronti; usare nuovo sviluppo temporale o verifica prospettica per le scelte future | Non riaprire R per scegliere architettura e non rietichettare dati gia' usati come test indipendente. Dare evidenza descrittiva quando non esiste piu' un test intatto |

Anche i profili devono essere esperimenti: misurare separatamente caricamento, feature,
forward, loss, backward, optimizer, validazione e salvataggio, con warmup e picco di
memoria di sistema oltre alla memoria privata. Questo evita di attribuire al backbone
un rallentamento dovuto a store, thread numerici, swap o metriche.

Per O01-O04 il criterio di promozione deve comprendere tempo e memoria end-to-end,
equivalenza delle uscite entro tolleranza concordata, stessi dati e assenza di regressioni
nelle metriche primarie. Per attenzione chunked/SDPA confrontare anche i gradienti e
la chiave nulla, inclusi casi con tutte le stazioni assenti. Una soluzione piu' veloce
nel microbenchmark ma piu' lenta sulla pipeline completa non va promossa.

## Ordine consigliato degli interventi

1. **Integrita' e giudizi:** completamento transazionale dei prodotti, maschera neve comune,
   resume dell'estensione e generazioni dei checkpoint. Prima test con errori/interruzioni,
   poi eventuale correzione; distinguere modifiche consentite alla verifica da quelle che
   richiedono una decisione sul congelamento.
2. **Ingressi e riproducibilita':** coda mensile INCA, isolamento dei guasti delle stazioni,
   cache delle dipendenze, copertura e RNG. Non riscrivere previsioni gia' emesse o dati
   storici senza traccia e senza autorizzazione.
3. **D40 e prodotti fuori P:** limiti temporali esatti, test dei casi senza campioni,
   intervalli con numerosita' insufficiente, serializzazione a 1 km. Mantenere intatta
   la separazione fra selezione sullo sviluppo e prova pre-registrata.
4. **Prestazioni dopo P o su una variante esplicitamente autorizzata:** misurare il folding
   del mixer, poi attenzione alle stazioni e metriche sul device. Non usare il microbenchmark
   come stima del risparmio di un'intera epoca o previsione.
5. **Distribuzione:** entry point, dipendenze minime e test di installazione pulita.

## Piani pratici di correzione

Le seguenti sono proposte da implementare in task separati, non modifiche applicate.
Un cambio alla verifica va documentato prima di nuovi giudizi; un cambio ai file coperti
dal congelamento richiede una decisione esplicita dell'autore oppure deve attendere la
fine di P. Non basta che il cambiamento sembri numericamente neutro.

### R01 - Protocollo unico di completamento dei prodotti

- **Modifica minima:** introdurre un controllo condiviso che distingua assente, parziale,
  completo e non valido. La completezza richiede CSV, JSON e tutti i NPZ previsti dalla
  config, con emissione, modello, scadenze e forma coerenti. Scrivere in una directory
  temporanea della stessa unita' e pubblicare per ultimo un piccolo manifesto dei file
  e delle loro impronte; il planner deve fidarsi del manifesto, non del nome del CSV.
- **Recupero:** spostare i parziali in quarantena senza sovrascriverli. Per prodotti vecchi
  privi del nuovo manifesto, validare il set intero prima di considerarli completi; non
  ricalcolare automaticamente risultati gia' emessi e validi.
- **Test/accettazione:** interrompere il writer prima e dopo ciascun file, simulare disco
  pieno e rename bloccato; il planner non deve saltare un prodotto parziale e il successivo
  tentativo deve preservare il precedente prodotto completo. Nessun download nei test.
- **Vincolo:** produttore e planner sono congelati; modifica solo previa decisione su P.

### R02 - Separare mesi di refit e intervalli effettivamente valutati

- **Modifica minima:** mantenere il primo giorno del mese come cutoff del refit, ma passare
  a parte `max(inizio_mese, da)` e `min(fine_mese, a)` per la selezione delle emissioni.
  Non usare l'inizio ritagliato come cutoff di training: introdurrebbe un altro protocollo.
- **Test/accettazione:** intervalli 15-20 del mese, febbraio bisestile, confini sviluppo/prova
  nello stesso mese e intervallo senza dati; nessuna emissione fuori dai limiti e nessuna
  sovrapposizione di selezione. I default su mesi interi devono produrre gli stessi indici.
- **Vincolo:** D40 e' fuori da P, ma non cambiare la prova pre-registrata in funzione del
  suo risultato. Correzione del filtro e nuova versione del rapporto vanno rese esplicite.

### R03 - Maschera neve unica prima delle somme

- **Modifica minima:** calcolare la disponibilita' comune e una sola maschera dei giorni
  nevosi prima del ciclo sui modelli. Una scelta coerente col criterio corrente e'
  l'unione: osservato >= 1 mm O almeno un metodo >= 1 mm. Passarla a tutte le somme,
  includendo bias, conteggi, MAE e bootstrap; non limitarsi a cambiare il denominatore.
- **Test/accettazione:** il caso A/B di R03 deve dare 1 contro 1,5 su due casi per entrambi;
  scambiando l'ordine dei modelli il risultato non deve cambiare. Verificare anche NaN,
  nessun giorno nevoso e aggiunta di un modello identico.
- **Vincolo:** la verifica puo' essere versionata separatamente senza ricalcolare le
  previsioni, ma il criterio deve essere dichiarato e i rapporti precedenti non riscritti.

### R04 - Identita' della corsa distinta dalla provenienza del best

- **Modifica minima:** per resume validare prima l'identita' del latest della destinazione.
  Consentire un best ereditato solo se un record di estensione lo collega esplicitamente
  alla sorgente, al suo checkpoint e all'impronta della destinazione. Non rimuovere la
  guardia globale e non attribuire artificialmente alla destinazione i pesi della sorgente.
- **Test/accettazione:** piccola rete CPU, estensione senza miglioramenti, salvataggio,
  interruzione e resume; ultima epoca prosegue senza rileggere una sorgente modificata.
  Una config incompatibile o una sorgente estranea devono continuare a essere rifiutate.
- **Vincolo:** training e lettura dei checkpoint sono coperti dal congelamento.

### R05 - Randomness deterministica rispetto al campione, non alla vita del worker

- **Modifica proposta:** derivare gli RNG degli aumenti da seme della corsa, epoca, finestra,
  ritaglio e numero dell'estrazione. Il numero dell'estrazione evita di congelare l'aumento
  se la stessa finestra ricorre nella stessa epoca. Trasportare questi indici col sampler
  evita di dipendere da prefetched batch o dalla distribuzione del lavoro fra worker.
  In alternativa salvare lo stato completo dei generatori per worker, piu' difficile
  da rendere coerente con il prefetch. Salvare anche gli RNG del device quando usati.
- **Test/accettazione:** corsa continua e interrotta devono avere stessi batch, maschere,
  loss, stato ottimizzatore e pesi, con aumenti accesi. Partire da CPU e poi verificare
  XPU separando non determinismo dei kernel da generatori non ripristinati.
- **Vincolo:** non promettere equivalenza sulla sola base del seme; modifica congelata.

### R06 - Cache versionate sulle dipendenze che cambiano i numeri

- **Modifica minima:** aggiungere alla chiave hash delle statistiche e del raccordo,
  versione del calcolo delle metriche e revisioni dei dati usati. Per store grandi usare
  manifesti aggiornati dagli scrittori con revisioni/digest delle porzioni modificate,
  non un hash completo di centinaia di GB a ogni valutazione e non il solo mtime della directory.
- **Migrazione:** una cache senza la nuova versione va ricalcolata. Fino a quel momento,
  richiedere ricalcolo esplicito dopo modifiche ai dati, senza cancellare in blocco gli archivi.
- **Test/accettazione:** cambiare una dipendenza alla volta deve invalidare la cache;
  aggiungere dati solo oltre le finestre effettivamente valutate puo' restare un cache hit
  se il contratto delle revisioni per intervallo lo dimostra.

### R07 - Coda INCA persistente e collegata al manifest del mese

- **Modifica minima:** conservare per parametro le ultime cinque ore grezze, istanti e
  versione/griglia, pubblicandole prima di marcare il mese completo. Alla ripresa, usare
  la coda del mese precedente anche se quel mese e' gia' nel manifest. Una somma a sei
  ore dello store non permette di ricostruire quelle cinque ore: non interpolarle.
- **Migrazione:** se manca la coda, recuperare le ore grezze necessarie o dichiarare il
  primo aggregato incompleto; non sostituire un valore precedente valido con NaN senza avviso.
- **Test/accettazione:** due mesi in un unico run e con stop/ripresa devono dare array
  identici, inclusi slot 00, anno nuovo e febbraio. Testare il crash fra coda e manifest.
- **Vincolo:** il downloader INCA non modifica la P finale, ma i dati storici gia' usati
  in valutazione non vanno corretti senza revisione del dato e invalidazione delle cache.

### R08 - Isolare gli errori della singola stazione

- **Modifica minima:** ogni task restituisce codice, dati oppure errore; gestire gli esiti
  singolarmente, con retry limitato solo per errori transitori. Non intercettare tutto
  come successo: errori di schema vanno distinti da timeout e indisponibilita' del servizio.
  Conservare i vecchi valori validi, ma non presentarli come osservazioni fresche.
- **Test/accettazione:** due successi e un timeout lasciano due stazioni disponibili e un
  errore registrato; tutti i task falliti devono produrre uno stato degradato, non completo.
  In provenienza registrare copertura per rete, variabile e slot e stazioni fallite.
- **Vincolo:** updater degli ingressi di P congelato; l'amendment va deciso, non implicito.

### R09 - Calendario atteso indipendente dai file presenti

- **Modifica minima:** enumerare tutte le emissioni dovute nell'intervallo e poi cercarne
  gli artefatti. Non contare come perse le date future del default fino al 30/04: distinguere
  previste, non ancora dovute, mancanti, parziali e complete, in base all'istante del controllo.
- **Test/accettazione:** con solo il 02/12 presente, il 01 e 03/12 sono segnalati se gia'
  dovuti; i giorni futuri non abbassano la disponibilita'. Distinguere assenza di un solo
  modello, IFS mancante, ERA5 in ritardo e produzione parziale di R01.
- **Vincolo:** modifica del rapporto di copertura, non delle previsioni salvate.

### R10 - Unica conversione da log-varianza a sigma

- **Modifica minima:** riusare la trasformazione della NLL nella decodifica grossa e fine,
  lasciando invariata la media. Evitare implementazioni NumPy/torch non equivalenti ai bordi.
- **Test/accettazione:** log-varianze -15, -10, -7, 0, 7, 10 e 15 devono produrre la stessa
  sigma normalizzata in training, valutazione e inferenza; verificare poi unita' fisiche
  e coperture per scadenza. La vicinanza su valori centrali non copre il difetto ai bordi.
- **Vincolo:** cambia un'incertezza pubblicata da P, anche se la media resta uguale.

### R11 - Generazioni immutabili del checkpoint

- **Modifica minima:** salvare pesi, metadati e stato in una generazione nuova; includere
  ID e checksum comuni, verificarli, quindi sostituire atomicamente il puntatore latest.
  Conservare almeno l'ultima generazione completa, con cleanup OneDrive-safe solo dopo
  la pubblicazione. Non sovrascrivere pezzi della generazione ancora puntata.
- **Test/accettazione:** fault injection fra ogni scrittura/rename, JSON troncato, checksum
  errato e file bloccato. Il loader deve caricare interamente la nuova o la vecchia
  generazione, mai un insieme misto; nessun processo reale va ucciso per fare questi test.
- **Vincolo:** progettare un reader compatibile coi checkpoint vecchi; modifica congelata.

### R12 - Schema a 1 km con range espliciti

- **Modifica minima:** validare gli intervalli prima del cast e versionare lo schema NPZ.
  Una soluzione semplice e' tenere sigma in float32 e le medie in centesimi int16 solo
  se rappresentabili. Una scala diversa per sigma e' possibile solo con un range provato;
  nessuna scala fissa copre qualunque statistica di normalizzazione ammessa.
- **Test/accettazione:** round trip di valori estremi e di bordo, NaN, sentinella, sigma
  negativa e caso 400. Nessuna sigma positiva deve diventare negativa o uguale al codice
  mancante senza uno stato di overflow dichiarato.
- **Vincolo:** aumentare precisione costa spazio; stimarlo prima. Il produttore e' congelato.

### R13 - Chiusura delle dipendenze nel congelamento

- **Modifica minima:** aggiungere i due helper mancanti confermati ed enumerare gli altri
  import locali transitivi degli script di P. Includere anche i processi Python lanciati
  da PowerShell; gli import dinamici richiedono un elenco esplicito, non solo un parser AST.
- **Test/accettazione:** una copia del manifesto deve rilevare il cambio di ciascun helper
  e segnalare un nuovo import locale non registrato. Il test non deve riscrivere il
  manifesto reale; un file di documentazione non deve modificare le impronte numeriche.
- **Vincolo:** un nuovo manifesto durante P e' una decisione di governance, non un workaround
  per far tornare verde il controllo. Conservare cronologia e motivazione dell'amendment.

### R14 - Separare stime descrittive e inferenza statistica

- **Modifica minima:** contare e stampare i blocchi effettivi. Con meno di due blocchi
  restituire IC non stimabile e impedire un verdetto di superiorita', mantenendo la media
  descrittiva. Definire nel protocollo anche quando pochi blocchi sono insufficienti.
- **Test/accettazione:** zero, uno e piu' blocchi; osservazioni tutte uguali con molti
  blocchi non vanno confuse con il caso senza unita' indipendenti. Nessuna divisione per
  zero o intervallo puntiforme dovuto soltanto a un unico blocco deve guidare il giudizio.
- **Vincolo:** non scegliere lunghezza del blocco o requisito minimo guardando R/D40.

### R15 - Contratto d'installazione verificabile

- **Modifica minima:** decidere se il comando `dwf` e' un'interfaccia supportata: implementare
  un CLI minimo che inoltra solo comandi esistenti, oppure togliere l'entry point e correggere
  la documentazione. Rendere esplicita la dipendenza runtime da `psutil` per gli entry point
  supportati, senza dipendere dall'installazione facoltativa della dashboard.
- **Test/accettazione:** wheel in ambiente pulito senza extra, import degli entry point,
  comando help e script di training con `--help`; niente download di dati o training.
- **Vincolo:** cambi a manifesto/lockfile e dipendenze richiedono approvazione; non eseguiti qui.

### R16 - Cache IFS legata anche all'asse delle scadenze

- **Modifica minima:** registrare versione dello schema e `lead_hours`, verificando tutti i
  campi. Una cache piu' lunga puo' essere tagliata solo se contiene gli stessi primi step
  consecutivi e la stessa origine degli accumuli; una piu' corta deve essere ricostruita.
- **Test/accettazione:** richieste 4/20/28 step, campo corto, passo mancante e griglia diversa;
  l'uscita deve avere sempre il numero di scadenze chiesto e accumuli derivati dagli step giusti.
- **Vincolo:** non riusare cache incompatibili per risparmiare un download; il confronto
  deve fermarsi esplicitamente se non e' possibile ricostruire i dati richiesti.

## Verifiche eseguite

- R01 e R02: controlli con l'interprete CPU del progetto, priorita' BelowNormal e
  `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`, senza servizi esterni.
- Prima batteria: `test_correzione_locale.py`, `test_innesto.py`,
  `test_previsione_operativa.py`, `test_controlla_archivi.py`, `test_training_checkpoint.py`:
  **36 passati in 34,93 s**, `-p no:cacheprovider`.
- Casi sintetici aggiuntivi per R03-R10: esiti descritti nei singoli rilievi; nessun
  checkpoint o archivio di produzione e' stato riscritto.
- Seconda batteria: `test_aggiorna_stazioni_ingresso.py`, `test_scarica_inca.py`,
  `test_inca.py`, `test_verifica_p.py`, `test_verifica_p_stazioni.py`,
  `test_window_gist_correzioni.py`, `test_window_gist_cache.py`, `test_predict.py`,
  `test_optim.py`, `test_losses.py`, `test_training_metrics.py`:
  **142 passati in 48,19 s**, tre warning.
- Terza batteria: `test_dataset.py`, `test_features.py`, `test_ingressi_ifs.py`,
  `test_stazioni_ingresso.py`, `test_provenienza.py`, `test_norm_stats_cache.py`,
  `test_config.py`, `test_neve24.py`, `test_valutazione_quota.py`:
  **275 passati in 78,76 s**, 18 warning Zarr sui metadati consolidati del formato 3.
- **Prima passata: 453 test passati in 25 file**, nessun test fallito in queste tre batterie.
  La seconda passata aggiunge la suite completa descritta sotto. Gli altri due warning della seconda batteria
  riguardano conversione tensor-scalare e ordine dello scheduler dentro test sintetici.
- Controlli R11-R16: checkpoint in TEMP, codifica int16, calendario/cache e bootstrap;
  import e metadati per packaging; ispezione degli import per il congelamento.
- `scripts/congela_p.py` senza `--scrivi`: **119 impronte invariate**, exit 0.
- Ruff su `src` e `scripts`, regole critiche `F821,F822,F823`: **nessun errore**.
  Un primo tentativo con `F831` e' stato rifiutato dalla versione installata e non ha
  analizzato i file; il controllo compatibile e' stato rieseguito con esito positivo.
- Parser Windows PowerShell 5.1 sui **13 script tracciati**: **zero errori di sintassi**;
  le automazioni non sono state eseguite per provarle.
- Diagnostica editor circoscritta a sorgente INCA, modello e nuovi script di valutazione:
  nessun errore restituito. Non e' un controllo di tipi completo del progetto.
- Microbenchmark O01 eseguito sulla sola CPU, descritto con forma e tolleranze nella sua sezione.
- Nessun addestramento, previsione, download o riapertura di R/D40 avviati dalla revisione.

### Seconda passata: suite completa e controlli aggiuntivi

- Comando: `.venv-local/Scripts/python.exe -m pytest tests -p no:cacheprovider --no-header`
  con `--basetemp` dedicato e `--junitxml` in TEMP. Priorita' BelowNormal e
  `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`; nessun training attivo all'avvio.
- **1789 test raccolti nei 111 moduli: 1786 passati, 1 fallito, 2 saltati**, 23 warning,
  **365,38 s**. Exit 1. Non e' una suite completamente verde al primo tentativo.
- Fallimento: `tests/test_ingressi_ifs.py::test_i_primi_slot_diventano_ifs_e_il_resto_resta_era5`,
  durante la creazione della fixture Zarr: `PermissionError [WinError 5]` nel rename
  `.partial` -> `zarr.json` nella cartella TEMP della revisione, prima delle asserzioni.
  **Retry mirato in directory nuova: 1 passato in 6,73 s**, exit 0. Evidenza compatibile
  con una interferenza filesystem intermittente; il processo che teneva il lock non e'
  stato identificato, quindi non e' provato se fosse antivirus, indicizzatore o altro.
  Proposta per il test: fixture Xarray/MemoryStore quando si verifica solo la logica del
  lettore; mantenere test separati su disco per persistenza e rinomine, con fault injection
  controllata. Non aggiungere retry indiscriminati alle asserzioni e non eliminare la
  copertura del filesystem reale soltanto per ottenere un risultato verde.
- I due skip sono test di ingestione su GRIB reali: `test_i_grib_reali_hanno_la_struttura_attesa`
  e `test_le_istantanee_reali_coprono_tutti_gli_slot`, entrambi per assenza di GRIB scaricati.
- Evidenza strutturata: `%TEMP%/dwf_bench/review_20261203_142938_83808/pytest.xml`.
  Gli esiti delle tre batterie della prima passata non si sommano ai 1789 come test distinti.
- Nuove riproduzioni: R18 con funzioni PowerShell estratte dall'AST e processi simulati;
  R17 su argomenti effettivi dei chiamanti/default; R19 con Xarray in memoria; R20 con
  validazione completa di una config costruita dall'API; R21 con history/latest sintetici.
- Ricontrollo della ricerca loss: modulo caricato dal percorso atteso, corrispondenza
  `samefile` verificata; quattro termini senza `water_budget`, due worker e opzione retry
  accettata. Un diff transitorio osservato durante il lavoro non e' stato promosso a bug
  attivo e nessun file altrui e' stato ripristinato dalla revisione.
- Nessuna correzione applicativa per far passare i test e nessuna nuova dipendenza installata.
  I piani di correzione sono indicazioni progettuali, non patch collaudate.
- Controlli finali ripetuti: **119 impronte di P invariate**, Ruff critico senza errori,
  nessun riferimento locale inesistente o identificativo di rilievo duplicato nel report.

## Limiti

- Inventario Git: 82 file sotto `src/dwf`, 137 sotto `scripts`, 111 sotto `tests`.
  La revisione e' ampia ma guidata dai rischi: lettura dei percorsi centrali e delle
  modifiche recenti, controlli statici globali e suite offline completa nella seconda
  passata. Non e' una lettura
  riga per riga di ogni utility storica, notebook o file generato.
- Le letture di alcuni buffer dell'editor non coincidevano con la versione su disco:
  le prove eseguibili, il controllo del congelamento e Git sono usati come evidenza
  del codice effettivo. Le modifiche preesistenti restano proprieta' dell'autore.
- Non sono stati eseguiti training, profili XPU, previsioni complete, chiamate ai servizi,
  download o replay reali con interruzione del processo di produzione.
- Non ho ricalcolato risultati di R/D40, misurato nuovi skill score o certificato
  gli store completi. I numeri dei casi sintetici non sono metriche del modello congelato.
- Nessuna scansione di vulnerabilita' delle dipendenze via rete, verifica delle licenze
  di ogni sorgente o prova di build Docker/installazione pulita. Il controllo statico
  non ha trovato usi eseguibili dei pattern cercati per pickle non sicuro, `shell=True`,
  `verify=False` ed estrazione indiscriminata di zip; non e' un penetration test.
- Unico deliverable modificato da questa revisione: questo report. Nessuna correzione
  applicata a codice, config, manifesti congelati, dati o processi attivi.