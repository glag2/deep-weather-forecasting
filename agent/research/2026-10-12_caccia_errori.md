# Caccia agli errori — 12/10/2026

Verifica read-only sul branch `campagna-h-xpu`. Interprete: `.\.venv-local\Scripts\python.exe`. Nessun file di codice, dato o configurazione e' stato modificato. I controlli sono stati eseguiti mentre addestramento XPU e download/raccolte erano attivi; nessun processo e' stato toccato.

## Risultati

| # | Gravita' | Tipo | Stato | Dove | Descrizione |
|---|---|---|---|---|---|
| 1 | alta | logica | confermato | `src/dwf/valutazione_quota.py:144-172`; `scripts/valuta_per_quota.py:185,292-300` | Il bootstrap assegna ogni finestra al blocco della prima scadenza, ma le nove uscite si estendono oltre il confine: finestre di blocchi diversi condividono timestamp verificati, quindi i blocchi ricampionati non sono indipendenti. |
| 2 | alta | logica | confermato | `scripts/valuta_per_quota.py:187-197,238`; `src/dwf/train.py:129-172,881-882` | La cache della valutazione per quota non identifica il checkpoint: una ripetizione di training con la stessa configurazione puo' sovrascrivere i pesi e poi riusare silenziosamente somme e metriche del checkpoint precedente. |
| 3 | media | logica | confermato | `scripts/valuta_per_quota.py:267-285`; `src/dwf/neve24.py:55-79` | La tabella neve stampa eventi cella-giorno, non giorni indipendenti con evento; non applica quindi il gate contrattuale di 15 giorni indipendenti e non fornisce intervalli bootstrap per le metriche neve. |
| 4 | media | codice | confermato, risolto | `tests/test_window_gist_rete.py:266-290`; commit `3849f9a` | Il test dell'impronta legacy ometteva il nuovo default vuoto `exclude_input_variables`; corretto aggiornando la rappresentazione legacy, test ora verde. |
| 5 | bassa | dati | sospetto | `src/dwf/osservazioni.py:115-130`; `datasets/stazioni/geosphere/klima-v2-1h/130.csv` | Il lettore GeoSphere scarta `tl_flag` e `rr_flag`; nel campione della stazione 130 i due flag sono valorizzati a 10 rispettivamente in 179.688/217.152 e 180.360/217.152 righe. Il significato dei codici non e' documentato localmente: non e' provato che quei record siano invalidi, ma il controllo di qualita' non e' riproducibile dal lettore. |
| 6 | media | codice | confermato | `scripts/previsione_operativa.py:100-106,135-145`; `src/dwf/predict.py:40-50,169-204`; `agent/todo.md:418` | Il todo marca come emessa la previsione operativa con nuvolosita' e vento, ma il `Forecast` e i CSV/JSON operativi non espongono ne' `tcc` ne' velocita' del vento. |
| 7 | media | codice | confermato, risolto | `scripts/verifica_campagna.py:61`; commit `f4b4498` | Il preflight ometteva `input_layout` per WindowGist con mixer temporale; ora lo passa e `h_6h_base` risulta lanciabile. |
| 8 | media | logica | confermato | `src/dwf/train.py:312-333,376-401`; `src/dwf/data/dataset.py:455-479` | La fingerprint della cache norm non include contenuti o mtime dei chunk; riscritture in-place a dimensione invariata possono riutilizzare statistiche obsolete. |
| 9 | media | logica | confermato | `src/dwf/evaluate.py:513-535,614-615`; `scripts/evaluate_model.py:175-180`; contratto §4 | Il Brier Skill Score salvato usa come riferimento la frequenza osservata nello stesso split valutato, non la climatologia locale del periodo di addestramento richiesta dal contratto. |
| 10 | alta | codice | confermato | `src/dwf/persistence.py:65-76,96-131`; `src/dwf/train.py:1119` | Il checkpoint best sovrascrive i pesi prima dei metadati senza scrittura atomica: un'interruzione puo' lasciare pesi nuovi accoppiati a metadati vecchi. |
| 11 | media | codice | confermato | `src/dwf/runs.py:246-283` | L'avvio rifiuta solo cartelle che contengono già `run.json` e registra il processo dopo `Popen`; una cartella orfana o un'interruzione del launcher può consentire un secondo training con lo stesso nome/destinazione senza tracciamento affidabile. |
| 12 | bassa | codice | confermato | `src/dwf/runs.py:77-95`; `src/dwf/train.py:1201-1207` | Lo stato dashboard classifica come interrotta una corsa terminata regolarmente per early stopping quando non raggiunge il massimo di epoche richiesto. |
| 13 | alta | codice | confermato | `src/dwf/runs.py:367-393` | Su Windows `ferma()` ignora il return code di `taskkill` e registra la run come terminata anche se il processo non è stato fermato. |
| 14 | alta | codice | confermato | `src/dwf/data/copertura_neve.py:108-135` | `ClienteCdse` verifica l'host solo dopo un redirect: un URL iniziale non CDSE riceve il bearer token globale della sessione. |

## Schede

### 1. Bootstrap: finestre che attraversano i blocchi

**Prova.** Il comando seguente riproduce il calendario della validazione del fold 94: le finestre iniziano ogni 6 ore; il blocco viene determinato dal primo istante previsto, mentre ciascuna finestra contiene nove scadenze successive.

```powershell
cd "<cartella del repo>"
.\.venv-local\Scripts\python.exe -c "from datetime import datetime,timedelta; first=datetime(2026,2,1,12); starts=[first+timedelta(hours=6*i) for i in range(211)]; block=lambda t:(t-first).days//5; crossed=sum(any(block(t+timedelta(hours=6*k))!=block(t) for k in range(9)) for t in starts); owners={}; [(owners.setdefault(t+timedelta(hours=6*k),set()).add(block(t))) for t in starts for k in range(9)]; shared={t:b for t,b in owners.items() if len(b)>1}; print('windows crossing blocks',crossed,'/',len(starts)); print('valid timestamps assigned to multiple blocks',len(shared),'example',[(str(t),sorted(b)) for t,b in list(shared.items())[:3]])"
```

Output: `windows crossing blocks 80 / 211`; `valid timestamps assigned to multiple blocks 80`, con esempi `2026-02-06 12:00 [0, 1]`, `2026-02-06 18:00 [0, 1]`, `2026-02-07 00:00 [0, 1]`. `blocchi_di_giorni` raggruppa gli istanti iniziali; `bootstrap_a_blocchi` somma poi tutte le scadenze di quelle finestre nel medesimo blocco. Il bootstrap della tabella per quota è dunque a blocchi di inizializzazione, non a blocchi di periodi di verifica disgiunti.

**Effetto sui risultati in `todo.md`.** Le metriche puntuali non sono toccate. Gli intervalli al 95% usati per confronti e decisioni possono sottostimare l'incertezza; non considerarli prova di indipendenza temporale né criterio conclusivo finché i blocchi non sono corretti.

**Correzione proposta, non applicata.** Ricampionare blocchi temporali sulle date/ore di validita' per ciascuna scadenza, mantenendo appaiati i modelli; in alternativa assegnare ogni caso di verifica una sola volta a blocchi disgiunti e aggregare prima il bootstrap.

### 2. Cache di valutazione non legata al checkpoint

**Prova.** La cache `valutazione_quota_val.npz` esistente contiene solo `starts`, `gruppi`, `somme`, `neve24`; il controllo di riuso confronta gli inizi e i gruppi e verifica la presenza di `neve24`, ma non l'identita' dei pesi. L'output dell'ispezione read-only e' `cache keys ['starts', 'gruppi', 'somme', 'neve24']`. Nei metadati del checkpoint la fingerprint di configurazione e' presente. Tuttavia `check_destination_free` consente esplicitamente una ripetizione della stessa configurazione e `train_fold` scrive nella stessa cartella (`destinazione.mkdir(..., exist_ok=True)`), senza invalidare il file di valutazione.

Comando di controllo del codice:

```powershell
Select-String -Path scripts\valuta_per_quota.py,src\dwf\train.py -Pattern 'archivio =|salvato\["starts"\]|salvato\["gruppi"\]|neve24.*salvato.files|stessa configurazione, la corsa e|check_destination_free\(destinazione'
```

Non ho evidenza che la cache baseline attuale sia stata prodotta da pesi diversi da quelli nel checkpoint: i timestamp osservati sono checkpoint `11/10/2026 12:47`, cache `11/10/2026 18:17`. Il difetto confermato e' l'assenza di invalidazione quando la destinazione viene riaddestrata; l'impatto su risultati gia' pubblicati resta non dimostrato.

**Effetto sui risultati in `todo.md`.** Una valutazione lanciata dopo una ripetizione di training puo' stampare metriche del checkpoint precedente attribuendole al modello appena salvato. Non si conclude che cio' sia accaduto alla baseline pubblicata.

**Correzione proposta, non applicata.** Salvare nella cache fingerprint del checkpoint/pesi, fingerprint della configurazione e split effettivamente valutato; rifiutare il riuso se uno differisce.

### 3. Metriche neve: gate di giorni indipendenti assente

**Prova.** `scripts/valuta_per_quota.py` costruisce `eventi` da `hits + misses` delle tabelle aggregate cella-giorno (`stampa_neve`); la tabella riceve soltanto conteggi per gruppo. `Contingenza.giorni_con_evento` esiste, ma questa pipeline usa `conteggi_per_gruppo`, che non conserva le date. Comando di controllo:

```powershell
Select-String -Path scripts\valuta_per_quota.py,src\dwf\neve24.py -Pattern 'eventi|conteggi_per_gruppo|giorni_con_evento|bootstrap'
```

La riga baseline del todo per 20 mm sulle Dolomiti riporta 432 celle-giorno, non 432 giorni indipendenti. Il contratto §4 richiede almeno 15 giorni indipendenti con evento nel dominio prima di giudicare una soglia; il report `2026-10-11_neve_soglie.md` non dichiara quei conteggi distinti. Inoltre il bootstrap in `stampa_confronto` riceve solo `somme`, non gli array `neve`.

**Effetto sui risultati in `todo.md`.** POD/FAR/bias/SEDI aggregati restano descrittivi e i conteggi pubblicati sono etichettati come celle-giorno; non attestano il requisito dei 15 giorni e non sostengono da soli un giudizio contrattuale della soglia. Gli intervalli d'incertezza delle metriche neve non sono disponibili.

**Correzione proposta, non applicata.** Conservare gli istanti di validita' e calcolare, per soglia e dominio, il numero di date distinte con almeno un evento osservato; mostrare il gate esplicitamente e calcolare gli intervalli a blocchi anche per POD/FAR/bias/SEDI.

### 4. Test dell'impronta legacy fallito
### 4. Test dell'impronta legacy — risolto

**Prova.** Comando richiesto, ripetuto in isolamento:

```powershell
.\.venv-local\Scripts\python.exe -m pytest tests\test_window_gist_rete.py -q -p no:cacheprovider
```

Risultato precedente: `1 failed` su `test_config_collega_embedding_e_preserva_impronta_precedente`; il test non eliminava il nuovo default vuoto `features.exclude_input_variables`. Il commit `3849f9a` ha aggiornato il test. Verifica sul codice attuale:

```powershell
.\.venv-local\Scripts\python.exe -m pytest tests\test_window_gist_rete.py -q -p no:cacheprovider
```

Output: `............... [100%]` (15 passed).

**Effetto sui risultati in `todo.md`.** Nessun risultato di modello o dato invalidato. Il test di retrocompatibilita' è ora verde.

**Correzione.** Già applicata in `3849f9a`: il test elimina il default vuoto prima di calcolare l'hash legacy.

### 5. Flag di qualita' GeoSphere ignorati — sospetto

**Prova.** Il reader seleziona soltanto `time`, `tl`, `rr` (`src/dwf/osservazioni.py:127`) e non usa i flag. Conteggio riproducibile su un file scaricato:

```powershell
.\.venv-local\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('datasets/stazioni/geosphere/klima-v2-1h/130.csv',usecols=['tl_flag','rr_flag']); print('rows',len(d),'tl nonzero',int((d.tl_flag.fillna(0)!=0).sum()),'rr nonzero',int((d.rr_flag.fillna(0)!=0).sum()),'tl codes',d.tl_flag.value_counts(dropna=False).to_dict(),'rr codes',d.rr_flag.value_counts(dropna=False).to_dict())"
```

Output: 217.152 righe; flag non-zero T 179.688, precipitazione 180.360; codice non-zero osservato 10. Un secondo campione, stazione 55, contiene anche 24 `rr_flag=20`. La documentazione locale conferma che i flag sono scaricati come metadati di qualita' (`scripts/scarica_stazioni_geosphere.py:6,58-64`), ma non specifica la semantica dei valori 10/20: per questo l'esito resta sospetto, non errore accertato.

**Effetto sui risultati in `todo.md`.** I confronti stazione-modello/ERA5 possono includere record con flag che richiedono trattamento; non e' possibile quantificare la contaminazione né affermare che sia presente senza la legenda ufficiale dei codici.

**Correzione proposta, non applicata.** Recuperare e documentare la legenda ufficiale; applicare le regole di accettazione/mascheramento al momento della lettura e riportare conteggi prima/dopo filtro.

### 6. Output operativo incompleto rispetto al contratto

**Prova.** `Forecast` contiene soltanto T, probabilita'/quantita' di precipitazione e probabilita' di neve; `previsione_operativa.py` costruisce i campi al punto senza nuvolosita' o vento e deriva le colonne CSV dalla chiave delle righe prodotte. Il todo, invece, marca la prima previsione reale come completata e richiede le unita' del contratto, che dichiara `tcc` e vento pubblicati. Controllo:

```powershell
Select-String -Path scripts\previsione_operativa.py,src\dwf\predict.py,agent\todo.md,agent\research\2026-10-06_contratto_prodotto.md -Pattern 'campi = \{|tcc|vento|u10|v10|uscite nelle unita|Uscita \|'
```

Esito: il `campi` operativo contiene `t2m`, deviazione standard, probabilita'/mm di precipitazione e neve SWE; nessuna colonna `tcc`, `vento`, `u10` o `v10`. Il dataclass `Forecast` e `forecast_to_table` non possono fornirli al writer operativo. `previsione_punto.py` stampa storicamente nuvole e vento usando ERA5, ma non e' il percorso operativo IFS.

**Effetto sui risultati in `todo.md`.** La previsione operativa e' stata dichiarata completa rispetto a tutte le uscite del contratto, ma il file prodotto non contiene due variabili pubblicate. Qualsiasi uso del CSV come output completo del prodotto e' incompleto.

**Correzione proposta, non applicata.** Aggiungere `tcc` e velocita' del vento alle strutture di previsione, conversione in unita' pubblicate e righe CSV/JSON; validare il percorso operativo principale prima di marcare la voce completa.

### 7. Preflight WindowGist — risolto

**Prova.** Comando sul config reale di riferimento:

```powershell
.\.venv-local\Scripts\python.exe scripts\verifica_campagna.py --config configs\h_6h_base.yaml --fold 94
```

Risultato precedente: il preflight falliva con `input_layout is required when temporal_mixer is enabled`. Il commit `f4b4498` ha aggiunto `input_layout=ingresso`. Riesecuzione sul config reale:

```powershell
.\.venv-local\Scripts\python.exe scripts\verifica_campagna.py --config configs\h_6h_base.yaml --fold 94
```

Output attuale: `canali 448 -> uscita 99 ... finestre {'train': 35131, 'val': 211, 'test': 331}`, `lanciabile`, `Tutti i 1 bracci sono lanciabili`.

**Effetto sui risultati in `todo.md`.** Nessuno sui pesi o sulle metriche. Il preflight attuale costruisce il config di riferimento correttamente.

**Correzione.** Già applicata in `f4b4498`; il controllo runtime sopra passa.

### 8. Identita' cache normalizzazione non rileva contenuto chunk

**Prova.** Ho usato una directory usa-e-getta in `%TEMP%\dwf_caccia`, senza aprire o modificare gli store del progetto. Il probe ha scritto un file chunk `0.0.0` di 4 byte, calcolato `_store_identity`, sostituito il payload `AAAA` con `BBBB` (sempre 4 byte) e ricalcolato l'identita'. Output:

```text
same_chunk_size 4
same_identity True
digest_before 1c0e0963835018a78a79fe021ce469723fd7cdb9fa42d3f863bec848c2a32b8e
digest_after  1c0e0963835018a78a79fe021ce469723fd7cdb9fa42d3f863bec848c2a32b8e
```

Il codice firma nomi relativi e dimensioni; legge il contenuto soltanto dei file metadata, non dei chunk. `data_fingerprint` aggiunge conteggi/bounds, non un digest dei valori. Pertanto una correzione/riscrittura di valori che lasci uguali dimensioni dei chunk, numero di slot utilizzabili e confini split non invalida `norm_stats`.

**Effetto sui risultati in `todo.md`.** Se un chunk usato per la normalizzazione viene aggiornato in-place con payload della stessa lunghezza, il training può normalizzare i dati nuovi con statistiche vecchie. Non ho provato che tale riscrittura sia avvenuta negli store correnti; le statistiche pubblicate non sono dichiarate errate sulla base di questo probe.

**Correzione proposta, non applicata.** Usare un identificatore immutabile di ingestione/content manifest che cambi a ogni riscrittura, o includere una checksum dei contenuti rilevanti; evitare una scansione costosa completa nel percorso caldo della cache.

### 9. Brier Skill Score con climatologia stimata sullo split valutato

**Prova.** `metrics_table` calcola `frequenza_base` raggruppando `prediction.tp_occurrence` per mese nello stesso oggetto passato per misurare le metriche; per la riga aggregata usa ancora `occorrenza.mean()`. Quel valore diventa il forecast costante di riferimento passato a `brier_skill_score`. `scripts/evaluate_model.py` chiama `metrics_table` sullo split richiesto e salva il risultato in `metrics.parquet`; lo split predefinito è `test`. Il contratto §4 richiede BSS contro climatologia locale per punto e mese dal periodo di addestramento.

```powershell
Select-String -Path src\dwf\evaluate.py,scripts\evaluate_model.py,agent\research\2026-10-06_contratto_prodotto.md -Pattern 'frequenza_base|riferimento = np.full_like|brier_skill_score\(|metrics_table\(|Brier Skill Score rispetto alla climatologia locale'
```

Output essenziale: `evaluate.py:518` calcola la frequenza dai casi dello split; `evaluate.py:533` la usa come riferimento; `evaluate.py:615` calcola il BSS; `evaluate_model.py:175-180` salva metriche per DWF e persistenze. La climatologia disponibile in `climatology_from_slots` è un helper distinto e non alimenta questo calcolo.

**Effetto sui risultati in `todo.md`.** Il BSS emesso da questo percorso non è il BSS contrattuale basato sul train e non è confrontabile con tale definizione. La baseline stimata sullo stesso campione è la costante che minimizza il Brier su quel campione, quindi il bias rispetto al BSS di riferimento non ha una direzione garantita. Il todo colloca gli strumenti contrattuali di BSS fra i passi ancora da fare; non affermo che un risultato già pubblicato nel todo sia stato invalidato.

**Correzione proposta, non applicata.** Stimare la climatologia sul solo periodo di train, con risoluzione per località/punto e mese come da contratto, passarla esplicitamente alla metrica e registrare la provenienza del riferimento.

### 10. Salvataggio del checkpoint non atomico

**Prova.** In una cartella temporanea ho salvato checkpoint (peso 1, epoca 1), sostituito `save_metadata` con un errore simulato e richiesto il salvataggio (peso 2, epoca 2). `save_weights` apre direttamente `weights.npz` in modalità `wb`; solo dopo `save_model` scrive il JSON. Il loader ha restituito:

```text
save_failed simulated interruption after weights write
loaded_weight 2.0
loaded_epoch 1
```

Il percorso reale salva il checkpoint migliore durante il training in `train.py`; non c'e' un livello di staging atomico per `weights.npz` e `metadata.json`.

**Effetto sui risultati in `todo.md`.** Un crash o errore I/O nel tratto fra scrittura pesi e metadati puo' lasciare un checkpoint apparentemente leggibile ma con epoca/val_loss/provenienza non corrispondenti ai pesi. Non ho evidenza che checkpoint correnti siano in questo stato.

**Correzione proposta, non applicata.** Scrivere pesi e metadati in una directory temporanea, validarli, poi sostituire atomicamente un singolo riferimento/versione (oppure introdurre manifest con hash e commit marker); al caricamento verificare coerenza/hash.

### 11. Avvio esecuzione non transazionale e collisione con cartella orfana

**Prova.** In `avvia`, il controllo rifiuta la cartella solo se esiste anche `run.json`; `salva_configurazione` scrive/riscrive `config.yaml`; poi `Popen` avvia il training e soltanto dopo `scrivi_registro` crea `run.json`. Se il processo chiamante si interrompe tra `Popen` e `scrivi_registro`, il figlio può continuare senza registro. Un successivo avvio con lo stesso nome vede una directory esistente senza `run.json`, supera la guardia, riscrive `config.yaml` e `training.log` e lancia una seconda copia nella stessa `models_subdir`.

```powershell
Select-String -Path src\dwf\runs.py -Pattern 'if cartella.exists\(\)|salva_configurazione\(|diario.open\("w"|subprocess.Popen|scrivi_registro\(esecuzione\)'
```

**Effetto sui risultati in `todo.md`.** Due processi possono condividere checkpoint e manifest di una corsa, o un training attivo può risultare assente dalla dashboard/registro. La causa non richiede l'uso di un nome generato nello stesso secondo: basta una cartella preesistente incompleta o un'interruzione nel breve tratto dopo la creazione del figlio.

**Correzione proposta, non applicata.** Riservare atomicamente il nome creando la cartella esclusivamente; rifiutare qualunque cartella preesistente; scrivere uno stato `starting` prima del lancio e aggiornare PID/creation-time dopo `Popen`, con rollback esplicito se il launch fallisce.

### 12. Early stopping mostrato come interruzione

**Prova.** Il training salva `completed=True` quando `deve_fermarsi_ora` e restituisce `stopped_early=True`; la dashboard non legge quel marcatore e considera conclusa una corsa solo se `len(history) >= parametri['epochs']`. Probe con una storia sintetica temporanea di 10 epoche e `epochs=40`:

```text
history_epochs 10 requested_epochs 40 status interrotta a 10/40 epoche
```

Il caso corrisponde al normale early stopping per pazienza, che è abilitato nelle configurazioni.

**Effetto sui risultati in `todo.md`.** La card di stato può dichiarare interrotte corse che hanno concluso correttamente con il checkpoint migliore salvato. Non altera i pesi o le metriche, ma rende fuorviante il monitoraggio e il riepilogo delle esecuzioni.

**Correzione proposta, non applicata.** Leggere il flag `completed` dello snapshot finale o salvare nel registro l'esito `stopped_early`; distinguere `conclusa con early stopping` da un arresto anomalo.

### 13. Arresto fallito registrato come riuscito

**Prova.** Ho registrato in una directory temporanea una run associata al processo corrente e sostituito `subprocess.run` con un risultato fittizio `returncode=1`; nessun `taskkill` reale è stato eseguito. Output:

```text
ferma_return True
record_marked_terminated True
reported_status fermata dall'utente
```

Il ramo Windows chiama `taskkill` con `check=False`, non controlla `returncode` e scrive subito `terminata`/`esito` nel registro.

**Effetto sui risultati in `todo.md`.** Se `taskkill` fallisce (per accesso negato, PID già terminato o errore OS), la UI conferma l'arresto e nasconde una corsa che può essere ancora attiva; un successivo avvio sullo stesso checkpoint rischia di sovrapporsi.

**Correzione proposta, non applicata.** Controllare `returncode` e stderr; aggiornare il registro solo dopo aver verificato che il processo non sia più attivo, altrimenti restituire errore mantenendo la run visibile.

### 14. Bearer token CDSE inviato a host iniziale non validato

**Prova.** In un probe temporaneo ho impostato solo `Bearer DUMMY_ONLY`, sostituito `Session.get` con una funzione fittizia e chiamato `ClienteCdse.scarica("https://outside.invalid/payload")`. Nessuna rete è stata usata. Output:

```text
content ok
requested_host outside.invalid
authorization_sent Bearer DUMMY_ONLY
```

`scarica` autentica e installa il token globale sulla sessione; `_segui` esegue il primo GET prima di chiamare `host_cdse`, che controlla soltanto la destinazione dei redirect. Il comportamento è riproducibile se un chiamante passa un URL arbitrario. Il chiamante attuale usa URL costruiti da `Prodotto.url` sul catalogo CDSE, quindi non affermo che il token reale sia stato esposto.

**Effetto sui risultati in `todo.md`.** Nessun effetto sui risultati numerici. Se in futuro o in un altro chiamante `url` deriva da input esterno, il token CDSE può essere inviato al server indicato da quell'URL prima che i controlli sui redirect entrino in funzione.

**Correzione proposta, non applicata.** Validare schema HTTPS e host CDSE dell'URL iniziale prima dell'autenticazione e di ogni GET; impostare l'Authorization per richiesta soltanto dopo la validazione, non come header persistente della sessione.

## Controlli senza errori

- `configs/h_6h_base.yaml` e fold 94: 35.956 slot nell'asse dello store; train bounds `(0, 35160)`, validazione `(35190, 35430)`, test `(35460, 35820)`; campioni ammessi rispettivamente 35.131, 211 e 331.
- Normalizzazione: `training_slots` dei 35.131 inizi usa esattamente 35.160 slot, dal 2002-01-01 00Z al 2026-01-24 18Z. 2.924 slot cadono in R (2023-10-01/2025-09-30). Il contratto §6 permette esplicitamente che gli esperimenti sul fold 94 si addestrino su R, vietando di valutarvi o usare metriche R per decidere. Non è una fuga secondo il contratto.
- Separazione train/validazione: 30 slot fra l'ultimo slot del blocco train e l'inizio val, coerenti con `gap_slots: 30`; ogni finestra di split deve ricadere per intero nel blocco.
- Correzione IFS: il periodo escluso è 2026-01-26..2026-04-04 inclusivo; il primo input di validazione è 2026-01-27 06Z, quindi anche i 21 slot d'ingresso iniziali sono esclusi dalla stima. In questo fold la correzione non usa i campi della validazione.
- Selezione dell'epoca e confronto pesi grezzi/EMA: avvengono sulla validazione, come previsto dal protocollo di sviluppo; i numeri di validazione sono quindi misure di selezione, non una stima indipendente. R e P sono i controlli indipendenti previsti dal contratto.
- Campioni ERA5/IFS (quattro date comuni, griglia alpina e dominio campionati): temperature store in K, tcc in [0,1], pressioni in Pa, `z500` nell'ordine di 5,4e4 m²/s²; `tp`/`sf` IFS tutti NaN come dichiarato. Conversione K->°C presente in `to_working_units` e in `LettoreFinestra`.
- Coordinate e asse temporale: ERA5 e IFS hanno 261x401 celle, latitudine decrescente 75->10, longitudine crescente -40->60, slot unici ogni 6 ore; IMERG ha lo stesso reticolo e slot unici ogni 6 ore nel campione letto. Gli attributi dello store IMERG dichiarano metri e accumulo precedente.
- Allineamento IMERG: `mezzore_dello_slot` e `accumulo_6h` sono coerenti con 12 intervalli da 30 minuti in `(t-6h,t]`; i test sintetici IMERG passano. Sul campione disponibile settembre 2002, correlazione della serie media IMERG/ERA5 sulle Alpi maggiore allo stesso slot (0,840) rispetto a ±1 slot (0,729/0,804); non prova da sola l'allineamento assoluto.
- Fusi orari campionati: ciclo medio orario T di ARPAV e Bolzano non mostra sfasamento rispetto a GeoSphere (massimo estivo alle 13 UTC per tutte; lag massimo correlazione 0 h). Non è una verifica indipendente contro ERA5.
- Metriche neve: ricalcolo manuale dalla tabella salvata, attesa / 10 mm / Dolomiti: successi 579, falsi allarmi 158, mancati 2.395, negativi corretti 64.388; POD 0,194687, FAR 0,214383, bias 0,247814, SEDI 0,583417. Coincidono con la riga pubblicata arrotondata. Le formule di POD/FAR/bias/SEDI non hanno mostrato errori in questo caso.
- Calibrazione probabilistica: lo script valuta per default lo split `test`; se si seleziona `val`, avverte esplicitamente che tarare e misurare sullo stesso campione sovrastima il guadagno. Il flusso predefinito non mostra questa fuga.
- Il valore Brier e' calcolato con la formula quadratica standard; il problema individuato nel risultato 9 riguarda il campione usato per il forecast di riferimento, non la formula elementare dello score.
- CMuon: i test esistenti sulla ripartizione dei parametri, sull'ordine q/k/v, sulle teste e sul passo dell'ottimizzatore sono passati nella suite completa. Il layout reale usa `qkv.view(..., 3, heads, head_dim)` e `key_value.view(..., 2, heads, head_dim)`, compatibile con le altezze q/k per testa e v intera di `split_parameters`.
- Parti del preflight non legate alla costruzione rete: sul config H6 i conteggi train/val/test risultano 35.131/211/331 e la destinazione con fingerprint corrispondente passa la guardia; il falso errore proviene dal solo argomento `input_layout` mancante.
- Collisione della fingerprint riprodotta solo su chunk sintetico temporaneo: non sono stati letti o modificati payload Zarr del progetto in questo controllo.
- Salvataggio parziale riprodotto soltanto in checkpoint temporaneo con eccezione simulata; nessun checkpoint del progetto è stato aperto o scritto.
- La collisione/orfano del launcher è stata verificata per ispezione del flusso e del guard, non è stato avviato alcun processo di prova.
- Etichetta di stato early-stop riprodotta su `history.json` sintetico sotto `%TEMP%\dwf_caccia`; nessuna cronologia reale è stata modificata.
- Fallimento di `taskkill` riprodotto intercettando `subprocess.run` con una run temporanea associata al processo corrente; il processo corrente non è stato terminato né segnalato.
- Token CDSE verificato solo con valore fittizio e sessione HTTP mockata; nessuna credenziale reale né richiesta di rete è stata usata.
- Verifica per quota/stazioni: segno della correzione termica coerente (punto reale più basso della griglia -> temperatura corretta più alta); selezione entro 60 km usa la distanza geodetica; il pairing pioggia oraria include le sei etichette di fine ora `t..t-5`.
- Store statico: scansione completa delle 10 variabili su 261x401 celle; nessun NaN. `lsm`, coperture vegetali e copertura lacustre restano in [0,1]; latitudine decrescente e longitudine crescente.
- Suite completa: `.\.venv-local\Scripts\python.exe -m pytest tests -q -p no:cacheprovider` ha completato in meno di 5 minuti; un solo fallimento, dettagliato nel risultato 4, due skip. Nessun processo attivo è stato fermato.

## Controlli non fatti

- Scansione completa dei valori fisici, NaN, duplicati e buchi di ogni chunk degli store dinamici: esclusa per non leggere gli store interi né contendere la CPU all'addestramento. Il controllo ha coperto assi e piccoli campioni, non l'intero contenuto.
- Verifica esaustiva delle coordinate e delle quote delle stazioni contro il DEM e ricerca dei duplicati fra tutte le fonti: incompleta; ARPAV e Bolzano erano ancora in download e i relativi metadati non erano presenti in modo stabile. Non ho letto file mentre potevano essere scritti.
- Giorno di pioggia forte: confronto manuale dell'accumulo ERA5 delle 06Z con sei osservazioni orarie indipendenti. La convenzione è stata verificata nel codice e nei metadati, non su un caso reale appaiato.
- Semantica dei flag GeoSphere 10/20: legenda ufficiale non presente nel repository e non recuperata durante questa verifica; risultato 5 resta sospetto.
- DWD e MeteoSvizzera: conversione oraria e campi neve non sottoposti a verifica runtime; non sono letti da `src/dwf/osservazioni.py`.
- Neve a 72 ore, previsione a 7 giorni, Brier Skill Score/climatologia locale e verifica prospettica P: non disponibili nella baseline/configurazione attuale (orizzonte di 9 slot, fino a +54 h). Il report `2026-10-11_neve_soglie.md` e il todo già marcano tali sviluppi come da fare.
- Confronto DEM per tutte le stazioni, verifica di `z500=gh500*9,80665` per i singoli slot IFS anteriori al 12/05/2026, e letture operative delle previsioni: non eseguiti.

## Aderenza al prompt

- **Deviazione accertata:** nel passaggio precedente e' stato letto integralmente `era5_static.zarr` (10 variabili, 261x401), nonostante il vincolo di leggere sottoinsiemi e non store interi. Nessun altro scan integrale e' stato ripetuto in questa iterazione; la violazione non e' reversibile, ma e' ora dichiarata.
- **Deviazione accertata:** non e' stata formulata in una riga l'ipotesi prima di ogni controllo e due ricerche testuali sono state fatte con il tool workspace `grep_search` invece di `Select-String`. In questa iterazione ho esplicitato le ipotesi prima dei controlli mirati e usato `Select-String` per le nuove ricerche.
- **Vincoli rispettati verificabili:** branch `campagna-h-xpu`; interprete `.venv-local` per ogni esecuzione Python; nessun comando Git scrivente; nessun codice/dato/config modificato; solo il report e' stato creato nel repo; script temporanei solo in `%TEMP%\dwf_caccia`; processi di training e download ancora attivi e non fermati. Nessun contenuto di `.env` o credenziale e' stato letto o stampato.

## Aggiornamento di stato (12/10)

- I risultati 4 e 7 sono storici, non bug attivi: l'impronta legacy è stata corretta con `3849f9a`; il preflight WindowGist con `input_layout` è stato corretto con `f4b4498`. La verifica attuale `test_window_gist_rete.py` passa (15 test) e `verifica_campagna.py --config configs\h_6h_base.yaml --fold 94` termina con `lanciabile`.
- Test mirati attuali: `tests/test_runs.py tests/test_persistence.py` 58 passed; `tests/test_training_checkpoint.py` 1 passed. La suite completa non è stata rilanciata dopo gli ultimi commit; il precedente singolo fallimento era il test d'impronta, ora passato isolatamente.
- Rimangono non verificati gli store dinamici completi e diversi controlli di stazioni/tempo elencati sopra; questo report non costituisce certificazione esaustiva di tutto il repository.
- Stato attuale dei risultati: 14 voci registrate, di cui 2 corrette nei commit citati, 11 problemi confermati ancora aperti e 1 sospetto. Le righe precedenti del corpo che riportano la falsa bocciatura del preflight o il fallimento del test d'impronta descrivono lo stato pre-fix e sono supersedute da questa sezione.