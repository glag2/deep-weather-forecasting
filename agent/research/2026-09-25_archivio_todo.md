# To do

## G2: stessa architettura di G, stessi parametri di H (configurazione pronta)

Il confronto G contro H mescolava due domande: vince l'architettura o vince la taglia? G
ha 2.017.443 parametri, H ne ha 7.316.016, cioe' 3,6 volte tanti. `configs/g2_lungo.yaml`
separa le due domande.

- [x] `patch: 4`, `embed_channels: 456`, `global_blocks: 4`, `heads: 8` danno **7.287.771**
      parametri contro i 7.316.016 di H: scarto dello 0,39%.
- [x] Verificato che G2 differisce da H **solo** per la sezione `model` e le cartelle di
      uscita. Dati, finestre, target, feature, split, perdita e iperparametri coincidono.
- [ ] **Misurare il tempo di una epoca prima di impegnarne 40.** L'attenzione densa e'
      quadratica nei token: passando da patch 8 a patch 4 il dominio va da 1.683 a 6.666
      token e il nucleo costa **15,7 volte** tanto. Se l'epoca supera le ~6 ore la corsa
      completa non e' sostenibile su questa macchina e va ripensata.
- [x] Eseguire la corsa, fold 94, dopo H. **Interrotta di proposito dopo 12 epoche**
      (0-11), 46,8 ore: la risposta era gia' netta.

**Esito (25/09).** A parita' di parametri e di patch, G2 ricalca la curva di G e non
quella di H:

| epoca | G (2,0 M) | G2 (7,3 M) | H (7,3 M) |
|---:|---:|---:|---:|
| 0 | 36,59 | 37,31 | 25,82 |
| 5 | 20,08 | 20,09 | 15,46 |
| 11 | 16,76 | 15,88 | 11,84 |

G2 resta circa il 30% peggio di H a ogni epoca, in modo stabile. Triplicare i parametri
di G ha reso quasi nulla, un 5% solo all'epoca 11. **Il vantaggio di H viene
dall'architettura, non dalla taglia.** Costo: epoca minima di G2 9.617 s, 2,9 volte H.
Limite: un solo seme e 12 epoche su 40; non esclude che G2 recuperi qualcosa piu' avanti,
ma un 30% costante per 12 epoche rende improbabile che colmi il distacco.

**Nota per la valutazione.** Da console Windows `evaluate_model.py` calcola e salva le
metriche ma cade nella stampa delle tabelle polars (`UnicodeEncodeError`, cp1252).
Impostare `PYTHONIOENCODING=utf-8` prima di lanciarlo.

**Perche' la patch e' allineata (revisione del 22/09).** La prima versione di G2 teneva
patch 8 contro patch 4 di H. Cosi' si toglieva il confondimento sui parametri e se ne
lasciava in piedi un altro: H guardava il mondo a risoluzione doppia. Stormer
(arXiv:2312.03876) abla esplicitamente la dimensione della patch e mostra che ridurla
migliora la previsione in modo consistente e indipendente dalla taglia del modello.

**Nessuna miglioria tecnologica in G2, di proposito.** Con parametri, patch, profondita',
teste, dati, perdita e budget identici, l'unica variabile rimasta e' il meccanismo di
attenzione:

| | G2 | H |
|---|---|---|
| percorso a piena risoluzione | si', stelo e scorciatoia | no |
| attenzione | densa globale, ogni token vede tutti | locale a finestre piu' globale compressa |
| costo nei token | quadratico | lineare |
| token | 66x101, patch 4 | 66x101, patch 4 |
| blocchi / teste | 4 / 8 | 4 / 8 |
| larghezza | 456 | 256 |
| posizione | convoluzione depthwise | RoPE 2D |

La larghezza resta diversa: e' la conseguenza inevitabile del vincolo sui parametri, una
volta fissate patch, profondita' e teste.

`hca_pool` resta spento: e' l'attenzione su token aggregati, cioe' il ramo globale
compresso di H. Accenderlo renderebbe le due reti simili e il confronto una tautologia.

**Limite dichiarato:** G a 2 milioni non aveva raggiunto il plateau in 40 epoche. G2 ne ha
3,6 volte tanti con lo stesso budget, quindi sara' ancora piu' lontana dalla convergenza.
Il confronto misura **quale architettura impara piu' in fretta a budget fisso**, non quale
sia migliore in assoluto.

**Ostacolo noto:** `scripts/preflight_addestramento.py` ha
`EXPECTED_PARAMETERS = {"global": 2_017_443, "atlas": 7_316_016}`, indicizzato per
architettura e non per configurazione. Cosi' com'e' **rifiuta G2**, che e' `global` con
7,29 M parametri. Da indicizzare per `models_subdir` o da passare da riga di comando.

## Corsa I: le migliorie ortogonali, sul vincitore fra G2 e H

Tenute fuori da G2 perche' cambierebbero l'esito e non solo i tempi. Da accendere una per
volta, dopo che il confronto architetturale ha dato una risposta.

- [ ] **`attention_sink`**: logit appreso nel denominatore del softmax, cosi' una testa
      puo' non attendere nulla invece di essere costretta a distribuire peso. H non ce l'ha.
      Cambia il calcolo dell'attenzione.
- [ ] **`layer_scale_init`**: guadagno per canale che parte vicino a zero, cosi' ogni ramo
      nuovo deve guadagnarsi il peso. Cambia la traiettoria di ottimizzazione.
- [ ] **`ema_decay`**: la validazione giudica sia i pesi veri sia quelli mediati e conserva
      il migliore, quindi non puo' peggiorare il risultato. **Ma costa una passata di
      validazione in piu' per epoca**, circa 260 s su G: allunga i tempi, non li accorcia.
- [ ] **`input_noise_std`**: rumore gaussiano sull'ingresso durante il solo addestramento.
      Equivale al primo ordine a una regolarizzazione di Tikhonov sulla sensibilita' della
      previsione (Bishop, Neural Computation 7(1), 1995). Cambia cosa impara.

Nessuna delle quattro si limita ad accorciare i tempi, quindi nessuna entra nel confronto
architetturale. Le ultime due potrebbero essere date anche a H, essendo di addestramento e
non di architettura.

## Descrittori topografici calcolati una volta sola (fatto, a qualita' identica)

Il profilo per tempo proprio mostrava `numpy _var` e `_std` invocate dieci volte per
campione, con le riduzioni a 1,5 s su 8 campioni. Colpevole: `descrittori(...)` veniva
chiamata a ogni campione dentro `build_input_tensor`, pur dipendendo dalla sola quota,
che e' un campo statico. Su un'epoca da 1024 campioni erano 1023 calcoli inutili.

- [x] `build_input_tensor` accetta `topography=` gia' pronto; `WeatherWindowDataset` lo
      calcola una volta e lo conserva.
- [x] Attivo solo con `crop_size: null`. Con i ritagli casuali la finestra scorrevole
      cade su porzioni diverse e non c'e' nulla da riusare, quindi il comportamento
      resta quello di prima.
- [x] Confronto nello stesso processo e con ordine alternato: 0,597 s contro 0,356 s per
      campione, cioe' **1,68x** sulla costruzione.
- [x] Suite completa: 1162 test passati.

Le due ottimizzazioni insieme, lettura diretta e descrittori memorizzati, valgono circa
mezzo secondo per passo, cioe' un'epoca attorno ai 48 minuti invece di 58.

## Lettura senza dask (fatto, a qualita' identica)

Il profilo di un campione mostrava che la lettura passava per dask: costruzione del
grafo, coda e pool di thread attorno a una finestra di soli 30 slot. Sostituita con
`xr.open_zarr(..., chunks=None)`, che indicizza direttamente lo zarr.

- [x] Misura con ordine di lettura alternato, per non regalare la cache del sistema a
      nessuno dei due: 0,526 s con dask contro 0,272 s senza, cioe' **1,94x**, con valori
      **bit a bit identici** su tutte le 15 variabili.
- [x] Effetto sul campione completo: da 1,229 s a 0,990 s; la sola lettura da 0,699 a
      0,382 s. Misure prese con G in esecuzione, quindi gonfiate dalla contesa: contano i
      rapporti, non i valori assoluti.
- [x] Nessun campo di configurazione toccato, quindi l'impronta non cambia e `--resume`
      continua a funzionare. Il campionamento e i risultati restano identici.
- [ ] Applicarla a G fermando la corsa al confine di un'epoca e riprendendo: vale circa
      un 10% sul passo, cioe' 3 ore sulle 32 rimanenti, e altrettanto su H.

## Ripartizione del tempo di un passo (misurata, corregge una stima sbagliata)

Avevo attribuito ai dati 2,3 s dei 3,14 per batch, supponendo un calcolo da 0,78 s. Quel
valore veniva pero' da un test con perdita quadratica banale: la perdita vera, con testa
a ostacolo, frazione di neve, pesi spaziali e ancora diurna, costa molto di piu'.

| Componente | Stima dopo le misure |
|---|---:|
| Calcolo | ~1,5 s |
| Lettura | ~0,45 s, ora ~0,25 s |
| Costruzione dei 406 canali | ~0,35 s |

Conseguenza: **i dati sono circa un terzo del passo, non tre quarti**. Il campionamento a
blocchi attacca la sola lettura, quindi il suo tetto e' un 15-20%, non 2,7x. Ed e' anche
la spiegazione del perche' gli operai paralleli non aiutavano: il margine disponibile era
piccolo e il costo dei processi su Windows se lo mangiava.

## Costo di lettura: campionamento a blocchi (fatto, non ancora collegato alla configurazione)

Misura che motiva il lavoro: durante la corsa lunga di G il processo usa 6,31 core su 22
logici e legge 82-107 MB/s da un NVMe capace di molto di piu'. Ogni campione pesa 197 MB
e un'epoca da 1024 campioni ne legge circa 193 GB. Il limite non e' l'hardware ne' il
numero di thread: misurati 2,395 s/batch con 12 thread contro 2,458 con 16 e 2,733 con 4,
cioe' rumore. Gli operai paralleli non aiutano: 2,318 s/batch con 4 contro 2,333 con 0.

- [x] `WeatherWindowDataset(window_block=N)`: le N finestre di un blocco vengono lette in
      una sola campata e ritagliate. Con slot non contigui torna alla lettura singola.
- [x] `WindowBatchSampler(window_block=N)`: mescola i blocchi, non le finestre; dentro il
      blocco l'ordine resta consecutivo, altrimenti la campata non viene riusata.
- [x] `make_loader` prende `window_block` dal dataset: se i due divergessero, il
      campionatore ordinerebbe blocchi che il dataset non legge come campate.
- [x] Test: campioni identici con e senza blocco, riduzione delle campate distinte,
      ritorno alla lettura singola sui salti, ordine dei blocchi, default invariato.
- [ ] Collegare l'opzione allo YAML. **Non farlo mentre G e' in corso**: l'impronta di
      configurazione e' l'hash dell'intera configurazione, quindi un campo nuovo
      impedirebbe a `check_destination_free` di riprendere la corsa.
- [ ] Misurare il guadagno reale a corsa finita, e soprattutto il prezzo statistico: con
      blocco 16 un'epoca vede 64 posizioni temporali distinte invece di 1024, e i campioni
      di un blocco descrivono giorni vicini.

## Esperimenti su H, in ordine di priorita'

Vincolo dominante: una corsa alla volta, 20-40 ore ciascuna. Si possono permettere tre o
quattro domande, non di piu'. Una corsa risponde a una domanda sola.

- [ ] **Baseline di H.** `configs/h_lungo.yaml`, fold 94, nessuna opzione accesa. E'
      l'unica corsa che risponde alla domanda per cui H esiste: attenzione locale piu'
      globale compressa contro attenzione densa su token grossi.
- [ ] **Mixer temporale** (`model.atlas_temporal_mixer`). Gia' implementato e spento. Oggi
      i 21 istanti sono appiattiti nei canali e mescolati dal patch embedding, che non
      distingue il tempo dalle variabili. E' l'unica modifica che aggiunge una struttura
      che il modello non possiede.
- [ ] **Calibrazione.** Debolezza gia' misurata: la banda al 90% copre l'88,6% a +24 h e
      l'85,4% a +72 h, con rapporto dispersione/errore sotto 1 a ogni scadenza. Il CRPS,
      regola di punteggio propria e derivabile, ottimizza insieme calibrazione e finezza;
      in `src/dwf/atlas/losses.py` ne esiste gia' una versione a due membri, non collegata
      alla pila condivisa. Attenzione: e' un asse separato dall'architettura e va cambiato
      su G e H insieme, o su nessuna delle due.
- [ ] **Rifinitura 3x3 dopo il pixel shuffle** (`model.atlas_post_refinement`). Gia'
      implementata e spenta. La meno promettente delle tre: solo se avanza tempo.
- [ ] **Controllo di capacita'.** G ha 2.017.443 parametri, H ne ha 7.316.016. Se H vince,
      serve una corsa di H ridotta a circa 2 milioni per separare architettura e taglia.
      Se H perde pur avendo tre volte i parametri, la conclusione e' gia' netta.

## Rimandato, con motivo

- [ ] **Satellite.** Le maschere nuvole riproiettate esistono in `msg_clm_griglia.zarr`,
      ma restano aperte le discrepanze sui conteggi delle osservazioni (25.727 validate
      contro 25.679 + 60 scritte) e la provenienza. Da chiarire prima di usarle.
- [ ] **Obiettivo generativo, Muon, mHC, scadenza randomizzata alla Stormer.** Ognuna e'
      un'altra corsa da un giorno e mezzo: senza baseline non si saprebbe a cosa
      attribuire una differenza.
- [ ] **NPU e GPU integrata.** La NPU `Intel AI Boost` non ha alcun backend di
      addestramento in PyTorch: utilizzabile solo via OpenVINO in inferenza, quindi
      esclusa. La `Intel Arc` integrata richiederebbe la variante XPU di torch, 2-3 GB di
      download, in un ambiente separato da `.venv-local`. Guadagno incerto: non ha memoria
      propria e questo carico e' pesante in banda. Da misurare, non da assumere. G e H
      dovrebbero comunque girare sullo stesso dispositivo.
- [ ] **Enigma aperto.** Se il costo fosse la decompressione, gli operai paralleli
      avrebbero dovuto aiutare, e invece non cambiano nulla. Va capito: la spiegazione
      potrebbe indicare una leva migliore del campionamento a blocchi.


## Final status - statistics cache and training preflight

- Statistics cache v2 uses a compact SHA-256 identity digest invariant to file timestamps and shared by G and H.
- `scripts/preflight_addestramento.py` is fold-aware, defaults to a warm-cache check, blocks information leakage, and validates G/H comparability, environment, workers, validation, budget, and resume configuration.
- G warm-cache preflight passed: cache 4.351 s, validation 260.320 s, 20-batch budget 41.835 s, projected 40 epochs about 26.7 hours.
- H warm-cache preflight passed: cache 4.461 s, validation 317.484 s, 20-batch budget 65.408 s, projected 40 epochs about 40.7 hours.
- No 40-epoch training run was started. Stale caches were not deleted; they remain in `datasets/artifacts_g_lungo/norm_stats_cache` and `datasets/artifacts_h_lungo/norm_stats_cache`.
- Focused tests and Ruff checks for changed files passed. The full suite collected 1157 tests and passed; PyTorch emitted two non-blocking warnings in `tests/test_optim.py`.
- Repository-wide Ruff currently reports 147 pre-existing errors outside this task.



Questo file raccoglie le attivita pianificate separate dallo stato effettivo in `agent/stato_repo_19_Agosto.md`.

## Stato tecnico - cache, H e run lunghe

- H: corrette le coordinate RoPE del ramo globale compresso, inclusi i blocchi di bordo
      parziale; lo shift locale alternato e ora `window // 2`. I test di regressione fallivano
      prima della correzione (`FFF.F`) e passano dopo (`5/5`).
- H opzionale: aggiunti temporal mixer e rifinitura 3x3 post-pixel-shuffle, entrambi
      residui a inizializzazione nulla e disattivati per default. I test coprono equivalenza
      dei default, modifica dell output e gradienti finiti.
- Cache statistiche: chiave con versione, split, lista ordinata degli slot train,
      variabili, trasformazioni/scale e identita degli store dinamico/statico. Il parquet usa
      `NORM_STATS`; il sidecar JSON e pubblicato atomicamente. `--ricalcola-statistiche`
      forza il ricalcolo.
- Misura cache fold 0 H: 62.385 s a freddo, 5.746 s a caldo.
- Misura DataLoader: workers 0, primo batch 0.969 s e regime 0.879 s; workers 2,
      primo batch 7.623 s e regime 1.102 s. I config lunghi fissano quindi `num_workers: 0`.
- Smoke G disposable: 1 epoca, 1 campione, 3.7 s per epoca, checkpoint e metriche
      prodotti e poi rimossi. Non avviare le run da 40 epoche in questa fase.
- Nuovi config: `configs/g_lungo.yaml` e `configs/h_lungo.yaml`; 1024 campioni,
      batch 1, crop nullo, cosine, warmup 0.05, pazienza 4, EMA e rumore a 0, channels-last.
      H usa `embed_channels: 256` e cartelle output separate.
- Validazione completa eseguita: 1153 test raccolti, 1150 passati e 3 falliti per ambiente
      (`psutil` assente in `test_dashboard.py` e due controlli PID in `test_runs.py`). Ruff
      mirato sui file della feature passa; il lint completo resta a 149 errori preesistenti.

## Stato aggiornato - 21 agosto 2026

- B (`exp_piu_dati`, fold 13) e F (`exp_stato_completo`, fold 13) hanno completato tutte le 20 epoche.
- B e F possiedono metriche, affidabilita e calibrazione sul test del fold 13.
- L evaluator ora misura anche le teste gaussiane aggiuntive di F; F e regressiva sui target comuni e resta parcheggiata.
- Il download storico continua sul 2008; non avviare ingestione o ricostruzione dei fold prima del controllo di integrita completo.



## Piano operativo consigliato

### 0. Rendere riproducibile lo stato

1. Creare un commit atomico della sola correzione F.
2. Escludere `logs/`, `report_modello.pdf`, `delete_me_droid_last_session.txt` e file temporanei.
3. Salvare ogni misura delle norme con data, configurazione, fold e commit di provenienza.

### 1. Chiudere e valutare B

1. Lasciare completare B senza altri backward pass pesanti concorrenti.
2. Valutare B sul fold 13 contro la persistenza del suo test split.
3. Registrare metriche per lead time, componenti di validazione, calibrazione e costo.
4. Decidere se il dato aggiuntivo e il fattore dominante prima di spendere molte ore su regolarizzazione o architettura.

### 2. Gate tecnico F

1. Eseguire uno smoke test di pochi batch con `exp_stato_completo.yaml`.
2. Verificare 13 target, output, backward su tutti i parametri, assenza di NaN/inf, memoria e tempo per passo.
3. Se fallisce, correggere solo il difetto osservato e ripetere il gate.

### 3. Run esplorativa della loss sul layout F

1. A macchina libera da B, eseguire `misura_norme_perdita.py` con F, fold fisso, 150 passi, misura ogni 20 e sei lotti per misura.
2. Salvare, ad esempio, `logs/norme_perdita_f_fold00.json`.
3. Per gradient, tendency, water_budget ed elevation_bias calcolare mediana, minimo, massimo, dispersione e andamento temporale di r_i(t).
4. Tenere a 0 termini senza gradiente stabile, definizione fisica verificabile o test di segno/unita.

### 4. F baseline senza loss fisica nuova

1. Lanciare F con i quattro candidati ancora a 0,0.
2. Valutare target, lead time, calibrazione, vento, pressione, umidita e campi in quota; confrontare con B ed eventualmente E.
3. Accettare un possibile peggioramento di t2m: F distribuisce la massa di ottimizzazione su molti campi.

### 4bis. B piu nuvole e vento

1. Creare una configurazione separata che estenda B con `tcc`, `u10` e `v10` come bersagli, mantenendo invariati input, fold 13, seed, budget e pesi dei tre target base.
2. Trattare `u10` e `v10` come un unico esperimento: il vento e un vettore e una sola componente non permette di valutare direzione o modulo.
3. Tenere `tcc` separatamente identificabile nel report: e limitata in [0, 1] ma la testa gaussiana corrente e un approssimazione da verificare, non una proprieta fisica garantita.
4. Confrontare il nuovo modello con B su t2m, pioggia e neve; accettare i nuovi target solo se la regressione sulle metriche operative resta entro una soglia dichiarata prima della run.

### 4ter. Custom loss su B piu nuvole e vento

1. Implementare la custom loss come esperimento esplicito sul modello B esteso con `tcc`, `u10` e `v10`; non riaprire F per questo scopo.
2. Creare e validare prima la baseline B estesa con tutti i pesi fisici a 0,0: smoke test di forward/backward, assenza di NaN/inf, memoria e tempo per passo.
3. Eseguire `misura_norme_perdita.py` sul layout B esteso, con fold e seed fissati, per misurare gradient, tendency, water_budget ed elevation_bias su piu lotti e nel tempo.
4. Definire prima la metrica-obiettivo e la soglia di regressione: per esempio ridurre l errore di quantita della pioggia senza peggiorare Brier, F1, t2m e neve oltre limiti dichiarati.
5. Scegliere un solo termine dalla misura. Primo candidato: `water_budget` sulla precipitazione; verificarne unita e significato, dato che oggi confronta totali nello spazio log1p normalizzato e non un bilancio idrologico completo.
6. Derivare il peso dalla norma del gradiente scelta e aggiungere test di segno, unita, maschere e retrocompatibilita con pesi a zero.
7. Allenare soltanto B esteso base contro B esteso piu un termine, con stesso fold, seed e budget; scegliere sulla validation e leggere il test una sola volta.

### G. Nuvole, vento e input esteso

1. Configurazione pronta: `configs/exp_g_nuvole_vento.yaml`, 15 input dinamici (`sp` e `tcwv` inclusi), longitudine attiva, 6 target (`t2m`, `tp`, `sf`, `tcc`, `u10`, `v10`) e massimo 40 epoche.
2. La G non parte finche i download storici non sono completi. `scripts/assemble_g_raw.py --dry-run` deve prima trovare tutte le fonti; poi assembla `raw_g_full` e un manifest senza modificare i raw sorgenti.
3. Dopo l assemblaggio: ingerire nello Zarr separato `era5_slots_g_full.zarr`, ricostruire catalogo/fold e usare `train_model.py --list` per verificare train e validation prima del lancio.
4. Il log di validazione registra MAE t2m in gradi e sMAPE in percentuale solo come osservazione; checkpoint, scheduler, early stopping e backward restano regolati da `val_loss`.
5. Baseline G: tutti i termini fisici restano a 0,0. La custom loss entra solo nella seconda run G, dopo misura delle norme sul layout G.
6. Approfondire il dataset operativo che copre da D-4 fino a oggi, definirne variabili, provenienza e compatibilita con ERA5T senza fonderlo silenziosamente nelle label di training.
7. Completare l ingestion dei dati dal 2002 a oggi, incluse tutte le variabili nuove (`sp`, `tcwv`) e produrre lo Zarr G unificato dopo la validazione delle fonti.
8. Far partire la run G sul periodo storico completo solo dopo che catalogo, fold e `train_model.py --list` confermano dataset completo e finestre train/validation ammesse.
9. Analizzare la run G e decidere come migliorarla con una ablation interpretabile: custom loss, modello, pesi dei target o altre feature; non combinare gli interventi nella stessa run.

### 4quinquies. Geometria solare deterministica

1. Calcolare e fornire al modello solo canali astronomici affidabili, derivati da data/ora UTC, latitudine e longitudine: declinazione solare, coseno dell angolo zenitale e insolazione top-of-atmosfera.
2. Non aggiungere distanza Terra-Sole o altre varianti ridondanti: la sua correzione stagionale deve essere gia incorporata nell insolazione top-of-atmosfera.
3. Validare prima formule, unita, segno giorno/notte, limiti fisici e casi noti (solstizi, equinozi, polo); nessun canale entra nel layout senza questi test.
4. Dopo la validazione, ingerire i canali come feature deterministiche nel tensore di input, non come download esterno o label, e misurarli con una ablation separata.

### 4quater. Ablation della longitudine

1. `lon_norm` e implementato come canale esplicito, costruito dalla coordinata longitudine e allineato alla stessa griglia dei campi meteo; e attivo per default nelle nuove configurazioni.
2. B, F e `default.yaml` storici fissano esplicitamente `include_longitude_encoding: false`, per restare compatibili con checkpoint gia addestrati.
3. Confrontare B esteso con e senza longitudine, a parita di target, fold, seed e budget; verificare se migliora il ciclo diurno senza introdurre una scorciatoia geografica.
4. Per il dominio regionale corrente usare un canale lineare normalizzato, non sin/cos ciclici, salvo estensione futura oltre il dateline.
5. In una ablation futura, disattivare insieme `include_latitude_encoding` e `include_longitude_encoding` per misurare se coordinate, campi statici e dinamica apportano informazione indipendente; non eseguire questo test ora.

### 5. Un termine fisico per volta

1. Scegliere un solo termine con scala stabile e uscite adeguate.
2. Derivare il peso dalla misura, non dall intuizione.
3. Confrontare F base e F piu un termine con stessi seed, fold e budget.
4. Passare al termine seguente solo dopo una ablation interpretabile.

Ordine prudente: tendency, poi controllo advettivo se vento e gradienti sono affidabili, poi water_budget dopo audit di unita e finestre di accumulo. Elevation_bias e locale e va considerato solo se il bias residuo e misurabile e isolabile.

## Attivita non prioritarie

- Riavviare A senza una domanda nuova e isolabile.
- Lanciare C, D, E e F insieme: renderebbe impossibile attribuire gli effetti.
- Accendere tutti i vincoli fisici nella prima run F.
- Considerare il download come dato utilizzabile prima di ingestione e ricostruzione dei fold.


## Sequenza obbligatoria prima della custom loss

La run F lunga non basta da sola per costruire una custom loss affidabile. Servono quattro evidenze, nell ordine seguente:

1. **Smoke test F.** Eseguire pochi batch con `configs/exp_stato_completo.yaml` e verificare 13 target, forward, backward, memoria, tempo per passo e assenza di NaN/inf.
2. **Run esplorativa sul layout F.** Prima della run lunga, eseguire `scripts/misura_norme_perdita.py` su F per circa 150 passi, con misure ogni 20 passi e medie su sei lotti. Questo raccoglie le scale e la stabilita dei gradienti dei termini candidati.
3. **F baseline valutata.** Allenare F completo mantenendo `gradient`, `tendency`, `water_budget` ed `elevation_bias` a 0,0. Valutare la qualita reale di vento, pressione, umidita e campi in quota, oltre alla temperatura.
4. **Custom loss controllata.** Solo con le misure esplorative e la baseline F si sceglie un primo termine, il suo peso e un confronto a parita di seed, fold e budget: `F base` contro `F + un termine`.

La custom loss viene quindi conservata soltanto se migliora metriche e coerenza senza regressioni non accettabili; non e un componente da aggiungere per principio.

## Decisione temporale: cadenza uniforme a 6 ore

Dopo F baseline, la prossima ablation temporale deve valutare sette giorni con quattro stati al giorno, inclusa mezzanotte: `00:00`, `06:00`, `12:00`, `18:00`. L obiettivo e rimuovere il salto notturno di 12 ore della cadenza attuale `06/12/18` e usare intervalli tutti di 6 ore.

Questa scelta non va implementata come sola modifica YAML. Il progetto usa oggi accumuli su finestre di 8 ore e la validazione rifiuta uno slot a mezzanotte, perche una finestra centrata su 00:00 uscirebbe dal giorno. La variante a 6 ore richiede quindi:

1. definizione esplicita di accumuli coerenti con gli intervalli di 6 ore;
2. download o ricostruzione dei dati agli istanti 00/06/12/18;
3. nuova ingestione Zarr e ricostruzione del catalogo/fold;
4. nuova configurazione sperimentale, incompatibile con i checkpoint correnti;
5. confronto controllato fra 21 stati attuali e 28 stati regolari su sette giorni.

La scelta di non passare subito a 24 stati al giorno resta intenzionale: prima si misura se la cadenza uniforme di 6 ore aggiunge segnale utile senza moltiplicare drasticamente memoria, I/O e ridondanza temporale.


### Variante temporale 00/06/12/18: lavoro rimasto

La cadenza futura desiderata e quattro stati regolari al giorno, inclusa mezzanotte, per sette giorni: 28 stati input. Non e possibile ottenerla lanciando l ingestion attuale: l ingester usa solo gli orari presenti nei GRIB e i GRIB scaricati finora contengono `06/12/18`.

Prima della nuova ingestion servono, nell ordine:

1. una configurazione sperimentale separata, con nuovo Zarr, nuove tabelle e nuova cartella modelli;
2. una definizione coerente di accumuli su sei ore: gli accumuli attuali hanno finestra di otto ore e la validazione rifiuta 00:00;
3. download dei dati per `00/06/12/18`, senza modificare lo store usato dalle run attive;
4. ingestion nel nuovo store e ricostruzione del catalogo/fold;
5. ablation controllata fra 21 stati attuali e 28 stati regolari.


### Prossimi passi aggiornati

1. Eseguire e verificare la valutazione di F sul test del fold 13; B e F baseline sono completate.
2. Valutare separatamente B e F sul fold 13 contro la persistenza del medesimo test split.
3. Confrontare F e B su t2m, pioggia, neve, vento, pressione, umidita, campi in quota, calibrazione e costo.
4. Solo dopo la fine di B e F, sistemare la loss sulla base degli output completi: priorita a neve/snow_fraction, pesi e soglie, senza introdurre vincoli non supportati dai dati.
5. Validare ogni modifica con un ablation controllata a parita di seed, fold e budget, partendo da `F base`.
6. Implementare il multithreading per accelerare download e data loading, verificando memoria, I/O e riproducibilita.
7. Solo dopo, progettare la variante dati a quattro orari giornalieri come esperimento separato.

## Affidabilita e valutazione

### Run riprendibili

Salvare checkpoint `latest` e `best` a ogni epoca, con resume automatico dopo crash o interruzione.

### Integrita del download

Creare un manifest delle richieste completate e verificare dimensione o checksum, mesi mancanti, duplicati e continuita temporale prima dell ingestion.

### Report di valutazione automatico

Generare JSON e grafici con metriche per target, lead time, persistenza, neve, calibrazione e costo computazionale.

## Stato operativo - 22 agosto 2026

- Backfill storico principale ancora attivo; il progresso osservato e arrivato al 2003.
- Download storico `sp` e `tcwv` ripreso dopo un arresto silenzioso: riusa i mesi completi e prosegue dal primo mese mancante dopo 2008-11.
- Feed realtime completo fino alla frontiera ERA5 pubblicata del 2026-08-16. Il download e la ingestione sono conclusi; i fold non vengono prodotti perche 138 slot non bastano con gap 30.
- Prima di creare `raw_g_full`, verificare spazio libero e costo della duplicazione: al controllo odierno restano 64.8 GB su C:. Non cancellare raw sorgenti senza una validazione riproducibile e una decisione esplicita.

### Sequenza immediata per G

1. Lasciare terminare i due backfill storici e controllare log, processi, file parziali e spazio libero.
2. Dopo il backfill corrente, scaricare il raw G dedicato a 00/06/12/18 e verificare manifest, continuita e spazio libero.
3. Estendere e testare prima l ingestione delle cumulate su finestre retrospettive di sei ore a cavallo di giorno e mese.
4. Ingerire `era5_slots_g_full.zarr`, costruire catalogo e fold, fissare il fold scelto e verificare le finestre con `train_model.py --list`.
5. Avviare la baseline G a 40 epoche solo dopo i gate dati; valutare prima di una sola ablation successiva.

### G: cadenza uniforme e fold

1. Prima di lanciare G, scegliere e fissare esplicitamente il fold rolling dopo il catalogo storico completo; non affidarsi a un default implicito.
2. G deve usare quattro slot uniformi al giorno: 00Z, 06Z, 12Z e 18Z. Usare 28 slot di input e 12 slot di output per mantenere rispettivamente sette e tre giorni.
3. Le cumulate devono essere ridefinite come intervalli retrospettivi di sei ore, con test su cambio di giorno, cambio mese, anno bisestile, continuita degli slot e unita ERA5.
4. Il backfill in corso a tre orari resta valido per B e F, ma non e sufficiente per G a quattro orari. Quando termina, scaricare un raw G dedicato con istantanee e livelli di pressione anche a 00Z e cumulate orarie necessarie ai sei ore.
5. Solo dopo il nuovo download a quattro orari, estendere e validare l ingestione delle cumulate a cavallo di giorno e mese, creare il nuovo raw G, ingerire lo Zarr e rifare catalogo e fold.
6. Non riutilizzare per G il raw assemblato a tre orari: non contiene lo stato a 00Z e renderebbe la cadenza nuovamente irregolare.

### Decisione G: geometria solare

Le feature deterministiche declinazione solare, coseno dello zenith e insolazione TOA entrano direttamente nella prima baseline G. Non richiedono un download ERA5 e non sono soggette a leakage futuro, ma l attivazione resta subordinata ai test astronomici di correttezza su riferimento NOAA, giorno notte, solstizi, equinozi e poli.
Aggiornare il conteggio dei canali G e validare forward, backward, layout e checkpoint come nuova architettura di input: i checkpoint B e F restano incompatibili.

### Esperimento futuro: orizzonte 20 giorni -> 10 giorni

Dopo la baseline G e i gate sui dati a cadenza uniforme, provare una configurazione separata che riceva 20 giorni di storia e predica 10 giorni futuri. Con la cadenza `00/06/12/18` equivale a 80 slot di input e 40 slot di output.

Prima del lancio: verificare memoria, costo, layout di output, catalogo e fold; mantenere configurazione, cartella modelli e checkpoint separati dalla baseline G.

### Postilla post-progetto: risoluzione spaziale

A progetto terminato, valutare se abbia senso sperimentare una risoluzione spaziale superiore. La griglia ERA5 corrente a 0.25 gradi e gia vicina alla risoluzione fisica HRES di circa 31 km: richiedere una griglia CDS piu fitta produrrebbe solo interpolazione, non nuovo segnale.

Se il costo e giustificato, confrontare in un esperimento separato ERA5-Land per le sole variabili terrestri, CERRA per la rianalisi europea ad alta risoluzione e prodotti satellitari per la copertura nuvolosa. Non sostituire ERA5 nel progetto corrente senza verificare copertura temporale, variabili disponibili, coerenza multi-variata, storage e beneficio misurabile.

### Esito indagine D-4 e ritardo ERA5 - 22 agosto 2026

- Il catalogo CDS ha dichiarato ERA5 disponibile fino al 2026-08-16; lo store realtime termina al 2026-08-15. Il giorno 2026-08-16 e recuperabile con il refresh esplicito che estende time.end, riscarica il mese parziale e lo re-ingesta.
- I giorni successivi non sono persi: non sono ancora pubblicati da ERA5/ERA5T. Non vanno inventati ne fusi nelle label; il refresh li recupera quando la frontiera CDS avanza.
- Decisione: escludere IFS come bridge. Nessuna previsione operativa va mascherata da ERA5 o usata per riempire label e storia del modello corrente.
- Pista ESA/EUMETSAT da valutare: Meteosat MSG/MTG e prodotti NWC SAF. Il full disc MSG arriva ogni 15 minuti e il rapid scan europeo ogni 5 minuti; i prodotti cloud derivati possono coprire in near-real-time la sola componente nuvolosa. Creare prima un prototipo separato con flag di provenienza, griglia, latenza, maschere e confronto retrospettivo contro ERA5 tcc.
- Sentinel-3 NRT Copernicus conserva prodotti per circa un anno, ma osserva a strisce e misura soprattutto superficie/oceano: non fornisce copertura spaziotemporale completa ne sostituisce tutte le variabili ERA5. Non esiste al momento un singolo feed ESA/Copernicus che riempia l intero stato ERA5 nel gap.

### Esperimento Meteosat per il modello a 10 giorni

Quando si proverÃ  il modello con 20 giorni di input e 10 giorni di output, valutare un esperimento separato con Meteosat MSG/MTG e prodotti cloud NWC SAF come integrazione operativa per la sola nuvolositÃ .

Gate obbligatori: accesso ufficiale EUMETSAT, archivio continuo dei prodotti, conversione da cloud mask/probabilita a frazione sulla griglia ERA5, confronto retrospettivo con tcc ERA5 quando pubblicato, misura del beneficio sul modello a 10 giorni. Non usare il prodotto per sostituire temperatura, vento, pressione o label ERA5.

### Indagine progetti open e analisi operative

I progetti open globali non riempiono il gap da satelliti grezzi: FourCastNet usa ERA5; GraphCast/WeatherNext operativo e Pangu operativo usano analisi iniziali ECMWF HRES; Aurora supporta HRES T0 e GFS T0; NVIDIA Earth2Studio espone workflow con GFS, IFS e modelli AI.

Candidato da valutare senza adottarlo: NOAA GFS Analysis (ANL) ufficiale. NOAA pubblica analisi e forecast globali a 0.25 gradi e mantiene una finestra corrente di circa 30 giorni, quindi il D-4 e recuperabile. Per le variabili di stato usare solo ANL/T0; per le cumulate verificare forecast brevi e finestre. Conservare sempre provenance, init time e lead time separati da ERA5.

Secondo candidato di ricerca: NASA GEOS-FP, analisi e forecast near-real-time del GMAO. Verificare prima accesso, latenza, campi completi, finestra storica e licenza. Nessuna delle due fonti entra nel progetto corrente senza benchmark retrospettivo ERA5 vs analisi operativa.

### Priorita gap operativo per il modello a 10 giorni

1. Baseline: usare il modello a 10 giorni con storia ERA5 verificata fino alla frontiera e misurare il costo dei lead che attraversano il ritardo.
2. Primo candidato da esplorare: NOAA GFS Analysis (ANL/T0) a 0.25 gradi, store separato e benchmark retrospettivo contro ERA5 per variabile e lead.
3. Secondo candidato da esplorare: NASA GEOS-FP near-real-time, solo dopo il benchmark GFS oppure se GFS non copre bene campi o latenza richiesti.

### Meteosat storico per il training

MSG osserva dal 2002 e EUMETSAT espone un archivio storico di immagini Meteosat; la copertura temporale e quindi potenzialmente compatibile con il periodo del progetto. Prima di includere Meteosat nel training verificare l accesso bulk ufficiale ai prodotti L1 e cloud, licenza/account, copertura effettiva del prodotto scelto, continuita MSG-MTG e disponibilita di cloud mask/probabilita machine-readable. Il viewer storico non basta per il training.

Se il gate storico passa, costruire un dataset cloud separato 2002-oggi, aggregato alla griglia ERA5 e calibrato su una finestra di overlap contro tcc ERA5. Usarlo solo come feature aggiuntiva nell ablation del modello a 10 giorni.

### GlobalNet su dataset EUMETSAT sotto un ora

- [ ] Sviluppare e valutare una variante GlobalNet sui dataset EUMETSAT disponibili con latenza inferiore a un ora, mantenendo una pipeline e una validazione separate da ERA5. Verificare copertura, variabili, griglia, licensing, disponibilita storica e confronto retrospettivo contro ERA5 prima di usarla operativamente.

### Roadmap modello operativo oltre il gap ERA5

Obiettivo: completare prima il percorso ERA5 e G; poi costruire un modello separato per nowcasting 0-6 ore con fonti pubblicate in quasi real-time. Non dichiarare che il satellite sostituisce lo stato atmosferico completo.

1. Baseline affidabile: finire download, ingest e training G su ERA5; usare questo modello come riferimento offline e come encoder o architettura di partenza.

2. Fonte prioritaria EUMETSAT GEO: SEVIRI storico e FCI MTG corrente. Usare radiance IR e water-vapour anche di notte, cloud mask, cloud type, cloud-top temperature-height e microfisica. Validare copertura del dominio, licenza NRT, latenza reale, retention e continuita SEVIRI-FCI.

3. Prodotti NWC SAF GEO da valutare in sequenza: precipitating clouds, convective rainfall rate, rapid developing thunderstorms, convection initiation, total e layer precipitable water, stability imagery, high-resolution winds e traiettorie. NWC SAF distribuisce software per produrli near-real-time: serve un feed L1 NRT EUMETSAT e una pipeline dedicata.

4. Lightning Imager MTG: aggiungere flash e accumuli come segnale di convezione severa. EUMETSAT indica accumuli grigliati a 30 secondi e timeliness 120 secondi con obiettivo 60. Storico breve: usare solo in un ramo recente o per fine-tuning.

5. Fonti europee successive: compositi radar OPERA e radar nazionali per pioggia 0-2 ore, poi osservazioni Metop NRT come ASCAT e IASI/MHS/AMSU. Radar e swath richiedono mask di copertura, eta del dato e verifica di accesso/licenza.

6. Fonti meno preferibili solo se serve: Sentinel e altri feed non continui, fonti web o provider esterni. Non mescolare sorgenti senza provenance, schema e validazione retrospettiva.

Architettura proposta: modello separato GlobalNet-NRT con encoder dello stato disponibile e encoder satellite degli ultimi 60-120 minuti; fusione solo allo stato iniziale; output prioritario 0-6 ore per nubi, precipitazione, convezione, vento superficiale e radiazione. Per 1-10 giorni il satellite resta una correzione iniziale, non il sostituto dello stato globale.

Gate obbligatori: replay storico con la reale publication time, nessun look-ahead, canali availability_mask e source_age_minutes, source e offset temporale nel manifest, benchmark contro persistence, optical-flow/radar nowcast e baseline ERA5, ablation per ogni fonte.

### Gap Cloud Mask da colmare dopo il training

- [ ] Dopo aver ottenuto un buon score dal modello allenato, colmare il gap Cloud Mask del 2009-08-15 12Z senza osservazione disponibile entro sei ore. Usare una previsione del modello o una ricostruzione esplicitamente marcata come imputata; non lasciare buchi nel dataset operativo e conservare provenance, confidence e quality mask.

### Gate ingestione finale G a quattro slot

- [ ] Non avviare una ingestione completa con storico.yaml o download_g_00z.yaml separatamente: produrrebbero store incompatibili rispettivamente a 3 slot e solo 00Z.

- [ ] Prima del training G finale, costruire una pipeline canonica a quattro slot che combini 06/12/18 da raw, 00Z da raw_g_00z e sp/tcwv dalla fonte dedicata senza duplicare tutti i GRIB sul disco.

- [ ] Eseguire prima un dry-run e una ingestione di un solo mese, verificando 00/06/12/18, le 15 variabili dinamiche, statici, accumuli e catalogo; solo dopo ingerire a ondate e liberare i GRIB gia trasformati.
- [ ] Gate spazio: con raw=178.88 GB mantenuti e 77.41 GB liberi, uno Zarr finale a 4 slot stimato in circa 85 GB non entra con margine. Prima della ingestione completa servono circa 25-30 GB aggiuntivi per lasciare un margine operativo, oppure uno spostamento/cancellazione controllata dei raw gia validati dopo ogni ondata.

### Rassegna tecnica: DeepSeek v4.1 e Ornith 1.5

- [ ] Leggere i paper ufficiali di DeepSeek v4.1 e Ornith 1.5 partendo dalle fonti primarie (paper, repository, model card). Non fidarsi di riassunti secondari.

- [ ] Estrarre solo le tecniche trasferibili a un modello meteo denso su griglia: schema di attenzione e contesto lungo, normalizzazione, stabilita numerica in bassa precisione, scheduling e ottimizzatore, routing o sparsita, efficienza di training e inferenza, checkpointing e parallelismo.

- [ ] Per ogni tecnica candidata scrivere: cosa promette, quale vincolo del nostro progetto risolve, costo di implementazione, rischio di regressione. Scartare quelle legate a testo o tokenizzazione senza analogo fisico.

- [ ] Adottare solo dopo ablation controllata a parita di seed, fold e budget contro il baseline G, e solo una tecnica per volta.

- [ ] Verificare licenza e compatibilita di eventuali implementazioni di riferimento prima di introdurre nuove dipendenze.

### Lacune note della pipeline a quattro slot - 17 settembre 2026

- [x] Risolto il 17 settembre 2026 con scripts/finalize_g4.py: ricalcola le statistiche leggendo lo Zarr, poi costruisce catalogo, fold e tabella variabili sui mesi effettivamente scritti. Da eseguire solo dopo l ultima tranche.

- [x] Risolto il 17 settembre 2026: stage_ingest_g4.py scrive tables_g_4slot/slot_stats_parts/slot_stats_INIZIO_FINE.parquet, uno per tranche. Il file canonico lo riscrive finalize_g4.py dallo store. I controlli persi per 2017-2026/07 vengono recuperati dal ricalcolo.

- [ ] 2026-08 resta non ingerito: i GRIB sp/tcwv coprono piu istanti degli altri e cfgrib scarta le due variabili. Sono 44 slot su 35956. Decidere se filtrare i messaggi GRIB per data nello staging oppure accettarli come non utilizzabili nel catalogo.

- [ ] Dopo la cancellazione dei GRIB 2017-2026/07 lo Zarr e l unica copia di quei dati, su un solo disco senza backup. Sono riscaricabili dal CDS in circa quattro ore per anno. Deciso il 17 settembre 2026: copia con scp -r su C:/dev/deep-weather-forecasting del portatile (293 GB liberi, fuori da OneDrive) subito dopo finalize_g4.py, a ingestione ferma. Escludere .venv.

- [ ] Hardware misurato: remoto i5-1135G7 4 core / 8 thread, 15.8 GB RAM; portatile Ultra 7 165H 16 core / 22 thread, 31.4 GB RAM. Valutare di ingerire sul remoto e addestrare sulla macchina piu capace.

- [ ] Velocita di ingestione misurata il 17 settembre 2026: circa 34 secondi al mese, quindi circa 34 minuti per tranche da 60 mesi.

### Next step dai paper - 17 settembre 2026

Derivati da WeatherNext 3 (arXiv 2609.03582), DeepSeek-V4 (arXiv 2606.19348) e
Ornith-1.5. Dettaglio e fonti in agent/research/2026-09-17_rassegna_wn3_deepseek_ornith.md.
Regola: una tecnica per volta, a parita di seed, fold e budget, contro il baseline G.
Distinzione da mantenere: adottiamo le scoperte empiriche, non l architettura altrui.

Blocco A - prima del training G, costo quasi nullo

- [ ] A1 Clipping delle variabili limitate a ogni passo, prima del reinserimento autoregressivo: tcc in [0,1]; tp, sf, sd, q700, tcwv non negative. Accettazione: nessun valore fuori dominio dopo 12 passi su 20 casi campione.

- [ ] A2 Input dropout per modalita in training: sorgente satellite mascherata come non disponibile con probabilita 0.9, parziale 0.02, completa 0.08. Accettazione: skill entro l uno per cento con e senza la modalita presente.

- [ ] A3 Mean-masking per i periodi in cui la modalita non esiste: canali cloud mask riempiti con la media del training set per 2002-2008 e per lo slot mancante del 2009-08-15 12Z. Accettazione: nessun NaN propagato e nessuno slot marcato inutilizzabile per sola assenza di satellite.

- [ ] A4 Canali espliciti availability_mask e source_age_minutes. Gia previsti nella roadmap NRT, ora sono prerequisito di A2 e A3.

- [ ] A5 Target residuale rispetto all ultimo frame di input, con normalizzazione a media zero e varianza unitaria su input e target. Accettazione: confronto della loss contro il target assoluto sullo stesso fold.

- [ ] A6 Determinismo: seed fissi, flag deterministici di PyTorch, iperparametri registrati nel manifest del run. Accettazione: due run identici danno la stessa loss al passo 100. Serve a diagnosticare i loss spike invece di subirli.

Blocco B - ablation architetturali, una per volta

- [ ] B1 Ottimizzatore Muon sui pesi matriciali, AdamW mantenuto per embedding, normalizzazioni, bias e testa di output. Riscalare la RMS dell update per riusare il learning rate di AdamW. Accettazione: stessa loss del baseline in meno step, senza spike.

- [ ] B2 Stabilizzatori numerici: RMSNorm su query e chiavi prima dell attenzione, clamping di SwiGLU, attention sink. Accettazione: nessuna regressione di skill e varianza dei logit ridotta.

- [ ] B3 Finestra di input, ablation a tre vie: 21 slot, 28 slot, e schema WN3 con stato corto e contesto osservativo lungo. windows.input_slots va deciso con i dati, non a priori.

- [ ] B4 Curriculum di risoluzione: pretraining a 1 grado poi rifinitura a 0.25. Richiede uno store ridotto. Accettazione: tempo totale per raggiungere la skill del baseline inferiore a quello del training diretto.

- [ ] B5 Finetuning autoregressivo progressivo, da 2 a 4 a 8 passi. Accettazione: degrado del rollout lungo ridotto rispetto al training a passo singolo.

- [ ] B6 Muon head-wise: suddividere i pesi di query e chiavi per testa prima dell update, cosi ogni testa ha il proprio precondizionatore. Da provare nella stessa ablation di B1, costo quasi nullo. Prerequisito: verificare la compatibilita di Muon con i layer convoluzionali, dato che DeepSeek ha dovuto sostituire una convoluzione con una proiezione lineare proprio per questo.

- [ ] B7 Sinkhorn balancing al posto di Adam sulle matrici grandi: momento piu bilanciamento riga-colonna della RMS, con il solo buffer di momento invece dei due stati di Adam. Motivazione principale per noi: risparmio di memoria sui 15.8 GB del remoto, non velocita. Accettazione: stessa loss del baseline con picco di RAM inferiore.

Blocco C - passaggio alla previsione probabilistica

- [ ] C1 Loss CRPS marginale per variabile, livello, posizione e passo, con rumore iniettato nelle normalizzazioni condizionali e due campioni per passo. Accettazione: CRPS migliore della baseline deterministica valutata come ensemble degenere.

- [ ] C2 Componente CRPS globalmente poolata, peso 0.3 rispetto al peso base della variabile, solo per tp e tcc. Accettazione: bias per singolo membro ridotto. Non applicarla a target sparsi.

- [ ] C3 Epistemic dropout: maschera condivisa fra i membri in training, indipendente per membro e per passo in inferenza. Accettazione: spread-skill ratio piu vicino a 1 con due soli seed.

- [ ] C4 Diagnostica artefatti: ispezionare i singoli membri, non solo media e mediana, cercando pattern legati alla struttura della griglia e discontinuita ai confini dei passi esterni.

Blocco D - secondo modello NRT, correzioni alla roadmap

- [ ] D1 Valutazione aggiustata per latenza come gate obbligatorio: confronto contro lo stesso modello vincolato a 00/06/12/18, con lead time misurato dalla disponibilita operativa reale e latenza dichiarata. Senza questo il vantaggio di freschezza resta invisibile.

- [ ] D2 Predire i canali satellite in modo autoregressivo e non solo ingerirli al passo zero, altrimenti l informazione si esaurisce subito nel rollout. Corregge l ipotesi precedente del satellite come sola correzione dello stato iniziale.

- [ ] D3 Non ottimizzare le scadenze che la latenza rende inutilizzabili. Documentare la latenza assunta accanto a ogni metrica.

- [ ] D4 Encoder separati per risoluzione nativa: valutare una soluzione su griglia regolare invece della mesh icosaedrica. Il nostro dominio e un rettangolo fra 10N e 75N e non ha la singolarita polare che in WN3 motiva la mesh. Non importare la soluzione a un problema che non abbiamo.

Blocco E - da leggere prima di decidere

- [x] E1 Chiusa il 17 settembre 2026. Report estratto con pypdf e letto: CSA2, Engram, DSpark, FP4 KV cache e CED sono tutte tecniche di efficienza per contesti lunghi e decoding di token, non trasferibili. Dettaglio in agent/research/2026-09-17_rassegna_wn3_deepseek_ornith.md sezione 7. Dalla lettura sono emerse invece B6 e B7.

- [ ] E2 Paper mHC arXiv 2512.24880: valutare l overhead reale su reti piccole prima di considerarne l adozione.

- [ ] E3 Curriculum per difficolta ispirato a Ornith: solo dopo che il baseline e stabile, con pesi di campionamento e non filtro duro, verificando CRPS e affidabilita e non solo RMSE. Rischio concreto di rompere la calibrazione climatologica.

## 2026-09-17 - Dataset completo, ATLAS, trasferimento

### Stato raggiunto

- Ingestione a quattro slot completa: 295 mesi, 2002-01 .. 2026-07.
- Finalizzazione eseguita in 1144 s: `slot_stats.parquet` canonico ricostruito dallo
  store, piu` `slots.parquet`, `folds.parquet`, `variables.parquet`.
- 35.912 slot utilizzabili su 35.956. I 44 esclusi sono agosto 2026, coerenti con la
  rinuncia decisa a monte (GRIB sp/tcwv con 65 tempi invece di 48).
- 95 fold; il 94 ha 35.131 finestre di addestramento, 211 di validazione, 331 di test.
  Attenzione: le finestre condividono 21 slot su 22, i giorni indipendenti sono ~9.000.
- ATLAS implementato e testato (23 test): piramide a U su griglia rettangolare, finestre
  spostate ad alta risoluzione, attenzione densa al collo di bottiglia, fusione per somma
  di latenti, CRPS fair a due membri, Muon con ortogonalizzazione per testa.
- Riproiettore SEVIRI -> ERA5 validato: correlazione 0,95 con la maschera terra/mare sulle
  coste, con picco netto a traslazione nulla. Prima della correzione del segno di
  scansione era 0,13.
- Costruzione delle maschere sulla griglia ERA5 avviata (25.743 archivi, ~2h15).

### Insidie trovate nei dati, da non dimenticare

- I `.grb` dentro gli zip EUMETSAT hanno un prefisso di 272 byte solo in certe epoche:
  l'inizio del messaggio va cercato, non assunto a offset zero.
- `dy` non e` costante nell'archivio (3568 nel 2009, 3610 dal 2013): il passo angolare del
  GRIB non e` affidabile, si usa il nominale SEVIRI di 83,84 microradianti.
- Una cella ERA5 contiene ~31 pixel SEVIRI: l'ingresso corretto sono le frazioni di
  classe, non la classe del pixel piu` vicino.
- Il satellite esiste solo dal 2009: per il 28% del record va gestita l'assenza di
  modalita`, distinta dalla classe "nessun dato".

### T1 - Trasferimento su PC locale (priorita` corrente)

- [ ] T1.1 Attendere la fine di `DWF_Maschere` e verificarne l'esito.
- [ ] T1.2 Verificare e cancellare i GRIB 2002-2011 con
      `scripts/verifica_e_cancella_grib.py --start 2002-01 --end 2011-12`, prima a vuoto
      poi con `--cancella`. Dimezza cio` che c'e` da trasferire.
- [ ] T1.3 Misurare davvero dimensione e numero di file di ogni cartella da portare, invece
      di fidarsi delle stime (~93 GB per lo store, ignoto per il resto).
- [ ] T1.4 Scegliere il metodo di trasferimento. La rete cade ogni pochi minuti: serve
      qualcosa di ripartibile. Robocopy su condivisione SMB riprende da dove si e`
      interrotto, scp ricorsivo no. Valutare anche la copia per cartelle separate.
- [ ] T1.5 Escludere `.venv`, da ricreare in locale, e i GRIB gia` ingeriti.
- [ ] T1.6 Destinazione `C:\dev\deep-weather-forecasting`, fuori da OneDrive: la
      sincronizzazione cloud su ~100 GB sarebbe un problema.
- [ ] T1.7 Verificare la copia: conteggio file, dimensioni, e apertura effettiva dello
      store con lettura di qualche slot. Il conteggio da solo non prova l'integrita`.
- [ ] T1.8 Ricreare l'ambiente virtuale e rieseguire la suite di test in locale.

### T2 - Dataloader (sblocca tutto il resto)

- [ ] T2.1 Dataset che unisce store ERA5, maschere sulla griglia e tabella dei fold.
- [ ] T2.2 Statistiche di normalizzazione calcolate **solo** sulle finestre di
      addestramento del fold scelto, mai sull'intero record.
- [ ] T2.3 Assenza di satellite distinta dallo zero: prima del 2009 non e` "cielo sereno".
- [ ] T2.4 Test contro la fuga di informazione: nessuno slot di uscita puo` comparire fra
      gli ingressi, e i blocchi di validazione e test devono restare separati dal gap.
- [ ] T2.5 Misurare il tempo di caricamento per campione: se domina sul calcolo, il
      modello non conta.

### T3 - Addestramento e confronto

- [ ] T3.1 Ciclo di addestramento per ATLAS con curriculum di risoluzione e allungamento
      progressivo del rollout.
- [ ] T3.2 Addestrare il baseline G sul fold 94.
- [ ] T3.3 Confronto a parita` di fold, semi e budget. Nessuna affermazione di
      miglioramento prima di questo.
- [ ] T3.4 Ablazioni controllate: con e senza satellite, Muon contro AdamW, finestra di
      ingresso 21 contro 28.

### T4 - Tempo reale

- [ ] T4.1 Validazione con latenza: usare il tempo di pubblicazione reale, non quello
      nominale.
- [ ] T4.2 Pesare la fiducia satellitare con l'angolo di vista: ai bordi del dominio la
      parallasse delle nuvole sposta di decine di chilometri.
- [ ] T4.3 Baseline operativi: persistenza e nowcast da flusso ottico.

## 2026-09-18 - Misure su PC locale, decisioni conseguenti

Trasferimento concluso e verificato: 140.929 file, 111,274 GB, e soprattutto le
statistiche per slot ricalcolate in locale coincidono con `slot_stats.parquet` prodotto
sulla macchina di origine, con scarto massimo 0,000e+00 su tutte e 15 le variabili.
Ambiente ricostruito in `.venv-local` (Python 3.12.14, torch 2.13.0+cpu), lasciando
intatto il `.venv` originale perche' la copia resti ripristinabile.

### Misure, non stime

Caricamento di un campione con 21 slot di ingresso e 9 di uscita, 15 variabili su
261x401, piu' satellite e statiche:

- dimensione reale **197 MB**, non 47 come avevo scritto: il conto era sbagliato
- accesso casuale 851 ms, sequenziale 600 ms, cioe' ~232 MB/s, la banda del disco
- un'epoca da 35.131 campioni leggerebbe 6,9 TB per uno store da 93 GB: ogni slot viene
  riletto una trentina di volte perche' finestre consecutive ne condividono 20 su 21

Passo di addestramento di ATLAS sulla stessa griglia, CPU a 16 thread, lotto 1:

| taglia | parametri | avanti | indietro | aggiorn. Muon | aggiorn. AdamW |
|---|---|---|---|---|---|
| minima | 9,46 M | 331 ms | 482 ms | 586 ms | 36 ms |
| piccola | 21,98 M | 547 ms | 925 ms | 1638 ms | 67 ms |
| media | 64,01 M | 1120 ms | 2125 ms | 5078 ms | - |

### Decisioni che ne discendono

- [x] D1 Il caricamento **non e'** il collo di bottiglia: 851 ms contro 848-3111 ms di
      passo. Con processi di caricamento in parallelo si nasconde dietro il calcolo.
      L'allarme sul dataloader era prematuro.
- [x] D2 **AdamW come predefinito, Muon accantonato.** Costa 16-24 volte di piu' in
      aggiornamento e raddoppia il passo: per valerne la pena dovrebbe dimezzare il
      numero di passi necessari, cosa non dimostrata. Riconsiderarlo solo con una GPU.
- [ ] D3 Taglia del modello: con ~9.000 giorni indipendenti, 64 M parametri sono fuori
      scala. Partire dalla taglia minima (9,46 M) e crescere solo se la validazione lo
      giustifica.

### D4 - Rientrare nell'infrastruttura esistente (prioritario)

`src/dwf/data/dataset.py` esiste da prima e risolve gia' il problema
dell'ammortizzazione della lettura: `ZarrWindowReader` con cache, `WeatherWindowDataset`
con ritagli, `WindowBatchSampler` che mette piu' ritagli della stessa finestra nello
stesso lotto. La scelta e' guidata da una misura documentata: leggere un ritaglio costa
quanto leggere il dominio intero, 0,215 s contro 0,230 s, perche' i chunk coprono tutto
lo spazio. Gestisce inoltre holdout, impronte dei dati, riferimenti diurni e pesi
spaziali, che il mio `src/dwf/atlas/dataset.py` non fa.

- [ ] D4.1 Sostituire `src/dwf/atlas/dataset.py` con un adattatore sopra
      `WeatherWindowDataset`, tenendo solo la lettura satellitare e i test contro la
      fuga di informazione, che sono la parte nuova e utile.
- [ ] D4.2 Estendere `InputLayout` con i canali satellitari invece di creare un percorso
      parallelo.
- [ ] D4.3 Rendere ATLAS un'architettura selezionabile accanto a `global`, cosi' che
      usi lo stesso ciclo di addestramento e la stessa valutazione di G.
      **Senza questo il confronto fra ATLAS e G non e' a parita' di condizioni**, ed e'
      l'unica ragione per cui il progetto esiste.

## 2026-09-22 - Verifica della letteratura: cosa e' gia' stato deciso e cosa no

Otto riferimenti letti direttamente su arXiv, identificativi tutti corretti.

### Confermato

- **Swin** (arXiv:2103.14030): attenzione limitata a finestre locali non sovrapposte
  "permettendo al contempo la connessione fra finestre", complessita' lineare nella
  dimensione dell'immagine. Conferma che il difetto dello shift che abbiamo corretto in
  `AtlasNet` non era un dettaglio: la connessione fra finestre **e'** lo scopo dello schema.
- **MaxViT** (arXiv:2204.01697, ECCV 2022): "attenzione locale a blocchi e globale
  dilatata", complessita' lineare. E' la tesi di H, gia' pubblicata.
- **SFNO** (arXiv:2306.03838): dipendenze a lungo raggio modellate "imparando convoluzioni
  globali in modo computazionalmente efficiente". Globalita' si', attenzione densa no.
- **FuXi**: SwinV2 a 0,25 gradi, migliore di GraphCast sulle lunghe scadenze.

### Da non dare per verificato

Che Pangu-Weather e Aurora usino finestre stile Swin **non e' confermato** dalle fonti
lette. Gli abstract parlano di "3D Earth-Specific Transformer" e di modello fondazionale
senza specificare il meccanismo. Va verificato nel corpo dei paper prima di citarlo.

### Il contresempio: Stormer (arXiv:2312.03876, NeurIPS 2024)

Apre accusando il campo di quello che sembrava consenso: "i metodi esistenti spesso
impiegano architetture altamente personalizzate con studi di ablazione minimi... non e'
chiaro quali siano i vantaggi del 3D Earth-Specific Transformer rispetto a un Transformer
standard". Poi parte da un **ViT standard**, cioe' attenzione globale densa sui patch, la
famiglia di G, e supera Pangu e GraphCast oltre i 7 giorni con **190 volte meno dati** e
ordini di grandezza meno GPU.

I tre ingredienti che identifica come decisivi **non sono architetturali**:

1. incorporamento specifico per il meteo: tokenizzazione per variabile piu' aggregazione
   via cross-attention con query appresa;
2. obiettivo a intervalli casuali: il modello impara a 6, 12 e 24 ore, e in inferenza si
   mediano combinazioni diverse che sommano alla scadenza voluta;
3. perdita pesata per pressione.

In piu' abla **predire la differenza contro predire lo stato assoluto**, e la differenza
vince in modo consistente.

### La scoperta che ci riguarda di piu': siamo nel regime di Stormer, non di Pangu

Pangu e GraphCast evitano l'attenzione globale densa perche' lavorano su 721x1440 punti.
Noi siamo su un dominio regionale 261x401. Stormer gira attenzione globale piena su
**circa 8.200 token** e funziona; G2 a patch 4 ne ha **6.666**, G a patch 8 ne aveva 1.683.

L'argomento "il globale non scala" **non si applica al nostro caso**. Il confronto G contro
H e' quindi piu' aperto di quanto la letteratura sui modelli globali suggerisca.

### Stato dell'arte

Stormer e' del dicembre 2023, rivisto nell'ottobre 2024. Su WeatherBench 2 compare
nell'elenco dei partecipanti seguito da modelli piu' recenti: Excarta HEAL-ViT,
ArchesWeather, Baguan, WeatherMesh 4, Aurora, FGN, Tianji. **Non e' piu' lo stato
dell'arte.** Resta interessante per il metodo, non per il punteggio: e' l'unico che abbia
ablato seriamente cosa conti, ed e' il modello di riferimento per chi ha poco calcolo.

### Passi successivi

- [ ] Misurare il tempo per epoca di G2 a patch 4, a H spenta, prima di impegnare la corsa.
- [ ] Sbloccare `EXPECTED_PARAMETERS` nel preflight, che indicizza per architettura e
      rifiuta G2.
- [ ] Una epoca di G sotto Prestazioni ottimali, per avere i tre minimi sullo stesso piano
      energetico. Il minimo attuale di G, 2.273 s, e' stato misurato sotto Bilanciato.
- [ ] Valutare le tre leve di Stormer sul vincitore, in ordine di rapporto fra resa e
      costo: predire la differenza invece dello stato, perdita pesata, intervalli casuali.
      Sono cambi di ricetta, non di architettura, e nel loro studio hanno reso piu' della
      scelta architetturale.
- [ ] Leggere almeno uno fra Baguan, WeatherMesh 4 e Tianji, che sono posteriori e
      lavorano a 0,25 gradi come noi.

## 2026-09-22 - Dopo H e G2: valutazione e dati in tempo reale

### Prerequisito: la valutazione su test non e' mai stata fatta

G ha concluso 40 epoche, H ne ha fatte 28, e di nessuno dei due sappiamo quanto valga in
assoluto. Sappiamo solo che H batte G. Il fold 94 ha 331 finestre di test mai toccate.

- [ ] Valutare G e H sul test del fold 94, con errore separato per scadenza da +6 a +54 ore
      e non aggregato: e' l'unico modo per vedere dove il modello cede.
- [ ] Confrontare con persistenza diurna e climatologia. Senza baseline un errore di
      1,12 gradi non significa niente.
- [ ] Riportare anche nuvolosita' e precipitazione, che hanno teste diverse e possono
      comportarsi in modo opposto alla temperatura.

Non costa addestramento e sblocca ogni decisione successiva, compresa quella sul valore
del confronto architetturale.

### Esperimento I: archivio operativo ECMWF Open Data

Serve a far girare il modello su dati di oggi invece che su ERA5, che e' pubblicato con
mesi di ritardo. **Codice scritto e non committato**, sul branch
`esperimento-i-archivio-operativo`: `src/dwf/data/operational.py` (245 righe),
`scripts/archivio_operativo.py` (248), `tests/test_operational.py` (110, 6 test verdi).

Misure verificate sul pilota, non stime:

- l'indice di una corsa ha 187 messaggi e contiene **15 variabili su 15**; `z` a 500 hPa
  e' disponibile direttamente, senza conversione da `gh`
- scaricamento per intervalli HTTP Range: **15 messaggi su 15 identici byte a byte** al
  download completo, 8.467.713 byte contro 135.697.784, cioe' **16 volte meno**, 16,4 s
  per corsa
- profondita' dell'archivio: da circa **2024-02-29** a oggi
- le corse 06 e 18 stanno nello stream **`scda`** e portano solo **11 variabili su 15**
  (mancano `tcc`, `sd`, `sf`, `z500`) fino a circa 2026-05-12; da li' passano a `oper`
  con 15 su 15

Decisioni aperte, tutte bloccanti per l'inferenza:

- [ ] **Le 4 variabili mancanti a 06 e 18 prima di maggio 2026.** Opzioni: restringersi al
      periodo completo (~130 giorni, ~520 slot), riempirle dai passi +6h delle corse 00/12
      `oper`, usare solo 00/12 accettando il salto di 12 ore, o rinunciare alle variabili.
- [ ] **Convenzione di accumulo.** ERA5 usa `accum_window_hours: 1`, IFS pubblica cumulato
      a passi di 3 ore e `tp`/`sf` sono zero al passo 0. Va riconciliata prima di qualsiasi
      previsione, altrimenti la pioggia esce sbagliata di un fattore ignoto.
- [ ] **Scostamento ERA5 contro IFS** su almeno 200 istanti comuni, per variabile. Il
      modello e' addestrato su ERA5: senza questa misura non sappiamo se regge su ingressi
      IFS, e il degrado verrebbe attribuito per errore al modello.
- [ ] **Verifica fisica**: griglia 261x401, unita' di misura, ordinamento delle latitudini
      (ERA5 decrescente da 75 a 10), tempi.
- [ ] **Contabilita' spazio**: circa 28,8 GB per due anni e mezzo con i download per
      intervalli.
- [ ] **Prova end to end**: una finestra di 21 slot che termina oggi, data in pasto al
      modello addestrato.
- [ ] Committare il lavoro dell'esperimento I, che al momento esiste solo nel worktree.

### Da riconciliare con una decisione precedente

Nel blocco del 22 agosto c'e' scritto: *"Decisione: escludere IFS come bridge. Nessuna
previsione operativa va mascherata da ERA5 o usata per riempire label e storia del modello
corrente."*

**Resta valida, e l'archivio operativo non la viola**, ma la distinzione va tenuta
esplicita. Li' si parlava di riempire buchi nei dati di addestramento; qui si tratta di
fornire gli ingressi in fase di previsione. Vincoli da rispettare: store separato da quello
ERA5, provenienza dichiarata su ogni slot, e lo scostamento ERA5/IFS misurato e riportato
accanto alla previsione, mai nascosto.

### Nota sulla sezione T4

`T4.1`-`T4.3` precedono questo lavoro. Restano validi come principi, soprattutto la
validazione con il tempo di pubblicazione reale e i baseline operativi, ma non descrivono
l'archivio ECMWF Open Data: vanno letti insieme a questa sezione, non al suo posto.

## Obiettivo finale: previsione a 7 giorni da dati disponibili oggi

Questo e' il punto d'arrivo dichiarato del progetto. Tutto il resto, confronto
architetturale compreso, e' strumentale a questo.

Due requisiti, indipendenti fra loro:

1. **Ingressi disponibili in tempo reale**, o comunque entro 24 ore da adesso. ERA5 esce
   con mesi di ritardo: va bene per addestrare, non per prevedere.
2. **Orizzonte a 7 giorni**, cioe' 28 slot di uscita contro i 9 attuali (+6 a +54 ore).
   Richiede una configurazione e una corsa separate, non un ritocco.

### Le tre strade, dalla piu' facile alla piu' ambiziosa

#### Strada A - Analisi operative gia' pronte (in corso, esperimento I)

IFS Open Data di ECMWF e GFS/GDAS di NOAA pubblicano campi **gia' su griglia**, con le
stesse variabili di ERA5, poche ore dopo l'orario di analisi. Non sono dati grezzi da
satellite: sono il risultato dell'assimilazione fatta da altri, e a noi va benissimo.

- latenza: circa 4-10 ore, quindi ampiamente dentro le 24 ore
- e' **gia' la soluzione di ripiego che l'utente accetta**, ed e' quella su cui esiste
  gia' del codice
- [ ] Censire anche GFS/GDAS come seconda fonte: archivio piu' profondo di IFS Open Data
      (che si ferma a febbraio 2024) e indipendente, utile come ridondanza e come
      misura di incertezza fra due analisi diverse.

#### Strada B - Il "traduttore": da satellite a campi stile ERA5

L'idea e' corretta e ha un nome nel campo: **assimilazione dati appresa**. Un modello
prende osservazioni grezze e produce lo stato iniziale su griglia, che poi il modello
principale usa per prevedere.

Esiste, ed e' fatta da chi ha piu' mezzi di noi:

- **GraphDOP** (ECMWF, arXiv:2412.15687, dicembre 2024): previsioni "apprese e
  inizializzate esclusivamente da osservazioni del sistema Terra", senza mai passare per
  un'analisi. Tre lavori di approfondimento nel 2025 (arXiv:2508.18018, 2510.20416,
  2510.27388).
- **Aardvark Weather** (Cambridge/Turing/Microsoft, arXiv:2404.00411): sistema end to end
  che sostituisce l'intera catena NWP partendo dalle osservazioni grezze.

**L'ostacolo tecnico da capire prima di provarci.** I satelliti non misurano temperatura,
pressione e vento: misurano **radianze**, cioe' quanta energia arriva al sensore a certe
lunghezze d'onda. Ricavare lo stato dell'atmosfera da quelle radianze e' un problema
sottodeterminato: le sole osservazioni non bastano, serve un campo di primo tentativo
(background) su cui correggere. E' esattamente il motivo per cui l'assimilazione
tradizionale parte sempre dalla previsione precedente.

Conseguenza pratica: un "traduttore" puro satellite-verso-ERA5 **non puo' funzionare
senza background**. La versione realistica e': background dalla previsione precedente del
nostro stesso modello, piu' correzione appresa dalle osservazioni. Che e' un ciclo di
assimilazione, ed e' un progetto a se'.

- [ ] Leggere GraphDOP per intero prima di qualsiasi tentativo, in particolare come
      gestiscono l'assenza del background e quante osservazioni servono.

#### Strada C - End to end, senza passare da ERA5

Osservazioni dentro, previsione fuori, nessun campo intermedio. E' quello che fanno
Aardvark e GraphDOP. Piu' elegante della strada B e piu' lontano dalle nostre possibilita'.
Da tenere come orizzonte, non come piano.

### Fonti osservative per il nostro dominio euro-atlantico

Da verificare una per una: accesso, licenza, latenza reale, profondita' d'archivio.

| Fonte | Cosa da' | Cadenza | Copertura |
|---|---|---|---|
| Meteosat MSG/MTG (EUMETSAT) | radianze, prodotti nuvole NWC SAF | 15 min, 10 min per MTG | disco intero, ottima per noi |
| Metop ASCAT | vento al suolo sul mare | passaggi orbitali | strisce, non continuo |
| ATMS, AMSU, IASI, CrIS | profili di temperatura e umidita' | passaggi orbitali | strisce |
| Radio occultazione GNSS | profili di temperatura | sparsa | punti |
| OPERA (EUMETNET) | radar di precipitazione europeo | 15 min | solo terra, solo pioggia |
| SYNOP, METAR, boe | misure dirette al suolo | oraria | punti sparsi |

Nessuna di queste da' lo stato completo su griglia. E' il motivo per cui la strada A resta
il piano e la B l'ambizione.

### Ordine di lavoro proposto

1. [ ] Chiudere la strada A: archivio operativo funzionante, previsione da dati di oggi
       a +54 ore, scostamento ERA5/IFS misurato.
2. [ ] Estendere l'orizzonte a 7 giorni: 28 slot di uscita, storia d'ingresso piu' lunga,
       corsa dedicata. Verificare prima memoria e tempo per passo.
3. [ ] Aggiungere GFS come seconda fonte e misurare quanto cambiano le previsioni fra le
       due analisi: e' una stima gratuita dell'incertezza sugli ingressi.
4. [ ] Solo dopo, e solo se i primi tre reggono, valutare la strada B con un prototipo
       limitato: una sola variabile, la nuvolosita', da prodotti NWC SAF, confrontata
       retrospettivamente con `tcc` di ERA5. Se non funziona su una variabile facile e
       direttamente osservabile, non funzionera' sulle altre.
