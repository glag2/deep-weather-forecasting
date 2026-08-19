# Esperimenti in corso: dove sono i risultati e come si leggono

Documento operativo per chi (persona o agente) riprende il lavoro. Non descrive intenzioni:
descrive che cosa e' stato lanciato, dove scrive, e quale numero decide.

Ultimo aggiornamento: 19 agosto 2026.

---

## 1. Il problema che questi esperimenti attaccano

La corsa di riferimento (`models/notte_357/fold_00/`) raggiunge **1,892 °C di RMSE sulla
temperatura a +24 h**, contro 2,404 °C della persistenza diurna: obiettivo dei 2 °C
raggiunto, con un guadagno del 21,3%.

Ma quella stessa corsa **sovradatta in modo documentato**. Da `history.json`:

| epoca | perdita addestramento | perdita validazione |
|------:|----------------------:|--------------------:|
| 11 | −5,51 | **−3,2448 (minimo)** |
| 19 | −6,43 | −2,8068 |

Le 8 epoche dopo il minimo sono costate 2,9 ore e non potevano produrre alcun checkpoint,
perche' il salvataggio avviene solo quando la validazione migliora.

**Causa dominante, misurata e non ipotizzata**: il fold 0 usa 961 finestre su 961
disponibili, cioe' il serbatoio e' esaurito, e finestre adiacenti condividono 20 slot di
ingresso su 21. I giorni davvero indipendenti sono circa **320**, contro **1 993 629
parametri**. Il vincolo e' la dimensione del campione, non la mancanza di regolarizzazione.
Questo e' il motivo per cui gli esperimenti sono divisi come segue: uno tiene fissi i dati e
muove la regolarizzazione, l'altro tiene fissa la ricetta e muove i dati. Confondere le due
cose renderebbe il risultato non interpretabile.

---

## 2. I bracci

Ogni braccio ha una configurazione propria, e le configurazioni differiscono **solo** nelle
manopole in esame. Non modificare `configs/default.yaml`: i suoi valori sono protetti da test
di contratto e 29 test falliscono se cambiano.

### Riferimento (non va rieseguito)
- Checkpoint e cronologia: `models/notte_357/fold_00/`
- Configurazione che lo riproduce: **`configs/esteso.yaml`** (357 canali, verificata canale
  per canale contro il checkpoint: 0 discordanze su 357)
- Fold 0, 961 finestre di addestramento

### Braccio A — regolarizzazione, dati fissi
- Configurazione: **`configs/exp_regolarizzazione.yaml`**
- Fold: **0** (gli stessi dati del riferimento: e' questo che rende il confronto pulito)
- Risultati in: **`models/exp_regolarizzazione/fold_00/`**
- Cambia rispetto al riferimento, e solo questo:
  | manopola | riferimento | braccio A | perche' |
  |---|---|---|---|
  | `weight_decay` | 1e-05 | **0,05** | valore tipico dei transformer di visione; a 1e-05 la regolarizzazione e' di fatto assente |
  | `lr_schedule` | constant | **cosine** | mai misurato qui perche' con 2560 passi era trascurabile; ora i passi sono 10240 |
  | `ema_decay` | 0,0 | **0,999** | media dei pesi (arXiv:1803.05407); **non puo' peggiorare per costruzione**, vedi sotto |
  | `input_noise_std` | 0,0 | **0,05** | equivale a regolarizzazione di Tikhonov sulla sensibilita' (Bishop 1995, DOI 10.1162/neco.1995.7.1.108) |
- Nota su `ema_decay`: a ogni epoca la validazione misura sia i pesi veri sia quelli medi e
  conserva il migliore, scrivendo nei metadati del checkpoint chi ha vinto. Non e' una
  scommessa; costa una passata di validazione in piu' per epoca, circa +17%.
- **Attenzione**: `weight_decay: 0,05` ha senso solo grazie a una correzione fatta in questa
  sessione. Prima, AdamW applicava il decadimento anche a bias e pesi delle normalizzazioni,
  che fissano la scala delle attivazioni: a 1e-05 non si vedeva, a 0,05 avrebbe compresso le
  attivazioni invece di limitare la complessita'. Vedi `gruppi_di_decadimento` in
  `src/dwf/optim.py` e `tests/test_decadimento_pesi.py`.

### Braccio B — piu' dati, ricetta fissa
- Configurazione: **`configs/exp_piu_dati.yaml`** (identica a `esteso.yaml` tranne la
  cartella dei checkpoint)
- Fold: **13**, cioe' **4471 finestre** invece di 961: **4,6 volte i dati**
- Risultati in: **`models/exp_piu_dati/fold_13/`**
- Perche' costa quanto il braccio A e non 4,6 volte tanto: `samples_per_epoch` e' 512
  indipendentemente dall'ampiezza del serbatoio, quindi un'epoca ha lo stesso prezzo. Piu'
  dati qui non significa piu' tempo, significa **meno ripetizione dello stesso giorno**.
- Fondamento: Cheon et al. 2024 (arXiv:2402.08185) quadruplicano i campioni ERA5 e l'RMSE
  della temperatura a 24 h scende da 0,588 a 0,488 K, concludendo che conta la dimensione
  totale del campione piu' della vicinanza climatica del periodo.
- **Avvertenza sull'interpretazione**: il fold 13 ha un blocco di test diverso dal fold 0,
  quindi il suo RMSE **non e' confrontabile direttamente** con 1,892 °C. Va confrontato con
  la persistenza diurna calcolata sullo stesso blocco, che `evaluate_model.py` produce nella
  stessa tabella. Il numero da guardare e' il **guadagno relativo** sulla persistenza (nel
  riferimento: +21,3%), non il valore assoluto.

### Braccio C — peso della neve nella perdita
- Configurazione: **`configs/exp_neve.yaml`**
- Fold: **0**; risultati in **`models/exp_neve/fold_00/`**
- Cambia **una sola cosa**: `loss_weights.snow_fraction` da 0,5 a **2,0**.
- **Da lanciare a mano**: il processo che esegue i bracci A e B ha letto lo script all'avvio e
  non lo include. Comando:

      .\.venv\Scripts\python.exe scripts\train_model.py --config configs\exp_neve.yaml --fold 0

#### Perche' 2,0 e non 0,6 e non 20
Il peso non e' scelto a occhio: e' calcolato dalla **norma del gradiente** di ciascun termine
rispetto ai parametri, misurata sul checkpoint addestrato con 6 lotti reali del fold 0.

| termine | norma grezza | peso | norma efficace | quota |
|---|---:|---:|---:|---:|
| `t2m_nll` | 60,527 | 1,0 | 60,527 | **97,18%** |
| `tp_occurrence` | 2,314 | 0,5 | 1,157 | 1,86% |
| `sf_fraction` | 0,642 | 0,5 | 0,321 | **0,52%** |
| `tp_amount` | 0,281 | 1,0 | 0,281 | 0,45% |

Due avvertenze metodologiche che spiegano perche' non si e' usato il valore della perdita:
- la NLL gaussiana e' **negativa e non limitata inferiormente**, quindi "quota percentuale
  della perdita totale" non e' una quantita' definita (la somma dei contributi al minimo era
  −5,506, e le quote su una somma con segni opposti non significano nulla);
- una **costante additiva** nella perdita cambia il valore e non cambia il gradiente, quindi
  il valore non misura quanto l'ottimizzatore ascolta un termine.

Il riferimento scelto e' `tp_occurrence` all'1,86 per cento: su quella variabile il modello
vince su ogni criterio, quindi quella quota e' **dimostrata sufficiente** perche' un compito
categorico venga imparato. La neve ne riceve 3,6 volte meno. Invertendo

    w = q * (somma delle norme degli altri) / (g_neve * (1 - q))
      = 0,02 * 61,96 / (0,642 * 0,98) = 1,97

si ottiene 2,0: la neve passa dallo 0,52 al 2 per cento circa, la temperatura scende dal
97,18 al 95,3 per cento. Per confronto, la quota del 20 per cento richiederebbe peso
**24,13**, cioe' 48 volte quello attuale: non sarebbe una correzione, sarebbe un altro
obiettivo, e la temperatura e' l'unica cosa che oggi funziona.

Limite noto di questo calcolo: le norme dei gradienti sono vettori e non si sommano
linearmente, quindi la "quota" e' un'approssimazione. La conclusione robusta e' l'ordine di
grandezza, cioe' che la temperatura domina di circa cento volte.

#### Che cosa deve migliorare, e che cosa non deve peggiorare
Il problema che questo braccio attacca, misurato sul riferimento: sulla neve il modello e'
**peggio della persistenza** su accuratezza (0,912 contro 0,925), precisione (0,513 contro
0,585), recupero (0,578 contro 0,595) e F1 (0,544 contro 0,590); e' meglio solo su Brier
(0,066 contro 0,075) e calibrazione (0,042 contro 0,075). Peggio ancora, la neve compare nel
9,1 per cento dei casi, quindi rispondere sempre "no" da' il 90,9 per cento di accuratezza e
il modello ne fa 91,2: **non batte la regola banale**.

- **deve migliorare**: F1 della neve sopra 0,544, e l'obiettivo vero e' superare 0,590 della
  persistenza;
- **non deve peggiorare**: l'errore sulla temperatura a +24 h deve restare sotto 1,951 gradi
  (1,892 piu' il rumore fra semi di 0,059). Se sfora, il peso e' troppo alto e il passo
  successivo e' 1,0 invece di 2,0.

Nota sulla causa: la neve non e' prevista come evento a se' ma come **frazione della pioggia**
(`head: fraction_of, reference: tp`), quindi dipende da una temperatura vicina allo zero, dove
mezzo grado ribalta la risposta. Il peso alza l'attenzione del modello, ma se il collo di
bottiglia e' la precisione della temperatura vicino a zero, il peso da solo non basta: in quel
caso il risultato di questo braccio sara' un miglioramento piccolo, e la lettura corretta e'
che serve un'altra parametrizzazione, non un peso ancora piu' alto.

### Braccio D — profondita' stocastica e LayerScale
`drop_path` e `layer_scale_init` esistono ora in `ModelConfig`, quindi il braccio e'
lanciabile. Misurato: la profondita' stocastica fa risparmiare circa il **2,7%** per passo
(1,605 s contro 1,511 s), non il 10% che avevo stimato prima di misurare; LayerScale aggiunge
1.536 parametri, cioe' lo 0,077%. Il risparmio piccolo si spiega: la parte che la profondita'
stocastica puo' saltare e' il 27% del passo, verificato spingendo `drop_path` a 0,999.
Attenzione: con LayerScale acceso il checkpoint del riferimento non si carica piu' in modo
stretto (8 chiavi mancanti), quindi questo braccio parte necessariamente da zero.

### Braccio E — vento e pressione fra i bersagli (`configs/exp_dinamica.yaml`)
Il modello impara a prevedere anche `u10`, `v10` e `msl`, che erano gia' fra gli ingressi e
sono gia' nello store: **nessun dato da scaricare**.

Perche' vale la pena, ed e' la ragione principale: senza questi bersagli la rete non emette
alcun campo di circolazione, quindi non esiste modo di premiarla per aver capito il trasporto
delle masse d'aria. Prevedendo il vento diventa calcolabile un vincolo di coerenza advettiva
a partire dalle sole uscite (vento previsto, gradiente previsto e tendenza prevista della
temperatura), che senza di essi e' impossibile.

Costo: i canali di uscita passano da 45 a 99 e i parametri da 1.993.629 a 1.996.275, cioe'
**+0,13%**. Verificato con una prova su un lotto reale: il dataset genera da se' i riferimenti
di ancoraggio `baseline_u10/v10/msl`, la perdita accetta le chiavi e il gradiente raggiunge
tutti e 72 i tensori.

I pesi delle teste nuove sono **calcolati**, non scelti a sentimento, con la norma L2 del
gradiente sui parametri, sei lotti del fold 0, rete all'inizializzazione (nessun checkpoint
contiene queste teste, il layout di uscita e' diverso):

| termine | norma | con peso condiviso 1,0 |
|---|---:|---:|
| `t2m_nll` | 4,115 | 4,115 |
| `v10_nll` | 4,080 | 4,080 |
| `msl_nll` | 3,111 | 3,111 |
| `u10_nll` | 2,362 | 2,362 |

Il difetto che questo ha rivelato: `loss_weights.gaussian` era **un peso unico per tutte** le
teste gaussiane, quindi le tre nuove insieme (9,55) avrebbero schiacciato la temperatura
(4,12), portandola dal 68% al **27%** della massa efficace. Da qui `gaussian_per_target`, con
ogni testa nuova al 2% della norma efficace totale: `u10` 0,05, `v10` 0,03, `msl` 0,04. Le tre
insieme prendono il 6,1%, che e' il regime del compito ausiliario.

**Che cosa deve migliorare**: l'errore quadratico a +24 ore deve scendere sotto **1,833**, la
stessa soglia degli altri bracci. Se resta fra 1,833 e 1,892 il risultato e' non concludente,
e la lettura corretta e' che i compiti ausiliari non aiutano la temperatura su questo dominio.
**Che cosa non deve peggiorare**: nulla delle metriche di pioggia e neve, che questo braccio
non tocca.

---

## 3. Come si leggono i risultati

### Durante la corsa
- Log: `logs/esperimenti.log` (entrambi i bracci, in sequenza, con intestazioni `=== braccio`).
- Il file compare solo quando la prima epoca finisce; un'epoca dura circa 20-25 minuti.

### Per fold, in `models/<cartella>/fold_NN/`
- **`history.json`** e' il file piu' importante. Per ogni epoca contiene:
  - `train_loss`, `val_loss`: se `val_loss` risale mentre `train_loss` scende, sovradatta.
  - `val_components`: **scomposizione della perdita di validazione** per termine
    (`gaussian`, `precip_occurrence`, `precip_amount`, `snow_fraction`). Aggiunta in questa
    sessione: senza di essa un peggioramento totale non dice quale bersaglio e' peggiorato, e
    la temperatura poteva migliorare mentre la pioggia rovinava la somma.
  - `seconds`: tempo per epoca. Serve per i confronti a pari tempo, che sono l'unico
    confronto onesto quando una tecnica cambia il costo per passo.
  - `weights` o campo analogo: dice se ha vinto `grezzi` o `media_esponenziale`. Se vince
    quasi sempre la media, l'EMA sta lavorando.
- **`best_epoch`** e **`stopped_early`** nel risultato del fold: se `stopped_early` e' vero,
  la corsa si e' fermata per pazienza esaurita (4 epoche senza miglioramento) e **non e' un
  errore**; il checkpoint conservato e' quello dell'epoca migliore.

### Metriche di prova
Non sono prodotte dall'addestramento: vanno calcolate dopo, con

    .\.venv\Scripts\python.exe scripts\evaluate_model.py --config configs\exp_regolarizzazione.yaml --fold 0

che scrive **`metrics.parquet`** nella cartella degli artefatti. Le colonne che decidono:

| colonna | che cosa dice | riferimento da battere |
|---|---|---|
| `rmse` di `t2m` a `lead` +24 h | l'obiettivo del progetto | **1,892 °C** |
| stessa riga, persistenza diurna | il termine di paragone | 2,404 °C (+21,3% di guadagno) |
| `spread_skill_ratio` | onesta' dell'incertezza: 1 e' perfetto | 1,05 a +6 h, 1,02 a +12 h |
| `coverage_90` | quanta verita' cade nell'intervallo al 90% | 0,91 e 0,90 ai lead brevi; **0,85 a +72 h**, cioe' troppo sicuro di se' |
| Brier di `tp` | pioggia si/no | 0,181 |

---

## 4. La soglia di decisione, fissata prima di guardare i risultati

**Il rumore fra semi diversi e' 0,059 °C.** Una differenza piu' piccola di questa non e' un
risultato: e' il seme. Quindi:

- Un braccio **vince** solo se l'RMSE di t2m a +24 h scende sotto **1,833 °C**
  (1,892 − 0,059).
- Un braccio **non regredisce** se `spread_skill_ratio` e `coverage_90` ai lead brevi non
  peggiorano e il Brier di `tp` non sale sopra 0,181.
- Un miglioramento fra 1,833 e 1,892 va dichiarato **non concludente**, non "piccolo
  miglioramento". Per distinguerlo servirebbero piu' semi.

Regola del progetto, da rispettare: **nulla viene acceso in `configs/esteso.yaml` senza una
misura a pari tempo di calcolo che lo giustifichi.** I file `exp_*.yaml` sono banchi di
prova, non configurazioni di produzione.

---

## 5. Stato del dato, che condiziona tutto il resto

- Periodo disponibile e completo: **2022-01-01 .. 2026-08-11**, 56 mesi, nessun buco
  (verificato con `refresh_data.py --check`: 0 mesi da aggiornare).
- Frontiera pubblicata dal CDS al 19 agosto 2026: **2026-08-13**, dichiarata dal catalogo.
- **Download storico in corso in background**: dal **2021 al 2002**, a ritroso.
  - Comando: `scripts\scarica_storico.ps1`, configurazione `configs\storico.yaml`
  - Log: **`logs/scarica_storico.log`** (errori e barre di avanzamento in
    `logs/scarica_storico.err.log`)
  - Costi misurati: 5,30 GB e circa 4 ore per anno, cioe' **circa 106 GB e 80 ore** per venti
    anni. Si ferma da solo se lo spazio libero scende sotto 35 GB.
  - **Perche' a ritroso**: le finestre richiedono una serie contigua, e i dati dal 2022 in poi
    ci sono gia'. Ogni anno completato a ritroso estende subito il periodo utilizzabile,
    mentre partire dal 2002 lascerebbe per giorni un blocco staccato e inservibile.
  - E' ripartibile: i file presenti vengono saltati, quindi rilanciare riprende da dove si
    era interrotto.
- Quando gli anni saranno scesi, va rifatta l'ingestione (`ingest_era5.py --config
  configs/storico.yaml`) e **ricostruita la tabella dei fold**: e' l'ingestione, non il
  download, che rende i dati utilizzabili.

### Il difetto che rendeva il progetto inutilizzabile dopo mesi, e come e' stato risolto
`time.end` e' una data fissa nella configurazione: riaprendo il progetto mesi dopo, il
refresh non cercava i giorni pubblicati nel frattempo e mancavano gli ingressi per prevedere.
Ora esiste:

    .\.venv\Scripts\python.exe scripts\refresh_data.py --config configs\esteso.yaml --extend-end

che porta `time.end` alla frontiera dichiarata dal catalogo e poi scarica il mancante.
Aggiungendo `--check` dice soltanto cosa farebbe, senza toccare il file. Si rifiuta di
scrivere su una frontiera stimata invece che dichiarata, e di far tornare indietro la data,
perche' accorciare il periodo cancellerebbe silenziosamente dei fold. Il periodo resta un
valore scritto nel file e non calcolato a ogni avvio: due esecuzioni a settimane di distanza
devono vedere lo stesso periodo, altrimenti i confini dei fold si spostano e i checkpoint
diventano incomparabili.

---

## 6. Cose da non rifare, con la ragione

Sono state valutate e scartate: non riproporle senza un argomento nuovo.

- **Riflessioni e rotazioni delle mappe** (e la loro versione in fase di previsione): uno
  specchio inverte l'orientazione del piano, quindi trasforma ogni ciclone in una struttura
  con rotazione oraria attorno a un minimo di pressione, che nell'emisfero nord non esiste.
  Inoltre la rete ha canali statici e codifica di latitudine: riflettendoli si ottiene
  un'Europa capovolta, non riflettendoli un ingresso incoerente.
- **Mixup e CutMix**: le equazioni del moto non sono lineari, quindi la media di due stati
  atmosferici non e' uno stato atmosferico; e il bersaglio non e' nemmeno definito, perche' la
  miscela di due gaussiane non e' una gaussiana. Il modello inoltre sottostima gia' di 4,8 °C
  l'escursione a mezzogiorno, e mixup spinge in quella direzione.
- **QK-norm, soft-capping dei logit**: curano la divergenza dei modelli da miliardi di
  parametri. Qui i parametri sono 2 milioni e non c'e' divergenza.
- **RoPE 2D**: il guadagno documentato e' l'extrapolazione in risoluzione, che questo
  progetto risolve gia' per altra via (la posizione e' una convoluzione depthwise 3x3 proprio
  perche' una tabella sarebbe legata al numero di token visto in addestramento).
- **Lion, SOAP, Sophia, SAM**: richiedono lotti grandi o raddoppiano i passaggi. Qui il lotto
  e' 1 e non c'e' GPU (`torch 2.13.0+cpu`, 8 core logici, 4 thread).
- **CMuon** (gia' implementato nel repository, spento): cura il numero di passi, mentre il
  problema attuale e' opposto, cioe' si sovradatta prima della fine. Imparare piu' in fretta
  anticipa il minimo, non lo abbassa. Costa inoltre +36% per passo, misurato. Da riconsiderare
  quando i dati saranno 20 anni.

## 7. Occasione non ancora sfruttata

`to_tokens` e' una convoluzione 8x8 densa da **589 824 parametri, il 29,6% dell'intero
modello**, ed e' la matrice piu' grande della rete: serve solo a proiettare le patch.
Fattorizzandola in depthwise piu' 1x1 si liberano **577 536 parametri (−29%)** a pari
risoluzione e pari numero di token. Con circa 320 giorni indipendenti, quella matrice e' il
posto piu' probabile dove il modello memorizza. Non e' stato fatto perche' **invalida i
checkpoint esistenti** e va quindi in una cartella di modelli propria.
