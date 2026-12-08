# Rassegna tecnica - 17 settembre 2026

Fonti primarie lette per decidere l'architettura del prossimo modello. Ogni tecnica e'
classificata per trasferibilita' al nostro caso: modello denso su griglia ERA5
261x401 a 0.25 gradi, 15 variabili, 4 slot al giorno, hardware modesto.

## Fonti

| Fonte | Tipo | Stato |
|---|---|---|
| WeatherNext 3, arXiv 2609.03582 (3 set 2026, CC BY 4.0) | paper completo | letto, primario |
| DeepSeek-V4, arXiv 2606.19348 (26 apr 2026) | paper completo | letto, primario |
| DeepSeek-V4.1-Flash tech report | PDF su Hugging Face | NON letto: HF bloccato dal proxy di rete, scaricare dal remoto |
| Ornith-1.5, ornith.ai/ornith_1_5.html (ago 2026) | pagina tecnica ufficiale | letta, primaria |
| mHC, arXiv 2512.24880 | paper dedicato | non ancora letto |

Nota di onesta': le voci specifiche di V4.1 (modalita' CSA2 Full/Reindex/Reuse,
KV cache FP4, memoria Engram, decoding speculativo DSpark) provengono dalla sola
scheda modello su Hugging Face, non dal report. Vanno verificate prima di citarle.

---

## 1. WeatherNext 3 - la fonte piu' rilevante

WN3 e' il modello di Google DeepMind uscito a settembre 2026. E' rilevante non
perche' sia grande, ma perche' risolve esattamente il problema che avevamo messo
a TODO: il buco di latenza dell'analisi.

### 1.1 Il punto che ci riguarda direttamente

WN3 documenta che l'analisi globale operativa e' vecchia **fra 6 e 12 ore**
(prodotta ogni 6h, con 3h di assimilazione all'indietro e 3h di latenza di
pubblicazione). La loro soluzione e' la stessa che avevamo ipotizzato per
GlobalNet-NRT: ingerire il satellite geostazionario, che ha latenza sotto l'ora, e
rigenerare la previsione ogni ora invece che ogni 6.

Risultato misurato: **2-3 ore di lead time guadagnate** sulla precipitazione a
scadenze brevi, coerente con il vantaggio medio di freschezza di circa 3 ore.

Due conferme e una smentita per il nostro piano:

- Confermato: il satellite a bassa latenza da' un guadagno reale e misurabile.
- Confermato: il satellite **non sostituisce** l'analisi. WN3 usa entrambi. La
  nostra nota "non dichiarare che il satellite sostituisce lo stato atmosferico"
  regge.
- Da correggere: pensavamo al satellite come correzione dello stato iniziale. WN3
  predice i canali geostazionari **in modo autoregressivo**, cosi' l'informazione
  si propaga lungo tutto il rollout invece di esaurirsi al passo zero.

Dettaglio operativo del loro schema, utile come modello per il nostro:
alle 14 UTC il mosaico piu' recente e' delle 13 UTC, quindi l'input satellite
copre {08..13} UTC, mentre l'analisi piu' recente e' delle 06 UTC.

### 1.2 Tecniche trasferibili - alta priorita', costo basso

**Input dropout per robustezza operativa.** Durante il training, con probabilita'
0.9 una modalita' viene mascherata come se fosse al primo passo (non disponibile),
con 0.02 come secondo passo, con 0.08 e' fornita intera. Il modello impara a
funzionare con o senza quella sorgente, eliminando la necessita' di una gestione
speciale all'inizializzazione.

- Cosa risolve da noi: il buco Cloud Mask del 2009-08-15 12Z, il fatto che la
  cloud mask esiste dal 2009 mentre ERA5 parte dal 2002, e in generale ogni
  assenza di sorgente in tempo reale.
- Costo: basso, poche righe nel data loader.
- Rischio: basso.

**Mean-masking per modalita' storicamente assenti.** Per gli anni in cui una
sorgente non esiste, i canali vengono riempiti con la media del training set.
Questo e' esattamente il nostro caso 2002-2008 senza cloud mask.

**Output clipping in inferenza.** Le variabili limitate vengono clippate a ogni
passo prima del reinserimento autoregressivo: [0,1] per la copertura nuvolosa,
>= 0 per umidita' specifica, radiazione e precipitazione. WN3 documenta che senza
questo alcuni pixel escono dalla distribuzione e degenerano durante il rollout.

- Da noi riguarda tcc, tp, sf, sd, q700, tcwv.
- Costo: trascurabile. Da fare comunque.

**Target residuale.** Tranne i canali satellite, il target e' il residuo rispetto
all'ultimo frame di input. Normalizzazione a media zero e varianza unitaria su
input e target.

**Curriculum progressivo di risoluzione.** WN3 parte a 1 grado con passi di 12h,
poi 6h, poi 0.25, poi 0.1. Ogni aumento di risoluzione e' accompagnato da un
riscalamento della somma dei messaggi nell'encoder GNN (fattore 14 da 1 a 0.25,
125 da 0.25 a 0.1) per preservare la scala del segnale in ingresso.

- Perche' ci interessa: con il nostro hardware un pretraining a 1 grado costa una
  frazione e potrebbe far convergere prima il modello a 0.25.
- Costo: medio, richiede un secondo store a risoluzione ridotta.

**Finetuning autoregressivo progressivo.** Da 2 a 8 passi di rollout, per fasi.

**Epistemic dropout.** In training si campiona **una sola maschera di dropout
condivisa** fra i membri dell'ensemble; in inferenza la maschera e' indipendente
per membro e per passo. Questo allarga lo spread in valutazione rispetto al
training, compensando il fatto che il modello calibra lo spread sulla sua skill di
training, che e' migliore di quella reale.

- Nota: WN3 e' passato da 4 seed indipendenti (WN2) a 2 seed piu' epistemic
  dropout. Per noi, che non possiamo permetterci 4 seed, e' la via economica per
  avere un ensemble non sottodisperso.

### 1.3 Tecniche trasferibili - costo medio o alto

**Encoder e decoder separati per risoluzione nativa, mesh condivisa.** Ogni
modalita' entra alla sua risoluzione e viene proiettata su una mesh icosaedrica
condivisa (6 raffinamenti, 40962 nodi, latente 1024), processata da un graph
transformer, e decodificata di nuovo sulle griglie native. Le dinamiche si
propagano sulla mesh indipendentemente dalla risoluzione dei dati.

- Perche' ci interessa: e' il modo pulito per fondere ERA5 a 0.25 e cloud mask
  Meteosat alla sua risoluzione senza regriddare tutto a un denominatore comune.
- Costo: alto. Richiede riscrivere l'encoder. Da valutare solo per il secondo
  modello, non per G.

**CRPS marginale con Functional Generative Networks.** L'obiettivo e' il CRPS
marginale per variabile, livello, posizione e passo temporale, con due traiettorie
campionate. Il rumore entra tramite le normalizzazioni condizionali. Questo da'
un ensemble probabilistico senza il costo di un modello di diffusione.

- Costo: medio. Cambia la loss e richiede 2 campioni per passo, quindi circa
  raddoppia il costo del forward.
- Beneficio: passiamo da previsione deterministica a probabilistica calibrata.

**Loss globalmente poolata.** Per precipitazione e copertura nuvolosa, il CRPS
puramente locale produceva un bias per singolo membro. Hanno aggiunto una
componente CRPS globalmente poolata, pesata 0.3 rispetto al peso base della
variabile. Non applicata ai target sparsi, dove peggiorava gli artefatti di mesh.

**Testa continua per dati sparsi.** Interpolazione bilineare del latente a 0.1
verso la posizione richiesta, concatenata a metadati (elevazione, land/sea, offset
temporale), poi MLP. Permette di addestrare su stazioni sparse e predire ovunque.

- Per noi: bassa priorita' finche' non introduciamo osservazioni puntuali.

### 1.4 Metodologia di valutazione - da adottare subito

**Valutazione aggiustata per latenza.** Questo e' il contributo metodologico piu'
importante per il nostro secondo modello. WN3 confronta la propria skill contro
**lo stesso modello vincolato a inizializzazioni 00/06/12/18**, e misura il lead
time **operativo**, cioe' a partire dal momento in cui la previsione e'
effettivamente disponibile, assumendo 7 ore di latenza totale.

Senza questo accorgimento, un modello a inizializzazione oraria sembra equivalente
a uno a 6 ore, perche' il confronto a lead time nominale nasconde il vantaggio di
freschezza. E' esattamente il gate che ci serve per dimostrare che il secondo
modello e' utile davvero e non solo sulla carta.

Altra osservazione utile: WN3 va peggio del predecessore a 6 ore di lead time
nominale per alcune variabili, e lo giustifica notando che con 7 ore di latenza la
previsione a 6 ore **non viene mai usata operativamente**. Buon promemoria: non
ottimizzare scadenze che nessuno consumera'.

### 1.5 Limiti dichiarati - da non ripetere

- Artefatti esagonali che riflettono la mesh, visibili soprattutto su
  precipitazione e teste sparse. Nascono dal fatto che ottimizzare il CRPS
  marginale lascia il modello libero di barare sulla struttura di covarianza.
  Attenuati nella mediana d'ensemble, non nei singoli membri.
- Discontinuita' temporali ai confini dei passi esterni da 6 ore.
- Bias globale per singolo membro nella testa stazioni, che cambia a ogni nuovo
  vettore di rumore.
- Sotto-dispersione sui cicloni, probabilmente per overfitting dovuto alla
  dimensione maggiore.

### 1.6 Scala - bagno di realta'

Ogni seed ha richiesto circa 6.7 giorni di wall clock; in totale 4.8 anni-chip su
TPUv4 e 8.9 anni-chip su TPU7x. Un singolo membro d'ensemble costa 6.3 minuti su
4 chip TPUv5p. Batch size 64, AdamW con weight decay 0.1 e beta2 0.95, cosine
decay.

Conclusione: di WN3 possiamo prendere le **idee**, non la scala. Le tecniche della
sezione 1.2 costano quasi nulla e sono quelle da adottare per prime.

---

## 2. DeepSeek-V4 e V4.1 - trasferibilita' parziale

DeepSeek-V4-Pro ha 1.6T parametri (49B attivati), V4-Flash 284B (13B attivati),
contesto di un milione di token. Il grosso del paper riguarda l'efficienza su
contesti ultra-lunghi: per noi, che abbiamo 28 passi temporali, e' irrilevante.
Vale la pena separare nettamente cio' che si trasferisce da cio' che non si
trasferisce.

### 2.1 Trasferibile

**Ottimizzatore Muon.** Usato per la maggioranza dei moduli, con AdamW mantenuto
per embedding, testa di predizione, bias statici e pesi di tutte le RMSNorm.
Momentum 0.95, weight decay 0.1, RMS dell'update riscalato a 0.18 per riusare il
learning rate di AdamW. Ortogonalizzazione con iterazioni di Newton-Schulz ibride:
10 iterazioni, prime 8 con coefficienti (3.4445, -4.7750, 2.0315) per convergere
in fretta, ultime 2 con (2, -1.5, 0.5) per stabilizzare i valori singolari a 1.
Riportano convergenza piu' rapida e maggiore stabilita'.

- Cosa promette: meno step per arrivare alla stessa loss. Su hardware lento e'
  esattamente la valuta che ci manca.
- Costo: basso, esistono implementazioni. Da verificare licenza.
- Rischio: medio, cambia la dinamica di training e invalida gli iperparametri
  esistenti se non si applica il riscalamento RMS.
- **Candidata numero uno per l'ablation.**

**RMSNorm su query e chiavi prima dell'attenzione.** Evita l'esplosione dei logit
di attenzione. Grazie a questo non hanno avuto bisogno della tecnica QK-Clip nel
Muon. Costo trascurabile, applicabile se il processor usa attenzione.

**Clamping di SwiGLU.** Componente lineare clampata a [-10, 10], gate limitato
superiormente a 10. Riportato come efficace nell'eliminare outlier e stabilizzare
il training senza perdita di performance. Costo trascurabile.

**Attention sink.** Un logit appreso per testa aggiunto al denominatore del
softmax, che permette a una testa di avere somma di attenzione vicina a zero
invece che forzata a 1. Costo trascurabile.

**Determinismo e batch invariance.** Hanno investito parecchio per avere kernel
deterministici e bitwise-invarianti, motivandolo cosi': quando il training ha
anomalie come loss spike, il determinismo permette di individuare la causa
numerica. Per noi si traduce in seed fissi e flag deterministici di PyTorch.
Costo basso, beneficio alto in fase di debug.

**mHC, connessioni residue vincolate.** Le hyper-connections allargano lo stream
residuo di un fattore n (4 nel loro caso) e introducono tre mappature lineari. Il
problema noto e' l'instabilita' numerica impilando molti layer. mHC vincola la
matrice residua B al politopo di Birkhoff, cioe' alle matrici doppiamente
stocastiche, tramite Sinkhorn-Knopp con 20 iterazioni: cosi' la norma spettrale e'
limitata a 1, la trasformazione e' non espansiva e l'insieme e' chiuso rispetto
alla moltiplicazione, il che garantisce stabilita' anche su stack profondi. Input
e output sono vincolati non negativi tramite sigmoide.

- Cosa promette: stabilita' di propagazione del segnale su reti profonde.
- Costo: alto. Aumenta memoria di attivazione e comunicazione fra stage; anche
  con kernel fusi e ricomputazione l'overhead resta al 6.7% dello stage di
  pipeline. Su una macchina a 4 core non e' un buon affare.
- Verdetto: interessante concettualmente, rimandata. Leggere prima il paper
  dedicato (arXiv 2512.24880).

### 2.2 Non trasferibile - da scartare esplicitamente

| Tecnica | Perche' non si applica |
|---|---|
| CSA, HCA, lightning indexer, top-k sparso | Servono per contesti da 1M token. Noi abbiamo 28 passi. |
| KV cache, storage su disco, prefix reuse | Non abbiamo decoding autoregressivo di token. |
| Quantizzazione FP4 e FP8, QAT | Nessun hardware che ne benefici; CPU e iGPU Intel. |
| MoE, routing hash, anticipatory routing, bilanciamento carico | Non abbiamo esperti. |
| Multi-Token Prediction | Legata alla tokenizzazione. |
| On-policy distillation, GRM, reasoning effort | Post-training di LLM, nessun analogo fisico. |
| Sandbox agentici, WAL dei rollout | Infrastruttura RL, fuori scope. |

L'analogia "predizione del prossimo token" vs "predizione del prossimo slot" e'
seducente ma superficiale: noi prediciamo campi continui densi, non distribuzioni
su un vocabolario discreto. Applicare tecniche pensate per la sparsita' del
vocabolario a una griglia densa non ha fondamento.

---

## 3. Ornith-1.5 - trasferibilita' quasi nulla

Ornith-1.5 e' una famiglia di modelli open (397B MoE, 35B MoE, 9B denso) costruita
sopra Qwen3.5 e Gemma 4 con continued pretraining. Il contributo dichiarato non e'
architetturale ma di **metodo di training**: un ciclo di auto-miglioramento in cui
il modello genera i propri task, costruisce lo scaffold per risolverli, produce
rollout di soluzione, e ottimizza tutti e tre gli stadi con GRPO.

La ricompensa del task e' il prodotto di tre segnali:

- validita' e verificabilita' V, usata anche come gate duro (V=0 azzera la
  ricompensa);
- difficolta' di frontiera D, gaussiana centrata su un tasso di successo
  obiettivo p* = 0.2, stimato empiricamente da N rollout;
- novita' N, uno meno la similarita' massima rispetto a un buffer di task gia'
  visti.

**Verdetto: non c'e' nulla di architetturale da trasferire.** Il dominio e' coding
e agentic, verificabile tramite esecuzione. Da noi il "verificatore" e'
l'osservazione futura, che esiste gia' e non va generata.

L'unica idea con un analogo fisico plausibile e' il **curriculum per difficolta' di
frontiera**: campionare in training le situazioni meteo dove il modello sbaglia di
piu' invece che uniformemente sul calendario. Ma va detto chiaramente:

- rischio serio di rompere la calibrazione probabilistica, perche' cambiare la
  distribuzione di campionamento cambia le frequenze climatologiche apprese;
- nessuna evidenza che il trasferimento funzioni fuori dal dominio verificabile;
- se lo proviamo, va fatto con pesi di campionamento e non con filtro duro, e
  valutato su CRPS e affidabilita', non solo su RMSE.

Priorita': bassa. Da riconsiderare solo dopo che il baseline funziona.

---

## 4. Sintesi operativa

Ordine di adozione proposto, dal piu' economico al piu' costoso. Regola invariata:
una tecnica per volta, a parita' di seed, fold e budget, contro il baseline G.

| # | Tecnica | Fonte | Costo | Rischio | Cosa risolve |
|---|---|---|---|---|---|
| 1 | Output clipping variabili limitate | WN3 | nullo | nullo | artefatti di rollout |
| 2 | Input dropout e mean-masking modalita' | WN3 | basso | basso | buchi cloud mask, 2002-2008 senza satellite |
| 3 | Determinismo e seed fissi | DS-V4 | basso | nullo | debug dei loss spike |
| 4 | Target residuale e normalizzazione | WN3 | basso | basso | condizionamento della loss |
| 5 | Ottimizzatore Muon | DS-V4 | basso | medio | convergenza piu' rapida |
| 6 | RMSNorm su Q/K, clamping SwiGLU, attention sink | DS-V4 | basso | basso | stabilita' numerica |
| 7 | Valutazione aggiustata per latenza | WN3 | basso | nullo | gate di utilita' del secondo modello |
| 8 | CRPS marginale con rumore nelle normalizzazioni | WN3 | medio | medio | previsione probabilistica |
| 9 | CRPS globalmente poolato, peso 0.3 | WN3 | basso | basso | bias per membro su tp e tcc |
| 10 | Epistemic dropout | WN3 | basso | medio | spread d'ensemble con pochi seed |
| 11 | Curriculum di risoluzione 1 grado poi 0.25 | WN3 | medio | basso | costo di training |
| 12 | Finetuning autoregressivo 2 poi 8 passi | WN3 | medio | medio | stabilita' del rollout lungo |
| 13 | Encoder multi-risoluzione su mesh condivisa | WN3 | alto | alto | fusione ERA5 piu' Meteosat |
| 14 | mHC | DS-V4 | alto | alto | stabilita' su stack profondi |
| 15 | Curriculum per difficolta' | Ornith | medio | alto | da valutare, rischio calibrazione |

## 5. Impatto sul piano esistente

- La roadmap GlobalNet-NRT nel TODO regge ed e' confermata da una fonte
  indipendente e autorevole. Vanno aggiunte due correzioni: predire i canali
  satellite in modo autoregressivo, e valutare sempre a latenza aggiustata.
- Il gap Cloud Mask del 2009-08-15 12Z smette di essere bloccante se adottiamo
  input dropout e mean-masking: il modello imparerebbe a funzionare senza quella
  modalita'. Resta comunque corretto documentare il buco.
- La finestra 21 slot in input contro 28 va decisa con un'ablation, non a priori.
  WN3 usa due frame di analisi distanti 6 ore piu' 12 frame satellite, quindi una
  finestra di stato corta con contesto osservativo lungo: e' un terzo schema che
  vale la pena mettere nell'ablation.

## 6. Cose da verificare prima di citarle

- Report tecnico di DeepSeek-V4.1: scaricare da Hugging Face **dal remoto**, il
  proxy di rete blocca il dominio. Solo dopo si potra' dire qualcosa di fondato su
  CSA2, KV cache FP4, Engram e DSpark.
- Paper mHC, arXiv 2512.24880, per capire l'overhead reale su reti piccole.
- Licenze: WN3 e' CC BY 4.0, quindi il paper e' citabile; i pesi no. Ornith e'
  open sui pesi ma i modelli derivano da Qwen3.5 e Gemma 4, quindi vanno lette le
  licenze a monte se mai li usassimo.

## 7. DeepSeek V4.1 - verificato sul report

Report scaricato dal remoto (Hugging Face e bloccato dal proxy di rete) ed estratto con
pypdf: 160052 caratteri, copia in C:/Users/gabri/dsv41.txt. Titolo: "Pushing the
Limits of KV Cache Compression". 552B parametri di backbone, 40 layer divisi in
encoder causale e decoder da 20, multimodale, contesto fino a un milione di token.

### 7.1 Le quattro voci sospese: confermate non trasferibili

| Tecnica | Cosa fa davvero | Perche non ci riguarda |
|---|---|---|
| CSA2 | Condivide main KV e indexer K fra layer, modalita Full / Reindex / Reuse, piu Hierarchical Sparse Indexer che restringe la ricerca a un pool di candidati | Riduce la KV cache. Non abbiamo KV cache |
| Engram | 196B parametri di memoria condizionale, hashing multi-testa su n-grammi di ordine 2, 3, 4 | Memorizza n-grammi di testo. Nessun analogo fisico |
| DSpark | Decoding speculativo, drafter di tre blocchi, testa di confidenza, lunghezza di verifica schedulata | Accelera la generazione di token. Non generiamo token |
| FP4 main KV cache | MXFP4 E2M1 con scala E4M3 ogni 16 canali, QAT introdotta in post-training | Stesso motivo, e nessun hardware che ne benefici |
| CED | Encoder-decoder causale, 8B parametri attivi in prefill contro 16B in decode | Ottimizza il prefill dei prompt. Non abbiamo prompt |

La voce E1 del todo si chiude qui: verificato, nulla da adottare. L aspettativa
dichiarata prima della lettura era esattamente questa ed e stata confermata.

### 7.2 Due scoperte inattese, entrambe sull ottimizzatore

**Muon head-wise.** I pesi di query e chiavi vengono suddivisi per testa prima di
applicare l update di Muon. La motivazione: visto Muon come discesa del gradiente
precondizionata, la versione classica usa un solo precondizionatore per tutte le
teste, mentre le teste sono eterogenee fra loro. Riportano che batte il Muon
classico, con conferme indipendenti da GLM 5 e Kimi-K3.

**Sinkhorn balancing al posto di Adam sulle matrici grandi.** Aggiornamento a
momento seguito da bilanciamento di Sinkhorn, che equalizza la RMS per righe e per
colonne dell update. Stesso schema di Muon con Sinkhorn al posto di Newton-Schulz.
Richiede solo il buffer di momento invece dei due stati di Adam, e riportano che
batte Adam. Fattore di correzione del learning rate 0.18, lo stesso valore usato
nel V4. Righe quasi nulle mascherate con una soglia per stabilita numerica.

Questa seconda merita attenzione per un motivo concreto e non teorico: il remoto ha
15.8 GB di RAM. Un ottimizzatore che dimezza lo stato tocca esattamente il vincolo
che ci morde. Non e una tecnica per contesti lunghi, e ottimizzazione generica.

### 7.3 Vincolo da ricordare prima di adottare Muon

Nel vision encoder hanno sostituito la convoluzione del patch embedding con una
proiezione lineare dichiaratamente per renderla compatibile con Muon. Se il nostro
processore su griglia sara prevalentemente convoluzionale, questo va verificato
prima di pianificare l ablation B1, non dopo.

### 7.4 Convergenza fra laboratori

La sintesi automatica di task per RL nella sezione 5.1 del report e concettualmente
parente del ciclo di Ornith 1.5: due gruppi diversi convergono sull idea di
generare il proprio curriculum invece di curarlo a mano. Segnale sulla direzione
del campo, ma resta confinato ai domini verificabili per esecuzione. Non cambia il
verdetto su Ornith.
