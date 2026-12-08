# To do

## Titolo e direzione della ricerca

**Progettazione e valutazione di un'architettura efficiente per la previsione meteorologica regionale state of the art, con particolare attenzione nel considerare il cambiamento climatico, osservando le parti deboli come nevosità e le situazioni montanare a maggiore rischio.**

Titolo di lavoro scelto dall'autore, condiviso con il README. Ricerca personale autonoma;
un'eventuale tesi triennale o pubblicazione e' uno sviluppo futuro, non un prerequisito
e non richiede ora un relatore. "State of the art" e' l'ambizione da verificare contro
benchmark espliciti, non una qualita' gia' dimostrata dai confronti interni G/H.

**Obiettivo scientifico:** consolidare una famiglia di architetture H confrontando
qualita', costo e robustezza su un banco di prova riproducibile. Successivamente
mantenerne fissa una versione per studiare dati, target e loss operativi. Produrre una
pagina di report per ogni esperimento concluso, inclusi fallimenti e prove di solo costo.

La priorita' attuale e' la base tecnica, non la prima demo. La trasferibilita' e'
un'ipotesi da verificare: un cambiamento di target, risoluzione o orizzonte non e'
sempre riducibile al solo numero di parametri. La motivazione applicativa e' migliorare
le previsioni in montagna, soprattutto sulle nevicate nelle Dolomiti; difficolta' delle
app e variazioni locali della quota neve vanno quantificate, non assunte come risultati.

Mappa operativa aggiornata il 30/09/2026. Lo stato verificato e' nella sezione 0;
le checkbox aperte sono lavoro da fare, non prove gia' eseguite. Le ricerche opzionali
restano nel backlog: spostarle non significa scartarle. Risultati e storia stanno in
`agent/research/`:

- `2026-09-25_confronto_g_h_g2.md`: confronto G, G2, H, valutazione su test, tempi
- `2026-09-22_letteratura_e_tempo_reale.md`: letteratura, Stormer, ECMWF Open Data, satelliti
- `2026-09-25_archivio_todo.md`: il todo precedente per intero, con le voci storiche

`agent/PLAN.md` e `agent/STATE.md` descrivono agosto e sono superati da questo file.

**Obiettivo finale: previsioni meteo utili fino a 7 giorni, con priorita' alla neve,
da dati effettivamente disponibili all'emissione e non piu' vecchi di 24 ore.**
La qualita' va dimostrata su eventi, zone e scadenze dichiarati; non basta ridurre la loss.

**In parallelo alle prove H:** verificare e mantenere la raccolta delle quattro corse ECMWF
in un archivio separato. Questo conserva la storia necessaria ai 21 slot anche se il
portale ufficiale mantiene solo le ultime 12 corse. La raccolta di GRIB non significa
ancora che H sappia prevedere da quei dati: conversione e verifica restano al punto 3.

La raccolta usa il portale ufficiale per le corse recenti e il mirror AWS solo per il
recupero storico; non sostituisce la conversione GRIB in input H.

Nomi delle corse: `<architettura>_<versione>_<parola>`, per esempio `h_2_mixer_temporale`.
La versione cresce a ogni esperimento, la parola dice cosa cambia. Il basename della
config coincide con `paths.models_subdir`; `paths.artifacts_subdir` usa il prefisso
`artifacts_` seguito dallo stesso nome. Ogni nuova ricetta ha output separati.

## Percorso e condizioni di avanzamento

I numeri identificano blocchi di lavoro; le dipendenze sotto stabiliscono l'ordine.
Non cambiare dati, loss, default o impronte delle configurazioni di corse in corso.

| Fase | Dove | Prerequisito e risultato richiesto |
|---|---|---|
| Stato e sicurezza | 0, 6, 7 | Verificare corse/processi e proteggere checkpoint; affrontare i segreti subito |
| Banco di ricerca e prodotto | 0-bis, 1 | Protocollo architetturale fissato ora; contratto operativo prima dei nuovi dati, senza bloccare le prove H |
| Campagna architetturale | 1 | H4-H9; report per prova e consolidamento prima di dati/loss |
| Feature richieste | 1-bis | Dopo la chiusura architetturale, test separati Sole/versante/costa |
| Compatibilita' operativa | 2 pilota + 3.1 | Mese pilota e conversione GRIB verificati prima del download storico completo |
| Dataset e baseline | 2 completo + 3.1 | Accumuli e layout fissati, nuovo store, baseline e inferenza operativa riproducibili |
| Custom loss | 3.2 | Sulla nuova baseline: nuove misure, una modifica per volta, limiti di regressione |
| Adattamento ai regimi recenti | 3.3 | Architettura fissata, confronti cronologici e aggiornamenti dei dati senza leakage |
| Sette giorni | 4 | Nuovo budget, baseline IFS/persistenza/climatologia e selezione sulla validazione |
| Accettazione operativa | 4-bis | Ricetta congelata, holdout indipendente e servizio verificati |
| Ricerche opzionali | 5, 8 | Restano pianificate; non bloccano il primo prodotto utile salvo dipendenza esplicita |
| Report e futura tesi | 7 | Traccia continua di esperimenti, fonti, costi, limiti e nuove ipotesi da paper |

Raccolta ECMWF, definizione del prodotto e preparazione del protocollo di verifica
possono procedere in parallelo; evitare benchmark/backward concorrenti al training.
Un'attivita' rinviata resta aperta con motivo e condizione di ripresa, non sparisce.

## 0. Stato verificato e prossima azione

Verifica del 30/09/2026: `latest/training_state.json` dei modelli H1, H2 e H3 riporta
`completed: true`, `epoch: 39`, `best_epoch: 39`. H2 ha completato anche la parte
successiva all'interruzione dopo 25 epoche. Non proporne un altro resume.
H4 completata il 02/10 (epoche 0-1 su CPU, 2-39 su XPU): migliore epoca 39 con pesi EMA,
val 5,8887 contro 5,9909 di H2, metriche fisiche invariate. Report:
`agent/research/2026-10-02_h4_esito.md`; EMA proposta per le prove successive.
H2 e H4 rilanciate con loss corretta su XPU, completate il 04/10: H4 val 1,3245 contro
1,3306, pioggia/neve migliori della H4 storica (neve -7,7%). Riferimento della campagna:
H4 con loss corretta. Report: `agent/research/2026-10-04_h2_h4_loss_corretta.md`.
H5 avviata il 30/09 e interrotta il 01/10 dopo 7 epoche su CPU (1,84x H2, peggiore di H2
a ogni epoca); `latest` all'epoca 6, `completed: false`. Dal 02/10 il riferimento e' H4
(H2 + EMA): H5 si rifa' da zero su XPU con `configs/h_5_embedding_ema.yaml`, poi H5.1.
Report: `agent/research/2026-10-01_h5_esito.md`.
Riverificare processi e output prima di lanciare: nessuna seconda istanza sullo stesso
checkpoint.

**Aggiornamento 06/10.** Campagna H: H5/H5.1, H7, H8 escluse; H6 adottata (solo velocita');
H9 (gated attention) completata e adottata: 40 epoche, fold 94, val -0,83% su H4,
costo mediano +4,2%. Contratto di prodotto deciso (0-bis); fase 1-bis preparata;
pilota reale degli accumuli a 6 ore verificato; raccolta ECMWF riavviata.

**Stato 07/10 ore 21:30.**

- `h_feat_1_sole` completata (40 epoche, migliore 39; la prima corsa del 06/10 era caduta
  per `bad allocation` in RAM durante l'ingestione 6 h, rilanciata con 4 worker): val 1,2980
  contro 1,3135 di H9 (-1,18%), migliore in 28/40 epoche; metriche fisiche alla pari
  (t2m 1,058/1,058, tcc 21,23/21,23, tp-brier 0,0852/0,0854, tp-mae-wet 0,2586/0,2587,
  `sf-fraction-mae` 0,0772/0,0771, vento 1,59/1,60); costo per epoca indistinguibile.
  Contratto, sezione 5: neve invariata, quindi "da discutere". Il guadagno di loss senza
  guadagno di MAE indica soprattutto incertezza (varianze) meglio stimata. **07/10:
  l'autore decide di tenerla**: la geometria solare entra nella base delle prove successive.
- Alle 12:13 del 07/10 un editor ha risalvato versioni del 25/09 di `agent/todo.md`
  (alle 16:11), `src/dwf/data/operational.py` e `tests/test_operational.py`, e i terminali
  si sono chiusi: download 6 h fermo a 96/296 (2009-12), raccolta ECMWF ferma dalle 11:37.
  File ripristinati da HEAD (erano identici ai commit `7394cd0`/`43aba17`), todo ricostruito.
- Rilanciati alle 21:12 come processi staccati, che sopravvivono alla chiusura dei terminali:
  `h_feat_2_versante` (XPU, 4 worker; campione reale 507 canali finiti), download 6 h
  (log `%TEMP%\dwf_bench\accumulo_6h.out.log`), raccolta ECMWF
  (log `%TEMP%\dwf_bench\raccogli_operativo.out.log`).

**Stato 08/10 ore 19:00.**

- Valutazione per quota H9 contro sole (211 finestre, 11 blocchi da 5 giorni): sul dominio
  intero riproduce i log di training (t2m 1,0578/1,0582, neve 0,0771/0,0772), quindi lo
  strumento e' coerente. Sole su H9, IC 95%: Dolomiti neve -2,9% [-6,4; +0,5], fascia
  700-1200 m delle Dolomiti neve -4,2% [-8,0; -1,0] e vento -2,4% [-3,5; -1,3]; dominio
  vento -0,65% [-1,1; -0,1]; sopra 1700 m (26 celle) neve +2,5% [-3,3; +8,1], non
  distinguibile. Conferma la scelta di tenere il sole.
- `h_feat_2_versante` completata (40 epoche, migliore 39): val 1,3142 contro 1,2980 del sole
  (+1,25%), migliore del sole in 6/40 epoche, `sf-fraction-mae` 0,0776/0,0772 (+0,5%),
  t2m 1,060/1,058, vento 1,60/1,59; ~10% piu' lenta per epoca (1920 contro 1751 s mediani).
  Contratto: nessun guadagno e costo maggiore, quindi **esclusa**. Valutazione per quota
  (08/10) conferma: Dolomiti neve +2,6% [-0,1; +5,4], fascia 700-1200 m delle Dolomiti neve
  +3,9% [+1,0; +7,7] e vento +1,4% [+0,2; +2,5], cioe' peggiora proprio dove il sole aiutava;
  sopra 1700 m neve -2,9% [-8,3; +1,1], non distinguibile. Dominio: nessuna differenza netta.
- `h_feat_3_costa` (sole + costa) avviata alle 18:57 sulla XPU, fine attesa ~10/10 pomeriggio.
- Download 6 h: 186/296 (fino a 2017-06) alle 18:45; ~4 mesi/ora nelle ultime 21 ore
  (coda CDS piu' lenta), fine attesa ~10/10 sera.
- Alle 18:55 del 08/10 `agent/todo.md` e' stato di nuovo risalvato con la versione del 25/09
  (`43aba17`), ripristinato da HEAD. Un'istanza dell'editor tiene aperta una copia vecchia:
  chiudere quella scheda senza salvare.

**Piano dopo H9** (due binari, l'XPU non resta mai ferma):

*Binario XPU, una corsa alla volta:*

1. [x] Passo H4/H9 misurato (+4,2%) e H9 adottata: e' la base delle prove successive.
2. [x] `gated_attention: true` nelle tre config 1-bis; `h_feat_1_sole` tenuta,
   `h_feat_2_versante` esclusa (08/10), `h_feat_3_costa` (sole + costa) in corso dal 08/10.
3. Quando i dati della fase 2 sono pronti: nuova baseline a 6 ore sulla base piu' le
   feature vincenti. Il collo di bottiglia sono le corse 1-bis, non i dati.

*Binario senza XPU, in parallelo:*

1. Download storico tp/sf della fase 2 (~86 GB di traffico, ~25 h di CDS), poi ingestione
   e verifica: e' sul percorso critico della neve a 24 ore. In corso; il manifest consente
   la ripresa mese per mese senza riscaricare i mesi verificati.
2. [x] Strumento di valutazione per fasce di quota e dominio Dolomiti (07/10):
   `scripts/valuta_per_quota.py` con `src/dwf/valutazione_quota.py`, test in
   `tests/test_valutazione_quota.py`. Dominio intero senza sottocampionamento, ~4 s per
   finestra su CPU (~15 min per modello), somme salvate in
   `models/<corsa>/fold_94/valutazione_quota_val.npz`. Uso:
   `scripts/valuta_per_quota.py --config <riferimento> --config <candidata>`.
   Prima esecuzione H9 contro sole completata il 07/10 (esito nello stato del 08/10).
3. Report di H9 e report di chiusura della campagna H (H1-H9).

### Piano rivisto 08/10: H puro, tempo reale, neve e punto

Decisioni dell'autore dell'08/10, che prevalgono sulle voci precedenti in conflitto:

- **H resta puro.** In esercizio riceve solo dati del passato: niente previsioni di altri
  modelli (IFS, AIFS, GFS) per gli istanti da prevedere, niente post-processing ibrido.
  IFS resta solo un **riferimento da battere** nella verifica, mai un ingresso.
- **Solo fonti ufficiali** di enti pubblici o di ricerca, scaricate dai portali ufficiali:
  niente mirror su cloud privati (AWS, Azure, GCP), anche se i dati sono ECMWF o ESA.
- **Precipitazione e neve in ingresso solo da osservazioni**, non da previsioni a breve.
- Cambiare il punto di interesse costa un addestramento completo: accettato.
- Punto del prodotto: centro di Vigo di Cadore, 46,5004 N 12,4726 E, 951 m. Il focus
  dell'addestramento (12,5308 E, un rilievo a ~2000 m, 4 km a est) resta invariato:
  col raggio di 1,5 gradi la differenza e' trascurabile.
- Riavvio dei processi di raccolta: manuale, a cura dell'agente; nessuna automazione per ora.

**Ingressi in tempo reale** (ricerca 08/10, fonti ufficiali verificate dal sub-agente):

- Campi istantanei (t2m, d2m, msl, sp, u10, v10, tcc, sd, tcwv, z500, t500, t850, q700):
  analisi IFS a step 0 da `data.ecmwf.int`, CC-BY-4.0, 0,25 gradi, 4 corse al giorno.
  Il portale tiene solo le ultime 12 corse (~3 giorni): servono 21 slot, quindi la
  raccolta deve essere continua e un avvio a freddo richiede ~5 giorni.
- [x] Collector solo dal portale ufficiale (08/10): `scripts/raccogli_operativo.py` non usa
      piu' il mirror AWS e non chiede corse oltre i 3 giorni (restano buchi). Test aggiornati.
      I GRIB gia' archiviati in passato dal mirror sono dati ECMWF identici: decidere se
      tenerli o marcarli.
- Campi statici: quelli ERA5 gia' nello store.
- [ ] **Pioggia e neve osservate in ingresso: problema aperto.** Le analisi non hanno
      precipitazione. Satellite IMERG (NASA) copre solo 60S-60N, il dominio arriva a 75N;
      radar OPERA e H SAF non verificati. Esperimento proposto, il piu' economico:
      **H senza `tp`/`sf` in ingresso** (restano bersagli) sulla base sole, per misurare
      quanto pesano. Se la perdita e' piccola il problema sparisce; altrimenti cercare una
      fonte osservata e addestrare con quella, con maschera dove manca.
- [ ] Differenza ERA5 contro analisi IFS: misurarla per canale, mese e quota sugli istanti
      raccolti dal portale, appena ce ne sono abbastanza; poi correzione della media e
      della varianza in ingresso o breve fine-tuning su analisi IFS. Senza mirror lo storico
      parte dalla raccolta continua (dal 21/09 con buchi), non dal 2024.
- [ ] Conversione dei GRIB raccolti negli ingressi di H e prima previsione di oggi.

**Prodotto al punto e limite dei 0,25 gradi** (ricerca 08/10):

- [x] Correzione automatica di quota (08/10): `src/dwf/punto.py` (interpolazione bilineare,
      quota reale da tile DEM GeoTIFF letto con Pillow, gradiente annuo -0,56 °C/100 m da
      Rolland 2003) e `scripts/previsione_punto.py` (esegue il checkpoint, stampa la serie
      al punto con t2m corretta e grezza). Test in `tests/test_punto.py`. Prova completa con
      tile sintetico: cella interpolata 1484 m contro 951 m, correzione +3,0 °C.
- [ ] DEM ufficiale: Copernicus DEM GLO-30 da Copernicus Data Space Ecosystem (registrazione
      gratuita dell'autore, credenziali solo in `.env`), poi download automatico del tile in
      `datasets/dem/`. Alternativa senza registrazione, solo Italia: TINITALY (INGV), DTM.
- [ ] Stazioni ufficiali per la verifica: prima GeoSphere Austria DataHub (API REST, CC BY
      4.0, HS e HN giornalieri, Sillian 1081 m dal 1948, a ~28 km); poi ARPAV (Domegge,
      Auronzo, Sella Ciampigotto vicine; CC BY 4.0, senza API documentata, validati con un
      mese di ritardo). Provincia di Bolzano (CC0, API) e Meteotrentino come estensione.
- [ ] Gradiente stagionale e inversioni di fondovalle stimati dalle stazioni; fase
      pioggia/neve alla quota reale con il bulbo umido.
- [ ] Correzione statistica al punto (EMOS/MOS) su previsioni passate di H contro stazioni:
      resta puro, le osservazioni servono solo ad addestrare.
- [ ] Piu' avanti: downscaling appreso verso CERRA (Copernicus, 5,5 km, CC-BY, con neve)
      come secondo stadio; H annidato ad alta risoluzione solo se non basta.

**Verifica e concorrenza:**

- [ ] Previsioni IFS dal portale ufficiale alle stesse scadenze di H, solo come riferimento:
      con il solo portale si accumulano dalla raccolta continua (aggiungere gli step al
      collector), non dallo storico.
- [ ] Valutazione delle 24 ore di neve (SWE fresca, SEDI per 1/10/20 mm) con lo store a 6 ore.

- [x] H3 preparata e completata con mixer e rumore 0,05 in output separati. ATTENZIONE:
      `configs/h_3_rumore_ingresso.yaml` ora ha rumore 0,0 su richiesta, ma il checkpoint
      storico resta addestrato con 0,05. Per ricostruire la ricetta usare metadati e
      codice archiviato in `registro/`, non la config corrente; non riutilizzare la
      cartella H3 per una corsa senza rumore.
- [x] Confronti H3/H2 a 25 e a 40 epoche e H1 finale eseguiti nella sessione del 30/09.
      Decisione operativa: mixer mantenuto, rumore spento per le prove successive;
      non equivale a significativita' statistica su piu' semi. Per riprodurre:
      `scripts/confronta_corse.py h_lungo h_2_mixer_temporale --fold 94` e
      `scripts/confronta_corse.py h_2_mixer_temporale h_3_rumore_ingresso --fold 94`.
- [x] Chiudere H4 e confrontarla con H2 completo, stesso fold e budget; registrare
      se il checkpoint scelto usa pesi grezzi o EMA, metriche fisiche e tempi.
      Config `configs/h_4_ema.yaml`: solo EMA 0,999 e output dedicati rispetto a H2.
- [ ] Trasferire i risultati di H2/H3 e del confronto a 25/40 epoche in un report
      riproducibile in `agent/research/`, con comandi, provenance e decisioni.

## 0-bis. Definire il prodotto e riservare la verifica

**06/10: contratto deciso su delega dell'autore in
`agent/research/2026-10-06_contratto_prodotto.md`** (neve utile = SWE fresca su 24/72 h
con soglie 1/10/20 mm; metriche, fasce di quota, limiti di regressione; periodo riservato
R 01/10/2023-30/09/2025 e verifica prospettica P inverno 2026-27). Le voci sotto restano
come traccia; quelle coperte dal contratto sono spuntate.

Questo blocco e' una decisione di progetto: precede il cambio di dati/target, non
richiede di interrompere H4 e non autorizza modifiche alla loss corrente. Le decisioni
sul prodotto non bloccano H5-H8 sul banco attuale, che mantiene target e protocollo fissi.

- [x] Definire destinatario, localita'/dominio, fasce altimetriche, aggiornamenti e
      decisioni supportate. Scegliere esplicitamente cosa significhi "neve utile":
      probabilita' di nevicata, acqua equivalente della neve fresca, centimetri freschi,
      quota neve o manto al suolo. Non sono sinonimi; i centimetri richiedono densita',
      il manto richiede processi ulteriori. Non prometterli senza target e verifica.
- [x] Per `t2m`, `tp`, `sf`, `tcc`, `u10`, `v10` e ogni uscita candidata, decidere
      mantenere/escludere/derivare, unita', intervallo di accumulo, scadenze, dato di
      riferimento e disponibilita' degli ingressi entro 24 ore. Distinguere uscite
      pubblicate da target ausiliari. `water_budget` e' un controllo possibile del
      totale, non un nuovo campo meteorologico; decidere se serve al prodotto.
- [x] Definire prima delle nuove prove metrica primaria e limiti di regressione:
      per neve probabilistica Brier/affidabilita', per quantita' errore e bias nelle
      unita' scelte; aggiungere richiamo/falsi allarmi degli eventi e controlli meteo.
      Specificare soglie fisiche e decisionali, aggregazione per scadenza/area/quota,
      trattamento degli estremi, costi e numerosita' minima degli eventi. Le soglie
      numeriche restano da concordare, non inventarle a posteriori.
- [x] Riservare un holdout cronologico non usato per scegliere modelli o pesi, con
      inverni/eventi nevosi sufficienti, split e gap che evitino finestre sovrapposte.
      Censire osservazioni indipendenti, qualita', copertura e differenza quota
      stazione/griglia; ERA5 misura anche fedelta' alla rianalisi, non da sola abilita'
      sulla neve reale. Prevedere validazione per regimi e incertezza dei confronti
      a blocchi temporali/eventi, senza trattare pixel correlati come repliche.

**Uscita:** contratto di previsione e protocollo di accettazione scritti; il nuovo
dataset e le nuove teste si progettano su quel contratto, non viceversa.

## 1. Campagna H: esplorazione, conferma e consolidamento

H e' la rete `window_gist` (fino al 25/09 `atlas`, nome ancora accettato). Riferimento:
`h_lungo`, cioe' H versione 1, congelato in `models/h_base_20260925/` con pesi, codice e
`SHA256SUMS.txt`. Non modificare `configs/h_lungo.yaml`: ogni prova e' una config nuova.

**Regole di confronto (aggiornate il 30/09):**

- **Si decide sulla validazione.** Il test del fold 94 e' gia' stato consultato per G/H:
      ulteriori letture sono solo diagnostiche, non una certificazione indipendente.
      Il test finale riservato in 0-bis si usa dopo il congelamento del prodotto (4-bis).
      Strumento corrente: `scripts/confronta_corse.py <migliore> <candidata>`.
- **Esplorazione:** consentire pacchetti dichiarati, confrontati con un riferimento
      fisso e identificato. **Conferma:** verificare risultati e costo del pacchetto;
      scomporlo se dubbio o per attribuire un contributo specifico nella tesi. Un pacchetto
      vincente prova il valore della combinazione, non di ogni ingrediente. La conferma
      multiseme non e' obbligatoria nella campagna attuale per scelta dell'autore.
- Un solo seme fissato e registrato, nessuna ricerca del seme migliore. La numerosita'
      dei dati non elimina la variabilita' dell'inizializzazione o la correlazione temporale:
      risultati dichiarati a singolo seme, senza significativita' generalizzata. La soglia
      storica ~0,06 C (`DECISIONS.md` D5) resta un riferimento, non una regola automatica.
- Criterio operativo: a pari tempo cercare il miglioramento piu' sostanziale; a loss
      simile scegliere la soluzione meno costosa, controllando le metriche fisiche per non
      nascondere regressioni su neve/meteo. Dichiarare prima del lancio tolleranza di loss,
      orizzonte e budget del confronto. Se anche i tempi sono simili, discutere il caso con
      l'autore; repliche o scomposizioni si decidono allora, non si avviano automaticamente.
- Stesso seme, fold, dati, loss e budget dichiarato. Riportare epoche e ore effettive;
      non presumere una corsa da 40 ore. Confrontare minimi o media delle tre epoche piu'
      rapide solo come stima descrittiva, non come benchmark a condizioni controllate.
- Conservare `CompositeLoss` e pesi correnti durante le prove architetturali; la loro
      taratura operativa e' in 3.2. Stessa loss rende il confronto condizionato alla stessa
      ricetta, non prova che la ricetta sia ottimale per ogni architettura. Decisione
      dell'autore del 30/09: congelare anche il comportamento di normalizzazione
      documentato in 1.1 fino alla fine della campagna H, H6 compresa. Correzione e
      ribilanciamento saranno una fase successiva, non una modifica tra varianti H.
- Le conferme dei paper motivano le prove, non eliminano il rischio di selezione sulla
  validazione: anche grandi cambiamenti architetturali vengono scelti su dati finiti.
  Adottare le vittorie osservate come decisioni ingegneristiche; conservare verifica
  cronologica indipendente finale. Modificare la loss tra confronti non e' l'unico modo
  di sovra-adattare e, se fatto in una campagna separata, non e' di per se' scorretto.

Nuova numerazione decisa il 30/09 dopo la discussione. H1-H4 e i loro artefatti non
vengono rinominati; vecchie proposte H5-H9 confluiscono qui senza cancellarne il contenuto.

| versione | novita' | stato | costo per passo |
|---|---|---|---|
| 2 | mixer temporale | 40 epoche completate, mantenuto; base delle prove successive | misurare dal log, distinguere condizioni macchina |
| 3 | rumore sull'ingresso 0,05 | 40 epoche completate; rumore escluso dalle prove successive | usare cronologia, non presumere costo nullo |
| 4 | media dei pesi, `ema_decay: 0.999` | 40 epoche completate; EMA vince ogni epoca, val -0,102 su H2, MAE invariate | doppia validazione, sovraccosto non distinguibile su XPU |
| 5 | solo embedding per variabile, mixer spento | 04/10: esclusa, peggiore di H4 (loss corretta) a ogni epoca 0-5 e piu' costosa; report `agent/research/2026-10-04_h5_h5_1_h6.md` | passo XPU 0,96 s contro 0,57 di H4 (~1,7x), picco GPU 3,1 contro 2,2 GB |
| 5.1 | embedding + mixer | 04/10: esclusa, peggiore di H4 a ogni epoca 0-2 e piu' costosa di H5 | non misurata a macchina libera |
| 6 | ottimizzazioni che preservano il comportamento | 04/10: adottata. Cache di RoPE e maschere per forma della griglia (`cache_geometry`), uscita e 62 gradienti identici bit a bit sulla rete H4 reale; test `tests/test_window_gist_cache.py` | passo XPU H4 0,597 -> 0,573 s (circa -4%), `scripts/misura_passo.py` |
| 7 | pacchetto A: drop path + LayerScale | 05/10: esclusa, 40 epoche, val 1,514 contro 1,325 di H4 e peggiore su ogni MAE (t2m +4,4%, vento +6,6%, neve +4,1%); anche la loss di addestramento e' piu' alta, regime di sotto-adattamento; report `agent/research/2026-10-05_h7_esito.md` | passo XPU 0,584 s (+2%) |
| 8 | pacchetto B: sink + elaborazione locale finale | 06/10: esclusa, 40 epoche, val 1,318 contro 1,325 di H4 (-0,48%) ma MAE invariate entro 0,4% e nuvolosita' leggermente peggiore, a +19% di costo; report `agent/research/2026-10-06_h8_esito.md` | maschera sink da profilare con `scripts/misura_passo.py` prima del lancio; niente super-risoluzione |
| 9 | gated attention (arXiv:2505.06708) | 05/10: `configs/h_9_gated_attention.yaml` su base H4 con loss corretta, porta sigmoide per elemento dopo SDPA nei due rami, +524.288 parametri; alternativa al sink di H8. 06/10: all'epoca 25 val -1,66% su H4, migliore a ogni epoca; t2m -1,0%, vento -0,5%, neve -0,2%. Divario train/val 0,171 contro 0,140 di H4 (train stimata su 1024 finestre, rumorosa): nessun segno di sovra-adattamento sulla validazione, ma da riportare nel report. Prosegue fino a 40. Criterio di adozione fissato prima della fine: val almeno -0,5% all'epoca 39, almeno una fra t2m/vento/neve -0,5%, nessuna MAE peggiore oltre 0,5%, costo per passo entro +5%. bf16 rinviato su decisione dell'autore (06/10). Altre idee in `agent/research/2026-10-05_paper_llm.md` | non misurato a macchina libera |

**H5/H5.1:** per isolare l'alternativa al mixer, mantenere EMA spenta come H1/H2,
rumore spento e resto del banco identico. H1 = nessuno, H2 = solo mixer, H5 = solo
embedding, H5.1 = entrambi. Riutilizzare risultati storici solo con codice/dati/obiettivo
equivalenti. Un eventuale nuovo riferimento della loss richiede controlli coerenti, non
il confronto diretto dei numeri di loss vecchi e nuovi. EMA scelta con H4 si reintegra
successivamente in modo dichiarato; non attribuire all'embedding il suo effetto.
Il mixer attuale puo' mescolare variabili prima dell'embedding: non e' una dimostrazione
di antagonismo. H5.1 misura quella specifica composizione, non una copia esatta di Stormer.
Usare nomi di output distinti; per H5.1, ad esempio, `h_5_1_embedding_mixer`.

**H6:** testare equivalenza di output, loss e gradienti su casi deterministici, incluse
maschere/bordi, poi memoria, warmup e tempi a macchina libera. Le cache non possono
rendere obsoleti pesi dipendenti dal training. Precisione ridotta, kernel non equivalenti,
correzioni di bug e variazioni della loss NON sono ottimizzazioni neutrali da includere
silenziosamente. Conservare un riferimento originale e una versione ottimizzata.

**H7:** drop path e LayerScale agiscono entrambi sui rami residui e vengono studiati
insieme in CaiT. Si testa il pacchetto, non si assume che funzioni solo su reti profonde.
I valori storici `drop_path: 0.1` e `layer_scale_init: 1e-4` sono candidati, non ottimi
dimostrati per quattro blocchi: fissare una ricetta motivata prima della run. Saltare
fisicamente il calcolo di un ramo e mascherarlo dopo sono implementazioni da distinguere.

**H8:** sink per modulare l'attenzione e layer locale verso la fine per migliorare la
predizione, sempre sulla griglia dei target. Fissare prima posizione pre/post testa e
decoder scelto. La 3x3 densa esistente e l'alternativa separabile restano candidate;
partire dai benchmark, non presumere equivalenza o nitidezza migliore. Verificare il
costo della maschera sink; non e' il problema di cache streaming di StreamingLLM.
H8 parte dal riferimento congelato dopo H7: mantiene il pacchetto A solo se accettato,
altrimenti torna al precedente. Confrontare H8 con quel genitore e con il riferimento
comune della campagna; eventuale sottrazione di componenti misura effetti condizionati.

- [ ] **Prima di lanciare ogni versione**: impostare nel file le novita' tenute finora. In
      H5 spegnere il mixer, in H5.1 tenerlo; dopo adottare la combinazione scelta con
      rumore spento. Non cambiare H2/H3/H4. Verificare output liberi, parametri, dati,
      genitore, elenco completo delle modifiche e report della prova precedente.
- [ ] Dopo H4 pianificare H5/H5.1, H6, H7 e H8, con un tetto di tempo/RAM concordato.
      Per varianti plausibilmente onerose: benchmark di pochi passi, al massimo un'epoca
      dedicata per stimare il costo. Se supera il tetto, non lanciare 40 epoche: registrare
      "esclusa per costo", non "qualita' inferiore". Una singola epoca non misura la
      qualita' finale. Anche le prove escluse o interrotte hanno report e motivo di ripresa.
- [x] H5 (ex H8): collegato `model.variable_embedding` a `WindowGistSpec` tramite
      `build_network`. Default spento escluso dall'impronta per preservare le ricette
      precedenti; impronte H2/H4 verificate contro gli snapshot. Il mismatch storico
      H1 dovuto al rinomina atlas/window_gist resta preesistente, non risolto qui.
- [ ] Rimisurare sink, LayerScale, embedding e decoder a macchina libera; riprendere
      `Desktop\Altro\C_dev_resto\misura_migliorie_h.py` (era `C:\dev`) se disponibile e archiviare il protocollo nel repo.
      Le misure del 25/09 accanto a H2 non sono confronti hardware controllati.
      Da fare subito a fine H9: passo H4 contro H9 (criterio di adozione, entro +5%).
      bf16 e Muon (`training.optimizer: cmuon`) su XPU: rinviati dall'autore il 06/10.
- [ ] A fine gruppo: ricetta consolidata con le novita' tenute e confronto con H1.
      Report di chiusura della campagna in `agent/research/` (motivazione, protocollo,
      tabella H1-H9 con loss/MAE/costo, esclusioni con motivo, limiti: un seme, una
      validazione di 211 finestre, ~1,2 passate sui dati, bug di loss corretto il 02/10).
      Conservare la valutazione conclusiva prevista tramite `scripts/evaluate_model.py`,
      ma eseguire il test indipendente solo in 4-bis; un eventuale `--split test` sul
      fold 94 qui e' diagnostico e non guida scelte successive.

### 1.1 Verifica loss: anomalia da non nascondere

**Aggiornamento 02/10 (prevale sulla decisione del 30/09 sotto):** su richiesta
dell'autore `masked_mean` e' corretta in modo definitivo (peso espanso come i valori,
test di regressione in `tests/test_losses.py`); pesi invariati, nessuna altra modifica
alla loss fino alla fase 3.2. H2 e H4 si rilanciano da zero su XPU con
`configs/h_2_loss_corretta.yaml` e `configs/h_4_loss_corretta.yaml`: nuovo riferimento
della campagna. Le loss delle corse precedenti non sono confrontabili con le nuove.

Report riproducibile: `agent/research/2026-09-30_verifica_loss_broadcast.md`.

Controllo rapido del 30/09: H1/H2/H3/H4 hanno uguali pesi di loss, target e finestre
nella configurazione corrente; il training usa la stessa `CompositeLoss`. Non segue
pero' che sia ottimale, correttamente bilanciata o immune da bug.

Riproduzione eseguita con `.venv-local`: `gaussian_nll` su media, log-varianza e target
tutti zero di forma `(1, 9, 4, 4)` vale 0,9189385 senza maschera e 8,2704468 con pesi
tutti uno di forma `(1, 1, 4, 4)` (rapporto 9). `masked_mean` divide per `mask.sum()`
senza espandere il denominatore alle scadenze. Il dataset fornisce pesi spaziali `(H,W)`;
`CompositeLoss` riceve `(B,H,W)` e li estende a `(B,1,H,W)`, quindi il caso e' pertinente.
Le teste gaussiane e l'occorrenza senza maschera completa sono scalate per il numero
di slot; amount/fraction con maschere per slot no. Non e' una costante comune a tutta
la loss e puo' favorire alcuni obiettivi rispetto alla quantita' di pioggia/neve.

**Decisione confermata il 30/09:** completare H4, H5/H5.1, H6, H7 e H8 con la stessa
implementazione della loss, gli stessi pesi e nove scadenze sul banco attuale. H6 deve
preservare anche il comportamento storico, non correggerlo silenziosamente. Questa
scelta conserva un riferimento comune; non dimostra uniformita' dei contributi,
priorita' effettiva della neve o assenza di effetti sulla graduatoria delle architetture.

- [ ] Prima di riutilizzare confronti storici: verificare gli snapshot di codice delle
      corse precedenti e riprodurre sul batch reale il caso di broadcasting. Documentare
      eventuali differenze; non affermare equivalenza storica dal solo codice corrente.
      Durante la campagna mantenere metriche fisiche separate, soprattutto della neve.
- [ ] A campagna H conclusa, nella fase loss 3.2: aggiungere regressione broadcasting,
      correggere la normalizzazione e quantificare l'impatto; fissare il bilanciamento
      prima di riaddestrare da zero l'architettura scelta in output separati. Verificare
      le conclusioni sul nuovo riferimento: la graduatoria puo' cambiare. Non confrontare
      direttamente loss numeriche fra ricette diverse; metriche fisiche confrontabili
      solo con stessi dati, target e decodifica. Non cancellare i risultati storici.

Riproduzione minima (dalla radice del repo con l'interprete locale):

```python
import torch
from dwf.models.losses import gaussian_nll
values = torch.zeros(1, 9, 4, 4)
plain = gaussian_nll(values, values, values)
weighted = gaussian_nll(values, values, values, torch.ones(1, 1, 4, 4))
print(float(plain), float(weighted), float(weighted / plain))
```

Fatto il 25/09 senza addestrare:

- [x] Calibrazione isotonica della pioggia, verificata sulla validazione stimandola su meta'
      delle 211 finestre e misurandola sull'altra: errore di calibrazione 0,0121 -> 0,0101 in
      un verso, 0,0066 -> 0,0094 nell'altro; Brier invariato alla quarta cifra. **Nessun
      beneficio robusto dimostrato in questa prova**, non inutilita' generale.
- [ ] Decidere se spegnere la calibrazione per default in `evaluate_model.py`; separare
      stima di calibrazione/soglie e loro misura, con blocchi temporali e gap adeguati.

Da capire prima di intervenire:

- [ ] Pioggia su tutti i punti: MAE 0,220 mm contro 0,084 della persistenza sul test di H
      versione 1 (dato storico nel report del 25/09). Audit della definizione prima della
      diagnosi: `mae_mm_tutti` valuta il canale condizionale amount anche sui punti
      asciutti; non dimostra da solo pioggerella diffusa o doppia penalizzazione.
      Ricontrollare su validazione con decodifica operativa esplicita (3.2).

**Fine del punto 1:** H4-H8 concluse o escluse con motivo di costo, H5.1 decisa (01/10:
sospesa con H5 il 01/10, da rimisurare su XPU), report
di ogni prova, ricetta consolidata e costi confrontabili. Nessun obbligo di multiseme;
ambito dei risultati dichiarato. Congelare architettura e ricetta prima di feature 1-bis
e pilota 2/3.1, poi dati/loss/adattamento recente. Una verifica su scala/orizzonte diverso
dei finalisti resta un controllo di trasferibilita' da pianificare, non una ricerca di
semi. Il test indipendente resta chiuso fino a 4-bis; un nuovo paper riapre una nuova
versione di ricerca, non modifica retroattivamente i risultati.

## 1-bis. Feature fisiche: solo dopo i test delle migliorie di H

Non modificare H_1, H_2 o i loro checkpoint. Ogni feature richiede una configurazione
e una corsa separata, identiche alla migliore H salvo quella feature; scegliere sulla
validazione e verificare temperatura, neve, nuvole, vento, pioggia e costo. Il test del
fold 94 e' gia' stato letto per G/H: non spacciarlo per un nuovo test indipendente.

H riceve gia' il geopotenziale di superficie (`z`, convertibile in quota), maschera
terra/mare, vegetazione e orografia: con `topographic_radii: [2, 6]` vede pendenza N/S
ed E/O, rugosita', indice di posizione e rilievo locale a due scale. Montagna, collina
e pianura non richiedono etichette artificiali: sono combinazioni di quota e rilievo
gia' presenti. Verificare invece l'errore per fascia altimetrica e distanza dalla costa.

**06/10: preparate le tre corse** sulla ricetta H9 (H4 con loss corretta piu'
`gated_attention: true`, aggiunto a tutte e tre dopo l'adozione di H9):
`configs/h_feat_1_sole.yaml` (496 canali), `configs/h_feat_2_versante.yaml` (sole piu'
versante, 507, si confronta con la 1), `configs/h_feat_3_costa.yaml` (dal 07/10 sole piu'
costa, 497, si confronta con la 1; prima era H9 piu' costa, 407, mai lanciata). Collegati
`features.include_slope_exposure` (insolazione sul versante a t0 e ai 9 slot previsti,
piu' durata del giorno) e `features.include_coast_distance` (asinh(km/50), terra positiva,
calcolata sul dominio intero), spenti ed esclusi dall'impronta per default; impronte
H4/H8/H9 verificate invariate. Corretto prima dell'uso: l'insolazione TOA entrava in W/m2
(fino a ~1400) senza normalizzazione, ora e' frazione della costante solare
(`toa_insolation_ratio`); nessuna corsa l'aveva mai usata. Costo misurato per campione:
sole +34 ms, versanti +87 ms, costa una tantum 0,12 s, contro ~1,16 s di caricamento.
Lanciarle una alla volta, non in parallelo. Campione reale: "sole" verificato (496
canali finiti) dopo aver corretto gli istanti senza fuso dello store (commit `32eae6f`);
versante e costa verificati il 07/10 con `%TEMP%\dwf_bench\campione_1bis.py` (507 e 407
canali finiti; distanza dalla costa senza celle azzerate).

**Come si giudicano (deciso il 06/10, annotato nel contratto):** con la pioggia a 1 ora
su 6 la SWE fresca su 24 ore e la SEDI del contratto non sono calcolabili. Fino alla
fase 2 la metrica primaria della neve e' `sf_fraction_mae` di validazione, con
`tp_brier` e `tp_amount_mae_mm`; le altre MAE sono secondarie; limiti di regressione
del contratto (sezione 5). In piu' MAE e bias per fascia di quota nel dominio Dolomiti.

- [ ] Strumento di valutazione del contratto: MAE/bias per fascia di quota (< 700,
      700-1200, 1200-1700, > 1700 m) e dominio di focus, per scadenza; bootstrap a
      blocchi di 5 giorni; tabelle di contingenza e SEDI per le soglie di SWE quando la
      fase 2 rende disponibili le 24 ore. **07/10: fatto tutto tranne SEDI/contingenza**
      (`scripts/valuta_per_quota.py`); quelle si aggiungono con lo store a 6 ore.

- [x] **Geometria solare**: attivare in una nuova config `include_solar_geometry: true`.
      07/10: `h_feat_1_sole` completata, esito "da discutere" (val -1,18% su H9, neve e
      metriche fisiche invariate); **tenuta su decisione dell'autore**. `h_feat_2_versante`
      la include e si confronta con questa.
      Esistono gia' declinazione, coseno dello zenith e radiazione TOA per slot passati
      e futuri; ora sono spenti. Verificare tempi UTC, giorno/notte, solstizi,
      anti-leakage, memoria e tempo (aggiunge canali anche al mixer temporale), poi
      ablation alla pari con la H scelta.
- [x] **Esposizione del versante e durata del giorno**: calcolare da geometria solare,
      08/10: `h_feat_2_versante` peggiore del sole (val +1,25%, neve +0,5%, ~10% piu'
      lenta): esclusa per costo a qualita' non migliore; il codice resta, spento.
      quota/pendenze e latitudine; usare grandezze continue, con ombra notturna e
      poli trattati esplicitamente. Verificare unit tests su orientamento dei versanti,
      alba/tramonto, solstizi e anni bisestili; poi misurare il beneficio *aggiuntivo*
      rispetto alla sola geometria solare.
- [ ] **Distanza dalla costa e superficie**: derivare distanza e lato terra/mare dalla
      maschera esistente sulla griglia reale (km, non pixel a latitudini diverse);
      riusare coperture lacustri e vegetazione gia' disponibili, senza duplicarle.
      Testare coste, isole, laghi, bordi e terra/mare; misurare il beneficio residuo
      dopo i canali statici gia' attivi, per costa e interno separatamente.
- [ ] Ogni nuova versione usa un layout, statistiche e checkpoint propri; fare
      confronto su stessa finestra, fold, seme e budget. Non aggiungere campi di
      configurazione mentre una corsa, H4 inclusa, potrebbe richiedere `--resume`.

**Candidate aggiuntive (07/10, non pianificate).** Quota e terreno ci sono gia' in parte:
`geopotential` statico (quota media della cella), `sdor`/`slor`/anisotropia/angolo
(orografia sotto la griglia), copertura vegetazione alta/bassa e laghi, `snow_depth` dinamico,
piu' i descrittori topografici a due raggi. Mancano, in ordine di priorita' presunta per la neve:

- [ ] **Derivate termodinamiche** dai campi gia' presenti (nessun download): temperatura
      di bulbo umido e umidita' relativa a 2 m da `t2m`/`d2m`/`sp`, gradiente `t850 - t2m`,
      stima della quota dello zero termico da `t2m`/`t850`/`t500`. Sono i predittori
      classici della ripartizione pioggia/neve (`sf_fraction`); la rete potrebbe gia'
      ricavarli, va misurato.
- [ ] **Sollevamento orografico**: vento per gradiente del terreno (`u10`, `v10` sul pendio,
      meglio a 850 hPa). Oggi vento e pendenze entrano separati. Con 850 hPa serve un nuovo
      download ERA5 a livelli di pressione; `u`/`v` a 850 sono in ECMWF Open Data.
- [ ] **Stato del manto e del suolo**: densita' della neve (`rsn`, serve anche per passare da
      SWE a centimetri), temperatura della pelle (`skt`), temperatura e umidita' del primo
      strato di suolo (`sot`/`vsw` livello 1 in Open Data). Nuovo download ERA5 a 4 slot.
- [ ] **Livelli in piu'**: `t`/`q` a 925 e 700 hPa per il profilo vicino al suolo (quota neve).
- [ ] **Tipologia di terreno statica**: tipo di suolo (`slt`) e tipo di vegetazione alta/bassa
      (`tvh`/`tvl`) ERA5; download minimo, beneficio atteso basso (le coperture ci sono gia').
- [ ] **DEM ad alta risoluzione** (ipsometria della cella, frazione sopra 1500 m): non migliora
      la fedelta' al bersaglio ERA5 a 0,25 gradi; serve al passaggio verso la quota reale
      (downscaling del prodotto), da pianificare con il contratto 0-bis, non come feature H.

Tutte le variabili dinamiche devono esistere anche in ECMWF Open Data (verificato il 07/10
sul catalogo IFS per `rsn`, `skt`, `sot`, `vsw`, `t`/`q`/`u`/`v` a 925/850/700). Decidere
ordine e raggruppamento dopo l'esito delle tre corse 1-bis; ogni corsa costa ~20 h di XPU.

**Uscita:** esito separato per Sole, versante/durata e costa/superficie, con metriche
neve/meteo e costo. Nessun beneficio presunto e nessun checkpoint storico sovrascritto.

## 2. Pioggia e neve sulle 6 ore precedenti lo slot

**Prerequisiti:** contratto 0-bis e ricetta H scelta dopo 1/1-bis. Fino ad allora ogni
prova resta sulla pioggia di 1 ora, per restare confrontabile con H1. Prima il mese
pilota e la verifica GRIB di 3.1, poi download completo e nuova baseline: non impegnare
lo storico prima di provare compatibilita', spazio e significato degli accumuli.

Motivo: nei prodotti ECMWF esaminati il 25/09 erano disponibili passi 0, 3 e 6 ore,
non l'accumulo orario necessario alla ricetta corrente (`accum_window_hours: 1`).
Riverificare prodotto, corsa, parametro e intervallo GRIB prima di generalizzare.
Le sei ore permettono una definizione temporale allineabile, non valori identici fra fonti:

- ECMWF: valore al passo 6 della corsa partita 6 ore prima, se il GRIB conferma
      accumulo 0-6 ore; controllare step iniziale/finale, unita' e latenza di pubblicazione;
- ERA5: somma dei 6 valori orari da t-5 a t, ognuno copre l'ora precedente.

In piu' il modello vedra' tutta la pioggia, non 1 ora su 6. La definizione non dipende dalla
griglia, quindi regge un futuro aumento di risoluzione. In entrambe le fonti la pioggia e'
un campo di previsione a breve, non un'osservazione.

- [x] Ingestione (commit `4b93281`): `accumulation_instants(..., "precedente")` e
      `trailing_accumulation_times` danno la finestra che termina sullo slot, anche a
      cavallo di mezzanotte e di mese; `read_accumulated(..., alignment=)` legge in quel caso
      anche il file del mese prima. Il comportamento centrato resta identico.
      Test: `tests/test_ingest.py::TestFinestraPrecedente`, `tests/test_slots.py`.
- [x] Collegare alla configurazione (06/10): `time.accum_alignment` (`centrata` di default,
      escluso dall'impronta se centrata; impronte H4/H8/H9 invariate) passato da
      `ingest_month` a `read_accumulated`; `hourly_hours` usa `trailing_required_hours`;
      con `precedente` il download aggiunge l'ultimo giorno del mese prima dell'inizio.
      Test: `tests/test_download.py::TestFinestraPrecedente`.
- [x] Nuova configurazione con `accum_window_hours: 6` e `accum_alignment: precedente`:
      pipeline riprendibile in `scripts/aggiorna_accumulo_6h.py`, con store separato e
      manifest mensile.
- [x] Prova su un mese reale (06/10, `configs/pilota_6h.yaml`, gennaio 2021 piu' il 31/12/2020,
      solo tp/sf e t2m): 331,5 MB in 7 min al CDS, ingestione 44 s, store 48,5 MB.
      `scripts/verifica_pilota_6h.py` confronta lo store con la somma diretta dei GRIB orari:
      01/01 00 UTC (attraversa il cambio d'anno) e 15/01 12 UTC identici, scarto 0.
      **Difetto trovato e corretto:** il GRIB mensile ERA5 contiene anche le ore del mese
      adiacente riempite di NaN; la somma prendeva il primo file con quell'istante e lo slot
      delle 00 del primo del mese usciva NaN. Ora si usa il file con dati finiti, altrimenti
      errore esplicito (test in `tests/test_ingest.py::TestFinestraPrecedente`).
      Proiezione storico: ~295 mesi, ~86 GB di GRIB tp/sf (130 GB liberi il 06/10),
      ~25 h di CDS in sequenza, ~3,6 h di ingestione: cancellare i GRIB dopo verifica.
      Rete con proxy: il CDS richiede `REQUESTS_CA_BUNDLE` con le radici di Windows
      esportate in PEM (solo nel processo), altrimenti `CERTIFICATE_VERIFY_FAILED`.
- [ ] Riscaricare `tp` e `sf` ERA5 per tutte le 24 ore dal 2002 in poi, **piu' dicembre 2001**
      per lo slot delle 00 del 1 gennaio 2002. **In corso dal 06/10**: gennaio 2002 verificato
      (124 slot finiti), poi prosegue dal manifest (07/10 ore 21:15: 96/296, fino a 2009-12,
      ~9 mesi/ora, 124 GB liberi; 08/10 ore 18:45: 186/296, fino a 2017-06, 121 GB liberi).
      GRIB e sidecar `.idx` cancellati dopo la verifica.
- [ ] Reingerire solo `tp` e `sf`, con impronta dei dati nuova; ricalcolare le statistiche di
      normalizzazione (la cache ha una chiave nuova da sola).
- [ ] Riaddestrare H come nuova versione con le migliorie tenute. Cambia anche il bersaglio:
      il modello prevedera' la pioggia di 6 ore. Il confronto con le versioni precedenti
      sulla pioggia non e' piu' diretto; su temperatura, vento e nuvole confrontare stessi
      istanti e unita', dichiarando che e' cambiato anche un ingresso del modello.
- [ ] Stesso trattamento nell'archivio ECMWF: passo 6 della corsa di 6 ore prima.

**Uscita:** store e catalogo versionati, statistiche e fingerprint nuovi, accumuli
verificati e baseline addestrata con la loss invariata; i vecchi store restano confrontabili.

## 3. Dati di oggi (esperimento I, ECMWF Open Data)

Codice di riferimento: `src/dwf/data/operational.py`, `scripts/archivio_operativo.py`,
`tests/test_operational.py`. Scaricamento per intervalli HTTP gia' verificato identico byte
a byte al download completo nella prova storica; non generalizzare il risparmio a tutti
i prodotti. Controllare git per le modifiche locali e `scripts/raccogli_operativo.py`.

**Deciso il 25/09: solo corse dal 12/05/2026**, quando anche le 06 e le 18 hanno tutte le 15
variabili secondo la verifica storica; riverificare la copertura effettiva. Nessun
riempimento silenzioso. Recuperare 21 slot utilizzabili e contigui; i 364 istanti in comune
con ERA5 fra il 12/05 e l'11/08/2026 sono un campione storico da verificare, non prova
di copertura invernale o di compatibilita' completa.


### 3.1 Raccolta, conversione e baseline operativa

Prerequisiti: contratto 0-bis; il collector continua anche durante le ablazioni.
Il pilota GRIB e il mese pilota del punto 2 devono precedere lo storico completo.

- [ ] **Raccolta quotidiana da verificare e mantenere**: 06/10 trovata ferma dal 27/09 senza
      processo attivo (23 GRIB dal 21 al 27/09); riavviata con `--max-attempts 4`, recupera
      da AWS le corse piu' vecchie di 2 giorni. Manca ancora il riavvio automatico. Il
      collector e' gia' stato
      avviato in precedenza; controllare processo, manifest e ultimo successo prima di
      lanciarne un'altra copia. Processo persistente UTC che riprova
      le corse 00/06/12/18 non ancora pubblicate, registra errori senza fingere
      successo, salva manifest con checksum e prosegue dopo riavvio senza riscaricare
      file integri. Controllare almeno una corsa vera, log, stato del processo e
      comportamento con server temporaneamente indisponibile. Pianificare il riavvio
      automatico del processo se il PC viene riavviato: un terminale aperto da solo
      non lo garantisce.
- [ ] Smoke reale downloader: riprodurre il caso storico HTTP 404 del 25/09 e verificare
      che una corsa non pubblicata risulti `in attesa`, senza falso successo/file parziale.
- [x] Smoke reale collector (06/10): nel ciclo la corsa 06z non ancora pubblicata e' risultata
      `in attesa` (404), senza file parziali; le tre corse precedenti scaricate e verificate.
      Verificare il medesimo 404 nel ciclo di riprova, dopo la
      correzione gia' introdotta; non confondere il test del downloader con quello del loop.
- [ ] Ripristinare almeno 21 slot consecutivi verificati da un archivio storico
      affidabile, oppure attendere che la raccolta locale li accumuli: il portale
      ufficiale conserva circa 12 corse (2-3 giorni), non abbastanza da solo.

- [ ] Verifica fisica: griglia 261x401, unita' di misura, latitudini decrescenti da 75 a 10,
      istanti validi.
- [ ] Scostamento ERA5 contro ECMWF sui 364 istanti in comune, per variabile. Senza questa
      misura un degrado su dati di oggi verrebbe attribuito al modello per errore.
- [ ] Pioggia e neve: dipendono dal punto 2; fino ad allora il confronto vale per le altre
      13 variabili.
- [ ] Vincoli: store separato da ERA5, provenienza su ogni slot, nessuna previsione
      operativa nei dati di addestramento (decisione del 22/08).
- [ ] Accesso: Amazon S3 risponde `503 Slow Down` a raffiche, a volte per minuti;
      `data.ecmwf.int` ha risposto. Valutare quale usare come sorgente principale.
- [ ] Contabilita' spazio del solo periodo dal 12/05/2026.
- [ ] Convertire i GRIB raccolti in store/canali nell'ordine del layout di H;
      oggi lo script salva soltanto GRIB e manifest. Fornire anche i campi statici,
      confrontare i 15 campi con ERA5 e rifiutare slot incompleti. Lo script di
      previsione attuale legge solo lo store ERA5 e rende pubblici solo temperatura,
      pioggia e neve: rendere disponibili anche nuvole e vento gia' previsti da H,
      secondo la scelta delle uscite in 0-bis.
- [ ] Prova completa dopo conversione e baseline del punto 2: finestra di 21 slot
      consecutivi che termina all'ultimo istante realmente disponibile, previsione del
      modello e decodifica nelle unita' del contratto. Non richiedere uno slot "di oggi"
      non ancora pubblicato; mostrare origine, emissione, validita' e anzianita' dati.

**Uscita:** pipeline dalla corsa pubblicata alla previsione, verificata su un caso reale,
con errore esplicito su dati incompatibili. I GRIB integri non bastano a superare questo gate.

### 3.2 Custom loss sul prodotto e sui dati scelti

Prerequisiti: uscite e metriche di 0-bis, accumuli a 6 ore e baseline dei punti 2/3.1.
Correzione della normalizzazione in 1.1 e taratura della loss sono rinviate a questo
blocco per decisione dell'autore: nessun cambio durante la campagna H, nemmeno in H6.
Separare la correzione tecnica dalla scelta dei pesi e conservare un riferimento della
baseline precedente prima di introdurre altri termini. Se l'orizzonte cambia poi in 4,
ricontrollare scale dei gradienti e benefici: non presumere trasferibilita' a 28 slot.

- [ ] **Rivalutare la custom loss dopo la scelta delle uscite e della pioggia a 6 ore**:
      riprendere `logs/norme_perdita_f_fold00.json`, `agent/stato_repo_19_Agosto.md`,
      `docs/ESPERIMENTI.md` e `agent/research/2026-09-25_archivio_todo.md`. La misura F
      esiste, ma non trasferisce automaticamente pesi o benefici a H. Il peso neve 2,0
      era una proposta motivata da gradienti, non una vittoria validata. Conservare
      questi risultati con configurazione, fold, seme e comandi riproducibili.
- [ ] Audit di quantita' e probabilita': `water_budget` corrente confronta quantita'
      log1p normalizzate, non un bilancio idrologico in mm. Distinguere media spaziale
      in mm da volume integrato con area delle celle, e controllo aggregato da
      localizzazione degli eventi. Valutare se correggerlo, usarlo solo come diagnostico
      o rinviarlo: nessuna attivazione obbligatoria.
- [ ] Definire e verificare la decodifica operativa di pioggia/neve: combinazione di
      occorrenza, quantita' condizionale e frazione neve, trasformazioni inverse e unita'.
      Probabilita' x quantita' non e' automaticamente una media fisica corretta se amount
      stima un valore nello spazio logaritmico. Neppure probabilita' di pioggia x frazione
      di neve e' automaticamente una probabilita' calibrata di nevicata. Testare significato,
      maschere, zeri, estremi e neve mista prima di usare quelle uscite come metriche.
- [ ] Misurare nuove norme dei gradienti con `scripts/misura_norme_perdita.py` sul layout
      scelto, piu' lotti e fasi di training; collegare i candidati agli errori su validazione.
      Includere i termini gia' disponibili (spectral, gradient, tendency, water_budget,
      elevation_bias) e i pesi per target; pesi a zero finche' non giustificati.
- [ ] Dichiarare metrica primaria coerente con il difetto, limiti neve/meteo e budget;
      provare un solo termine o peso per corsa a pari dati/fold/seme/budget. Nuovi test
      di segno, unita', maschere e compatibilita' a peso zero. Scegliere sulla validazione,
      stimare incertezza per blocchi/eventi; altre repliche solo se concordate con l'autore
      in caso dubbio, non requisito automatico. Niente scelta sul
      test del fold 94. Conservare anche esiti negativi e ipotesi rinviate.
- [ ] Candidati dai paper approvati il 06/10 (`agent/research/2026-10-05_paper_llm.md`):
      supervisione spettrale e in frequenza per variabili a molti zeri (PredHydro-Net,
      arXiv:2606.08563), pesi della loss da eventi osservati (arXiv:2606.25937). La nota
      storica "lo spettrale peggiora l'occorrenza" va riverificata su H, non presunta.

**Uscita:** ricetta validata oppure motivazione per mantenere la loss di base. Nessun
obbligo di aggiungere penalita' se non migliorano l'utilita' operativa.

### 3.3 Clima recente, neve e adattamento a modello fissato

Il progetto studia previsioni meteo e robustezza nel clima che cambia, non attribuzione
causale del riscaldamento o previsione automatica del rischio valanghe. L'architettura
consolidata resta fissa in questa fase; cambiano in modo tracciabile campioni, finestre
di training e politica di aggiornamento. Modello fisso non significa pesi immutabili.

- [ ] Quantificare l'evoluzione osservata nelle Dolomiti con fonti documentate (ARPAV,
      Meteotrentino, servizi provinciali, serie omogenee e letteratura). Separare quota
      neve, zero termico, neve fresca e altezza del manto. Non dedurre un trend locale
      preciso da una media alpina o da impressioni sulle app meteo.
- [ ] Misurare errori e affidabilita' per inverni/periodi recenti, fasce di quota e regimi
      termici, inclusi neve umida e transizione pioggia/neve. Confrontare serie omogenee
      ed evidenziare cambiamenti di stazioni, sensori o rianalisi che imitano un trend.
- [ ] Confrontare, dopo H8, storico completo, finestre recenti e campionamento che pesi
      il passato recente, senza eliminare automaticamente eventi rari del passato.
      Protocollo walk-forward: addestrare solo sul passato di ciascun periodo valutato,
      statistiche e taratura incluse; nessuna finestra gia' usata nel training puo'
      diventare retroattivamente test indipendente. La sola data come feature non prova
      adattamento climatico, e avere dati realtime non aggiorna da solo i pesi.
- [ ] Definire cadenza di aggiornamento, confronto con una versione congelata, criteri
      di promozione e rollback; misurare se aggiornare migliora i regimi recenti senza
      perdere skill sugli eventi nevosi rari. Conservare versione dei dati e dei pesi
      disponibili a ogni emissione, oltre al confronto con IFS e riferimenti operativi.

**Uscita:** evidenza riproducibile su robustezza e aggiornamento recente, senza promettere
che uno storico piu' corto o una rete piu' grande risolvano automaticamente il cambiamento.
Fonte iniziale: [Matiu et al., 2021](https://tc.copernicus.org/articles/15/1343/2021/),
trend della neve alpina e variabilita' per regione/quota; non prova del nostro skill.

## 4. Orizzonte a 7 giorni

Prerequisiti: baseline operativa, contratto uscite e decisione sulla loss. La pipeline
breve deve funzionare prima di investire in un training completo a sette giorni.

- [ ] Configurazione dedicata con 28 slot di uscita invece di 9; valutare una storia
      d'ingresso piu' lunga come prova distinta. A quattro slot equidistanti al giorno,
      verificare esplicitamente +6 fino a +168 ore, timestamp e nessun look-ahead.
- [ ] Misurare memoria e tempo per passo prima di lanciare 40 epoche.
- [ ] Baseline a 7 giorni: persistenza diurna e climatologia, per scadenza.
- [ ] Da paper (06/10): se i 7 giorni passano a previsioni a passi, valutare self-output
      fine-tuning (arXiv:2607.21080); decoder continuo per scadenza e risoluzione (CSTF,
      arXiv:2608.25823) come ricerca successiva, per i punti delle Dolomiti.

**Uscita:** modello e decodifica congelati dopo selezione sulla validazione, con
metriche neve/meteo per scadenza e costo misurato. Passare poi alla verifica indipendente.

## 4-bis. Accettazione indipendente ed esercizio quotidiano

Questi punti sono obbligatori per dichiarare previsioni utili, non note a bassa priorita'.
Date, soglie e localita' sono quelle fissate in 0-bis; se mancano, il gate resta aperto.

- [ ] Replay storico senza look-ahead: a ogni emissione usare solo dati gia' pubblicati,
      registrando run time, valid time, download/disponibilita' e versione della fonte.
      L'assenza di prove sulla disponibilita' storica va dichiarata, non sostituita con ERA5.
- [ ] Confrontare con IFS, persistenza diurna e climatologia agli stessi istanti e per
      stessi accumuli/scadenze; verificare copertura IFS a +168 h. Climatologia stimata
      dal training, non dal test; soglie/calibrazione fissate senza usare l'holdout.
- [ ] Aprire il nuovo holdout solo dopo il congelamento; verificare inverni, eventi di
      neve e pioggia mista, fasce di quota e localita', osservazioni indipendenti e
      numerosita'. Riportare quantita'/bias, Brier/affidabilita', eventi mancati/falsi
      allarmi e intervalli di incertezza. Confronto H1 conservato dove compatibile;
      per target cambiati non presentare differenze come ablation della sola architettura.
- [ ] Se il risultato fallisce i criteri, non dichiarare il prodotto pronto. Se viene
      usato per nuove scelte, quel periodo diventa sviluppo e serve un altro holdout.
- [ ] Misurare anzianita' ingressi e latenza completa pubblicazione-download-inferenza;
      provare l'esercizio quotidiano per un periodo concordato. Definire disponibilita'
      minima, avvisi di dati obsoleti/mancanti, comportamento fail-closed o fallback
      esplicito, logging, riavvio del PC e recupero di corse saltate senza duplicazioni.
      Inferenza: valutare quantizzazione dopo l'addestramento (INT8 su NPU via OpenVINO,
      arXiv:2610.02511) come cambio dichiarato, verificato contro la versione float.
- [ ] Verificare l'output pubblicato: orari UTC/locali, intervalli di accumulo, unita',
      incertezza, provenienza e limiti della griglia in montagna. Non presentare stime
      puntuali di neve in cm come misurate se dipendono da densita' non verificata.
- [ ] **A fine di tutto (deciso il 06/10): rifare H7** (drop path + LayerScale) sulla
      ricetta finale e con un budget di molte passate sui dati. Nella campagna H ha perso
      perche' con circa 1,2 passate la rete sotto-adatta; e' una regolarizzazione, utile
      solo se il divario train/val cresce. Report `agent/research/2026-10-05_h7_esito.md`.

**Uscita:** rapporto di accettazione con limiti e benchmark, piu' procedura riproducibile
di emissione e recupero guasti. Una buona loss o una demo riuscita non bastano.

## 5. Seconda fonte e traduttore da satellite

- [ ] Censire GFS/GDAS: seconda analisi indipendente; la differenza fra le due stima
      il disaccordo tra fonti, non automaticamente l'incertezza calibrata sugli ingressi.
      Verificarne l'utilita' contro riferimenti indipendenti prima di usarla come confidenza.
- [ ] Leggere GraphDOP (arXiv:2412.15687) prima di qualsiasi prototipo.
- [ ] Prototipo del traduttore su una sola variabile: nuvolosita' da NWC SAF contro `tcc`
      di ERA5. Se non funziona qui, non funzionera' sulle altre. Punto di partenza possibile:
      `src/dwf/fusione_satellite/` (tenuto per questo, deciso il 25/09).

## 6. Da verificare: problemi noti non risolti

I requisiti di latenza, replay, holdout, confronto IFS, +168 h e riavvio sono stati
promossi a gate in 0-bis/4-bis, non eliminati. Risolvere ogni problema qui prima della
fase che ne dipende; sicurezza subito, benchmark e pulizie solo a macchina libera.

- [ ] Un test della suite fallisce a volte (1 volta su 5 esecuzioni il 25/09, non
      catturato). Ripetere la suite con `-rf` fino a catturarlo.
- [ ] `tests/test_solar.py` e' stato riscritto prima del 25/09 (344 righe cambiate, molte
      tolte): il vecchio file confrontava con valori astronomici indipendenti. Controllare
      che i test attuali non verifichino solo la coerenza interna.
- [ ] Token CDS: in agosto e' stato scritto in chiaro in una conversazione. Verificare che
      sia stato ruotato.
- [ ] Quota del modello a Vigo di Cadore 1463 m contro 951 reali (`STATE.md`): limite della
      griglia a 0,25 gradi, rilevante per le previsioni locali in montagna. Riverificare
      quota e cella, quantificare l'effetto sulla neve; eventuale correzione locale e'
      una nuova prova da validare, non un aggiustamento arbitrario delle previsioni.
- [ ] Satellite `msg_clm_griglia.zarr`: discrepanza sui conteggi (25.727 validate contro
      25.679 + 60 scritte), da chiarire prima dell'uso.

## 7. Report, ricerca autonoma, documenti e git

- [ ] Per ogni esperimento terminato, interrotto o escluso per costo produrre una pagina
      in `agent/research/` prima di considerarlo chiuso. Convenzione suggerita:
      `YYYY-MM-DD_<run>_report.md`. Non e' necessario un nuovo generatore PDF: riusare
      Markdown e artefatti esistenti; il sommario breve rimanda a dati e grafici completi.
      Contenuto minimo: domanda, paper/versione e differenze locali; genitore e pacchetto;
      config effettiva, seme, split, dati/fingerprint; codice Git e snapshot; comando,
      log ed esito; metriche per target/scadenza; tempo, RAM, hardware/thread; limiti,
      regressioni e decisione con prossima azione. Anche i risultati nulli sono risultati.
- [ ] Verificare prima del lancio che `registro/` catturi comando, config, stato Git,
      codice effettivo e output completo. Un commit da solo non descrive un worktree
      sporco: conservare patch o snapshot e checksum. Non cancellare il registro;
      proteggere checkpoint e log con backup e non archiviare segreti. Tenere H1-H4
      immutabili come esperimenti, spiegando separatamente la config H3 successivamente
      modificata. Nessun commit/push/merge automatico senza la relativa autorizzazione.
- [ ] Consolidare tabella comparativa e grafici generati dagli artefatti, distinguendo
      storico, esperimenti a seme singolo, benchmark controllati e stime. Preservare la
      relazione vecchi ID -> nuovi ID; non rinumerare i risultati gia' prodotti.
      Documento di ricerca autonomo, predisposto a futura tesi/pubblicazione, senza
      presupporre relatore, affiliazione o risultato state of the art gia' conseguito.
- [ ] Per nuovi paper: scheda con fonte primaria, compito/dati/costo originali, risultati
      e limiti, ipotesi trasferibile a H e test discriminante. Riaprire una versione della
      campagna solo dopo decisione esplicita; non alterare il confronto in corso o il
      significato di una configurazione storica. Attribuire correttamente idee e codice.

- [ ] Riscrivere `agent/STATE.md` sullo stato attuale (fermo al 19/08).
- [ ] Aggiungere a `agent/DECISIONS.md` la decisione D13: H vince per architettura, non per
      sola taglia come ipotesi sostenuta dai confronti, non prova definitiva: includere
      misure G2, interruzione precoce, un solo seme e consultazione del test.
- [ ] Push e merge: ricontrollare branch, diff e commit locali (16 sul branch
      `traccia-codice-e-rinomina-window-gist` era la fotografia del 25/09). H2 e' finita:
      riprendere la decisione con l'utente, senza push o merge autonomi.
      Da consolidare anche gli altri branch locali: `cache-normalizzazione-correzioni-h`,
      `campionamento-a-blocchi`, `esperimento-i-archivio-operativo`, `integrazione`,
      `regolarizzazione-e-archivio-esteso`, oltre a `main`.

## 8. Infrastruttura, bassa priorita'

- [ ] Collegare `window_block` allo YAML e misurare il prezzo statistico: con blocco 16
      un'epoca vede 64 posizioni temporali invece di 1024.
- [ ] Una epoca di G sotto Ultimate Performance, per avere i minimi sullo stesso piano.
- [ ] GPU Intel Arc via torch XPU: da misurare, in un ambiente separato da `.venv-local`.
- [ ] Capire perche' gli operai paralleli non aiutano la lettura.
- [ ] Cache `__pycache__` copiate dal vecchio PC: i traceback mostrano percorsi di
      `C:\Users\gabri\...`. Innocue, ma confondono; cancellarle a macchina libera.

## Avvertenza per chi lavora qui

Il 25/09 alle 14:55 otto file sono stati riscritti con versioni vecchie, nello stesso
secondo: un editor aveva in memoria copie precedenti e le ha salvate. Ripristinati da git
senza perdite. Prima di modificare un file del repo aperto nell'editor, verificare che il
contenuto mostrato coincida con il disco (`git diff`, impronta del file).

## Voci storiche non riprese

- [ ] Riesaminare l'archivio e `PLAN.md`: piani di agosto su bracci B/F fold 13, perdite
      fisiche, geometria solare, modello 20 -> 10 giorni, Meteosat e gap Cloud Mask.
      Assegnare a ogni voce un esito tracciabile (gia' conclusa, assorbita con riferimento,
      da fare, rinviata con condizione). Non eseguire vecchi piani alla cieca e non
      eliminarli perche' non compaiono nel percorso principale.

## Tracciabilita' della riorganizzazione del 30/09

| Blocco precedente | Collocazione attuale |
|---|---|
| Preparazione H3 e confronto H2/H3 | 0: completati, ricetta storica conservata; report da consolidare |
| H2-H4 storiche, benchmark, consolidamento e test finale | 0/1; test indipendente in 4-bis |
| Vecchia H5 drop path + vecchia H7 LayerScale | Nuova H7: pacchetto A |
| Vecchia H6 sink + vecchia H9 rifinitura | Nuova H8: pacchetto B, decoder alla griglia dei target |
| Vecchia H8 embedding per variabile | Nuove H5/H5.1: sostituzione e possibile complementarita' col mixer |
| Ottimizzazioni equivalenti prima sparse | Nuova H6; verifiche di equivalenza, non nuove capacita' |
| Calibrazione e anomalia pioggia | 1: conclusioni ridimensionate, diagnosi ancora aperta |
| Sole, versante, durata, costa, superficie | 1-bis, tutte le prove conservate |
| Accumuli 6 ore e storico completo | 2, preceduti da contratto e pilota |
| Scelta uscite e custom loss | 0-bis e 3.2, con tutte le fonti storiche |
| Collector, due smoke 404, 21 slot, GRIB, confronto ERA5, accesso e spazio | 3.1 |
| Sette giorni, memoria/tempi, baseline | 4 e 4-bis |
| IFS, replay, latenza, holdout e riavvio | 0-bis/4-bis: requisiti obbligatori |
| GFS/GDAS, GraphDOP, NWC SAF | 5, ricerca opzionale conservata |
| Test intermittente, test solari, token, quota, conteggi satellite | 6 |
| STATE, D13, branch/push/merge | 7, con autorizzazione esplicita |
| window_block, piano energetico, Arc XPU, worker, cache | 8 |
| Vecchi piani non chiusi | Voci storiche non riprese: inventario da riconciliare |

## Fonti per il protocollo e le ipotesi

- [Stormer](https://arxiv.org/abs/2312.03876): embedding meteorologico e ablazioni;
      sostiene H5 come ipotesi, non prova la sostituzione del mixer H2.
- [CaiT / LayerScale](https://arxiv.org/abs/2103.17239): interazione fra profondita',
      drop rate e scala residua; motiva H7, non il valore ottimo per quattro blocchi.
- [Stochastic Depth](https://arxiv.org/abs/1603.09382): distinguere salti reali del
      calcolo da mascheramento a posteriori; risparmio non automatico nel nostro codice.
- [StreamingLLM](https://arxiv.org/abs/2309.17453): contesto originale dei sink, diverso
      dall'attenzione spaziale di H; nessuna garanzia di beneficio meteorologico.
- [MobileNet](https://arxiv.org/abs/1704.04861): convoluzioni separabili come opzione
      di costo, non equivalenza funzionale a una convoluzione densa.
- [NIST: disegni fattoriali](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3332.htm):
      effetti e interazioni; una vittoria del pacchetto non attribuisce meriti individuali.
- [Cawley e Talbot](https://jmlr.org/papers/v11/cawley10a.html) e
      [Bouthillier et al.](https://arxiv.org/abs/2103.03098): bias di selezione e variabilita'.
      La scelta di un seme unico riduce il costo ma non annulla questi limiti.

## In fondo: allargare la finestra vista dal modello

Decisione dell'autore dell'08/10: per ora si lavora con dominio (lat 10-75 N, lon 40 W-60 E)
e finestra d'ingresso attuali, piu' veloci. Quando la catena in tempo reale funziona e il
dataset operativo e' fissato:

- [ ] allargare il dominio verso ovest e nord (a 4-7 giorni il tempo sulle Dolomiti dipende
      da masse d'aria oggi oltre 40 W), fino al globo se serve per i 7 giorni;
- [ ] valutare una finestra temporale d'ingresso piu' lunga dei 21 slot attuali;
- [ ] misurare memoria, tempo per passo e guadagno per scadenza prima di 40 epoche.
