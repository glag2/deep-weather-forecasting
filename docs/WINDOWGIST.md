# WindowGist: ricetta corrente, addestramento, valutazione

WindowGist e' la rete nata dagli esperimenti A-H; H era l'ultimo esperimento, non un modello a parte.

Stato al 05/12/2026 nella sezione 0 (ricetta congelata per P e cosa si e' misurato dopo); le sezioni 1-8 descrivono la
ricetta del 21/10 (7 giorni, T0) e restano come storia. Il piano di lavoro e le decisioni stanno in
[agent/todo.md](../agent/todo.md); l'esercizio in tempo reale in [OPERATIVITA.md](OPERATIVITA.md);
le scelte di architettura originarie in [window_gist_architettura.md](window_gist_architettura.md).

## 0. Ricetta congelata per P (23/11/2026)

`h_6h_5g_finale` (`configs/h_6h_5g_finale.yaml`, impronta 750c26951e69), epoca 45 del fold 94,
validazione 2,3579; accanto, come rete di sicurezza, `h_6h_5g_base40` (la stessa ricetta a 5
giorni senza satelliti, campi in quota e stazioni). Impronte in `configs/congelamento_p.json`.

| Voce | Ricetta congelata | Rispetto al 21/10 |
|---|---|---|
| Uscita | 20 slot da +6 a +120 h; stessi bersagli e teste delle sezioni 1 e 3 | 5 giorni invece di 7 (02/11) |
| Ingressi a griglia | 687 canali: i 523 della base a 5 giorni, 44 da satellite (nuvole Meteosat CLM e loro disponibilita' su 21 slot, neve da satellite ed eta' del dato), 120 in quota (u e v a 850 e 700 hPa, q a 850 hPa, 21 slot e tendenze) | +164 |
| Stazioni | 1.470 stazioni (DWD, GeoSphere, MeteoSvizzera, Bolzano, ARPAV) come token con posizione e quota esatte: temperatura e pioggia a 6 ore negli slot d'ingresso; in addestramento una parte, fino al 50%, si spegne a caso | nuove (prova A23) |
| Rete | `window_gist` come nella sezione 3, piu' il modulo delle stazioni: 10,56 milioni di parametri | +0,64 M (ingressi in piu' e stazioni) |
| Addestramento | fold 94, Muon per testa, passo 3e-4 con 1% di riscaldamento, dimezzato dopo 4 epoche senza miglioramento fino al 5% del pieno; al piu' 200 epoche, arresto dopo 30 senza miglioramento; EMA 0,999; 1024 finestre per epoca | passo sul plateau invece del coseno |
| In esercizio | ultime 21 analisi IFS corrette verso ERA5 per cella e ora UTC (`datasets/correzione_ifs_era5_quota.npz`), IMERG Late, CLM MSG a 0 gradi, neve VIIRS di NOAA-20, stazioni in tempo reale | |
| Prodotto al punto | interpolazione bilineare e gradiente -0,56 C/100 m fino a 951 m (`src/dwf/punto.py`) | |

Risultato e limiti misurati (dettagli in
[2026-11-20_finale_esito.md](../agent/research/2026-11-20_finale_esito.md)):

- contro la prova in quota, con ingressi IFS, migliora pioggia, nuvole, vento, neve e temperatura
  sul dominio, pioggia e vento nelle Dolomiti, e nulla peggiora oltre l'1%;
- dopo l'epoca 45 la validazione risale soprattutto per il vento: l'incertezza stimata si
  stringe piu' degli errori;
- ai fondovalle vicino a Vigo l'errore di temperatura a +24 h ha P50 1,75 C e P95 4,74 C, quanto
  ERA5 stesso portato al punto: il limite e' la griglia; dentro +-1,96 sigma cade il 77% delle
  osservazioni a +24 h e il 95% a +120 h;
- alla cella di Vigo gli ingressi IFS d'inverno sono di notte 2-4 C piu' freddi di ERA5, oltre la
  correzione per ora; una correzione stimata solo d'inverno e' stata scartata (peggiora le
  Dolomiti).

### 0.1 Dopo il congelamento (05/12/2026)

- **R** (01/10/2023-30/09/2025), aperto una volta il 23/11 con la stessa ricetta sul fold 82
  (D36): contro la persistenza -42% di errore di temperatura e -55% di Brier della pioggia sul
  dominio, giorni 1-5; neve con abilita' per tre giorni (`docs/presentazione/media/risultati_r.json`).
- **Contro ECMWF IFS** alle 423 stazioni delle Alpi orientali (53 retro-previsioni dal 06/10 al
  27/11, `docs/presentazione/media/confronto_ifs.json`, intervalli al 95% jackknife-t a blocchi, D44): t2m alla pari al giorno 1 (+0,3%), poi
  IFS davanti, +14,5% [+1,5; +29,2] sui giorni 1-5, ma con blocchi di 10 giorni, che tengono conto
  della correlazione fra giorni vicini, [-6,9; +40,8]: non significativo (D44); occorrenza di pioggia al giorno 1 -5,1%
  [-17,5; +9,3]. Attorno a Vigo IFS e' avanti in media (+24,5% [-9,3; +70,9]), con lo scarto che
  segue il tempo (IFS +46,5% [+16,5; +84,3] fino al 19/11, WindowGist -30% dal 20 al 27/11, su sole 8 emissioni).
- **Fonte INCA a 1 km** (A24, D38-D39): la versione con INCA peggiora sulla griglia da 28 km (resta fuori da P); la
  temperatura a 1 km sbaglia il 14,8, 10,8 e 8,0% in meno del prodotto al punto nei giorni 1-3 (significativo nei
  giorni 1-2, D44) alle
  67 stazioni ARPAV, indipendenti da INCA, grazie all'ancora INCA (con ingressi ERA5 il vantaggio
  sparisce). L'epoca 52 della versione con INCA gira ogni giorno accanto a P dal 02/12
  ([esito](../agent/research/2026-12-02_innesto_inca_esito.md)).
- **Correzione locale sopra IFS** (D40, fuori da P): il 03/12 ha superato la prova con la regola
  fissata prima dei risultati, sulle stazioni del cerchio (382 in elenco, circa 330 con la
  temperatura; `scripts/correzione_locale.py`); da decidere se farla girare ogni giorno accanto a P.
- **Uscite a 1 km con le corse IFS** (D41, fuori da P): WindowGist con INCA e la corsa IFS delle
  00 UTC come ingressi in piu', rifinito dall'epoca 52 della versione con INCA (si addestra solo la
  parte INCA), con uscite a 1 km di t2m, td2m e vento; dal 04/12 con la logica a 200 epoche. Poi un
  test unico con la regola fissata prima: vince se l'errore di t2m dei giorni 1-5 e' piu' basso, con
  l'intervallo al 95% sotto lo zero, sia di IFS sia della versione con INCA, alle stazioni ARPAV e
  sui pixel INCA, e se punto di rugiada e vento non peggiorano oltre il 2% rispetto alla versione
  con INCA. Esito del 06/12 (80 finestre di primavera-estate 2026): non vince. Contro la versione
  con INCA -9,0% alle stazioni e -10,8% ai pixel; contro IFS +3,7% [-7,8; +16,5] alle stazioni e
  -9,3% [-23,2; +7,1] ai pixel (`agent/research/2026-12-06_corse_ifs_esito.md`).
- **Congelamento** (D43): la ricetta resta quella del 23/11; codice e modelli di P sono stati
  ricongelati il 06/12/2026 alle 19:35 UTC (128 impronte) e la verifica conta dall'emissione delle
  00 UTC del 07/12/2026 al 30/04/2027.

## 1. Cosa prevede

Previsione a 6 ore sul dominio euro-atlantico (10-75 N, 40 W-60 E, 0,25 gradi, 261 x 401
celle) per **7 giorni** (28 slot da +6 a +168 h), partendo dagli ultimi **21 slot** (5 giorni
e 6 ore). Bersagli:

| Bersaglio | Testa | Uscita |
|---|---|---|
| `t2m` temperatura a 2 m | `gaussian` | media e varianza |
| `tp` pioggia in 6 h | `hurdle` | probabilita' di pioggia (> 0,1 mm) e quantita' |
| `sf` neve in 6 h (acqua equivalente) | `fraction_of` `tp` | frazione nevosa della pioggia |
| neve fresca in 24 h >= 1/10/20 mm | teste per soglia (`soglie_24h_mm`) | probabilita' calibrata da +24 h |
| `tcc` nuvolosita' | `gaussian` | media e varianza |
| `u10`, `v10` vento a 10 m | `gaussian` | media e varianza |

Le teste gaussiane prevedono lo scarto dal riferimento diurno (stessa ora del giorno prima,
`model.anchor_diurnal`). Le teste per soglia sono state aggiunte perche' la SWE attesa
sottostima i giorni di neve forte di 1,6-1,8 volte
([2026-10-11_neve_soglie.md](../agent/research/2026-10-11_neve_soglie.md)).

## 2. Ingressi

Regola (decisione D6): **ogni canale d'ingresso deve esistere in tempo reale**. ERA5 serve
come storia degli stessi parametri e come bersaglio; in esercizio arrivano le analisi IFS.

| Gruppo | Canali | Contenuto |
|---|---:|---|
| stato | 273 | 13 campi x 21 slot: `t2m d2m msl sp u10 v10 tcc sd tcwv z500 t500 t850 q700` |
| tendenze | 39 | differenze a 1, 3 e 9 slot dei 13 campi |
| velocita' del vento | 21 | da `u10`, `v10` |
| pioggia IMERG | 21 | `tp_imerg`, stessa trasformazione di `tp` |
| disponibilita' IMERG | 21 | 1 se il dato c'e', 0 se manca o non e' ancora pubblicato |
| statici | 10 | terra/mare, orografia, vegetazione, laghi, orografia sottogriglia |
| topografia | 8 | descrittori della quota a raggio 2 e 6 celle |
| geometria solare | 147 | per ogni istante della finestra |
| tempo, latitudine, longitudine | 7 | |
| **totale** | **547** | |

`tp` e `sf` di ERA5 non sono ingressi: le analisi IFS non li contengono. La pioggia osservata
entra da IMERG Late (NASA, ~15 h di ritardo): in addestramento gli ultimi 1-3 slot IMERG si
nascondono a caso, in valutazione sempre 2, come accade all'emissione
(`features.imerg_mascherati_*`).

## 3. Rete

`window_gist` ([src/dwf/models/window_gist/](../src/dwf/models/window_gist/)): patch 4 x 4,
token da 256 canali, 4 blocchi con attenzione locale a finestre spostate e un ramo globale
compresso (ogni token vede tutto il dominio a risoluzione ridotta), 8 teste, porta sigmoide
sull'uscita dell'attenzione (`gated_attention`), miscelatore temporale degli ingressi. 9,9
milioni di parametri.

Opzioni provate a 40 epoche (todo A12), tutte spente per default e costruite in modo che
all'avvio la rete coincida con quella base:

| Opzione | Cosa fa | Prova | Esito |
|---|---|---|---|
| `model.exclusive_attention` | XSA: nel ramo locale toglie da ogni testa la componente lungo il proprio valore (Limite 1B) | T1 | scartata il 20/10: migliore 2,9361 contro 2,9156 di T0 (+0,7%), peggiore a ogni epoca |
| `model.dense_mixing` | MUDD: ogni blocco riceve una media pesata, per token, dei blocchi precedenti | T2 | in corso, ferma all'epoca 16: 2,9986 contro 2,9915 di T0 alla stessa epoca (+0,2%) |
| `model.layer_scale_init` | LayerScale sui rami dei blocchi | T3 | scartata il 18/10: +2,1% all'epoca 27, peggiore su T, vento e neve |

## 4. Addestramento

| | |
|---|---|
| Dati | ERA5 a 6 ore, 2002-2026 (`era5_slots_g_6h.zarr`, accumuli nelle 6 h prima dello slot) |
| Fold di lavoro | 94: train 01/01/2002-24/01/2026 (35.112 finestre), validazione 01/02-02/04/2026 (192), test 10/04-08/07/2026 (312) |
| Ottimizzatore | Muon per testa (`optimizer: cmuon`, `muon_per_testa`), AdamW per norme, bias e bordi della rete |
| Passo | 3e-4, coseno con 5% di riscaldamento |
| Campioni | 1024 finestre intere per epoca (nessun ritaglio), batch 1 |
| Media dei pesi | EMA 0,999; in validazione vince la versione migliore fra pesi grezzi e medi |
| Arresto | pazienza 8 epoche |
| Pesi tenuti | il migliore (`fold_94/`), l'ultimo (`fold_94/latest/`) e le ultime 5 epoche (`fold_94/epoche/`) |
| Validazione | nel processo principale (senza processi di caricamento: -9 GB di RAM) |
| Alimentazione della XPU (dal 18/10) | il batch successivo va sulla XPU in un thread, passando per memoria bloccata, mentre si calcola il corrente; Muon ortogonalizza in pila i blocchi della stessa forma (3,1 s -> 0,035 s per passo); niente letture sull'host durante il passo (perdite lette a fine epoca). Stessi numeri a meno di ~1e-6. bf16 misurato: nessun guadagno, non usato |

Le statistiche di normalizzazione si calcolano solo sugli slot di train e restano in cache
(`datasets/tables_g_4slot/norm_stats_cache/`). Ogni checkpoint registra l'impronta della
configurazione e dei dati (`src/dwf/provenienza.py`): un'opzione spenta non cambia
l'impronta delle corse vecchie.

Comando (dal 18/10 le corse si lanciano a mano, una per terminale, con 2 processi di
caricamento; vedi [OPERATIVITA.md](OPERATIVITA.md)):

```powershell
.\.venv-xpu\Scripts\python.exe -u scripts\train_model.py --config configs\h_6h_prova_base40.yaml --fold 94 --device xpu --num-workers 2 [--resume]
```

`train_model.py` rifiuta una seconda corsa viva sulla stessa cartella e una partenza da zero
sopra uno snapshot non concluso.

**Media delle ultime epoche.** `scripts/media_pesi_epoche.py` media i pesi delle ultime 5
epoche e crea `models/<nome>_media/` con una config gemella, valutabile come un modello
qualsiasi. Provata su T0 (16/10): peggio della migliore epoca (T +0,5% sul dominio, +1,1%
sulle Dolomiti), quindi non adottata; l'EMA fa gia' da media.

## 5. Rifinitura sugli ingressi veri

Dopo l'addestramento su ERA5 la rete si rifinisce con le analisi IFS che vedra' in
esercizio (`scripts/rifinisci_modello.py`, [src/dwf/rifinitura.py](../src/dwf/rifinitura.py),
config con sezione `rifinitura:`):

- pesi e statistiche dalla corsa sorgente, ottimizzatore nuovo, passo 3e-5, 8 epoche;
- campioni misti: una quota di finestre con ingressi IFS corretti (21/11/2025 in poi, fuori
  dalla validazione con 30 slot di distacco, inverni x2) e il resto ERA5 da tutto il train,
  per non dimenticare gli inverni che solo ERA5 copre;
- bersagli sempre ERA5; IMERG come in addestramento;
- validazione sulle finestre del fold 94 con ingressi IFS; il punto di partenza e' la
  sorgente stessa, quindi se la rifinitura non migliora il modello salvato resta la sorgente.

Varianti in coda: F0 (meta' IFS, corretti), F1 (solo IFS), F2 (IFS senza correzione A1).

## 6. Valutazione

`scripts/valuta_per_quota.py` valuta le finestre di validazione sull'intero dominio e per
fascia di quota (<700, 700-1200, 1200-1700, >1700 m) sul dominio e sulle Dolomiti; con piu'
config fa il confronto appaiato a blocchi di 5 giorni con intervallo bootstrap al 95%.
Con `--ingressi-ifs` usa le analisi IFS corrette come ingressi (la situazione di esercizio); un
modello con `features.correzione_ifs_canali` le riceve grezze, con la correzione mensile accanto e
la provenienza 1, come nella sua validazione.

```powershell
.\.venv-local\Scripts\python.exe -u scripts\valuta_per_quota.py --config configs\h_6h_prova_base40.yaml --config configs\h_6h_prova_xsa40.yaml --threads 3
```

Criterio per adottare una modifica: confronto appaiato senza peggioramenti oltre l'1%, neve
sulle Dolomiti non peggiore.

## 7. Risultati (fold 94, validazione)

| Corsa | Uscita | Epoche | Val loss | Note |
|---|---|---:|---:|---|
| `h_6h_base` | 9 slot | 40 | 1,0350 | AdamW, riferimento fino all'11/10 |
| `h_6h_muon_testa` | 9 slot | 40 | 0,7932 | Muon per testa: T -5,8%, vento -5,3%, pioggia -4,9% sul dominio |
| `h_6h_muon_60` | 9 slot | 60 | 0,7086 | contro 40 epoche: T -2,1%, vento -2,0%, pioggia -1,7% |
| `h_6h_prova_base40` (T0) | 28 slot | 40 (migliore 31) | 2,9156 | ricetta corrente; perdita non confrontabile con le righe sopra (7 giorni, teste per soglia, IMERG) |
| `h_6h_prova_xsa40` (T1) | 28 slot | 40 (migliore 36) | 2,9361 | XSA, scartata |
| `h_6h_prova_ls40` (T3) | 28 slot | 28 di 40 | 2,9838 | LayerScale, fermata e scartata |
| `h_6h_prova_mudd40` (T2) | 28 slot | 17 di 40 | 2,9986 | MUDD, da finire |

Elenco completo delle corse, con i gruppi di perdite confrontabili: [agent/RUNS.md](../agent/RUNS.md).

T0: ~47 minuti per epoca sulla Intel Arc (contro ~30 a 9 slot), quindi 150 epoche sono ~5
giorni. La validazione si appiattisce dall'epoca ~22 e il migliore cade all'epoca 31; T, vento
e frazione di neve migliorano ancora a fine corsa, la perdita totale no.

## 8. Limiti noti

- Il bersaglio e' ERA5, che sui campi neve Meteotrentino sottostima ~1,8 volte i giorni
  nevosi: la neve prevista va corretta verso l'osservato (todo A11.4).
- Gli ingressi IFS hanno un clima diverso da ERA5: la correzione media A1 recupera meta'
  della perdita (T Dolomiti 1,80 -> 1,56 C, ERA5 1,29); il resto e' compito della rifinitura.
- 192 finestre di validazione sono poche per la neve forte (20 mm: pochi episodi).
- Il dominio arriva a 40 W: ai giorni 5-7 parte del tempo arriva da fuori.
