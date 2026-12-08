# Storia del progetto deep-weather-forecasting (agosto -> 06/12/2026)

Il progetto costruisce e valuta un modello meteorologico regionale guidato dai dati,
**WindowGist** (architettura `window_gist`, frutto degli esperimenti A-H, in origine "ATLAS"/`AtlasNet`), su un reticolo di 0,25 gradi
che copre l'area euro-atlantica (10-75 N, 40 W-60 E, 261 x 401 celle). L'attenzione è sulla neve
nelle Dolomiti e sul punto di **Vigo di Cadore** (46,5004 N, 12,4726 E, 951 m). WindowGist si addestra su
ERA5 a passi di 6 ore e in esercizio gira in tempo reale sulle analisi ECMWF IFS open data più
osservazioni dirette (pioggia IMERG, nuvole Meteosat, neve da satellite), senza mai usare le
previsioni di un altro modello ("WindowGist puro"). L'orizzonte, inizialmente di 7 giorni, è stato portato
a **5 giorni** il 02/11. La prova vera è la verifica prospettica **P**: codice e modello sono
stati ricongelati il 06/12/2026 alle 19:35 UTC (D43) e P conta dall'emissione delle 00 UTC del
07/12/2026 fino al 30/04/2027.

## Come leggere / dove sono i dettagli

- [agent/HANDOFF.md](../agent/HANDOFF.md): come riprendere il lavoro da zero, stato al 23/11,
  comandi.
- [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md): cronologia delle chat in inglese, a "Parti"
  (19/08 -> 23/11).
- [agent/STATE.md](../agent/STATE.md): lo stato al 06/12, con quelli dei giorni precedenti.
- [agent/DECISIONS.md](../agent/DECISIONS.md): registro delle decisioni con le loro prove (D1-D44).
- [agent/RUNS.md](../agent/RUNS.md): tutte le corse di addestramento su disco, con risultato e scopo.
- [agent/todo.md](../agent/todo.md): il piano vivo in italiano, con le decisioni D1-D7, le voci A,
  le note datate e il calendario.
- [agent/research/](../agent/research/): rapporti datati (esiti delle prove, piani, ricerche).
- [agent/research/2026-10-06_contratto_prodotto.md](../agent/research/2026-10-06_contratto_prodotto.md):
  che cosa significa "buono", regole di scelta, pre-registrazione di P.
- [docs/OPERATIVITA.md](OPERATIVITA.md): la catena operativa in tempo reale.
- Tre rapporti PDF: [2026-11-02_dati_in_ingresso_H.pdf](2026-11-02_dati_in_ingresso_H.pdf),
  [2026-11-10_punto_della_situazione_H.pdf](2026-11-10_punto_della_situazione_H.pdf) e
  [2026-12-02_punto_della_situazione.pdf](2026-12-02_punto_della_situazione.pdf).
- [presentazione/README.md](presentazione/README.md): la presentazione in inglese (14 diapositive,
  note del relatore) e come ricostruirla.

## Cronologia in breve

| Periodo | Fase | Esito principale |
|---|---|---|
| 19/08 -> 21/08 | Macchina remota, campagna di agosto (modelli A-F) | B riferimento; F parcheggiato; ripresa dei checkpoint |
| 21/08 -> 22/08 | Specifica del modello G | 4 slot al giorno, 6 bersagli, geometria solare |
| 22/08 -> 17/09 | Dati, satellite, progetto ATLAS | store ERA5 a 4 slot (295 mesi), fold 94, maschera nuvole Meteosat |
| 17/09 -> 18/09 | Trasloco sul portatile | 111,27 GB copiati senza errori; AdamW sulla CPU |
| 18/09 -> 26/09 | H contro G e G2 | H vince per architettura, non per taglia |
| 26/09 -> 04/10 | Campagna H, bug della loss, XPU | loss corretta; EMA; XPU Intel Arc ~11x la CPU |
| 04/10 -> 11/10 | Ricetta, catena in tempo reale, dati | attenzione con gate; "WindowGist puro"; IMERG; cmuon |
| 12/10 -> 21/10 | Prove T0-T3, D3-D7, trasloco in OneDrive | T0 riferimento (2,9156); congelamento al 30/11 |
| 22/10 -> 25/10 | Correzioni, F0-F2, finale a 7 giorni | rifiniture su IFS non passano; finale partita |
| 25/10 -> 01/11 | Ingressi da satellite (prove A e B) e ricerca della loss (C) | A e B scartate (neve peggiore); C senza vincitore |
| 02/11 | Pre-registrazione ed emendamento | regola di scelta; 5 giorni; satellite in più |
| 01/11 -> 03/11 | Prova D (regolarizzazione) | respinta (neve Dolomiti +4,05%) |
| 03/11 -> 08/11 | Corse a 5 giorni e prova E | satellite riferimento; E respinta |
| 08/11 -> 10/11 | Prova in quota | vince; replica e finale da 200 epoche in programma |
| 10/11 -> 14/11 | Replica e stazioni come ingressi (A22) | rumore fra corse misurato; A22 respinta, l'autore tiene le stazioni |
| 14/11 -> 20/11 | Stazioni come punti (A23) e corsa finale | A23 vince di poco; finale migliore all'epoca 45 (2,3579), vince |
| 20/11 -> 23/11 | Estensione, R, prove a secco, congelamento | estensione fermata; R addestrata; P pianificata; congelamento il 23/11 |
| 23/11 -> 02/12 | R, fonte INCA a 1 km, confronto con IFS, prime giornate di P | R aperto una volta; versione con INCA fuori da P ma ogni giorno per le uscite a 1 km; IFS davanti dal giorno 2; correzione locale sopra IFS in prova |
| 03/12 -> 06/12 | Correzione locale, D41, revisioni del codice, nuove date di P | la correzione locale sopra IFS supera la prova; D41 rifinita (migliore l'epoca 9) e giudicata nel test unico: batte la versione con INCA, non IFS, quindi non vince; P ricongelato il 06/12, conta dal 07/12 (D43); intervalli jackknife-t (D44) |

## Agosto: macchina remota e campagna A-F (19/08 -> 21/08)

Fonte: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 1.

- Il progetto viveva su una macchina Windows remota raggiunta via SSH, che scaricava ERA5
  2002-2026 e addestrava in parallelo.
- Rami sperimentali A-F su 3 slot al giorno (06/12/18 UTC): B (più dati) e F (tutto lo stato a
  13 variabili in uscita, 225 canali).
- Una sonda sulle norme del gradiente dei termini fisici della loss ha mostrato segnale solo per
  `water_budget`: decisione di tenere F senza termini fisici, loss personalizzata rinviata.
- B sul test (241 finestre): RMSE di t2m 1,851 C contro 4,205 della persistenza; F1 della pioggia
  0,656; F1 della neve 0,428.
- F cadeva in silenzio: introdotta la **ripresa dei checkpoint** (ottimizzatore, scheduler, EMA,
  stato casuale) e un log di corsa con codice d'uscita.

## Fine agosto: F parcheggiato, specifica di G (21/08 -> 22/08)

Fonte: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 2.

- F batteva B sulla loss ma era peggiore sui bersagli importanti (t2m RMSE 1,987 contro 1,851,
  F1 neve 0,288 contro 0,428): **diluizione multitask**, F parcheggiato e B riferimento.
- Metriche leggibili (MAE in C, sMAPE, nuvole fuori limiti) aggiunte, mai usate per ottimizzare.
- **Modello G**: 15 variabili d'ingresso, 4 slot al giorno (00/06/12/18), 21 slot d'ingresso,
  6 bersagli (t2m, tp, sf, tcc, u10, v10), canali di geometria solare verificati.
- Latenza di ERA5 ~5 giorni: per arrivare a "oggi" serve un'altra fonte.

## Dati, satellite e progetto ATLAS (22/08 -> 17/09)

Fonte: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 3.

- IFS allora **escluso** come ponte (statistiche diverse da ERA5); la scelta è stata poi rovesciata
  solo per gli ingressi (D4/D6), mai per le previsioni.
- Maschera nuvole Meteosat MSG 2009-2026 (25.743 prodotti, ~13 GB), con bug di georeferenza
  corretti; aggregata sul reticolo ERA5. Allora era un prototipo, fuori dal modello.
- Store ERA5 a 4 slot: **295 mesi** (2002-01 -> 2026-07), 95 fold. **Fold 94**: 35.131 finestre
  di train, 211 di validazione, 331 di test.
- Letteratura (WeatherNext 3, DeepSeek V4.1, Ornith 1.5): si prendono le lezioni empiriche, non le
  architetture. Progetto ATLAS: stelo CNN, attenzione a finestre spostate più attenzione globale.

## Trasloco sul portatile (17/09 -> 18/09)

Fonte: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 4.

- Copia in SMB con `robocopy`: **111,27 GB, 140.929 file, 0 errori**, verificata ricalcolando le
  statistiche degli slot (scarto massimo 0).
- Ambiente `.venv-local` con `uv` (Python 3.12, torch CPU).
- Errore istruttivo: un dataloader nuovo duplicava `ZarrWindowReader` già presente.
- Muon misurato 16-24 volte più lento di AdamW per aggiornamento sulla CPU: **AdamW sulla CPU**.

## H contro G: il risultato d'architettura (18/09 -> 26/09)

Fonti: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), "Executor part 1" e Parte 5;
[agent/research/2026-09-25_confronto_g_h_g2.md](../agent/research/2026-09-25_confronto_g_h_g2.md).

- H implementato come `AtlasNet` (trasformatore isotropo, patch 4, finestre locali 8x8 spostate più
  ramo globale compresso), stesso contratto d'ingresso e uscita di G.
- Cache delle statistiche di normalizzazione, controllo anti-fuga fra train, validazione e test.
- Studio degli open data ECMWF: archivio dal 29/02/2024; download a intervalli HTTP dei soli campi
  utili (8,5 MB invece di 136 MB per corsa).
- Inventario di 124 fonti dati candidate.
- **G a 40 epoche: val 12,42, MAE di t2m 1,29 C.** G2 (G ingrandito a 7,31 M parametri) è rimasto
  ~30% peggiore di H a ogni epoca: **conta l'architettura, non la taglia**.
- **H sul test (fold 94, 331 finestre): MAE di t2m 0,87 C contro 1,65 della persistenza e 1,02 di G.**
- Rinomina `atlas` -> `window_gist`; registro di ogni corsa in `registro/`.
- Decisione di passare ad **accumuli di 6 ore** per allineare pioggia ERA5 e IFS.

## Campagna H, bug della loss e XPU (26/09 -> 04/10)

Fonte: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 6;
[agent/research/2026-10-01_xpu_esito.md](../agent/research/2026-10-01_xpu_esito.md),
[agent/research/2026-10-04_h2_h4_loss_corretta.md](../agent/research/2026-10-04_h2_h4_loss_corretta.md).

- H_2 (mescolatore temporale) tenuto; H_3 (rumore in ingresso) respinto.
- **Bug in `masked_mean`**: con 9 slot d'uscita alcuni termini pesavano 9 volte gli altri;
  corretto il 02/10. Le perdite prima e dopo **non sono confrontabili**.
- H_4 = H_2 + EMA 0,999: con la loss corretta val 1,3245, nuovo riferimento.
- 30/09: l'autore fissa la direzione "da tesi": un'architettura ben studiata, con ablazioni.
- **01/10: scoperta la GPU integrata Intel Arc (XPU)**: forward+backward ~11 volte la CPU; il
  collo di bottiglia diventa la lettura dei dati.
- H_5 e H_5.1 respinti; cache geometriche H_6 adottate (4% più veloce, risultati identici).

## Ricetta, catena in tempo reale e dati (04/10 -> 11/10)

Fonti: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 7 e "Executor part 2";
[agent/research/2026-10-06_h9_esito.md](../agent/research/2026-10-06_h9_esito.md),
[agent/research/2026-10-06_contratto_prodotto.md](../agent/research/2026-10-06_contratto_prodotto.md),
[agent/research/2026-10-11_neve_soglie.md](../agent/research/2026-10-11_neve_soglie.md),
[agent/research/2026-10-12_caccia_errori.md](../agent/research/2026-10-12_caccia_errori.md).

- H_7 e H_8 respinti; **H_9 con attenzione a gate adottato** (1,3135). Geometria solare tenuta,
  versante e costa esclusi.
- Scritto il **contratto del prodotto** e la valutazione per quota con bootstrap al 95%.
- Store ERA5 a 6 ore completato (296 mesi); archivio IFS dal 21/11/2025 recuperato (1212/1212 corse).
- 08/10: **"WindowGist puro"**, niente ibrido con le previsioni IFS (scelta esplicita dell'autore).
- **IMERG Late** scelto come pioggia osservata (archivio dal 2002, stesso prodotto in addestramento
  e in esercizio).
- Correzione di quota al punto (cella di Vigo ~1.480 m contro 951 m reali, circa +3 C).
- Sulle stazioni austriache entro 60 km la MAE del modello (2,20 C) è vicina a quella di ERA5
  (2,18 C): il limite è il reticolo di 0,25 gradi.
- Previsione operativa dalle ultime 21 analisi IFS funzionante; correzione media IFS -> ERA5 (A1):
  MAE di T nelle Dolomiti da 1,80 a 1,56 C.
- Neve a 10/20 mm sottostimata: piano S0-S6 e **teste per soglia** a 1/10/20 mm.
- **Muon per blocco (`cmuon`) sulla XPU**: `h_6h_muon_testa` 0,7932 (T -5,8%, vento -5,3%,
  pioggia -4,9%).
- Caccia agli errori: diversi difetti noti, due corretti, il resto aperto ma non bloccante.

## Repository unico, prove T0-T3, trasloco in OneDrive (12/10 -> 21/10)

Fonti: [agent/CHAT_HISTORY.md](../agent/CHAT_HISTORY.md), Parte 8; [agent/HANDOFF.md](../agent/HANDOFF.md);
[agent/todo.md](../agent/todo.md) (decisioni D1-D7, "Stato al 16/10 sera").

- Campi neve **Meteotrentino** dal 2003 (91.760 misure, 54 stazioni): ERA5 sottostima la neve fresca.
- Ricetta "E" a 7 giorni (28 slot), teste per soglia, IMERG con gli ultimi slot mascherati, cmuon.
  Supervisore unico per tutte le raccolte. Latenza vera di IMERG misurata in 42+ ore.
- **T0 (base, 16/10): migliore all'epoca 31, val 2,9156** (riferimento). La media dei pesi delle
  ultime 5 epoche è peggiore: respinta.
- T1 (XSA) finita il 20/10 a 2,9361 (+0,7%): scartata. T3 (LayerScale) fermata all'epoca 27
  (+2,1%). T2 (MUDD) da finire.
- Problemi di memoria: `MemoryError` e swap quando l'assistente lavorava accanto all'addestramento;
  validazione nel processo principale (commit `087d6b1`), regola "niente lavoro pesante sulla CPU
  durante un addestramento".
- **21/10: repository spostato da `C:\dev` in OneDrive** (decisione dell'autore, che temeva un
  guasto del PC e gli serviva per lavoro); commit `ae1ef1b`. Discussione delle finestre a 3 ore
  (voce B5, costi elencati, non avviata).
- La sera T2 è caduta quattro volte con `MemoryError`; trovata una perdita di processi `rg.exe`
  di VS Code (~6.600) che esauriva la memoria impegnata.

## Correzioni, rifiniture F0-F2 e finale a 7 giorni (22/10 -> 25/10)

Fonte: [agent/todo.md](../agent/todo.md), note del 22-25/10.

- `PermissionError` di OneDrive sulle cartelle (corretto in `83054fd`).
- **Difetto grave del 23/10**: con `--resume` il campionatore ripartiva dal seme e rivedeva le
  finestre delle prime epoche (corretto in `40e30c2`). T2 rifatta da zero: val 2,9210 contro 2,9156
  (+0,19%), MUDD resta spento.
- La conversione IFS falliva dal 21/10 per percorsi assoluti nel manifest (corretto in `8a70093`).
- **F0-F2 (rifiniture su ingressi IFS)**: nessuna raggiunge il criterio A11; F0 recupera ~8% dello
  scarto ERA5 -> IFS e peggiora la neve sopra 1700 m. Nessuna rifinitura sulla finale.
- A7 chiuso: con più slot IMERG mascherati la validazione cambia di +0,1%, il ritardo pesa poco.
- **25/10 13:58: partita la finale a 7 giorni `h_6h_finale`** (150 epoche, pazienza 25). Sarà
  fermata a mano dopo l'epoca 51 il 27/10: migliore all'epoca 33 con val 2,9004.

## Ingressi da satellite: prove A e B (25/10 -> 01/11)

Fonti: [agent/research/2026-10-25_piano_ingressi_satellite.md](../agent/research/2026-10-25_piano_ingressi_satellite.md);
[agent/todo.md](../agent/todo.md), note del 27/10 e del 01/11.

- **Il problema misurato**: per 11 dei 13 campi d'ingresso ERA5 e IFS coincidono quasi
  (correlazione 0,95-1,00); per `tcc` e `sd` no. Sulle Alpi d'inverno la correlazione di `sd` è
  **0,08**. Con tutti gli ingressi IFS corretti T0 passa da 2,9156 a 3,1611 (+8,4%); i quattro
  campi di superficie (t2m, u10, v10, tcc) spiegano il 97% dello scarto.
- **Decisioni del 25/10**: togliere `tcc` e `sd` dagli ingressi e mettere al loro posto la maschera
  nuvole Meteosat e la copertura nevosa MODIS (storico) / VIIRS (tempo reale). **Prova A**:
  sostituzione; **prova B**: A più aumento dei dati con differenze IFS-ERA5 vere su t2m, u10, v10.
- Storico neve satellitare 2002-01-01 -> 2026-10-24 (9063 giorni) scaricato e controllato.
- **Primo tentativo di A scartato il 27/10**: la testa di `tcc` restava ancorata al `tcc`
  d'ingresso, che la rete non vedeva più. Correzione `model.ancora_solo_ingressi` (`5d81067`),
  A ripartita.
- **27/10: difetto dell'ottimizzatore** `HybridOptimizer` (`cmuon`): dopo una ripresa il passo
  restava congelato (corretto in `afba72d`). Colpite T1, la vecchia T2 `prova_mudd40` e
  `h_6h_muon_60`; da rileggere la conclusione "60 contro 40 epoche" e lo scarto di XSA.
- 27/10: la validazione smette di scendere verso l'epoca 30 per **eccesso di adattamento**, non per
  un difetto: tutte le corse hanno il minimo fra le epoche 31 e 36.
- **01/11: A e B scartate** con ingressi IFS contro T0: nuvole meglio (Dolomiti -3,0 / -2,5%), ma
  neve peggio (frazione di neve Dolomiti +3,9 / +2,2%, sopra 1700 m +11,8 / +8,5%). La neve ha la
  priorità.

## Ricerca del termine di perdita: prova C (30/10 -> 01/11)

Fonti: [agent/research/2026-10-31_ricerca_perdita_h.md](../agent/research/2026-10-31_ricerca_perdita_h.md),
[agent/research/2026-11-01_ricerca_perdita_h.md](../agent/research/2026-11-01_ricerca_perdita_h.md).

- Ricerca automatica di un termine fisico (`spectral`, `gradient`, `tendency`, `elevation_bias`) e
  del suo peso, ogni corsa un'epoca in più su T0, confronto appaiato con un controllo e un secondo
  controllo con seme diverso per stimare il rumore.
- **Nessun vincitore**: il migliore, `tendency_q030`, migliora dello 0,25% contro una soglia di
  rumore dello 0,71%. **La prova C non si fa** (~30 h risparmiate).
- Diverse corse cadute per memoria (errore 1455); la catena ora aspetta e riprova invece di
  contarle come fallimenti (`df9ea32`).

## 02/11: pre-registrazione, 5 giorni, satellite in più

Fonti: [agent/research/2026-10-06_contratto_prodotto.md](../agent/research/2026-10-06_contratto_prodotto.md)
(annotazioni del 02/11 e del 03/11); [agent/todo.md](../agent/todo.md), note del 02/11;
[agent/research/2026-11-02_confronto_neve_viirs.md](../agent/research/2026-11-02_confronto_neve_viirs.md).

- **Pre-registrazione (prima dei risultati di D ed E)**: P dal 01/12/2026 al 30/04/2027; una
  previsione al giorno, calcolabile anche in ritardo se gli ingressi sono archiviati; un secondo
  modello congelato accanto come rete di sicurezza; neve dalle teste per soglia (S0 solo
  diagnostica); riferimenti persistenza, climatologia e IFS alla stessa scadenza.
- **Regola di scelta**: decide il confronto appaiato con ingressi IFS (ERA5 come controllo) su
  dominio e Dolomiti intere; una prova vince se almeno una metrica migliora con intervallo che
  esclude lo zero, nessuna secondaria peggiora oltre l'1% e la neve non peggiora in modo
  significativo. Le singole fasce di quota non decidono perché fra due corse con la stessa ricetta
  cambiano fino al 13% sopra 1700 m.
- **R**: la ricetta congelata riaddestrata sul fold 82 (nulla dopo il 22/09/2023), con ingressi
  ERA5, valutata una volta.
- **A10**: stima della correzione ERA5 -> neve osservata per fascia di quota (77.959 coppie):
  rapporto osservato/ERA5 0,84 a 700-1200 m, 1,31 a 1200-1700 m, 1,54 sopra 1700 m; a Vigo
  (951 m) la correzione ridurrebbe la neve. Si adotta solo se migliora la verifica sulla
  validazione.
- **Emendamento della notte**: orizzonte di **5 giorni** (20 slot); ingressi da satellite **in più**,
  con `tcc` e `sd` che restano.
- **Suomi NPP ha smesso di consegnare dati il 02/11** (VNP10C1 finisce il 28/10): in esercizio la
  neve viene da **VJ110C1 (NOAA-20)**; contro VNP10C1 su 12 giorni MAE 0,006 sul dominio e 0,033
  sulle Dolomiti. Ripieghi VJ210C1, poi MOD10C1. La CLM MSG a 0 gradi è garantita fino a fine
  marzo 2027; decisione sul ripiego entro il 28/02/2027.
- Primo rapporto PDF: [2026-11-02_dati_in_ingresso_H.pdf](2026-11-02_dati_in_ingresso_H.pdf).

## Prova D: regolarizzazione (01/11 -> 03/11)

Fonte: [agent/research/2026-11-03_prova_d_esito.md](../agent/research/2026-11-03_prova_d_esito.md).

- Ricetta: T0 con weight decay 0,1 (T0: 1e-5) e rumore gaussiano 0,03 sui 333 canali dinamici,
  a 7 giorni. Molte riprese per memoria, nessuna epoca persa.
- Migliore all'epoca 31 come T0: **val 2,9060 contro 2,9156** (-0,33%). La regolarizzazione
  abbassa la curva ma non sposta il minimo.
- Con ingressi IFS: t2m sul dominio -0,82% [-1,41; -0,21], ma **frazione di neve nelle Dolomiti
  +4,05% [+0,82; +8,10]**. Stesso quadro con ingressi ERA5.
- **D respinta** con la regola del 02/11. Ipotesi non verificata: il rumore insegna a ignorare
  le piccole differenze di temperatura che separano neve e pioggia in quota.

## Corse a 5 giorni e prova E (03/11 -> 08/11)

Fonti: [agent/research/2026-11-08_prova_e_esito.md](../agent/research/2026-11-08_prova_e_esito.md),
[agent/research/2026-11-03_nuvole_2004_2008.md](../agent/research/2026-11-03_nuvole_2004_2008.md);
[agent/todo.md](../agent/todo.md), note del 03/11 e "Robustezza".

- Coda a 5 giorni: `h_6h_5g_base40` (523 canali, 9,34 M parametri) e `h_6h_5g_sat40` (567 canali,
  +44 canali satellite: nuvole 21+21, neve 2; 9,57 M parametri).
- **03/11 sera, decisione dell'autore**: i satelliti fanno sempre parte della ricetta; la satellite
  a 5 giorni diventa il riferimento **senza bisogno della prova di non inferiorità** prevista
  nell'emendamento del 02/11. La base senza satelliti resta la rete di sicurezza in P.
- Nuvole Meteosat estese all'indietro dal 29/01/2004 (7148 slot in più): gli slot con nuvole
  osservate passano da circa il 72% a circa il 92%.
- Primo giro vero degli aggiornatori satellite in tempo reale il 03/11, senza errori.
- **05/11**: cadute per `PermissionError` su chunk collegati da hard link allo store in quota che
  OneDrive stava caricando; le letture bloccate ora si ripetono fino a ~1 minuto (`b76717d`).
- Addestramento più leggero a numeri identici (`0da2377`); `OPENBLAS_NUM_THREADS=1`.
- **Prova E** (teste per soglia della neve pesate per rarità e solo su terra) contro la satellite,
  ingressi IFS: frazione di neve nelle Dolomiti **+2,70% [+0,06; +4,98]**, sopra 1700 m
  **+10,93%**; t2m Dolomiti +2,18%. **E respinta.**
- La base senza satelliti contro la satellite: Dolomiti t2m +2,02% [+0,10; +3,71], il resto non
  significativo; resta adatta come modello di riserva.

## Prova in quota (08/11 -> 10/11)

Fonte: [agent/research/2026-11-10_prova_quota_esito.md](../agent/research/2026-11-10_prova_quota_esito.md);
[agent/todo.md](../agent/todo.md), note del 03/11 sera e del 10/11.

- Ricetta: la satellite a 5 giorni più u e v a 850 e 700 hPa e q a 850 hPa (`h_6h_5g_sat_quota40`):
  **687 canali, 10,21 M parametri**. Dati ERA5 in quota scaricati a richieste annuali una alla
  volta (dal 22/10 ECMWF disattiva gli account con richieste in parallelo); in P le analisi IFS
  con la correzione `_quota`.
- 40 epoche senza interruzioni, ~52 minuti a epoca; migliore all'epoca 38 con **val 2,3759 contro
  2,4060** della satellite (-1,25%).
- Con ingressi IFS: **vento sul dominio -0,97% [-1,65; -0,35]**, **quantità di pioggia -0,19%
  [-0,29; -0,10]**; neve non peggiorata in modo significativo (dominio +0,76%, Dolomiti -1,19%).
  Il controllo con ingressi ERA5 segnala la neve sul dominio +1,00% [+0,07; +1,93].
- **La prova in quota vince** con la regola del 02/11; l'autore preferisce più ingressi. Il guadagno
  è piccolo e sta sul dominio; nelle Dolomiti nulla di significativo.
- Audit del 10/11: 1.681 test (1.679 passati, 2 saltati); disco C con 15 GB liberi, liberati 7,9 GB
  su decisione dell'autore; soglia di disco a 8 GB per gli aggiornamenti incrementali; archivio IFS
  in quota fermo al 03/11 18 UTC, da recuperare.
- Secondo rapporto PDF:
  [2026-11-10_punto_della_situazione_H.pdf](2026-11-10_punto_della_situazione_H.pdf).

## Replica e stazioni come ingressi: A22 (10/11 -> 14/11)

Fonti: [agent/research/2026-11-14_replica_esito.md](../agent/research/2026-11-14_replica_esito.md),
[agent/research/2026-11-14_prova_stazioni_esito.md](../agent/research/2026-11-14_prova_stazioni_esito.md);
contratto, annotazioni del 10/11 e del 14/11.

- **Replica** della prova in quota con un altro seme: val 2,3916 contro 2,3759 (+0,66%). Sui gruppi
  interi nessuna differenza significativa, ma 7 caselle su 60 delle fasce di quota e le teste per
  soglia del dominio risultano "significative" per solo rumore; il rumore della neve nelle Dolomiti
  (-1,7%) supera la soglia dell'1% sulle secondarie. Fasce e teste restano descrittive.
- **A22** (temperatura e pioggia a 6 ore delle stazioni GeoSphere, Bolzano, MeteoSvizzera e DWD,
  aggregate per cella): val 2,4047. **Respinta** con la regola del 02/11: nessuna metrica migliora
  sui gruppi interi, nelle Dolomiti t2m +1,14% e neve +2,55%, vento del dominio peggiore.
- Verifica dei dati dopo il giudizio: Bolzano esiste solo dal 30/06/2021, quindi e' presente nel
  18% degli slot di addestramento contro il 100% della validazione; le celle mescolavano stazioni
  di cima e di valle con un gradiente fisso.
- **14/11, decisione dell'autore: le stazioni si tengono**, con una stazione per cella e variabile
  (la piu' vicina alla quota della cella) e celle spente a caso in addestramento. La finale da 200
  epoche parte con il passo che scende sul plateau, ma l'autore la ferma prima della prima epoca
  per provare le stazioni come punti.

## Stazioni come punti (A23) e corsa finale (14/11 -> 20/11)

Fonti: [agent/research/2026-11-16_prova_stazioni_punti_esito.md](../agent/research/2026-11-16_prova_stazioni_punti_esito.md),
[agent/research/2026-11-20_finale_esito.md](../agent/research/2026-11-20_finale_esito.md);
contratto, annotazioni del 14/11, 16/11 e 20/11.

- **A23**: ogni stazione e' un token con posizione e quota esatte. Partita con 93 stazioni, ripartita
  con ARPAV (archivio pubblicato dal 2010 e API dei dati in diretta, ~2,5 giorni online, archiviata
  ogni 6 ore dal supervisore) e la sera con tutte le stazioni attive di tutte le reti: 1.470 (DWD
  771, GeoSphere 271, ARPAV 202, MeteoSvizzera 150, Bolzano 76).
- 16/11: **A23 vince di poco** contro la quota (Brier della pioggia nelle Dolomiti -1,27%
  [-2,43; -0,19]); come A22, peggiora t2m sopra 1700 m contro ERA5 (effetto delle stazioni).
- **Finale** `h_6h_5g_finale` = quota piu' stazioni come punti, partita il 16/11 alle 10:18, ~55
  minuti a epoca, ripresa dopo un riavvio del PC e dopo una pausa chiesta dall'autore; ferma da sola
  dopo l'epoca 75: **migliore all'epoca 45, val 2,3579**.
- 20/11, con ingressi IFS contro la quota: dominio quantita' di pioggia -0,41%, tcc -0,97%, vento
  -1,05%, neve -1,51%, t2m -0,64%; Dolomiti pioggia -1,28%, vento -0,96%; nulla peggiora oltre
  l'1%. **La finale vince** e si congela l'epoca 45.
- **A10 respinta**: la correzione della neve per fascia di quota peggiora il BSS a 1 mm di 0,032
  contro i campi Meteotrentino. Insieme di modelli e pesi mediati sulle epoche 71-75 solo
  descrittivi.

## Estensione, R, prove a secco e congelamento (20/11 -> 23/11)

Fonti: [agent/research/2026-11-20_finale_esito.md](../agent/research/2026-11-20_finale_esito.md)
(con le aggiunte del 21/11 e del 23/11); contratto, annotazioni del 21/11 e del 23/11;
[OPERATIVITA.md](OPERATIVITA.md), sezioni 5 e 6.

- **20/11**: R parte sul fold 82 con la ricetta della finale, accanto alla prima prova a secco della
  giornata di P (decisione dell'autore). La prova a secco trova un difetto: riscrivere lo store
  delle stazioni sulle cartelle in sola lettura di OneDrive lo cancellava a meta' e la previsione
  partiva senza stazioni; corretto (`86a4fa4`).
- **21/11**: l'autore non vuole congelare una media di pesi di epoche in eccesso di adattamento e
  chiede un'estensione della finale (epoche 76-115, passo costante, rumore sugli ingressi): fermata
  dopo l'epoca 80, nessuna epoca batte la 45; la salita della validazione viene dal vento
  (incertezza troppo stretta). Giornata di P pianificata ogni giorno alle 09:30 UTC.
- **22-23/11**: il 22/11 la giornata si ferma per memoria (R in corsa), il 23/11 recupera. R finisce
  il 23/11: migliore all'epoca 35, val 2,3646; la valutazione sul periodo R resta da fare.
- **23/11, congelamento** (`61ac345`): 117 impronte SHA-256 in `configs/congelamento_p.json`,
  verificate ogni mattina dalla giornata di P; file congelati fissati sul dispositivo.
- **23/11, errori in valore assoluto**: ai fondovalle vicino a Vigo (Domegge, Auronzo, S. Stefano)
  l'errore di temperatura a +24 h ha P50 1,75 C, P90 4,16 C, P95 4,74 C, come ERA5 stesso portato
  al punto (MAE 2,05 C) e peggio della persistenza della stazione (1,71 C); alla cella di Vigo gli
  ingressi IFS d'inverno sono di notte 2-4 C piu' freddi di ERA5. Una correzione IFS stimata solo
  d'inverno sistema la cella di Vigo ma peggiora le Dolomiti (+2,25%): scartata.
- **23/11**: script di ripartenza dopo un riavvio in `scripts/`, test della verifica del
  congelamento, documentazione aggiornata. Il branch non va su GitHub (decisione dell'autore).

## R, fonte INCA, confronto con IFS e prime giornate di P (23/11 -> 02/12)

Fonti: [agent/DECISIONS.md](../agent/DECISIONS.md), D36-D40; [agent/STATE.md](../agent/STATE.md)
e [agent/todo.md](../agent/todo.md), stato del 02/12;
[agent/research/2026-12-02_innesto_inca_esito.md](../agent/research/2026-12-02_innesto_inca_esito.md);
`docs/presentazione/media/confronto_ifs.json` e `risultati_r.json`.

- **23/11 sera, R aperto una volta** (D36): 726 finestre delle 00 UTC contro ERA5, persistenza e
  climatologia, poi i campi neve Meteotrentino. Contro la persistenza la temperatura sbaglia il
  42% in meno e il Brier della pioggia scende del 55% sul dominio; la neve ha abilita' per tre
  giorni. Dalla stessa sera P salva anche i campi del riquadro delle Dolomiti (ricongelamento con
  previsioni identiche).
- **24/11, verifica di P alle stazioni** (D37, fissata prima di P): le 382 stazioni d'ingresso del
  cerchio delle Dolomiti e la neve attesa ai campi Meteotrentino. Sulle tre prove a secco del 24-26/11
  il modello e' dietro IFS dal giorno 4, nelle valli basse, su pioggia e neve (solo indicativo).
- **25/11-02/12, fonte INCA a 1 km** (A24, D38): l'analisi a 1 km di GeoSphere entra in
  WindowGist sul riquadro di Vigo come token da 4 km che si scambiano informazioni con i token della
  griglia da 28 km in ogni blocco, e la rete aggiunge uscite a 1 km di t2m, td2m, u10 e v10; corsa di 76
  epoche in 140 h, migliore all'epoca 52, fermata a mano il 02/12. Sulla griglia da 28 km la versione
  con INCA perde contro la finale (neve e
  pioggia peggiori oltre la soglia): non si adotta. La temperatura a 1 km batte il prodotto al punto
  alle 67 stazioni ARPAV, che INCA non assimila, del 14,8, 10,8 e 8,0% nei giorni 1-3 (significativo nei
  giorni 1-2 con l'intervallo del 05/12, D44); con ingressi
  ERA5 il vantaggio sparisce (viene dall'ancora INCA), e attorno a Vigo INCA e' troppo calda di
  1,07 C. **D39**: dal 02/12 la versione con INCA gira ogni giorno accanto a P, fuori da P.
- **Confronto con ECMWF IFS** alle 423 stazioni delle Alpi orientali, con le retro-previsioni della
  finale (53 emissioni dal 06/10 al 27/11): temperatura alla pari il primo giorno (+0,3%), poi IFS
  davanti (+14,5% [+1,5; +29,2] sui giorni 1-5, intervalli jackknife-t del 05/12, D44; con blocchi di
  10 giorni, che tengono conto della correlazione fra giorni vicini, [-6,9; +40,8]: non significativo);
  occorrenza di pioggia al giorno 1 alla pari
  (-5,1% [-17,5; +9,3]). Attorno a Vigo (tre stazioni) IFS e' avanti in media (+24,5% [-9,3;
  +70,9]), ma lo scarto segue il tempo: errore della finale piu' alto del 46,5% fino al 19/11, piu' basso del
  30% nei giorni freddi dal 20 al 27/11 (8 emissioni, troppo poche per un intervallo). Con i 45 giorni fino al 19/11 il vantaggio di IFS a
  Vigo sembrava netto.
- **27/11-02/12, buchi d'esercizio**: le giornate si fermano per la memoria impegnata
  dall'addestramento della versione con INCA; cinque slot IMERG Late mancano alla NASA (24-27/11) e la prima
  emissione di P (01/12 00 UTC) resta persa. GeoSphere manca dagli ingressi dal 26/11 (7 stazioni
  con serie incoerenti dall'API), la pioggia di Bolzano dal 15/11 e quella DWD allo slot
  dell'emissione: corretti e reintegrati il 02/12 (`e56df00`, `90c8138`), con ricongelamento a
  previsioni identiche. Restano buchi nello store recente: pioggia di Bolzano 15-24/11, ARPAV
  06-11/11.
- **02/12, correzione locale sopra IFS** (D40, fuori da P): le previsioni IFS diventano ingressi di
  una correzione statistica alle 382 stazioni e ai campi neve, con lo storico delle corse IFS dal
  29/02/2024 (copia del Planetary Computer, pochi MB). Regola fissata prima di ogni risultato:
  origine mobile mensile dal 01/09/2025 al 30/11/2026; vince se l'errore di t2m dei giorni 1-5 e il
  Brier della pioggia a 6 h battono IFS con intervalli che escludono lo zero e nessuna fascia di
  quota peggiora oltre il 2%. La revisione della sera rende esatta la soglia di 0,1 mm su dati
  float32 e aggiunge varianti piu' ricche, scelte sui mesi di sviluppo (gennaio-agosto 2025).
- **Presentazione** (dal 25/11, aggiornata il 05/12): 14 diapositive in inglese con GIF di dati
  reali e note del relatore ([presentazione/README.md](presentazione/README.md)).

## Correzione locale, D41 e nuove date di P (03/12 -> 06/12)

Fonti: [agent/DECISIONS.md](../agent/DECISIONS.md), D40-D44; [agent/STATE.md](../agent/STATE.md) e
[agent/todo.md](../agent/todo.md), stati del 05/12 e del 06/12.

- **03/12, la correzione locale sopra IFS supera la prova** (D40): 989 corse IFS dal 29/02/2024 al
  28/11/2026, 15 mesi di prova (09/2025-11/2026). Alle stazioni del cerchio l'errore di t2m dei giorni
  1-5 scende da 2,218 a 1,452 C (-34,5% [-36,6; -32,2]) e il Brier della pioggia a 6 h da 0,183 a
  0,086 (-53,2% [-55,7; -50,9]); migliorano tutte le fasce di quota. IFS entra come prodotto al punto
  grezzo (t2m con bias di -0,64 C, pioggia contata si'/no): buona parte del guadagno e' taratura.
  Resta da decidere se farla girare ogni giorno accanto a P.
- **03/12, D41**: un terzo modello, fuori da P: WindowGist con INCA e la corsa IFS delle 00 UTC come
  ingressi in piu', rifinito dall'epoca 52 della versione con INCA, con uscite a 1 km di temperatura,
  punto di rugiada e vento (pioggia e neve in una v2); piano e regola del test unico fissati prima di
  ogni risultato. Il primo passo per la pioggia, il radar SRI della Protezione Civile contro i
  pluviometri ARPAV per una settimana, non passa per lo scarto (1,42 volte i pluviometri con r 0,88;
  INCA 0,55). Dal 04/12 la rifinitura segue la logica a 200 epoche.
- **04/12, C-LAEF** (D42): ogni giorno si archivia la corsa delle 00 UTC di C-LAEF, il modello a 1 km
  di GeoSphere, sulle Dolomiti: concorrente nel confronto dal vivo e, dopo una stagione, possibile
  ingresso a 1 km.
- **05/12, nuove date di P** (D43): le 21 correzioni della revisione del codice del 03/12 (R01-R21)
  toccano anche file congelati per P, quindi codice e modelli di P si congelano entro il 20/12/2026,
  con test e ricongelamento registrato; la verifica conta dalla prima emissione dopo il congelamento
  (al piu' tardi il 21/12) al 30/04/2027 e le previsioni dal 01/12 sono prove a secco. La sera una
  revisione avversaria a giri trova e corregge altri difetti; il ricongelamento si fa a fine giri.
- **05/12, intervalli jackknife-t** (D44): il percentile del bootstrap a blocchi copriva l'89-93% dei
  casi a 10-30 blocchi invece del 95%; da ora le differenze relative appaiate usano il jackknife-t a
  blocchi. Le decisioni gia' prese restano; ricalcolati, ora comprendono lo zero gli intervalli delle
  stazioni come token (A23), delle prove D ed E, del giorno 3 delle uscite a 1 km e, nel confronto
  con IFS, del giorno 2 della temperatura nelle Alpi orientali e del giorno 3 della pioggia a Vigo.
  In nottata l'autore fissa i blocchi di 10 giorni per il test unico di D41 e per la verifica di P,
  perche' i blocchi di 5 giorni vicini sono correlati (+0,26 nel confronto con IFS); i numeri gia'
  pubblicati restano a blocchi di 5 giorni con una nota. Con blocchi di 10 giorni anche la
  temperatura dei giorni 1-5 contro IFS nelle Alpi orientali comprende lo zero ([-6,9; +40,8]),
  mentre la pioggia resta a favore di IFS ([+4,8; +26,2]). Il 06/12, prima del test, l'autore valuta i
  blocchi di 5 giorni per il test unico di D41 (16 blocchi, ma copertura simulata dell'intervallo circa
  86,5% e 69,5%, contro circa 92,5% e 83% a 10 giorni) e conferma quelli di 10 giorni (8 blocchi,
  limite dichiarato); P resta a 10 giorni.
- **06/12, fine di D41 e decisioni prima del test unico**: D41 finisce alle 13:51 UTC con l'arresto
  anticipato dopo l'epoca 39 (30 epoche senza miglioramento); la migliore resta l'epoca 9 (perdita
  a 1 km di validazione 0,032603, pesi medi) e l'attivita' oraria che la lanciava viene disattivata.
  Prima del test l'autore decide anche che, alle stazioni che pubblicano medie orarie (ARPAV,
  MeteoSvizzera), la verita' del test di D41 e della verifica di P sia il valore all'istante, stimato
  dalla media delle due ore attorno allo slot: la media dell'ora precedente, usata finora, si
  scostava dall'istante di -0,9 K alle 06 UTC e di +0,8 K alle 18 UTC in media (195 stazioni ARPAV,
  periodo del test); gli ingressi del modello non cambiano e i numeri passati restano con la verita' di
  allora. Decide inoltre un secondo avvio della giornata di P alle 13:30 UTC, con la giornata in
  errore se l'emissione del giorno non e' calcolata; l'archivio degli step IFS resta intero e per il
  disco (circa 1,9 GiB liberi) per ora nessuna azione.
- **06/12 sera, prima del ricongelamento**: la prova a secco della valutazione di D41 sulla
  validazione (16:13-16:19 UTC) finisce con codice 0 (67 stazioni ARPAV, pixel 172x203, 2 blocchi) e
  la suite completa dei test (16:47-17:23 UTC, 124 file) e' verde tranne il controllo del
  congelamento, che aspetta il ricongelamento. Dopo la verifica del giro 5 l'autore decide che nel
  test unico il rivale "IFS al punto" porti la temperatura alla quota del punto dall'orografia di IFS
  invece che dalla z di ERA5 (sui nodi del riquadro le due differiscono in media di 115 m in valore
  assoluto; nella prova a secco sulla validazione, rifatta alle 18:48-18:55 UTC, il MAE di IFS scende
  cosi' del 2,3% alle stazioni e del 4,6% ai pixel, da 2,926 a 2,859 e da 3,042 a 2,903 C); che P si
  ricongeli la sera stessa e conti dalla prima emissione
  delle 00 UTC dopo il ricongelamento (07/12), anche se con meno di 3 GB liberi le prime emissioni
  possono restare senza previsione; e, di nuovo, nessuna azione sul disco (1,40 GiB liberi alle 17:37
  UTC, in calo di circa 0,2 GiB l'ora).
- **06/12 sera, ricongelamento e test unico di D41**: la prova a secco rifatta con l'orografia di IFS
  (18:48-18:55 UTC) cambia solo i numeri di IFS; la suite completa dei test, rifatta prima del
  ricongelamento (18:50-19:23 UTC, 125 file), e' verde tranne il controllo del congelamento, che
  aspetta il ricongelamento, e un errore passeggero (WinError 5 in TEMP) di un file che da solo
  passa. Dopo la verifica del giro 6, P si ricongela alle 19:35 UTC (`e09bf94`, `38fd619`, 128
  impronte): conta dall'emissione delle 00 UTC del 07/12/2026 al 30/04/2027, e ogni modifica
  successiva a un file del manifesto richiede un nuovo ricongelamento, che sposta l'inizio di P.
  Subito dopo, alle 19:37-19:58 UTC, il test unico di D41
  ([agent/research/2026-12-06_corse_ifs_esito.md](../agent/research/2026-12-06_corse_ifs_esito.md))
  **non vince**: sui giorni 1-5 l'errore della temperatura a 2 m batte la versione con INCA su
  entrambe le verita' (-9,0% [-13,2; -4,7] alle 67 stazioni ARPAV, -10,8% [-14,3; -7,1] ai pixel
  INCA), ma non IFS al punto (1,866 contro 1,800 C alle stazioni, +3,7% [-7,8; +16,5]; 1,672 contro
  1,843 C ai pixel, -9,3% [-23,2; +7,1]); e' meglio di IFS nei giorni 1-2 e peggio nei giorni 4-5.
  Nella prova a secco di febbraio IFS sbagliava molto di piu' (2,859 alle stazioni): stagione
  diversa, da non generalizzare. D41 resta un modello di ricerca, fuori da P. Alle 20:17 UTC C: ha
  0,72 GiB liberi; verso le 20:20 l'autore rende solo online la cartella OneDrive `Desktop\Lavoro`.

## Decisioni dell'autore

- **D1** (11/10): P col miglior modello disponibile, poi congelato; spostato da D7 a P dal 01/12/2026.
- **D2** (11/10): esercizio avviato a mano, nessuna automazione; vale la regola del congelamento.
- **D3** (11-12/10): Meteotrentino incluso (licenza CC BY), unica neve fresca osservata vicino alle Dolomiti.
- **D4** (12/10): ingressi = analisi IFS + osservazioni dirette (IMERG subito, poi satellite e stazioni).
- **D5** (12/10): IMERG in ingresso e orizzonte a 7 giorni in P (orizzonte poi ridotto a 5 il 02/11).
- **D6** (14/10): solo ingressi che esistono davvero in tempo reale.
- **D7** (14/10): per la fine dei crediti dell'assistente, congelamento al 30/11, P dal 01/12/2026 al 30/04/2027.
- **Pre-registrazione 02/11**: regola di scelta appaiata (ingressi IFS, dominio + Dolomiti intere), metriche e verità di P, R sul fold 82.
- **Emendamento 02/11 notte**: 5 giorni (20 slot); satellite aggiunto, `tcc`/`sd` restano; neve in esercizio da VJ110C1.
- **03/11 sera**: satelliti sempre nella ricetta; prove E e quota sulla satellite; replica da 40 epoche, poi corsa da 200 epoche, si congela il punto migliore.
- **10/11**: ricetta di replica e finale = la quota.
- **10/11**: prova delle stazioni come ingressi (A22); se entrano, la verifica al punto resta su
  ARPAV e sui campi neve Meteotrentino.
- **14/11**: le stazioni si tengono nonostante A22; prova A23 delle stazioni come punti, con ARPAV e
  poi tutte le reti; tutte le stazioni restano verita' di P (osservazioni dopo l'emissione).
- **16/11**: finale con le stazioni come punti, al piu' 200 epoche, passo sul plateau.
- **20/11**: R accanto alla prova a secco.
- **21/11**: niente media di pesi; estensione della finale (poi fermata); giornata di P alle 09:30 UTC.
- **23/11**: misurare una correzione IFS invernale prima di decidere (scartata); nessuna
  pubblicazione del branch su GitHub.
- **23/11 sera** (D36): R aperto una volta; P salva anche i campi delle Dolomiti.
- **24/11** (D37): verifica di P a tutte le stazioni del cerchio e ai campi neve (SWE 06-06 UTC).
- **25-26/11** (D38): INCA come fonte a 1 km, senza perderne la risoluzione, pioggia INCA esclusa.
- **02/12** (D39): P resta sulla finale; la versione con INCA (epoca 52) gira ogni giorno accanto, fuori da P.
- **02/12** (D40): le previsioni IFS diventano ingressi di una correzione locale, fuori da P, con
  storico sotto 1 GB e nulla cancellato per fare spazio.
- **03/12** (D41): un terzo modello fuori da P, WindowGist con INCA e le corse IFS come ingressi, con
  uscite a 1 km; piano e regola del test fissati prima dei risultati.
- **04/12** (D42): archivio quotidiano della corsa C-LAEF a 1 km sulle Dolomiti, fuori da P.
- **05/12** (D43): codice e modelli di P si congelano entro il 20/12/2026; P conta dalla prima
  emissione dopo il congelamento (al piu' tardi il 21/12) al 30/04/2027.
- **05/12** (D44): intervalli jackknife-t a blocchi per le differenze relative appaiate; le decisioni
  prese restano com'erano.
- **06/12**: test unico di D41 a blocchi di 10 giorni, confermati dopo aver valutato quelli di 5;
  verita' all'istante (media delle due ore attorno allo slot) alle stazioni con medie orarie nel test
  di D41 e nella verifica di P; secondo avvio della giornata di P alle 13:30 UTC; archivio degli step
  IFS invariato; disco: per ora nessuna azione.
- **06/12 sera**: nel test unico di D41 il rivale IFS al punto usa l'orografia di IFS invece della z
  di ERA5; P si ricongela la sera stessa e conta dalla prima emissione delle 00 UTC dopo (07/12);
  disco: di nuovo nessuna azione.

## Lezioni imparate

- Le misure hanno smentito più volte aspettative ragionevoli (G2 contro H, soup, XSA, termini di
  loss): si misura prima di decidere ([CHAT_HISTORY](../agent/CHAT_HISTORY.md)).
- Conta l'architettura più della taglia (G2 a parità di parametri resta ~30% peggiore di H).
- La memoria impegnata, non la RAM visibile, è il vincolo principale: `MemoryError`, errore 1455,
  file di paging su disco quasi pieno ([todo](../agent/todo.md)).
- Niente lavoro pesante sulla CPU (valutazioni, test, previsioni) mentre si addestra.
- `OPENBLAS_NUM_THREADS=1` e meno batch anticipati riducono la memoria a numeri identici.
- OneDrive blocca file e cartelle (sola lettura, caricamento di store con hard link): servono
  letture ripetute (`83054fd`, `b76717d`).
- Le riprese devono ripristinare tutto lo stato: campionatore (`40e30c2`) e gruppi
  dell'ottimizzatore (`afba72d`); un difetto di ripresa invalida i confronti.
- Togliere un ingresso richiede di togliere anche gli ancoraggi che lo usano (`tcc` nella prima A).
- ERA5 e IFS coincidono quasi ovunque, ma non per `tcc` e `sd` sulle Alpi d'inverno: si giudica
  con gli ingressi dell'esercizio.
- Fra due corse con la stessa ricetta le fasce di quota delle Dolomiti cambiano fino al 13%: si
  giudicano dominio e Dolomiti intere, con regole fissate prima dei risultati.
- Il minimo di validazione segue l'orizzonte e i dati visti, non la regolarizzazione: la leva è
  stata l'orizzonte a 5 giorni.
- Le fonti satellitari possono sparire (Suomi NPP il 02/11): servono ripieghi verificati.
- VS Code è stata la principale fonte di lavoro perso (copie vecchie risalvate, perdita di `rg.exe`):
  `git status` a ogni ripresa.
- Le corse lunghe partono solo a ricetta chiusa (lezione della finale del 25/10).
- Un dato che esiste solo negli anni recenti (Bolzano dal 2021) e' raro in addestramento e
  sempre presente in validazione: va controllata la disponibilita' per anno prima di giudicare.
- Riscrivere uno store in place su OneDrive puo' cancellarlo a meta': si scrive accanto e si
  scambia con rinomine ripetute.
- Al punto l'errore viene soprattutto dalla griglia e dalla quota: ERA5 stesso sbaglia quanto il
  modello; lo scarto IFS - ERA5 cambia con la stagione e col tempo (inversioni), non solo con l'ora.
- Su tre stazioni il segno di un confronto cambia col tempo: a Vigo il vantaggio di IFS (+46,5% fino
  al 19/11) non e' piu' significativo con otto giorni freddi in piu'. Si riportano intervalli e
  sottoperiodi, non un numero solo.
- Uscite nuove che condividono i pesi possono peggiorare quelle esistenti (scambio a due vie con
  INCA): una fonte nuova non deve cambiare i pesi del modello congelato in esercizio.
- Una soglia su dati float32 va confrontata con tolleranza: 0,1 mm letto in float64 vale
  0,10000000149 e passa la soglia.
- Addestrare accanto all'esercizio lo ferma: con la memoria impegnata oltre l'85% le giornate di P
  non partono.

## Stato al 10/11/2026 e prossimi passi (storico)

Fonte: [agent/todo.md](../agent/todo.md), "Resta da fare prima del 30/11" (10/11) e calendario.

- **Replica in corso**: `h_6h_5g_sat_quota40_replica`, 40 epoche con seme 4321, per misurare il
  rumore fra corse; giudicata contro la prova in quota con ingressi ERA5 e IFS.
- **Corsa finale** `h_6h_5g_finale`: la quota con 200 epoche e pazienza 20, lanciata a mano con la
  guardia solo a prova delle stazioni giudicata (A22, aggiornamento qui sotto); si congela il punto migliore sulla validazione.
- **A10** (correzione della neve per quota) e **S0** (taratura diagnostica) sul modello finale.
- Recupero dei campi IFS in quota, pianificazione quotidiana di `giornata_p.ps1` e **prova a secco**
  con la base come rete di sicurezza ([OPERATIVITA.md](OPERATIVITA.md)).
- **Commit di congelamento entro il 30/11** con le impronte SHA-256 di pesi, statistiche, correzioni
  e codice di previsione.
- **P dal 01/12/2026 al 30/04/2027**.
- **R** sul fold 82 con la stessa ricetta e durata, dopo il congelamento.

### Aggiornamento del 10/11 pomeriggio

Fonte: [agent/todo.md](../agent/todo.md), voci A22, "ingressi in tempo reale" e A10 del 10/11.

- **Stazioni in tempo reale come ingressi (prova A22, richiesta dell'autore).** Sonda sulle reti:
  GeoSphere, Bolzano, Meteotrentino, MeteoSvizzera e DWD pubblicano entro ~1 ora; ARPAV con circa
  8 giorni di ritardo. Entrano GeoSphere, Bolzano, MeteoSvizzera e DWD (104 stazioni in 66 celle),
  le sole con storico locale per l'addestramento; ARPAV e i campi neve Meteotrentino restano
  indipendenti per la verifica. Per ogni slot d'ingresso: temperatura portata alla quota della
  cella e pioggia a 6 ore, con la disponibilita' (84 canali, 771 in tutto). La prova
  `h_6h_5g_stazioni40` parte da sola a replica chiusa e si giudica contro la prova in quota con la
  regola del 02/11; la finale da 200 epoche aspetta questo giudizio.
- **Ingressi in tempo reale controllati.** Tutti i campi escono in tempo reale; i campi in quota, le
  nuvole Meteosat e la neve da satellite erano fermi dal 02-03/11 perche' li aggiorna solo la
  giornata di P: recuperati il 10/11, e i campi in quota ora li scarica anche il supervisore ogni
  6 ore.
- **A10.** Verifica della correzione della neve contro i campi Meteotrentino in coda (parte quando
  la memoria lo permette); l'uscita corretta al punto e' pronta ma spenta finche' la regola del
  02/11 non la promuove.

## Stato al 23/11/2026 e prossimi passi (storico)

Fonte: [agent/todo.md](../agent/todo.md), "Stato al 23/11"; [agent/HANDOFF.md](../agent/HANDOFF.md),
sezioni 2-4.

- **Modello congelato**: `h_6h_5g_finale`, epoca 45 del fold 94; rete di sicurezza
  `h_6h_5g_base40`. La giornata di P gira da sola alle 09:30 UTC; le prove a secco vanno fino al
  30/11, P conta dal 01/12/2026 al 30/04/2027 (date poi cambiate da D43 il 05/12: congelamento
  entro il 20/12/2026, P dalla prima emissione dopo il congelamento, al piu' tardi il 21/12).
- **Da fare**: controllo di `TEMP_MED` di ARPAV dopo il download del 25/11; strumenti e valutazione
  unica di R (fold 82, epoca 35, ingressi ERA5); strumenti del primo rapporto di P (gennaio), con la
  verifica alle stazioni.
- **Ricerca fuori da P**, solo in moduli nuovi: correzione IFS che dipenda dal regime o correzione
  statistica sulle stazioni per il prodotto al punto; taratura dell'incertezza del primo giorno.

## Stato al 02/12/2026 e prossimi passi (storico)

Fonte: [agent/todo.md](../agent/todo.md), "Stato al 02/12"; [agent/STATE.md](../agent/STATE.md).

- **P in esercizio** con `h_6h_5g_finale` (epoca 45) e la rete di sicurezza `h_6h_5g_base40`, ogni
  giorno alle 09:30 UTC, 119 impronte verificate (`2af614b`); la versione con INCA gira accanto, fuori
  da P. Manca la prima emissione (01/12): se la NASA pubblica gli slot IMERG mancanti si ricalcola.
- **In corso**: lo storico delle corse IFS per la correzione locale (D40), poi la scelta delle
  varianti e la prova pre-registrata; se vince, gira ogni giorno accanto a P.
- **Da fare**: primo rapporto di P a gennaio (verifica a ERA5, alle stazioni e ai campi neve);
  versione con INCA a senso unico (dalla griglia da 28 km a quella fine) sopra la finale congelata, dopo P o in una copia separata; correzione del
  caldo di INCA nelle valli del Cadore; INCA v2 in tempo reale (la v1 finisce a dicembre); ripiego
  per la CLM MSG a 0 gradi (garantita fino a marzo 2027, decisione entro il 28/02/2027).

## Stato al 06/12/2026 e prossimi passi

Fonte: [agent/todo.md](../agent/todo.md), "Stato al 06/12" e "Stato al 05/12"; [agent/STATE.md](../agent/STATE.md).

- **P ricongelato**: la giornata di P gira con `h_6h_5g_finale` (epoca 45) e la rete di sicurezza
  `h_6h_5g_base40`, ogni giorno alle 09:30 UTC e, dal 07/12, anche alle 13:30 (decisione del 06/12),
  con la versione con INCA accanto, fuori da P. Ricongelamento il 06/12 alle 19:35 UTC (`e09bf94`,
  `38fd619`, 128 impronte, D43): P conta dall'emissione delle 00 UTC del 07/12/2026 al 30/04/2027 e
  ogni modifica successiva a un file del manifesto richiede un nuovo ricongelamento, che sposta
  l'inizio di P. Con meno di 3 GB liberi su C: (0,72 GiB alle 20:17 UTC del 06/12, poi 0,21-0,39 GiB
  anche dopo che l'autore ha reso solo online la cartella OneDrive `Desktop\Lavoro`) gli scarichi di
  IMERG e dei campi in quota si rifiutano e una giornata puo' restare senza previsione; per ora
  nessuna azione (autore, 06/12, confermata la sera).
- **Fatto il 06/12**: le correzioni dei rilievi delle verifiche dei giri 1-5 della revisione
  avversaria (da `afc629c` a `aed99a1`) e del quadro del giro 6 (`f0961a3`); D41 finita alle 13:51 UTC
  (arresto anticipato dopo l'epoca 39, migliore l'epoca 9); due prove a secco della valutazione di
  D41 sulla validazione (16:13-16:19 UTC e, con l'orografia di IFS, 18:48-18:55 UTC); la suite
  completa prima del ricongelamento (18:50-19:23 UTC, 125 file); il ricongelamento di P (19:35 UTC);
  il test unico di D41 (19:37-19:58 UTC): non vince, batte la versione con INCA ma non IFS.
- **Prossimi passi**, in quest'ordine ([agent/todo.md](../agent/todo.md)): il nuovo render della
  presentazione, con l'esito di D41 sulla diapositiva 13; solo con piu' di 3 GB liberi su C:, la
  ricostruzione delle ore MeteoSvizzera prima del 2018 nello store delle stazioni e lo scarico delle
  15 corse IFS mancanti del 2025; dopo P, perche' toccano file congelati, i rilievi aperti nucleo-02
  (`src/dwf/train.py`) e dati-07 (`src/dwf/data/corse_ifs.py`).
- **Da fare**: decidere se far girare ogni giorno la correzione locale (D40) accanto a P; primo
  rapporto di P (verifica a ERA5, alle stazioni e ai campi neve); verifica delle uscite a 1 km
  quotidiane alle stazioni ARPAV; versione con INCA a senso unico sopra la finale congelata, dopo P o
  in una copia separata, e prima la correzione del caldo di INCA nelle valli del Cadore; quando la v1
  di INCA si ferma (dicembre), ristima del raccordo v2 -> v1 e v1 tolta dallo scaricamento
  quotidiano; ripiego per la CLM MSG a 0 gradi (garantita fino a marzo 2027, decisione entro il
  28/02/2027).
