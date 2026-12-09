# Confronto G, H, G2 sul fold 94 (settembre 2026)

Note per chi riprende il lavoro. Tutto cio' che segue e' misurato; dove non lo e', e'
detto. Log grezzi (spostati il 21/10 da `C:\dev` a `<cartella fuori dal repo>\C_dev_resto`): `g_lungo.log`, `h_lungo.log`, `g2_lungo.log`.

## Domanda e disegno

Due architetture che competono, non una evoluzione dell'altra:

- **G**, `GlobalContextNet`: stelo convoluzionale a piena risoluzione, poi attenzione
  densa globale su token `patch x patch`.
- **H**, `WindowGistNet` (`architecture: window_gist`, fino al 25/09 `atlas`): attenzione
  locale a finestre spostate piu' ramo globale compresso,
  RoPE 2D, niente percorso a piena risoluzione.

G e H differivano anche per taglia (2,02 M contro 7,32 M) e patch (8 contro 4). **G2**
toglie entrambi i confondimenti: architettura di G, patch 4, 7,29 M parametri.

| | G | G2 | H |
|---|---|---|---|
| config | `configs/g_lungo.yaml` | `configs/g2_lungo.yaml` | `configs/h_lungo.yaml` |
| parametri | 2.017.443 | 7.287.771 | 7.316.016 |
| patch / embed / blocchi / teste | 8 / 192 / 4 / 4 | 4 / 456 / 4 / 8 | 4 / 256 / 4 / 8 |
| costo attenzione nei token | quadratico | quadratico | lineare |

Tutto il resto coincide: dati, 21 slot in ingresso, 9 in uscita (+6 a +54 h), 406 canali
in, 99 out, perdita, seme 1234, 40 epoche da 1024 campioni, lr 3e-4 coseno, cache di
normalizzazione condivisa (digest `ff65cecfcf34`). `hca_pool` spento in G2 di proposito:
e' il meccanismo di H, accenderlo renderebbe il confronto una tautologia.

## Risultati in validazione

| | epoche | migliore | val_loss | MAE t2m | vento | tcc |
|---|---:|---:|---:|---:|---:|---:|
| G | 40 | 39 | 12,4203 | 1,290 C | 1,90 m/s | 23,84 pp |
| H | 40 | 39 | **6,8209** | **1,094 C** | **1,63 m/s** | **21,57 pp** |
| G2 | 12 (interrotta) | 11 | 15,8762 | 1,415 C | 2,01 m/s | 25,03 pp |

Traiettorie a confronto, val_loss:

| epoca | G | G2 | H |
|---:|---:|---:|---:|
| 0 | 36,59 | 37,31 | 25,82 |
| 5 | 20,08 | 20,09 | 15,46 |
| 11 | 16,76 | 15,88 | 11,84 |

**Conclusione: il vantaggio di H viene dall'architettura, non dalla taglia.** G2 ricalca
G per dieci epoche e se ne stacca solo del 5% all'epoca 11, mentre resta circa il 30%
peggio di H a ogni epoca in modo stabile.

H ha superato il risultato finale di G gia' all'epoca 11. Nessuna delle due corse
complete ha raggiunto il plateau: entrambe miglioravano all'ultima epoca.

## Limiti, da dichiarare sempre

- **Un solo seme per braccio, un solo fold.** In `DECISIONS.md` D5 il rumore fra semi
  sul banco valeva 0,059 gradi e rendeva indistinguibili cinque varianti. Qui il divario
  e' molto piu' grande (MAE 1,094 contro 1,290, val 45% sotto), ma non e' stato misurato
  il rumore fra semi su queste configurazioni.
- G2 fermata a 12 epoche su 40: non esclude un recupero tardivo, lo rende improbabile.
- Nessuna convergenza: si misura chi impara piu' in fretta a budget fisso.
- Valutazione su test: vedi sezione sotto.

## Tempi per epoca

Il tempo per epoca dipende dal piano energetico e dalla ventilazione piu' che dal codice.
Confrontare solo **minimi**, e solo nelle stesse condizioni.

| | minimo | piano energetico |
|---|---:|---|
| G | 2.273 s | Bilanciato (mai misurata sotto Ultimate) |
| H | 3.367 s | Ultimate Performance, dall'epoca 7 |
| G2 | 9.617 s | Ultimate Performance |

- H sotto Bilanciato stava a ~6.150 s: il passaggio a Ultimate Performance (GUID
  `6a7f8a1f-0f62-45ac-83a1-91d260be5f96`) ha tolto circa il 45%.
- Ventole coperte: G da 2.273 a ~3.700 s. PC soffocato o sospeso: H epoche 20-21 da
  13.643 e 23.948 s, G2 epoca 5 da 42.302 s. **I valori delle metriche non cambiano**, il
  calcolo e' deterministico; si perde solo tempo.
- Memoria: H ~2 GB, G2 1,6 GB con picco 2,9 GB. `need_weights=False` nell'attenzione di G
  evita di materializzare la matrice dei pesi (1,4 GB per blocco a 6.666 token).

## Ottimizzazioni di velocita' applicate, tutte a qualita' identica

| intervento | misura | commit |
|---|---|---|
| lettura zarr senza dask (`chunks=None`) | 0,526 -> 0,272 s per finestra, **1,94x**, valori bit a bit identici | `6b1cc2c` |
| descrittori topografici calcolati una volta con `crop_size: null` | 0,597 -> 0,356 s per campione, **1,68x** | `2548088` |
| mappa di peso spaziale in cache | piccolo | `e9381d7` |
| campionamento a blocchi (`window_block`) | implementato, **non collegato allo YAML** | `79306a8` |

Effetto combinato su G: epoca da 3.556 a 2.862,9 s (-19,5%), previsto 48 min, misurato
47,7. Ripartizione di un passo: calcolo ~1,5 s, lettura ~0,25 s, costruzione canali
~0,35 s. **I dati sono un terzo del passo**, quindi il campionamento a blocchi ha un tetto
del 15-20%.

Ipotesi scartate con misura: operai paralleli (2,318 contro 2,333 s/batch), meno thread
su CPU ibrida (4-16 thread tutti fra 2,39 e 2,73 s/batch, rumore), banda del disco (NVMe
usato a ~100 MB/s), stima di 2,7x per il campionamento a blocchi. Il primo confronto
"con dask contro senza" dava 2,48x ed era sbagliato: la cache del sistema favoriva la
seconda lettura. **Alternare sempre l'ordine** nelle misure di lettura.

## Difetti di H trovati e corretti prima della corsa

Entrambi riprodotti, corretti, coperti da `tests/test_window_gist_correzioni.py`.

1. **RoPE incoerente nel ramo globale compresso**: query con coordinate della griglia
   fine, chiavi con quelle della griglia grossa. Con ingresso uniforme la query (4,4)
   massimizzava il punteggio sulla chiave (4,4), il cui centro vero e' (17,5; 17,5).
   Ora `_CompressedGlobalAttention._centers` passa i centri dei blocchi, bordi parziali
   compresi.
2. **Shift pari alla finestra**: `shift = spec.patch` con patch 8 dava shift 8, cioe' una
   finestra intera, quindi nessun flusso fra finestre. Gradiente dalla query (7,7) al
   token (8,7): 0,0 con il difetto, 0,2807 con `window // 2`.

## Valutazione su test

Fold 94, 331 finestre mai viste, calibrazione della pioggia stimata sulle 211 di
validazione. Comando: `scripts/evaluate_model.py --config configs/<g|h>_lungo.yaml --fold
94 --split test`, con `PYTHONIOENCODING=utf-8` da console Windows. Tabelle in
`models/<g|h>_lungo/fold_94/metrics.parquet`.

| variabile | metrica | G | H | persistenza diurna |
|---|---|---:|---:|---:|
| t2m | RMSE (C) | 1,528 | **1,308** | 2,468 |
| t2m | MAE (C) | 1,019 | **0,872** | 1,649 |
| t2m | copertura banda 90% | 0,899 | 0,900 | - |
| pioggia | Brier skill score | 0,192 | **0,251** | -0,697 |
| pioggia | F1 | 0,425 | **0,475** | 0,230 |
| neve | F1 | 0,350 | **0,421** | 0,212 |
| nuvole | MAE normalizzato | 0,589 | **0,538** | - |
| vento u / v | RMSE normalizzato | 0,529 / 0,548 | **0,473 / 0,499** | - |

RMSE di t2m per scadenza, da +6 a +54 ore:

| | +6 | +12 | +18 | +24 | +30 | +36 | +42 | +48 | +54 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G | 1,03 | 1,27 | 1,28 | 1,41 | 1,48 | 1,68 | 1,73 | 1,80 | 1,87 |
| H | **0,85** | **1,00** | **1,08** | **1,19** | **1,30** | **1,40** | **1,48** | **1,57** | **1,67** |
| diurna | 2,07 | 2,06 | 2,04 | 2,05 | 2,69 | 2,66 | 2,68 | 2,68 | 3,04 |

**H batte G su tutte le metriche e a ogni scadenza; entrambi battono la persistenza
diurna a ogni scadenza.** Il vantaggio visto in validazione regge su dati mai visti.

Due debolezze di H misurate qui:

- pioggia su tutti i punti: MAE 0,220 mm contro 0,084 della persistenza. La previsione e'
  troppo sfumata dove non piove (doppia penalita');
- la calibrazione isotonica della pioggia **peggiora** il test: errore di calibrazione da
  0,0025 a 0,0069, Brier da 0,0639 a 0,0641. La probabilita' grezza e' gia' calibrata.

## H_2: mixer temporale, fermato dopo l'epoca 24

L'utente ha interrotto H_2 dopo 25 epoche completate per passare all'esperimento H_3.
Snapshot `latest` e checkpoint migliore coincidono sull'epoca 24: val_loss 7,6448,
MAE t2m 1,124 C. H_1 a 40 epoche ha val_loss 6,8209, MAE 1,094 C; **non e' un confronto
a budget uguale**. `scripts/confronta_corse.py h_lungo h_2_mixer_temporale` ora legge
la storia anche dallo snapshot e segnala che il confronto e' provvisorio.

Per il confronto a costo teorico minimo per epoca, dai log: H_1 minimo 3.366,6 s,
H_2 minimo 3.523,8 s. Al tempo virtuale di H_2 dopo l'epoca 24 (24,47 ore),
H_1 avrebbe terminato l'epoca 25: miglior val_loss 8,4090 (epoca 24) contro 7,6448
di H_2. E' una simulazione a minimi costanti, non una corsa eseguita con quei tempi.
L'utente ha deciso di **tenere il mixer per H_3** in base alla qualita' raggiunta
per ora di calcolo, accettando che non sia dimostrato un vantaggio alla convergenza.

Riproduzione: log `registro/20260925_135155_train_model.log` e
`registro/20260925_175411_train_model.log`, checkpoint
`models/h_2_mixer_temporale/fold_94/latest/training_state.json`.
