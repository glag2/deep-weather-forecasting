# Sfide del 10-11/10 e come sono state affrontate

Periodo: dalla fine della campagna H (ricetta H9 + sole) alla prima previsione in tempo reale.
Ogni voce: problema, prova, soluzione, stato. I dettagli della neve sono in
`2026-10-11_neve_soglie.md`; l'inventario delle fonti in `2026-10-10_fonti_dati/`.

## 1. Precipitazione osservata in ingresso

- **Problema.** Le analisi IFS non contengono precipitazione e l'autore ammette in ingresso
  solo pioggia osservata. Senza `tp`/`sf` in ingresso (`h_feat_4_senza_pioggia`) la
  validazione migliora (1,2913 contro 1,2980) ma la neve sulle Dolomiti peggiora del 3,1%
  [+0,7; +5,3] e nella fascia 1200-1700 m dell'1,7%: per il contratto e' "respinta".
- **Decisione dell'autore.** Baseline a 6 h senza pioggia in ingresso (l'unica eseguibile in
  tempo reale) e fonte osservata da aggiungere dopo.
- **Ricerca della fonte.** CDSE non ha dati atmosferici ne' precipitazione (427 collezioni
  verificate). Il sub-agente ha censito 124 fonti, ma 118 restano parziali perche' quelle
  utili richiedono account. Requisiti: archivio da prima del 2019, tempo reale entro 24 h,
  stesso prodotto nei due casi. Solo **NASA IMERG Late V07** li soddisfa (archivio dal 1998,
  primo granulo V07B; recenti V07C). Scartati: CMORPH (V1.0 non scaricabile, V0.x dal 2023),
  radar e griglie da pluviometri (archivi corti o senza tempo reale), H SAF e GSMaP
  (accesso con registrazione; GSMaP resta riserva).
- **Accesso.** Account Earthdata dell'autore in `.env`; le credenziali vanno solo a
  `urs.earthdata.nasa.gov`, gli altri redirect sono rifiutati. Il server ritaglia il dominio
  (OPeNDAP): 153 kB a mezz'ora in netCDF-4, letto con `h5py` (dipendenza approvata, 0 CVE
  note su OSV). Latenza misurata 14,9 h. Copertura 100% delle celle anche a 60-75 N.
- **Prove di un mese contro `tp` ERA5 a 6 h:**

  | Mese | Dolomiti: rapporto IMERG/ERA5 | corr celle | corr serie | Alpi: rapporto | 60-75 N: rapporto |
  |---|---:|---:|---:|---:|---:|
  | gennaio 2019 | 0,25 | 0,48 | 0,71 | 0,47 | 0,39 |
  | luglio 2019 | 0,90 | 0,31 | 0,49 | 0,95 | 0,88 |
  | novembre 2019 | 0,94 | 0,76 | 0,93 | 0,94 | 0,48 |

  IMERG e' debole nei mesi freddi e secchi e a nord di 60 N, buono negli eventi autunnali
  che contano per la neve. Download 2002-oggi avviato (~16 min a mese).
- **Stato.** In corso; poi corsa "baseline 6 h + IMERG" (todo 4.2).

## 2. Ingressi IFS diversi da ERA5 (tempo reale)

- **Problema.** La rete e' addestrata su ERA5, che esce con ~5 giorni di ritardo; in tempo
  reale gli ingressi sono analisi IFS. Confronto nov 2025-lug 2026: sul dominio quasi
  uguali (t2m -0,11 K), sulle Dolomiti t2m -0,60 K (-1,06 K sopra 1700 m), `sp` con MAE
  1368 Pa per le orografie diverse, `sd` sopra 1700 m con MAE 0,137 m.
- **Correzione.** Scarto medio IFS - ERA5 per variabile, ora UTC e cella su 780 istanti,
  escluso il periodo di validazione (`scripts/stima_correzione_ifs.py`), sottratto in
  lettura (`LettoreCorretto`). Risultato sulle 53 finestre di validazione
  (`scripts/valuta_ingressi_ifs.py`), MAE di t2m contro ERA5 vero, media delle scadenze:

  | Gruppo | ingressi ERA5 | IFS grezzo | IFS corretto |
  |---|---:|---:|---:|
  | dominio | 1,06 | 1,21 | 1,14 |
  | dominio >1700 m | 2,10 | 2,62 | 2,30 |
  | Dolomiti | 1,29 | 1,80 | 1,56 |
  | Dolomiti >1700 m | 1,36 | 2,14 | 1,74 |

  A +6 h sulle Dolomiti: 0,89 / 1,42 / 1,04. La correzione recupera circa meta' della
  perdita; resta il residuo non lineare (giorno per giorno, non solo in media).
- **Stato.** Attiva di default in `scripts/previsione_operativa.py`. Prossimo tentativo per
  il residuo: breve fine-tuning sulle analisi IFS fuori dalla validazione (todo 5.2).

## 3. Difetti trovati nella catena di previsione

- **Kelvin contro Celsius.** Le analisi IFS decodificate sono in kelvin, la pipeline lavora in
  gradi Celsius (il lettore Zarr converte con `store_offset`). Senza conversione la prima
  previsione dava probabilita' di precipitazione 0,99 ovunque e nessuna neve a -7 C. Trovato
  confrontando la stessa finestra con ingressi ERA5 e IFS canale per canale; corretto con
  `to_working_units` in `LettoreFinestra`, con test.
- **Longitudini mancanti.** `predict_window` non passava le longitudini, necessarie ai canali
  della geometria solare: la previsione falliva. Corretto in `src/dwf/predict.py`.
- **Verifica.** Dopo le correzioni, stessa finestra del 01/03/2026: previsioni con ingressi
  ERA5 e IFS coerenti (p(prec) media 0,34 contro 0,34).

## 4. Stazioni dei paesi confinanti

- **Problema.** La verifica al punto aveva solo GeoSphere (Austria).
- **Fatto.** ARPAV (orari dal 2010, CC BY 4.0), Provincia di Bolzano (10 min dal 06/2021, CC0,
  con altezza neve in quota), MeteoSvizzera (SwissMetNet dal 2000 e rete manuale con neve
  fresca, CC BY 4.0), DWD (giornalieri con neve fresca e orari, CC BY 4.0). Svizzera e
  Germania sono a 125-250 km: servono alla verifica per quota sulle Alpi.
- **Ostacoli risolti.** DWD non passa dal proxy di rete e il bundle Windows non ha la sua
  radice pubblica: si usa `certifi`. ARPAV esporta il CSV solo dopo aver impostato il periodo
  nella sessione (POST del modulo); era lento (~1 h per anno) ed e' stato riordinato dal piu'
  recente. MeteoSvizzera scrive i metadati in Windows-1252. GeoSphere elenca sotto-stazioni
  con `group_id` che duplicano la principale: escluse.
- **Convenzioni temporali verificate** sulla documentazione: MeteoSvizzera e GeoSphere UTC
  con fine intervallo per i valori orari (giornalieri MeteoSvizzera di neve e pioggia
  6-6 UTC, etichetta all'inizio); ARPAV ora solare a fine ora; Bolzano CET/CEST esplicito.
- **Lacune.** La rete neve ARPAV non e' esposta (pagine e API del portale: 504); Meteotrentino
  non dichiara una licenza.
- **Prima verifica al punto** (`scripts/verifica_stazioni.py`, 8 stazioni GeoSphere entro
  60 km, validazione), MAE di T dopo la correzione di quota:

  | Stazione | quota m | km | modello | ERA5 | bias modello |
  |---|---:|---:|---:|---:|---:|
  | Sillian | 1081 | 27,6 | 1,98 | 2,07 | +0,26 |
  | Kornat | 990 | 37,9 | 1,33 | 1,12 | -0,43 |
  | Lienz | 661 | 44,2 | 2,68 | 2,86 | +0,95 |
  | Koetschach-Mauthen | 705 | 44,7 | 2,57 | 2,44 | +1,46 |
  | St. Jakob i. D. | 1383 | 47,2 | 2,18 | 2,24 | +0,52 |
  | Dellach | 628 | 53,8 | 2,72 | 2,67 | +1,53 |
  | Virgen | 1212 | 55,9 | 2,01 | 1,99 | -1,57 |
  | Kals | 1352 | 57,6 | 1,75 | 1,57 | -1,12 |

  Il modello e' vicino a ERA5 stesso: il limite e' la griglia a 0,25 gradi, non la
  previsione. Le stazioni di fondovalle (Lienz, Dellach, Koetschach) sono piu' fredde di
  1-1,5 C del previsto: inversioni invernali che il gradiente fisso non vede (todo 6.1).
  Pioggia a 6 h: MAE modello ~0,44 mm, ERA5 0,42-0,61 mm. Il totale stampato da quella corsa
  contava due volte cinque stazioni (sotto-stazioni, ora escluse): va rilanciato con ARPAV e
  Bolzano.

## 5. Neve fresca a 24 h

Misurata per la prima volta: buona a 1 mm, sottoprevista a 10 mm, assente a 20 mm. Diagnosi
e piano in `2026-10-11_neve_soglie.md`; priorita' alle teste per soglia (todo 7.1).

## 6. Copertura nevosa da satellite

- CLMS SCE 500 m scaricato (3487 giorni dal 2017). Download bloccato un'ora da un
  `PermissionError` di Windows sul manifest, con i worker che continuavano a scaricare a
  vuoto: sostituzione con riprova e cancellazione della coda in caso di errore.
- Il catalogo CLMS era fermo al 16/09 (non tempo reale); MODIS esiste dal 2000 ma con ~2
  giorni di ritardo. Modo d'ingresso ancora da decidere (todo 1.11).

## 7. Esercizio e ambiente

- **Riavvio del PC (11/10).** L'addestramento a 6 h era gia' finito (12 minuti prima); dati e
  manifest integri; raccolta IFS riavviata; sub-agente del report interrotto.
- **Editor che risalva copie vecchie.** Ha cancellato due voci del todo (1.12 e 1.13):
  ripristinate. Regola confermata: controllare `git diff` prima di modificare e committare
  subito.
- **Previsione operativa** (`scripts/previsione_operativa.py`): ultime 21 analisi IFS, ~11 h
  di ritardo sull'ultima analisi, correzione verso ERA5 attiva, temperatura alla quota reale
  (945 m contro 1484 m della cella), neve per giorno, provenienza in `datasets/previsioni/`.

## Questioni aperte

1. Residuo dello scarto IFS-ERA5 in montagna (fine-tuning, todo 5.2).
2. Neve a 10 e 20 mm (teste per soglia, todo 7.1) e a 72 h (orizzonte, todo 9.1).
3. Inversioni di fondovalle al punto (todo 6.1) e verifica su neve misurata.
4. Esercizio quotidiano da dicembre (todo 5.5).
