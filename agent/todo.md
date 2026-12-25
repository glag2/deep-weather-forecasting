# To do

Riscritto l'08/10/2026 **in ordine di esecuzione**: si lavora dall'alto verso il basso,
salvo dipendenze dichiarate. Il todo precedente, con storia, motivazioni e fonti dei
paper, e' integro in `agent/research/2026-10-08_archivio_todo.md`; quello del 25/09 in
`agent/research/2026-09-25_archivio_todo.md`. Risultati e report stanno in `agent/research/`.

## Stato al 25/12/2026, 11:00 (ramo `confronto-ecmwf`, sopra `cruscotto-avanzamento`; quadro da tenere aggiornato)

**A27 prosegue sulla iGPU con la perdita nuova** (autore, 22/12): fermata alle 17:58 e ripresa alle 18:04
con `configs/h_6h_5g_globale_crps.yaml` in `models/h_6h_5g_globale_crps`, dai pesi dell'epoca 14 piu' 576 passi
della 15 (`scripts/cambia_perdita.py`); la 15 si rifa' intera. Migliore, pazienza e plateau ripartono da
capo. Circa 3,6-3,9 ore a epoca, 200 al massimo. La `val_loss` nuova **non** si confronta con la vecchia: valgono le
MAE. Epoca 14 con la NLL: `val_loss` 3,1279, t2m 1,672 C, vento 2,498 m/s, nuvole 25,71 punti.
Nessun giudizio prima della fine (autore, 19/12). In pausa dalle 18:31 alle 20:01 (GPU all'autore), ripresa dal
passo 64 della 15 con le derivate della CRPS in forma chiusa: stessi valori, 0,47 s a passo in meno.
Epoca 15, la prima con la CRPS, chiusa alle 00:23 del 23/12: t2m 1,654 C, vento 2,405 m/s, nuvole 23,19 punti
(limitate a [0, 1]; prima il 4% delle previsioni ne usciva), `val_loss` 5,5671 nella scala nuova. Epoca 16, chiusa
alle 5:58: `val_loss` 5,5412, t2m 1,646 C, vento 2,38 m/s, nuvole 22,87 punti. Epoca 17, chiusa alle 12:30:
`val_loss` 5,510, t2m 1,632 C, vento 2,37 m/s, nuvole 22,8 punti. In pausa dalle 14:31 alle 16:11 (autore),
ripresa dal passo 576 della 18. Epoca 18, chiusa alle 18:09: `val_loss` 5,481, t2m 1,620 C, vento 2,35 m/s,
nuvole 22,7 punti. Poi ogni epoca e' stata la migliore: 19 `val_loss` 5,455, t2m 1,615 C; 20 5,431, 1,601 C;
21 5,401, 1,589 C; 22 5,382, 1,581 C; 23, chiusa alle 15:24 del 24/12, 5,374, 1,581 C, vento 2,30 m/s, nuvole
22,4 punti; 24 5,360, 1,576 C; 25 5,337, 1,568 C; 26 5,326, 1,564 C; 27 5,309, 1,561 C. 0 cadute dalla
ripresa del 23/12; dalla notte del 25/12 il ritmo oscilla fra 12 e 19 s a passo, forse per il calore.

**Confronto con ECMWF (autore, 23/12, D49)**: base IFS HRES, bersaglio AIFS Single, da 1 a 5 giorni.
Scheda, comandi e limiti in `agent/research/2026-12-24_confronto_ecmwf.md`. In inverno (11 partenze) AIFS fa
0,83 C contro ERA5 e IFS 1,12; A27 all'epoca 23 fa 1,58.
- [x] `scripts/scarica_confronto_ecmwf.py`: provato, corse invernali misurate (`datasets/confronto_ecmwf/`).
- [ ] le corse del test: 68 su 160, fermate il 24/12 per RAM scarsa accanto ad A27; a corsa ferma si riprende
  rilanciando, ~55 minuti.
- [x] `scripts/confronta_ecmwf.py`: rapporto AIFS contro IFS provato sui dati veri; la parte che fa prevedere
  la rete provata solo con una rete finta.
- [ ] ingressi del test: analisi IFS globali (`costruisci_ifs_globale.py`, 1,5 GB) e correzione mensile
  stimata senza il periodo di test (`stima_correzione_mensile.py --escludi`, 0,3 GB).
- [ ] a corsa finita, prova con `--split val`, poi il test.

- **Una validazione sola (autore, 22/12 sera)**: dal riavvio delle 20:37 (passo 192 della 15) A27 gira con
  `--solo-pesi-medi`, cioe' a fine epoca valida solo la media esponenziale dei pesi. Con la NLL la media aveva
  vinto in tutte le 13 epoche dopo la prima: 19 minuti a epoca risparmiati. L'addestramento e' identico e
  l'impronta non cambia; si rinuncia ad accorgersi di un'epoca in cui vincerebbero i pesi grezzi.
- **Ritmo di A27**: con la NLL 11,5-12,3 s a passo a PC libero o quasi, 13-15 col PC in uso (rallenta anche la
  lettura dei dati, tutta su CPU). Con la CRPS, dopo la correzione, 12,4-16,3 fra le 21 del 22/12 e l'1:20 (media
  13,9), con 0,7-2 GB di RAM libera; 12,3 di notte a PC fermo. Le righe `[anticipo ...]` del log danno ogni 64 lotti
  ora, lettura e attesa.
- **Coperchio del portatile aperto durante A27**: nella notte del 23/12 era chiuso, col monitor esterno collegato, e il
  PC teneva CPU e GPU insieme a 10 W invece di 25: 23-25 s a passo dalle 2:45 alle 11:31, 12,8 appena riaperto. Nelle
  notti del 21 e 22/12, coperchio aperto e schermo spento, 11,5. Lo stato e' negli eventi Kernel-Power 506
  (`LidOpenState`).
- **Pausa e ripresa**: creare `ztemp\log\a27_FERMA`, chiudere lanciatore e corsa; per ripartire togliere il file,
  mettere da parte i log e avviare lanciatore e sorveglianza. Si perdono al piu' 64 passi.
- **Perdita rivista (22/12)**, prove su un banco piccolo in `agent/research/2026-12-22_perdita_crps.md`:
  nuvolosita' censurata a [0, 1] -8,3% di MAE; CRPS al posto della NLL su temperatura e vento -2,5 / -2,8%,
  meta' o piu' dalla scelta dell'epoca.
- **La corsa con la NLL resta intatta** in `models/h_6h_5g_grezzi_globale` (epoche 10-14, latest e snapshot a
  meta' della 15): si puo' riprendere da li'. Log in `ztemp/log/a27_nll`.
- La cartella da cui gira e' sul ramo locale `a27-perdita-crps` (storia vecchia, mai push): stesso codice di
  `perdita-gaussiana`.
- `datasets/inca_pdi_6h.zarr` e' un **collegamento** (junction) allo store col nome di prima. Si toglie con
  `cmd /c rmdir`, mai con una cancellazione ricorsiva, che svuoterebbe lo store vero.
- [ ] A fine A27: fattore del sigma per variabile e scadenza stimato sulla validazione (non e' nel codice).
- **Cadute del driver risolte (20/12)**: con `UR_L0_SERIALIZE=2` nessuna caduta dalle 12:59 del 20/12.
  `UR_L0_SERIALIZE=1` provato: stessa velocita', si tiene 2.
- **Velocita'**: lettura anticipata di un lotto (13,6 -> 11,6 s a passo). Registratore e snapshot frequenti
  non costavano quasi nulla.
- **Strumenti in `scripts/igpu/`** (21/12, da `ztemp/`; tabella in `docs/SCRIPT.md`). La corsa in atto usa
  ancora le copie in `ztemp/`, equivalenti: si passa ai nuovi al prossimo riavvio voluto, non prima.
  `progresso.ps1` rifatto il 23/12 (uguale a `ztemp\a27_progresso.ps1`): una schermata con stato, ora di fine, errori,
  epoche (anche quelle con la NLL), ritmo, memoria e quanto si perderebbe con una caduta.
- **Punto di interesse (PDI)**: le coordinate si leggono da `DWF_PDI` nel `.env`; senza, vale il centro
  arrotondato (`dwf.punto`). I PDF dei rapporti non sono piu' versionati.
- [ ] **A fine A27**: gli store INCA si chiamano qui `inca_pdi_6h.zarr` e `inca_v2_pdi_6h.zarr`, su questo PC
  hanno ancora il nome di prima e al primo si arriva dal collegamento qui sopra. Finche' A27 non e' finita non
  rinominarli e non cambiare ramo nella cartella da cui gira.
- [ ] Regola di giudizio di A27: quella di D46 chiede i pesi di novembre, che non esistono piu' (D48).
- [ ] Dopo un riavvio del PC niente rilancia A27.
- RX 580 da 4 GB: non utilizzabile per l'addestramento (verificato il 20/12).

## Stato al 19/12/2026, 21:45

Tutto gira su questo PC, nella cartella del progetto (`.venv`); log, pid e
script di lancio in `ztemp\log` e `ztemp\*.ps1`. I lanciatori decidono dal codice d'uscita (0 fatto; 3 per
le stazioni = finito con file rifiutati per sempre dal server; altro = si rilancia). Ogni download Python
cede la banda al browser (`scripts\precedenza_rete.py` + hook in `scripts\avvio_rete`, `08c324b`).

**Revisione del codice prima della costruzione (12/12)**, correzioni approvate dall'autore:
C1 `4bcc8c3` (store accumuli marcato a 6 ore a fine giro), C2 `4f9a418` (differenze IFS: niente buchi
silenziosi, si ferma su errori temporanei e su corse non convertite), C3 `606b814` (ERA5 globale parte
anche senza lo store in quota), C4 `f29a64a` (pause di P solo con `--pause-p`; da rivedere ad A27 finito),
C5 orografia INCA v1 scritta (7-3513 m), C6 `080af69` (stazioni: coda dei falliti rielaborata fino a
svuotarsi), C7 lanciatori sul codice d'uscita.

**Verifiche e lint (12/12)**: Hypothesis e CrossHair nel gruppo `dev`; test di proprieta' su
ingestione, tempo reale, slot, feature e fisica (`3b83606`); bug di Meteotrentino corretto (`8f842b1`).
Suite: 2231 test verdi. `ruff check` pulito su tutto il repo: 603 segnalazioni corrette senza
cambiare il codice eseguibile (AST confrontato con HEAD): `1dfb4eb`; notebook con `fold_dir`
importato: `1f7ac65`; contratti CrossHair senza limiti arbitrari, tutti analizzati: `f28a81e`.

**13/12 11:15**: accumuli CDS, l'attesa caduta reinviava la richiesta (tre sullo stesso account per
il blocco 2015-2017). Corretto in `7e01254`: l'ID resta accanto al parziale e si riprende quella.
Due duplicati cancellati sul CDS; il blocco 2015-2017 si scarica dalla richiesta gia' pronta
(`b8d69dc3`). Stazioni Bolzano finite (uscita 0, 10:03).

**14/12 14:25**: catena dei dati di A27 avviata (`ztemp\a27_catena.ps1`, log `ztemp\log\a27_catena.log`,
PID in `a27_catena.pid`): aspetta la fine dell'accumulo, poi marca/verifica lo store a 6 ore, clona e
riempie lo store in quota (BitRound 9 bit, valore dell'uso documentato in `costruisci_store_quota.py`,
non una scelta misurata), scarica la quota dal CDS, poi ERA5 globale parte CDS. In parallelo, senza
CDS: stazioni `--punti` a store in quota pronto (`a27_stazioni.ps1`) e differenze IFS + correzione
mensile a quota scaricata (`a27_differenze.ps1`, da lanciare come modulo). Si ferma al primo passo non
riuscito; rilanciando riprende. Archivi stazioni: tutte le reti uscite con 0, ARPAV 2010-2026.

**17/12 17:00**: fatti ERA5 globale (WB2 e CDS, 35956/35956 slot, 8,79 GB), accumuli, stazioni
`--punti`, IMERG. Quota a 36/296 mesi (2002-2004), ferma la notte per 3 SSLError nel download. Le code
CDS (2-6 ore per richiesta) pesavano 22 volte: `a2fa477` unisce anni interi in una richiesta (4 per
richiesta, 35040 campi), mette in coda la successiva durante il download, riprende i download con
Range e porta avanti 2021-2026. Rilanciata con `ztemp\a27_quota_blocchi.ps1` (8 richieste, prima il
2005 gia' in coda, disco minimo 8 GB per i GRIB da ~7,4 GB); `ztemp\a27_differenze_attesa.ps1` avvia
differenze e correzione appena i mesi 2024-02..2026-08 sono verificati. Log in `ztemp\log\`.

**17/12 22:40**: la quota si era fermata alle 21:37 su 2023-03 (q700 non allineato): eccodes da' la
posizione dei messaggi come long C, a 32 bit su Windows, e oltre 2 GiB del GRIB da 4 anni valeva 0, quindi
si leggeva il primo messaggio. Nulla scritto (fermato dal controllo q700); i 62 mesi gia' verificati stanno
sotto 2 GiB e coincidono bit per bit con lo store. Corretto in `fa4b597` (posizione = somma delle lunghezze,
controllata su `GRIB`/`7777`; la decodifica verifica campo, livello e istante). Rilanciata alle 22:34 dal
GRIB gia' sul disco (PID in `a27_blocchi.pid`); la richiesta 2026-01..07 (`125df6c8`) e' in coda sul CDS.

**18/12 12:45**: quota a 104/296 mesi (verificati 2002-2005 e 2022-01..2026-08); richiesta
2006-2009 in elaborazione sul CDS dalle 12:12, poi 2010-13, 2014-17, 2018-21 (code di ~5 ore l'una: fine
stimata sabato 19/12 mattina). Differenze IFS-ERA5 e `correzione_ifs_era5_mensile.npz` fatte (uscita 0,
08:42).

**19/12 08:45**: quota finita (uscita 0 alle 08:27, 296/296 mesi verificati, ultimo blocco 2018-21 pronto in
380 min dopo ~6 ore di coda). Verifica finale `corretto: true`: u/v 850-700 e q850 con 4495/4495 chunk e 0 non
finiti; array in quota 25,3 GB, disco libero 19,6 GB. Nessuna richiesta CDS aperta. La catena dei dati di A27
e' completa: restano le decisioni dell'autore (INCA v2, regola di giudizio) e la misura della memoria.

**Ingestione dei dati di A27: completa al 19/12** (log in `ztemp\log`, tutti usciti con 0):

| Lavoro | Esito | Data |
|---|---|---|
| IFS 15 canali e campi in quota (copia Planetary Computer) | 1.056 corse 21/11/2025-11/08/2026 | 12/12 |
| Conversione IFS -> `era5_slots_ifs_oper(_quota).zarr` | 1.056 istanti, 0 errori | 12/12 |
| Analisi IFS globale, slot di validazione A27 | 220/220 slot, 813 MB | 12/12 |
| ERA5 globale (WeatherBench2 + CDS) | 35956/35956 slot, 8,79 GB | 17/12 |
| Accumuli ERA5 a 6 ore | finiti, store marcato e verificato | 14/12 |
| IMERG | slot in errore ripassati: 0 errori | 14/12 |
| Neve da satellite | fatto: mancano solo giorni senza granuli nel catalogo (uscite di MODIS 2002-2003, 2008, e i giorni recenti) | 12/12 |
| INCA v1 | 190 mesi 2011-03 -> 2026-12, con orografia | 12/12 |
| Stazioni (tutte le reti, ARPAV 2010-2026) e `--punti` | tutte le reti uscite con 0 | 14/12 |
| Quota ERA5 `era5_slots_g_6h_quota.zarr` | 296/296 mesi, verifica `corretto` | 19/12 |
| Differenze IFS-ERA5 e correzione mensile | `correzione_ifs_era5_mensile.npz` | 18/12 |

**Raccolta delle fonti che tengono pochi giorni**: attivita' pianificata `\dwf\raccolta_stazioni` ogni 6
ore (`scripts\raccolta_stazioni.ps1`): ARPAV in tempo reale (~2,5 giorni) e Meteotrentino (168 h, solo
verifica indipendente, non ingresso). Il tempo reale ARPAV non serve all'addestramento (l'archivio orario
arriva con ~8 giorni di ritardo): serve solo all'esercizio operativo.

**Mancano per A27** (`configs/h_6h_5g_grezzi_globale.yaml`), in ordine:
- [x] finiti gli accumuli: rilanciare una volta `aggiorna_accumulo_6h.py` (marca lo store a 6 ore, C1),
  `verifica_accumulo_6h.py`; poi `costruisci_store_quota.py` e `scarica_quota_era5.py` (CDS) ->
  `era5_slots_g_6h_quota.zarr`.
- [x] `costruisci_differenze_complete.py`, poi `stima_correzione_mensile.py` -> `correzione_ifs_era5_mensile.npz`.
- [x] stazioni: a archivi completi `costruisci_stazioni_ingresso.py --punti` -> `stazioni_punti_6h.zarr`.
- [x] ERA5 globale, parte CDS (dal 10/01/2023), dopo `scarica_quota_era5.py`: una richiesta CDS alla volta.
- [ ] INCA v2 (`scarica_inca.py --versione 2`, dal 01/10/2026) e, chiusa la v1 a fine 2026,
  `stima_raccordo_inca.py` -> `raccordo_inca_v2_v1.npz`: non servono al giudizio di A27 (tutto prima del
  10/2026), servono all'esercizio dal 2027; per ora non interessano (autore, 19/12). La config di A27 li
  nomina e il lettore apre la v2 all'avvio: senza lo store la corsa cade. Per addestrare vanno messi a
  `null` (`inca_store_v2`, `inca_raccordo`; nel periodo di A27 la v1 copre tutto), da approvare.
  Le due versioni a confronto il 25/12, dall'API (30 x 31 km nelle Dolomiti, 01/10-24/12, ore degli slot):
  stessa griglia e stessi orari; |v2 - v1| medio 0,73 C per t2m (0,98 a dicembre), 1,00 C per td2m, 0,83 e
  0,97 m/s per u10 e v10 (su 1,25 e 1,57 tipici). Una versione non si riconduce all'altra, in nessuno dei
  due versi: su settimane mai viste uno scarto fisso per cella e ora toglie il 6% a t2m e l'1-3% al resto,
  una regressione per cella con tutte le variabili dal 2 al 29%; su dicembre mai visto la regressione
  toglie fra 0 e 17% e lo scarto fisso peggiora il vento del 4-7%.
  Proposta a fine corsa: A27 con la v2 cosi' com'e', con la v2 raccordata e senza INCA; se la v2 pesa, una
  rifinitura che sommi agli ingressi v1 le differenze v2 - v1 vere, come si fa gia' per IFS
  (`aumento_differenze_ifs`). Per quella servono piu' giorni in comune possibile: la nostra v1 arriva al
  12/12 e GeoSphere la spegne a fine dicembre. Scaricare il resto entro il 31/12 e' da approvare.
- [x] misura della memoria sui dati veri (19/12, CPU, fold 94, 1 epoca da 16 campioni + 4 di validazione,
  `ztemp\a27_misura_memoria.ps1`, campioni ogni 5 s in `ztemp\log\a27_misura_memoria.csv`): uscita 0, perdite
  finite (train 8,50, val 7,77). Statistiche di normalizzazione 30 min (in cache), avvio 5 min, epoca 344 s
  (~17 s a campione, validazione compresa). Picco del processo 6,3 GiB residenti / 8,1 GiB privati; memoria
  impegnata 16,4 GiB con 10,4 gia' occupati prima del via: RAM disponibile scesa a 0,16 GiB e file di
  paging allargato da Windows (limite 22,5 -> 26,5 GiB). Su questo PC (15,8 GB) A27 ci sta solo con
  poco altro aperto. Un'epoca vera (1024 + 256) su CPU ~6 ore; la iGPU (7,6 s/passo sintetico) richiede
  il ripiego in `train_model.py` (decisione aperta, `2026-12-09_igpu_iris_xe.md`).
- [ ] addestramento di A27; il giudizio si decide alla fine (autore, 19/12: niente regola pre-registrata ora).
  **iGPU (19/12 sera)**, scelta dell'autore: addestrare sulla Iris Xe. Corretti l'allocatore XPU (`b94dc65`,
  segmenti espandibili: 6,1 -> 4,1 GiB riservati) e la copia dei lotti (`41aed96`, nel thread che addestra,
  senza memoria bloccata). Passo sintetico stabile (61 passi, 8 s); sui dati veri ~10 s a passo contro
  ~17 s su CPU. Ma l'addestramento sulla iGPU occupa ~10 GiB di RAM di sistema (processo ~7-9 GiB, di cui
  ~2 di kernel compilati tenuti in memoria, piu' ~3 della iGPU fuori dal processo): con 15,8 GB le tre
  corse vere sono cadute (UR_RESULT_ERROR_UNKNOWN) dopo che la RAM disponibile era scesa sotto 0,8 GB
  (al passo 10, al primo passo, a fine validazione). Il ricalcolo dei blocchi risparmia solo 0,6 GiB
  di sistema per +20% di tempo (scartato); senza la cache dei kernel in RAM la iGPU cade subito.
  Lanciatore `ztemp\a27_addestramento.ps1` (iGPU o CPU, ripresa dallo snapshot).
  **Misura di sistema (19/12, 20-21:30)**, senza toccare progetto, modello o dati (autore): Windows concede
  alla memoria condivisa della iGPU meta' della RAM (~7,9 GB) per tutti i processi; il driver ne usa ~1 GB,
  gli altri programmi ~1,3 (dwm 0,43). L'allocatore di PyTorch crede di avere 6,99 GiB e allarga la cache
  (in validazione 5,33 GiB riservati con 1,3-1,7 allocati): cadute. Rimedio: tetto all'allocatore
  (`set_per_process_memory_fraction(0.69)` = 4,82 GiB, picco allocato 4,52) da un involucro,
  `ztemp\addestra_xpu_con_tetto.py`, che avvia `train_model.py` invariato; il lanciatore lo usa sulla iGPU.
  Prova da 16 campioni: perdite identiche alla CPU (8,4956 / 7,7732), iGPU 7,22 -> 6,54 GB di picco,
  RAM disponibile media 1,46 -> 2,09 GB, epoca 227 s contro 344 su CPU. Collaudo (2 x 64, caduta simulata
  e `--resume`): epoca 0 completa (819 s, identica alla corsa senza tetto), ripresa corretta, epoca 1
  addestrata e validata, poi DEVICE_LOST alla prima copia della validazione con EMA, senza pressione di
  memoria (disponibile 2,3-3,4 GB, iGPU 5,5 GB); stesso punto della caduta delle 18:24. Nessun evento 4101
  nel registro di sistema; il registro Dxgkrnl-Admin (reset del motore) richiede l'amministratore.
  Scartati: tetto alla cache dei kernel SYCL (64 MB: passo 110 s e caduta; 256 MB: -0,45 GiB, +25% tempo),
  pool USM di Level Zero spento (nessun effetto). Leva di sistema non applicata: la compressione della
  memoria trattiene ~2,4 GB di pagine fredde del processo (`Disable-MMAgent -MemoryCompression`, admin).
  Il registro Dxgkrnl-Admin e' vuoto (nessun reset della GPU da Windows) e 30 cicli sintetici
  addestramento/validazione/EMA non cadono: la caduta residua resta attribuita al driver, frequenza ignota.
  Decisioni dell'autore 19/12 sera: compressione della memoria lasciata attiva; A27 avviato sulla iGPU alle
  21:59 (`ztemp\a27_addestramento.ps1`, fino a 1000 tentativi con ripresa; avanzamento in una finestra con
  `ztemp\a27_progresso.ps1`, barra generale e barra dell'epoca). Nella prima epoca `train_fold` non scrive
  snapshot parziali (servono `latest`): una caduta prima della fine dell'epoca 0 (~3,5 h) la fa ripartire.

**Esercizio P**: il P del 06/12 e' chiuso senza emissioni verificate (D48, 11/12). Il prossimo P parte con
A27, dopo il suo giudizio.
- [ ] al via di A27: adattare `giornata_p.ps1` (`.venv`, log nel progetto), store recenti di IFS, nuvole,
  neve e stazioni, congelamento nuovo con `congela_p.py --scrivi`, attivita' `\dwf\giornata_p`.

**Git**: `main` e `strumenti-igpu-e-piano-dati-a27`; sul ramo, i commit da `1dfe71a` in poi sono solo
locali (pubblicazione da approvare). Superato il 21/12: ramo riscritto e pubblicato.

## Stato a inizio dicembre 2026 (rami `giudizio-d46` e `terza-griglia`)

- **Worktree di lavoro dentro il progetto** (regola dell'autore, dicembre): `tmp/worktree/<ramo>`, ignorati
  da git. Niente giunzioni a `datasets`, `models` o agli ambienti (il progetto e' su OneDrive): Python di
  `.venv-local` dell'albero principale con `PYTHONPATH=<worktree>\src;<worktree>`, TEMP e `--basetemp`
  dentro il worktree, solo prove sintetiche. Su OneDrive zarr a volte fallisce con WinError 5 nei file
  temporanei: si rilancia. `<cartella utente>\dwf_sviluppo` resta finche' D46 e lo scarico globale ne
  leggono il codice.
- **Quadro** (`c3f9be8` su `sposta-su-onedrive`): legge il `registro\` di tutti i worktree (D46 visibile);
  una corsa ferma attorno alla giornata di P e' in pausa; D45 non fa piu' scattare il PROBLEMA.
- **Strumenti per il giudizio di D46** (ramo `giudizio-d46`, `6d7e4eb` e `7c76aaf`): previsione operativa,
  `valuta_per_quota.py` (regola 1) e `verifica_neve_campi.py` danno a D46 IFS grezzo, correzione mensile e
  provenienza 1 (`ingressi_ifs_del_modello`); i modelli senza `correzione_ifs_canali` ricevono gli stessi
  ingressi di prima (test). `valuta_innesto.py --rivale-1km` confronta due teste a 1 km (regola 2).
  Comandi: `valuta_per_quota.py --config configs/h_6h_5g_finale.yaml --config configs/h_6h_5g_grezzi.yaml`
  con `--ingressi-ifs` (giudizio) e senza (controllo ERA5); `valuta_innesto.py --config
  configs/h_6h_5g_grezzi.yaml --rivale-1km configs/h_6h_5g_innesto.yaml --ingressi-ifs`.
  - [x] lettura della regola (2) decisa dall'autore (D47, `18516e6`): 1% sul limite superiore
    dell'intervallo, limite incluso; giudicati i giorni 1-3; intervallo non stimabile = si usa la stima.
  - [ ] prova sui dati veri con `--max-windows 2`, memoria impegnata sotto l'80%, fuori dalle finestre di P.
  - Tocca file congelati: entra in P solo col ricongelamento, se D46 vince (aggiornare anche `MODELLI`
    in `congela_p.py`).
- **Terza griglia, A27** (ramo `terza-griglia`, `502bd60` e `7aa690b`): `window_gist/griglia_globale.py` e
  `data/era5_globale.py`; opzioni `features.include_era5_globale`, `model.globale_patch` (4) e
  `model.globale_compressione` (1), spente di default (impronte delle 66 config invariate); config
  `configs/h_6h_5g_grezzi_globale.yaml` = ricetta di D46 + griglia globale. Con slot globali non scritti
  la corsa non parte. 13,88 M parametri (+1,39 M), +15,5% di token, passo stimato +20%.
  - Scelte dell'autore (dicembre): in validazione con ingressi IFS anche la griglia globale riceve
    analisi IFS; chiavi globali non raggruppate; chiavi INCA non raggruppate gia' in questa prova
    (due cambiamenti insieme rispetto a D46); la raccolta in esercizio entra in P al ricongelamento.
  - Fatto (dicembre): analisi IFS globali in validazione e valutazione da `datasets/ifs_globale_2p0.zarr`
    (`419ba95`, `5eed734`; il controllo ERA5 usa l'ERA5 globale), scritto da
    `scripts/costruisci_ifs_globale.py` (`44190f2`): 220/220 slot di validazione, 10 campi dagli
    archivi locali e 6 da AWS (813 MB in 85 min, 173 risposte 503 recuperate), grezzi in
    `datasets/operational_archive_globale`. Chiavi INCA non raggruppate con
    `model.innesto_raggruppamento_chiavi` (3.695 chiavi). Attenzione globale a pezzi con checkpoint
    (`model.globale_interrogazioni_per_pezzo` = 1024 nella prova, `5976bc8`): picco stimato dei
    blocchi 2,5-2,6 GiB contro 2,93 di D46, quindi la prova ci sta a D46 fermo; passo circa +64%.
  - [ ] regola di giudizio della prova, pre-registrata dall'autore prima di partire.
  - [ ] a scarico finito (~10/12): slot non scritti nelle finestre del fold 94, tempo e memoria delle
    statistiche globali; confronto IFS - ERA5 globale (z500, t850, u250) quando il CDS copre
    febbraio-marzo 2026 (script in `tmp/worktree/terza-griglia/tmp/scratch/verifica_ifs_globale.py`;
    dentro il riquadro di H z500 +1,4 gpm di media e 2,9 di RMS, t850 0,56 K, u850 0,90 m/s); a XPU
    libera, un passo a piena taglia contro i 2,2 s di D46, con la memoria (kernel SDPA fuso o no).
  - [ ] in esercizio: la raccolta dei 6 campi globali e' pronta per il ricongelamento (`639fb96`:
    `operational.py`, `archivio_operativo.py`, `supervisore.ps1`, file congelati di P); finche' non
    parte, il periodo di P si recupera da AWS con `costruisci_ifs_globale.py`; `giornata_p.ps1`
    dovrebbe costruire lo slot globale prima della previsione, solo se la griglia globale entra in P.
    Da decidere una correzione IFS -> ERA5 dei campi globali. `valuta_corse_ifs.py` non la supporta.
- `giudizio-d46` e' unito in `terza-griglia` (`4609929`, col via dell'autore); nessuno dei due rami e'
  unito al ramo di P. `supervisore.ps1` qui e' la versione del 07/12, senza `44bdd95` e `c3f9be8` del
  ramo principale: all'unione va riconciliato.

## Stato al 07/12/2026, sera (ramo `ingressi-grezzi`)

- **D45 fermato** alle 17:58 UTC dopo l'epoca 3 (validazione 3,6468), per decisione dell'autore;
  non si giudica. L'attivita' `\dwf\addestra_inca_integrata` e' disattivata.
- **D46 (todo A26)**: la ricetta di D45 con gli ingressi di stato grezzi e, accanto, la correzione
  IFS -> ERA5 per cella, ora UTC e mese e il canale di provenienza; meta' delle finestre di
  addestramento riceve differenze IFS - ERA5 vere su tutte le 18 variabili; la validazione usa le
  analisi IFS vere grezze (DECISIONS D46, pre-registrata). Si sviluppa nel ramo `ingressi-grezzi`,
  in un worktree separato con giunzioni a `datasets`, `models` e ai due ambienti Python: le impronte
  di P coprono tutto `src/dwf`, quindi l'albero principale resta sul codice congelato.
- **Dati di D46**: `scripts/costruisci_differenze_complete.py` (differenze ogni 6 ore dal
  29/02/2024 al 31/07/2026 senza la validazione; prima del 21/11/2025 dalla copia Planetary
  Computer, ~10 MiB a corsa, il GRIB si cancella dopo la decodifica), poi
  `scripts/stima_correzione_mensile.py`. Log in `%TEMP%\dwf_bench\grezzi\`.
- **Lancio di D46**: `%TEMP%\dwf_bench\grezzi\avvia_grezzi.ps1` ogni 15 minuti (aspetta la
  correzione mensile, rispetta P e la memoria) e `ferma_grezzi.ps1` alle 09:15 e 13:15 UTC: la
  giornata di P ferma solo D45, e con la corsa accesa la memoria impegnata supera l'85%.
- [ ] prima del giudizio (al piu' tardi 16/12): previsione operativa e script di valutazione con gli
  ingressi grezzi, la correzione e la provenienza; `scripts/valuta_innesto.py` esteso a due teste a
  1 km (gia' richiesto da D45).
- **ERA5 globale a 2 gradi (todo A27, decisione dell'autore, dicembre)**: contesto delle correnti oltre
  il bordo a 40 W, circa 10 GB. 16 campi a 6 ore sugli slot dello store regionale: vento e
  geopotenziale a 250, 500 e 850 hPa, temperatura a 500 e 850 hPa, msl, t2m, tcwv, vento a 10 m;
  dentro il riquadro di H valgono 0 quelli che lo store regionale ha gia'.
  `scripts/scarica_era5_globale.py`: WeatherBench2 (ERA5 a 1,5 gradi conservativo) fino al
  10/01/2023, poi il CDS a 1 grado, una richiesta per anno e tipo di livello; medie conservative a
  2 gradi. Misure prima di partire: 1,05-1,20 byte per valore sui dati globali veri, rete
  2,4-8,6 MiB/s. Log `%TEMP%\dwf_bench\era5_globale\scarica.log`; si ferma con
  `datasets/era5_globale_2p0.zarr.ferma` e riparte rilanciando. Per usarlo serve una terza griglia
  di token (prova dopo il giudizio di D46) e, in esercizio, i campi a 250 e 500 hPa delle analisi IFS.

## Stato al 06/12/2026

- **Revisione avversaria**: correzioni dei rilievi delle verifiche dei giri 1-5 committate (da
  `afc629c` a `aed99a1`); presentazione, note e punto della situazione rifatti alle 09:50 UTC e
  committati (`8057b87`). La verifica del giro 6 e' fatta (rapporti in
  `%TEMP%\dwf_bench\avversaria\round_6\`; registro `%TEMP%\dwf_bench\avversaria\registro.md`): il
  quadro del supervisore e' corretto in `f0961a3` (fuori dal manifesto del congelamento); nucleo-02 e
  dati-07 aspettano la fine di P (r6-pops-02, passo 3 qui sotto).
- **Fatti il 06/12**: prova a secco della valutazione di D41 sulla validazione alle 16:13-16:19 UTC,
  codice 0 (67 stazioni ARPAV, pixel INCA 172x203, 2 blocchi; log
  `%TEMP%\dwf_bench\valuta_corse_ifs_val_20.log`), rifatta con l'orografia di IFS alle 18:48-18:55
  UTC, codice 0 (`%TEMP%\dwf_bench\valuta_corse_ifs_val_20_orografia.log`,
  `datasets/valutazioni_corse_ifs/esito_val.json`): cambiano solo i numeri di IFS (decisione 6).
  Suite completa alle 16:47-17:23 UTC (124 file) e di nuovo, prima del ricongelamento, alle
  18:50-19:23 UTC: 125 file, tutti verdi tranne `tests/test_congela_p.py`, che aspettava il
  ricongelamento, e un WinError 5 passeggero in TEMP di `tests/test_neve_operativa.py` (da solo 7
  passed).
- **P ricongelato** alle 19:35 UTC (`e09bf94` "Unfreeze", `38fd619` "Refreeze": 128 impronte,
  `congela_p.py` dice "128 invariate"): P conta dall'emissione delle 00 UTC del 07/12/2026 al
  30/04/2027; le previsioni fino al 06/12 sono prove a secco. Ogni modifica successiva a un file
  elencato in `configs/congelamento_p.json` vuole un nuovo ricongelamento (procedura in
  `docs/OPERATIVITA.md`, sezione 5), che sposta l'inizio di P alla prima emissione delle 00 UTC dopo
  di esso (`controlla_archivi.inizio_di_p`).
- **Test unico di D41 fatto** alle 19:37-19:58 UTC su `38fd619`
  (`datasets/valutazioni_corse_ifs/esito_test.json`; rapporto
  `research/2026-12-06_corse_ifs_esito.md`; DECISIONS D41): **NON VINCE**. Sui giorni 1-5 il MAE di
  t2m di D41 batte la versione con INCA su entrambe le verita' (-9,0% [-13,2; -4,7] alle 67 stazioni
  ARPAV, -10,8% [-14,3; -7,1] ai pixel INCA), ma non IFS al punto (1,866 contro 1,800 C alle
  stazioni, +3,7% [-7,8; +16,5]; 1,672 contro 1,843 C ai pixel, -9,3% [-23,2; +7,1]): meglio di IFS
  nei giorni 1-2, peggio nei giorni 4-5. Guardie rispettate (punto di rugiada -4,4%, vento -3,3%
  contro la versione con INCA). D41 resta un modello di ricerca, fuori da P; P non cambia.
- **D41 finita** il 06/12 alle 13:51 UTC con codice 0: arresto anticipato dopo l'epoca 39 (30 epoche
  senza miglioramento), migliore l'epoca 9 (perdita a 1 km di validazione 0,032603, pesi medi). Alle
  14:35 il lanciatore ha scritto "rifinitura conclusa"; l'attivita' `\dwf\rifinitura_corse_ifs` e'
  disattivata dalle 14:53 UTC.
- **Decisioni dell'autore del 06/12**, prima del test unico (1 e 2 in DECISIONS D41, D43 e D44 e
  nell'annotazione del 06/12 nel contratto, `research/2026-10-06_contratto_prodotto.md`; 3-5 in D43):
  1. blocchi degli intervalli: il test unico di D41 resta a blocchi di 10 giorni di T0 (8 blocchi sulle
     80 finestre, sotto la soglia decisiva di 10: limite dichiarato), dopo aver valutato quelli di 5
     giorni (16 blocchi, ma copertura simulata dell'intervallo al 95% ~86,5%/69,5% contro ~92,5%/83% a
     10 giorni); la verifica di P usa blocchi di 10 giorni di emissione (D44);
  2. verita' alle stazioni che pubblicano medie orarie (ARPAV, MeteoSvizzera): nel test di D41 e nella
     verifica di P si usa il valore all'istante, stimato dalla media delle due ore attorno allo slot; la
     media dell'ora precedente, usata finora, si scostava dall'istante di -0,9 K alle 06 UTC e di
     +0,8 K alle 18 UTC in media (195 stazioni ARPAV, periodo del test). Gli ingressi del modello non
     cambiano; i numeri passati restano con la verita' di allora;
  3. secondo avvio giornaliero della giornata di P alle 13:30 UTC, oltre a quello delle 09:30, e
     giornata in errore se l'emissione di oggi non e' calcolata;
  4. l'archivio degli step IFS resta com'e' (si continua a scaricare tutto);
  5. disco: per ora nessuna azione. C: aveva ~1,9 GiB liberi nel pomeriggio (file di paging di Windows
     a 60 GB, altre cache +1,3 GB oggi); sotto 3 GB gli scarichi di IMERG e dei
     campi in quota che servono a P si rifiutano (la neve guarda il disco solo ogni 25 giorni elaborati:
     l'aggiornamento giornaliero passa) e le emissioni senza ingressi completi non si calcolano: domani
     P puo' restare senza previsione.
- **Decisioni dell'autore del 06/12 sera**, dopo la verifica del giro 5 e prima del test unico:
  6. nel test unico di D41 il rivale "IFS al punto" porta la t2m di IFS alla quota del punto
     dall'orografia di IFS invece che dalla z di ERA5 (sui nodi del riquadro le due differiscono in
     media di 115 m in valore assoluto); nella prova a secco sulla validazione rifatta con l'orografia
     di IFS, alle 18:48-18:55 UTC, il MAE di IFS scende del 2,3% alle stazioni e del 4,6% ai pixel, da
     2,926 a 2,859 e da 3,042 a 2,903 C;
  7. P si ricongela la sera del 06/12 e conta dalla prima emissione delle 00 UTC dopo il ricongelamento
     (07/12), sapendo che con meno di 3 GB liberi su C: le prime emissioni possono restare senza
     previsione (lo scarico IMERG del supervisore non parte; la giornata ritenta un'emissione mancata
     fino a 14 giorni). Ricongelamento fatto alle 19:35 UTC (`38fd619`);
  8. disco: di nuovo nessuna azione (alle 17:37 UTC C: aveva 1,40 GiB liberi e calava di ~0,2 GiB
     l'ora).
- **Disco**: alle 20:17 UTC C: aveva 0,72 GiB liberi; verso le 20:20 l'autore ha reso solo online una
  cartella fuori dal progetto; alle 20:31-20:48 UTC i liberi erano 0,21-0,39 GiB. Sotto 3 GB
  gli scarichi di IMERG e dei campi in quota restano rifiutati e le emissioni di P possono restare
  senza previsione (decisioni 5, 7 e 8).
- **Prossimi passi, in quest'ordine** (quelli fino al test unico di D41 sono fatti, qui sopra):
  1. il nuovo render della presentazione, con l'esito di D41 sulla diapositiva 13;
  2. solo con piu' di 3 GB liberi su C:, la ricostruzione delle ore MeteoSvizzera prima del 2018
     (fuori dalla giornata di P, anche dal secondo avvio delle 13:30) e le 15 corse IFS del
     26/01-09/02/2025 (`esito_test.json` ora esiste): comandi e controlli nei passi 2 e 3 dello stato
     del 05/12 qui sotto. Lo scarico vuole almeno 3 GB liberi (`--min-free-gb 3`) e sotto si ferma
     prima della prima corsa ("fermo: ... GB liberi"); le 15 corse pesano ~0,6 MB;
  3. dopo P (r6-pops-02), perche' toccano file congelati: nucleo-02 (snapshot a meta' epoca,
     `src/dwf/train.py`) e dati-07 (quantizzazione della pioggia IFS dal 21/10,
     `src/dwf/data/corse_ifs.py` e `scripts/verifica_p.py`). Correggerli prima vorrebbe un nuovo
     ricongelamento, che sposta l'inizio di P.

## Stato al 05/12/2026

- **D43** (05/12, autore): codice e modelli di P si congelano entro il 20/12/2026; fino ad allora si
  cambiano solo con test e ricongelamento registrato (`congela_p.py --scrivi`). La verifica conta
  dalla prima emissione dopo il congelamento (al piu' tardi il 21/12) al 30/04/2027; le previsioni dal
  01/12 a quel giorno sono prove a secco.
- **Correzioni del 05/12**: le 21 della revisione del 03/12 (R01-R21) applicate e committate (D43);
  anche le correzioni del giro 1 della revisione avversaria della sera (registro
  `%TEMP%\dwf_bench\avversaria\registro.md`) sono committate (da `afc629c` a `7bd7349`) e il giro 2 e' in
  corso, ma nulla e' ancora ricongelato: `tests/test_congela_p.py` fallisce fino al ricongelamento, da
  fare a mano a fine giri. Dal 05/12 (autore) gli intervalli delle
  differenze relative appaiate sono jackknife-t a blocchi
  (`dwf.valutazione_quota.intervallo_variazione_relativa`); il percentile di prima resta solo per
  rifare i numeri passati. Presentazione: testi corretti, render da rifare
  (`docs/presentazione/README.md`, aggiornamento del 05/12).
- **Dopo la fine di D41, in quest'ordine** (revisione avversaria, giro 2; ordine completo aggiornato
  nello stato del 06/12):
  1. il test unico, fatto il 06/12 alle 19:37-19:58 UTC (esito nello stato del 06/12 qui sopra);
  2. le ore MeteoSvizzera prima del 2018 in `datasets/stazioni_punti_6h.zarr`: dal `58bc263`
     `src/dwf/osservazioni.py` le riporta dall'intervallo SYNOP (h-20', h+40'] a (h-1 h, h], come
     quelle dal 2018 (2/3 dell'ora prima e 1/3 dell'ora), ma lo store ha ancora i valori di prima. Si
     ricostruiscono con `scripts/ricostruisci_meteoswiss_storici.py`, fuori dalla giornata di P
     (09:00-10:30 UTC) e mai mentre parte un addestramento o una valutazione che legge lo store;
     ~4 minuti e ~1,5 GB di memoria (prova a secco del 06/12: 216 s, picco 1,5 GB). Prima la prova a
     secco, che non scrive nulla: `.\.venv-local\Scripts\python.exe -u scripts\ricostruisci_meteoswiss_storici.py`; deve stampare
     `controllo 2018-2025: 0 valori diversi dallo store` e
     `elenco delle stazioni riscritto identico: True` (altrimenti `--scrivi` si rifiuta). Poi
     `.\.venv-local\Scripts\python.exe -u scripts\ricostruisci_meteoswiss_storici.py --scrivi`, che deve finire con
     `stazioni identiche True, valori riletti True`. Contro le ore esatte ricavate dai
     dati a 10 minuti (33 stazioni-mese di 7 stazioni) l'errore agli slot scende da 0,528 a 0,115 K di
     MAE per t2m e da 0,181 a 0,060 mm per la pioggia a 6 h
     (`%TEMP%\dwf_bench\avversaria\round_2\dati\rapporto.md`); la ricostruzione esatta dai file a 10
     minuti resta una scelta dell'autore;
  3. solo dopo che esiste `esito_test.json`, le 15 corse IFS del 26/01-09/02/2025, che la copia del
     Planetary Computer non ha, dal mirror AWS, dalla radice del repository e con `PYTHONPATH` (lo
     script importa `scripts.*`; senza si ferma con `ModuleNotFoundError: No module named 'scripts'`):
     `$env:PYTHONPATH = "$PWD\src;$PWD"; .\.venv-local\Scripts\python.exe -u scripts\scarica_storico_ifs.py --fonte aws --da 2025-01-26 --a 2025-02-09 --min-free-gb 3`.
     Scaricate prima, cambiano le finestre di addestramento di D41 (da 676 a 691, impronta diversa da
     quella di `best` e `latest`): il test unico si rifiuta con un motivo fuorviante ("best non viene
     da tutte le finestre del piano (--max-finestre?)") e la ripresa della rifinitura con "Le finestre
     non sono quelle della corsa da riprendere". Dopo lo scarico anche una nuova esecuzione di
     `scripts/correzione_locale.py` cambierebbe i numeri di D40 registrati (archivio del 03/12):
     annotarlo in DECISIONS (D40, D41) quando si scarica.

## Stato al 03/12/2026

- **P**: emissione del 03/12 calcolata alle 09:45-09:49, non in ritardo; finale e sicurezza senza
  avvisi; la versione con INCA con INCA in 19 slot su 21 (aggiornamento INCA fermo alle 06:30 per la
  soglia di 8 GB). Soglie del supervisore (IMERG, quota) e del comando INCA scese a 3 GB (autore).
  Se il PC dorme, i raccoglitori riprendono l'attesa oraria solo dopo il risveglio: controllare
  `raccogli_operativo.out.log` e, se serve, fermarli (il supervisore li riavvia) e rilanciare la
  giornata con `Start-ScheduledTask \dwf\giornata_p`.
- **D40**: la correzione locale batte IFS con la regola fissata prima (DECISIONS D40, esito e
  limiti). Da decidere: farla girare ogni giorno accanto a P.
- **D41** (nuovo modello: WindowGist con INCA e previsioni IFS, 1 km, pioggia e neve separate): piano v1
  e regola del test fissati prima (DECISIONS D41, `c7c9e71`); codice da soli file nuovi (`4a46930`,
  119 impronte di P invariate). Rifinitura sulla XPU con 0 worker (scelta dell'autore, memoria al
  limite) lanciata dall'attivita' `\dwf\rifinitura_corse_ifs` (ogni ora dalle 10:35 UTC: parte o
  riprende se non gira, fuori dalle 08:55-10:30; registri `%TEMP%\dwf_bench\corse_ifs\avvio.log` e
  `rifinisci.log`). La soglia "impegno <= 88%" (alzata dall'autore il 04/12) e' stata sostituita:
  all'ultimo avvio il lanciatore chiedeva impegno libero (limite meno impegnato) almeno pari alla
  memoria di D41 (ultima riga "processo ... GB" di `rifinisci.log`, minimo 13,5 GiB) piu' il 3% del
  limite. Disattivarla a corsa finita: fatto, disattivata il 06/12 alle 14:53 UTC, dopo la riga
  "rifinitura conclusa" delle 14:35. Da
  scrivere mentre addestra (fatto, `fecd623`): `scripts/valuta_corse_ifs.py` per il test unico (mai prima della
  scelta dell'epoca). Pioggia e neve: v2. Primo passo: test di una settimana del radar
  della Protezione Civile contro i pluviometri ARPAV, con regola fissata prima. Fatto il 03/12
  (`scripts/prova_radar_dpc.py`): bocciato solo per lo scarto, la SRI e' 1,42 volte i pluviometri con
  r 0,88 (INCA 0,55, r 0,74). Prossimo: seconda settimana, poi correzione dello scarto.
- **D42**: archivio della corsa delle 00 UTC di C-LAEF a 1 km dal 04/12 (`\dwf\claef` ogni ora
  dalle 05:15 UTC, `datasets/claef_pdi/`, ~3 MB al giorno; registro
  `%TEMP%\dwf_bench\claef\scarica_claef.log`). ICON-CH1 (1 km, +33 h) non ancora archiviato.
- **Termini** (autore, 03/12): solo WindowGist, risultato degli esperimenti A-H, mai "modello H";
  INCA fa parte del progetto (fonte dati con uscite a 1 km): mai "nuova", mai "innesto". Gli identificatori nel codice
  restano (congelati in P).
- Revisione completa di un'altra sessione in `agent/research/2026-12-03_revisione_completa.md`
  (non tracciata): 16 rilievi, da valutare con l'autore.

## Stato al 02/12/2026

- **P gira** (`\dwf\giornata_p` ogni giorno alle 09:30 UTC e, dal 07/12, di nuovo alle 13:30 per
  cio' che manca; previsioni in ritardo segnate
  `in_ritardo`). Fino al congelamento (entro il 20/12, D43) codice e modelli di P cambiano solo con
  test e ricongelamento registrato; poi, fino al 30/04, non toccare `src/dwf` ne' gli script di P (119 impronte, `2af614b`,
  rifatte il 02/12 per la corsa quotidiana dell'innesto, con uscite di finale e sicurezza
  identiche, per le correzioni GeoSphere e della pioggia delle stazioni qui sotto e per la soglia
  di disco della giornata, scesa a 3 GB).
  Manca la prima emissione (01/12 00 UTC): cinque slot IMERG Late (24/11 12, 25/11 18, 26/11 00,
  26/11 18, 27/11 00) non sono nel catalogo NASA, e dal 27/11 al 01/12 le giornate si erano anche
  fermate per la memoria impegnata oltre l'85% (addestramento dell'innesto). Il 02/12: indice IFS
  del 30/11 18, salvato quando ECMWF lo pubblicava con `sd` al posto di `sf` (poi corretto),
  spostato e riscaricato; step IFS di verifica e campi in quota recuperati; emissione del 02/12
  calcolata in ritardo. Fra qualche giorno rilanciare `scripts\scarica_imerg.py --config
  configs\h_6h_base.yaml --from 2002-01-01 --to <oggi> --min-free-gb 8`: se NASA pubblica gli
  slot, `giornata_p.ps1 -Da 2026-12-01`.
- **GeoSphere negli ingressi di P**: dal 26/11 l'API `klima-v2-1h` da' a 7 stazioni (126, 139, 146,
  15, 175, 20, 61) piu' valori che istanti, e l'errore di lunghezza toglieva tutta la rete (271 delle
  1470 stazioni) dagli ingressi: le emissioni del 02/12 sono girate senza. Corretto il 02/12
  (`e56df00`, scartate solo quelle 7) e store recente riempito con `--giorni 7` (259-261 stazioni
  GeoSphere per slot dal 26/11). Le previsioni gia' salvate non si ricalcolano.
- **Pioggia delle stazioni in P** (copertura per rete e ora contro la validazione, 02/12): la
  temperatura arrivava come in validazione (79%), la pioggia no. Bolzano: assente dal 15/11 (0%
  contro 62%), perche' l'API in tempo reale da' le righe dalla piu' recente e `serie_bolzano` ne
  ricavava un passo negativo. DWD: la pioggia dello slot dell'emissione mancava sempre il giorno
  della previsione (orari `recent` fino alle 23, 10 minuti `now` dalle 00). Le previsioni calcolate
  in giornata avevano la pioggia di ~580 stazioni su 1470 nell'ultimo slot, contro ~93% in
  validazione. Corretto il 02/12 (`90c8138`) e store recente riempito: ora 1357 su 1470 e Bolzano a
  48 stazioni per slot; l'aggiornamento delle stazioni dura ~7 min invece di ~5. Effetto sulla
  previsione del 02/12 00 (giornata asciutta): t2m nel cerchio delle Dolomiti 0,02-0,04 °C in
  media; spegnendo tutte le stazioni 0,13-0,27 °C (massimo 0,54), probabilita' di pioggia entro
  0,005. Rapporto A23, ultima sezione.
- **Prima verifica alle stazioni contro IFS** (prova a secco, 02/12: `verifica_p_stazioni.py --da
  2026-11-24 --a 2026-11-26`, log `%TEMP%\dwf_bench\verifica_stazioni_secco.log`): 3 emissioni in un
  periodo freddo, 382 stazioni, intervalli non calcolabili con 3 giorni, solo indicativa. t2m: H
  contro IFS +4,8% sui 5 giorni (g1 +3,1%, g2 -10,0%, g3 -5,2%, g4 +10,8%, g5 +21,0%); meglio sopra
  1200 m (-5% e -16%), molto peggio sotto 700 m (+35,6%, H calda di +1,5 C che cresce coi giorni).
  Pioggia: Brier dell'occorrenza a 6 h 0,199 contro 0,112 di IFS (0,193 e 0,110 prima della
  correzione della soglia osservata del 02/12 sera, D40), MAE a 24 h 3,9 contro 1,9 mm.
  Neve ai campi Meteotrentino: SEDI 0,38 contro 0,74, H prevede troppi eventi (bias 1,48). Le
  emissioni di prova avevano ancora la pioggia di Bolzano e DWD mancante e buchi IMERG. Il giudizio
  vero resta il primo rapporto di P (gennaio).
- **Correzione locale sopra IFS (D40, fuori da P)**: `scripts/scarica_storico_ifs.py` scarica le
  corse IFS delle 00 UTC dal 29/02/2024 sul riquadro delle Dolomiti in `datasets/ifs_corse_dolomiti`
  (~37 KB a corsa, ~37 MB in tutto) dalla copia del Planetary Computer, perche' il mirror AWS
  risponde 503 a ogni GET; tcc e sf ci sono solo dal 21/11/2025. Il primo giro si e' fermato alle
  21:10 UTC del 02/12 (236 corse, fino al 10/04/2026) col disco sotto la soglia di 8 GB, dopo gli
  scaricamenti delle stazioni del supervisore; la catena `%TEMP%\dwf_bench\catena_d40.ps1` lo
  riprende con `--min-free-gb 3` (lo storico occupa pochi MB), lo ripete per i giorni rinviati e,
  solo a storico completo, lancia `scripts/correzione_locale.py`: scelta delle varianti sui mesi
  di sviluppo gennaio-agosto 2025, poi la prova pre-registrata 01/09/2025-30/11/2026 (log
  `%TEMP%\dwf_bench\correzione_locale_d40.log`, esito in `catena_d40.log`). Le prove meccaniche
  sul novembre 2026 (20 giorni di stima) non sono la prova.
- **Disco**: 7,4 GB liberi su C: il 02/12 alle 21:20 UTC (erano ~10 alle 18:30: gli
  aggiornamenti degli archivi delle stazioni del supervisore, DWD, MeteoSvizzera e ARPAV, hanno
  scritto ~3,8 GB), 5,6 GB alle 21:34 (altri programmi); decisione dell'autore: la soglia della
  giornata (quota, neve) scende da 8 a 3 GB (`giornata_p.ps1`, ricongelato), quelle del supervisore
  restano a 8 GB; il file
  di paging (gestito dal sistema) e' cresciuto a 60,8 GB
  e si riduce solo al riavvio, da fare fuori dalle 09:30-09:40 UTC. Gli aggiornamenti incrementali
  e lo scaricamento INCA usano la soglia di 8 GB.
- **INCA** (`\dwf\inca_storico` ogni giorno alle 06:30 UTC, v1 poi v2, log
  `%TEMP%\dwf_bench\inca\scarica_inca*.log`): lo scaricamento della v2 era fermo dal 27/11 perche'
  l'orografia del 26/11 aveva cancellato gli attributi degli store (`67e5d62`, store riparati e v2
  recuperata il 02/12); la ripresa della v2 del 02/12 li ha cancellati di nuovo allungando l'asse
  al mese nuovo (stesso difetto in `prepara_store`), corretto e store v2 riparato lo stesso giorno,
  con lo scaricamento v2 rieseguito senza errori; la v1 di dicembre era ferma per la soglia di 15
  GB, ora 8 nel cmd
  (`%TEMP%\dwf_bench\inca\avvia_inca_storico.cmd`). GeoSphere smette di aggiornare la v1 nel corso
  di dicembre: allora ristimare il raccordo con `scripts/stima_raccordo_inca.py` sull'intera
  sovrapposizione e togliere la v1 dal cmd.
- **Innesto INCA (A24)**: corsa fermata il 02/12 all'epoca 75 (migliore 52). La griglia grossa perde
  con la regola del 02/11 (neve sul dominio +1,07%, pioggia nelle Dolomiti +1,92%, teste di neve
  nelle Dolomiti al giorno 1 +7,5% e +11,0%); le uscite a 1 km battono il prodotto al punto alle
  stazioni ARPAV nei giorni 1-3 (-14,8%, -10,8%, -8,0%; significativo nei giorni 1-2 con l'intervallo
  del 05/12, D44) con gli ingressi IFS dell'esercizio (con
  ingressi ERA5 si equivalgono: il guadagno e' l'ancora INCA), non attorno a PDI dove INCA e' troppo
  calda di 1,07 °C. Rapporto `agent/research/2026-12-02_innesto_inca_esito.md`, D38; valutazione a
  1 km con `scripts/valuta_innesto.py`. Dal 02/12 gira ogni giorno accanto alla finale, fuori da P
  (D39): la giornata lo calcola dopo finale e sicurezza (`-ConfigAggiuntiva`), con
  `<emissione>_h_6h_5g_innesto_1km.npz` (~4,8 MB al giorno, ~0,7 GB fino al 30/04: disco stretto)
  e le colonne `*_1km` nella tabella; P resta sulla finale.
- **Presentazione**: slide 8 con la curva della finale e la GIF delle epoche (`20bfe91`); attivita'
  `\dwf\istantanee_presentazione` cancellata.

Da fare, in ordine:

1. Ristima del raccordo v2 -> v1 quando la v1 si ferma (vedi sopra).
2. Innesto: l'autore l'ha affiancato alla finale (D39). Restano da decidere l'innesto a senso unico
   sopra la finale congelata (griglia grossa identica a P, solo le uscite a 1 km in piu'), dopo P o
   in una copia di lavoro separata, e prima la correzione del bias caldo di INCA nelle valli del
   Cadore. L'ablazione del 26/11 diventa secondaria (rapporto, ultima sezione).
3. Verifica prospettica delle uscite a 1 km dell'innesto quotidiano alle stazioni ARPAV del
   riquadro INCA, contro il prodotto al punto della finale: `verifica_p_stazioni.py` legge solo i
   `_dolomiti.npz`, quindi serve un percorso nuovo per i `_1km.npz` (fuori da P, codice nuovo in
   `scripts/` senza toccare quello congelato).

## Per un nuovo agente: leggere prima

**I tre obiettivi dell'autore** (discussi l'08/10, valgono per ogni scelta):

1. **Neve**: prevedere bene la neve in montagna (Dolomiti), in acqua equivalente fresca su
   24/72 ore con soglie 1/10/20 mm, per fascia di quota.
2. **Meteo affidabile in un punto scelto**: il punto si fissa per coordinate prima
   dell'addestramento, cosi' la loss pesa di piu' quella zona (`training.spatial_weighting`);
   la previsione al punto deve essere corretta per la quota reale e verificata su stazioni.
3. **Tempo reale e concorrenza**: emettere previsioni utili da dati pubblicati da non piu'
   di 24 ore, confrontabili con i servizi meteo pubblici (riferimento: IFS di ECMWF).

**Perche' il piano e' fatto cosi'** (quattro limiti strutturali e la soluzione scelta):

| Limite | Soluzione decisa |
|---|---|
| ERA5 esce con ~5 giorni di ritardo: non puo' essere l'ingresso in tempo reale | ingressi da analisi IFS (ECMWF Open Data), corrette verso il clima di ERA5 o con breve fine-tuning; storico IFS completo solo dal 21/11/2025 |
| Le analisi non contengono precipitazione e l'autore vuole solo osservazioni in ingresso | misurato: senza `tp`/`sf` la neve sulle Dolomiti peggiora del 3,1% (passo 4.1); scelta la fonte osservata NASA IMERG Late (passo 1.12), archivio dal 1998 e ~15 h di ritardo |
| La griglia a 0,25 gradi non vede la quota reale (cella di PDI ~1460-1480 m contro 951 m) | correzione di quota al punto con DEM Copernicus, poi stazioni (gradiente stagionale, bulbo umido, EMOS), poi downscaling verso CERRA |
| Il dominio limitato (40 W-60 E) non vede da dove arriva il tempo a 4-7 giorni | allargare dominio ed eventualmente finestra, ma solo dopo che la catena in tempo reale funziona (sezione 9) |

**H resta puro**: IFS e' un concorrente da battere, mai un ingresso per gli istanti futuri.
IFS non puo' girare su questo PC (supercalcolatore ECMWF); H si', in pochi secondi.

**Come si lavora qui:**

- Repo `<cartella del repo>` (spostato da `C:\dev` il 21/10, vedi sotto), Windows, branch `sposta-su-onedrive` (da `campagna-h-xpu`, 21/10). Interpreti:
  `.venv-local` (CPU: dati, test, valutazioni) e `.venv-xpu` (addestramento su Intel Arc).
- **Cartella su OneDrive dal 21/10** (decisione dell'autore: il PC da' segni di guasto, cosi'
  c'e' la copia nel cloud; ribalta T1.6 del 25/09). Spostati tutti i 324.000 file (239 GB,
  ambienti virtuali e store compresi) rinominando, senza copia; il resto di `C:\dev` e' in
  `<cartella fuori dal repo>\C_dev_resto`. Conseguenze: i `.pth` dell'installazione modificabile nei tre
  ambienti puntano al nuovo `src`; i percorsi con spazi vanno tra virgolette; la cache delle
  statistiche contiene i percorsi assoluti degli store, quindi la prima partenza di ogni corsa
  le ricalcola (~50 min); per installare con `uv` dentro OneDrive serve `UV_LINK_MODE=copy`
  (errore 396 sugli hardlink); VS Code esclude dal watcher datasets,
  models e ambienti. I `registro_esecuzione` nei metadata dei checkpoint restano col vecchio
  percorso (storico).
- Processi lunghi: lanciarli con `Start-Process` staccati, output in `%TEMP%\dwf_bench\*.log`
  (i terminali dell'editor si sono chiusi da soli il 07/10). Prima di lanciare, controllare
  con `Get-CimInstance Win32_Process` che non giri gia' un'istanza: mai due copie sullo stesso
  checkpoint o manifest. Addestramento con `--num-workers 4`: con 8 e l'ingestione in parallelo
  la RAM (31 GB) e' finita (`bad allocation`, 06/10).
- **Una sola cartella del codice** (decisione dell'autore, 12/10; la copia `C:\dev\dwf-train`
  e' stata rimossa). I worker del DataLoader leggono il codice dal disco quando partono:
  all'avvio (o `--resume`) e alla prima validazione; poi restano vivi. Quindi **niente
  modifiche a `src/dwf` dall'avvio di una corsa finche' nel log non compare la prima riga
  `epoca N`** (~30 min); dopo si puo' sviluppare (il 12/10 una modifica a `dataset.py` in
  quella finestra ha ucciso una corsa). Prima di toccare `src/dwf`, controllare il log.
- Credenziali in `.env` (CDS, CDSE): non stamparle mai, non chiederle in chat.
- **Un editor risalva copie vecchie dei file** (25/09, 07/10, 08/10): prima di modificare un
  file confrontare disco e `git diff`; se un file coincide con un vecchio commit
  (`git log --find-object`), ripristinarlo da HEAD. Committare subito dopo ogni lavoro.
- Git: commit sul branch con `git add` file per file, messaggio in inglese; mai push, merge o
  rebase senza richiesta esplicita dell'autore. Il branch non va su GitHub (autore, 23/11).
- Rispondere all'autore in italiano, conciso; per scelte fra opzioni usare domande strutturate.

## Direzione

**Progettazione e valutazione di un'architettura efficiente per la previsione meteorologica
regionale state of the art, con particolare attenzione nel considerare il cambiamento
climatico, osservando le parti deboli come nevosita' e le situazioni montanare a maggiore
rischio.** Ricerca personale autonoma; tesi o pubblicazione sono sviluppi futuri.

**Obiettivo finale:** previsioni utili fino a 7 giorni per un punto scelto (oggi punto di
interesse), con priorita' alla neve, emesse in tempo reale da dati disponibili entro 24 ore e
confrontabili con i servizi meteo pubblici. La qualita' si dimostra su eventi, quote e
scadenze dichiarati nel contratto (`agent/research/2026-10-06_contratto_prodotto.md`),
non con la sola loss.

## Decisioni vincolanti

- **H puro (08/10).** In esercizio H riceve solo dati del passato: nessuna previsione di
  altri modelli (IFS, AIFS, GFS) per gli istanti da prevedere, nessun post-processing ibrido.
  IFS e' solo un riferimento da battere nella verifica.
- **Fonti (08/10):** solo dati di enti pubblici o di ricerca. Portali ufficiali; per i dati
  ECMWF e' accettato anche il mirror AWS gestito da ECMWF (stessi file, CC-BY), perche' il
  portale tiene solo ~3 giorni. Niente servizi di aziende private.
- **Pioggia e neve in ingresso solo da osservazioni (08/10):** in tempo reale non si usano
  previsioni a breve come ingresso. Come bersagli restano `tp`/`sf` di ERA5.
- **Punto del prodotto:** centro di PDI, 46,5 N 12,5 E, 951 m. Il focus
  dell'addestramento (46,5031 N 12,5308 E, un rilievo a ~2000 m 4 km a est) resta invariato;
  cambiarlo costa un addestramento completo, accettato quando servira'.
- **Ricetta attuale (fissata il 09/10):** H9 (H4 con loss corretta, EMA, gated attention,
  cache H6) piu' geometria solare (`configs/h_feat_1_sole.yaml`). Versante e costa esclusi.
  *(Superata: dal 16/11 la ricetta e' quella della finale `h_6h_5g_finale`, cioe' la quota a 5
  giorni con satelliti e stazioni puntuali; vedi "Stato al 19/11".)*
- **Regole di confronto:** si decide sulla validazione del fold 94 con i limiti del contratto
  (sezione 5) e `scripts/valuta_per_quota.py`; un solo seme dichiarato; a qualita' pari la
  soluzione piu' economica; il test del fold 94 e' solo diagnostico; il periodo riservato R
  (01/10/2023-30/09/2025) si apre una sola volta a ricetta congelata.
- **Esercizio:** i processi di raccolta li riavvia l'agente a mano; nessuna automazione per ora.
  *(Superata dal 14/10: `scripts/supervisore.ps1` riavvia raccolte e lavori periodici; la
  giornata di P resta da lanciare a mano, D2. Superata anche questa il 21/11: la giornata parte
  da sola alle 09:30 UTC e, dal 07/12, anche alle 13:30, `docs/OPERATIVITA.md` sezione 5.)*
- **Dominio** resta quello attuale finche' la catena in tempo reale non funziona; la finestra
  d'uscita passa a 28 slot (7 giorni) per D5. *(Superata il 02/11 notte: 20 slot, 5 giorni.)*
- Nomi delle corse: `<architettura>_<versione>_<parola>`; config, `models_subdir` e
  `artifacts_subdir` (con prefisso `artifacts_`) coincidono. Non modificare config di corse
  concluse o in corso: ogni prova e' una config nuova.
- **Corse lunghe solo a ricetta chiusa (27/10).** Una finale parte solo quando sono giudicate
  tutte le prove che possono cambiarne dati, modello o loss; per non lasciare ferma la XPU si
  usano prove corte e indipendenti. Errore del 25/10 (raccomandazione dell'assistente): la
  finale da 150 epoche e' partita mentre si decidevano satelliti e loss, e la riserva c'era
  gia' (T0, stessa ricetta); costo ~20 h sul percorso di A e B, 3,5 giorni senza l'arresto
  anticipato.

## Stato al 23/11 e cosa resta (verifica del todo, 23/11 sera)

**Dove siamo (23/11 sera).** Congelamento fatto il 23/11 (`61ac345`): la finale
`h_6h_5g_finale`, epoca 45, con la rete di sicurezza `h_6h_5g_base40`; la giornata di P parte da
sola ogni giorno alle 09:30 UTC e verifica prima le impronte (prova dallo scheduler il 23/11 alle
17:06: tutto in ordine). R addestrata (fold 82, migliore all'epoca 35) e aperta il 23/11 alle
22:02 UTC col via dell'autore (`scripts/valuta_periodo_r.py`, rapporto da scrivere). Dal 23/11
sera la giornata salva anche i campi delle Dolomiti, congelamento rifatto (`0658be8`). Errori in
valore assoluto e correzione IFS invernale (scartata) nel rapporto della finale, aggiunte del
23/11. Stato, prossimi passi e comandi anche in `agent/HANDOFF.md`, sezioni 2-4.

**Dove eravamo (20/11 mattina).** Finale `h_6h_5g_finale` ferma da sola dopo l'epoca 75 (19/11 20:44):
migliore la 45 (validazione 2,3579). Giudicata contro la quota con ingressi IFS: **vince** (punto 1).
A10 respinta (punto 2). Insieme di finale, A23, quota e replica letto come descrittivo (Dolomiti
meglio di ~2-3%, vento e tcc del dominio peggio): il prodotto resta la sola finale (decisione
dell'autore). Rapporto: `agent/research/2026-11-20_finale_esito.md`. Il 20/11 alle 09:16, su
decisione dell'autore, partono insieme R (punto 5) e la prova a secco (punto 3); dopo la prova, la
valutazione con ingressi IFS dei pesi mediati 71-75 contro la finale, solo descrittiva
(`%TEMP%\dwf_bench\valuta_media_dopo.ps1`, log `valuta_ifs_h_6h_5g_finale_media.log`): fatta il
20/11, la media e' meglio dell'epoca 45 su neve e vento (dominio -2,03% e -2,64%, Dolomiti -2,96% e
-0,60%, Brier della pioggia nelle Dolomiti -1,19%, tutte significative), teste meglio al giorno 1 e
peggio al giorno 5. R all'epoca 27 il 21/11 alle 12:35 (validazione 2,4086, ~58 min a epoca).
Raccolte e lavori periodici vivi (supervisore dal 16/11 15:35; stazioni settimanali fatte il 18/11).

**Cosa resta, in ordine** (sostituisce le liste "Resta da fare" precedenti):
1. ~~giudizio della finale con la regola del 02/11 contro la quota e rapporto di una pagina~~
   fatto il 20/11: vince, si congela l'epoca 45 (contratto, 20/11). 21/11, decisione dell'autore:
   prima del congelamento l'estensione `h_6h_5g_finale_estesa` (epoche 76-115 dal latest della 75,
   passo costante 1,5e-5, rumore 0,03 sugli ingressi dinamici, senza arresto; contratto 21/11):
   si congela il migliore sulla validazione fra 1 e 115. Catena
   `%TEMP%\dwf_bench\estensione\catena_estesa.ps1` (log `catena_estesa.log`): ferma R dopo la
   sua epoca 30, lancia l'estensione (~37 h), poi coda/guardia di `scripts/coda_5g_estesa.txt`
   per riprese e valutazioni contro la quota, infine riavvia la guardia di R. Esito: fermata dopo
   l'epoca 80 (decisione dell'autore, 21/11 19:19), validazione 2,416-2,431 contro 2,4217 della 75,
   salita quasi tutta dal vento; nessuna epoca batte 2,3579, si congela l'epoca 45 (contratto);
2. ~~A10 (correzione neve al punto)~~ fatto il 20/11: respinta, al primario 1 mm il BSS peggiora
   di 0,032 [0,022; 0,045], 10 mm descrittiva (11 giorni con evento); annotata nel contratto. S0
   solo diagnostica;
3. ~~prova a secco di `giornata_p.ps1`~~ fatta e pianificata; prove a secco fino al 30/11, da
   controllare ogni mattina. Storia: con la finale e la rete di sicurezza `h_6h_5g_base40`
   (contratto, 02/11 notte), primo giro con le stazioni puntuali; decidere se lanciarla a mano
   ogni mattina (D2) o pianificarla.
   - 20/11: 2 previsioni calcolate in 10 min, ma l'aggiornamento delle stazioni e' fallito
     (`to_zarr(mode="w")` cancella lo store e rmdir sulle cartelle in sola lettura di OneDrive da'
     WinError 5): lo store recente mezzo cancellato ha perso l'asse `slot` e la finale ha previsto
     senza nessuna stazione. Corretto in 86a4fa4 (scrittura accanto e rinomina ritentata, lo store
     di prima resta intatto se la scrittura fallisce; due test).
   - 21/11 (12:51-12:59, soglia di memoria 93% con R in corsa): tutto completo; stazioni
     nell'ultimo slot 1.142 in temperatura e 578 in pioggia (alle 00 UTC manca la pioggia DWD, come
     previsto), nessun avviso. La previsione del 20/11 resta quella senza stazioni (prima di P);
   - lancio deciso il 21/11 (autore): pianificata ogni giorno alle 09:30 UTC, attivita'
     `\dwf\giornata_p` dal 22/11 (`docs/OPERATIVITA.md`, sezione 5). 22/11: ferma dopo 2 h di
     attesa della memoria (91% con R in corsa), come previsto; 23/11: 4 previsioni (22/11 in
     ritardo e 23/11) in 10 min, tutto completo;
4. ~~commit di congelamento~~ fatto il 23/11: `configs/congelamento_p.json` (117 impronte SHA-256,
   codice 5bdcb67, `scripts/congela_p.py`), verificate ogni mattina dalla giornata di P; fissati
   sul dispositivo (`attrib +P -U`) modelli congelati, store, archivi IFS e IMERG, DEM, correzioni,
   previsioni e `.venv-local` (gli store ERA5 lo erano gia'). Durante P non si ricostruiscono gli
   store delle stazioni e non si modificano i moduli esistenti di `src/dwf`. Rifatto il 23/11 sera
   (`0658be8`, codice `e9cfd41`, decisione dell'autore): la previsione salva anche i campi delle
   Dolomiti (punto 7), cambiata solo l'impronta di `previsione_operativa.py`;
5. R sul fold 82 con la ricetta della finale (~3 giorni di XPU): lanciata il 20/11 alle 09:16,
   prima del congelamento e accanto alla prova a secco (decisione dell'autore), con la guardia di
   `scripts/coda_r_finale.txt` e `-Fold 82` (la guardia ora passa `-Fold` alla coda, 8725de1;
   `avvia_dopo.ps1` ancora no). La coda valuta solo il fold 94: valutazione sul periodo R a mano,
   una volta sola, dopo il congelamento. In pausa dopo l'epoca 30 (21/11) per l'estensione della
   finale; ripresa il 21/11 alle 19:20 (guardia rilanciata a mano), senza estensione. Finita il
   23/11 alle 07:14: arresto dopo l'epoca 65, migliore la 35 (validazione 2,3646 sul periodo di
   validazione del fold 82, febbraio-aprile 2023); resta la valutazione sul periodo R. Strumenti
   scritti e provati fuori da R il 23/11 sera: `scripts/valuta_periodo_r.py` (fold 82 epoca 35,
   ingressi ERA5, 726 finestre delle 00 UTC dentro R contro persistenza diurna e climatologia
   dell'addestramento, metriche di `valuta_per_quota.py`, BSS della neve, bootstrap a blocchi, 363
   finestre d'inverno delle 06 UTC contro i campi neve Meteotrentino; `tests/test_valuta_periodo_r.py`;
   prova sulla validazione del fold 82), piano annotato nel contratto (23/11 sera). Corsa unica
   lanciata col via dell'autore il 23/11 alle 22:02 UTC (`--apri-r`, commit a03d5cd, registro in
   `models/h_6h_5g_finale/fold_82/periodo_r/`, log `%TEMP%\dwf_bench\valuta_periodo_r.log`);
   resta il rapporto di una pagina;
6. ~~controllo ARPAV: `TEMP_MED` pubblicato contro la media dei 10 minuti in diretta~~ fatto il 06/12
   nella verifica del giro 4 della revisione avversaria
   (`%TEMP%\dwf_bench\avversaria\round_4\dati_nucleo\rapporto.md`): `TEMP_MED` e' la media dei valori
   a 10 minuti del tempo reale nell'ora che finisce all'etichetta, entro 0,05 K, con la pioggia
   identica (stazioni 100 e 59, 12/11/2026, 15 ore); su questo poggia la verita' all'istante del 06/12
   (D41, D43);
7. prima del primo rapporto di P (inizio gennaio): lettore degli step IFS, store di verifica ERA5
   mensile, bootstrap sugli istanti verificati, giorni indipendenti, BSS contro la climatologia;
   piu' la verifica alle stazioni col prodotto al punto (gli script del 23/11 in
   `%TEMP%\dwf_bench\percentili\` sono un inizio). 23/11 sera: la giornata salvava solo la serie
   al punto; su decisione dell'autore ogni previsione salva ora anche i campi del riquadro del
   cerchio delle Dolomiti (`<emissione>_<modello>_dolomiti.npz`, `e9cfd41`), cosi' P si verifica
   contro ERA5 sul gruppo `dolomiti/tutte` come R. Gli step IFS (corse 00 e 12 UTC, +6...+168 h,
   t2m tcc u10 v10 tp sf) sono in `datasets/operational_forecast_steps` dal 06/10.
   Fatto il 23/11 notte (`0ba5b5f`): `scripts/verifica_p.py` (i due modelli contro ERA5 sul
   cerchio per fascia e giorno, con la corsa IFS delle 00 UTC alle stesse scadenze, persistenza
   diurna e climatologia del fold 94; BSS della neve a 24 h; bootstrap a blocchi di 5 giorni),
   store mensile `configs/verifica_era5_p.yaml`, procedura in `docs/OPERATIVITA.md` sezione 5.
   Fatto il 24/11 (decisioni dell'autore, contratto 24/11): `scripts/verifica_p_stazioni.py`,
   le 382 stazioni d'ingresso del cerchio per fascia di quota e i 55 campi neve Meteotrentino
   (SWE attesa 06-06 UTC; i rilievi dell'Alto Adige non sono raccolti), provato sull'emissione
   del 24/11. Resta la prova da capo a fondo con un mese vero (la prima volta calcola la
   climatologia del riquadro, ~10 min, e decodifica gli step IFS, ~11 s a emissione);
8. ~~script di ripartenza dopo un riavvio in `scripts/`~~ fatto il 23/11:
   `scripts/riparti_dopo_riavvio.ps1` (`714f5f5`), `docs/OPERATIVITA.md` sezione 6; test della
   verifica del congelamento in `tests/test_congela_p.py` (`5982e1a`);
9. ~~errori in valore assoluto~~ fatto il 23/11 (`22c97b8`): ai fondovalle vicino a PDI l'errore
   di T a +24 h ha P50 1,75 e P95 4,74 C, come ERA5 stesso al punto; alla cella di PDI gli
   ingressi IFS d'inverno sono di notte 2-4 C piu' freddi di ERA5. ~~Correzione IFS invernale~~
   misurata e scartata il 23/11 (`2197d77`): sistema la cella di PDI, peggiora le Dolomiti;
10. ricerca fuori da P, solo in moduli nuovi: correzione IFS che dipenda dal regime (inversioni,
   neve) o correzione statistica sulle stazioni per il prodotto al punto; taratura della sigma del
   primo giorno (dentro +-1,96 sigma il 77% delle osservazioni ai fondovalle a +24 h).

**Voci superate** (restano sotto come storia): la rete di sicurezza `h_6h_muon_testa` (ora
`h_6h_5g_base40`); "aggiornare il contratto con le metriche per giorno" (fatto il 02/11, poi
giorni 1-5); "decidere S0 o teste" (teste, 02/11; resta A10); le voci a 7 giorni (testa a 72 h,
valutazione 1-7, previsione a 7 giorni, prime 54 h contro `muon_testa`): l'orizzonte e' 5 giorni
dal 02/11. Resta valido il confronto con gli step IFS, che si fa in P. Debito di documentazione
(`STATE.md`, `DECISIONS.md`, `PLAN.md`, rapporto di chiusura della campagna): ripreso il 23/11,
stato voce per voce in "Documenti e git".

## Stato al 16/10 sera

T0 finita (val 2,9156 all'epoca 31). **T1 (XSA) morta all'epoca 1 alle ~13:00 per
`MemoryError`** in un processo di caricamento: RAM finita perche' accanto all'addestramento
giravano valutazione, test completi e previsione operativa (lavoro dell'assistente). **T2
(MUDD) partita alle 13:14 andava a 7900-8200 s per epoca (T0: ~2800)**: 8 processi di
caricamento persistenti (4 train + 4 validazione) da ~2,4 GB l'uno + 11 GB del processo
principale (la Arc e' integrata: la memoria della XPU e' RAM) + Windows Terminal a 10 GB =
swap continuo (27.000 pagine/s, 1,5 GB liberi). Fermata alle 17:54 dopo l'epoca 1
(riprendibile). Correzione (commit 087d6b1): la validazione gira nel processo principale
(-~9 GB), le valutazioni della coda in fila e non in parallelo. T3 (LayerScale) partita
alle 17:54 col codice nuovo. **Regola: mentre gira un addestramento niente lavori pesanti
sulla CPU** (valutazioni, test completi, previsioni): o nella coda, o a XPU ferma.
La coda (dopo T3) riprende T1 dall'epoca 0 e T2 dall'epoca 1 (un fallimento ciascuna su 2
ammessi), poi F0-F2.

**18/10:** T3 fermata alle 10:50 dopo l'epoca 27 e tolta da `coda_prove.txt`: a parita' di
epoca val 2,984 contro 2,922 di T0 (+2,1%), peggiore su T (1,793 contro 1,775 C), vento
(2,80 contro 2,75) e neve (0,099 contro 0,0975); per battere 2,9156 servivano 0,07 in 12
epoche, T0 ne ha guadagnati 0,006. Le epoche 2-4 di T3 (3h40-5h25) sono state rallentate da
un render Blender di un altro progetto (10-12 GB di RAM). Epoca normale di T3: 64-67 min
contro ~49 di T0, probabilmente la validazione senza worker (da misurare: per le 150 epoche
vale ~40 h). Quadro dello stato: `scripts\supervisore.ps1 -Quadro`; dal vivo, in un terminale
dedicato: `-Quadro -Segui` (25/10; barre di avanzamento e verdetto in fondo: TUTTO OK, E' ORA
DI TORNARE IN CHAT, PROBLEMA; quando il piano cambia aggiornare `$programma` e `$configProve`
in testa allo script).
T1 ripresa alle 10:53 dall'epoca 1 (l'epoca 0 era salva). Le statistiche di normalizzazione
sono state ricalcolate (~50 min): la chiave della cache contiene l'identita' dello store
IMERG, che il supervisore allunga ogni 6 h. Valori identici a quelli di T0 (verificato:
differenza 0 su media e deviazione delle 27 variabili), quindi le corse restano confrontabili;
costa ~50 min a ogni corsa nuova (T2, finale), le rifiniture usano le statistiche del
checkpoint.
Alle 15:40 l'epoca 1 di T1 durava gia' 4 h (XPU 30-70%, processo principale ~1 core, worker
quasi fermi): causa non chiara. Decisione dell'utente: due code in parallelo, una per
terminale (`coda_a.txt`: T1, F0, F1; `coda_b.txt`: T2, F2; 2 worker ciascuna); il supervisore
non lancia piu' la coda (solo con `-ConCoda`). T1 continua nel suo processo e la coda A
aspetta che finisca. Contatori dei fallimenti di T1 e T2 azzerati (erano da memoria).
Poi l'utente lancia T1 e T2 a mano, in parallelo, con 4 worker. Misure del 18/10 sera con
py-spy (campioni in ordine, 90 s): T1 4,7 s per passo, T2 7,5 s, insieme ~2,9 s per passo,
come una corsa sola senza swap (stima precedente di ~14 s per passo sbagliata: letta dai
picchi della GPU). Il 47-55% del tempo dei processi principali era la copia sincrona del
batch (~0,3 GB) sulla XPU, rallentata dallo swap (25-70 mila pagine/s): sono gli 0% della
GPU. Correzione (vale dalla prossima partenza o ripresa): `batch_anticipati` in
`src/dwf/train.py` porta il batch successivo sulla XPU in un thread mentre si calcola il
corrente, stesso ordine e stessi numeri (test). In validazione (senza worker) sovrappone
anche la lettura dei dati al calcolo.
Altre tre correzioni per tenere piena la XPU (stesso giorno, valgono alla prossima partenza):
Muon ortogonalizza in pila i blocchi della stessa forma (164 blocchi in 4 forme: sulla XPU
il passo dell'ottimizzatore scende da 3,1 s a 0,035 s, differenze ~1e-6); `masked_mean`
sceglie sul device invece di leggere il peso sull'host (10 attese per passo in meno, stessi
valori); le perdite per passo si leggono a fine epoca (stesse somme); il batch anticipato
passa per memoria bloccata.

**20-21/10:** T1 finita (migliore 2,9361 all'epoca 36, +0,7% su T0): scartata. T2 ferma
all'epoca 16 (2,9986 contro 2,9915 di T0 alla stessa epoca), da finire. Il 21/10 progetto
spostato in OneDrive. La sera l'autore ha rilanciato supervisore, T2 e F0: **T2 e' morta
quattro volte per `MemoryError`** nel ricalcolo delle statistiche (17:53, 18:23, 19:41 con 4
worker e F0 in parallelo; 23:33 con 2 worker; log in `registro/20261021_*_train_model.log`);
F0 interrotta dopo aver valutato la sorgente (resta `.rifinitura_in_corso`, riparte da capo).
Causa dell'ultima: dalle 22:59 VS Code lanciava ~2 `rg.exe --files --follow` al secondo senza
chiuderli (~6.600, ~43 GB impegnati su ~91 di limite); uccisi alle 23:55 ma ne ripartono finche'
quel processo di VS Code vive. Prima di rilanciare: chiudere VS Code, controllare `Get-Process
rg`, poi T2 da sola fino alla prima riga `epoca`. Documentazione di ripresa:
[HANDOFF.md](HANDOFF.md) e file collegati.

**22-23/10:** T2 si e' fermata altre volte (`PermissionError`: OneDrive mette la sola lettura
sulle cartelle, corretto in 83054fd). **Difetto grave trovato il 23/10**: con `--resume` il
campionatore di train ripartiva dal seme (ha un generatore suo, fuori dallo snapshot), quindi
ogni corsa ripresa rivedeva le finestre delle prime epoche. T2 ha avuto 6 riprese (epoche
2, 12, 16, 17, 26): in 29 epoche ha visto solo ~10 dei sottoinsiemi di T0, e dopo l'epoca 17
era +1,4-3% su T0. Corretto in 40e30c2 (`avanza_campionatore`, come gia' faceva
`--estendi-da`). T0 e T3 non hanno avuto riprese: puliti. T1 (XSA) ha ripetuto 3 epoche su
40; l'autore conferma lo scarto (costa di piu' e non migliora). T2 fermata all'epoca 28 e
**rifatta da zero** con `configs/h_6h_prova_mudd40_pulita.yaml` (decisione dell'autore);
la vecchia cartella `models/h_6h_prova_mudd40` resta come storico, non confrontabile.
Sempre il 23/10: la **conversione IFS falliva dal 21/10** perche' il manifest di
`datasets/operational_archive` registra percorsi assoluti (258 sotto `C:\dev`); anche la
previsione operativa avrebbe scartato in silenzio quelle analisi. Ora i GRIB si cercano dentro
la cartella dell'archivio (8a70093); store IFS rigenerato fino al 23/10 00 UTC. Archivi
verificati: nessun buco nelle analisi dal 21/11/2025, corse di previsione complete dal 14/10.
**24/10:** T2 pulita finita: migliore epoca 31, val 2,9210 contro 2,9156 di T0 (+0,19%);
pari a T0 dalle epoche 17-29, poi leggermente sopra. Non migliora: MUDD resta spento nella
finale (decisione dell'autore, 24/10; `h_6h_finale.yaml` non lo accende). Da riprovare se il
modello diventera' piu' profondo: e' li' che MUDD dovrebbe rendere. Si passa a F0.
**25/10:** F0-F2 finite. Validazione con ingressi IFS corretti, T0 3,1611: F0 migliora solo
all'epoca 0 (3,1424, -0,6%) poi peggiora a ogni epoca mentre il train scende (impara a memoria
gli ~11 mesi di IFS); F1 peggiora subito (3,17 -> 3,70); F2 senza correzione A1 3,2050 (la
correzione serve). Criterio A11 non raggiunto (F0 recupera ~8% dello scarto 2,9156 -> 3,1611).
Prima della finale: confronto per quota F0 contro T0 con `--ingressi-ifs`, poi si decide se
fare 1 epoca alla F0 sul modello finale. Finale con pazienza 25 (decisione dell'autore).
**A7 chiuso:** IMERG il 25/10 alle 11:49 UTC arrivava alle 18 UTC del giorno prima (2-3 slot
mancanti, coerente con [1, 3]). Prova su T0 (`%TEMP%\dwf_bench\sensibilita_imerg.py`): con 2
slot mascherati val 2,9156 (riprodotto esatto), con 6 val 2,9186 (+0,1%), T +0,002 C, pioggia
e neve invariate: il ritardo di IMERG pesa poco. Mascheratura della finale invariata.
**Audit prima della finale (25/10):** suite completa 1369 test verdi; `verifica_campagna.py`
lanciabile sulla finale; previsione operativa a secco con T0 riuscita (21 analisi IFS fino al
25/10 00 UTC, corrette, IMERG in 20/21 slot, 28 scadenze con T, pioggia, neve, teste per
soglia, nuvole e vento al punto). ERA5 contro analisi IFS grezze (05-08/2026, fuori
validazione; `%TEMP%\dwf_bench\coerenza_dati.py`): stesse unita', correlazione 0,95-1,00
per 11 campi, `tcc` 0,80 e `sd` 0,84 (IFS ~33% meno neve al suolo in estate): sono i campi
dove la correzione media A1 conta di piu' e dove la rifinitura non ha aiutato; da tenere
d'occhio in P. Disco: 44 GB liberi (il file di paging cresce fino a ~60 GB).
**25/10 pomeriggio:** confronto per quota F0 contro T0 con ingressi IFS
(`%TEMP%\dwf_bench\valuta_f0.log`): nessun guadagno chiaro e frazione di neve Dolomiti sopra
1700 m +7,4% [+4,5; +11,3]: F0 non passa, **nessuna rifinitura alla F0 sulla finale**.
**Finale `h_6h_finale` partita alle 13:58** (`registro/20261025_135859_38600_train_model.log`;
prima ricalcola le statistiche, ~50 min). Dalle 14:06 si scarica lo storico della neve da
satellite (A13). Custom loss: decisione dell'autore, prova C dopo A e B con un solo termine
scelto dalla misura delle norme (A14).
**25/10 14:40, memoria:** impegnata al 95% (84,4 su 89,1 GB, il file di paging e' gia' al
massimo) e 17-37 mila pagine/s: lo scaricatore della neve teneva in memoria i campi di ogni
giorno finito (~0,8 MB al giorno, futuri mai rilasciati), a fine storico ~7 GB, abbastanza
per un `MemoryError` della finale. Fermato, corretto (b12e779) e ripartito con 2 worker a
priorita' bassa (riprende dal manifest: 1725 giorni fatti; log nuovo `neve_satellite.log`,
il vecchio e' `neve_satellite_1.log`). Restano ~82 GB impegnati: VS Code 11,6, Edge 4,2,
altri programmi 10,2. **Regola finche' gira la finale: memoria impegnata sotto ~90%
(`Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit'`), lavori di contorno uno
alla volta e a priorita' bassa.**
**25/10 16:10:** dal quadro nuovo (`supervisore.ps1 -Quadro -Segui`: corse lanciate a mano,
download con fine stimata, prossimi periodici, memoria, programma della fase A) si e' visto lo
scaricatore della neve fermo dalle 15:50 a 3075 giorni: due connessioni CloudFront aperte
dalle 14:57 arrivavano a goccia (un granulo nuovo, connessione fresca: 21 s). Corretto:
download a tempo (300 s) e connessioni nuove dopo un tentativo fallito; il quadro segna in
giallo un download senza righe nuove da 15 minuti. Ripartito alle 16:14 dal manifest.
**27/10 08:45, finale:** migliore all'epoca 33 con val 2,9004 (gia' sotto T0, 2,9156), poi
la validazione sale mentre il train scende (epoca 50: val 2,9917, train 2,35 -> 2,19): T
1,770 -> 1,788 C e Brier della pioggia 0,1375 -> 0,1392 peggiorano, vento 2,70 -> 2,67 m/s e
frazione di neve 0,0962 -> 0,0946 migliorano. Con la pazienza 25 si ferma dopo l'epoca 58
(~27/10 15:00), col passo ancora alto: il coseno su 150 epoche non arriva in fondo. La coda
quindi valuta la finale e lancia A ~3 giorni prima del previsto (poi fermata a mano alle
09:16, vedi sotto): **niente modifiche a `src/dwf` il 27/10 dall'avvio di A (riga
`== h_6h_prova_sat40` in `%TEMP%\dwf_bench\coda_sat.log`, ~10:30-11:30, dopo la valutazione
della finale) alla sua prima riga `epoca` (~12:30-13:30)**. Il quadro ora
stima la fine con l'arresto anticipato (migliore + pazienza).
**Perche' la validazione smette di scendere all'epoca ~30** (27/10,
`%TEMP%\dwf_bench\curve_validazione.py` sulle cronologie di finale e T0): eccesso di
adattamento, non un difetto.
- Tutte le corse hanno il migliore fra le epoche 31 e 36 (T0 31, T2 31, T1 36, finale 33)
  qualunque sia il passo: all'epoca 33 la finale e' a ~90% del passo massimo, T0 all'epoca 31
  a ~15%. Il limite sono i dati visti, non l'ottimizzazione.
- Dall'epoca 33 alla 50 ogni componente di train scende (NLL vento -0,04, T -0,05) e la
  validazione sale di 0,091: ~70% dal vento (NLL u10 +0,039, v10 +0,026; MAE u/v +2,0/+1,7%),
  ~20% da T (NLL +0,018, MAE +1,0%), nuvole ferme. Migliorano solo la MAE della velocita' del
  vento (-1,1%) e la frazione di neve (-1,7%): la rete diventa piu' netta ma sbaglia di piu'
  direzione e posizione.
- Ogni epoca pesca 1024 finestre di 49 slot (12 giorni) fra 35.112 sovrapposte: ogni istante
  entra in ~1,4 finestre per epoca, quindi all'epoca 30 la rete ha visto ogni giorno di train
  ~43 volte. 24 anni (~8.800 giorni) per 9,9 M di parametri, con regolarizzazione quasi
  nulla: weight decay 1e-5, nessun rumore in ingresso (`input_noise_std` 0), nessun aumento,
  dominio intero senza ritagli.
- Conseguenze: con questi dati 150 epoche non servono (le prove a 40 sono dimensionate bene).
  `h_6h_finale_sat` con un coseno da ~40 epoche come le prove, salvo che B sposti il minimo.
  B (aumento con le differenze IFS-ERA5) e' anche una prova di regolarizzazione: se il suo
  minimo arriva piu' tardi e piu' basso, la leva e' quella; poi eventualmente rumore in
  ingresso o weight decay piu' alto (una prova a 40 epoche). Conferma a CPU libera:
  migliore (33) contro ultima epoca anche sul blocco di test.
**27/10 ~09:20, finale fermata a mano dopo l'epoca 51** (decisione dell'autore: le epoche
fino all'arresto, ~6 h, non potevano battere la 33). Pesi migliori (epoca 33) in
`models/h_6h_finale/fold_94`; il segno `%TEMP%\dwf_bench\supervisore\fermata_h_6h_finale.txt`
la fa contare come finita nel quadro. Tolta da `scripts/coda_sat.txt`, altrimenti la coda la
riprendeva con `--resume`. Lanciato `%TEMP%\dwf_bench\valuta_finale_poi_coda.ps1`: valuta la
finale contro T0 sulla CPU (`valuta_h_6h_finale.log`), poi la coda con A e B.
**27/10 pomeriggio, revisione del lavoro della prova C e dei dati (4 revisioni indipendenti):**
- **Difetto di progetto della prova A (mio):** `tcc` tolto dagli ingressi ma la sua testa
  ancora ancorata al `tcc` della finestra (riferimento diurno), che la rete non vede. All'epoca
  3 A era pari a T0 su T, vento, pioggia e neve, ma `tcc` molto peggio (NLL +0,18, MAE 30,5
  contro ~27 punti, 11,7% delle previsioni fuori [0,1] contro 2%); in esercizio l'ancora
  sarebbe venuta dal `tcc` IFS e la valutazione con ingressi IFS dava ad A il `tcc` di ERA5.
  **A fermata alle 13:40 (decisione dell'autore), messa da parte in
  `models/h_6h_prova_sat40_scartata_ancora_tcc`.** Correzione: `model.ancora_solo_ingressi`
  (5d81067, spenta di default, fuori dall'impronta se spenta): le teste dei bersagli esclusi
  dagli ingressi partono dalla media di addestramento e il campo non si legge; accesa in A e
  B (1ea7c0b, nuove impronte A 9e75e9c6dae7, B c6dd51754bcd; finale, T0 e base invariate).
  **A ripartita alle 14:19** dalla coda (`coda_prove.ps1 -Elenco scripts\coda_sat.txt`).
- **Come conta `tcc` per A e B** (l'autore ha delegato la scelta): solo con ingressi IFS, il
  confronto dell'esercizio; con ingressi ERA5 T0 vede il campo stesso del bersaglio e A e B
  perdono per costruzione. Le altre variabili con entrambi gli ingressi, come previsto.
- **Difetto dell'ottimizzatore (afba72d):** `HybridOptimizer` (`cmuon`) dopo
  `load_state_dict` teneva i vecchi gruppi, quindi dopo un `--resume` il passo restava
  congelato e l'estensione ignorava il passo in config. Corse colpite: T1 `prova_xsa40`
  (passo fisso 1,5e-4 dall'epoca 1), la vecchia T2 `prova_mudd40` (3e-4 dall'epoca 2),
  `h_6h_muon_60` (2e-4 dall'epoca 2). Non colpite: T0, T3, T2 pulita, finale, F0-F2,
  `muon_testa`, tutte le corse AdamW. **Decisioni da rileggere:** A4 (60 contro 40 epoche:
  muon_60 non ha mai seguito il coseno) e lo scarto di T1/XSA (+0,7% senza discesa del passo).
- **Catena della prova C irrobustita (9e8dd08) e riavviata alle 14:38** (Python PID 92664 /
  11740): attende prima di pulire una corsa, controllo appaiato `control_a` come riferimento e
  `control_b` (seme +1) solo per il rumore, metriche mancanti = violazione, scarto relativo a
  |riferimento|, cancellazioni a tentativi senza far cadere la catena, corse riusate solo con
  la stessa impronta, due controlli liberi a 60 s prima di partire, valutazione con ingressi
  IFS anche di C. 75 test verdi. Quadro corretto (c0198b0): `Fermata` leggeva il `$stato`
  locale di `StatoProgramma`, fini dei passi con corse non partite, consiglio di rilancio
  della coda solo se serve, finale prevista a 40 epoche "se serve".
- **Dati (controllo indipendente): in ordine.** Tutti gli store coprono il fold 94 e sono
  allineati all'asse ERA5; valori a campione finiti e plausibili (nuvole contro `tcc` ERA5
  0,65-0,71, neve composita d'accordo con ERA5 `sd` > 5 mm nel 95-99,7% delle celle). Limiti
  noti: il 29% delle finestre di train (2002-2008) non ha nuvole osservate, e in A nemmeno
  `tcc`; neve MODIS 42% / VIIRS 58% dei giorni di train; le stesse 192 finestre (48 giorni
  di feb-mar 2026) scelgono epoca, termine di C e vincitrici: selezione un po' ottimista.
**27/10 sera, verifica dell'uso di tutti i dati (5 revisioni: ingressi, bersagli e loss,
satelliti e IMERG, suddivisioni e campionamento, valutazione ed esercizio).** Nessun errore
attivo nei dati di addestramento di T0, A e B (niente fughe, statistiche solo dal train, unita'
e correzione A1 uguali fra valutazione ed esercizio, nessun NaN che passi). Corretti:
- valutazione (33608ab): `tcc` tagliato a [0,1] nelle metriche come in esercizio (la quota
  fuori resta in colonna); teste neve con Brier, BSS e affidabilita' per giorno 1-7 e fascia
  (a p >= 0,5 il POD era ~0 per eventi rari); cache legata a config, correzione e store IFS;
- calibrazione S0 a 7 giorni (prima si fermava), `evaluate_model.py` con maschere fisse,
  etichette e avvisi della previsione operativa (IMERG visto < 18/21, finestra non l'ultima),
  correzione presa dalla config, variabili della correzione A1 indipendenti dalla config
  (f813180);
- `water_budget` tolto dalla ricerca di C (3c17f44): si soddisfa a vuoto sulle celle asciutte;
- **B con differenze della stessa stagione** (3030728, b59ea41; l'autore: "punta al risultato
  migliore in senso assoluto"): peso exp(-0,5 (d/30 giorni)^2) sul giorno dell'anno, 33-63
  sequenze efficaci per ora UTC; nuova impronta di B 1207e1ab1cc0 (finale, T0, A invariate).
Misure: `sd` in T0 e nella finale e' di fatto muto sulle Alpi (deviazione del dominio 1,42 m
gonfiata dall'1,9% di ghiacciai: mediana alpina 0,004-0,08 deviazioni); IMERG passa da V07B a
V07C il 03/03/2026 senza salto (eccesso alpino estivo 2026 da tenere d'occhio), V08 atteso
"non prima dell'inverno 2026", quindi forse dentro P. Decisioni dell'autore: **dopo C, prova D**
(weight decay 1e-2 e rumore 0,03 solo sui canali dinamici, sulla vincente) **e prova E** (teste
per soglia pesate per rarita' e solo su terra). Da fare piu' avanti: velocita' del vento dalla
varianza prevista, quantita' di pioggia sottostimata, neve al punto a 951 m, somme a 72 h,
lettore degli step IFS per il riferimento di P, verifica con MeteoSvizzera/DWD, modello R,
scala di `sd` se vince una ricetta con `sd` (ritirata il 02/11: `sd` IFS e ERA5 non si
somigliano sulle Alpi). Il blocco di test non e' pulito per le valutazioni
con ingressi IFS (A1 stimata anche li', 63% delle differenze di B, F0-F2 addestrate sui suoi
bersagli).
**27/10, memoria esaurita due volte:** A e' caduta alle 16:31 (`MemoryError` in un worker) e,
ripresa alle 17:05, alle 17:49 (limite di commit); la coda ha lanciato B, caduta alle 17:51.
Senza addestramento il PC impegna ~67 GB su 97 (VS Code 12, 44
PowerShell 3,7, WebView di Edge 3, altri programmi 15,3 GB); vi hanno contribuito
anche test e letture di dati dei miei subagent. **Rilancio alle 18:47 con 2 worker** (circa
-5 GB): A riprende dall'epoca 1, poi B; le cartelle vuote di B messe da parte
(`models/h_6h_prova_sat_aum40_scartata_memoria*`). **Regola: niente test o letture di dati
mentre si addestra, salvo memoria impegnata sotto ~85%.**
**01/11 notte: A e B scartate, ricerca di C da completare, poi D ed E in coda.**
- **A e B con ingressi IFS contro T0** (`%TEMP%\dwf_bench\valuta_ifs_h_6h_prova_sat*.log`):
  nuvole meglio (dominio -1,1 / -1,6%, Dolomiti -3,0 / -2,5%), neve peggio (frazione di neve
  Dolomiti +3,9 / +2,2%, sopra 1700 m +11,8 / +8,5%; B anche sul dominio +2,4% [+0,2; +4,9];
  A anche T Dolomiti +2,6%). **Scartate (la neve ha la priorita'): resta la ricetta di T0.**
  Avvertenza: la finale, stessa ricetta di T0, differisce da T0 quanto A e B (neve sopra 1700
  m nelle Dolomiti +13%), quindi con un solo seme per ricetta effetti di quella taglia non si
  distinguono; l'autore non vuole prove con altri semi (01/11).
- **Ricerca di C (30-31/10): nessun vincitore** (gradient al massimo +0,21% appaiato, rumore
  fra i controlli 0,71% all'epoca 42; gradient al 30% peggiora la MAE del vento del 2%;
  rapporto in `agent/research/2026-10-31_ricerca_perdita_h.md`). Cinque corse (le tre di
  `tendency`, spectral_q030, elevation_bias_q003) cadute due volte **per memoria** il 30/10
  sera (errore 1455: il file di paging non cresceva col disco quasi pieno), non per difetti.
  Correzione (df9ea32): la catena non conta piu' le cadute per memoria (aspetta la memoria
  impegnata sotto l'85% e riprova, fino a 6 volte); `catena_perdita.ps1 -RiprovaFallite`
  rimette in gioco le corse fallite; un ritardatario entra nel secondo giro se batte il piu'
  debole degli ammessi (+0,034%). **Rilanciata il 01/11 alle 02:31** (5 corse, ~5 h, piu'
  ~1,3 h per ritardatario promosso; se vince un termine parte C, ~33 h).
- **Prova D (A15)** `h_6h_prova_reg40` (impronta cfc82a101724): weight decay 0,1 e rumore 0,03
  sui soli canali dinamici (333 di 547: stato, tendenze, velocita' del vento; ce1b26b). 1e-2,
  deciso il 27/10, era inerte: con passo 3e-4 la costante di tempo 1/(lr x wd) vale ~333.000
  passi contro ~41.000 della corsa (scelta del valore delegata dall'autore il 01/11).
- **Prova E (A16)** `h_6h_prova_neve40` (a8c21b2960d6): teste per soglia pesate H(p_0)/H(p_k)
  con le frequenze su terra del train (0,0634 / 0,00422 / 0,000779 su 400 finestre,
  `scripts/frequenze_soglie_neve.py`; pesi 1 / 8,7 / 37,2) e mediate solo su terra (lsm >=
  0,5). La sua val non e' confrontabile con quella di T0 (perdita diversa): si giudica con
  `valuta_per_quota`.
- **Coda D/E** (7f6e465), partita alle 02:31 con la guardia: aspetta che catena e C liberino
  la XPU, poi D ed E in fila, ognuna valutata contro T0 con ingressi ERA5 e IFS (log
  `%TEMP%\dwf_bench\coda_de.log`). Rilancio, anche dopo un riavvio:
  `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_de.txt -Worker 2 -AttendiXpu -ValutaIfs' -WindowStyle Hidden`;
  guardia: stesso comando con `scripts\guardia_coda.ps1`. D ed E stanno entrambe su T0: se
  vincono tutte e due, finale da 40 epoche che le combina (`h_6h_finale_40`).
**01-02/11: C chiusa, D ripresa.** Ricerca finita il 01/11 alle 12:14 senza vincitore (migliore
tendency_q030 +0,25% contro la soglia 0,71%; rapporto
`agent/research/2026-11-01_ricerca_perdita_h.md`): la prova C non si fa. D partita alle 12:18,
caduta 7 volte per memoria (errore 1455, memoria impegnata ~97% col PC in uso) fino
all'epoca 20 (val 2,9476 con la media); dopo 6 riprese la coda l'ha contata come fallimento ed
e' passata a E. Il 02/11 alle 15:55 E fermata a meta' dell'epoca 3 (riprende dopo D),
contatore di D azzerato, coda e guardia rilanciate: D riparte dall'epoca 20 (prima ricalcola
le statistiche, ~50 min). Da ora la coda conta solo le cadute di fila senza un'epoca nuova
salvata.
**02/11 sera: revisione del piano e decisioni dell'autore.** Il piano (D, poi E, finale da 40
epoche solo se vincono entrambe) e' coerente col todo; mancavano la regola di scelta del
modello e diversi pezzi per il congelamento e per P (lista sotto). Decisioni:
- **regola di scelta fissata prima dei risultati di D ed E** (annotazione del 02/11 nel
  contratto, `agent/research/2026-10-06_contratto_prodotto.md`): decide il confronto appaiato
  contro T0 con ingressi IFS, giudicato su dominio e Dolomiti intere;
- **contratto aggiornato** (stessa annotazione): P dal 01/12, emissione dalle 00 UTC anche in
  ritardo, neve dalle teste (S0 solo diagnostica: A6 chiuso), metriche per giorno 1-7, 72 h,
  campi Meteotrentino e stazioni, riferimento IFS alla stessa scadenza;
- **A10 da preparare e decidere sui dati.** Stima fatta (`scripts/stima_correzione_neve.py`,
  `datasets/stazioni/meteotrentino/correzione_neve.json`; 77.959 coppie fuori da validazione
  e R, fasce per quota del campo): rapporto osservato/ERA5 nei giorni nevosi 0,84 a 700-1200
  m, 1,31 a 1200-1700 m, 1,54 sopra 1700 m (sotto 700 m un solo campo). La sottostima di ~1,8
  volte viene dai campi alti; sotto 1200 m ERA5 ha **piu'** neve del punto, quindi a PDI (951
  m) la correzione la ridurrebbe. Giudizio sulla validazione con `scripts/verifica_neve_campi.py`
  a CPU libera (dopo E): pochi giorni-campo nel 2026, intervalli larghi;
- **modello R a novembre**, sulla XPU libera dopo la scelta della ricetta: fold 82
  (addestramento fino a ~02/2023, validazione ~02-04/2023, test fino a ~07/2023), ingressi ERA5.
Ritirata la proposta di correggere la scala di `sd`: sulle Alpi d'inverno `sd` di IFS e di
ERA5 hanno correlazione 0,08 (A13), quindi una rete che impara a usare `sd` di ERA5 in esercizio
riceverebbe un campo diverso; oggi `sd` muto sulle Alpi e' quasi un vantaggio.
Preparati il 02/11 (test in coda nel runner a memoria, `%TEMP%\dwf_bench\test_gated\esito.log`;
da committare quando passano): `previsione_operativa.py --emissione/--sovrascrivi` (previsioni in
ritardo, niente sovrascritture), `scripts/controlla_archivi.py` (buchi di analisi IFS, IMERG e
step, comandi di recupero), `scripts/giornata_p.ps1` (giornata di P: controllo, previsioni
mancanti del modello di P e della rete di sicurezza), `src/dwf/neve_osservata.py` e i due script
neve. **Resta da fare prima del 30/11, in ordine:** giudizio di D ed E e scelta (regola fissata);
finale combinata se serve; con la CPU libera: valutazione della finale contro T0 con ingressi IFS
(manca), verifica contro i campi e decisione A10, nuova taratura S0 diagnostica; config del
modello R e corsa sul fold 82; commit di congelamento con le impronte (pesi, statistiche,
correzione IFS, eventuale correzione neve, codice); prova a secco con `giornata_p.ps1`. **Per il
primo rapporto di P (inizio gennaio):** lettore degli step IFS, store di verifica ERA5 mensile,
bootstrap sugli istanti verificati (risultato 1), conteggio dei giorni indipendenti (3), BSS
contro la climatologia locale (9).
**02/11 notte: 5 giorni e satellite in piu'** (decisioni dell'autore; emendamento del 02/11
notte nel contratto, che sostituisce le voci corrispondenti della pre-registrazione).
- **Orizzonte di 5 giorni** (20 slot) per P e per tutte le corse nuove. E (a 7 giorni) tolta:
  `coda_h_6h_prova_neve40.fallimenti` vale 2 e la coda D la salta. D continua a 7 giorni solo
  come prova di regolarizzazione contro T0; a pari epoca D e T0 sono pari (epoca 22: 2,9316
  contro 2,9300).
- **Satellite in piu', non al posto di `tcc`/`sd`.** A e B li sostituivano: nuvole meglio
  (Dolomiti -3,0/-2,5%), neve peggio (+3,9/+2,2%, sopra 1700 m +11,8/+8,5%). Per la prova
  satellite basta la non inferiorita' (dati sani in piu' si tengono).
- **A17, coda a 5 giorni** `scripts/coda_5g.txt`: `h_6h_5g_base40` (523 canali, 9,34 M
  parametri), poi `h_6h_5g_sat40` (567 canali: nuvole 21+21, neve 2; 9,57 M). 40 epoche,
  pazienza 12 per non tagliare la coda del coseno se il minimo arriva piu' tardi; la prova si
  valuta contro la base con ingressi ERA5 e IFS. Parte da sola: `scripts/avvia_dopo.ps1`
  (avviato il 02/11 alle 20:40) aspetta che D sia chiusa e che non restino code, guardie o
  addestramenti, poi avvia la guardia, che lancia la coda. Rilancio, anche dopo un riavvio:
  `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\avvia_dopo.ps1 -Dopo h_6h_prova_reg40 -Elenco scripts\coda_5g.txt -Riferimento h_6h_5g_base40' -WindowStyle Hidden`;
  a D chiusa basta la guardia (`scripts\guardia_coda.ps1 -Elenco scripts\coda_5g.txt -Worker 2
  -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_base40`). Non lanciare a mano la coda a 5 giorni
  mentre e' viva la coda D: due code con `-AttendiXpu` si aspettano a vicenda.
- **Satellite in esercizio (P).**
  - Nuvole: `scripts/aggiorna_nuvole_meteosat.py --scarica` scrive in
    `datasets/msg_clm_recente.zarr`, letto da `src/dwf/data/nuvole_operative.py`.
  - Neve: `scripts/scarica_neve_satellite.py --incrementale` scrive in
    `datasets/neve_satellite_recente.zarr`, uno store separato perche' lo storico non si tocca
    piu'. Fonti in ordine VNP10C1, VJ110C1, VJ210C1, MOD10C1 (codici 2, 3, 4, 1); lettore
    `src/dwf/data/neve_operativa.py`.
  - `predict_window(neve_satellite=)` e `previsione_operativa.py` registrano la provenienza
    per slot e per giorno e prendono l'orizzonte dalla config.
  - `giornata_p.ps1` lancia gli aggiornamenti prima delle previsioni; se uno cade, la giornata
    continua.
  - Su store finti gli ingressi sono identici bit per bit a quelli del dataset di
    addestramento.
- **Rischi delle fonti.**
  - Suomi NPP ha smesso il 02/11 (VNP10C1 arriva al 28/10). VJ110C1 contro VNP10C1 su 12
    giorni: MAE 0,006 sul dominio e 0,033 sulle Dolomiti
    (`agent/research/2026-11-02_confronto_neve_viirs.md`). Con NOAA-20, nel 2026 l'84% dei
    giorni e' uscito in tempo per la regola D-2.
  - VJ210C1 e' fermo dal 27/10; MOD10C1 non esce mai entro 24 h.
  - La CLM MSG a 0 gradi e' in parallelo fino a fine marzo 2027. **Entro il 28/02/2027**
    decidere fra il ripiego RSS-CLM (Meteosat-11) e la disponibilita' 0 in aprile (contratto).
- **Restano ipotesi a 7 giorni** (innocue o solo testi):
  - `PASSI_STEP` in `controlla_archivi.py` e `$passiStep` nel supervisore raccolgono step IFS
    fino a +168 h;
  - le etichette "giorni 1-7" in `verifica_neve_campi.py`;
  - i testi di `valuta_ingressi_ifs.py`, `calibra_soglie_neve.py` e `documentation.py`.
- **IMERG e statistiche.** Ogni aggiornamento live di IMERG (ogni 6 h) cambia la chiave della
  cache delle statistiche (`_store_identity` dello store IMERG in `train.py`). Cosi' ogni
  ripresa dopo una caduta le ricalcola (~25-50 min e molta RAM). Proposte: IMERG una volta al
  giorno mentre si addestra, oppure una chiave limitata agli slot di train.
- **Perche' H smette di migliorare verso l'epoca 21-22 e cosa provare** (ricerca del 02/11).
  - Le corse a 9 slot miglioravano fino all'ultima epoca (39/39, 59/59). Quelle a 28 slot
    rallentano verso la 22 e hanno il minimo alla 31-36. Il sovradattamento segue
    l'orizzonte, quindi i 5 giorni sono gia' la leva principale.
  - Poi, in ordine:
    - riaddestrare la ricetta congelata su tutti i dati, con epoche fisse (servono
      ERA5/IMERG fino a ~ottobre 2026 e il fold);
    - il giudizio di D;
    - la media di piu' corse (0 XPU);
    - lo schedule warmup-stable-decay.
  - Dopo P: ERA5 1979-2001, la leva piu' grande (~88 GB contro 47 liberi).
- **Resta da fare prima del 30/11** (aggiorna la lista sopra):
  1. giudizio di D;
  2. coda a 5 giorni e scelta;
  3. finale a 5 giorni solo se D vince;
  4. R sul fold 82 con la ricetta a 5 giorni;
  5. A10;
  6. prova a secco con `giornata_p.ps1`: il primo giro vero degli aggiornatori crea
     `neve_satellite_recente.zarr`;
  7. commit di congelamento.
**03/11: D respinta, coda a 5 giorni in partenza.**
- **D (A15) respinta** con la regola del 02/11 (`agent/research/2026-11-03_prova_d_esito.md`).
  Migliore all'epoca 31 come T0, validazione 2,9060 contro 2,9156 (-0,33%). Con ingressi IFS:
  t2m sul dominio -0,82% [-1,41; -0,21], ma frazione di neve nelle Dolomiti +4,05% [+0,82;
  +8,10]; stesso quadro con ingressi ERA5. Niente finale a 5 giorni. La regolarizzazione abbassa
  la curva ma non sposta il minimo (epoca 31 in entrambe).
- **Primo giro vero degli aggiornatori satellite** (03/11 mattina, XPU ferma): 21 slot CLM in
  `msg_clm_recente.zarr`, nessuno mancante; `neve_satellite_recente.zarr` creato con i giorni
  25/10-02/11 (9 scritti, nessun errore).
- IMERG e statistiche: l'autore lascia com'e' (03/11).
- La coda a 5 giorni parte da sola: `avvia_dopo.ps1`, poi la guardia, poi la coda (base, poi
  satellite).
- La valutazione della finale a 7 giorni contro T0 con ingressi IFS non serve piu'.
- **Resta da fare prima del 30/11** (sostituisce le liste sopra):
  1. coda a 5 giorni (base ~05/11, satellite ~07/11) e scelta con la regola del 02/11;
  2. R sul fold 82 con la ricetta scelta (~40 h di XPU); la valutazione sul periodo R, una volta
     sola, puo' seguire il congelamento. Prima di lanciarla con la coda (`-Fold 82`):
     `guardia_coda.ps1` e `avvia_dopo.ps1` non passano `-Fold` alla coda che rilanciano, e il
     quadro conta solo il fold 94;
  3. A10 e taratura S0 diagnostica sul modello scelto;
  4. prova a secco con `giornata_p.ps1`, col modello scelto e l'altro modello a 5 giorni come
     rete di sicurezza;
  5. commit di congelamento con le impronte.
**03/11 sera: dati completi, E e quota a 5 giorni** (decisioni dell'autore; ripreso dopo il crash di
VS Code).
- **Ricetta di riferimento: la satellite a 5 giorni.** L'autore tiene i satelliti: niente prova di
  non inferiorita'. Nuvole dal 2004 in `datasets/msg_clm_griglia_2004.zarr`
  (`agent/research/2026-11-03_nuvole_2004_2008.md`):
  - backfill dal 29/01/2004 al 31/12/2008, 7148 slot;
  - coste r 0,82-0,93 con spostamento nullo, tcc r 0,63-0,68;
  - slot con nuvole da circa il 72% a circa il 92%.
  Zip grezzi cancellati (16,5 GB): restano i manifest e lo zip di riferimento 2009/01.
- **A18, prova E a 5 giorni** `h_6h_5g_sat_neve40` (teste per soglia pesate, solo terra),
  giudicata contro la satellite.
- **Code.**
  - `scripts/coda_5g.txt`: sat40, poi sat_neve40, con `-Riferimento h_6h_5g_sat40` (guardia
    avviata il 03/11 alle 20:12).
  - Poi `scripts/coda_5g_base.txt` con la base senza satelliti, rete di sicurezza in P: parte da
    sola con `avvia_dopo.ps1 -Dopo h_6h_5g_sat_neve40`.
- **A19, prova in quota** `h_6h_5g_sat_quota40` (u850 v850 q850 u700 v700; 687 canali, 10,21 M
  parametri). L'autore ha confermato tutti e 5 i campi.
  - ERA5: `datasets/era5_slots_g_6h_quota.zarr`, circa 17 GB.
    - Contenuto: hard link dei chunk dello store a 6 ore, metadati copiati, 5 array BitRound K=6
      zstd.
    - Errore relativo massimo 0,78%: u/v massimo 0,25 m/s e medio 0,02 m/s; q850 massimo 6e-5.
    - Scaricamento CDS a richieste annuali, una alla volta: dal 22/10/2026 ECMWF disattiva gli
      account che inviano richieste in parallelo. Fine prevista il 05/11.
    - Log in `%TEMP%\dwf_bench\era5_quota\scarica_quota.log`; per fermarlo
      `datasets\era5_slots_g_6h_quota_manifest.json.ferma`.
  - IFS:
    - backfill dei 5 campi in `datasets/operational_archive_quota` (AWS rifiuta il 75-83% delle
      richieste; circa 21 h), poi `datasets/era5_slots_ifs_oper_quota.zarr`;
    - correzione `datasets/correzione_ifs_era5_quota.npz` con `stima_correzione_ifs.py --quota`,
      quando i due store sono pieni;
    - in P `giornata_p.ps1` scarica i campi in quota mancanti
      (`scarica_campi_quota_ifs.py --incrementale`);
    - per fermarlo `%TEMP%\dwf_bench\ifs_quota\ferma_quota.flag`.
  - Si lancia a mano dopo la base (verso l'08/11), solo con i manifest completi e la correzione
    pronta. Se la prova E vince, prima si aggiungono le sue due righe.
  - 08/11 sera: E respinta (`agent/research/2026-11-08_prova_e_esito.md`), base finita. ERA5 in
    quota completo (296/296 mesi, verifica finale corretta); correzione `_quota` in calcolo, poi
    la guardia di `scripts/coda_5g_quota.txt` parte da sola (`-ValutaIfs -Riferimento
    h_6h_5g_sat40`).
  - **10/11: la prova in quota vince** con la regola del 02/11
    (`agent/research/2026-11-10_prova_quota_esito.md`): validazione 2,3759 contro 2,4060; con
    ingressi IFS vento sul dominio -0,97% [-1,65; -0,35] e pioggia -0,19%, neve non peggiorata in
    modo significativo (dominio +0,76%, Dolomiti -1,19%). Il controllo ERA5 da' la neve sul dominio
    +1,00% [+0,07; +1,93]. **Ricetta della replica e della finale: la quota** (l'autore preferisce
    piu' ingressi).
- **A21, corsa finale** (decisione dell'autore), sulla ricetta scelta (la quota, 10/11). Config
  controllate il 10/11 con `verifica_campagna.py`: 687 canali, 10,21 M parametri, 35.120 finestre di
  train e 200 di validazione (sul fold 82 di R: 30.800 di train, validazione 17/02-18/04/2023, test
  fino al 24/07/2023).
  1. Replica da 40 epoche con un altro seme (dati e modello) per misurare il rumore fra corse:
     `configs/h_6h_5g_sat_quota40_replica.yaml` (seme 4321; unica differenza oltre alle cartelle),
     elenco `scripts/coda_5g_replica.txt`, giudicata dalla coda contro `h_6h_5g_sat_quota40` con
     ingressi ERA5 e IFS. Si lancia a mano con la guardia:
     `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_5g_replica.txt -Worker 2 -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_sat_quota40' -WindowStyle Hidden`.
     **14/11: giudicata** (`agent/research/2026-11-14_replica_esito.md`): validazione 2,3916 (+0,66%
     sulla quota, -0,60% sulla satellite), nessuna differenza significativa su dominio e Dolomiti
     intere, fasce e teste per soglia rumorose di qualche punto. Il vantaggio della quota sulla
     satellite si ripete col secondo seme: la ricetta resta la quota.
  2. Poi la corsa da 200 epoche con pazienza 20, `configs/h_6h_5g_finale.yaml` (la quota con 200
     epoche e pazienza 20), lanciata solo a mano e solo a replica giudicata. Decisione dell'autore
     del 10/11: con la guardia di `scripts/coda_5g_finale.txt`, cosi' riprende da sola dopo le
     cadute per memoria e a fine corsa fa media e valutazioni contro la prova da 40 epoche:
     `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_5g_finale.txt -Worker 2 -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_sat_quota40' -WindowStyle Hidden`.
     Con `-AttendiXpu` aspetterebbe la replica da sola: per questo si lancia solo dopo il giudizio.
     Si congela il punto migliore sulla validazione, non la media delle ultime epoche. Durata:
     al piu' ~7 giorni a ~52 min per epoca; la finale a 7 giorni ebbe il migliore all'epoca 33 col
     passo ancora al ~90%, quindi l'arresto anticipato puo' arrivare molto prima.
     **14/11, disegno da rivedere prima del lancio (decide l'autore):** le corse a 40 epoche hanno
     il migliore a 38-39 e devono ~0,8-1,0% di validazione alle ultime 10 epoche, col passo che
     scende dal 20 al 5%; con il coseno su 200 epoche il passo e' ancora al 90% all'epoca 50 e al
     85% alla 60. Se la 5 giorni si sovradatta come la 7 giorni (migliore all'epoca 33, poi su), la
     pazienza 20 la ferma senza ricottura, con un guadagno della taglia del rumore fra semi (0,66%).
     Il contratto congela il punto migliore della finale senza confrontarlo con la prova da 40
     epoche, e R va rifatto con la stessa durata.
     **Decisione dell'autore (14/11, sostituisce gli 80 epoche col coseno proposti prima): le
     stazioni si tengono e la finale fa al piu' 200 epoche col passo che scende sul plateau**
     (`lr_schedule: plateau`: 2 epoche di riscaldamento, poi dimezzato dopo 4 epoche senza
     miglioramento della validazione fino al 5% del pieno; arresto dopo 30 epoche senza
     miglioramento, cioe' almeno 10 col passo al minimo). Stazioni con le correzioni di A22
     (una per cella e variabile, celle spente a caso in addestramento). Stesso nome
     `h_6h_5g_finale` (la verifica A10 in attesa resta valida); si congela il punto migliore
     (annotato nel contratto). Statistiche: stessi canali della prova delle stazioni, quindi dalla
     cache se gli store ERA5 e IMERG non sono cambiati, altrimenti ~25-50 min all'avvio. Durata: al
     piu' ~9 giorni, a ~66 min per epoca come la prova delle stazioni (51 min la quota).
     **14/11 11:50, fermata nelle statistiche** (nessuna epoca, cartella e log in
     `%TEMP%\dwf_bench\code_dismesse\*_20261114_finale_fermata`): l'autore ha scelto di provare
     prima le stazioni come punti (A23). La finale riparte dopo il giudizio di A23 con la
     rappresentazione delle stazioni scelta allora (`h_6h_5g_finale.yaml` da aggiornare se vince
     A23); il fallback se la finale perde contro la quota lo decide l'autore a fine corsa.
     **16/11: A23 vince, la finale riparte con le stazioni puntuali** (guardia alle 10:18; vedi A23).
- **A22, stazioni in tempo reale come ingressi** (richiesta dell'autore, 10/11 pomeriggio).
  - Tempo reale verificato il 10/11 alle 12:41 UTC sulle stazioni piu' vicine a PDI (sonda
    `%TEMP%\dwf_bench\stazioni_rt\sonda_tempo_reale.py`, ritardo dell'ultimo dato): GeoSphere TAWES
    0-0,2 h e `klima-v2-1h` (lo storico) 0,7 h; Bolzano 0,2-0,4 h; Meteotrentino 0-0,1 h;
    MeteoSvizzera `_h_now`/`_t_now` 0,2 h; DWD 10 minuti `now` 0,9 h. **ARPAV no**: gli orari
    pubblicati arrivano al 01/11 23 UTC (~8,6 giorni) (superato il 14/11: l'API dei dati in
    diretta ha ~20 min di ritardo, vedi A23). Meteotrentino resta fuori dagli ingressi:
    senza chiave lo storico delle stazioni non c'e' (raccolto solo dal 12/10).
  - Ingressi: GeoSphere (8), Bolzano (21, dal 30/06/2021), MeteoSvizzera SMN (24), DWD (51): 104
    stazioni in 66 celle. ARPAV e i campi neve Meteotrentino restano indipendenti per la verifica.
  - Canali (`features.include_stazioni`, `src/dwf/data/stazioni_ingresso.py`): per ogni slot
    d'ingresso temperatura, portata alla quota ERA5 della cella con -6,5 C/km, e pioggia a 6 ore,
    media delle stazioni della cella, normalizzate come `t2m` e `tp`, piu' la loro disponibilita':
    84 canali, 771 in tutto. Store `datasets/stazioni_ingresso_6h.zarr` (asse degli slot ERA5,
    `scripts/costruisci_stazioni_ingresso.py`; ~50 celle con temperatura per slot in addestramento,
    ~60 in validazione) e `stazioni_ingresso_recente.zarr` (dal 12/08), allungato da
    `scripts/aggiorna_stazioni_ingresso.py`, che `giornata_p.ps1` lancia per le config con le
    stazioni. Prova del 10/11 13:30: alle 12 UTC temperatura in 58/66 celle e pioggia in 51/66;
    alle 00 UTC manca la pioggia DWD (i 10 minuti `now` partono dalle 00 del giorno, gli orari
    `recent` escono una volta al giorno), quindi nell'ultimo slot delle emissioni delle 00 quelle
    celle valgono "non disponibili".
  - Config `configs/h_6h_5g_stazioni40.yaml` (la quota piu' le stazioni, stesso seme 1234, impronta
    cb9c003e55d1), elenco `scripts/coda_5g_stazioni.txt`. Pre-volo: 771 canali, 35.120/200/320
    finestre, store allineato all'asse ERA5; su una finestra di validazione stazioni - ERA5
    -0,94 C, MAE 1,39 C su 60 celle. **In coda**: `scripts/avvia_dopo.ps1` (PID 56068) lancia la
    guardia (-Worker 2 -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_sat_quota40) a replica chiusa;
    giudizio con la regola del 02/11. **La finale da 200 epoche si lancia a prova delle stazioni
    giudicata**, con la ricetta vincente (se vincono le stazioni, `h_6h_5g_finale.yaml` va
    rifatta con `include_stazioni`).
  - Decisione dell'autore (10/11, annotata nel contratto): se le stazioni entrano nel modello
    congelato va bene cosi'; la verifica indipendente al punto di P resta su ARPAV e sui campi neve
    Meteotrentino, GeoSphere, Bolzano, MeteoSvizzera e DWD diventano descrittive (superata il
    14/11: ARPAV entra negli ingressi e tutte le stazioni restano verita', vedi A23).
  - Attesa: guadagno piccolo e locale (66 celle su 104.661, la perdita pesa tutto il dominio): da
    guardare nei giorni 1-2 e nelle Dolomiti.
  - **14/11: respinta** con la regola del 02/11 (`agent/research/2026-11-14_prova_stazioni_esito.md`):
    validazione 2,4047 (+1,21% sulla quota), nessuna metrica migliore su dominio o Dolomiti intere,
    vento sul dominio +0,73% [+0,15; +1,43], Dolomiti t2m +1,14% e neve +2,55%; guadagni locali
    della taglia del rumore fra semi. La finale resta sulla quota senza stazioni.
  - **14/11 pomeriggio, l'autore tiene le stazioni** (aggiunta in coda al resoconto): la frase
    "viste nella maggior parte dell'addestramento" era falsa per le Dolomiti (Bolzano 0,18 degli
    slot d'ingresso in addestramento contro 1,00 in validazione) e la media per cella mescolava
    vette e fondovalle. Correzioni nella finale: una stazione per cella e variabile, la piu'
    vicina alla quota fra quelle attive negli ultimi 30 giorni della rete (`una_per_cella`, store
    `stazioni_ingresso_una_6h.zarr` e `stazioni_ingresso_una_recente.zarr`, 63 stazioni in 61
    celle), e `features.stazioni_spente_addestramento: 0.5`. Lo store della prova resta
    invariato. `aggiorna_stazioni_ingresso.py --config` e `previsione_operativa.py` derivano lo
    store recente dallo storico della config (`store_recente`).
  - Prezzo della regola una per cella (analisi `%TEMP%\dwf_bench\audit_stazioni\regole.py`): 41
    stazioni su 104 escluse (11 chiuse, tutte DWD; 30 attive ma non le piu' vicine alla quota della
    loro cella, di cui 14 di Bolzano nelle Dolomiti). Copertura degli slot di addestramento:
    MeteoSvizzera da 0,86 a 0,65 (in 5 celle su 13 la piu' vicina alla quota e' una stazione del
    2011-2015: Oberriet, Valbella, Arosa, Bivio, Bernina; Oberriet batte Altenrhein per 11 m),
    GeoSphere da 0,92 a 0,81 (Kornat dal 2017). Da qui A23.
- **A23, stazioni come punti** (decisione dell'autore, 14/11 pomeriggio: "non si possono dare
  senza spalmarle su una cella, con coordinate e altezza?").
  - Ogni stazione attiva e' un token (`features.include_stazioni_puntuali`, nessun canale sulla
    griglia): posizione esatta in celle, coseno della latitudine, quota, quota ERA5 della cella,
    scarto, latitudine e longitudine, rete; per i 21 slot t2m alla quota della stazione (senza
    gradiente) e tp6 normalizzati come `t2m` e `tp`, con le disponibilita' (96 numeri). In
    `WindowGistNet` ogni patch guarda le stazioni con un'attenzione che decade con la distanza
    (scala per testa da 1 a ~11 celle) e una chiave nulla; uscita a zero all'inizio, quindi la
    rete parte da quella senza stazioni; parametri ad AdamW (352 mila). Spegnimento casuale per
    stazione in addestramento (0,5). Nessuna stazione esclusa: 93 attive (DWD 40, MeteoSvizzera
    24, Bolzano 21, GeoSphere 8), store `datasets/stazioni_punti_6h.zarr` e
    `stazioni_punti_recente.zarr` (`costruisci_stazioni_ingresso.py --punti`; aggiornamento e
    previsione operativa li gestiscono).
  - Config `configs/h_6h_5g_stazioni_punti40.yaml` (la quota piu' le stazioni puntuali, seme
    1234, 40 epoche col coseno, impronta e02f48e7b05b), elenco `scripts/coda_5g_stazioni_punti.txt`.
    Pre-volo: 687 canali come la quota, 10,56 M parametri, token finiti su dati veri (92/93
    stazioni nelle finestre di validazione), un passaggio in avanti su CPU 5,4 s; impronte delle
    corse precedenti invariate. Lancio a mano con la guardia:
    `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_5g_stazioni_punti.txt -Worker 2 -AttendiXpu -ValutaIfs -Riferimento h_6h_5g_sat_quota40' -WindowStyle Hidden`.
  - Giudizio con la regola del 02/11 contro la quota; il confronto con A22 dice se conta il modo
    di dare le stazioni. Poi la finale (A21.2).
  - **14/11 pomeriggio, fermata nelle statistiche e rifatta con ARPAV** (domanda dell'autore
    "stazioni arpav non ne usiamo? perche' no?"; risposta "se la si ha disponibile anche realtime
    usiamola" e, sulla verifica, "tieni tutto": si confronta la previsione di ieri con i dati di
    oggi, che il modello non ha visto; annotata nel contratto). Cartella della corsa fermata, solo
    il file di blocco: `models\h_6h_5g_stazioni_punti40_scartata_senza_arpav`.
    - Il "no" del 10/11 valeva solo per l'archivio pubblicato (~8,6 giorni di ritardo). ARPAV ha
      anche l'API dei dati in diretta: `api.arpa.veneto.it/REST/v1/meteo_meteogrammi` (elenco con
      `codseqst`, 222 stazioni con temperatura) e `meteo_meteogrammi_tabella?codseqst=` (~2,5 giorni
      a 10 minuti per la temperatura e 5 per la pioggia, ora solare, non validati, ~20 min di
      ritardo il 14/11).
    - Storico: `scarica_stazioni_arpav.py` a 100 km da PDI (prima 60), 4 esportazioni annuali in
      parallelo, anni vuoti saltati (Oderzo 2024), connessioni chiuse ritentate.
    - Tempo reale: `src/dwf/data/arpav_tempo_reale.py` e `scripts/scarica_arpav_tempo_reale.py`
      allungano `datasets/stazioni/arpav/tempo_reale/<codice>.csv` (ore UTC: media dei 10 minuti
      come `TEMP_MED`, pioggia sommata sui 5 minuti solo a ore complete); il supervisore lo lancia
      ogni 6 ore (riavviato alle ~14 UTC), `aggiorna_stazioni_ingresso.py` lo usa per la rete
      `arpav`, `leggi_arpav` lo unisce allo storico (l'orario pubblicato prevale). Da controllare
      quando l'archivio pubblicato arriva al 12/11 (~20/11): `TEMP_MED` contro la media dei 10
      minuti sulle stesse ore.
    - ARPAV e' la quinta rete dei token (97 numeri per stazione). Codice f317be5.
    - Store ricostruiti alle ~15 UTC: 182 stazioni attive (ARPAV 89, DWD 40, MeteoSvizzera 24,
      Bolzano 21, GeoSphere 8; 15 senza dati negli ultimi 30 giorni della rete restano fuori);
      recente fino al 14/11 12 UTC, con temperatura in 171/182 stazioni e pioggia in 151/182.
      Anagrafica ARPAV a 100 km: 93 stazioni; qualche file del 2010 da riprovare (errori HTTP,
      li riprende il download settimanale).
    - Pre-volo (`%TEMP%\dwf_bench\audit_stazioni\prevolo_arpav.py`, lanciato dalla catena
      `catena_arpav.ps1`): impronte delle corse precedenti invariate; A23 resta e02f48e7b05b (la
      config non cambia, cambiano codice e store); 687 canali, token (182, 97) finiti; su 8
      finestre ARPAV ha in media 25,6 stazioni con dati in addestramento (storico dal 2010, piu' lo
      spegnimento casuale) e 89 su 89 in validazione; 10,56 M parametri (353 mila per le
      stazioni), passo in avanti su CPU 4,2 s. Guardia rilanciata dalla catena alle 15:16.
    - **14/11 ~15:30, fermata di nuovo nelle statistiche: tutte le reti** (domanda dell'autore
      "meteo svizzera non ce ne sono anche piu' a ovest?"; scelta "tutte le stazioni di tutte le
      reti"). I raggi erano stati scelti per la verifica a PDI: MeteoSvizzera 24 su 158 (250 km),
      GeoSphere 8 su 481 (60 km), Bolzano 21 su 97 (60 km), ARPAV 89 su 222 (100 km), DWD 40 su
      594 (250 km). Ora gli scaricatori prendono per default tutta la rete per temperatura e
      pioggia orarie; il resto (giornalieri, neve, vento) solo entro il raggio di prima
      (`--raggio-completo-km`). Cartella fermata: `models\h_6h_5g_stazioni_punti40_scartata_poche_stazioni`.
      Costo misurato sulla XPU (`%TEMP%\dwf_bench\audit_stazioni\costo_stazioni_xpu.py`, passo
      avanti+indietro a regime): 182 stazioni 0,91 s e 2,73 GB, 800 1,05 s, 1.550 1,31-1,47 s e
      3,05 GB, quindi epoche piu' lunghe di qualche minuto. `aggiorna_stazioni_ingresso.py` ora
      scarica reti e stazioni in parallelo (182 stazioni in 1,8 min; giornata_p gli da' 20 min).
      Codice 88b57c4; catena `%TEMP%\dwf_bench\audit_stazioni\catena_tutte.ps1` (log
      `catena_tutte.log`): a scarichi finiti store, aggiornamento, pre-volo e guardia.
      Alle 18:10 l'autore aggiunge le stazioni DWD di sola pioggia entro 400 km da PDI (311 su
      1.025; `leggi_dwd(..., solo_pioggia_entro_km=400)` nella costruzione degli store, 88dc5e1):
      ~1.860 stazioni. GeoSphere fermata da un errore 500 (stazione 7610) a 383 su 481: ora
      ritenta i 5xx e salta la stazione che continua a fallire.
      Catena finita alle 20:31 UTC. Lette 1.631 stazioni: GeoSphere 285 (le altre 196 voci
      dell'anagrafica sono gli strumenti singoli dei 191 siti che GeoSphere da' gia' combinati:
      doppioni, esclusi di proposito), DWD 879 (576 con temperatura e 303 di sola pioggia; le
      altre 26 dell'anagrafica non hanno file orari sul server), MeteoSvizzera 158, Bolzano 97,
      ARPAV 212. Senza dati negli ultimi 30 giorni della rete 161, quindi 1.470 attive in 785
      celle (DWD 771, GeoSphere 271, ARPAV 202, MeteoSvizzera 150, Bolzano 76), non le ~1.860
      stimate. Store per stazione 47 min, aggiornamento 3,3 min. Pre-volo: impronte invariate (A23
      e02f48e7b05b), token (1470, 97) finiti; stazioni con un dato nella finestra, media su 8
      finestre, in addestramento DWD 421, GeoSphere 157, MeteoSvizzera 84, ARPAV 57, Bolzano 8 e
      in validazione 769, 267, 149, 202, 75; 10,56 M parametri (353 mila per le stazioni), passo
      in avanti su CPU 5,2 s. Guardia lanciata dalla catena alle 20:31, A23 partita alle 20:33
      (statistiche di normalizzazione da ricalcolare: gli store sono cambiati).
  - **Ora della giornata e stazioni DWD in P** (14/11 sera; decisione dell'autore: "lasciare
    cosi'"). DWD pubblica gli
    orari `recent` una volta al giorno (14/11: temperatura alle 08:40 UTC, pioggia alle 09:05 UTC,
    fino alle 23 UTC del giorno prima) e i 10 minuti `now` solo dalla mezzanotte UTC. Con la
    giornata alle ~08 UTC lo store recente non ha, per le 771 stazioni DWD, la temperatura di ieri
    alle 12 e alle 18 UTC e la pioggia di ieri alle 00, 12 e 18 UTC e di oggi alle 00 UTC; dopo le
    ~09:10 UTC manca solo la pioggia delle 00 UTC di oggi, perche' l'ora 23-24 UTC esce il giorno
    dopo (14/11: 0 stazioni DWD su 771 alle 00 UTC, ~740 negli altri giorni). Le altre reti hanno
    API in diretta. Limite della fonte, non del codice: la giornata resta alle ~08 UTC e il modello
    vede quelle stazioni DWD come senza dato in quegli slot.
  - **16/11, esito: A23 vince di poco** (`agent/research/2026-11-16_prova_stazioni_punti_esito.md`).
    Due cadute per memoria nella prima validazione (14/11 20:33 e 22:27, errore 1455), ripartita
    dalla coda alle 23:46; 40 epoche fino al 16/11 08:16, 48 min a epoca. Migliore all'epoca 38:
    validazione 2,3896 (quota 2,3759, replica 2,3916, A22 2,4047). Con ingressi IFS contro la quota:
    Brier della pioggia nelle Dolomiti -1,27% [-2,43; -0,19], nessuna secondaria oltre l'1%, neve
    non significativa; controllo ERA5 nella stessa direzione senza significativita'. Si ripetono
    con A22 e non con la replica: pioggia in montagna meglio, t2m nelle Dolomiti sopra 1700 m
    peggio (+1,99% contro ERA5). **Decisione dell'autore: finale con le stazioni puntuali**:
    `h_6h_5g_finale.yaml` con `include_stazioni_puntuali` e `stazioni_punti_6h.zarr` al posto di
    una per cella (feature, modello, finestre e variabili identici ad A23; impronta 750c26951e69,
    le altre invariate); guardia di `scripts/coda_5g_finale.txt` lanciata il 16/11 alle 10:18.
  - **16/11 mattina, disco quasi pieno** (segnalato dall'autore): 0,9 GB liberi alle 10:38, di nuovo
    15,6 alle 10:49 senza interventi, quindi spazio preso e reso da un processo di sistema (senza
    diritti di amministratore non si vede quale); il progetto e' cresciuto di ~3-4 GB in due
    giorni. Scelta dell'autore: cancellati i 196 file orari GeoSphere delle sotto-stazioni dei siti
    combinati (1,93 GB, mai letti da `leggi_geosphere`), e `scarica_stazioni_geosphere.py` non li
    scarica piu'. Restano liberabili, se servira': tre cartelle fuori dal progetto da
    rendere solo online (18,1, 8,2 e 2,7 GB); pulizia di sistema da amministratore.
  - **18/11 sera, finale all'epoca 58**: migliore l'epoca 45 (validazione 2,3579, contro 2,3759 della
    quota e 2,3896 di A23), poi eccesso di adattamento (2,3985 all'epoca 58) col passo gia' dimezzato
    4 volte; arresto previsto dopo l'epoca 75 (~19/11 a mezzogiorno). La corsa tiene i pesi solo
    delle ultime 5 epoche: una media attorno alla 45 non si puo' fare. **Decisione dell'autore: in P
    prevede la finale da sola**, salvo sua diversa indicazione; l'insieme (media di finale, A23, quota
    e replica) si valuta solo per curiosita', descrittivo, contro la finale con ingressi IFS:
    `%TEMP%\dwf_bench\insieme\valuta_insieme.py`, lanciato da `aspetta_e_valuta.ps1` (nascosto) quando
    finale, sue valutazioni e verifica A10 sono finite e la memoria impegnata e' sotto l'80%;
    risultati in `%TEMP%\dwf_bench\insieme\insieme.log`.
- **10/11 pomeriggio, ingressi in tempo reale** (controllo chiesto dall'autore). Tutti i campi
  d'ingresso escono in tempo reale; tre archivi erano fermi perche' li aggiorna solo
  `giornata_p.ps1`, che non gira prima di P.

  | ingresso | fonte in esercizio | ultimo dato al 10/11 12:45 UTC | aggiornato da |
  |---|---|---|---|
  | 13 campi IFS (t2m ... q700) | analisi ECMWF open data | 10/11 00 UTC (13 h) | supervisore, ogni 6 h |
  | 5 campi in quota | le stesse analisi | 03/11 18 UTC, recuperati dal piu' recente (le 06 UTC del 10/11 scaricate alle 12:54) | `giornata_p.ps1`; dal 10/11 anche il supervisore ogni 6 h |
  | IMERG Late | NASA | 09/11 18 UTC (19 h, normale) | supervisore, ogni 6 h |
  | nuvole Meteosat | EUMETSAT CLM | 03/11 06 UTC, in recupero | `giornata_p.ps1` |
  | neve da satellite | NSIDC VJ110C1 | 02/11, in recupero | `giornata_p.ps1` |
  | campi fissi, sole, calendario | calcolati | sempre | - |

  Recupero e previsione di prova della quota (emissione 10/11 00 UTC) in
  `%TEMP%\dwf_bench\tempo_reale\recupero_ingressi.ps1`: la previsione parte sotto l'84% di memoria
  impegnata. `giornata_p.ps1` ora aspetta un download in quota gia' in corso (stesso manifest).
  `controlla_archivi.py` non guarda ancora nuvole, neve e stazioni.
- **A10 (10/11 pomeriggio).** Su richiesta dell'autore niente attese di memoria: dalle 14:28 la
  catena `%TEMP%\dwf_bench\tempo_reale\catena_subito.ps1` (log `catena_subito.log`, esiti
  `<passo>.out` accanto) fa, un passo alla volta, la verifica della ricetta in quota contro i campi
  neve con ingressi IFS e ERA5, il campione intero della prova delle stazioni, il recupero di nuvole
  e neve, il recupero dei campi in quota e la previsione di prova della quota (emissione 10/11 00
  UTC). **Verifica sul modello finale gia' in coda**: `scripts/verifica_neve_dopo.ps1 -Dopo
  h_6h_5g_finale -Config configs\h_6h_5g_finale.yaml` (PID 55132) aspetta che la finale sia finita
  e che non restino code, addestramenti o valutazioni, poi scrive
  `%TEMP%\dwf_bench\verifica_neve_h_6h_5g_finale_{ifs,era5}.log`. Regola gia' fissata
  (contratto, 02/11): la correzione entra solo se migliora la verifica contro i campi sulla
  validazione con le regole della sezione 5 (primaria BSS a 1 e 10 mm). Uscita pronta e spenta:
  `previsione_operativa.py --correzione-neve datasets\stazioni\meteotrentino\correzione_neve.json`
  aggiunge al punto la SWE di 24 h e le probabilita' per soglia riportate all'osservato con la
  fascia della quota reale (PDI, 951 m: 700-1200 m), senza toccare i valori del modello. Si accende
  in `giornata_p.ps1` solo se A10 passa sul modello finale. Se la finale cambia nome (per esempio
  con le stazioni), rilanciare `verifica_neve_dopo.ps1` col nome nuovo.
- **Memoria (10/11 pomeriggio):** con la replica in addestramento la memoria impegnata sta fra 86 e
  91%; VS Code tiene 15,6 GB privati in 33 processi e un altro programma 5,2 GB. L'autore riavvia VS
  Code; le catene sopra e `avvia_dopo.ps1` sono processi staccati (`Start-Process`): dopo il
  riavvio controllare che siano vivi (`supervisore.ps1`, `avvia_dopo.ps1`, `verifica_neve_dopo.ps1`,
  `catena_subito.ps1` nelle righe di comando dei processi).
- **10/11, audit prima della replica** (nessuna corsa lanciata).
  - Test completi: 1.681, 1.679 passati, 2 saltati, nessun fallito. `ruff` segnala solo errori
    preesistenti (righe lunghe, ordine di import e di `__all__`), quasi tutti in `agent/`, nei
    notebook e in `fusione_satellite`.
  - Disco C: 15 GB liberi. Il file di paging, gestito dal sistema, e' cresciuto a 58 GB durante la
    prova in quota (dopo il riavvio del 05/11 il limite era ~68 GB, ora 89). IMERG recente era fermo
    dall'08/11 21:02 (soglia 30 GB); in P si sarebbero fermati anche i campi in quota e la neve
    satellitare (soglia 20 GB). Decisione dell'autore: soglia a 8 GB per i soli aggiornamenti
    incrementali (IMERG nel supervisore, quota e neve in `giornata_p.ps1`). Supervisore riavviato
    alle 10:20: IMERG ripartito. Verso le 11, con la replica partita, liberati 7,9 GB (disco a 23 GB;
    decisione dell'autore): stato di ripresa (`latest/*.npz`) e pesi delle ultime 5 epoche
    (`epoche/`) delle prove giudicate, vecchio `.venv`, `differenze_ifs_era5.zarr` della prova B, cache
    del confronto VIIRS. Restano pesi migliori, storia, metadati e valutazioni; quadro e code leggono
    solo `latest/metadata.json`. Escluse la replica, la prova in quota e le corse sospese H5 e G2.
    Le prove ripulite non si possono piu' riprendere ne' estendere (`--estendi-da`). Il resto del
    disco e' fuori dal progetto: due cartelle da 34,6 GB (+~0,7 GB al giorno)
    e 9,4 GB.
  - Memoria impegnata senza addestramento: 67 di 89 GB (75%). VS Code 21,9 GB privati in 34
    processi, altri programmi 11,8. Con un addestramento (+20-25 GB)
    si torna al limite e il file di paging ricresce sul disco quasi pieno: prima della replica
    riavviare VS Code e chiudere cio' che non serve.
  - Archivio IFS dei campi in quota fermo al 03/11 18 UTC (il download e' solo in
    `giornata_p.ps1`). Prima della prova a secco si recupera dal piu' recente con
    `scarica_campi_quota_ifs.py --incrementale --min-libero-gb 8` (0,4 h a giro).
  - Quadro: replica e finale nel programma, con le loro code; il quadro aperto va riavviato per
    vederle.
- **Robustezza** (03/11).
  - `coda_prove.ps1` conta come cadute per memoria anche `OUT_OF_HOST_MEMORY`, `out of memory` e
    `built for 1 devices`: prima facevano abbandonare base e satellite.
  - Fissa `OPENBLAS_NUM_THREADS=1`: numpy impegnava circa 0,7 GB per processo.
  - Fermando a mano un addestramento vanno fermati anche i suoi worker, che restano orfani
    (4,6 GB il 03/11).
  - Addestramento piu' leggero a numeri identici (0da2377, 03/11 notte): un batch pronto per worker
    invece di due e cache del lettore a una finestra quando nessuna finestra si rilegge. Prova su
    sat40: 8 batch di train e 3 di validazione identici bit per bit, picco di memoria impegnata da
    6,2 a 3,9 GB. Worker, batch, configurazioni e impronte invariati.
  - 05/11: sat40 (epoca 35) ed E (epoca 4) cadute 4 volte per `PermissionError` su chunk di
    `era5_slots_g_6h.zarr`, tutti collegati da hard link allo store in quota che OneDrive sta
    caricando (79 GB in coda). Le letture bloccate ora si ripetono fino a ~1 min (b76717d); la base,
    partita fuori ordine, fermata. Ordine ripristinato: sat40 riprende, poi E, poi la base.
  - 05/11 pomeriggio, XPU: ~100% in addestramento, ~30% in validazione (letta nel processo
    principale, ~7-10 min a epoca). Dalla prossima corsa la validazione usa 2 operai persistenti
    (~1,5 GB) e normalizzazione, log1p, conversione d'unita' e frazione nuvolosa non creano piu'
    temporanei a campo intero: 6 batch di train e 6 di validazione reali identici bit per bit.
    XPU ancora ferma: statistiche ricalcolate a ogni avvio dopo un aggiornamento IMERG (25-50 min)
    e valutazione IFS sulla CPU fra una corsa e l'altra.
- **RAM.** Il PC ha 31,4 GB. Senza addestramento la memoria impegnata era al 90%:
  VS Code acceso dal 21/10, explorer 7 GB, altri programmi 12,7 GB. Il 03/11 base e
  satellite sono state abbandonate dopo 6 o piu' cadute di fila all'avvio.
- **Calendario** (se la RAM regge):
  - satellite verso il 05/11, E verso il 06/11, base verso l'08/11, quota verso il 10/11, poi la
    scelta;
  - replica da 40 epoche verso il 12/11; finale da 200 epoche (a mano) fra il 15 e il 19/11;
  - A10, S0, prova a secco e congelamento verso il 22-25/11;
  - R sul fold 82 dopo il congelamento.
- **Resta da fare prima del 30/11** (10/11 pomeriggio, sostituisce la lista sopra):
  1. replica (in corso dalle 10:47, ~35 h) e suo giudizio contro la prova in quota; fatto il 14/11;
  2. prova delle stazioni (A22): parte da sola a replica chiusa (~37 h con statistiche e
     valutazioni), giudizio contro la prova in quota; respinta il 14/11;
  3. prova delle stazioni come punti (A23, ~2 giorni), poi la corsa finale (a mano con la
     guardia) con la quota piu' le stazioni nella rappresentazione scelta, al piu' 200 epoche col
     passo sul plateau (A21.2);
  4. A10 (verifica in coda) e S0 sul modello finale;
  5. pianificazione quotidiana di `giornata_p.ps1` (oggi solo a mano) e prova a secco con la base
     come rete di sicurezza (ingressi in tempo reale recuperati il 10/11);
  6. commit di congelamento.

IMERG completo dal 15/10 02:58; raccolte IFS e stazioni vive (supervisore). Documentazione:
[docs/WINDOWGIST.md](../docs/WINDOWGIST.md), [docs/OPERATIVITA.md](../docs/OPERATIVITA.md),
[docs/SCRIPT.md](../docs/SCRIPT.md), README. Il 13/10 e il 14/10 VS Code ha risalvato copie
vecchie di `todo.md` e `losses.py` (copie in `%TEMP%\dwf_bench\*_stale_*`): ripristinati da
git; controllare `git status` a ogni ripresa.

**Un solo comando per tutto (dal 14/10), lanciabile subito e dopo ogni riavvio:**
`cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\supervisore.ps1`.
Ogni 5 minuti: riavvia le raccolte 24/7 se cadute (analisi IFS, step IFS fino a +168 h),
riesegue Meteotrentino ogni 24 h, il tempo reale ARPAV ogni 6 h (dal 14/11) e
ARPAV/MeteoSvizzera/DWD/GeoSphere/Bolzano ogni 7 giorni
(successo registrato solo con uscita 0), completa il download IMERG e **solo a IMERG finito**
lancia la coda delle prove A12 (`scripts/coda_prove.ps1`: T0 -> T1 -> T2 -> T3, ~22 h
l'una; finite saltate, interrotte riprese, 2 fallimenti = abbandonata). Ogni 30 minuti
stampa lo stato (raccolte, IMERG, ultima epoca, ultimi successi). Un secondo supervisore
non parte; i lavori sono staccati e restano vivi se si chiude il terminale. Log in
`%TEMP%\dwf_bench\*.log` (coda: `coda_prove.log`), stato in `%TEMP%\dwf_bench\supervisore`.
Con `-InstallaAvvioAutomatico` (una volta) parte da solo a ogni accesso a Windows.
Provato il 14/10 con `-UnGiro`: raccolte vive riconosciute, lavori periodici partiti.
**Mentre la coda gira, niente modifiche a `src/dwf` nei ~30 min dopo ogni riga `== <prova>`
in `coda_prove.log`**, e ogni modifica deve lasciare invariato il comportamento a opzioni
spente: le prove successive caricano il codice nuovo.

| Processo | Stato | Dove guardare |
|---|---|---|
| Download IMERG Late 2002-oggi (passo 1.12) | il 13/10 alle 09:56 morto per un timeout del catalogo NASA (CMR) a 2016-01 (24 slot falliti, si ritentano); ora `scarica_imerg.py` ritenta il catalogo 5 volte. Riavviato con lo stesso `--to 2026-10-10`, ~12 min per mese: il 14/10 a 2021-10, fine ~15/10 mattina. Lo store non si estende ancora (A7) | `%TEMP%\dwf_bench\imerg_completo_3.log`, `datasets/imerg_late_6h.zarr` |
| Raccolta analisi IFS | continua (riavviata il 13/10 alle 18:53 dopo il riavvio del PC; archivio completo fino alle 06 UTC del 13/10) | `%TEMP%\dwf_bench\raccogli_operativo.out.log`, `datasets/operational_archive/` |
| Stazioni ARPAV (orari dal 2010, dal piu' recente) | completate (2010-2026); dal 14/11 a 100 km, tempo reale ogni 6 h | `%TEMP%\dwf_bench\stazioni_arpav.log` (100 km: `stazioni_arpav_100km.log`; tempo reale: `arpav_tempo_reale.log`), `datasets/stazioni/arpav/` |
| Stazioni Bolzano (10 min dal 06/2021) | completate, anagrafica scritta | `%TEMP%\dwf_bench\stazioni_bolzano.log`, `datasets/stazioni/bolzano/` |
| Stazioni MeteoSvizzera e DWD | completate | `datasets/stazioni/meteoswiss/`, `datasets/stazioni/dwd/` |
| Valutazione ingressi ERA5 / IFS / IFS corretto (passo 5.2) | fatta: correzione attiva | `agent/research/2026-10-11_sfide_e_stato.md` |
| XPU | coda: T0 finita (val 2,9156); T3 scartata il 18/10; poi T1 dall'epoca 0, T2 dall'epoca 1, F0-F2 | `%TEMP%\dwf_bench\coda_prove.log` |
| Raccolta step di previsione IFS (riferimento) | avviata il 12/10, corse 00/12; dal 13/10 18:53 **fino a +168 h** (A8; prima +72 h), ~200 MB al giorno | `%TEMP%\dwf_bench\raccogli_step_ifs.out.log`, `datasets/operational_forecast_steps/` |
| Meteotrentino (D3) | raccolte il 12/10 e il 13/10 sera (stazioni 168 h, giornalieri, rilievi neve dal 2003, elenco dei campi); lettore e confronto con ERA5 fatti (A10); rieseguire almeno ogni 6 giorni (**prossima entro il 19/10**) | `datasets/stazioni/meteotrentino/` |

Spazio libero su C: ~108 GB. Store ERA5: `era5_slots_g_6h.zarr` (quello in uso, 2002-01 ->
11/08/2026) e `era5_slots_g_4slot.zarr`: condividono 88,6 GB con hard link (solo 5,5 e 4,1 GB
propri), quindi cancellare il 4slot libera ~4 GB e rompe `aggiorna_accumulo_6h.py`, che lo usa
come sorgente per estendere lo store a 6 h. **Tenerli entrambi** (decisione 12/10), come
`raw_meteosat_clm_full` (13 GB, serve alle nuvole da satellite di D4). Modello di riferimento: `h_6h_base` (H9 + sole, accumuli a 6 h,
senza `tp`/`sf` in ingresso), val 1,0350.

## Prossimi passi (ordine deciso l'11/10, riordinato in fasi l'11/10 sera)

Ogni passo rimanda alla sezione di dettaglio. Report del periodo:
`agent/research/2026-10-11_sfide_e_stato.md` (tutte le sfide e come sono state affrontate) e
`agent/research/2026-10-11_neve_soglie.md` (diagnosi e piano per la neve a 10/20 mm).
Vincolo di calendario: il contratto (sezione 6) fissa la verifica prospettica P sul periodo
**01/11/2026-30/04/2027**; per D5 il congelamento slitta al massimo al 30/11 (P dal 01/12);
oltre, P si sposta all'inverno 2027-28 senza toccare R.

**Decisioni dell'autore (11/10):**

- D1. P parte il 01/11/2026 col miglior modello disponibile al 31/10, poi congelato fino al
  30/04/2027 (**spostato da D7: P dal 01/12/2026, congelamento al 30/11**). Raffinamento al
  punto fuori da P. (IMERG e 7 giorni: superato da D5.)
- D2. Esercizio avviato a mano, nessuna automazione. Vale la regola del congelamento qui sotto.
- D3. Meteotrentino incluso (escluso e reintegrato il 12/10). Licenza CC BY (pagina OpenData
  di meteotrentino.it). `scripts/scarica_meteotrentino.py`, senza chiave: ultime 168 h delle
  stazioni attive entro 120 km, aggregati giornalieri e **rilievi manuali dei campi neve per
  giorno dal 2003** (neve fresca HN in cm, densita' `rho`): unica neve fresca osservata vicino
  alle Dolomiti, anche per R. Rieseguire almeno ogni 6 giorni. Lo storico completo delle
  stazioni si scarica a mano senza chiave da `storico.meteotrentino.it`; via servizio
  (`GetSmetData`) serve una chiave, da chiedere a meteotrentino@provincia.tn.it (procedura
  non pubblicata).
- D4 (12/10). **Ingressi = analisi IFS + osservazioni dirette.** L'analisi e' la stima
  dello stato attuale da milioni di osservazioni assimilate (lo stesso tipo di dato di ERA5,
  su cui H e' addestrato); resta la base. Si aggiungono osservazioni non filtrate da un
  modello: pioggia IMERG subito (A7); poi nuvole da satellite e stazioni (fase B, latenza in
  tempo reale da verificare). Modelli solo da osservazioni grezze (Aardvark, GraphDOP):
  ricerca a lungo termine.
- D5 (12/10). **IMERG in ingresso e orizzonte a 7 giorni per tutte le variabili entrano in
  P.** Obiettivo congelamento 31/10; al piu' tardi 30/11 con P dal 01/12/2026 (in ottobre
  niente nevicate importanti sotto i 2000 m). Sul dominio attuale (fino a 40 W) i giorni
  5-7 saranno limitati: l'allargamento (9.2) resta fuori da P.
- D6 (14/10). **Solo ingressi che esisteranno davvero in esercizio.** Nessun canale
  d'ingresso puo' venire da una fonte che in tempo reale non c'e'. Verificato il 14/10:
  i 13 campi dinamici d'ingresso (t2m d2m msl sp u10 v10 tcc sd tcwv z500 t500 t850 q700)
  sono tutti nelle analisi IFS open data dal 21/11/2025 (`era5_slots_ifs_oper.zarr`);
  `tp`/`sf` sono gia' esclusi dagli ingressi (le analisi non li hanno); la pioggia
  osservata e' IMERG Late, con la latenza vera simulata; i campi statici (orografia,
  terra/mare, vegetazione) sono costanti e restano quelli ERA5, come nella previsione
  operativa. ERA5 resta la fonte **storica** degli stessi parametri (24 anni contro 11
  mesi di IFS) e il bersaglio; lo scarto di distribuzione ERA5 -> IFS si chiude con la
  correzione A1 e la rifinitura A11 sugli ingressi IFS veri. Ogni nuovo ingresso (nuvole
  da satellite, stazioni) entra solo se ha una sorgente in tempo reale verificata.
- D7 (14/10). **Calendario per i crediti dell'assistente:** a fine ottobre l'autore finisce
  i crediti; la corsa finale e le decisioni slittano ai primi di novembre. **Congelamento
  al 30/11, P dal 01/12/2026 al 30/04/2027** (ricaduta prevista da D5). In ottobre la XPU
  lavora da sola con la coda delle prove (`scripts/coda_prove.ps1`); i crediti si
  spendono solo per scrivere il codice che serve in novembre.

**Regola del congelamento:** le previsioni di P si possono calcolare anche in ritardo,
purche' (a) i dati di partenza IFS di ogni giorno siano archiviati (il portale ECMWF li tiene
pochi giorni, ma il mirror AWS conserva lo storico: il backfill dal 21/11/2025 e' riuscito
1212/1212 il 10/10, quindi un buco si recupera finche' AWS li tiene), e per D5 anche lo
slot IMERG; (b) entro la data di congelamento (31/10, al piu' tardi 30/11) un commit con data registri l'impronta SHA-256 dei pesi del modello, della correzione
IFS e il commit del codice di previsione; (c) da quel momento modello, correzione e codice di
previsione non cambiano. Un giorno saltato si ricalcola dopo e non conta come mancante, se i
suoi dati di partenza sono nell'archivio. Tutto cio' che cambia l'uscita del modello (loss,
teste, ottimizzatore, fine-tuning, correzioni statistiche) entra in P solo se fatto prima.

### Fase A: entro il 30/11 (D7; modello da congelare e raccolta)

1. [x] **Correzione degli ingressi IFS (5.2)** (11/10): scarto medio per variabile, ora e
   cella, stimato fuori validazione; MAE di T sulle Dolomiti 1,80 -> 1,56 C (ERA5 1,29),
   dominio 1,21 -> 1,14. Attiva di default nella previsione operativa. Il residuo (varianza o
   fine-tuning sulle analisi IFS) entra in P solo se fatto e validato entro il congelamento (30/11, D7; piano in A11).
2. [x] **Muon per testa adottato** (12/10): `h_6h_muon_testa` val 0,7932 contro 1,0350.
   Valutazione per quota appaiata (`%TEMP%\dwf_bench\valuta_muon_testa.out.log`): sul
   dominio T -5,8% [-6,1; -5,4], vento -5,3%, Brier pioggia -4,9%, quantita' pioggia -2,9%,
   nuvole -2,5%, frazione neve -6,8%, tutti con intervallo sotto zero; sulle Dolomiti T -5,9%,
   pioggia -5,2%, vento -3,6%, frazione neve e nuvole neutre (intervallo a cavallo di zero,
   peggior caso puntuale +0,8% a 700-1200 m, entro il limite dell'1%). Neve 24 h Dolomiti:
   10 mm POD 0,195 -> 0,264, SEDI 0,583 -> 0,640; 20 mm POD 0,002 -> 0,019 (resta il
   problema delle teste per soglia). **Muon e' la ricetta**: tutte le corse successive
   partono da li'.
3. **Teste per soglia della neve (7.1)**, la loss per la neve, addestrate direttamente sulla
   ricetta Muon. Prima, senza riaddestrare, soglie di decisione calibrate sulla SWE attesa
   (S0 di `agent/research/2026-10-11_neve_soglie.md`) come riferimento; poi uscite dirette
   per la probabilita' di SWE fresca >= 1/10/20 mm sui giorni +24 h e +48 h, bersaglio da `sf`
   ERA5. Criterio: POD/SEDI a 10 e 20 mm molto sopra la baseline (oggi 0,20 e ~0 sulle
   Dolomiti), Brier e affidabilita' a posto, nessun peggioramento > 1% delle altre metriche.
   **Codice fatto il 12/10** (commit 13f5641): `targets.sf.soglie_24h_mm`, peso
   `loss.weights.snow_thresholds`, una testa per soglia con BCE semplice (probabilita'
   calibrate per Brier/BSS), bersaglio = SWE delle 24 h che finiscono a ogni scadenza da +24 h;
   decodifica "teste" in `valuta_per_quota.py`. Config `configs/h_6h_muon_soglie.yaml`
   verificata lanciabile (epoche da fissare dopo A4). Prova su una finestra reale: frequenze
   di superamento 0,107 / 0,0030 / 0,0002 a 1/10/20 mm, BCE iniziale 0,693 per testa.
   S0 (soglie di decisione a frequenza uguale): `scripts/calibra_soglie_neve.py`.
   **S0 fatto il 12/10 su `h_6h_muon_testa`** (taratura sulla prima meta' delle 211 finestre,
   giudizio sulla seconda, 2 giorni di distacco; JSON in
   `models/h_6h_muon_testa/fold_94/soglie_neve_calibrate_val.json`). La SWE attesa sottostima
   i giorni forti di circa 1,6-1,8 volte: soglie tarate ~5,8 mm per 10 e ~11 mm per 20 sulle
   Dolomiti (dominio ~6,4 e ~12). Campi controllati: su tutte le finestre riproducono
   esattamente la valutazione per quota (Dolomiti 10 mm POD 0,264, SEDI 0,640). Dolomiti 10 mm: POD 0,40 -> 0,75, SEDI 0,73 -> 0,88, ma bias 0,50 -> 1,31;
   20 mm: POD 0,04 -> 0,55, SEDI 0,48 -> 0,79, bias 0,06 -> 2,65 (196 celle-giorno, pochi
   episodi: la frequenza cambia fra le due meta'). Dominio 10 mm: SEDI 0,70 -> 0,79 con bias
   0,94. E' il riferimento che le teste devono battere; una soglia tarata nel prodotto
   operativo cambia l'uscita, quindi va decisa entro il congelamento (A6).
4. [x] **Numero di epoche** (14/10): `h_6h_muon_60` finita, **val 0,7086 all'epoca 59**
   (Muon a 40 epoche: 0,7932; -10,7%), migliore sempre all'ultima epoca: l'arresto anticipato
   (pazienza 4) non e' mai scattato. Con il programma del passo coseno la loss scende fino in
   fondo perche' il passo va a zero all'ultima epoca: l'arresto anticipato puo' solo
   accorciare, il numero di epoche resta una scelta. Valutazione per quota appaiata contro
   `h_6h_muon_testa` (`%TEMP%\dwf_bench\valuta_muon_60.out.log`, 211 finestre): sul
   dominio T -2,1% [-2,5; -1,8], vento -2,0%, Brier pioggia -1,7%, quantita' -1,1%, nuvole
   -1,1%, frazione neve neutra; sulle Dolomiti vento -3,2%, Brier pioggia -2,8%, nuvole
   -1,2%, T -0,9% [-1,9; +0,0]; unico peggioramento la frazione neve sopra 1700 m +4,1%
   [+0,0; +8,6] (e +1,9% sotto 700 m), compensata a 700-1200 m (-5,4%). Da tenere d'occhio
   nella corsa finale.
   **27/10: conclusione da rileggere**: dopo la ripresa all'epoca 2 `h_6h_muon_60` ha
   addestrato a passo fisso 2e-4 (difetto dell'ottimizzatore, corretto in afba72d), quindi il
   -10,7% confronta 58 epoche a passo costante con un coseno da 40, non 60 contro 40 epoche.
   - [x] raccolta continua delle analisi IFS (`raccogli_operativo.py`, riparte dalla stessa
     data dopo un riavvio; buchi recuperabili dal mirror AWS);
   - [x] raccolta degli step di previsione IFS (`datasets/operational_forecast_steps/`, corse
     00 e 12, solo `t2m tcc u10 v10 tp sf`; +6...+72 h dal 12/10, **+6...+168 h dal 13/10**,
     ~200 MB al giorno, ~36 GB per l'inverno);
   - [x] previsione operativa con archivio delle uscite (nuvolosita' e vento dall'11/10);
   - [~] controllo giornaliero dei buchi nell'archivio IFS (script che elenca slot mancanti
     e li richiede al mirror AWS) e dei processi vivi dopo ogni riavvio del PC (13/10: il
     riavvio delle 18:08 li ha fermati tutti); `scripts/controlla_archivi.py` (02/11);
   - [x] probabilita' delle teste per soglia in `predict.Forecast`
     (`snow_threshold_probability`, NaN prima di +24 h) e in `previsione_operativa.py`
     (colonne `p_neve24_ge_*mm` e riepilogo per giorno) (16/10);
   - [x] previsione operativa a 7 giorni con IMERG (16/10): provata su T0 con le analisi
     fino al 16/10 00 UTC, 28 scadenze e teste per soglia; **IMERG presente in 0/21 slot**
     perche' lo store finiva al 10/10: serve l'aggiornamento ogni 6 h del supervisore (che
     va riavviato una volta, A11.5). Le probabilita' di soglia al punto sono quelle della
     cella (quota griglia 1484 m), non corrette per la quota reale;
   - stazioni: ARPAV, Bolzano, GeoSphere, MeteoSvizzera e DWD tengono lo storico online e si
     scaricano a posteriori; **Meteotrentino va raccolto almeno ogni 6 giorni** (D3, A10).
6. **Congelamento:** scelta del modello sulla validazione (D1), commit con le impronte della
   regola (b), prova a secco della routine quotidiana. Da qui la ricetta e' anche quella del
   modello di verifica R (fase B). Lista di controllo, in ordine:
   - [~] **aggiornare il contratto** con le metriche per giorno di scadenza 1-7, la neve a
     72 h (>= 30 mm) e la verifica contro i campi neve Meteotrentino (pre-registrazione: le
     metriche si fissano prima di vedere P); bozza nell'annotazione del 02/11 del contratto;
   - [~] decidere se il prodotto usa soglie di decisione tarate (S0) o le teste (A3), e se
     applica una correzione ERA5 -> neve osservata (A10): entrambe cambiano l'uscita. Teste
     (02/11, S0 solo diagnostica); A10 stimata, si decide sulla validazione;
   - [ ] commit con data: SHA-256 dei pesi, della correzione IFS e commit del codice;
   - [ ] prova a secco: una giornata intera dalla raccolta alla tabella al punto
     (`scripts/giornata_p.ps1`, 02/11);
   - [ ] rete di sicurezza: congelare anche `h_6h_muon_testa` (o la corsa con le teste) e
     farla girare ogni giorno accanto al modello di P (pochi secondi): dice se IMERG e 7
     giorni hanno aiutato anche in prospettiva (`giornata_p.ps1 -ConfigSicurezza`).
7. **IMERG in ingresso (D5, passo 4.2):** criterio: recuperare la perdita misurata senza
   pioggia (neve Dolomiti +3,1%) senza peggiorare il resto oltre i limiti del contratto.
   - [x] download 2002 -> 10/10/2026 completo (15/10 02:58); controllo di slot NaN, errori
     del manifest e totali mensili contro ERA5 ancora da fare;
   - [x] store estendibile (16/10): `scarica_imerg.py` allunga l'asse del tempo se `--to` e'
     oltre la fine (stesso `--from`), test `tests/test_scarica_imerg_store.py`; il
     supervisore lo lancia ogni 6 h fino a oggi ("IMERG recente");
   - [x] ingresso nel dataset (14/10, commit aa5e977): `features.include_imerg` (spento di
     default, tolto da `provenienza` se spento: impronte vecchie invariate), store
     `imerg_store`, lettura per slot accanto a ERA5 con controllo di allineamento, canali
     `tp_imerg_t-*` (trasformazione di `tp`) e `tp_imerg_disp_t-*` (0/1, non normalizzati);
     NaN = valore 0 e disponibilita' 0;
   - [x] latenza in addestramento: IMERG Late esce ~15 h dopo, le analisi ~6-11 h, quindi
     all'emissione mancano di solito gli ultimi 2 slot IMERG, a volte 3: in addestramento
     si mascherano a caso gli ultimi 1-3 slot (`imerg_mascherati_addestramento`), in
     validazione sempre 2 (`imerg_mascherati_valutazione`); gli script che costruiscono il
     tensore senza il dataset (previsione, valutazioni dirette) oggi non mascherano: da
     sistemare col lettore in tempo reale;
   - [x] statistiche di normalizzazione: `tp_imerg` entra nella chiave della cache solo se
     attivo (~25-50 min di CPU al primo calcolo);
   - [x] lettore in tempo reale per la previsione operativa (16/10): `imerg_per_istanti` legge
     lo store agli istanti della finestra IFS (NaN se non ancora pubblicato) e
     `predict_window` maschera gli ultimi 2 slot come in validazione;
   - [x] latenza reale misurata (25/10): alle 11:49 UTC l'ultimo slot pubblicato era quello
     delle 18 UTC del giorno prima (2-3 slot mancanti, coerente con [1, 3]); il ritardo di
     ~42 h del 15-16/10 era un episodio del catalogo NASA. Prova su T0: con 6 slot mascherati
     invece di 2 la validazione peggiora solo dello 0,1%. Mascheratura della finale invariata;
   - [x] controllo dello store (25/10, `%TEMP%\dwf_bench\qualita_imerg.py`): 0 slot vuoti e
     29 parziali su 35.956 fino all'11/08/2026; rapporto mensile IMERG/ERA5 mediana 0,97
     (0,61-1,27, per anno 0,92-1,03): nessun mese con unita' o scarichi sbagliati; finestre
     allineate (correlazione con ERA5 massima a sfasamento 0: 0,68 contro 0,35-0,38 a +-1);
   - [x] test: forma dei canali, maschera e NaN, trasformazione, impronta invariata.
8. **Orizzonte a 7 giorni (D5, passo 9.1):** 28 slot di uscita (+6...+168 h) per tutte le
   variabili. Codice che dipende da `output_slots`: `config`, `slots`, `data/dataset`,
   `data/features`, `models/heads`, `models/losses`, `train`, `evaluate`, `predict` e gli
   script di valutazione.
   - [x] finestre 21+28 (14/10, config di prova): fold 94 train 35.112 (da 35.131),
     validazione 192 (da 211), test 312; `verifica_campagna.py` lanciabile senza modifiche
     al codice: dataset, teste e loss accettano gia' 28 slot;
   - [x] tempo per passo sulla XPU (14/10, dati sintetici, ricetta con le teste): 0,73 s a
     28 slot contro 0,62 s a 9 (+18%), nessun problema di memoria; resta da misurare la RAM
     dei campioni reali con 4 worker;
   - [ ] teste e loss: uscite per 28 slot, pesi per scadenza uniformi; teste per soglia gia'
     valide da +24 h; neve a 72 h (>= 30 mm) dalla somma dei giorni nella prima corsa,
     testa dedicata solo se serve;
   - [ ] valutazione per giorno 1-7 (`valuta_per_quota.py`, `neve24`): neve per giorno, 72 h,
     persistenza e climatologia; confronti appaiati coi vecchi modelli solo sulle prime 9
     scadenze e sulle stesse finestre; S0 ritarato per giorno;
   - [ ] previsione operativa a 7 giorni e confronto con gli step IFS (raccolti a +168 h
     dal 13/10).
9. **Corsa finale combinata** `h_6h_finale`: Muon + teste per soglia + IMERG + 7 giorni
   + le migliorie che vincono in A12, poi rifinitura A11. **Le 150 epoche si spendono una
   volta sola, sul modello finale prima dell'esercizio** (autore, 14/10): tutte le prove
   prima sono a 40 epoche (A12).
   - [x] epoche: **150** (decisione dell'autore 14/10: la loss smettera' di scendere da
     sola, niente limiti bassi); ~41-45 min per epoca a 28 slot, quindi ~4,5-5 giorni.
     Pazienza dell'arresto anticipato **25** (autore, 25/10; era 8). Config
     `configs/h_6h_finale.yaml` = T0 con 150 epoche e pazienza 25 (MUDD, XSA, LayerScale
     spenti): 547 canali, 9.921.865 parametri;
   - [x] `verifica_campagna.py` lanciabile (25/10, impronta 844c0805f6f3); la ricetta e' girata
     intera in T0, quindi la prova breve sulla XPU non serve;
   - [~] corsa partita il 25/10 alle 13:58 (`registro/20261025_135859_38600_train_model.log`),
     ~41-47 min per epoca: fine ~30/10, prima se scatta la pazienza;
   - [ ] valutazione: prime 54 h contro `h_6h_muon_testa` con i limiti del contratto, giorni
     3-7 contro persistenza, climatologia e IFS, neve contro ERA5 e contro i campi neve
     Meteotrentino (A10);
   - corse separate (solo teste, solo IMERG) solo se la XPU resta libera: servono a capire,
     non a congelare.
10. **Neve osservata Meteotrentino (D3)** per verificare l'obiettivo 1 su neve vera.
   - [x] raccolta (`scripts/scarica_meteotrentino.py`; dal 13/10 salva anche l'elenco dei
     campi in `neve/campi.json`; ultima raccolta 13/10 sera, prossima entro il 19/10);
   - [x] lettore `src/dwf/data/meteotrentino.py` (13/10, test in `tests/test_meteotrentino.py`):
     codici AINEVA verificati contro il servizio "pulito" dell'ente (`8xx` = xx cm con
     pioggia, `999`/`899` = tracce, `///` = non osservato); acqua equivalente = HN x densita',
     densita' misurata nel 42% dei giorni con neve, altrove 100 kg/m3 dichiarati
     (`swe_stimata`). 91.760 rilievi su 54 campi dal 2003; giorni con almeno un campo sopra
     soglia: 2082 a 1 mm, 1025 a 10 mm, 689 a 20 mm (il contratto ne chiede >= 15). Il campo
     `10AG` non e' nell'elenco dei campi e resta fuori;
   - [x] **ERA5 contro i campi neve** (`scripts/confronta_neve_meteotrentino.py`, 13/10;
     cella piu' vicina, 24 h che finiscono alle 06 UTC, periodo R escluso; coppie in
     `datasets/stazioni/meteotrentino/neve_era5_coppie.csv`): 78.972 coppie campo-giorno,
     correlazione 0,74; ERA5 a 1 mm POD 0,82 bias 1,14; a 10 mm POD 0,56 bias 0,74 SEDI 0,78;
     a 20 mm POD 0,36 bias 0,51 SEDI 0,68. Sopra 2000 m (cella ~520 m piu' bassa del campo)
     a 20 mm bias 0,42. Nei giorni con neve e densita' misurata: osservato 21,3 mm, ERA5 12,0.
     **Conclusione: ERA5, il bersaglio di H, sottostima gia' di ~1,8 volte i giorni nevosi
     sui campi**; una parte della sottostima di H (S0: 1,6-1,8 volte) e' ereditata. Per P
     servono la verifica contro i campi e una correzione ERA5 -> osservato decisa prima del
     congelamento (A6). Limiti: punto contro cella di 25 km, densita' stimata nel 58% dei
     giorni con neve, rilievo verso le 07-09 locali contro finestra che finisce alle 06 UTC;
   - [ ] stessa verifica per H sulla validazione (finestre che partono alle 06 UTC, cosi' i
     giorni finiscono all'ora del rilievo), contro ERA5 sulle stesse coppie;
   - [ ] correzione per fascia di quota (rapporto o quantili ERA5 -> osservato) stimata fuori
     da validazione e R e valutata sulla validazione: candidata per il prodotto di P;
   - [ ] stazioni automatiche Meteotrentino nel lettore `osservazioni.py` (T e pioggia,
     ultime 168 h raccolte dal 12/10); storico completo solo con la chiave (D3) o a mano.
11. **Rifinitura sugli ingressi veri (piano del 14/10).** In esercizio H riceve analisi IFS
   corrette (A1) e IMERG con la latenza vera, non ERA5: la rifinitura insegna alla rete
   quegli ingressi, dopo l'addestramento su ERA5 (stesso schema di GraphCast operativo e
   AIFS). Il bersaglio resta ERA5 (le analisi IFS non hanno pioggia e neve cadute); la
   neve "vera" si sistema dopo, contro i campi Meteotrentino (punto 4 qui sotto).
   1. **Dati verificati il 14/10:**
      - analisi IFS nel formato di H: `datasets/era5_slots_ifs_oper.zarr`, 21/11/2025 ->
        19/09/2026, 1212 slot senza buchi, 15 campi (tp/sf NaN), corrette con A1 in
        lettura (`finestra_ifs.LettoreCorretto`); dal 20/09 nell'archivio vivo
        (`operational_archive`, da convertire con `converti_archivio_ifs.py`);
      - **prima del 21/11/2025 gli open data IFS non hanno `tcc`, `sd`, `sf`** (indici AWS
        controllati: 01/03/2024, 01/11/2024, 01/12/2024, 01/03/2025 ... 20/11/2025);
        il 2 m di rugiada c'e' dal 01/11/2024 almeno, non il 01/03/2024. Quindi un secondo
        inverno (2024-25) e' disponibile solo con `tcc` e `sd` presi da ERA5;
      - ERA5 (bersaglio) arriva all'11/08/2026: sovrapposizione con IFS 21/11/2025 ->
        11/08/2026 (~1050 slot); estendibile con ERA5T fino a ~inizio ottobre;
      - un solo inverno completo con ingressi IFS veri (2025-26), e la validazione del
        fold 94 (26/01-04/04/2026) ne prende il cuore.
   2. **Ricetta di partenza (F0):**
      - pesi iniziali = migliori pesi della corsa su ERA5 (con EMA), **stesse statistiche di
        normalizzazione** della corsa base (gli ingressi corretti stanno gia' nello spazio
        ERA5); ottimizzatore nuovo, passo 1/10 di quello base (3e-5), riscaldamento breve e
        coseno, EMA attiva, 6-10 "epoche" da 1024 campioni (~3-5 h sulla XPU);
      - campioni misti: 50% finestre con ingressi IFS corretti (+ IMERG mascherato come in
        esercizio), 50% finestre ERA5 da tutta la storia, cosi' la rete non dimentica i 24
        inverni (gli eventi di neve forte sono quasi tutti li'); finestre IFS invernali
        (nov-apr) pesate x2;
      - train IFS: 21/11/2025-~18/01/2026 e ~12/04-11/08/2026 (fuori dalla validazione
        con 30 slot di distacco), ~600 finestre;
      - validazione: **le stesse finestre del fold 94 con ingressi IFS**, cosi' il confronto
        con il modello base e' appaiato; prova a parte su 15/08-30/09/2026 (ciclo IFS 50r1,
        quello di P; serve ERA5T) per le variabili non nevose.
   3. **Varianti da provare** (ciascuna ~3-5 h di XPU, sui pesi di T0 di A12, poi la
      vincente si ripete sul modello finale in ~5 h):
      - F0 come sopra;
      - F1 solo ingressi IFS (niente ERA5 nel mix): misura quanto si dimentica;
      - F2 senza correzione A1 (la rete impara lo scarto da sola);
      - F3 F0 + inverno 2024-25 con `tcc`/`sd` da ERA5 (scaricare ~11 GB di analisi
        11/2024-11/2025 da AWS, solo se F0 mostra che piu' dati IFS servono).
      Criterio: sulle finestre di validazione con ingressi IFS, recuperare almeno un terzo
      dello scarto IFS -> ERA5 del modello base (oggi T Dolomiti 1,56 contro 1,29 C) senza
      peggiorare oltre l'1% neve, pioggia e vento; teste per soglia neve (POD/SEDI 10 e 20
      mm) non peggiori. Riferimenti: base con ingressi ERA5 (tetto), base con IFS corretti
      (partenza), rifinito con IFS corretti.
   4. **Neve contro neve osservata (dopo la rifinitura, prima del congelamento):** H impara
      la neve di ERA5, che sui campi Meteotrentino sottostima ~1,8 volte i giorni nevosi
      (A10). Correzione in uscita per fascia di quota (rapporto o mappatura dei quantili,
      oppure soglie di decisione S0 tarate sull'osservato), stimata su 2003-2023/09 e
      2025/10-2026/01 (fuori da R e dalla validazione), giudicata sulla validazione
      2026. Una rifinitura delle teste per soglia direttamente sui 54 campi e' scartata
      per ora: troppo pochi punti, tutti in Trentino, rischio di sbilanciare il resto.
   5. **Codice (16/10):**
      - [x] lettore `src/dwf/data/ingressi_ifs.py` (`LettoreIngressiIfs`): nei primi 21 slot
        i 13 campi d'ingresso vengono dallo store IFS allineato per `valid_time` e corretto
        con A1; bersagli, `tp`/`sf` e IMERG restano ERA5/IMERG; `inizi_coperti` tiene solo
        finestre con analisi IFS finite (test `tests/test_ingressi_ifs.py`);
      - [x] `src/dwf/rifinitura.py` + `scripts/rifinisci_modello.py`: pesi e statistiche
        dalla sorgente, ottimizzatore nuovo, campioni misti (`CampioniMisti`: quota IFS,
        finestre ERA5 pescate a caso dal train), finestre IFS a 30 slot dalla validazione
        con inverni ripetuti, validazione sulle finestre del fold con ingressi IFS; il
        riferimento iniziale e' la sorgente stessa (se non migliora resta la sorgente);
        interrotta = ricomincia da capo (test `tests/test_rifinitura.py`);
      - [x] config `configs/h_6h_rif_f0.yaml`, `_f1`, `_f2` (sezione `rifinitura:`) e coda:
        `scripts/coda_prove.txt` elenca le corse, `coda_prove.ps1` usa `rifinisci_modello.py`
        per le config con `rifinitura:` e lancia la valutazione per quota sulla CPU dopo
        ogni corsa; il supervisore rilancia la coda se l'elenco cambia;
      - [x] sezione `rifinitura` in `config.py` (16/10, tolta da `provenienza` se assente;
        proprieta' `ifs_store_path`, `ifs_correction_path`) e `valuta_per_quota.py
        --ingressi-ifs`; prova a secco sui dati veri: 616 finestre IFS di train distinte
        (892 con gli inverni ripetuti, 21/11/2025-19/07/2026), 192 di validazione, ingressi
        IFS e bersagli ERA5 verificati;
      - [x] **riavviare il supervisore una volta**: fatto il 23/10 alle 14:49 (pid 205460);
        IMERG e conversione IFS ogni 6 h riuscite il 25/10;
      - [ ] estensione ERA5 con ERA5T (a XPU ferma): serve a F3 e alla verifica sul ciclo
        IFS 50r1;
      - [x] conversione dell'archivio vivo IFS (16/10): `converti_archivio_ifs.py` legge
        storico e operativo e allunga lo store; ora 21/11/2025 -> 16/10/2026 (1320 slot,
        mancano solo quelli non ancora pubblicati); il supervisore la ripete ogni 6 h.
12. **Migliorie da Limite 1B (piano del 14/10).** Gia' presenti in H: Muon, norma di Q/K,
   attenzione con porta, attenzione locale + globale. Le altre, divise per costo di prova:
   - **senza riaddestrare** (si provano su una corsa finita):
     - [x] media dei pesi delle ultime 5 epoche ("soup"): ogni corsa ora salva i pesi scelti
       delle ultime 5 epoche in `fold_NN/epoche/` (~40 MB l'una), `scripts/media_pesi_epoche.py`
       crea il modello mediato e la config gemella per `valuta_per_quota.py` (commit
       8e3beef). **Provata su T0 (16/10): scartata.** Media delle epoche 35-39 contro la
       migliore (31): T +0,5% [+0,0; +1,0] sul dominio, +1,1% [+0,3; +1,9] sulle Dolomiti,
       Brier pioggia Dolomiti +0,8%; meglio solo vento (-0,5%) e frazione di neve (-0,9%)
       sul dominio. L'EMA fa gia' da media; le epoche dopo il minimo non aiutano;
   - **servono 40 epoche** (cambiano l'apprendimento; una prova corta non distingue un
     guadagno di pochi punti %): ognuna parte identica alla rete base (verificato dai test)
     e cambia una cosa sola rispetto a T0:
     - T0 `configs/h_6h_prova_base40.yaml`: ricetta finale (teste neve + IMERG + 7 giorni) a
       40 epoche. Serve comunque: e' la prima corsa con IMERG e 28 slot insieme, e i suoi
       pesi servono alle prove di rifinitura (A11). **Finita il 16/10 11:14: migliore
       all'epoca 31, val 2,9156** (non confrontabile con le corse a 9 slot); arresto
       anticipato all'epoca 39. ~47 min per epoca (2400-3800 s), quindi **150 epoche ~5
       giorni**, non 3,5. La validazione si appiattisce dall'epoca ~22; T peggiora un poco
       dopo la 31 (1,774 -> 1,784 C), vento, nuvole e frazione di neve migliorano fino alla
       fine. Media delle ultime 5 epoche in `models/h_6h_prova_base40_media/`; valutazione
       per quota T0 contro la media avviata il 16/10 (`%TEMP%\dwf_bench\valuta_t0.out.log`);
     - T1 `h_6h_prova_xsa40`: XSA nel ramo locale (`model.exclusive_attention`). **Scartata il
       21/10** (decisione dell'autore): finita il 20/10, migliore all'epoca 36 con val 2,9361
       contro 2,9156 di T0 (+0,7%), sopra T0 in tutte le 40 epoche, metriche uguali o un poco
       peggiori; costo trascurabile, ma nessun segnale a favore. Resta spenta in `h_6h_finale`.
       **27/10: confronto non valido**: dopo le riprese il passo e' rimasto fisso a 1,5e-4
       (difetto dell'ottimizzatore, corretto in afba72d); da rifare solo se XSA torna utile;
     - T2 `h_6h_prova_mudd40`: miscela densa degli ingressi dei blocchi (`model.dense_mixing`,
       pesi con AdamW);
     - T3 `h_6h_prova_ls40`: LayerScale 0,1 (gia' nel codice; analogo dei coefficienti
       appresi sui residui). **Scartata il 18/10** all'epoca 28: +2,1% di val su T0 a
       parita' di epoca, peggiore su T, vento e neve;
     - tutte `verifica_campagna.py` lanciabili (14/10); manca una prova breve sulla XPU di
       XSA e MUDD prima del lancio;
   - **non applicabili a H:** value embeddings per token, softcap dei logit, distillazione,
     RL con verifica; ReLU^2 al posto di SwiGLU scartata (guadagno atteso minimo).
   Criterio di adozione: val loss sotto T0 e confronto appaiato per quota (`valuta_per_quota`)
   senza peggioramenti oltre l'1%, neve Dolomiti non peggiore. Le vincenti entrano tutte in
   `h_6h_finale` (partono identiche alla base, quindi combinarle e' a basso rischio).
13. [x] **Nuvole e neve da satellite al posto di `tcc` e `sd` (decisione dell'autore 25/10).**
   **Chiuso il 01/11: A e B scartate** (neve peggiore nelle Dolomiti; vedi la nota del 01/11).
   Piano dettagliato, fonti verificate, misure e stato passo per passo:
   [research/2026-10-25_piano_ingressi_satellite.md](research/2026-10-25_piano_ingressi_satellite.md).
   In sintesi: lo scarto di T0 con ingressi IFS (2,9156 -> 3,1611) e' spiegato per il 97% da
   `t2m` 24%, `u10` 25%, `v10` 26%, `tcc` 23%; `sd` e gli altri campi ~0%. Sulle Alpi
   d'inverno `sd` IFS e ERA5 hanno correlazione 0,08; ERA5 e IFS sono lontane uguali dalle
   nuvole Meteosat; contro 82 stazioni la `t2m` IFS corretta resta peggiore di ERA5 (2,20
   contro 1,65 C in feb-apr). Decisioni (autore, 25/10): due prove a 40 epoche in parallelo
   dopo la finale attuale, (A) maschera nuvole Meteosat al posto di `tcc` e copertura nevosa
   MODIS (storico, `pyhdf`) / VIIRS (dal 2012 e tempo reale) al posto di `sd`, (B) come A piu'
   aumento dei dati con le differenze IFS-ERA5 reali su `t2m`, `u10`, `v10`; inoltre
   correzione lineare per cella e ora in esercizio per `t2m`, `u10`, `v10`, `d2m`. La vincente
   diventa `h_6h_finale_sat`; la finale attuale resta di riserva.
   Stato al 26/10: storico della neve 2002 -> 24/10/2026 finito e controllato (completo, 26
   giorni mancanti, georeferenza a posto; `neve` conta le nuvole come senza neve, quindi il
   canale sara' l'ultimo `neve / sereno` sereno degli ultimi 10 giorni con la sua eta'; Alpi
   VIIRS ~0,07-0,10 sotto MODIS anche sul sereno). Canali di nuvole (per slot) e neve (per
   finestra) nel codice e prova A `configs/h_6h_prova_sat40.yaml` lanciabile (26/10, commit
   7ca3fee e 9cc865e; dettagli nel piano, 4.3). **Prova B pronta (26/10 sera):** opzione
   `training.aumento_differenze_ifs` (spenta di default, commit ee40b56), store
   `datasets/differenze_ifs_era5.zarr` di `scripts/costruisci_differenze_ifs.py` (commit
   5e3d53e; 712 istanti fuori validazione, 168 sequenze di 21 slot per ora UTC) e
   `configs/h_6h_prova_sat_aum40.yaml` = A + aumento (commit f70a220, impronta 7a32f66a847c,
   `verifica_campagna.py` lanciabile), quindi la coda la trova; dettagli nel piano, 4.5.
   Le 452 differenze di aprile-luglio 2026, nel blocco di test del fold, **restano**
   (decisione dell'autore 27/10): il test e' solo diagnostico, nessun bersaglio del test entra
   nell'addestramento, e senza resterebbero 260 istanti quasi solo invernali.
   Prossimi: correzione lineare, raccolta in tempo reale e lettori per la previsione (solo se
   la prova vince). **Mancano per l'esercizio di A o B** (controllo del 27/10, ~3-4 giorni di
   lavoro piu' una settimana di prova in ombra prima del 30/11, quindi da iniziare entro
   meta' novembre se A o B vincono): raccolta in tempo reale delle maschere nuvole Meteosat
   (~1-1,5 giorni); lavoro giornaliero della neve (oggi `scarica_neve_satellite.py` vuole
   `--from 2002-01-01`, rilegge tutto il catalogo ed esce sempre con 1 per i 18 giorni mai
   disponibili, quindi il supervisore non registra mai il successo; ~0,5 giorni); lettori
   operativi (`predict_window` non passa la neve, `LettoreFinestra` non da' `nuvole_sat`:
   oggi A e B in esercizio cadrebbero; ~1 giorno con un test di identita' fra ingressi
   operativi e di addestramento su una finestra). Non verificato: continuita' del prodotto
   nuvole MSG con il passaggio a MTG.
   **27/10: A ripartita alle 14:19 senza ancora per `tcc`** (vedi la nota del 27/10
   pomeriggio in testa); `tcc` di A e B si giudica solo con ingressi IFS.
   **28/10 19:10: A finita** (arresto anticipato all'epoca 30, migliore l'epoca 22 con val
   2,9401 contro 2,9156 di T0). Con ingressi ERA5, contro T0 (`%TEMP%\dwf_bench\valuta_h_6h_prova_sat40.log`):
   dominio pari (T -0,3%, frazione di neve +0,6%, Brier pioggia +0,1%, tutti dentro
   l'incertezza); **Dolomiti peggio**: T +3,2% [+1,8; +4,7], frazione di neve +4,2% [+2,6;
   +5,6], sopra 1700 m +8,7%. Il giudizio che conta, con ingressi IFS, lo fa la catena dopo B.
   **29/10 03:09: B caduta all'epoca 5 per memoria esaurita** (`ArrayMemoryError` in un
   worker, migliore l'epoca 4 con 3,3852); rilanciata alle 08:29 con `--resume`. Da ora
   `coda_prove.ps1` riconosce le cadute per memoria (MemoryError, errore 1455, "Unable to
   allocate"), non le conta come fallimenti e riprende la corsa quando la memoria impegnata
   scende sotto l'85% (fino a 6 volte); per la coda gia' in corso veglia
   `scripts\guardia_coda.ps1` (log `%TEMP%\dwf_bench\guardia_coda_sat.log`), che rilancia la coda
   se e' ferma con corse da finire.
   **30/10: B finita** (arresto anticipato, migliore l'epoca 22 con val 2,9567 contro 2,9156 di
   T0 e 2,9401 di A; valutazione con ingressi ERA5 in `%TEMP%\dwf_bench\valuta_h_6h_prova_sat_aum40.log`).
   La catena si era fermata alle 12:47: la misura delle norme falliva sulla XPU perche' i termini
   `tendency` ed `elevation_bias` creavano tensori sulla CPU (lo stesso guasto avrebbe fatto cadere
   le corse della ricerca che li usano). Corretto in 472a753, verificato sulla XPU, catena
   rilanciata alle 12:56: valutazione di B con ingressi IFS, poi misura, ricerca e C.
   **Avvio automatico (decisione dell'autore 26/10):** la coda `scripts/coda_sat.txt` (log
   `%TEMP%\dwf_bench\coda_sat.log`, visibile nel quadro) aspetta la fine della finale, la
   valuta contro T0 sulla CPU, poi lancia A e dopo B **in fila** (stesso tempo totale del
   parallelo, meno RAM); B si salta se la sua config non c'e' ancora quando tocca a lei. Se il
   PC si riavvia il quadro segnala "coda automatica ferma"; si rilancia (staccata) con:
   `cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_sat.txt -Worker 2' -WindowStyle Hidden`.
   Una corsa interrotta riprende da sola (anche la finale, se cade prima di finire).
14. [x] **Custom loss: prova C (decisione dell'autore 25/10).** **Chiuso il 01/11: nessun
   vincitore, C non si fa** (rapporto `agent/research/2026-11-01_ricerca_perdita_h.md`). La parte neve (teste per
   soglia, `snow_thresholds` 1,0) e' gia' nella finale. I termini fisici (`spectral`,
   `gradient`, `tendency`, `water_budget`, `elevation_bias`) sono nel codice ma a 0 e mai
   provati su H; su F ad agosto (`logs/norme_perdita_f_fold00.json`) solo `water_budget`
   aveva segnale (1,9-6,9% del gradiente guida), `gradient` e `tendency` inerti. Un solo
   termine nella prova, con termine e peso scelti dalla ricerca automatica (27/10):
   - [x] `scripts/misura_norme_perdita.py` adattato a H (26/10): rete, ottimizzatore (`cmuon`
     per testa) e perdita come in `train_fold`, statistiche lette da
     `models/h_6h_prova_base40/fold_94` invece del ricalcolo, `spectral` fra i termini
     misurati. Ogni termine e' la somma delle sue componenti per variabile, perche' in
     configurazione il peso e' uno per termine: `spectral`, `gradient`, `tendency` ed
     `elevation_bias` su `t2m`, `tcc`, `u10`, `v10`, `water_budget` su `tp`. L'uscita ha
     anche i valori per variabile e le quote sul gradiente guida. Opzioni nuove: `--device`,
     `--da-pesi` (parte dai pesi di T0), `--passo`, `--crop`. Prova sulla CPU il 26/10
     (ritaglio 64, un lotto per punto; `%TEMP%\dwf_bench\norme_perdita_prova_cpu_zero.json` e
     `..._pesi.json`): da pesi casuali e dai pesi di T0 gira fino in fondo, con i cinque
     termini e le loro componenti finiti (picco 1,8 GB). Numeri solo indicativi: norma guida
     1,1-1,4 da pesi casuali e 11,5 da T0; quota a peso 1, da pesi casuali / da T0:
     `spectral` 139-161% / 56%, `elevation_bias` 62-97% / 24%, `water_budget` 31-58% / 45%,
     `gradient` 5-6% / 3%, `tendency` ~2% / 0,7%;
   - [ ] misura a XPU libera dopo A e B, prima della ricerca (~1 h), con `.venv-xpu`, dai pesi
     di T0 col passo del fondo del coseno (0,05 x 3e-4):
     `python scripts/misura_norme_perdita.py --config configs/h_6h_prova_base40.yaml --device xpu --da-pesi --passo 1.5e-5 --passi 150 --ogni 25 --uscita logs/norme_perdita_h_t0.json`.
     Passo costante, senza riscaldamento; ogni punto e' la media di 6 lotti
     (`--lotti-per-misura`); per ogni termine si stampano la norma del gradiente a peso 1 e
     la quota sul gradiente guida. La misura da pesi casuali (stesso comando senza `--da-pesi`
     e `--passo`, uscita `norme_perdita_h_zero.json`) e' facoltativa: passo costante senza
     riscaldamento, quindi non rappresenta l'inizio vero;
   - [ ] **termine e peso scelti dal codice** (decisione dell'autore 27/10: la percentuale non
     si fissa a mano). Ricerca automatica sulla validazione, `scripts/ricerca_perdita.py`
     (scritta e provata offline il 27/10, vedi sotto):
     - candidati: i 5 termini x quote obiettivo 3%, 10%, 30% del gradiente guida, peso =
       quota / quota misurata a peso 1 (griglia logaritmica; se il migliore cade al bordo, al
       secondo giro si aggiunge il passo oltre, 1% o 100%), piu' due controlli a peso 0 per
       misurare il rumore della XPU (27/10: `water_budget` tolto dalla ricerca: il canale
       quantita' e' addestrato solo dove piove, quindi il termine si soddisfa sulle celle
       asciutte senza cambiare l'uscita decodificata; restano 4 termini, 12 candidati);
     - ogni candidato e' un'estensione di T0 (`train_model.py --estendi-da
       configs/h_6h_prova_base40.yaml`: pesi, ottimizzatore e ordine dei dati di T0, quindi
       confronto appaiato) a passo costante 3e-5, come le rifiniture A11;
     - dimezzamenti successivi: un'epoca per tutti (17 corse; 14 dal 27/10, ~11 h), poi i
       migliori 4 e i controlli altre 2 epoche; tetto ~24 h di XPU;
     - punteggio: perdita di validazione senza il termine aggiunto (dalle `val_components`)
       contro la media dei controlli alla stessa epoca. Vince solo chi migliora piu' del
       rumore (scarto fra i due controlli) senza peggiorare oltre l'1% nessuna metrica
       leggibile (MAE di T, vento e nuvole, Brier e MAE della pioggia, frazione di neve, soglie
       neve); a pari merito (entro 0,1%) il peso piu' piccolo;
     - uscita: `logs/ricerca_perdita_h.json` e un riassunto in `agent/research/`; con un
       vincitore scrive `configs/h_6h_prova_loss40.yaml` = T0 + quel peso (unica differenza
       oltre alle cartelle), `verifica_campagna.py` lanciabile; **se nessuno vince, C non si
       fa** (loss fisica scartata con prova, ~30 h risparmiate). Se vince `water_budget`, il
       rapporto ne dichiara l'unita' (oggi somma valori log1p normalizzati, non mm);
     - parte da sola dopo la coda satellite (valutazione IFS di A e B, misura, ricerca, poi C con
       la sua valutazione), riprende da dove era dopo un riavvio, si vede nel quadro;
     - **fatto il 27/10**: `scripts/ricerca_perdita.py`, `scripts/catena_perdita.ps1`,
       `scripts/coda_loss.txt`, `tests/test_ricerca_perdita.py` e la riga `catena` del quadro;
       uso e lettura in `docs/OPERATIVITA.md`, sezione 2bis. Scelte che il testo sopra non
       fissava, da confermare:
       - ogni corsa estende T0 **di una sola epoca** (T0 -> epoca 40, poi 41 e 42 dalla corsa
         precedente): un'interruzione costa al massimo una corsa e non serve `--resume`, che
         ricalcola le statistiche; nei candidati `early_stopping_patience: 0` (T0 ha 8 e il
         migliore all'epoca 31, si sarebbero fermati dopo una epoca) ed EMA spenta;
       - le estensioni usano le statistiche della corsa sorgente invece di ricalcolarle (~30-50
         min a ogni corsa: la chiave della cache cambia a ogni allungamento dello store IMERG);
       - il secondo controllo ha il seme dei dati +1: due controlli identici darebbero rumore ~0
         e la soglia sarebbe sempre 0,1%; il rumore e' lo scarto dell'ordine dei dati;
       - il passo oltre il bordo (1% o 100%) si aggiunge solo se il migliore del termine e' al
         bordo **e** batte i controlli; costa 3 epoche. Con ~47,7 min a corsa il primo giro vale
         13,5 h e il secondo 9,5 h: sotto il tetto di 24 h resta poco spazio per i bordi, e il
         tetto taglia gli entranti del secondo giro, mai i controlli;
       - a pari merito vince la quota minore e poi il peso minore: i pesi di termini diversi
         non sono confrontabili, le quote si';
       - prima della misura la catena valuta A e poi B con ingressi IFS contro T0 sulla CPU
         (richiesta del 27/10: durante un addestramento la RAM non basta); il lettore IFS regge
         la config A (543 canali, 192 finestre su 192, canali satellite identici a ERA5);
       - provata sulla CPU anche l'estensione vera (ritaglio 64, 4 campioni, dati reali): usa le
         statistiche di T0 (byte per byte uguali), parte dall'epoca 40 a passo 3e-5, chiude
         l'epoca e scrive nelle `val_components` le componenti `*_spectral` e le nove metriche
         leggibili che il punteggio legge; avvio senza ricalcolo, 4,7 min in tutto;
     - [x] catena lanciata il 27/10 alle 12:26, staccata e a priorita' bassa (Python PID
       104208, lanciatore 99952; log `%TEMP%\dwf_bench\ricerca_perdita.log`); alle 12:27 in
       attesa della coda satellite, con A all'epoca 2. **Irrobustita e riavviata alle 14:38
       (PID 92664 / 11740)** dopo la revisione (nota del 27/10 pomeriggio). Scelte confermate
       (l'autore ha delegato): a pari merito quota minore poi peso minore; sotto il tetto di
       24 h un candidato oltre il bordo prende il posto degli entranti piu' deboli; fasi di
       calcolo a priorita' normale; il riferimento e' `control_a` (appaiato), `control_b` misura
       solo il rumore. Dopo un riavvio, o se il quadro la
       mostra ferma, si rilancia lo stesso comando (riprende da sola):
       `cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\catena_perdita.ps1`.
       Senza lanciare nulla: `.\.venv-local\Scripts\python.exe scripts\ricerca_perdita.py --a-secco`;
   - [-] corsa C da zero, 40 epoche (~30 h): non si fa (nessun vincitore, 01/11);
   - [-] ingresso nella finale satellite: non si fa (A, B e C scartate).

Calendario della fase A, aggiornato il 27/10 (tempi misurati: ~41-48 min per epoca a 28 slot;
fini stimate dal quadro, che ora conta l'arresto anticipato):

| Giorni | XPU | Lavoro con l'assistente |
|---|---|---|
| 15-24/10 | T0, T3, T1, T2 (rifatta pulita dopo il difetto del campionatore) | fatto |
| 24-25/10 | rifiniture F0, F1, F2 | fatto; audit prima della finale (25/10) |
| 25/10 | confronto per quota F0 contro T0 con ingressi IFS: F0 non passa | fatto |
| 25-27/10 | `h_6h_finale`, partita il 25/10 alle 13:58; migliore all'epoca 33, arresto anticipato atteso dopo la 58 (~27/10 15:00) | codice satellite e prove A e B (A13, pronte il 26/10), strumento di misura della prova C (A14, pronto il 26/10) |
| ~27/10 | valutazione della finale contro T0 sulla CPU (coda automatica, 1-2 h) | valutazione finale con ingressi IFS |
| ~27-30/10 | prove A e poi B (satellite) in fila dalla coda automatica, ~64 h (A13) | catena della prova C (A14) pronta il 27/10, da lanciare entro il 29/10 sera; difetti della valutazione (BSS, bootstrap, neve), valutazione per giorno 1-7 (A8), verifica contro i campi neve (A10), contratto aggiornato; giudizio di A e B con ingressi ERA5 (quelli con ingressi IFS li fa la catena a fine coda) |
| ~30/10-01/11 | valutazione IFS di A e B (~0,5 h), misura delle norme (~1 h), ricerca automatica del termine e del peso (<= ~24 h), poi prova C se c'e' un vincitore (~30 h) (A14), tutto dalla catena | giudizio di A e B con ingressi IFS; giudizio di C contro T0 |
| 01/11 | completamento della ricerca di C (5 corse cadute per memoria, ~5-7 h); C (~33 h) solo se vince un termine | A e B scartate (01/11) |
| ~01-03/11 | prova D (A15) dalla coda D/E; E tolta il 02/11 (orizzonte a 5 giorni) | D respinta il 03/11 (neve nelle Dolomiti +4%) |
| ~03-07/11 | satellite e prova E a 5 giorni (A17, A18), poi la base senza satelliti (rete di sicurezza) | giudizio di E contro la satellite; dati in quota (A19) |
| ~08-12/11 | prova in quota (A19, a mano): vince il 10/11; poi replica da 40 epoche con un altro seme (A21) | scelta della ricetta (quota), audit e preparativi del 10/11; stazioni come ingressi, controllo del tempo reale, A10 in coda (10/11 pomeriggio) |
| ~12-14/11 | prova delle stazioni (A22), parte da sola a replica chiusa | giudizio della replica, poi delle stazioni |
| ~14-21/11 | corsa finale da 200 epoche, pazienza 20, lanciata a mano con la ricetta vincente (A21) | A10, taratura S0, prova a secco; R sul fold 82 dopo il congelamento |
| fino al 30/11 | margine | decisioni che cambiano l'uscita (A6), congelamento con impronte, prova a secco |
| dal 01/12 | esercizio P | |

Non servono alla fase A (spostati in B): lettori MeteoSvizzera/DWD, verifica completa con le
stazioni, eventuale scaricatore ARPA Lombardia. Le stazioni verificano
il modello e si scaricano a posteriori; non cambiano il modello congelato.

### Fase B: durante P (01/11/2026-30/04/2027)

1. **Ogni giorno:** archivio delle analisi e delle previsioni IFS senza buchi; previsione del
   modello congelato (anche in ritardo, regola del congelamento).
2. **Strumenti di verifica del contratto (10.1 d)**, pronti per il primo rapporto mensile:
   Brier Skill Score contro la climatologia locale per punto e mese, diagramma di
   affidabilita', SEEPS sulle 24 h, intervalli al 95% a blocchi di 5 giorni, giorni
   indipendenti con evento (>= 15 per soglia), soglie fisse e q90/q99 locali; riferimenti
   persistenza, climatologia e IFS alla stessa scadenza. Comprende i risultati 1, 3, 5 e 9
   della caccia agli errori e la verifica al punto (4.4): `scripts/verifica_stazioni.py` con
   ARPAV e Bolzano completi, MeteoSvizzera e DWD nel lettore. Facoltativo: ARPA Lombardia
   (`dati.lombardia.it`, CC0, senza chiave ma con limite di richieste; dati a 10 minuti dal
   30/05/2023 fino a oggi nel dataset `i95f-5avh`, storico per variabile in dataset separati
   "fino al 2010", "2011-2020", "dal 2021"; verificato il 12/10). Dista ~150+ km da PDI:
   serve alla verifica alpina per quota, non al punto.
3. **Rapporto mensile di P** contro stazioni, ERA5 e IFS. ERA5 esce con ~5 giorni di ritardo
   e lo store di addestramento finisce all'11/08/2026: scaricare ogni mese in uno **store di
   verifica separato** (riscrivere quello di addestramento cambierebbe le statistiche di
   normalizzazione, risultato 8).
4. **Verifica R (10.1 a-b):** modello di verifica con la ricetta congelata e dati solo fino
   al 22/09/2023, valutato una sola volta su R; verificare prima se esiste un archivio di
   previsioni ECMWF per il 2023-25 (altrimenti R si confronta solo con persistenza e
   climatologia, dichiarato nel report).
5. **Ricerca fuori da P**, sulla XPU libera, valutata su validazione e R ma mai sostituita in P
   (IMERG e 7 giorni sono passati in P con D5, fasi A7-A9):
   - raffinamento al punto (6.1-6.5): gradiente termico e inversioni, fase con bulbo umido,
     EMOS su hindcast di H contro stazioni, downscaling verso CERRA;
   - report di campagna (1.10), clima recente (8), allargamento del dominio (9.2);
   - **slot a 3 ore invece di 6** (proposta dell'autore, 21/10). Non sta nella fase A: rifa'
     dati, statistiche e tutte le corse da zero. Costi: ERA5 per le ore 03/09/15/21 da
     scaricare (lo store a 6 ore pesa 94 GB, quello a 3 ~190 GB, liberi 74); finestra
     d'ingresso da 21 a 42 slot per gli stessi 5 giorni (~547 -> ~1000 canali, batch ~0,6 GB)
     e uscita da 28 a 56 slot. I blocchi della rete lavorano sui token spaziali e non cambiano
     costo; crescono lettura, copia sulla XPU, testa e perdita. In tempo reale le analisi IFS
     esistono solo alle 00/06/12/18: le altre ore verrebbero dal passo +3 h della corsa
     precedente (previsione, non analisi), da coprire con la rifinitura sugli ingressi veri.
     Codice legato alle 6 ore: `neve24.py` (somme di 4 slot), `osservazioni.py`
     (`ORE_PER_SLOT`), teste per soglia sulle 24 h, IMERG e conversione IFS a 6 ore, finestre
     della previsione operativa. Prima misurare quanto vale per gli obiettivi (inizio e fine
     delle nevicate, quota neve, minime e massime al punto) sulle stazioni orarie; provare
     prima le vie economiche: uscita a 3 ore solo nei primi 3 giorni, oppure ripartire le
     somme a 6 ore di H con l'andamento a 3 ore della previsione IFS (post-elaborazione, senza
     riaddestrare).

### Fase C: dopo il 30/04/2027

1. Verifica P conclusa e report di P.
2. **Modello di esercizio** riaddestrato su tutto il periodo (10.1 c), con i risultati della
   ricerca della fase B adottati solo se hanno vinto su validazione e R.
3. **Rapporto finale** del progetto.

**Condizione di fine progetto** (contratto, sezioni 5-6): ricetta congelata che supera la
baseline sulla validazione con i limiti di regressione, verifica R fatta una volta,
esercizio P concluso sull'inverno con confronto contro persistenza, climatologia e IFS alla
stessa scadenza, report finale. Le tre fasi coprono tutte queste voci. Rischi residui:
scadenza del 31/10 (fase A), buchi nell'archivio IFS non recuperabili (A5, B1), strumenti di
verifica ancora da scrivere (B2), assenza di previsioni ECMWF per R (B4).

## Stato al 10/10 ore 11:50 (storico)

| Processo | Stato | Dove guardare |
|---|---|---|
| `h_feat_4_senza_pioggia` (passo 2.2) | XPU, 4 worker, epoca 31/40 alle 11:24 | `registro/20261009_174226_31904_train_model.log` |
| Download ERA5 `tp`/`sf` a 6 ore | **296/296 mesi completati**; verifica integrale in corso dal 11:37 | `%TEMP%\dwf_bench\accumulo_6h.out.log`, manifest in `datasets/tables_g_4slot/` |
| Raccolta analisi IFS | continua, portale ufficiale + mirror AWS per le corse > 2 giorni | `%TEMP%\dwf_bench\raccogli_operativo.out.log`, `datasets/operational_archive/` |
| Storico analisi IFS 21/11/2025-19/09/2026 | 873/1212 corse; 339 slot mancanti in 95 date, backfill da rilanciare | `%TEMP%\dwf_bench\archivio_storico.out.log`, `datasets/operational_archive_storico/` |
| Conversione analisi IFS | **873 GRIB presenti convertiti**, 13 campi finiti; `tp/sf` NaN intenzionali | `%TEMP%\dwf_bench\conversione_ifs.out.log`, `datasets/era5_slots_ifs_oper.zarr` |
| Confronto ERA5-IFS | Script pronto, smoke test su 8 slot; 13 campi, output per quota/mese/stream | `scripts/confronta_ingressi_ifs_era5.py` |

Spazio libero su C: ~120 GB. Riavvio dei processi: comandi nei log in `registro/` o sopra.
Store di conversione e manifest sono separati dall'archivio GRIB; 873 GRIB reali convertiti e
verificati. Il primo backfill ha saltato 95 date per DNS/HTTP 503; 339 slot restano senza fonte.
Il rilancio e' previsto dopo il gate ERA5 6h.

Esiti recenti (dettagli e intervalli nell'archivio, sezione 0):

- H9 adottata (06/10): val -0,83% su H4, costo +4,2%.
- Sole tenuto (07/10, decisione dell'autore): val -1,18% su H9, neve al dominio invariata;
  per quota nelle Dolomiti neve -2,9% [-6,4; +0,5], fascia 700-1200 m neve -4,2% [-8,0; -1,0].
- Versante escluso (08/10): val +1,25% sul sole, neve 700-1200 m +3,9% [+1,0; +7,7], +10% tempo.
- Costa esclusa (09/10, decisione dell'autore: margini troppo bassi): val 1,3132 contro 1,2980
  del sole (+1,2%), neve sul dominio +0,5% [-0,6; +1,6], vento +0,3% [+0,0; +0,5], Brier
  pioggia +0,3%; nelle Dolomiti vento +1,3% [+0,1; +2,5]. Unico segnale positivo: neve sopra
  1700 m nelle Dolomiti -7,9% [-14,1; -2,4], ma 26 celle e 1 su ~80 confronti: da ricontrollare
  sulla baseline a 6 ore, non motivo di adozione.
- Pulizia 08/10: eliminati GRIB ERA5 gia' ingeriti, pilota 6 h e cartelle di test (1,4 GB).
  Restano gli store di addestramento, l'archivio IFS e i dati Meteosat (sezione backlog).
- 08-10/10 pronti e testati: valutazione per quota (`scripts/valuta_per_quota.py`),
  previsione al punto con correzione di quota (`scripts/previsione_punto.py`), DEM CDSE vero
  (`src/dwf/data/dem.py`, PDI 944,7 m), stazioni GeoSphere, archiviatore IFS con intervallo,
  fallback `gh500`, conversione IFS (`scripts/converti_archivio_ifs.py`), confronto ERA5-IFS
  (`scripts/confronta_ingressi_ifs_era5.py`, smoke 8 slot) e gate ERA5 6h
  (`scripts/verifica_accumulo_6h.py`, full scan in corso).

## Sequenza di lavoro

### 1. Subito, senza XPU (mentre girano costa e download)

1. [x] **Accesso CCM su CDSE (autore).** Attivo il 10/10 (ruolo `public-ccm` nel token).
2. [x] **Download automatico del DEM** (10/10): `src/dwf/data/dem.py` (ricerca OData per
   coordinate, token da `.env`, token inviato solo a host `*.dataspace.copernicus.eu` in HTTPS,
   estrazione del solo `*_DEM.tif`), chiamato da `scripts/previsione_punto.py` se il tile manca;
   test in `tests/test_dem.py`. Primo download reale: rilascio `2024_1` del tile `N46_E012`,
   52 MB in `datasets/dem/`. PDI 944,7 m (ufficiale 951 m: il DEM e' un modello di
   superficie a 30 m); il focus dell'addestramento risulta a 2017,4 m. Previsione al punto
   completa su ERA5 del 01/03/2026: cella interpolata 1484 m, temperatura corretta di +3,0 °C.
3. [x] **Stazioni GeoSphere Austria** (09/10): `scripts/scarica_stazioni_geosphere.py`, test in
   `tests/test_scarica_stazioni_geosphere.py`; dati in `datasets/stazioni/geosphere/` con
   `anagrafica.json`. 13 stazioni attive entro 60 km (Sillian 1081 m a 28 km, Kornat, Lienz,
   Koetschach-Mauthen, St. Jakob, Dellach, Virgen, Kals), giornaliere `klima-v2-1d` e orarie
   `klima-v2-1h` dal 2002 con flag di qualita'. Copertura: temperatura, pioggia e vento ~100%
   (Kornat dal 2017); altezza neve automatica solo ~20% (anni recenti), ma neve al suolo e
   neve fresca manuali giornaliere ~96-100% a Lienz, St. Jakob, Dellach, Virgen, Koetschach.
   Gli id doppi (130/19505 Sillian, 55/17901 Lienz, ...) sono la stessa stazione: esclusi
   l'11/10 nel lettore (voci con `group_id`).
4. [x] **Primo backfill delle analisi IFS dal mirror AWS**: 873 corse archiviate nel periodo
   21/11/2025-19/09/2026; 95 date hanno avuto almeno una richiesta saltata da DNS/HTTP 503.
   Cartella `datasets/operational_archive_storico/`, log `%TEMP%\dwf_bench\archivio_storico.out.log`.
   Dal 21/11/2025 mancano `sd`, `tcc`, `sf` prima del 21/11; fino al 12/05/2026 manca `z500`
   ed e' sostituito da `gh500 * 9,80665`. Codice: `src/dwf/data/operational.py`,
   `scripts/archivio_operativo.py --fino`. Buchi recuperati al passo 1.7 (1212/1212).
5. [x] **Conversione IFS nel reticolo H**: `src/dwf/data/archivio_ifs.py`,
   `scripts/converti_archivio_ifs.py`, test `tests/test_archivio_ifs.py`; store separato
   `datasets/era5_slots_ifs_oper.zarr`, manifest `datasets/era5_slots_ifs_oper_manifest.json`.
   Asse fisso 21/11/2025-19/09/2026 (1212 slot); 873 convertiti, 339 restano NaN perche'
   mancano GRIB. Tutti i 13 campi disponibili sono finiti e sulla griglia 261x401; `gh500`
   convertito in geopotenziale `z500`; `tp/sf` a step 0 restano NaN: non sono osservazioni.
   Conversione idempotente e ripresa verificata; `--overwrite` ricrea store e manifest.
6. [x] **Gate dati ERA5 6h superato** (10/10, `scripts/verifica_accumulo_6h.py`, test in
   `tests/test_verifica_accumulo_6h.py`): 35.956 slot, 296 mesi, nessun NaN o negativo,
   `tp` 0-381 mm e `sf` 0-46 mm in 6 h, `tp_6h >= tp_1h` su 3.758.585.832 celle con zero
   violazioni, GRIB temporanei residui 0. Gli attributi Zarr dello store 6h ora dicono
   `accum_window_hours=6`, `accum_alignment=precedente` (il `.zattrs` era un hardlink con lo
   store 1h: separato prima di modificarlo, lo store 1h e' invariato).
7. [x] **Backfill IFS completato** (10/10): 1212/1212 corse, 0 date saltate; conversione
   completata, 1212/1212 slot in `datasets/era5_slots_ifs_oper.zarr`. Comando usato,
   `--date 2025-11-21 --fino 2026-09-19`, stessa cartella/manifest. Il codice salta file gia'
   integri; gli errori transienti saltano solo la data. Poi rieseguire la conversione (stesso
   asse/store/manifest), che riempie solo gli slot prima NaN; mantenere NaN i buchi non reperibili.
8. [x] **ERA5 contro analisi IFS** eseguito il 10/10 (3900 righe in
   `datasets/tables_ifs_era5/confronto_ifs_era5.csv`, nov 2025-lug 2026). Esiti (IFS - ERA5):
   dominio quasi neutro (t2m -0,11 K, MAE 0,87 K). Dolomiti: t2m -0,60 K (>1700 m -1,06 K,
   picco -1,17 K a marzo), d2m -0,75 K; `sp` MAE 1368 Pa (orografie diverse 9 vs 31 km);
   `sd` >1700 m bias +0,057 m e MAE 0,137 m contro std ERA5 0,095 m. Rischio di shift in
   tempo reale su sp e sd in montagna: valutare riduzione di sp all'orografia ERA5 (o solo msl)
   e armonizzazione di sd prima dell'uso operativo. Testo originale del passo:
   sugli istanti comuni convertiti (inverno 2025-26 compreso),
   per canale, mese, flusso `oper/scda`, dominio, Dolomiti e fascia di quota. Usare
   `scripts/confronta_ingressi_ifs_era5.py`; confronto descrittivo di due analisi, non verifica
   contro osservazioni indipendenti. Smoke test su 8 slot passato; esecuzione completa dopo il
   backfill. Separare la discontinuita' IFS 50r1; misurare prima di correggere media/varianza
   o fine-tunare H sulle analisi operative.
9. [x] **Neve sulle 24 ore nello strumento di valutazione** (11/10): `scripts/valuta_per_quota.py`
   stampa POD/FAR/bias/SEDI per 1/10/20 mm e per gruppo, con tre decodifiche (attesa,
   p>=0,5, persistenza delle ultime 24 h) e salva le contingenze in `neve24` nel `.npz`.
   Solo +6...+24 h e +30...+48 h: le 72 h richiedono l'orizzonte a 7 giorni (passo 9).
   **Esito baseline 6h** (211 finestre di validazione, verita' ERA5, celle-giorno):
   1 mm buono (Dolomiti POD 0,75, FAR 0,23, bias 0,98, SEDI 0,84; persistenza SEDI 0,54);
   10 mm sottoprevisto (Dolomiti POD 0,20, bias 0,25, SEDI 0,58; dominio >1700 m POD 0,25);
   20 mm quasi mai previsto (Dolomiti POD 0,002 su 432 eventi). La decodifica p>=0,5 aiuta
   poco: la quantita' media condizionata non raggiunge le code. E' il divario principale per
   l'obiettivo 1 -> priorita' al passo 7.1 (teste per soglia), prima della corsa IMERG
   (fase A3 dei "Prossimi passi"); diagnosi in `agent/research/2026-10-11_neve_soglie.md`.
   Mancano ancora rispetto al contratto (fase B2): intervalli al 95% (bootstrap a blocchi di 5 giorni)
   e conteggio dei giorni indipendenti con evento (>= 15 per giudicare una soglia),
   riferimento climatologico, percentili locali q90/q99 accanto alle soglie fisse.
   Era: SWE fresca come somma di 4 slot
   a 6 ore, tabelle di contingenza e SEDI per 1/10/20 mm, giorni indipendenti con evento
   (almeno 15 per giudicare una soglia), persistenza e climatologia come riferimenti.
   Codice e test sintetici fatti (10/10, `src/dwf/neve24.py`, `tests/test_neve24.py`);
   uso reale dopo il passo 3.
10. [ ] **Report** in `agent/research/`: chiusura della campagna H (H1-H9: tabella
   loss/MAE/costo, esclusioni con motivo, limiti: un seme, 211 finestre, ~1,2 passate,
   bug di loss corretto il 02/10) e feature 1-bis (sole, versante, costa con valutazione
   per quota). Includere i confronti H2/H3 a 25/40 epoche mai riportati.
11. [ ] **Copertura nevosa da satellite** (download completato il 10/10: 1237 giorni nella
   ripresa, 0 errori, 23 giorni senza prodotto in catalogo): CLMS Snow Cover Extent
   500 m Europa, linea MODIS, da CDSE (`src/dwf/data/copertura_neve.py`,
   `scripts/scarica_copertura_neve.py`, test in `tests/test_copertura_neve.py`). 3487 giorni
   dal 01/03/2017, 17,4 GB in transito, GeoTIFF mai salvati; su disco solo
   `datasets/copertura_neve_sce500.zarr` (frazione di neve e pixel validi per cella H, uint8)
   con manifest. Copre lon -11...50, lat 35...72. Pubblicato verso le 20 UTC del giorno stesso:
   il giorno D si usa dagli slot di D+1. Limiti: nubi (pixel validi spesso bassi), niente prima
   del 2017 (lo split di training finisce ~2019), Terra MODIS a fine vita (la linea VIIRS esiste
   solo dal 27/08/2025). SWE CLMS a 5 km scartata: le Alpi sono mascherate. Modo d'ingresso da
   decidere dopo le teste per soglia e IMERG; non blocca la sequenza.
   Verifica catalogo CDSE del 10/10 (STAC, 427 collezioni): nessun dato atmosferico a griglia
   ne' precipitazione osservata. SCE Europa fermo al 16/09/2026 (ultimo item sopra PDI):
   oggi non e' tempo reale. Alternativa MODIS `modis-terra-mod10a1`/`modis-aqua-myd10a1`
   500 m dal 2000/2002, ritardo ~2 giorni (D=08/10 pubblicato 10/10 03:35). Stallo del
   download alle 15:43 (PermissionError sul replace del manifest, worker rimasti attivi a
   vuoto): replace con riprova e cancellazione della coda in caso di errore, ripreso da 2250.
12. [ ] **Precipitazione osservata: NASA IMERG Late V07** (verificato l'11/10 con account
    Earthdata in `.env`, credenziali inviate solo a `urs.earthdata.nasa.gov` sul redirect).
    Collezione CMR `C2723754845-GES_DISC` (GPM_3IMERGHHL.07), mezz'ora, 0,1 gradi, mm/h,
    "gauge-adjusted"; archivio Late dal 1998 (V07B), recente V07C. Latenza misurata ~14,9 h
    (granulo 10/10 23:30-24:00 pubblicato 11/10 14:54). Ritaglio sul dominio via OPeNDAP in
    netCDF-4 (~153 kB a mezz'ora, letto con h5py, dipendenza approvata l'11/10, 0 CVE note su
    OSV). Copertura 100% delle celle anche 60-75 N (ottobre 2026, gennaio 2003, febbraio 2019).
    Codice: `src/dwf/data/imerg.py`, `scripts/scarica_imerg.py`, `tests/test_imerg.py`; store
    `datasets/imerg_late_6h.zarr` (`tp_imerg` in m, allineamento "precedente"), si ferma sotto
    80 GB liberi.
    Prova gennaio 2019 (11/10): 124/124 slot, 0 errori, 13,9 min (~6,7 s a slot con 4 worker:
    2002-2026 ~67 h). Contro ERA5 tp 6h: dominio rapporto IMERG/ERA5 0,72, corr 0,61; 60-75 N
    0,39; Alpi 0,47; Dolomiti 0,25 (freq >=1 mm 0,031 contro 0,156), ma corr della serie media
    Dolomiti 0,71. In inverno sulle Alpi IMERG vede i tempi giusti ma sottostima molto la neve:
    provare un mese estivo e uno autunnale prima del download completo.
    Luglio 2019: rapporto Dolomiti 0,90 ma corr celle 0,31 (temporali mal posizionati);
    novembre 2019 (mese nevoso): Dolomiti rapporto 0,94, corr celle 0,76, corr serie 0,93,
    freq >=1 mm 0,354 contro 0,444; 60-75 N resta sotto (0,48). Decisione: download completo
    2002-oggi avviato l'11/10 sera (`datasets/imerg_late_6h.zarr`, log
    `%TEMP%\dwf_bench\imerg_completo.log`, ~3 giorni). Poi corsa "baseline 6h + IMERG".
13. [x] **Valutazione per quota della baseline 6h** (11/10, `valutazione_quota_val.npz`):
    dominio t2m MAE 1,06 C, sf-fraction 0,0605, tp 6h MAE 0,84 mm; Dolomiti t2m 1,28 C
    (da 0,95 a +6 h a 1,58 a +54 h), sf-fraction 0,111 (0,155 a 700-1200 m, bias +0,059).
    Non confrontabile con i modelli a 1 h per tp/sf (accumulo diverso).

### 2. Fine della corsa costa (~10/10)

1. [x] Confronto costa contro sole (09/10): costa esclusa, ricetta fissata = H9 + sole.
2. [x] **H senza pioggia e neve in ingresso** (09-10/10, esito al passo 4.1): `configs/h_feat_4_senza_pioggia.yaml`
   = sole con `features.exclude_input_variables: [tp, sf]` (nuova opzione, vuota di default ed
   esclusa dall'impronta; impronte delle corse esistenti verificate invariate). 448 canali
   contro 496; `tp`/`sf` restano bersagli e hanno ancora le statistiche; `occurrence_anchor_logit`
   e' 0, quindi nessuna pioggia passata entra nemmeno dall'ancoraggio. A fine corsa:
   log + `valuta_per_quota.py --config configs/h_feat_1_sole.yaml --config configs/h_feat_4_senza_pioggia.yaml`.

### 3. Store ERA5 a 6 ore (download completato 10/10)

1. [x] Verifica dello store `datasets/era5_slots_g_6h.zarr`: gate superato il 10/10 (vedi 1.6).
2. [x] Config baseline a 6h (`configs/h_6h_base.yaml`; `accum_window_hours: 6`,
   `accum_alignment: precedente`,
   `zarr_name: era5_slots_g_6h.zarr`) con impronta dati nuova; statistiche ricalcolate.

### 4. Ingressi di pioggia e baseline a 6 ore

1. [x] Esito di "H senza pioggia in ingresso" contro la ricetta fissata (10/10): val 1,2913
   contro 1,2980; dominio intero tutte le metriche entro ±1% (neve +0,66% [-0,46, +1,91]),
   ma neve Dolomiti +3,12% [+0,74, +5,28] e dominio 1200-1700 m +1,70% [+0,07, +3,77]:
   per il contratto "respinta". Decisione dell'autore: baseline 6h senza `tp`/`sf` in
   ingresso (l'unica eseguibile in tempo reale oggi); la fonte osservata del passo 4.2 si
   prova dopo come aggiunta contro questa baseline.
2. [ ] Fonte osservata di precipitazione in tempo reale (ora necessaria per recuperare la
   neve sulle Dolomiti; in P per D5, fase A7). Scelta l'11/10: **IMERG Late V07** (vedi 1.12; copre anche 60-75 N,
   archivio dal 1998, ~15 h di ritardo). Scartati per archivio corto o accesso: CMORPH, OPERA,
   H SAF, GSMaP (riserva). Prove di gennaio, luglio e novembre 2019 fatte (vedi 1.12); download
   2002-oggi in corso; poi corsa "baseline 6h + IMERG" contro la baseline.
   **Problema da risolvere prima dell'uso in tempo reale:** IMERG Late esce ~15 h dopo, le
   analisi IFS ~6-11 h: all'emissione gli ultimi 2-3 slot di IMERG della finestra mancano.
   Va deciso e provato in addestramento (mascheramento casuale degli slot IMERG piu' recenti
   con canale di disponibilita', oppure finestra che finisce all'ultimo slot IMERG con
   scadenze piu' lunghe). Senza questo la corsa IMERG non e' eseguibile in tempo reale. Va
   addestrata con la stessa
   fonte osservata, non con ERA5, e coprire tutto lo storico usato.
3. [x] **Baseline a 6 ore** sulla XPU (10/10 16:59 - 11/10 12:47, migliore epoca 39, val 1,0350;
   `configs/h_6h_base.yaml`,
   log `registro/20261010_165914_58924_train_model.log`, statistiche ricalcolate) con la ricetta e gli ingressi decisi. Bersaglio della
   pioggia a 6 ore: la loss non e' confrontabile con le corse precedenti, temperatura,
   nuvole e vento si'. Diventa il riferimento di tutto cio' che segue.
4. [ ] Valutazione completa: per quota (fatta), neve sulle 24 ore (passo 1.9, fatta), confronto
   con le stazioni al punto: `scripts/verifica_stazioni.py` (11/10) confronta modello ed ERA5
   con le stazioni entro 60 km (ARPAV, Bolzano, GeoSphere) per T con correzione di quota e
   pioggia 6 h; lettore `src/dwf/osservazioni.py` (UTC, convenzioni di ogni fonte documentate).

### 5. Catena in tempo reale

1. [x] 21 slot consecutivi di analisi IFS: `src/dwf/data/finestra_ifs.py` unisce gli archivi
   storico e operativo e sceglie l'ultima sequenza completa; all'11/10 sera l'ultima analisi
   aveva ~11 h (06 UTC). Era: 21 slot consecutivi di analisi IFS (raccolta continua; il backfill AWS del passo 1.4
   copre gli avvii a freddo). Misurare l'anzianita' degli ingressi all'emissione.
2. [ ] Correzione degli ingressi IFS: **media fatta l'11/10** (scarto per variabile, ora e cella,
   fuori validazione; MAE di T Dolomiti 1,80 -> 1,56 C, ERA5 1,29; attiva in esercizio).
   Resta il residuo: varianza o breve fine-tuning (entra in P solo se fatto entro il 31/10,
   fase A1). Testo originale: verso il clima di ERA5 (media e varianza per canale,
   mese e cella, dal passo 1.6) oppure breve fine-tuning della baseline sulle analisi IFS
   dal 21/11/2025, escludendo il periodo di validazione (01/02-02/04/2026) e trattando la
   50r1 come discontinuita'. Scegliere sulla validazione.
3. [x] **Prima previsione reale** (11/10, `scripts/previsione_operativa.py`, uscita in
   `datasets/previsioni/<init>_<modello>.csv/.json` con provenienza e limiti). Difetto trovato e
   corretto: le analisi IFS arrivano in kelvin, la pipeline lavora in gradi Celsius
   (`to_working_units`); senza conversione p(prec) era 0,99 ovunque. Altro difetto corretto:
   `predict_window` non passava le longitudini (servono ai canali solari). Controllo sul
   01/03/2026 con la stessa finestra: ingressi IFS contro ERA5 costano +0,21 C di MAE a +6 h e
   +0,07 C a +54 h (misura del passo 5.2). Era: finestra che termina all'ultima analisi pubblicata, uscite
   nelle unita' del contratto (temperatura, nuvole, vento, pioggia, neve), previsione al punto
   con correzione di quota, origine, emissione, validita' e anzianita' dei dati in chiaro.
4. [x] Collector: aggiungere gli step di previsione IFS alle scadenze di H, solo come
   riferimento di verifica (12/10, commit 4ead212, raccolta avviata; fase A5).
5. [ ] Verifica continua contro stazioni e contro IFS sulle stesse scadenze. La verifica
   prospettica del contratto e' l'**inverno 2026-27**: la catena deve girare dal 01/11/2026
   (contratto, sezione 6). Per P servono anche: aggiornamento mensile delle stazioni (Bolzano,
   ARPAV, GeoSphere con `--aggiorna`, MeteoSvizzera, DWD; tengono lo storico online),
   Meteotrentino almeno ogni 6 giorni (D3), archivio delle previsioni emesse, verifica contro ERA5
   appena disponibile, previsioni IFS alla stessa scadenza (passo 5.4) e un rapporto mensile.

### 6. Previsione al punto oltre i 0,25 gradi

1. [ ] Gradiente termico stagionale e inversioni di fondovalle stimati dalle stazioni, al
   posto del valore annuo; confronto con il gradiente dinamico da `t850`/`t2m` (limitato).
2. [ ] Fase pioggia/neve alla quota reale con la temperatura di bulbo umido.
3. [x] **Stazioni di tutti i paesi confinanti** (11/10, `src/dwf/data/stazioni.py`, test in
   `tests/test_stazioni.py`, dati in `datasets/stazioni/<fonte>/` con `anagrafica.json`):
   - Austria: GeoSphere (`scarica_stazioni_geosphere.py`, 60 km, gia' presente);
   - Italia: ARPAV orari dal 2010 (`scarica_stazioni_arpav.py`, 60 km, CC BY 4.0, CSV per
     stazione-anno dal visualizzatore pubblico, ora solare UTC+1, `>>` mancante) e Provincia
     di Bolzano a 10 minuti dal 30/06/2021 (`scarica_stazioni_bolzano.py`, 60 km, CC0, con
     altezza neve HS sulle stazioni in quota);
   - Svizzera: MeteoSvizzera OGD SwissMetNet giornaliero e orario dal 2000 e rete manuale con
     neve fresca 6-6 UTC e altezza neve (`scarica_stazioni_meteoswiss.py`, 250 km, CC BY 4.0);
   - Germania: DWD CDC giornalieri `kl`/`more_precip` (neve fresca e altezza neve) e orari
     temperatura/precipitazione (`scarica_stazioni_dwd.py`, 250 km, CC BY 4.0; usa i
     certificati di `certifi`).
   Svizzera e Germania distano 125-250 km da PDI: servono per la verifica alpina per quota,
   non al punto. Mancano: neve ARPAV (rete nivometrica separata). Meteotrentino: vedi D3. Prossimo: lettore unico delle serie per la verifica al punto e per quota.
   Aggiornamento 11/10: lettore fatto per ARPAV, Bolzano e GeoSphere (`src/dwf/osservazioni.py`);
   la rete neve ARPAV non e' esposta (pagine e API del portale ARPAV: 504) e resta una lacuna,
   coperta vicino a PDI dalle stazioni HS di Bolzano. Svizzera e DWD da aggiungere al lettore
   per la verifica per quota sulle Alpi.
   **Controllo del 13/10** (`scripts/controlla_stazioni.py`, tabella in
   `datasets/stazioni/controllo_stazioni.csv`; confronto con ERA5 nel 2021-22, fuori da
   validazione e R, temperatura corretta di 6,5 C/km per la quota):
   | Fonte | Stazioni orarie | Periodo | Anni pieni (mediana) | T corr con ERA5 (mediana) | Pioggia 6 h corr |
   |---|---|---|---|---|---|
   | ARPAV (60 km) | 50 di 53 con T | 2010 -> 02/10/2026 | 16 | 0,96 | 0,63 |
   | Bolzano (60 km) | 21 | 31/05/2021 -> oggi | 4 | 0,96 | 0,55 (dopo la correzione) |
   | GeoSphere (60 km) | 8 | 2002 -> oggi | 24 | 0,97 | 0,64 |
   | MeteoSvizzera SMN (250 km) | 24 | 2000 -> oggi | 20 | 0,95 | 0,64 |
   | DWD (250 km) | 51 | fino al 1947 -> oggi | 19 | 0,99 | 0,60 |
   Neve osservata giornaliera: MeteoSvizzera manuale (43 stazioni, neve fresca 06-06 UTC, molte
   dagli anni '60-'70), DWD `more_precip` (662 archivi, non ancora letti), Meteotrentino (A10).
   Orari: il ritardo che massimizza la correlazione con ERA5 e' 0 h per la maggioranza delle
   stazioni di ogni fonte (fusi orari letti correttamente). Problemi trovati e corretti il
   13/10 in `osservazioni.py`: (1) **la pioggia di Bolzano non veniva letta** (arriva a 5
   minuti, il lettore aspettava 6 valori da 10 minuti per ora): ora 850-1200 mm/anno nelle 12
   stazioni con pluviometro; la verifica al punto dell'11/10 era quindi senza pioggia di
   Bolzano; (2) valori impossibili scartati (Passo Poma 2022: 332,7 C, -248,9 C, con mesi
   vuoti; dopo il filtro la sua correlazione sale da 0,45 a 0,87). Restano: stazioni di cresta (Corvatsch, Zugspitze, Cima Pisciadu', Weissfluhjoch,
   Mondeval) con +1,3...+2,5 C contro ERA5 corretto e corr 0,84-0,89: il gradiente fisso non
   vale per vette e inversioni, non sono errori dei dati, ma vanno escluse o trattate a parte
   nella verifica per quota; 91 ore bloccate nel DWD; legenda dei flag GeoSphere (risultato 5
   della caccia agli errori) ancora ignota; per MeteoSvizzera oraria la convenzione
   dell'istante (inizio o fine dell'ora) non e' dichiarata nel file. Lettori MeteoSvizzera e
   DWD per ora solo nello script di controllo: da portare in `osservazioni.py` (fase B2).
4. [ ] Correzione statistica al punto (EMOS/MOS) addestrata su previsioni passate di H
   (hindcast su ERA5) contro stazioni: H resta puro. Servono almeno 2-3 anni di stazioni.
   Fuori da P (fase B5): cambierebbe l'uscita del modello congelato.
5. [ ] Downscaling appreso verso CERRA (Copernicus, 5,5 km, CC-BY, con neve): U-Net residua
   su ritaglio alpino come secondo stadio. H annidato ad alta risoluzione solo se non basta.

### 7. Loss per la neve (sulla baseline a 6 ore)

1. [x] Teste probabilistiche per le soglie di SWE 1/10/20 mm (fatte in A3, nella ricetta di T0
   e della finale): Brier e affidabilita' come metriche primarie dal contratto.
   PRIORITARIO (11/10): la baseline 6h ha POD 0,20 a 10 mm e ~0 a 20 mm sulle Dolomiti (1.9).
   Entro il 31/10 (fase A3), sulla XPU dopo `h_6h_muon_testa`.
2. [ ] Decodifica operativa di pioggia/neve verificata (occorrenza x quantita' x frazione,
   trasformazioni inverse, unita', neve mista) prima di usarla come metrica.
3. [ ] **In calendario come prova C (A14, 25/10; dal 27/10 termine e peso dalla ricerca
   automatica sulla validazione).** Norme dei gradienti misurate sul layout scelto (`scripts/misura_norme_perdita.py`),
   poi un termine per corsa: termini disponibili spectral, gradient, tendency,
   water_budget (oggi non e' un bilancio in mm), elevation_bias; pesi a zero se non motivati.
   Riprendere `logs/norme_perdita_f_fold00.json` e le proposte nell'archivio (peso neve 2,0
   da gradienti, mai validato).
4. [ ] Candidati dai paper (06/10): supervisione spettrale per variabili a molti zeri
   (arXiv:2606.08563), pesi da eventi osservati (arXiv:2606.25937).
5. [ ] Audit di `mae_mm_tutti` (pioggia su tutti i punti peggiore della persistenza nel
   report del 25/09) con decodifica esplicita; decidere se spegnere per default la
   calibrazione isotonica in `evaluate_model.py` (nessun beneficio robusto il 25/09).

### 8. Clima recente

1. [ ] Evoluzione osservata nelle Dolomiti da fonti documentate (ARPAV, Meteotrentino,
   province, Matiu et al. 2021): quota neve, zero termico, neve fresca, manto, separati.
2. [ ] Errori per inverni recenti, quote e regimi termici (neve umida, transizione).
3. [ ] Walk-forward: storico completo contro finestre recenti o campionamento che pesa il
   recente, senza perdere gli eventi rari; poi cadenza di aggiornamento, promozione e rollback.

### 9. Sette giorni e finestra piu' ampia

1. [ ] Configurazione a 28 slot di uscita (+6...+168 h), nessun look-ahead; memoria e tempo
   per passo misurati prima di 40 epoche; baseline persistenza diurna e climatologia. Abilita
   la neve a 72 h del contratto (soglia >= 30 mm, piu' q90/q99 locali). In P per D5 (fase A8).
2. [ ] **Allargare il dominio** verso ovest e nord (a 4-7 giorni il tempo sulle Dolomiti
   dipende da masse d'aria oltre 40 W), fino al globo se serve; valutare una storia d'ingresso
   piu' lunga dei 21 slot. Decisione dell'autore: solo a catena in tempo reale funzionante.
3. [ ] Da paper: self-output fine-tuning per previsioni a passi (arXiv:2607.21080), decoder
   continuo per scadenza (CSTF, arXiv:2608.25823).

### 10. Accettazione ed esercizio

1. [ ] Ricetta congelata; apertura unica del periodo riservato R e verifica prospettica P.
   Passi espliciti richiesti dal contratto (sezione 6), mai fatti finora:
   a. addestrare il **modello di verifica R** con dati solo fino al 22/09/2023;
   b. valutarlo una sola volta su R (01/10/2023-30/09/2025) contro ERA5, stazioni
      (ARPAV dal 2010, GeoSphere, MeteoSvizzera, DWD, Bolzano dal 2021) e riferimenti
      (persistenza, climatologia, IFS alla stessa scadenza se l'archivio delle previsioni
      ECMWF copre il periodo: da verificare);
   c. riaddestrare il **modello di esercizio** su tutto il periodo;
   d. metriche del contratto non ancora implementate: Brier Skill Score contro la
      climatologia locale per punto e mese, diagramma di affidabilita', SEEPS sulle 24 h,
      intervalli al 95% per la neve. Pronte per il primo rapporto mensile di P (fase B2).
   Calendario: a-b durante P (fase B4), c dopo P (fase C2).
2. [ ] Replay senza look-ahead con solo dati gia' pubblicati a ogni emissione; confronto con
   IFS, persistenza diurna e climatologia su stesse scadenze e accumuli; stazioni indipendenti.
3. [ ] Esercizio quotidiano per un periodo concordato: e' la verifica P (01/11/2026-30/04/2027,
   fasi A5 e B1). Latenza, dati mancanti o vecchi con
   errore esplicito, log, recupero delle corse saltate.
4. [ ] Output pubblicato: orari UTC e locali, accumuli, unita', incertezza, provenienza, limiti
   in montagna; centimetri di neve solo come convenzione dichiarata (densita' non verificata).
5. [ ] Rifare H7 (drop path + LayerScale) sulla ricetta finale con molte passate sui dati.
6. [ ] Valutare quantizzazione INT8 per l'inferenza (OpenVINO, arXiv:2610.02511) contro float.

## Backlog: non blocca la sequenza

- Feature candidate (07/10), da decidere dopo la baseline: derivate termodinamiche (bulbo
  umido, umidita' relativa, `t850 - t2m`, zero termico; nessun download), sollevamento
  orografico (vento sul pendio), densita' della neve `rsn` e stato del suolo (`skt`, `sot`,
  `vsw`), `t`/`q` a 925 e 700 hPa, tipo di suolo e vegetazione statici. Ogni variabile
  dinamica deve esistere anche nelle analisi IFS in tempo reale. ~20 h di XPU per prova.
- Satellite: **Meteosat non e' scartato**. `raw_meteosat_clm_full` (13 GB) e
  `msg_clm_griglia.zarr` (2,5 GB) restano per il traduttore da satellite (prototipo su `tcc`
  da NWC SAF, punto di partenza `src/dwf/fusione_satellite/`; leggere prima GraphDOP,
  arXiv:2412.15687) e come possibile fonte osservata di precipitazione (H SAF). Chiarire
  prima dell'uso la discrepanza dei conteggi (25.727 validate contro 25.679 + 60 scritte).
- Seconda analisi indipendente GFS/GDAS (NOAA): misura del disaccordo fra fonti.
- Infrastruttura: `window_block` nello YAML e suo costo statistico; perche' piu' worker non
  accelerano la lettura; rimisurare a macchina libera sink, LayerScale, embedding e decoder;
  bf16 su XPU rinviato dall'autore il 06/10 (Muon in prova dall'11/10, fase A2); pulizia delle vecchie cache
  `__pycache__`.

## Problemi noti da chiudere

- [ ] `scripts/scarica_neve_satellite.py` come lavoro giornaliero: vuole `--from 2002-01-01`,
      rilegge tutto il catalogo ed esce sempre con 1 per i 18 giorni mai disponibili (27/10).
- [ ] Continuita' del prodotto nuvole Meteosat (MSG CLM) col passaggio a MTG: da verificare.
- [ ] `scripts/evaluate_model.py` non passa `deterministic_crops=True`: in quello script la
      mascheratura di IMERG e il ritardo della neve da satellite sono casuali (non in
      `valuta_per_quota.py`, che decide). Bassa priorita' (segnalato il 26/10).
- [ ] Commento di `_durate` in `src/dwf/models/losses.py` non aggiornato (cosmetico, 26/10).
- [ ] Test intermittente della suite (1 su 5 il 25/09): ripetere con `-rf` fino a catturarlo.
- [ ] `tests/test_solar.py` riscritto prima del 25/09: verificare che confronti con valori
      astronomici indipendenti, non solo coerenza interna.
- [x] Token CDS scritto in chiaro in una conversazione di agosto: ruotato subito dopo (conferma dell'autore, 25/10).
- [ ] Confronti storici: prima di riusarli, verificare gli snapshot di codice e il caso di
      broadcasting della loss corretto il 02/10 (`agent/research/2026-09-30_verifica_loss_broadcast.md`).
- [ ] Editor che risalva copie vecchie: successo il 25/09, il 07/10, l'08/10 e l'11/10 sera
      (todo riportato al 10/10; copia salvata in `%TEMP%\dwf_bench\todo_stale_20261011_1948.md`,
      ripristinato da git). Prima di modificare un file, confrontare disco e `git diff`; dopo
      ogni modifica importante, commit. Chiudere le schede vecchie del todo nell'editor.
- Caccia agli errori del 12/10 (`agent/research/2026-10-12_caccia_errori.md`):
  - [x] Test dell'impronta legacy rotto (risultato 4) e, trovato verificandolo, impronta di
        tutte le config cambiata dal nuovo campo `muon_per_testa` (commit `1378973`):
        corretti l'11/10 sera, l'impronta di `h_6h_base` torna uguale a quella salvata.
  - [ ] Bootstrap a blocchi (risultato 1): i blocchi sono per giorno d'inizio, ma ogni
        finestra verifica fino a +54 h e il confronto somma le scadenze, quindi blocchi
        vicini condividono istanti verificati e gli intervalli sono un po' troppo stretti.
        Correggere in fase B2 (blocchi sugli istanti verificati o separati da 54 h); gli
        intervalli gia' riportati restano indicativi, le decisioni passate erano su margini
        netti o prese dall'autore.
  - [x] Cache di `valuta_per_quota.py` senza identita' del checkpoint (risultato 2): ora
        salva l'impronta SHA-256 di `weights.npz` e ricalcola se cambia (11/10 sera). Le
        cache esistenti, senza impronta, vengono ricalcolate alla prossima valutazione.
  - [ ] Neve: conteggio dei giorni indipendenti con evento (>= 15 per soglia) e intervalli
        bootstrap per POD/FAR/bias/SEDI (risultato 3): fanno parte della fase B2; i 432
        eventi a 20 mm sulle Dolomiti sono celle-giorno, non giorni.
  - [ ] Flag di qualita' GeoSphere `tl_flag`/`rr_flag` ignorati dal lettore (risultato 5,
        sospetto): recuperare la legenda ufficiale dei codici 10/20 e filtrare in lettura.
  - [x] Previsione operativa senza nuvolosita' e vento (risultato 6): aggiunti a `Forecast`
        e a CSV/JSON (`nuvolosita_pct`, `u10`, `v10`, `vento_ms`, `vento_da_gradi`, direzione
        di provenienza calcolata dopo l'interpolazione delle componenti). Provato l'11/10 sera
        sulle analisi IFS delle 06 UTC.
  - [x] `scripts/verifica_campagna.py` non passava `input_layout` e dava per non lanciabile
        ogni WindowGist con mixer temporale (risultato 7): corretto l'11/10 sera.
  - [ ] Cache delle statistiche di normalizzazione senza contenuto o data dei chunk
        nell'impronta (risultato 8): rischio solo se uno store viene riscritto a dimensione
        invariata. Da sistemare prima di riscrivere uno store esistente.
  - [ ] Brier Skill Score salvato da `evaluate.py` con riferimento la frequenza osservata
        nello stesso split, non la climatologia locale del contratto (risultato 9): fase B2.
  - [x] Checkpoint scritto senza scrittura atomica (risultato 10): pesi e metadati ora su
        file temporaneo e rinomina; resta solo l'istante fra le due rinomine.
  - [ ] Pannello web delle corse (`src/dwf/runs.py`, non usato nel flusso attuale):
        cartelle orfane senza `run.json` (risultato 11) e corsa fermata dall'early stopping
        mostrata come interrotta (risultato 12). Bassa priorita'.
  - [x] `ferma()` ignorava l'esito di `taskkill` (risultato 13): ora segnala l'errore se il
        processo e' ancora vivo.
  - [x] `ClienteCdse` inviava il token anche a un URL iniziale non CDSE (risultato 14):
        ora controlla l'host prima della prima richiesta, con test.

## Documenti e git

- [ ] Report per ogni esperimento chiuso, interrotto o escluso, con config, seme, dati,
      codice, comando, metriche per target e scadenza, costo, limiti e decisione.
- [x] Riscrivere `agent/STATE.md` (23/11: stato in un paragrafo, il resto storico; dettagli in
      `agent/HANDOFF.md` sezioni 2-4); `agent/PLAN.md` e' superato da questo file.
- [x] `agent/DECISIONS.md`: D13-D24 il 21/10, D25-D35 (24/10-23/11) il 23/11.
- [ ] Riconciliare le voci storiche di `agent/PLAN.md` e degli archivi del todo con un esito
      ciascuna (conclusa, assorbita, da fare, rinviata).
- [x] Rapporto di chiusura della campagna H (prove, decisioni, numeri fino al congelamento):
      `agent/research/2026-11-23_chiusura_campagna_h.md`.
- [x] Branch locali: tutti contenuti in `sposta-su-onedrive` (verificato il 23/11); nessun push
      (il branch non va su GitHub, autore 23/11), nessun merge.
