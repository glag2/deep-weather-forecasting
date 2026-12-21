# Presentazione: cosa contiene e come si rigenera

Presentazione tecnica del progetto per un pubblico misto (anche fuori dall'IA e dalla
meteorologia): 15 diapositive in inglese, GIF e figure con dati reali, note del relatore in PDF.
Rifatta il 21/12/2026 attorno ai dati e alla ricetta in addestramento (vedi l'aggiornamento sotto).

| File | Cosa |
|---|---|
| `deep_weather_forecasting.pptx` | la presentazione da usare (PowerPoint, transizioni Morph); **da rigenerare**: il PPTX del 06/12 non c'e' piu' e su questo PC manca PowerPoint |
| `deep_weather_forecasting_speaker_notes.pdf` | le note: cosa c'e' sullo schermo, cosa dire, le basi da spiegare, numeri e fonti, domande probabili |
| `media/` | GIF e grafici delle diapositive, fuori da git (li rigenerano gli script); restano versionati i JSON dei numeri (`confronto_ifs.json`, `risultati_r.json`, `decisioni.json`, `innesto_errore_per_giorno.json`, `addestramento_errori.json`, `traiettorie.json`) |
| `anteprime/` | passaggi intermedi, fuori da git: l'ODP, `transizioni.json`, le diapositive in PNG e l'HTML delle note |

Gli script stanno in [`scripts/presentazione/`](../../scripts/presentazione/); ognuno ha uso e
fonti nel proprio docstring. Con le stesse figure `punto_della_situazione.py` scrive, in italiano,
il punto della situazione [../2026-12-02_punto_della_situazione.pdf](../2026-12-02_punto_della_situazione.pdf)
(non aggiornato il 21/12).

## Regole del contenuto

Decisioni dell'autore (25/11/2026, completate il 03/12, il 06/12 e il 21/12), da rispettare a ogni modifica:

- tutto in inglese; poche parole e molte immagini; il titolo di ogni diapositiva e' un'affermazione
  col messaggio, la figura sotto ne e' la prova (assertion-evidence);
- il modello si chiama **WindowGist**: mai codici interni nelle diapositive, nelle figure o nelle
  note (H, G, G2, P, R, numeri di fold, nomi delle corse, codici delle decisioni come D44, percorsi
  di file); INCA e' una fonte di dati a 1 km di WindowGist e fa parte del progetto: mai "new",
  "added", "innesto", "nest" ne' "grafted" (03/12);
- meno fumo e piu' sostanza: affermazioni concrete, con numeri verificabili sulle fonti;
- tutto il testo almeno a 11 pt alla dimensione della diapositiva, anche nelle figure: i pt della
  figura per la larghezza mostrata, divisa per la larghezza della figura (le figure disegnate grandi
  quanto il loro riquadro con `grafica.figura_cm` hanno i pt proiettati);
- tavolozza "Dolomiti" moderna, tutta in `grafica.py` (grigi pietra, corallo, turchese; niente
  beige o marrone); caratteri Segoe UI e Bahnschrift;
- GIF lente e lunghe, sempre con dati reali; in tutte le GIF si muovono mappe, cursori, barre e
  flussi, mai le scritte;
- il discorso dura 25,0 minuti: la somma dei tempi suggeriti nelle note;
- il portatile resta anonimo (nessun modello di processore, scheda grafica o memoria);
- il punto d'interesse nelle Dolomiti non si nomina ne' si segna: niente nome del paese, coordinate,
  quota o stazioni vicine nelle diapositive, nelle figure e nelle note (21/12); si dice "the
  Dolomites" o "valley stations".

## Diapositive e figure

| # | Diapositiva | Figura | Script | Dati | Stato al 21/12 |
|---|---|---|---|---|---|
| 1 | Cover | `01_titolo_nuvole.gif`, `00_velo.png` | `gif_titolo.py --store msg_clm_griglia_2004.zarr --da 2026-03-03T00 --a 2026-03-12T18` | nuvole Meteosat (storico 2004-2026) | rifatta |
| 2 | Idea | solo testo | | fold di addestramento della ricetta corrente | |
| 3 | Data | `04_dati_strati.gif` | `gif_dati.py --istante 2026-03-12T00` | store d'ingresso, stazioni, INCA v1 | rifatta |
| 4 | Grids | `05_dati_griglie.png` | `figure_dati.py --solo griglie` | ERA5 globale, rilievo, stazioni, INCA v1 | nuova |
| 5 | Sources | `05_dati_fonti.png` | `figure_dati.py --solo fonti` | assi dei tempi degli store, ritardi di `docs/OPERATIVITA.md` sez. 3, `metadata.json` del fold | nuova |
| 6 | Window | `05_dati_finestra.png` | `figure_dati.py --solo finestra` | config della ricetta corrente | nuova |
| 7 | Channels | `05_dati_canali.png` | `figure_dati.py --solo canali` | `metadata.json` del fold (gruppi di canali) | nuova |
| 8 | Data problem | solo testo | | numeri misurati nel progetto; fonti e periodi nelle note del relatore | |
| 9 | Model | `07_schema_rete.gif` | `gif_schema_rete.py` | ingressi reali del 12/03/2026 (IFS globale, IFS regionale, INCA, stazioni); nessuna rete caricata | nuova |
| 10 | Test | `06_decisioni.png` | `grafici_decisioni.py --solo-grafici` | `media/decisioni.json` | ridisegnata dal JSON |
| 11 | Training | solo testo | | avanzamento della corsa in addestramento, scritto a mano | da aggiornare a fine corsa |
| 12 | Results (modello di novembre) | `09_r_temperatura.png`, `09_r_neve.png` | `grafici_risultati.py --solo-grafici` | `media/risultati_r.json` | ridisegnata dal JSON |
| 13 | Against the professionals | `10_confronto_ampio.png` | `confronto_ifs.py --solo-grafici` | `media/confronto_ifs.json` | ridisegnata dal JSON |
| 14 | A finer lens | `11_errore_per_giorno.png` | `grafici_decisioni.py --solo-grafici` | `media/innesto_errore_per_giorno.json` | ridisegnata dal JSON |
| 15 | What's next | solo testo | | | |

I testi delle diapositive stanno in `contenuti.py`, quelli delle note in `note_relatore.py`. I
numeri del confronto con IFS (diapositiva 13 e note) si leggono da `media/confronto_ifs.json`:
dopo un nuovo `confronto_ifs.py` vanno ricontrollate le frasi che giudicano (per esempio
"on par", "IFS better") e il titolo. I giorni significativi delle note si leggono dal JSON.

## Come si ricostruisce

Dalla radice del repository, un passo alla volta (lanciare uno script `.ps1` da `%TEMP%` con `&`
a volte non fa nulla: meglio i comandi qui sotto):

```powershell
cd "<cartella del repo>"
$env:PYTHONPATH = "$PWD\src;$PWD;$PWD\scripts\presentazione"; $env:OPENBLAS_NUM_THREADS = '1'
# 1. le figure da aggiornare (vedi la tabella), per esempio:
.\.venv\Scripts\python.exe scripts\presentazione\figure_dati.py --readme
.\.venv\Scripts\python.exe scripts\presentazione\gif_dati.py --readme
.\.venv\Scripts\python.exe scripts\presentazione\gif_schema_rete.py --readme
.\.venv\Scripts\python.exe scripts\presentazione\grafici_decisioni.py --solo-grafici
# 2. ODP intermedio e transizioni
.\.venv\Scripts\python.exe scripts\presentazione\costruisci_presentazione.py
# 3. PowerPoint e anteprime delle diapositive (serve PowerPoint installato)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\presentazione\esporta.ps1 -Pptx -Diapositive
# 4. note del relatore: HTML con le anteprime, poi PDF
.\.venv\Scripts\python.exe scripts\presentazione\note_relatore.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\presentazione\esporta.ps1 -Pdf
```

`--readme` copia le figure dei dati e lo schema della rete anche in `image/README/`, dove le usa il
README del progetto.

## Attenzione

- **PowerPoint.** `esporta.ps1` usa PowerPoint via COM, che si aggancia all'istanza aperta
  dall'utente. Se `deep_weather_forecasting.pptx` e' aperto, il salvataggio fallisce: esportare con
  `-PercorsoPptx docs\presentazione\anteprime\bozza.pptx` e copiarlo dopo che e' stato chiuso.
  Lo script chiude PowerPoint solo se non ha altri documenti aperti.
- **PDF delle note.** Lo stampa Edge senza finestra (modalita' autorizzata dall'autore), con un
  profilo temporaneo separato da quello dell'utente. Word non va bene: nell'istanza
  d'automazione la richiesta dell'etichetta di riservatezza resta invisibile e il salvataggio non
  finisce.
- **Transizioni.** Gli oggetti con lo stesso nome `!!...` in due diapositive consecutive si
  trasformano l'uno nell'altro con Morph; quelli chiamati `cascata NN` entrano uno dopo l'altro.
  Effetti e durate stanno in `anteprime/transizioni.json`, scritto da `costruisci_presentazione.py`.
- **GIF.** `grafica.salva_gif` usa una tavolozza comune a tutti i fotogrammi, con voci riservate
  ai colori di marca. Per controllarne una, estrarre qualche fotogramma con PIL
  (`Image.open(...).seek(n)`) e guardarlo.
- **Carico.** `gif_addestramento.py` e `traccia_rete.py` caricano reti, altri leggono gli store
  ERA5: sempre `OPENBLAS_NUM_THREADS=1`, e niente reti mentre la macchina addestra.

## Aggiornamento del 21/12/2026

Richiesta dell'autore: presentazione rifatta, piu' immagini sui dati, nessuna menzione del punto
d'interesse, la GIF dell'architettura anche nel README del progetto.

- **Mazzo nuovo, 15 diapositive, 25,0 minuti**: idea; cinque diapositive sui dati (strati, tre
  griglie, periodi e ritardi delle fonti, finestra, canali); problema dei dati; rete (schema animato);
  metodo; addestramento in corso (solo testo: epoca 8 di 200, migliore perdita di validazione 3,54
  all'epoca 7, numeri provvisori, giudizio solo a fine corsa); risultati, confronto con IFS e INCA del
  modello di novembre, dichiarati come tali; prossimi passi (il P di dicembre e' chiuso senza emissioni
  verificate, il prossimo parte con la nuova ricetta). Tolte la diapositiva del problema (zoom sul
  paese), quella delle scommesse, il primo piano sulle tre stazioni di valle e quella di prova sui
  percorsi.
- **Nuovi script, senza reti**: `figure_dati.py` (quattro figure dei dati da store e `metadata.json`) e
  `gif_schema_rete.py` (schema della rete con ingressi reali; le linee del passo globale sono esempi,
  non pesi misurati). `gif_dati.py` non segna piu' il punto e conta i canali dal `metadata.json` (760).
  `gif_titolo.py` non segna piu' il punto e con `--store` legge lo storico delle nuvole (manca
  `msg_clm_recente.zarr`). `grafici_risultati.py` e `grafici_decisioni.py` hanno `--solo-grafici`, che
  ridisegna dai JSON versionati senza log ne' valutazioni salvate.
- **Controlli fatti**: fotogrammi delle GIF e figure guardati; nessuna occorrenza del punto
  d'interesse nell'HTML delle note; riquadri del mazzo dentro la pagina e senza sovrapposizioni (salvo
  la copertina, com'era); somma dei tempi delle note 25,0 minuti; PDF delle note stampato con Edge.
  L'ODP e' stato reso in PDF con LibreOffice solo come controllo (fuori dal repository).
- **Da rigenerare**: `deep_weather_forecasting.pptx` e le anteprime (`esporta.ps1 -Pptx -Diapositive`),
  poi di nuovo `note_relatore.py` ed `esporta.ps1 -Pdf` per avere le anteprime nelle note: su questo
  PC PowerPoint non e' installato (COM non registrato).
- **Non rigenerabili oggi** (dati assenti dal disco): `02_problema_zoom.gif` (manca `datasets/dem`),
  `03_idea.png`, `06_verifica_fold.gif`, `07_architettura.gif`, `08_curva_apprendimento.png`,
  `08_addestramento.gif`, `11_innesto.gif`, `15_traiettorie.png` (mancano le corse di novembre, i
  loro pesi per epoca e `traccia_rete*.npz`); `09_r_*` e `10_confronto_*` si ridisegnano solo dai JSON.
- **GIF dell'architettura sui tensori veri**: `traccia_rete.py` e `gif_architettura.py` seguono la rete
  di novembre (`network.innesto` come `Innesto`); la nuova ricetta ha INCA integrata (`IncaIntegrata`)
  e la griglia globale (`network.griglia_globale`), quindi vanno adattati prima di tracciarla, a
  addestramento finito. Nelle etichette visibili di `gif_architettura.py` il punto non e' piu' nominato.

## Aggiornamento del 06/12/2026 (notte)

- Diapositiva 15 di prova, chiesta dall'autore il 06/12 ("vediamo come viene"; se funziona si unisce
  al grafico dell'addestramento, anche nella stessa GIF): i sei errori di validazione registrati a
  ogni epoca dalle otto corse a 6 h e 5 giorni del fold 94 (stesse 200 previsioni di validazione),
  ridotti a due componenti con la PCA di numpy (94% e 6% della varianza); a sinistra tutto
  l'addestramento, a destra lo zoom dall'epoca 30. Un minuto in piu': il discorso passa a 26 minuti.
- GIF dell'architettura (diapositiva 8) tornata alla versione ricca del 03/12 (`272c629`, decisione
  dell'autore del 06/12: "va bene ricca di dettagli com'era"): righe con titolo e fino a due righe di
  testo, zoom animato fra la griglia da 28 km e il riquadro INCA, quattro pannelli (tensore corrente,
  attenzione del token di PDI, uscite a +36 h contro ERA5, CMuon su un gradiente vero); 318
  fotogrammi, 34,2 s, 4,11 MB. Note della 8 allineate (quattro pannelli). Le scritte sono a 10-13,5
  pt nella figura, circa 5-6,5 pt alla dimensione della diapositiva: eccezione voluta alla regola
  degli 11 pt (lo era anche la versione semplificata, ~5,4 pt).

P ricongelato alle 19:35 UTC (128 impronte, `38fd619`) e test unico di D41 fatto (19:37-19:58 UTC,
`datasets/valutazioni_corse_ifs/esito_test.json`): corretti i sorgenti; ODP, PPTX, note e punto della
situazione li rifa' il prossimo render, la GIF 06 e' gia' rifatta dal suo script (20:58 UTC):

- diapositiva 13: al posto di "Not yet compared with IFS." l'esito del test, scritto a mano: "Near
  PDI the gain is within the noise (INCA about 1 °C warm). Against IFS on 80 spring–summer forecasts,
  days 1–5 at ARPAV: 2.05 vs 1.80 °C; also reading IFS forecasts, 1.87, ahead on days 1–2." Sono i MAE
  di t2m sui giorni 1-5 alle 67 stazioni ARPAV, sulle coppie con tutte e tre le previsioni e con la
  verita' all'istante (versione con INCA, IFS, terza versione che legge anche le corse IFS). Per farci
  stare la riga, il dettaglio di Auronzo e Santo Stefano nella previsione della GIF resta solo nelle
  note: cinque righe a 11,5 pt nel riquadro di 3,1 cm, al piu' al 97,7% della larghezza (misura del giro
  5, nessuno sforamento in tutta la presentazione);
- note della 13: un paragrafo da dire con l'esito e gli intervalli (−9% [−13, −5] contro la versione
  con INCA, +4% [−8, +17] contro IFS; davanti a IFS nei giorni 1-2, dietro nei 4-5), una voce nei numeri
  (stazioni e pixel, giorni, 8 blocchi contro i 10 di un giudizio fermo) e l'esito anche nelle note
  brevi del PPTX. Per tenere le parole sono uscite dalla 13 la frase sulla griglia da 28 km della
  versione con INCA (resta nei numeri e nelle note della 7) e "on days like these by much more";
- date di P: ricongelato il 06/12, la prova dal vivo conta dall'emissione delle 00 UTC del 07/12/2026
  al 30/04/2027 (prima "entro il 20/12" e "dal 21/12"): striscia della 14, note della 7, 9 e 14,
  paragrafo iniziale delle note e GIF 06 ("judged from the first forecast after the freeze, 7 Dec 2026
  → 30 Apr 2027", barra dal 07/12; scritte ferme, misurate senza store: nessuna fuori tela o sotto
  11 pt);
- parole da dire 4.260 (erano 4.265), tempi suggeriti 25,0 minuti: la 13 ha 381 parole in 2 minuti, la
  7 434 in 2,5;
- punto della situazione: ricongelamento fatto (128 impronte), esito del test di D41 (In breve,
  cronologia, INCA), effetto dell'orografia di IFS nella prova a secco −2,3% alle stazioni e −4,6%
  ai pixel (erano −2,6% e −4,8%, stime del giro 5), disco (0,72 GiB alle 20:17 UTC; una
  cartella fuori dal progetto resa solo online) e prossimi passi (render; ore MeteoSvizzera e 15 corse IFS con il
  disco sopra 3 GB).

## Aggiornamento del 06/12/2026 (sera)

Giro 5 della revisione avversaria, corretti i sorgenti; ODP, PPTX, note e punto della situazione li
rifa' il prossimo render (nessun PNG, GIF o JSON da rifare):

- diapositiva 10, scheda 3: a 11 pt il testo andava su tre righe e "climatology" usciva dalla scheda
  (fino a 7,34 cm, bordo a 6,95, sopra il grafico della neve). La misura del pomeriggio usava le
  larghezze di PIL e non toglieva il rientro del testo nelle schede ad angoli arrotondati (0,29289 x
  raggio 0,2 cm = 0,0586 cm per lato). Ora "fresh-snow skill against climatology, 37 Meteotrentino snow
  fields, day 1", nell'ordine delle schede 1 e 2 (misura, riferimento, dove, quando): due righe, al
  92,7% e al 77,7% della larghezza utile, testo fino a 6,83 cm come nelle schede 1 e 2;
- misure rifatte su tutte le schede e tutti i testi con gli avanzamenti dei caratteri (fontTools; PIL
  solo per Bahnschrift), tarati sul render delle 09:50 (a capo dal 100,30% della larghezza utile, su
  una riga fino al 100,03%), e col rientro delle schede: nessun testo oltre il bordo della sua scheda o
  del suo riquadro, sul piede o su un altro oggetto. Nelle schede 01 della 6, 1-3 della 10 e nella
  striscia della 14 l'ultima riga entra nel margine inferiore, dentro la forma (a 0,12-0,17 cm dal bordo);
- numeri scritti a mano arrotondati una volta sola dal valore pieno: note della 12, PDI dal 6 ottobre
  al 19 novembre "47%" (46,51%; era "46%", da 46,5); note della 8, rete densa contro WindowGist a pari
  taglia "30 to 44%" (29,99%, 34,05% e 44,46% alle epoche 5, 11 e 0, dalle storie di addestramento
  delle due corse; era "45%", calcolato dalla tabella a due decimali); correzione locale sopra IFS,
  scheda della 14 e note, "34.5%" e "38.6%" come li stampa la valutazione (erano "35%", arrotondamento
  di 34,5, e "39%"). Parole e tempi invariati: 4.265 parole, 25,0 minuti;
- punto della situazione: prova a secco del test di D41 sulla validazione fatta (06/12, 16:13-16:19
  UTC), suite completa (16:47-17:23 UTC), decisioni dell'autore della sera (rivale "IFS al punto"
  con l'orografia di IFS, ricongelamento di P la sera del 06/12 con inizio dall'emissione del 07/12,
  disco), la neve che sotto 3 GB non si ferma (guarda il disco ogni 25 giorni elaborati) e i prossimi
  passi nell'ordine deciso, col ricongelamento prima del test unico. Prima del render i fatti del
  punto vanno portati a quel giorno;
- la tabella ARPAV della GIF della diapositiva 13 (`gif_innesto.py`) legge lo store recente delle
  stazioni, quindi per le ARPAV la media dell'ora che finisce allo slot: e' fra i numeri pubblicati con
  la verita' di prima del 06/12, insieme alle note della 11 e della 14 e alla docstring di
  `confronto_ifs.py` (corretta la docstring di `gif_innesto.py`, che la diceva uguale a
  `verifica_p_stazioni.py`).

## Aggiornamento del 06/12/2026 (pomeriggio)

Giro 4 della revisione avversaria, corretti i sorgenti; ODP, PPTX, note e punto della situazione li
rifa' il prossimo render (gia' rifatti i PNG e il JSON elencati qui sotto):

- tutto il testo delle diapositive almeno a 11 pt: in `costruisci_presentazione.py` sezione, note a
  pie' di pagina, etichette, testo delle schede e piede passano a 11 pt (erano 10,5, 9, 10, 10,5 e
  8,5). Per starci: schede della 6 alte 4,75 cm (seconda fila e nota scendono di 0,1 e 0,25 cm),
  della 10 2,95 cm, schede e striscia della 14 ridistribuite (striscia 2,15 cm da 12,4); note a pie'
  di pagina della 10 su due righe, della 11 senza l'elenco delle reti (resta nelle note), della 13 su
  una riga; scheda 2 della 7 "95% jackknife-t since 5 December; 5-day blocks to decide, 10-day for the
  live test" (due righe). Misure con PIL tarate sul render delle 09:50 (una riga = 1,2 x corpo x
  interlinea): nessun testo oltre il suo riquadro, sul piede o su un altro oggetto;
- grafici a 11 pt alla dimensione della diapositiva (erano 7,5-10 pt): `08_curva_apprendimento.png`,
  `09_r_temperatura.png`, `09_r_neve.png`, `10_confronto_ampio.png` e `10_confronto_pdi.png` rifatti
  dai loro script (scritte misurate su ogni figura: nessuna fuori dalla tela o sovrapposta). Per
  starci, scritte piu' corte: "loss (lower is better)", "persistence (last day)", "temperature MAE
  (°C)", "≥ 1 mm" con "fresh-snow skill (BSS)" sull'asse, "vs 37 Meteotrentino fields", "% at the
  bottom: WindowGist against IFS, negative = WindowGist better". Erano gia' almeno a 11 pt
  `06_decisioni.png` e `11_errore_per_giorno.png` (misurati) e, dal codice (corpi da 11 pt in su, figure
  grandi quanto il riquadro), le GIF e `03_idea.png`;
- `confronto_ifs.json` rifatto con sei decimali per le variazioni (`misure(..., decimali=6)`): ogni
  testo arrotonda una volta sola. Con due decimali otto valori a un decimale (punto della situazione)
  sarebbero stati arrotondati due volte, con quattro uno. A un decimale tutto come prima (stesse coppie,
  verificato); cambiano gli interi arrotondati due volte: Alpi orientali, temperatura dei giorni 1-5
  +15% [+1, +29] (14,52% [1,49; 29,22], prima "+14% [+2, +29]"), e nel grafico di PDI la pioggia
  +5% il giorno 1 e +39% il giorno 5 (prima +6% e +38%). La t2m osservata resta quella dei numeri
  pubblicati (vedi sotto);
- titoli delle diapositive 3 e 6 resi affermazioni, anche nelle note: "WindowGist learns the weather
  from 24 years of history, then forecasts every morning from live data only" e "Six design bets
  shaped WindowGist, each backed by a measurement or a paper";
- tempi: diapositiva 7 a 2,5 minuti (442 parole, 177 al minuto), 14 a 1,5 (285, 190); totale 25,0;
- note senza percorsi di file ("recomputed from the saved paired evaluations", "the single evaluation
  of the two held-out years"); parametri della 8 con la norma finale da 256, che chiude il totale
  10.560.049 (traccia della rete, `parametri_moduli`: `output_norm`);
- verita' alle stazioni (decisione dell'autore del 06/12, prima del test di D41): per il test di D41 e
  la verifica di P la temperatura alle stazioni con medie orarie (ARPAV, MeteoSvizzera) e' quella
  all'istante, dalla media delle due ore attorno allo slot; i numeri gia' pubblicati restano con la
  verita' di allora (note della 11 e della 14, docstring di `confronto_ifs.py`);
- punto della situazione: test unico di D41 a blocchi di 10 giorni (8 blocchi, confermati dopo aver
  valutato quelli di 5), giudizio vero la verifica di P fino al 30/04/2027 (il rapporto di gennaio ha
  meno di 10 blocchi ed e' indicativo), D41 finita alle 13:51 UTC per arresto anticipato dopo l'epoca
  39 (migliore la 9, perdita a 1 km di validazione 0,0326), test unico non ancora fatto, verita' alle
  stazioni.

## Aggiornamento del 06/12/2026

- Render programmato delle 09:50 UTC riuscito: PPTX, note e punto della situazione committati in
  `8057b87`, con 17 immagini su 17 col testo alternativo in `descr`. Il marcatore del giorno fa uscire
  subito gli inneschi delle 14:30 e delle 20:30: le correzioni qui sotto chiedono un render a mano.
- Giro 3 della revisione avversaria, corretti i sorgenti (ODP, PPTX, note e punto da rifare):
  - diapositiva 7, scheda 2 e note: i blocchi di 5 giorni valgono per le decisioni del grafico, la
    prova dal vivo usa blocchi di 10 giorni (D44); la scheda resta su due righe (stima con PIL);
  - note della 11: senza il codice interno della decisione, e il testo da dire passa da 313 a 279
    parole (186 al minuto, come le diapositive 10, 12 e 13): tempi invariati, 25 minuti in tutto;
  - punto della situazione al 06/12/2026, con i fatti di quel giorno (correzione locale superata il
    03/12, cronologia fino al 06/12, disco, prossimi passi); il PDF tiene il nome
    `docs/2026-12-02_punto_della_situazione.pdf`, dato da `-PercorsoPdf` (passo 5 e render
    programmato);
  - qui sotto, giro 2: il controllo del testo alternativo non ferma il render, lo segnala nel registro.

## Aggiornamento del 05/12/2026

- Date della prova secondo D43 in diapositive, note e GIF 06: codice e modello si congelano entro il
  20/12, la prova giudica dalla prima previsione dopo il congelamento (al piu' tardi il 21/12) al
  30/04/2027, le previsioni dal 02/12 sono prove a secco.
- Revisione avversaria della sera, testi ricontrollati sulle fonti: ERA5 con dati fino al 31/07/2026,
  35.912 istantanee (`diagramma_idea.py` le conta dal catalogo degli slot, non dall'asse dello store,
  che arriva all'11/08 con sola pioggia e neve); la rete congelata impara fino al 24/01/2026;
  diapositiva 10 senza "vs ERA5 itself" (ERA5 contata si'/no, che il Brier penalizza: resa
  probabilita' farebbe circa 0,42, sopra WindowGist; stima nelle note) e con gli ingressi ERA5
  dichiarati; titolo della diapositiva 8 senza il "30%" (rapporto di perdite di validazione misurato
  prima della correzione della loss del 02/10, nelle note con l'avvertenza); "IFS rain counted as
  yes/no" anche nella 12; correzione locale "about 330 stations (382 listed)"; nella GIF 11 le ARPAV
  "with data" (67 su 70 nel render del 05/12); diapositiva 4 e note allineate alla GIF (ERA5 solo in
  addestramento); testi alternativi delle immagini in `svg:desc`, la descrizione che leggono PowerPoint
  e i lettori di schermo (dopo l'esportazione controllare `descr` nel PPTX).
- Gli aggregati di R detti nelle note, con la stima di ERA5 come probabilita', sono in
  `media/risultati_r.json` (blocco `aggregati`, con le righe del log), che `grafici_risultati.py` ora
  conserva quando riscrive il file (rilanciato la sera: JSON identico byte per byte). Nella legenda di
  `09_r_neve.png` la linea tratteggiata si chiama "ERA5 yes/no" (era "ERA5 itself"); nel punto della
  situazione la neve ai campi Meteotrentino al giorno 1 e' 0,38 contro 0,26 di ERA5 contata si'/no, che
  resa probabilita' farebbe circa 0,42.
- Intervalli jackknife-t (sera del 05/12, `dwf.valutazione_quota.intervallo_variazione_relativa`, al posto
  dei percentili del bootstrap, che con 10 blocchi coprono l'89% dei casi invece del 95%): le decisioni
  prese restano com'erano; diapositive, note e punto della situazione mostrano i nuovi intervalli e dicono
  dove ora comprendono lo zero.
  - `grafici_decisioni.py` ricalcola gli intervalli dalle somme salvate delle valutazioni (`confronto`
    nei JSON, stessi blocchi di allora) e li scrive in `decisioni.json` e `innesto_errore_per_giorno.json`,
    con `esclude_zero`; quelli dei rapporti, con cui si e' deciso, restano in `*_al_giudizio`. Se le
    variazioni o i MAE rifatti non tornano con i rapporti citati lo script si ferma. Un ricalcolo
    indipendente dalle stesse somme rifa' anche i percentili pubblicati, tutti.
  - Diapositiva 7: punto vuoto dove l'intervallo comprende lo zero: stazioni come token -1,27%
    [-2,63; +0,11], regolarizzazione +4,05% [-0,28; +8,57], teste di neve pesate +2,70% [-0,14; +5,62];
    la didascalia della figura lo spiega (il rumore fra semi resta nella scheda 3, letto dal JSON). La
    riga di INCA nella griglia da 28 km mostra ora la quantita' di pioggia nelle Dolomiti, +1,92%
    [+0,35; +3,52]: secondaria oltre l'1% della regola del 02/11 (D38) e ben sopra il rumore fra semi su
    quella metrica (replica -0,38%), al posto della neve sul dominio (+1,07%, della taglia del rumore:
    replica -1,08%). Scheda 2, note e numeri della 7 col metodo nuovo e con gli intervalli di allora.
  - Diapositive 11-12: `confronto_ifs.py` rifatto per intero (53 emissioni, stime e coppie invariate) e
    sui sottoperiodi. Alpi orientali, giorni 1-5: temperatura +14% [+2; +29], pioggia +15% [+5; +26], IFS
    meglio (la temperatura non piu' con blocchi di 10 giorni, vedi il giro 2 qui sotto); il giorno 2 non
    e' piu' significativo. PDI +24% [-9; +71]; nelle note i giorni singoli
    dal JSON (temperatura al giorno 4 +37% [+4; +82]; la pioggia del giorno 3 non esclude piu' lo zero)
    e il periodo 06/10-19/11 +46,5% [+16,5; +84,3].
  - Diapositiva 13: giorno 1 -15% [-22; -7] (scheda letta dal JSON), significativi i giorni 1-2; il
    giorno 3 (-8,0% [-17,3; +2,2]) non piu'. Entro 10 km da PDI -9,4% [-22,0; +5,2]; con ingressi ERA5
    -1,3% [-7,9; +5,7].
- Giro 2 della revisione avversaria (notte del 05/12):
  - GIF 06: la riga della prova dal vivo dice "judged from the first forecast after the freeze (by 21
    Dec 2026) → 30 Apr 2027" invece di "judged 21 Dec 2026 → 30 Apr 2027, dry runs from 2 Dec", falso
    se il congelamento arriva prima del 20/12; la barra parte ancora dal 21/12, l'inizio piu' tardo.
    Con le prove a secco la riga non sta nella figura (18,9 cm su 17,4, misurata con matplotlib come
    nella GIF; ora finisce a 15,3 cm, la riga del confronto con IFS a 16,0): le prove a secco dal
    02/12 restano nelle note.
  - Punto della situazione: nella cronologia le uscite a 1 km sono migliori nei giorni 1-3,
    significative nei giorni 1-2 (D44), come nella sua tabella.
  - Diapositiva 11, lunghezza dei blocchi (D44, decisione dell'autore della notte): i blocchi di 5
    giorni vicini sono correlati (+0,26 per la temperatura delle Alpi orientali), quindi
    `confronto_ifs.py` calcola anche gli intervalli a blocchi di 10 giorni accanto a quelli pubblicati
    (chiavi `*_blocchi_10_giorni` e `blocchi_degli_intervalli` in `confronto_ifs.json`) e le frasi
    `sintesi_*` chiamano netta una differenza solo se esclude lo zero con entrambi. Alpi orientali,
    giorni 1-5: temperatura +14% [+2; +29], a blocchi di 10 giorni [-7; +41], quindi IFS avanti in
    media ma non significativo; pioggia +15% [+5; +26], uguale a blocchi di 10 giorni: IFS meglio.
    Schede (la temperatura ora in grigio), nota e note brevi della 11 lo dicono; nelle note della 11 i
    giorni singoli con i due blocchi (temperatura nessuno, pioggia 3-4), nelle note della 12 il giorno
    4 della temperatura a PDI esclude lo zero solo a blocchi di 5 giorni. Il giudizio a parole delle
    note della 11 e' scritto a mano sui numeri di oggi. Stessa avvertenza nel punto della situazione
    (colonna dei giorni 1-5 con la riga "10 giorni"), nel README, in `WINDOWGIST.md` e in
    `STORIA_DEL_PROGETTO.md`. JSON e i due PNG rifatti il 06/12 alle 05:48 UTC (PNG identici byte per
    byte); ODP, PPTX, note e punto della situazione li rifa' il render programmato.
  - Il render programmato (`\dwf\rendi_presentazione`, 06/12 alle 09:50 UTC, dopo la giornata di P)
    rifa' anche il punto della situazione (HTML e PDF, passo 5 qui sopra) e, dopo l'esportazione del
    PPTX, conta le immagini con `svg:desc` non vuoto nell'ODP e quelle con `descr` non vuoto nel PPTX:
    se le seconde sono meno lo scrive nel registro (`ATTENZIONE testo alternativo`) e continua, quindi
    dopo il render va letta la riga `testo alternativo:` di
    `%TEMP%\dwf_bench\presentazione\rendi_presentazione.log` (06/12: 17 immagini su 17).
- Gia' rigenerati la sera del 05/12: `06_decisioni.png`, `11_errore_per_giorno.png`,
  `10_confronto_ampio.png`, `10_confronto_pdi.png`, `09_r_neve.png`, `09_r_temperatura.png` (invariato) e
  i JSON. Da rigenerare col render programmato: `03_idea.png`, `06_verifica_fold.gif`, `11_innesto.gif`,
  ODP e PPTX, note (HTML e PDF) e punto della situazione (HTML e PDF).

## Aggiornamento del 04/12/2026 (sera)

- GIF ridisegnate nel codice (render ed esportazione il 05/12): copertina con didascalia fissa, PDI
  etichettata e salvataggio piu' leggero; problema dalle Alpi alla cella di PDI, accanto al rilievo
  a 30 m e sopra il profilo ovest-est (niente piu' neve da satellite); dati con i ritardi misurati
  accanto agli strati (nessuno per la neve da satellite e INCA), ERA5 in grigio solo per
  l'addestramento, scritte a 12 pt; verifica con la linea del tempo vera (rete congelata e zoom sui
  7,5 giorni di distacco, copia fino al 09/02/2023 con i due anni riservati, confronto con IFS, prova
  dal vivo); architettura in ~10 righe di una riga sola e tre pannelli; addestramento con
  intestazione e caselle fisse; INCA con le tre stazioni di fondovalle osservate e l'errore della
  stessa previsione a tutte le ARPAV del riquadro a 1 km.
- Nuove figure di `grafici_decisioni.py` (da lanciare prima di `costruisci_presentazione.py`):
  `06_decisioni.png` nella diapositiva 7, al posto delle schede tenute/scartate (le schede del
  metodo scendono in basso), e `11_errore_per_giorno.png` nella 13, al posto della cifra dei giorni 2-3.
- Testi e note ricontrollati sulle fonti primarie, con titoli piu' fattuali. Tolte le frasi false o
  senza fonte: "all live", "before anything was trained", "since 1 December" (la prima previsione
  dal vivo e' del 02/12), "XSA +0.7%" (lettura confusa dal difetto dell'ottimizzatore, D26), "rain is
  a draw", i 95 test scorrevoli, "held out from the start" per la rete congelata. Validazione
  descritta come 200 previsioni dal 6 febbraio al 28 marzo 2026; ERA5 ai campi neve al giorno 1
  vale 0,26 (non 0,25); note per un totale di 25 minuti.

## Aggiornamento del 04/12/2026

- Nuova diapositiva 5 ("The data problem", richiesta dell'autore): il limite principale sono i dati,
  scarsi, poco precisi e in contraddizione fra loro. Solo numeri misurati nel progetto e ricontrollati
  sulle fonti primarie: 4 stazioni su 1.470 entro 10 km da PDI, 11 giorni con 10 mm di neve nella
  validazione (la regola ne chiede 15), ERA5 sbaglia di 2,05 C ai tre fondovalle (persistenza 1,71),
  neve fresca 12 contro 21 mm, analisi IFS grezze 1,9 C troppo fredde, radar 1,42 e INCA 0,55 volte i
  pluviometri nella stessa settimana, IFS - ERA5 -5,4 C a febbraio alle 06 UTC, neve al suolo con
  correlazione 0,08. Le diapositive seguenti scalano di uno; la scheda finale "The data are the main
  limit" sostituisce "Mountains and snow remain the hard part".
- Diapositiva 5 ricontrollata sulle fonti primarie (D35, esiti della finale e del 25/10, todo,
  prova del radar, store delle stazioni): tutti i numeri tornano. Precisati "febbraio-aprile" (non
  "late winter"), "la cella di PDI" per i 5,4 C, i tempi al passato e, nelle note, le distanze
  di Domegge (6,5 km) e Santo Stefano (8,8 km) con le coordinate di `dwf.punto`.

## Aggiornamento del 03/12/2026

- Termini (autore): solo WindowGist, risultato degli esperimenti A-H; INCA e' una fonte di
  dati a 1 km, con uscite a 1 km, mai "nest" o "innesto". Slide 12, note e GIF riscritte.
- INCA disegnata come fonte del progetto: righe e pannello nella GIF dell'architettura (dalla traccia della
  versione con INCA) e ottavo foglio nella GIF dei dati; slide 4 con otto fonti.
- Etichette corrette: token delle stazioni 1.470 x 97 (non 56), ancora diurna senza la pioggia,
  ottimizzatori, 687 canali "da 21 istanti", previsione in meno di due minuti, la GIF
  dell'addestramento dichiara la corsa con INCA.
- Slide 13: la correzione locale sopra IFS ha superato la prova (-35% sull'errore di temperatura).
- INCA fa parte del progetto: nessuna slide, nota o GIF la chiama piu' "nuova" o "aggiunta" (slide 4,
  7, 8, 12, note, GIF dei dati, punto della situazione).
- GIF dell'architettura ridisegnata: ogni riga ha un titolo e al massimo due righe piu' grandi, la
  colonna di destra e' allineata con un tensore corrente piu' grande, lo zoom dalla griglia da 28 km
  al riquadro INCA a 1 km e ritorno e' animato (10 fotogrammi), il quadrato 8 x 8 vola nel pannello
  dell'attenzione; 310 fotogrammi, 34 s, 4,1 MB.

## Aggiornamento del 02/12/2026

- Copertina con le nuvole dal 23/11 al 02/12 e la data di dicembre.
- Diapositiva 3 con la previsione dal vivo del 02/12.
- GIF dell'addestramento completata: dopo le epoche 0-11 e 40, l'epoca migliore (52) e l'ultima
  (75) della corsa con INCA.
- Confronto con IFS allungato al 27/11 (53 emissioni) e calcolato con la soglia osservata corretta
  (0,1 mm esatti non sono pioggia).
- Nuova diapositiva 12 su INCA e le uscite a 1 km, con la GIF dei campi reali del 02/12.
- "What's next" con la prova dal vivo dal 01/12, la versione con INCA accanto e la correzione locale sopra
  IFS in prova.
- Nuovo punto della situazione in italiano (`punto_della_situazione.py`); `esporta.ps1` stampa
  anche un HTML qualsiasi con `-Html` e `-PercorsoPdf`.