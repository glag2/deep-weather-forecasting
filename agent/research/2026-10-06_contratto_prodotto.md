# Contratto di prodotto e protocollo di accettazione (sezione 0-bis)

Deciso il 06/10/2026 su delega dell'autore. Vale per tutte le fasi successive (1-bis, 2,
3, 4, 4-bis): nuove teste, dataset e loss si progettano su questo contratto. Modifiche
solo per decisione esplicita, annotata in fondo con data e motivo.

## 1. Destinatario, dominio, decisioni supportate

- **Destinatario:** chi pianifica attivita' in montagna nelle Dolomiti (escursionismo e
  scialpinismo, gestori di rifugi e impianti, chi organizza spostamenti) e la tesi.
- **Dominio verificato:** il cerchio di focus gia' usato nei pesi di addestramento,
  centro 46,50 N 12,53 E, raggio 1,5 gradi (`training.spatial_weighting.focus_*`). La rete resta addestrata
  sull'intera griglia euro-atlantica; il dominio di verifica e' un sottoinsieme.
- **Decisioni supportate:** "nevichera' in modo significativo nelle prossime 24/72 ore e
  a che quota?", "che temperatura, vento e nuvolosita' ci saranno in quota?".
- **Escluso esplicitamente:** pericolo valanghe. Il grado di pericolo (scala EAWS a 5
  livelli) dipende da stabilita' del manto, frequenza dei punti deboli e dimensione
  delle valanghe (EAWS, avalanches.org); nessuno di questi e' un'uscita del modello.
  Il prodotto puo' segnalare carichi di neve fresca, mai sostituire il bollettino.

## 2. Che cosa significa "neve utile"

**Definizione:** acqua equivalente della neve fresca caduta (SWE fresca, mm di acqua) in
un punto di griglia, accumulata su 24 ore (e su 72 ore dalla fase 4), piu' la
probabilita' che superi soglie fisse.

Motivi della scelta:

1. E' l'unica grandezza della neve osservata direttamente dal bersaglio: ERA5 fornisce
   `sf` in metri di acqua. Il modello oggi la ottiene come `tp x frazione sf`.
2. I **centimetri** richiedono la densita' della neve fresca, che varia di un fattore
   2-4 con temperatura e vento e non e' nei dati. Si pubblicano solo come indicazione
   "circa 1 cm per mm" (rapporto 10:1), dichiarata come convenzione, mai verificata.
3. **Neve al suolo** escluso: in ERA5 sopra 1500 m lo spessore puo' essere irrealistico
   per fusione sottostimata (Hersbach et al. 2020, citato in Monteiro e Morin 2023).
4. **Quota neve** e' un derivato utile ma non un bersaglio: si ricava dalla frazione
   neve per fascia di quota e si verifica come diagnostica, non come metrica primaria.

**Soglie sulla SWE fresca in 24 ore** (mm di acqua, circa cm con 10:1):

| Soglia | Significato |
|---|---|
| >= 1 mm | giornata con nevicata |
| >= 10 mm | nevicata significativa |
| >= 20 mm | nevicata forte, carico rilevante per il manto |

Sulle 72 ore (fase 4): >= 30 mm. In parallelo alle soglie fisse si riportano i
percentili locali q90 e q99 dei giorni nevosi della climatologia di addestramento,
perche' a 0,25 gradi ERA5 attenua i picchi e una soglia fissa puo' essere quasi mai
raggiunta in griglia.

Nota: i valori di "neve fresca critica" su 3 giorni usati dai servizi valanghe (ordine
10-50 cm a seconda delle condizioni) sono ricordati qui solo come contesto; la fonte SLF
non e' stata letta in questa sessione e non motivano le soglie.

## 3. Uscite: pubblicate e ausiliarie

| Uscita | Ruolo | Unita' e intervallo |
|---|---|---|
| SWE fresca (`tp x sf`) | **pubblicata, primaria** | mm su 24 h (dalla fase 2 somma di 4 accumuli da 6 h) |
| probabilita' di neve per soglia | **pubblicata, primaria** | richiede nuove teste (fase 3.2), vedi sotto |
| `t2m` | pubblicata | gradi C, istantanea per slot |
| vento a 10 m (da `u10`, `v10`) | pubblicata | m/s, istantaneo |
| `tcc` | pubblicata | percentuale, istantanea |
| `tp` | pubblicata | mm su 6 h dalla fase 2 (oggi 1 h) |
| frazione neve `sf/tp`, occorrenza `tp` | ausiliarie | interne alla testa |
| quota neve | diagnostica | derivata, non verificata come prodotto |

Ingressi: solo campi disponibili entro 24 ore (ERA5 per lo storico, ECMWF Open Data in
esercizio, sezione 3.1). Scadenze: quelle del banco attuale fino alla fase 4, poi fino a
7 giorni.

**Lacuna dichiarata:** la testa attuale della quantita' e' deterministica (Huber), con
una sola soglia di occorrenza a 0,1 mm/h. La probabilita' di superare 1/10/20 mm di
neve oggi non esiste. Fino alla fase 3.2 le soglie si verificano come previsioni si/no
(tabelle di contingenza); in 3.2 va aggiunta una testa probabilistica (occorrenza a piu'
soglie o quantili) e verificata con Brier.

## 4. Metriche

**Primaria (neve):**

- fino alla fase 3.2: per ogni soglia, **SEDI** (Ferro e Stephenson 2011, adatto a eventi
  rari) con tasso di successi, falsi allarmi e bias di frequenza; MAE e bias medio della
  SWE fresca nei giorni con neve osservata o prevista;
- dalla fase 3.2: **Brier Skill Score** rispetto alla climatologia locale (per punto e
  mese, dal periodo di addestramento) per >= 1 e >= 10 mm, con diagramma di
  affidabilita' e scomposizione affidabilita'/risoluzione (guida ECMWF, sezione 12.B).

**Secondarie:**

- `t2m`: MAE e bias per fascia di quota e scadenza;
- vento: MAE della velocita'; `tcc`: MAE;
- precipitazione: Brier dell'occorrenza, MAE della quantita'; SEEPS sulle 24 ore quando
  la pioggia diventa a 6 ore (punteggio di riferimento ECMWF per la precipitazione).

**Riferimenti da battere:** persistenza e climatologia sempre; nelle fasi 3.1 e 4 anche
la previsione ECMWF IFS alla stessa scadenza.

**Aggregazione:**

- inverno nevoso novembre-aprile per la neve, anno intero per le altre variabili;
- fasce di quota della griglia ERA5: < 700, 700-1200, 1200-1700, > 1700 m. A 0,25
  gradi le cime non esistono: la fascia piu' alta della griglia e' intorno ai 2000 m. Le
  fasce di 300 m attorno a 600/1500/2400 m di Monteiro e Morin (2023) valgono per
  dati a risoluzione piu' fine;
- per scadenza.

**Incertezza e numerosita':**

- intervalli al 95% con bootstrap a blocchi di 5 giorni, dato che il tempo meteorologico
  e' correlato per alcuni giorni: i punti di griglia vicini non sono repliche;
- una soglia si giudica solo con almeno 15 giorni indipendenti con evento nel dominio;
  altrimenti si riporta come descrittiva.

## 5. Limiti di regressione (prove 1-bis, 2, 3)

Rispetto al riferimento della fase, sulla validazione:

- **accettata** se migliora la metrica primaria della fase di almeno l'1% e nessuna
  secondaria peggiora oltre l'1%;
- **da discutere** se una secondaria peggiora fra 1% e 3% o il guadagno e' sotto l'1%;
  vale la regola "a qualita' pari la piu' economica";
- **respinta** se una qualsiasi metrica peggiora oltre il 3%, o la neve peggiora
  oltre l'1%.

Quando il bootstrap e' disponibile, un miglioramento deve avere un intervallo che
esclude lo zero per essere dichiarato tale. Motivo delle soglie: nella campagna H un
pacchetto con -0,5% di loss (H8) ha mosso le MAE di 0-0,4%, cioe' dentro il rumore.

## 6. Periodo riservato alla verifica finale

Situazione: il fold 94 si allena fino al 24/01/2026, valida su 01/02-02/04/2026 e testa
su 10/04-08/07/2026; la validazione e' stata usata per tutte le scelte, il test e' stato
letto per G/H. Non esiste un periodo passato mai visto in addestramento. Si riserva
quindi un periodo **mai usato per scegliere** e si riaddestra il modello finale senza.

**R, verifica retrospettiva: 01/10/2023 - 30/09/2025** (due anni idrologici, inverni
2023-24 e 2024-25).

- Il modello di verifica si addestra solo su dati fino al 22/09/2023 (gap di 30 slot,
  come nel banco) e non vede nulla dopo: e' una vera previsione nel futuro, sul clima
  piu' recente, coerente con l'interesse per il cambiamento climatico.
- Nessuna scelta (architettura, feature, loss, pesi, soglie, calibrazione) puo' usare
  metriche calcolate su R. Gli esperimenti sul fold 94 vi si addestrano sopra ma non
  vi si valutano mai: le scelte usano solo la validazione del 2026.
- Si apre una sola volta, in 4-bis, sulla ricetta congelata.
- Prezzo: il modello di verifica perde circa due anni di dati su 24 (circa 8%).
  Il modello di esercizio si riaddestra poi su tutto.

**P, verifica prospettica: inverno 2026-27 (01/11/2026 - 30/04/2027)** con ingressi
ECMWF Open Data in esercizio quotidiano, verificati contro ERA5 appena disponibile e
contro stazioni. E' l'accettazione operativa di 4-bis; se l'esercizio non e' pronto per
novembre, si sposta all'inverno successivo senza toccare R.

**Osservazioni indipendenti:** ERA5 misura la fedelta' alla rianalisi, non la neve reale
(in inverno ERA5 sovrastima la frequenza dei giorni piovosi fino a un fattore 2 sulle
Alpi e ha errori di temperatura in quota, secondo Bandhauer et al. 2022 e Monteiro e
Morin 2023).

- Per R: dataset di stazioni con neve fresca giornaliera (Matiu et al. 2021, Zenodo,
  include Arabba, Trentino e Alto Adige) solo se copre il periodo, altrimenti archivi
  provinciali; da verificare.
- Per P: servizi web dell'Alto Adige (open data, licenza CC0) e Meteotrentino, raccolti
  in tempo reale da novembre, perche' lo storico via servizio e' limitato.
- Differenza quota stazione/griglia sempre registrata; nessuna stazione e' trattata
  come rappresentativa di una cella di 25 km senza dichiararlo.

## Fonti

- EAWS, scala europea del pericolo valanghe: https://www.avalanches.org/standards/avalanche-danger-scale/
- ECMWF, guida ai concetti statistici probabilistici (Brier, affidabilita', ROC, CRPS):
  https://confluence.ecmwf.int/display/FUG/Section+12.B+Statistical+Concepts+-+Probabilistic+Data
- ECMWF, punteggi di riferimento (SEEPS, CRPSS precipitazione):
  https://www.ecmwf.int/en/forecasts/quality-our-forecasts
- Monteiro e Morin 2023, The Cryosphere 17, 3617: https://doi.org/10.5194/tc-17-3617-2023
- Open data Alto Adige, misure meteo: https://data.civis.bz.it/it/dataset/misure-meteo-e-idrografiche
- Ferro e Stephenson 2011 (SEDI) e Rodwell et al. 2010 (SEEPS): citati dalla
  letteratura di verifica, non riletti in questa sessione.

## Annotazioni

- **06/10/2026, metrica della fase 1-bis.** Con la pioggia a 1 ora su 6 (dati attuali)
  la SWE fresca su 24 ore e la SEDI per soglia non sono calcolabili. Fino alla fase 2 la
  metrica primaria della neve e' l'errore della frazione neve sulla validazione
  (`sf_fraction_mae`), affiancata da Brier dell'occorrenza e MAE della quantita' di
  precipitazione; le altre MAE sono secondarie e valgono i limiti della sezione 5.
  Motivo: e' la sola misura della neve gia' prodotta dal banco su cui girano le prove.
- **02/11/2026, pre-registrazione per P** (decisione dell'autore, presa prima dei risultati
  delle prove D ed E). Motivo: le metriche e la regola di scelta si fissano prima di vedere
  i dati che decidono.
  - **Periodo:** P va dal 01/12/2026 al 30/04/2027 (decisione D7 del 14/10, congelamento
    entro il 30/11) invece che dal 01/11.
  - **Emissione:** una previsione al giorno, a 7 giorni (28 slot), dalla finestra che finisce
    con l'analisi IFS delle 00 UTC. Si puo' calcolare in ritardo se gli ingressi del giorno
    sono archiviati (regola del congelamento, `previsione_operativa.py --emissione`); il
    ritardo resta registrato (`in_ritardo`). Ogni giorno gira accanto un secondo modello
    congelato, come rete di sicurezza.
  - **Neve pubblicata:** le probabilita' per soglia sono quelle delle teste (fase 3.2: la
    metrica primaria e' il BSS); le soglie S0 sulla SWE attesa restano diagnostiche. Una
    correzione ERA5 -> neve osservata per fascia di quota, stimata sulle coppie ERA5-campi
    Meteotrentino fuori da validazione e R, entra nel prodotto solo se migliora la verifica
    contro i campi sulla validazione con le regole della sezione 5; esito e parametri si
    annotano qui prima del 30/11.
  - **Metriche di P:** quelle della sezione 4, per giorno di scadenza 1-7. Neve su 24 h a
    1/10/20 mm (BSS primario a 1 e 10 mm, affidabilita'); 72 h a >= 30 mm come somma dei
    giorni; una soglia con meno di 15 giorni indipendenti con evento si riporta come
    descrittiva. SEDI, successi e falsi allarmi dalla SWE attesa come diagnostica.
  - **Verita':** ERA5, scaricato ogni mese in uno store di verifica separato; i campi neve
    Meteotrentino (SWE = neve fresca x densita', lettura del mattino contro il giorno che
    finisce alle 06 UTC); le stazioni (ARPAV, Bolzano, GeoSphere, MeteoSvizzera, DWD) per
    temperatura e precipitazione. La differenza di quota fra punto e cella resta registrata.
  - **Riferimenti:** persistenza, climatologia e previsione IFS alla stessa scadenza (step
    delle corse delle 00 e 12 UTC, archiviati dal 13/10).
  - **Incertezza:** bootstrap a blocchi di 5 giorni costruiti sugli istanti verificati
    (correzione del risultato 1 della caccia agli errori, prima del primo rapporto).
  - **Scelta del modello da congelare:** (1) decide il confronto appaiato contro T0 con
    ingressi IFS, quelli di P, con ingressi ERA5 come controllo; si giudicano il dominio e le
    Dolomiti intere, perche' le singole fasce di quota cambiano troppo fra una corsa e
    l'altra (finale e T0, stessa ricetta, differiscono del 13% sopra 1700 m); (2) una prova
    vince se almeno una metrica migliora con intervallo che esclude lo zero, nessuna
    secondaria peggiora oltre l'1% e la neve non peggiora in modo significativo; per D anche
    la perdita di validazione sotto T0; (3) se vincono D ed E, finale da 40 epoche che le
    combina; se ne vince una, si congela quella; (4) se non vince nessuna, fra T0 e la finale
    (stessa ricetta) decide lo stesso confronto, a parita' T0.
  - **R:** il modello di verifica e' la ricetta congelata addestrata sul fold 82
    (addestramento fino a febbraio 2023, validazione febbraio-aprile 2023, test fino a luglio
    2023: nulla dopo il 22/09/2023), con ingressi ERA5 perche' gli open data IFS esistono
    solo dal 21/11/2025; confronto con persistenza e climatologia, valutato una volta.
- **02/11/2026 notte, emendamento prima di P** (decisioni dell'autore, prese prima dei
  risultati delle corse a 5 giorni; sostituisce le voci corrispondenti della
  pre-registrazione qui sopra).
  - **Orizzonte:** 5 giorni (20 slot, +6...+120 h) invece di 7. Le metriche di P sono per
    giorno di scadenza 1-5; la 72 h resta la somma dei giorni 1-3. Anche la rete di
    sicurezza e' un modello a 5 giorni.
  - **Ingressi da satellite in piu':** nuvole Meteosat (CLM) e neve MODIS/VIIRS si
    aggiungono agli ingressi, `tcc` e `sd` restano (le prove A e B del 01/11 li
    sostituivano). Fonti in esercizio: CLM MSG a 0 gradi; neve VJ110C1 (VIIRS di NOAA-20),
    perche' Suomi NPP ha smesso di consegnare dati il 02/11/2026 (VNP10C1 finisce il
    28/10). Su 12 giorni del 2024-2026, VJ110C1 contro VNP10C1 ha una MAE di 0,006 sul
    dominio e di 0,033 sulle Dolomiti (`2026-11-02_confronto_neve_viirs.md`). Ripieghi in
    quest'ordine: VJ210C1, poi MOD10C1. Un dato che manca entra come in addestramento
    (disponibilita' 0 per le nuvole; neve 0 con eta' 1). Se la CLM MSG a 0 gradi smette di
    uscire (parallelo garantito fino a fine marzo 2027), le nuvole valgono disponibilita' 0,
    salvo un ripiego RSS-CLM (Meteosat-11) verificato e annotato qui entro il 28/02/2027.
  - **Scelta del modello:** riferimento la base a 5 giorni `h_6h_5g_base40` (ricetta di T0
    con 20 slot); candidata `h_6h_5g_sat40`, uguale piu' gli ingressi da satellite. Stesso
    confronto appaiato del punto (1), con ingressi IFS e ingressi ERA5 come controllo, su
    dominio e Dolomiti intere. Per la candidata basta la non inferiorita': nessuna metrica
    peggiora con intervallo che esclude lo zero, nessuna secondaria oltre l'1% e la neve non
    peggiora in modo significativo (dati sani in piu' si tengono). Se D vince contro T0 a 7
    giorni con la regola del punto (2), una finale a 5 giorni da 40 epoche aggiunge la sua
    regolarizzazione alla ricetta scelta e si congela solo se vince contro di essa.
  - **R:** la ricetta congelata (a 5 giorni) addestrata sul fold 82, come sopra.
- **03/11/2026 sera, decisioni dell'autore prima dei risultati a 5 giorni** (sostituiscono le voci
  corrispondenti qui sopra).
  - **Satelliti sempre:** nuvole Meteosat (dal 29/01/2004, `msg_clm_griglia_2004.zarr`) e neve
    satellitare fanno parte della ricetta; la satellite a 5 giorni e' il riferimento e non serve
    la non inferiorita' contro la base.
  - **Prove sulla satellite**, con la regola del punto (2):
    - E a 5 giorni (teste per soglia pesate, solo terra);
    - ingressi in quota u850, v850, q850, u700, v700 (ERA5; in P le analisi IFS con la loro
      correzione).
    Se vincono entrambe, la ricetta le combina.
  - **Rete di sicurezza in P:** la base a 5 giorni senza satelliti (`h_6h_5g_base40`).
  - **Modello congelato:**
    - prima una replica da 40 epoche della ricetta scelta con un altro seme, che misura il rumore
      fra corse;
    - poi la corsa da 200 epoche con pazienza 20, lanciata a mano;
    - si congela il suo punto migliore sulla validazione.
  - **R:** la stessa ricetta e durata, sul fold 82.
- **10/11/2026, stazioni come ingressi** (decisioni dell'autore, prese prima del risultato della
  prova A22).
  - **Prova:** la ricetta in quota piu' temperatura e pioggia a 6 ore delle stazioni con storico e
    tempo reale verificati (GeoSphere, Bolzano, MeteoSvizzera, DWD), giudicata contro la quota con
    la regola del punto (2); la corsa da 200 epoche parte dopo il giudizio, con la ricetta vincente.
  - **Verita' di P:** se le stazioni entrano nel modello congelato, va bene cosi': la verifica
    indipendente al punto resta su ARPAV e sui campi neve Meteotrentino; GeoSphere, Bolzano,
    MeteoSvizzera e DWD si riportano come descrittive.
- **14/11/2026, corsa finale** (decisione dell'autore, dopo il giudizio di replica e stazioni,
  prima del lancio; sostituisce "200 epoche con pazienza 20" del 03/11).
  - **Ricetta:** la quota piu' le stazioni, nonostante il giudizio della prova A22 (aggiunta del
    14/11 in `2026-11-14_prova_stazioni_esito.md`), con due correzioni: una stazione per cella e
    variabile, la piu' vicina alla quota della cella, e celle spente a caso nelle sole finestre di
    addestramento (p uniforme in [0; 0,5] per finestra).
  - **Durata:** al piu' 200 epoche, col passo che scende sul plateau della validazione (dimezzato
    dopo 4 epoche senza miglioramento, fino al 5% del pieno; 2 epoche di riscaldamento) invece del
    coseno su una durata fissata. Arresto dopo 30 epoche senza miglioramento: senza miglioramenti
    il passo tocca il minimo in 20, quindi la corsa non si ferma col passo alto come la finale a 7
    giorni del 27/10.
  - **Congelamento:** invariato, si congela il punto migliore della finale sulla validazione.
  - **R:** la stessa ricetta e lo stesso andamento del passo, sul fold 82.
- **14/11/2026 pomeriggio, stazioni come punti** (decisione dell'autore, a finale fermata prima
  della prima epoca).
  - **Prova A23:** la quota piu' le stazioni come token (posizione e quota esatte, nessuna
    stazione esclusa), 40 epoche, giudicata contro la quota con la regola del punto (2).
  - **Finale:** riparte dopo il giudizio di A23 con la rappresentazione delle stazioni scelta
    allora; cosa congelare se la finale perde contro la quota lo decide l'autore a fine corsa.
- **14/11/2026 pomeriggio, ARPAV fra gli ingressi** (decisione dell'autore prima del lancio di
  A23; sostituisce la "verita' di P" del 10/11).
  - **Ingressi:** anche le stazioni ARPAV entro 100 km da Vigo: archivio orario pubblicato dal
    2010 (~8 giorni di ritardo) piu' l'API dei dati in diretta (non validati, ~20 minuti di
    ritardo, ~2,5 giorni online), archiviata ogni 6 ore. Il 10/11 erano rimaste fuori perche' si
    conosceva solo l'archivio pubblicato. A23 riparte con loro.
  - **Verita' di P:** restano verita' tutte le stazioni, ARPAV compresa: si confronta la previsione
    emessa con le osservazioni successive all'emissione, che il modello non ha visto. I campi neve
    Meteotrentino restano fuori dagli ingressi.
  - **Sera, tutte le reti:** su richiesta dell'autore gli ingressi sono tutte le stazioni attive
    di tutte le reti (Svizzera, Austria, Alto Adige, Veneto e Germania interi, ~1.500), non piu'
    un raggio diverso per rete attorno a Vigo; A23 riparte con loro.
- **16/11/2026, finale con le stazioni come punti** (decisione dell'autore dopo il giudizio di
  A23, prima del lancio).
  - **Giudizio:** A23 vince contro la quota con la regola del punto (2), di poco (Brier della
    pioggia nelle Dolomiti -1,27% [-2,43; -0,19]; `2026-11-16_prova_stazioni_punti_esito.md`).
  - **Ricetta della finale:** la quota piu' le stazioni come punti di A23 (1.470 stazioni attive,
    stazioni spente a caso in addestramento) al posto di una stazione per cella; durata, passo e
    congelamento come il 14/11.
- **20/11/2026, esiti della finale e della correzione della neve** (applicazione delle regole qui
  sopra; `2026-11-20_finale_esito.md`).
  - **Finale:** vince contro la quota con la regola del punto (2) sugli ingressi IFS (dominio:
    quantita' di pioggia -0,41%, tcc -0,97%, vento -1,05%, neve -1,51%, t2m -0,64%, intervalli che
    escludono lo zero; Dolomiti: quantita' di pioggia -1,28%, vento -0,96%; nessuna peggiore oltre
    l'1%, neve nelle Dolomiti +2,49% non significativa). Si congela l'epoca 45 (validazione 2,3579).
  - **Correzione della neve al punto:** non entra nel prodotto. Contro i campi Meteotrentino sulla
    validazione peggiora il BSS primario a 1 mm (-0,032 [-0,045; -0,022] con ingressi IFS, -0,033
    con ERA5) e migliora solo a 10 mm (+0,071 [0,038; 0,090]), soglia descrittiva con 11 giorni
    indipendenti con evento. Parametri valutati: fasce <700, 700-1200, 1200-1700, >1700 m, coppie
    2003-01-01..2023-09-22 e 2025-10-01..2026-01-24 (sha256 98e8bd7d2b66...).
- **21/11/2026, estensione della finale** (decisione dell'autore prima dei risultati; non vuole
  congelare una media di pesi di epoche gia' in eccesso di adattamento).
  - **Estensione:** `h_6h_5g_finale_estesa` riparte dal latest dell'epoca 75 della finale (pesi,
    ottimizzatore, generatori casuali; media esponenziale azzerata) e fa le epoche 76-115 col passo
    costante 1,5e-5 (quello finale), rumore gaussiano 0,03 sugli ingressi dinamici (stato, tendenze,
    vento) in addestramento, senza arresto anticipato; validazione identica.
  - **Congelamento:** il punto migliore sulla validazione fra le epoche 1-115. Se un'epoca
    dell'estensione batte 2,3579, si valuta con ingressi IFS contro la quota con la regola del
    punto (2) e in confronto appaiato con l'epoca 45; se la regola non passa decide l'autore. Se
    nessuna la batte resta l'epoca 45. Le medie dei pesi di piu' epoche restano descrittive.
  - **R:** ripete l'estensione sul fold 82 solo se e' l'estensione a dare il punto congelato. R
    si ferma dopo la sua epoca 30 per lasciare la XPU all'estensione e riprende dopo.
  - **Esito (21/11 sera):** fermata dopo l'epoca 80 invece che alla 115, su decisione dell'autore:
    validazione 2,416, 2,427, 2,426, 2,424, 2,431 (epoca 75: 2,4217). Dalla 45 alla 80 la perdita
    sale di 0,073, quasi tutta da vento (+0,057) e temperatura (+0,015), mentre il MAE del vento
    scende da 2,29 a 2,22 m/s: l'incertezza stimata si stringe piu' degli errori, e il rumore sugli
    ingressi non lo corregge. Nessuna epoca batte 2,3579: si congela l'epoca 45 e R non ripete
    l'estensione.
- **23/11/2026, congelamento** (regole del 14/11 e del 21/11).
  - **Modelli di P:** la finale `h_6h_5g_finale`, epoca 45 del fold 94 (validazione 2,3579), con
    la correzione IFS `correzione_ifs_era5_quota.npz`; accanto la rete di sicurezza
    `h_6h_5g_base40` con `correzione_ifs_era5.npz`. Nessuna correzione della neve (A10 respinta).
  - **Impronte:** `configs/congelamento_p.json`, 117 voci SHA-256 scritte da
    `scripts/congela_p.py --scrivi` sul codice del commit 5bdcb678f024: moduli di `src/dwf` e script
    della giornata, config, pesi, metadati e statistiche dei due modelli, correzioni IFS, statici,
    DEM del punto, elenco delle 1.470 stazioni d'ingresso, pacchetti dell'ambiente. La giornata di
    P le verifica ogni mattina; se una cambia, le previsioni di quel giorno non sono del modello
    congelato e si segnalano (`docs/OPERATIVITA.md`, sezione 5).
  - **Esercizio:** giornata pianificata ogni giorno alle 09:30 UTC (decisione del 21/11). Contano
    per P le emissioni dal 01/12; quelle dal 20 al 30/11 sono prove a secco.
- **23/11/2026 sera, piano della valutazione di R** (proposta prima dell'apertura: R si apre solo
  col via dell'autore, una volta, con `scripts/valuta_periodo_r.py --apri-r`).
  - **Modello e ingressi:** `h_6h_5g_finale` sul fold 82, checkpoint migliore sulla validazione
    (epoca 35, 2,3646), ingressi ERA5 (gli open data IFS iniziano il 21/11/2025).
  - **Finestre:** sulla griglia una al giorno, con l'ultimo ingresso alle 00 UTC come in P e le 20
    scadenze (+6...+120 h) dentro R: 726 emissioni dal 01/10/2023 al 25/09/2025, nessuno slot
    mancante. Per i campi neve le 363 finestre d'inverno con l'ultimo ingresso alle 06 UTC.
  - **Verita' e metriche:** sulla griglia ERA5, con le metriche di `valuta_per_quota.py` (t2m MAE e
    bias, frazione di neve, Brier dell'occorrenza, MAE della quantita', tcc e vento) per dominio e
    Dolomiti, fascia di quota e giorno di scadenza; neve a 24 h: BSS delle teste a 1, 10 e 20 mm
    (primario a 1 e 10 mm), affidabilita' e scomposizione del Brier; POD, FAR e SEDI come
    diagnostica. Campi neve Meteotrentino: BSS delle teste alla cella piu' vicina, ERA5 sulle
    stesse coppie come riferimento alto, errori della SWE. Il vento di H resta il modulo delle medie
    di u e v, come in validazione, quello della climatologia la velocita' media: alle scadenze
    lunghe la climatologia puo' battere H sul vento (nella prova fuori da R dal giorno 3), e si
    riporta cosi'.
  - **Riferimenti:** persistenza diurna (per ogni scadenza l'ultima osservazione ERA5 alla stessa
    ora; frazione di neve e neve a 24 h dalle ultime 24 h osservate; la pioggia e' quella ERA5, che
    H non ha fra gli ingressi) e climatologia dell'addestramento del fold 82 (01/01/2002-09/02/2023:
    medie e frequenze per cella, mese e ora; neve a 24 h per cella e mese). Per i campi, la
    climatologia per campo e mese dei rilievi prima di R.
  - **Aggregazione e incertezza:** anno intero per tutte le variabili, inverni (emissione da
    novembre ad aprile, 363 finestre) per la neve; bootstrap a blocchi di 5 giorni, 1000
    ripetizioni, seme 0; sotto 15 date con evento una soglia e' descrittiva.
  - **Esito:** descrittivo, nessuna scelta usa R (sezione 6). Lo script vuole l'albero git pulito,
    registra l'apertura in `models/h_6h_5g_finale/fold_82/periodo_r/apertura_r.json` prima di
    calcolare, rilegge le somme salvate e rifiuta impostazioni diverse da quelle registrate.
  - **Prova fuori da R:** lo stesso script sulla validazione del fold 82 (scadenze dal 17/02 al
    18/04/2023).
- **23/11/2026 notte, apertura di R e campi delle Dolomiti in P** (decisioni dell'autore).
  - **R:** aperta il 23/11 alle 22:02 UTC col piano qui sopra, codice del commit a03d5cd ad albero
    pulito (registro `models/h_6h_5g_finale/fold_82/periodo_r/apertura_r.json`).
  - **Verifica di P contro ERA5:** la giornata salvava solo la serie a Vigo, e rifare dopo le
    previsioni sulla griglia non riproduce gli ingressi (le stazioni in tempo reale restano online
    2-3 giorni). Dal 23/11 sera ogni previsione salva anche i campi nel riquadro del cerchio delle
    Dolomiti (`<emissione>_<modello>_dolomiti.npz`, 160 celle del cerchio): P si verifica contro
    ERA5 sul gruppo `dolomiti/tutte` e sulle sue fasce, come R, oltre che al punto. La previsione
    non cambia.
  - **Nuovo congelamento:** `configs/congelamento_p.json` riscritto sul codice del commit
    e9cfd417395a (117 impronte; cambiata solo quella di `scripts/previsione_operativa.py`). Le
    prove a secco dal 24 al 30/11 provano il file nuovo.
- **24/11/2026, verifica di P alle stazioni e ai campi neve** (decisioni dell'autore prima del
  01/12; per la neve osservata l'autore ha corretto la prima risposta: SWE attesa sulle 24 h del
  rilievo invece di una seconda emissione alle 06 UTC, quindi nessun nuovo congelamento).
  - **Stazioni:** tutte le stazioni d'ingresso (store puntuale) con le coordinate nel cerchio delle
    Dolomiti (la formula dei gruppi `dolomiti/*`) e dentro il riquadro dei file di P; risultati su
    tutte e per fascia di quota della stazione (< 700, 700-1200, 1200-1700, > 1700 m). Verita':
    le osservazioni successive all'emissione nello store recente (`stazioni_punti_recente.zarr`),
    t2m allo slot e pioggia nelle 6 h che finiscono allo slot.
  - **Previsione alla stazione:** dai campi `_dolomiti.npz` dei due modelli, interpolazione
    bilineare e gradiente di -0,56 K/100 m dalla quota della griglia a quella della stazione, come
    il prodotto al punto; per la pioggia probabilita' di superare 0,1 mm in 6 h e quantita' attesa.
  - **Metriche** per giorno di scadenza 1-5 e tutti insieme: t2m MAE, bias e percentili 50, 90 e 95
    dell'errore assoluto; pioggia: Brier dell'occorrenza a 6 h e MAE della somma di 24 h (00-24 UTC).
  - **Riferimenti:** IFS delle 00 UTC alle stesse scadenze, con la stessa interpolazione e lo
    stesso gradiente dalla quota della griglia ERA5 (indicativo: IFS ha la sua orografia);
    persistenza diurna della stazione (l'osservazione dell'ultimo giorno prima dell'emissione alla
    stessa ora; per le 24 h la somma delle ultime 24 h); climatologia della stazione dallo store
    storico (fino all'11/08/2026; per stazione, mese e ora, per le 24 h per stazione e mese, con
    almeno 20 valori); ERA5 dello store di verifica con lo stesso metodo, come misura della
    rappresentativita' della griglia. Entrano solo le coppie con l'osservazione e tutte le
    previsioni: i confronti sono appaiati.
  - **Campi neve Meteotrentino:** SWE attesa (quantita' attesa x frazione di neve, la `neve_swe_mm`
    del prodotto) sulle 24 h del rilievo del mattino, 06-06 UTC: per un'emissione delle 00 UTC il
    giorno k (1-4) somma le scadenze da +24k-12 a +24k+6 h, il giorno 5 non e' coperto (servirebbe
    +126 h). Alla cella piu' vicina al campo, come in R. Metriche: POD, FAR, bias e SEDI a 1, 10 e
    20 mm, MAE e bias della SWE nei giorni con neve osservata o prevista (>= 1 mm), per giorno e
    insieme, su tutti i campi e per fascia di quota del campo; niente BSS delle teste, che coprono
    00-24 UTC. Riferimenti: IFS delle 00 UTC, la persistenza del rilievo del giorno dell'emissione
    (24 h fino alle 06 UTC, gia' disponibile quando gira la giornata di P) ed ERA5 sulle stesse
    coppie come riferimento alto. I rilievi dell'Alto Adige non sono raccolti: solo Meteotrentino.
  - **Incertezza:** bootstrap a blocchi di 5 giorni di emissione, 1000 ripetizioni, seme 0; sotto
    15 date con evento una soglia e' descrittiva.
- **06/12/2026, periodo e intervalli di P; blocchi e verita' del test di D41** (decisioni dell'autore prese
  prima di ogni risultato di P e del test di D41: D43 e D44 del 05/12 in `agent/DECISIONS.md`, i blocchi
  di D41 il 06/12; sostituiscono le voci corrispondenti della regola base della sezione 4 e delle
  annotazioni del 02/11, del 23/11 e del 24/11, che restano come registrate).
  - **Periodo:** il congelamento di P si fa entro il 20/12/2026 (D43); P conta dalla prima emissione
    delle 00 UTC dopo il nuovo congelamento (al piu' tardi il 21/12/2026) al 30/04/2027. Le previsioni
    dal 01/12 fino ad allora sono prove a secco, come quelle dal 20 al 30/11.
  - **Intervalli:** variazioni relative appaiate e BSS contro i riferimenti con l'intervallo al 95%
    jackknife-t a blocchi (`dwf.valutazione_quota.intervallo_variazione_relativa`, D44), le differenze di
    SEDI con `intervallo_jackknife_t`, invece dei percentili del bootstrap; il bootstrap a blocchi (1000
    ripetizioni, seme 0) resta solo per le metriche di una sola previsione. Blocchi di 10 giorni di
    emissione contati dalla prima emissione verificata, non di 5: i blocchi di 5 giorni vicini sono
    risultati correlati (D44). Con meno di 10 blocchi gli intervalli sono indicativi, non decisivi, come
    li segnano gli script (`nota_sui_blocchi`); sotto 15 date con evento una soglia resta descrittiva.
    Codice: `scripts/verifica_p.py` e `scripts/verifica_p_stazioni.py` (`docs/OPERATIVITA.md`,
    sezione 5).
  - **Test unico di D41** (fuori da P, `scripts/valuta_corse_ifs.py`): intervalli jackknife-t a
    blocchi di 10 giorni di T0, 8 blocchi sulle 80 finestre di test (D44, confermato dall'autore il
    06/12 prima del test dopo aver valutato i blocchi di 5 giorni: 16 blocchi ma copertura simulata
    dell'intervallo al 95% circa 86,5% alle stazioni e 69,5% sui pixel INCA); 8 blocchi sono sotto la
    soglia di 10 che il progetto chiama decisiva: il rapporto lo dichiara come limite. La verifica
    di P resta a blocchi di 10 giorni di emissione. Rivale "IFS al punto" (decisione dell'autore
    della sera del 06/12, prima del test): la t2m di IFS si porta alla quota del punto partendo
    dall'orografia di IFS, la quota a cui si riferisce, e non dalla z di ERA5 (geopotenziale al suolo
    della corsa a 0,25 gradi del 15/04/2026 00 UTC, uguale valore per valore in quella del 03/07,
    in `datasets/orografia_ifs_0p25_dolomiti.npz` scritto da `scripts/scarica_orografia_ifs.py`);
    interpolazione bilineare, -0,56 K/100 m, punti e finestre restano gli stessi.
  - **Verita' alle stazioni** (decisione dell'autore del 06/12, prima del test di D41 e del
    congelamento di P): per le fonti che pubblicano la media dell'ora che finisce allo slot (ARPAV;
    nessuna stazione MeteoSvizzera nell'area di P) la verita' della verifica di P alle stazioni e del
    test di D41 e' il valore all'istante stimato con la media delle due medie orarie attorno allo
    slot, (m(t) + m(t + 1 h)) / 2, mancante se ne manca una (`dwf.osservazioni.verita_agli_slot`).
    GeoSphere, Bolzano e DWD danno gia' il valore all'ora piena; pioggia e ingressi del modello non
    cambiano. La climatologia usa la stessa stima, la persistenza solo osservazioni disponibili
    all'emissione.
