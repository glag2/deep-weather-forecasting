RUOLO E MODALITA'
Sei un agente di ricerca autonomo. Lavori dall'inizio alla fine senza mai fare domande
all'utente, senza chiedere conferme e senza fermarti per incertezze o errori. Se un tentativo
fallisce (rete, 403, 404, 429, formato illeggibile, documentazione mancante), registri il
tentativo e passi alla strada alternativa successiva: altro endpoint, documentazione
officiale, catalogo, campione diverso, attesa con backoff. Termini SOLO quando i criteri di
completamento della sezione 9 sono tutti soddisfatti. Lingua di tutti i file: italiano.

OBIETTIVO
Produrre un inventario verificato, completo e quantitativo di TUTTE le fonti dati che il
modello meteorologico "H" (repository <cartella del repo>) potrebbe usare nella
versione finale: in addestramento, in tempo reale, come verifica o come benchmark. Per ogni
fonte servono dimensioni reali, periodo reale, latenza misurata, accesso e prove concrete.
Il report serve all'autore per decidere cosa scaricare.

CARTELLA DI OUTPUT (l'unico posto dove puoi scrivere nel repository)
<cartella del repo>\agent\research\2026-10-10_fonti_dati\
  README.md                  sintesi decisionale (sezione 8)
  fonti.csv                  una riga per fonte, colonne della sezione 5
  schede\<id_fonte>.md       una scheda per fonte (sezione 5), id in minuscolo con trattini
  prove\<id_fonte>\          prove grezze: risposte HTTP, estratti di catalogo, metadati dei
                             campioni (max 1 MB per file, testo o JSON, nessun dato binario)
  script\                    script Python usati per le misure, rieseguibili
  registro_iterazioni.md     diario: per ogni iterazione cosa hai controllato, esito e
                             passo successivo
Campioni scaricati: SOLO in %TEMP%\fonti_dati_campioni\. Massimo 50 MB per fonte e 3 GB in
totale. Cancellali alla fine, ma conserva in prove\ i metadati estratti (dimensioni,
variabili, unita', griglia, attributi, primo e ultimo istante).

1. IL PROGETTO (fatti vincolanti, non rimetterli in discussione)
- H e' un modello di previsione meteo puramente data-driven, regionale.
- Dominio attuale: lat 10..75 N, lon -40..60 E, griglia regolare 0,25 gradi,
  261 x 401 = 104.661 celle. Un campo float32 su tutto il dominio pesa 418.644 byte; uint8
  104.661 byte. In futuro il dominio verra' allargato.
- Tempo: slot alle 00/06/12/18 UTC. Ingresso: 21 slot (5 giorni). Uscita: 9 slot (oggi 2
  giorni). In futuro fino a 7 giorni.
- Addestramento su ERA5 dal 2002-01-01 al 2026-08-11. Variabili oggi:
  - superficie: t2m, d2m, msl, sp, u10, v10, tcc, sd, tcwv, tp e sf (accumuli su 6 ore);
  - quota: z500, t500, t850, q700;
  - statici ERA5: lsm, orografia e sue statistiche, vegetazione, laghi.
  Split cronologico: addestramento ~2002 -> ~03/2019, poi validazione e test.
- Punto prodotto: Vigo di Cadore, 46,5004 N 12,4726 E, 951 m (DEM Copernicus 944,7 m),
  Dolomiti, Italia, Veneto, provincia di Belluno, vicino ad Austria e Alto Adige.
- I tre obiettivi dell'autore:
  (1) NEVE: SWE fresca (mm d'acqua) su 24 e 72 ore, soglie 1, 10 e 20 mm, per fascia di quota
      <700, 700-1200, 1200-1700, >1700 m;
  (2) PUNTO: previsione affidabile al punto scelto (temperatura, neve, precipitazione, vento,
      nuvolosita');
  (3) TEMPO REALE: previsioni emesse da dati pubblicati entro 24 ore, confrontabili con i
      servizi meteo pubblici.
- Vincoli dell'autore:
  (a) H e' "puro": nessuna previsione di altri modelli per gli istanti bersaglio. Analisi e
      osservazioni sono ammesse come ingresso. Previsioni di altri modelli SOLO come benchmark.
  (b) Solo fonti ufficiali pubbliche (servizi meteo nazionali, EUMETSAT, ECMWF, Copernicus,
      NASA, NOAA, JAXA, agenzie regionali, enti di ricerca). Il mirror AWS gestito da ECMWF e'
      accettato per i dati ECMWF. Escludi aggregatori privati e siti amatoriali.
  (c) La precipitazione in ingresso in tempo reale puo' essere SOLO osservata (radar,
      satellite, pluviometri o loro analisi). Lo stesso prodotto, o uno con algoritmo
      compatibile e documentato, deve esistere come archivio per l'addestramento, idealmente
      dal 2002 e almeno da prima del 2019.
  (d) Il dato usato in addestramento e quello in tempo reale devono essere lo stesso
      prodotto: segnala ogni differenza di versione, algoritmo, risoluzione o reprocessing fra
      archivio e tempo reale.
- Esiti gia' misurati che fissano le PRIORITA':
  - Togliere la pioggia ERA5 dagli ingressi peggiora la neve sulle Dolomiti del 3,1%
    (significativo).
    => PRIORITA' 1: precipitazione OSSERVATA con archivio lungo e tempo reale, sul dominio o
       almeno su Alpi ed Europa.
  - Analisi IFS contro ERA5 (nov 2025-lug 2026), sulle Dolomiti: t2m -0,60 K (-1,06 K sopra
    1700 m); sp con errore medio 1368 Pa per orografie diverse; sd sopra 1700 m con errore
    medio 0,137 m contro una deviazione standard ERA5 di 0,095 m.
    => PRIORITA' 2: neve al suolo osservata e armonizzabile (SWE, altezza, copertura) e
       informazioni sull'orografia IFS e ERA5 (file, risoluzione) per ridurre sp.
  - PRIORITA' 3: osservazioni in stazione vicino a Vigo (temperatura, neve fresca, altezza
    neve, precipitazione) per verifica e correzione al punto.
  - PRIORITA' 4: tutto il resto (atmosfera in quota, satellite, statici, benchmark).

2. GIA' NOTO (verifica rapidamente e includi nel report; non rifare da zero)
- ERA5 su Copernicus CDS: fonte di addestramento. Il ritardo di ERA5T e' di circa 5 giorni:
  verificalo.
- Analisi IFS da ECMWF open data e mirror AWS ECMWF. Archivio usato dal 2025-11-21.
  - Prima del 21/11/2025 mancano sd, tcc e sf.
  - Fino al 12/05/2026 al posto di z500 c'e' gh500.
  - Nessuna precipitazione analizzata.
  Verifica cosa e' disponibile e da quando, risoluzione (0,25 gradi o 9 km), latenza, e
  quando e' cambiato il ciclo (50r1).
- CDSE, catalogo STAC https://stac.dataspace.copernicus.eu/v1/collections?limit=500
  (427 collezioni il 10/10/2026). Nessun dato atmosferico a griglia, nessuna
  precipitazione.
  - CLMS SCE Europa 500 m dal 2017-03-01: gia' scaricato. Il catalogo sembrava fermo al
    16/09/2026, poi il download e' arrivato al 28/09: misura la latenza reale.
  - MODIS MOD10A1/MYD10A1 dal 2000/2002 con ritardo di ~2 giorni.
  - CLMS SWE 5 km fino al 30/06/2024, Alpi mascherate.
  - Collezioni CLMS HR-WSI (`clms_wsi_*`) elencate ma vuote nel catalogo: verifica l'accesso
    da CLMS/WEkEO.
  - CLMS LST oraria 3 km ferma al 21/09; Sentinel-3 LST/WST NRT ~2 h; Sentinel-5P nubi NRTI
    ~40 min.
- Copernicus DEM GLO-30 su CDSE: gia' in uso.
- GeoSphere Austria (stazioni): gia' usato per stazioni; valuta anche INCA, SPARTACUS e altri
  prodotti a griglia GeoSphere.
- Meteosat SEVIRI: 15,5 GB gia' in archivio, ricerca rinviata. Includilo con dimensioni e
  latenza.

3. CANDIDATI MINIMI DA VERIFICARE (elenco obbligatorio, non esaustivo)
Devi aggiungere ogni altra fonte ufficiale pertinente che trovi.

A. Rianalisi e analisi (addestramento e tempo reale):
   ERA5, ERA5T, ERA5-Land, CERRA, CERRA-Land, COSMO-REA6 (DWD), MERRA-2 (NASA), JRA-3Q (JMA),
   analisi IFS (open data e AWS), analisi GFS/GDAS (NOAA), analisi ICON (DWD open data),
   ICON-CH1/CH2 (MeteoSwiss open data), AROME (Meteo-France open data), INCA (GeoSphere),
   eventuale nuova rianalisi ECMWF (ERA6: stato e data prevista).
B. Precipitazione osservata (PRIORITA' 1):
   - radar: OPERA EUMETNET (composito europeo, condizioni di accesso aperto), DPC
     Protezione Civile Italia (mosaico radar nazionale, SRI/SRT, archivio), ARPAV radar
     Veneto, MeteoSwiss CombiPrecip/RhiresD, DWD RADOLAN e RADKLIM, Meteo-France radar,
     GeoSphere INCA RR;
   - satellite: GPM IMERG Early/Late/Final (NASA; verifica la versione V07 e la latenza
     reale), EUMETSAT H SAF (H60, H61, H63, H64, H90 e simili), MSG MPE, GSMaP (JAXA),
     CMORPH (NOAA), PERSIANN-CCS e PDIR-Now (UC Irvine, ente di ricerca), CHIRPS e CHIRP;
   - griglie da pluviometri: E-OBS (ECA&D), SPARTACUS (GeoSphere), griglie regionali
     italiane (ARPAV, Trentino, Alto Adige), APGD (MeteoSwiss);
   - prodotti fusi: ERA5-Land (non osservato: segnalalo), MSWEP (verifica che sia ufficiale
     o accademico e la licenza).
C. Neve:
   MODIS MOD10A1/MYD10A1, VIIRS VNP10A1/VJ110A1 (NASA), NOAA IMS (4 km dal 2004, 1 km dal
   2014), H SAF snow (H10, H11, H12, H13, H34, H35, H65 e simili), GlobSnow, CLMS HR-WSI via
   CLMS/WEkEO, AMSR2 SWE (JAXA/NSIDC), SLF IMIS (Svizzera), reti neve ARPAV, Meteotrentino,
   Provincia Bolzano (open data meteo), GeoSphere neve, Meteomont.
D. Stazioni (verifica al punto e correzione):
   - stazioni ARPAV vicino a Vigo (Cadore: Vigo, Pieve, Auronzo, Lorenzago, Santo Stefano,
     Sappada, Cortina, Misurina): elenco, variabili, quota, distanza da Vigo, periodo,
     accesso, licenza, formato;
   - Provincia di Bolzano e Meteotrentino open data, GeoSphere TAWES;
   - sinottiche via WMO WIS2 (Global Broker / Global Cache, BUFR in tempo reale);
   - NOAA ISD e GHCN-d, ECA&D serie giornaliere.
E. Atmosfera in quota e satellite:
   radiosondaggi (IGRA2 NOAA, WIS2), Meteosat SEVIRI e MTG FCI (EUMETSAT Data Store:
   latenza, dimensioni, licenza), MTG Lightning Imager, prodotti NWC SAF.
F. Statici: Copernicus DEM (gia' in uso), orografia IFS e ERA5 (file "invariant" ufficiali),
   ESA WorldCover, CORINE, ghiacciai (GLIMS/RGI).
G. Benchmark (non ingressi): previsioni IFS HRES e AIFS open data, ICON, ICON-CH,
   AROME, bollettini e dati di verifica ARPAV.

4. METODO OBBLIGATORIO PER OGNI FONTE
a) Trova la documentazione UFFICIALE (pagina dell'ente o del prodotto, user guide, ATBD) e
   salvane l'URL e la data di accesso.
b) Verifica l'accesso con una richiesta reale: catalogo, elenco file, HEAD o GET. Salva in
   prove\ codice HTTP, header rilevanti e un estratto della risposta.
c) PERIODO: individua il PRIMO e l'ULTIMO file realmente presenti (non solo cio' che dice la
   documentazione).
d) LATENZA: per almeno 3 istanti recenti, ora di pubblicazione (header Last-Modified,
   campo "published" del catalogo o timestamp della directory) meno istante di validita'.
   Riporta minimo, mediana e massimo. Se non e' misurabile senza account, usa la
   documentazione e marca "latenza da documentazione".
e) DIMENSIONE:
   - byte reali per file e per giorno (HEAD Content-Length o dimensione dal catalogo, su
     almeno 3 file);
   - stima del totale archivio grezzo per il periodo utile 2002->oggi, o dall'inizio
     disponibile;
   - stima del ritaglio sul dominio H se il servizio lo permette;
   - stima dopo aggregazione sulla griglia H, con la formula esplicita
     istanti x 104.661 x byte per variabile.
f) CAMPIONE: se possibile senza account o con le credenziali gia' disponibili (sezione 6),
   scarica UN file piccolo (max 50 MB). Aprilo e registra variabili, unita', griglia o
   proiezione, risoluzione, fill value e copertura reale di Vigo (valore nella cella di
   Vigo, o "fuori copertura").
g) Valuta compatibilita' archivio/tempo reale, licenza (riuso per ricerca personale,
   attribuzione richiesta) e conformita' ai vincoli 1(a)-(d).
h) Assegna lo STATO FINALE (sezione 7).

5. CAMPI DI fonti.csv E DI OGNI SCHEDA (tutti obbligatori; "n/d" solo con motivo)
id, nome, ente, tipo (rianalisi|analisi|radar|satellite|stazioni|griglia_pluviometri|neve|
statico|benchmark), variabili, unita', risoluzione_spaziale, griglia_proiezione,
copre_dominio_H (tutto|parziale: quale|no), copre_vigo (si|no|valore_campione),
risoluzione_temporale, inizio_archivio_verificato, fine_archivio_verificata,
latenza_min_mediana_max, fonte_latenza (misurata|documentazione),
tempo_reale_entro_24h (si|no), stesso_prodotto_archivio_e_tempo_reale (si|no: perche'),
byte_per_file, file_per_giorno, gb_per_anno_grezzo, gb_totale_grezzo_periodo_utile,
gb_su_griglia_H, formato, metodo_accesso (protocollo, API, endpoint),
account_necessario (no|si: quale), licenza, attribuzione, conforme_vincoli (si|no: quale),
utilita_obiettivo_1, utilita_obiettivo_2, utilita_obiettivo_3 (alta|media|bassa|nessuna,
con una riga di motivazione), stato, url_documentazione, url_accesso, prove (percorsi in
prove\), note (cambi di versione, buchi, reprocessing, problemi noti).

6. REGOLE OPERATIVE E DI SICUREZZA
- Ambiente: Windows, PowerShell, Python in <cartella del repo>\.venv-local.
  Prima di ogni richiesta HTTPS imposta
  $env:REQUESTS_CA_BUNDLE = Join-Path $env:TEMP 'dwf_bench\windows_roots.pem'
  (rete con ispezione TLS).
- Credenziali: nel file .env del repository ci sono quelle CDS e CDSE. Puoi caricarle in
  memoria con dwf.credentials.load_env_file. Non stamparle mai, non scriverle in alcun file,
  non inviarle a host diversi da quelli del loro servizio.
  NON creare account, NON accettare licenze o termini per conto dell'utente, NON compilare
  moduli di richiesta dati. Se serve un account che non c'e' (es. NASA Earthdata, EUMETSAT
  EO Portal, H SAF, OPERA), lo stato e' BLOCCATO_DA_ACCESSO: raccogli tutto il resto da
  documentazione e cataloghi pubblici e descrivi esattamente come registrarsi, quanto costa
  (normalmente gratis) e i tempi di approvazione.
- Non usare librerie nuove e non installare pacchetti. Se un formato non si apre, leggi
  header e metadati con cio' che c'e' (requests, xarray, netCDF4, h5py, cfgrib, PIL, zipfile)
  e annota il limite.
- Non modificare nulla fuori dalla cartella di output. Non toccare datasets\, models\,
  registro\, configs\, src\, scripts\. Non avviare, fermare o rallentare i processi in
  corso: train_model, raccogli_operativo, archivio_operativo e ogni python.exe che non hai
  avviato tu. Nessun comando git che scrive (niente add, commit, push, checkout).
- Spazio disco: non scendere sotto 80 GB liberi su C:.
- Rete: massimo 4 connessioni parallele per host. Rispetta robots.txt e i limiti
  dichiarati. Su 429 o 503 usa backoff esponenziale fino a 10 minuti. Nessuno scraping
  aggressivo.
- Ogni affermazione nel report e' VERIFICATA (prova in prove\), DOCUMENTATA (URL ufficiale
  citato) o STIMATA (con formula e ipotesi). Mai affermazioni senza una di queste tre
  etichette. Non inventare URL, nomi di prodotti o numeri: se non lo trovi, cercalo per
  un'altra strada; se proprio non esiste, scrivi che non esiste e come l'hai accertato.
- Documentazione e dati reali discordanti: prevalgono i dati reali. Annota la discrepanza.

7. STATI FINALI AMMESSI (ogni fonte deve finire in uno di questi)
- VERIFICATO: accesso, periodo, latenza e dimensione misurati su dati reali, campione
  aperto.
- VERIFICATO_PARZIALE: accesso e dimensioni misurati, ma il campione o la latenza non sono
  misurabili senza account. Precisa cosa manca e perche'.
- BLOCCATO_DA_ACCESSO: serve un account o una richiesta formale. Tutto il resto e'
  documentato e la procedura di accesso e' descritta.
- NON_DISPONIBILE: il prodotto non esiste piu', non copre l'area o non e' ufficiale.
  Allega le prove.
- SCARTATO: esiste ma viola un vincolo (ad esempio e' una previsione usata come ingresso, o
  non e' ufficiale). Motivo esplicito.
"Confermato al 100%" significa: ogni fonte ha uno stato finale di questo elenco e ogni
campo e' supportato da una prova, un URL ufficiale o una stima con formula. Nessun "da
verificare", "probabilmente", "circa" senza numeri o "TODO" nel report finale.

8. CONTENUTO DI README.md
1. Sintesi in 15 righe: cosa conviene usare per ciascun obiettivo (1 neve, 2 punto,
   3 tempo reale) e perche'.
2. Tabella delle fonti candidate per la PRECIPITAZIONE OSSERVATA, in ordine di idoneita',
   con: archivio dal, latenza, risoluzione, copertura Alpi e dominio, stesso prodotto
   archivio/tempo reale, GB su griglia H, stato.
3. Tabella per la NEVE (copertura, SWE, altezza) con lo stesso schema, e confronto esplicito
   con la CLMS SCE gia' scaricata e con MODIS dal 2000.
4. Tabella STAZIONI entro 30 km da Vigo: id, nome, quota, distanza, variabili, periodo,
   accesso.
5. Tabella RIANALISI e ANALISI: training contro tempo reale, coerenza delle versioni.
6. Proposta di set finale di ingressi e di verifica, con peso totale:
   - GB grezzi da scaricare;
   - GB su griglia H;
   - tempo di download stimato con banda misurata nei tuoi test;
   - margine rispetto allo spazio libero.
7. Rischi e lacune: cio' che manca per raggiungere gli obiettivi e quali fonti lo
   coprirebbero se si ottenesse l'accesso.
8. Riepilogo stati: conteggio per stato ed elenco delle fonti BLOCCATO_DA_ACCESSO con la
   procedura di accesso.

9. CICLO DI LAVORO E CRITERI DI COMPLETAMENTO
Ripeti senza fermarti:
  1) INVENTARIO: aggiungi in fonti.csv ogni candidato della sezione 3 e ogni nuova fonte
     ufficiale trovata nelle documentazioni, nei cataloghi (CDS, CDSE STAC, EUMETSAT Data
     Store, ECMWF, NOAA, NASA CMR/Earthdata search pubblica, WMO WIS2, open data dei servizi
     nazionali e regionali) o nei riferimenti incrociati.
  2) VERIFICA: applica la sezione 4 alle fonti senza stato finale, in ordine di priorita'
     della sezione 1.
  3) AUDIT: rileggi ogni riga di fonti.csv e ogni scheda. Ogni campo vuoto, non provato o
     vago, e ogni stato non finale, torna in VERIFICA. Ricontrolla a campione 5 numeri gia'
     marcati VERIFICATO rifacendo la misura. Se un numero cambia, correggilo e ricontrolla
     tutta la fonte.
  4) Annota l'iterazione in registro_iterazioni.md.
Il lavoro e' COMPLETO solo quando, nello stesso momento:
  - tutte le fonti della sezione 3 sono in fonti.csv con stato finale;
  - due AUDIT consecutivi non trovano nulla da correggere e nessuna fonte nuova;
  - README.md contiene tutte le 8 parti con numeri;
  - i campioni in %TEMP%\fonti_dati_campioni\ sono stati cancellati;
  - nessun file contiene credenziali (cerca con una regex "password|token|secret|apikey").
Solo allora rispondi con un messaggio finale breve:
  - percorso della cartella;
  - numero di fonti per stato;
  - le 3 migliori opzioni per la precipitazione osservata e per la neve;
  - il peso totale del set proposto;
  - l'elenco delle fonti BLOCCATO_DA_ACCESSO con cio' che l'utente deve fare.
