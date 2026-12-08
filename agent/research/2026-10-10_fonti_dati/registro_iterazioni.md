# Registro iterazioni

## 2026-10-11 - discontinuita' dei listing legacy CMORPH

- Il listing NOAA `global_CMORPH/3-hourly_025deg/` contiene 99 file/date: dal 2017-01-01 al 2017-04-08, poi un solo file 2017-10-02 (gap di 176 giorni tra le date elencate). Il listing `30min_8km/` contiene 864 file su 36 date, 2017-03-01/2017-04-04 e 2017-10-02 (gap di 180 giorni tra l'ultimo giorno primaverile e ottobre). Sono index correnti di path legacy terminati, non un archivio continuo dal 2002. Metriche ricalcolate da `prove/cmorph-archive-listings.json`.
- Aggiornate la nota della scheda e la riga README: V1.0 RAW resta non trovato, V0.x 3HLY pubblico osservato dal 2023 e listing legacy incompleto. Stato `VERIFICATO_PARZIALE`, `fonti.csv` invariato.

## 2026-10-11 - distinzione e accesso del reprocessing CMORPH V1.0

- Il README NOAA CPC distingue V0.x, prodotto operativo con algoritmo/ingressi evolutivi dal dicembre 2002, da V1.0 rielaborato con algoritmo e input fissati, dichiarato dal gennaio 1998. Il CTL V1.0 specifica il prodotto RAW 0,25 gradi/3 ore dal 1998-01-01, ma il root ufficiale corrente elenca solo `CTL/` e `REF/`; il percorso RAW mensile per gennaio 1998 e ottobre 2026 restituisce HTTP 404. Prove `prove/cmorph-v1-readme-ref-root.json`, `prove/cmorph-v1-root-listing.json`, `prove/cmorph-v1-raw-3hour-control-file.json` e `prove/cmorph-v1-data-path-listings.json`.
- La copertura 1998-presente e l'omogeneita' sono dichiarazioni del README/CTL, non archivio V1.0 disponibile verificato. I record V0.x attualmente raggiungibili e campionati non dimostrano un archivio continuo pre-2019 e hanno algoritmo evolutivo; nessuna parita' con un NRT V1.0 raggiungibile e' stata dimostrata. Aggiornati scheda CMORPH e riga README; `fonti.csv` invariato, nessun dato meteo aggiuntivo scaricato.

## 2026-10-11 - primo granulo catalogato IMERG Early/Late V07

- Query anonima CMR ordinata per `start_date` crescente, una risposta per collection: Early (`C2723758340-GES_DISC`) e Late (`C2723754845-GES_DISC`) restituiscono entrambe come primo record un granulo con `time_start` 1998-01-01T00:00:00Z e nome V07B. Il record recente gia' acquisito per ciascuno stream e' V07C. Evidenza di metadata del catalogo, non verifica di download, continuita' dell'archivio o parita' dei dati tra revisioni; i campi CMR `granule_size` non sono interpretati per unita'. Prova `prove/imerg-v07-first-granules.json`.
- Aggiornato `inizio_archivio_verificato` nelle schede Early e Late come primo record CMR catalogato, specificando che il file non e' stato scaricato e linkando il nuovo proof. Stato invariato: Early `BLOCCATO_DA_ACCESSO`, Late `VERIFICATO_PARZIALE`; nessuna modifica a `fonti.csv`, README o payload meteorologici.

## 2026-10-11 - archivio e latenza dichiarati GSMaP

- La User Guide JAXA dichiara pioggia in mm/h, griglia 0,1 gradi e cadenza oraria. Le FAQ ufficiali riportano GSMaP_NRT v8 dal 1998-01-01 a oggi: serie retrospettiva 1998-01-01/2021-11-30 e prodotto con latenza dichiarata di 4 ore dal 2021-12-01. La tabella indica copertura globale 90S-90N; la risoluzione documentata per il prodotto NRT puo' essere 0,1 o 0,25 gradi secondo la FAQ sui formati. Prove `prove/gsmap-user-guide.json` e `prove/gsmap-product-faqs.json`.
- La stessa FAQ dichiara GSMaP_NOW v8 a latenza 0 ore dal 2021-12-06, ma la tabella del catalogo limita il prodotto a 24 ore e precisa che i dati vengono cancellati; non sostituisce quindi l'archivio NRT. L'elenco JAXA espone anche GSMaP_Gauge_NRT e GSMaP_Gauge, ma la loro equivalenza algoritmica con la serie NRT e l'idoneita' specifica per H non sono dimostrate.
- La pagina di registrazione JAXA documenta le condizioni d'uso dei servizi e la citazione richiesta; la User Guide afferma che i dati binari/CSV si ottengono da FTP protetto da password previa registrazione. Nessuna registrazione, accettazione di termini o richiesta e' stata effettuata. Le pagine guida/FAQ hanno risposto HTTP 200, ma non e' stato interrogato l'FTP né verificato alcun file, valore, primo/ultimo asset, byte, latenza reale o aggiornamento corrente; periodo e latenza sono quindi dichiarazioni documentali, non misure.
- La FAQ 20 dichiara che G-Portal distribuisce GSMaP_NRT/MVK/Gauge in HDF, mentre Global Rainfall Watch li offre in binario/testo. L'URL del portale indicato dalla FAQ (`https://www.gportal.jaxa.jp/gpr/`) con `?lang=en` restituisce HTTP 404; non e' stata provata una URL alternativa. Prove aggiuntive `prove/gsmap-gportal-faq.json` e `prove/gsmap-gportal-landing.json`.
- GSMaP resta `VERIFICATO_PARZIALE`: candidato promettente per archivio pre-2019 e input osservato entro 24 ore secondo la specifica NRT, ma accesso ai file, volume H, copertura effettiva e coerenza della versione retrospettiva con il feed operativo restano da verificare. Nessuna scheda, README o `fonti.csv` modificati e nessun dato meteorologico scaricato. La prova aggiuntiva `prove/gsmap-product-faqs.json` contiene solo testo visibile estratto da tre FAQ ufficiali, sotto 1 MB.

## 2026-10-11 - documentazione pubblica CHRS per PERSIANN-CCS

- La pagina UCI CHRS collegata dal portale conferma che PERSIANN-CCS e' un prodotto del centro di ricerca dell'ateneo e mostra un esempio di accumuli orari dal 2015-10-21 20:00Z al 2015-10-25 15:59Z. La landing del portale espone opzioni di selezione temporale oraria/giornaliera e CCS, ma sono elementi dell'interfaccia, non prova di copertura o disponibilita' degli asset. Prove `prove/chrs-about-page.json`, `prove/chrs-research-areas.json`, `prove/chrs-satellite-precipitation.json` e `prove/persiann-ccs/risposta.json`.
- Il controllo robots ha vietato la richiesta allo script CHRS `js/lagTimeCCS.js` prima del GET; nessun contenuto e' stato acquisito. La pagina CHRS generale sulla precipitazione discute requisiti generici di prodotti satellitari giornalieri a 0,25 gradi, senza attribuire tali caratteristiche al CCS. Prova di blocco `prove/persiann-ccs-lag-script.json`.
- Periodo continuo del CCS, versione, griglia/unita', ritardo, dimensioni, accesso anonimo e licenza del prodotto restano non verificati; nessun dato meteorologico e' stato scaricato. La scheda resta `VERIFICATO_PARZIALE`, senza modificare scheda, README o `fonti.csv`. PERSIANN-CDR e PDIR-Now sono prodotti distinti e non sono stati inferiti dal CCS.

## 2026-10-11 - contatori pubblici CHRS non valorizzati

- La pagina Statistics ufficiale (HTTP 200, 15.808 B) presenta contatori di download separati per PERSIANN-CCS e PDIR-Now, ma la risposta HTML contiene ancora i placeholder Angular `{{ccs_byte}}` e `{{pdir_byte}}`; non restituisce volumi, periodo o timestamp di pubblicazione. Prova `prove/chrs-statistics.json`.
- Il risultato non verifica accesso o uso dei file e non cambia gli stati `VERIFICATO_PARZIALE` delle due schede. Collegata la prova a `schede/persiann-ccs.md` e `schede/pdir-now.md`; nessun account creato e nessun dato meteorologico scaricato.

## 2026-10-11 - periodo e accesso APGD

- La pagina ufficiale KNMI/C3S APGD (HTTP 200, 100.753 B) descrive APGD come griglia alpina ad alta risoluzione da pluviometri: dataset statico, non aggiornato, rilasciato nel 2013 per 1971-01-01/2008-12-31. Dichiara accesso gratuito non commerciale previa registrazione sulla pagina APGD; APGDEns e' distinto, rilasciato nel 2019 per lo stesso periodo, gratuito per ricerca/educazione non commerciale su richiesta a MeteoSwiss. Non e' quindi una fonte operativa entro 24 ore.
- Il link ufficiale MeteoSwiss etichettato `APGD webpage` restituisce HTTP 404; il PDF `ProdDoc_APGD.pdf`, linkato dalla pagina, ha HEAD HTTP 200 e Content-Length 435.580 B. Nessun body PDF o dato scientifico e' stato scaricato: non e' disponibile un estrattore PDF nell'ambiente. Non sono stati creati account o inviate richieste. Prove: `prove/apgd-official-access-page.json`, `prove/apgd-meteoswiss-registration.json`, `prove/apgd-product-documentation-head.json`; la pagina EnviDat generica preesistente e' `prove/apgd/risposta.json`.
- Nessun file grigliato e' stato identificato o misurato; dimensioni, griglia/proiezione dettagliata, valore a Vigo e modalita' corrente di registrazione restano non verificati. La voce resta `VERIFICATO_PARZIALE` senza modificare scheda, README o `fonti.csv`; APGD e APGDEns non sono stati fusi come se fossero lo stesso prodotto.
- Audit strutturale read-only dopo gli aggiornamenti: CSV 124 x 37 senza vuoti, 124 schede, 344 JSON parseabili e sotto 1 MB, 252 riferimenti JSON senza mancanti. Scansione pattern credenziali su 492 file: zero match; cartella campioni assente; 117,74 GiB liberi su C:. Restano incompleti i gate scientifici e i due audit consecutivi richiesti per chiudere il dossier.

## 2026-10-11 - aggiornamenti giornalieri e archivio E-OBS

- La pagina ufficiale E-OBS, acquisita via HTTPS (HTTP 200, 170.516 B), dichiara la release completa 33.0e, maggio 2026, per RR dal 1950-01-01 al 2025-12-31. La tabella collega file NetCDF `rr_ens_mean` a 0,1 e 0,25 gradi; il link 0,25 gradi e' diretto, ma il file non e' stato richiesto.
- La guida KNMI ufficiale (HTTP 200, 139.856 B) dichiara aggiornamenti E-OBS giornalieri con un giorno di ritardo; le release complete escono due volte l'anno e vi sono aggiornamenti mensili provvisori C3S. Il ritardo e' documentale, non misurato su tre timestamp. Prove: `prove/eobs-current-product-links.json`, `prove/eobs-daily-full-guide.json` e pagina gia' archiviata `prove/eobs/risposta.json`.
- Per il NetCDF RR 0,25 gradi della 33.0e, il controllo robots sul dominio S3 non e' verificabile (robots HTTP 403); l'helper si e' fermato prima di HEAD/GET ai dati. Esito in `prove/eobs-v33-rr-head.json`. Nessun mirror tentato, nessun file scientifico o valore scaricato/letto; dimensione, asset effettivi, parita' tra flusso giornaliero e release complete e latenza misurata restano ignoti.
- E-OBS resta `VERIFICATO_PARZIALE`: il giorno di ritardo e' dichiarato, ma accesso ai file, estremi reali del feed daily, dimensioni e compatibilita' archivio/operativo non sono verificati. Scheda, README e `fonti.csv` non modificati.

## 2026-10-11 - distinzione del candidato CHIRP

- La pagina ufficiale CHC gia' archiviata per CHIRP porta alla famiglia CHIRPS; la pagina CHIRPS v3 definisce CHIRP come stima satellitare infrarossa combinata con osservazioni in situ. I cataloghi GEE collegati espongono due collezioni daily CHIRPS (`rnl` e `sat`), non una collezione autonoma CHIRP. Prove: `prove/chirp/risposta.json`, `prove/chirps/risposta.json`, `prove/chirps-v3-documentation.json`, `prove/chirps-v3-earthengine-catalogs.json`.
- Nelle pagine e nei cataloghi ufficiali consultati non e' stato identificato un endpoint/file autonomo per CHIRP; questo non dimostra che un prodotto separato non esista. Accesso a un archivio CHIRP autonomo, periodo, cadenza, dimensioni, licenza prodotto-specifica e latenza restano non verificati. Nessun file meteorologico scaricato.
- La voce `chirp` resta `VERIFICATO_PARZIALE`, senza promozione o riclassificazione; scheda, README e `fonti.csv` non sono stati modificati.

## 2026-10-11 - documentazione e accesso CHIRPS v3

- La pagina ufficiale CHC v3 (HTTP 200, 38.968 B) dichiara copertura 60S-60N su terre emerse, griglia 0,05 gradi e serie dal 1981 a quasi-presente. Distingue Preliminary, disponibile due giorni dopo la fine di una pentade, e Final, prodotto mensilmente di norma nella terza settimana del mese successivo. La risoluzione giornaliera e' derivata dai totali pentadali: `rnl` usa ERA5 e `sat` usa IMERG Late V07; non sono due osservazioni giornaliere indipendenti. La pagina dichiara licenza CC BY 4.0/public domain.
- I cataloghi Earth Engine ufficialmente linkati (entrambi HTTP 200) riportano per `UCSB-CHC/CHIRPS/V3/DAILY_RNL` e `.../DAILY_SAT` disponibilita' 1981-01-01/2026-08-31, cadenza 1 giorno, pixel 5.566 m e banda `precipitation` in mm/d. Sono estremi dichiarati nei cataloghi, non listing o file binari verificati; il dato catalogato terminava 41 giorni prima dell'acquisizione del 2026-10-11.
- Robots ha vietato, prima del GET, il README tecnico diretto e i listing ufficiali root e `daily/` di `data.chc.ucsb.edu`; nessun endpoint alternativo o mirror e' stato tentato. Prove: `prove/chirps-v3-documentation.json`, `prove/chirps-v3-earthengine-catalogs.json`, `prove/chirps-v3-repository-access.json` e `prove/chirps-daily-readme.json`.
- La disponibilita' Preliminary dichiarata oltre 24 ore non soddisfa il vincolo operativo; i cataloghi daily non dimostrano un feed aggiornato entro 24 ore e `rnl`/`sat` dipendono rispettivamente da ERA5/IMERG Late. Il dominio dichiarato include Vigo ma esclude la fascia H 60-75N. Non sono stati verificati accesso ai file CHC, primo/ultimo asset reale, byte/file, volumi d'archivio, pixel a Vigo o latenza misurata. Nessun dato meteorologico e' stato scaricato o letto.
- La scheda, il README e `fonti.csv` non sono stati modificati; lo stato resta quello esistente (`VERIFICATO_PARZIALE`) senza promozione. I gate quantitativi e di accesso non sono soddisfatti.
- Audit strutturale read-only: CSV 124 x 37 senza campi vuoti; 124 schede; 337 JSON parseabili, tutti sotto 1 MB; 246 riferimenti JSON senza mancanti. Scansione pattern credenziali su 485 file: zero match. Directory `%TEMP%\\fonti_dati_campioni` assente; spazio libero C: 117,76 GiB. Questo audit non verifica i gate scientifici e non e' uno dei due audit consecutivi di completamento.

## 2026-10-11 - accesso STAC MeteoSwiss RhiresD e RprelimD

- La pagina ufficiale della famiglia linka la collection STAC `ch.meteoschweiz.ogd-surface-derived-grid`, licenza CC-BY, bbox 5.96-10.49 E / 45.82-47.81 N. La documentazione della famiglia indica griglia 1 km e analisi statistiche da stazioni/satellite/radar; Vigo (12.4726 E) e' fuori bbox. Prove collection e pagina ufficiale in `prove/meteoswiss-rhiresd/`.
- Acquisite 15 pagine STAC complete da item 202509 a 20261012: 10 asset finali RhiresD mensili 2025-12/2026-09; 59 asset RprelimD giornalieri 2026-08-12/2026-10-10 con 2026-08-18 assente. La pagina 16 non ha prodotto JSON completo accettato; status e causa non furono persistiti, quindi paginazione e limiti d'archivio restano non determinati. Riepilogo `prove/meteoswiss-rhiresd/stac-pagination-summary.json`.
- Otto HEAD senza download: RhiresD finale 12.586.087-12.978.287 B su cinque mesi; RprelimD 1.211.647 B su tre giorni. Proxy Last-Modified meno timestamp finale nel filename sugli ultimi tre mesi finali: 256.021/640.156/640.175 h; tre giorni preliminari: 36.286/36.299/36.301 h. Convenzione valid-time e latenza di pubblicazione non confermate. Stime grezze: 0.153857 GB/anno finale (media cinque mesi x 12) e 0.442251 GB/anno preliminare (1.211.647 B x 365); non sono volumi annuali misurati.
- Un RprelimD del 2026-10-09, HTTP 200/1.211.647 B, e' stato scaricato temporaneamente; header `894844460d0a1a0a` indica container HDF5. xarray/SciPy non ha aperto il file NetCDF4; nessuna dipendenza installata, campione cancellato, valori non conservati. I PDF di prodotto sono linkati dalla pagina ufficiale ma il fetch non ne ha estratto testo.
- Aggiornati scheda e tabella README; RhiresD mensile finale e RprelimD giornaliero preliminare restano prodotti distinti, senza compatibilita' algoritmo dimostrata. `fonti.csv` e stato invariati; RhiresD non copre Vigo.

## 2026-10-11 - giorno adiacente archivio storico Bolzano

- Query giornaliera bounded per Sesto (91510MS), sensore N, 2021-07-02: HTTP 200, 288 record/timestamp non mancanti dalle 00:00 alle 23:55 CEST, a intervalli di 5 minuti.
- Le query del 2021-07-05/06/07 hanno restituito HTTP 200 e 288 record/timestamp non mancanti al giorno, dalle 00:00 alle 23:55 CEST. Insieme alle prove del 2021-07-01/02/03/04, `prove/bolzano-historical-20210705-sample-metrics.json`, `prove/bolzano-historical-20210706-sample-metrics.json` e `prove/bolzano-historical-20210707-sample-metrics.json` documentano sette giorni consecutivi. Tutti i payload temporanei sono stati cancellati; i valori osservativi non sono stati conservati.
- Il campione di una settimana non dimostra continuità dell'archivio oltre il 2021-07-01/07, completezza annuale, latenza di pubblicazione o parità generale current/history. Aggiornate scheda e README; `fonti.csv` invariato.

## 2026-10-11 - verifica finestra estesa API Meteotrentino

- Per T0404, query realtime `h=168`, `h=336` e `h=8760` hanno restituito lo stesso payload size (681.215 B), 1.546 timestamp e intervallo 2026-10-04T13:25+01/2026-10-11T13:20+01. La risposta `h=336` e' stata acquisita alle 12:23:50 UTC; le ore esatte delle altre due richieste non sono state conservate.
- Il `HEAD` su h=8760 ha restituito HTTP 500 prima del GET; GET limitati a 1 MiB hanno restituito HTTP 200 e JSON completo. Payload non salvati e valori non conservati. Prova comparativa `prove/trentino-realtime-window-range-metrics.json`.
- Non e' dimostrato se l'endpoint abbia un tetto a sette giorni o retention effettiva dello stesso intervallo; non e' stato dimostrato un archivio piu' lungo. Aggiornati scheda e README; stato e `fonti.csv` invariati.

## 2026-10-11 - qualita' temporale campione realtime Meteotrentino

- Secondo campione quality del servizio T0404 `h=72`: HTTP 200, 208.048 B, 472 feature/timestamp distinti dal 2026-10-08T13:25+01 al 2026-10-11T13:20+01; age proxy HTTP Date-valid-time 94 s.
- Dei 471 intervalli, 443 erano di 300 s e 28 di durata diversa; minimo/mediana/massimo 300/300/17.400 s (gap massimo 4 h 50 min). `prec(mm)` era numerico in 472/472 feature; temperatura, pressione, umidita' e radiazione solare in 158/472; `radsn(W/mq)` non nullo in 0/472. Valori mai stampati o conservati.
- Prova aggregata `prove/trentino-realtime-api-quality-metrics.json`; aggiornati scheda e README. Il campione non dimostra cadenza, latenza di pubblicazione o completezza dell'archivio.

## 2026-10-11 - API realtime e servizio storico Meteotrentino

- Il client ufficiale dichiara `datiRealtimeUnaStazione?stazione={code}&h=72` e una pagina separata su `storico.meteotrentino.it`. GET HTTPS bounded per T0404: HTTP 200, GeoJSON 207.599 B, 471 feature/471 timestamp distinti dal 2026-10-08T13:20+01 al 2026-10-11T13:10+01; ultimo timestamp meno HTTP Date = age proxy 370 s. Nessun valore o body conservato.
- I nomi dei campi riportano unita' (prec mm, temperatura °C, pressione hPa, radiazione W/mq, vento m/s, umidita' %, altezza neve cm). Un campione solo non stabilisce latenza o cadenza.
- Il client punta il servizio storico a HTTP; tentato solo HTTPS. Il controllo `https://storico.meteotrentino.it/robots.txt` e' fallito con TLS unexpected EOF prima del GET dati; nessun fallback HTTP. Prove: `prove/trentino-realtime-api-metrics.json` e `prove/trentino-historical-https-access-metrics.json`. Aggiornati scheda e README; licenza, retention storica e parita' restano non verificate; `fonti.csv` e stato invariati.

## 2026-10-11 - terzo confronto current/history Bolzano

- Per Sesto (91510MS), sensore N, il feed live aveva valid-time 11:55 UTC; l'API CKAN ha restituito 169 timestamp fino alle 12:00 UTC. Il timestamp live era presente, entrambi i valori erano non mancanti e il confronto in memoria ha restituito uguaglianza.
- Age proxy `HTTP Date - valid-time`: 919 s live e 620 s historical. I due confronti precedenti avevano invece valid-time live 11:25/11:35 assenti da risposte ferme a 11:20/11:30, con offset live-history +300 s; il terzo offset live meno ultimo historical e' -300 s.
- Un match puntuale non dimostra parita' generale o revisioni. Payload temporanei cancellati, valori non conservati; aggiornati scheda e README, `fonti.csv` e stato invariati.

## 2026-10-11 - ricerca pagina licenza Meteotrentino

- La ricerca WP REST per `licenza` ha restituito zero pagine; `open data` ha trovato la pagina ufficiale ID 1260. La pagina mappa stazioni non ha link con termini di licenza, riuso o catalogo.
- GET limitato della pagina OpenData via REST: HTTP 200, 222 B, `modified` 2026-09-28T15:40:51, contenuto visibile vuoto e nessun link/licenza nel body. Metadata in `prove/trentino-opendata-page-metrics.json`; il corpo non e' stato conservato.
- Esito inconcludente sul riuso dei feed: la pagina vuota non prova assenza di termini altrove. Licenza e status fonte invariati; `fonti.csv` intatto.

## 2026-10-11 - unita' di visualizzazione client Meteotrentino

- Ispezionato in memoria il client ufficiale `maps-layer/build/view.js` (HTTP 200, 657.075 B, Last-Modified 2026-09-09): i casi `unitOfMeasure` dei tooltip collegano `Minima`/`Massima` a °C, `PrecTotale` (sommato sui giorni selezionati come `precTotale`) a mm, `vento_max` a m/s e `HN`/`HS` del campo neve a cm.
- Sono unita' di visualizzazione, non un dizionario dati formale; `Media`, `numDati` e periodo di accumulo di HN non sono mappati. Corpo del client non salvato; prova `prove/trentino-client-unit-mapping.json` con il solo mapping. Script di sonda temporanei rimossi.
- Aggiornati scheda e README; licenza, archivio e latenza restano non verificati. `fonti.csv` e stato invariati.

## 2026-10-11 - secondo campione feed Meteotrentino

- Ricampionati i tre feed JSON pubblici con il collector bounded: aggregati giornalieri HTTP 200, 142.040 B e 656 record dal 2026-10-05 al 2026-10-10; neve HTTP 200, 36.228 B e 55 punti; localita' HTTP 200, 217.290 B e 106 punti.
- Nell'ultimo giorno aggregato risultavano 109 ID stazione, 106 associati a coordinate; nessuno entro 30 km da Vigo. Marmolada (Sas Del Mul) resta la stazione giornaliera attiva piu' vicina a 45,76 km. Le dimensioni sono dei payload JSON decodificati, non dell'archivio.
- Esaminate in memoria la pagina stazioni e la sua rappresentazione WP REST (HTTP 200, 11.561 B): nessuna dichiarazione di licenza o mapping esplicito campo-unita'. Il client JS contiene token compatibili con unita', ma senza associazione verificabile ai campi; nessuna conclusione aggiunta.
- Il giorno piu' recente nel feed non stabilisce la latenza di pubblicazione. Valori e payload temporanei eliminati; licenza, unita', retention e parita' archivio/NRT restano non verificate. Aggiornati scheda e README; `fonti.csv` e stato invariati.

## 2026-10-11 - confronto timestamp feed live/API Bolzano

- Due confronti in memoria tra feed valley live e API storica CKAN per Sesto (91510MS), sensore N: live/history 11:25/11:20 UTC e 11:35/11:30 UTC; entrambe le coppie hanno un gap di 300 s e il latest valid-time live non era nella risposta storica. Nessun valore confrontato (`values_equal=null`).
- Proxy `HTTP Date - valid-time`: età live/history 864/1.164 s e 399/700 s; età osservativa, non latenza di pubblicazione. I payload temporanei sono stati cancellati e nessun valore conservato.
- I risultati non provano disuguaglianza o parità generale; documentano due assenze di overlap al valid-time corrente campionato. Aggiornati collector, prova, scheda e README; stato e `fonti.csv` invariati.

## 2026-10-11 - accesso same-day API CKAN Bolzano

- Query giornaliera bounded per Sesto (91510MS), sensore N, data 2026-10-11: HTTP 200, 8.213 B, 161 record non mancanti dalle 00:00 alle 13:20 CEST.
- Header `Date` 11:35:27 UTC meno ultimo valid-time 11:20 UTC = proxy di età 927 s. Conferma dati dello stesso giorno via API CKAN che dichiara CC0; è un'età osservativa, non latenza di pubblicazione o cadenza.
- Valori e payload temporaneo eliminati. Licenza della risorsa API distinta da quella del feed statico; valori API/static e parità archivio/current non confrontati. Aggiornati scheda e README, senza cambiare `fonti.csv` o stato.

## 2026-10-11 - bracket giornaliero archive Bolzano 2021

- Interrogati giorni singoli per Sesto (91510MS), sensore N: 2021-06-29 HTTP 200/3 B/zero record parsati; 2021-06-30 HTTP 200/9.794 B/192 record non mancanti dalle 08:00 alle 23:55 CEST; 2021-07-01 HTTP 200/14.690 B/288 record.
- Il 2021-06-01, 06-15, 06-23 e 06-27 e il 2021-01-01 hanno restituito 3 B e zero record parsati; 2021-08-01 ha restituito 288. Il 30 giugno è il primo giorno non vuoto nel bracket interrogato, non prova del first record o della continuità dell'archivio.
- Payload temporanei cancellati e valori non conservati. Aggiornati scheda e README; `fonti.csv` intatto e stato invariato.

## 2026-10-11 - campionamento annuale storico Bolzano

- Interrogato il 10 ottobre con il collector bounded per Sesto (91510MS), sensore N: 2021-2025 hanno ciascuno restituito HTTP 200, 14.690 B e 288 record non mancanti ogni 5 minuti, dalle 00:00 alle 23:55 CEST.
- Le query per 2019-10-10 e 2020-10-10 hanno restituito HTTP 200, 3 B e zero record parsati; i tre campioni precedenti 2002-01-01, 2018-01-01 e 2019-01-01 hanno lo stesso hash SHA-256. Il body comune non è stato identificato semanticamente. Sono giornate isolate: non provano completezza annuale né una data iniziale continua.
- Nessun valore osservativo conservato e tutti i payload temporanei cancellati. Aggiornati scheda e README; `fonti.csv` intatto, stato invariato. Parità storico/live e riuso del feed statico restano non verificati.

## 2026-10-11 - terzo snapshot feed stazioni Bolzano

- Ricampionati i feed valley, mountain e watercourse e il dizionario sensori: 123 stazioni, una con sensore N entro 30 km (Sesto, 23,00 km). Tutti i feed dichiarano snapshot 11:00 UTC; ultimo valid-time precipitazione 11:05 UTC, retrieval 11:20:34 UTC.
- Età valid-time all'HTTP Date: 934 s; assieme ai due campioni precedenti, i tre proxy sono 453/793/934 s (min/mediana/max). Non sono misure di latenza di pubblicazione né garanzia di cadenza. Byte decodificati valley/mountain/watercourse: 106.620/60.227/27.959; non sono dimensioni d'archivio.
- Nessun valore osservativo conservato e sample temporanei cancellati. Aggiornate scheda e README; `fonti.csv` non modificato, stato `VERIFICATO_PARZIALE` invariato. Licenza del feed statico, archivio continuo e parità storico/live restano non verificati.

## 2026-10-11 - redazione di chiavi incorporate nelle prove

- Audit dei file testuali: cinque prove HTML archiviate contenevano valori con forma di Google Maps API key nei parametri `key=` degli script sorgente; quattro riferimenti `token` in JavaScript ARPAV erano nomi di proprietà/argomenti, non assegnazioni di credenziali.
- Redatti otto valori dalle cinque prove JSON (1/1/2/2/2), mantenendo URL, risposta HTTP e resto dell'evidenza; nessun valore e' stato registrato nel dossier o mostrato.
- Ripetuta la scansione globale di 374 file testuali: zero assegnazioni di credenziali, marker di chiavi private o pattern di chiavi provider residui. Tutti i 225 JSON delle prove sono parseabili; CSV, schede e README non sono stati modificati dalla bonifica.

## 2026-10-11 - verifica documentale e accesso Radar-DPC

- Individuata la documentazione ufficiale della piattaforma Radar-DPC v2 e salvate pagina prodotto, REST API, download e servizi WMS/WMTS in `prove/dpc-radar/documentazione-*.json`.
- La documentazione descrive prodotti SRI (mm/h) e SRT1 (mm, accumulo 1 h) ogni 5 min, GeoTIFF grezzi e history massima di 14 giorni; dichiara accesso Open Access e licenza CC BY-SA 4.0 con attribuzione e share-alike. Il periodo di 14 giorni non soddisfa l'archivio richiesto dal 2002/pre-2019.
- REST: una richiesta esplorativa SRI ha restituito HTTP 200, valid-time 2026-10-10 23:20 UTC e periodo `PT5M`; la prova avverte che l'ora esatta della richiesta non e' stata salvata e che un solo GET non misura latenza. Il workflow conforme si e' fermato per `robots.txt` API HTTP 503 dopo backoff esponenziale, senza ulteriori richieste ai dati. URL presigned e download raw non acquisiti.
- WMS GetCapabilities HTTP 200, 49.239 B: layer `radar:srt1`, CRS EPSG:4326/EPSG:900913, ma bbox dichiarata 0..90 e nessuna dimensione temporale nel layer. GetMap locale ha restituito HTTP 400 per vincoli di risoluzione/cache; nessuna immagine o file di prodotto e' stato salvato. La risposta esatta e' in `prove/dpc-radar/sample-metrics.json`.
- Aggiornate scheda e README con evidenza, limiti e stima esplicita float32 su H per 288 slot/giorno: 288 x 104.661 x 4 = 120.569.472 byte (0,120569 GB). Il regridding non e' stato eseguito; `fonti.csv` non e' stato modificato. Stato lasciato `VERIFICATO_PARZIALE` nel dossier, con i gate quantitativi ancora mancanti.
- Dopo gli aggiornamenti: script `py_compile` superato, 232 prove JSON parseabili, sette riferimenti DPC presenti, README ancora a otto sezioni, directory campioni assente e scansione credenziali zero candidati su 374 file testuali.

## 2026-10-11 - ricampionamento viewer pluviometrico ARPAV

- Ripetuto il campionamento limitato della vista HTML pubblica di Domegge di Cadore (ARPAV PREC, stazione 59): HTTP 200, HEAD Content-Length 13.115 B, corpo decompresso 257.224 B; il campione temporaneo e' stato cancellato.
- Il parser ha trovato 746 righe e 6.710 celle, con token temporali dal 02/09/2026 al 03/10/2026. I valori della tabella non sono stati decodificati o conservati; i byte HTML non sono dimensioni del dato sorgente.
- Il viewer dichiara dati degli ultimi due giorni ma il campione dell'11/10 termina circa otto giorni prima; non dimostra disponibilita' entro 24 ore. Le route XML/CSV precedentemente testate restano HTTP 200 a corpo vuoto e l'export pluriennale richiede email non inviata.
- Aggiornate scheda e README; `fonti.csv` non modificato. La variazione rispetto al campione del 10/10 (ultimo token 02/10) e' registrata senza promuovere lo stato.

## 2026-10-11 - secondo campione TAWES corrente

- Ripetuta una richiesta limitata alla stazione Sillian (11201), parametri RR/TL/SCHNEE: HTTP 200, 482 B, un timestamp valid-time 09:40 UTC; header Date 09:48:09 UTC e durata richiesta 0,907 s. Il campione temporaneo e' stato cancellato e i valori non sono stati conservati.
- Il proxy Date HTTP - valid-time e' 8,15 minuti, rispetto ai 10,85 minuti del campione del 10/10. Sono due timestamp distinti, non una distribuzione di latenza; la durata GET non e' latenza di pubblicazione.
- Estratto il contratto dall'OpenAPI gia' archiviata: `/station/current/{resource_id}` non espone un parametro di intervallo temporale. L'endpoint consente quindi solo il feed current, non una query di tre valid-time storici distinti.
- Aggiornate scheda e README, senza modificare `fonti.csv`. Stato `VERIFICATO_PARZIALE` invariato; restano da misurare un terzo valid-time, la cadenza e la parita' con il prodotto storico.

## 2026-10-11 - terzo GET TAWES e timestamp ripetuto

- Un terzo GET limitato ha restituito HTTP 200, 482 B e ancora il valid-time 09:40 UTC, già restituito dal GET precedente. Header Date 09:50:21 UTC; proxy Date-valid-time 10,35 min; durata GET 0,753 s, non latenza di pubblicazione.
- I tre GET del 10/10-11/10 coprono quindi solo due valid-time distinti (19:10 e 09:40 UTC). Il terzo campione richiesto per la soglia di tre istanti non e' stato ottenuto; non si deduce la cadenza dalla ripetizione ravvicinata.
- Il campione temporaneo e' stato cancellato. Aggiornati scheda e README; `fonti.csv` intatto e stato `VERIFICATO_PARZIALE` invariato.

## 2026-10-11 - terzo valid-time distinto TAWES

- Un ulteriore GET al feed current ha restituito HTTP 200, 482 B, valid-time 09:50 UTC e header Date 09:54:26 UTC; eta' osservativa 266 s. La durata GET 0,885 s non e' latenza di pubblicazione; campione temporaneo cancellato e valori non conservati.
- I quattro GET finora registrati coprono tre valid-time distinti (2026-10-10 19:10 e 2026-10-11 09:40/09:50 UTC); una risposta ha duplicato il valid-time delle 09:40. Prendendo un proxy per ciascun valid-time, l'eta' min/mediana/max e' 4,43/8,15/10,85 minuti. Sono proxy Date-valid-time, non misure di pubblicazione.
- Aggiornati scheda e README. L'OpenAPI non consente un intervallo temporale nell'endpoint current; restano non verificati cadenza e parita' con l'archivio storico. `fonti.csv` intatto e stato `VERIFICATO_PARZIALE` invariato.

## 2026-10-11 - overlap current/historical TAWES

- Il catalogo e l'OpenAPI documentano lo stesso resource ID `tawes-v1-10min` negli endpoint current e historical; historical accetta `start`/`end`.
- Query limitata alla stazione 11201, parametro RR e finestra 09:40-10:00 UTC attorno al current valid-time 09:50: HTTP 200, 425 B, tre timestamp e RR non mancante 3/3. Il valid-time 09:50 corrente e' presente nell'endpoint historical.
- Payload temporaneo cancellato; la prova `prove/geosphere-tawes-history-overlap-metrics.json` conserva solo metadata, conteggi e hash. I valori numerici dei due endpoint non sono stati confrontati; l'overlap temporale non dimostra parita' quantitativa completa.
- Aggiornate scheda e tabella README; stato resta `VERIFICATO_PARZIALE`, `fonti.csv` intatto.

## 2026-10-11 - confronto puntuale current/historical TAWES

- Eseguita una richiesta corrente e una historical per la stazione 11201 e i parametri RR/TL/SCHNEE, con finestra storica di 10 minuti sul valid-time corrente 2026-10-11 10:50 UTC. Entrambe HTTP 200; payload 482/522 B; tutti e tre non mancanti e numericamente uguali nel confronto in memoria. Turnaround 0,358/0,271 s, non latenza di pubblicazione.
- I file temporanei sono stati cancellati. La prova `prove/geosphere-tawes-value-parity-metrics.json` conserva hash, dimensioni, tempi, conteggi e risultato booleano, non i valori osservati.
- Evidenza limitata a tre parametri, una stazione e un valid-time: non prova parita' generale, revisioni o retention. Scheda e README aggiornati; `fonti.csv` intatto e stato invariato.

## 2026-10-11 - copertura del metadata TAWES current

- Ricalcolate le distanze haversine dal metadata current gia' archiviato (`prove/geosphere-tawes-current-metadata/risposta.json`): 288 stazioni con coordinate, 286 marcate attive, una entro 30 km da Vigo.
- La stazione entro 30 km e' SILLIAN, ID 11201, a 27,61 km. Calcolo con raggio terrestre medio 6371,0088 km; nessun nuovo accesso o valore osservativo acquisito.
- Aggiornate scheda e README; `fonti.csv` intatto. Il conteggio descrive il metadata timestampato 2026-10-10 19:10 UTC, non la copertura futura garantita.

## 2026-10-11 - periodo dichiarato dal metadata TAWES historical

- Aggiunto al collector pubblico il metadata endpoint `/station/historical/tawes-v1-10min/metadata`; richiesta singola HTTP 200, 86.874 B, con robots e limite di prova condivisi.
- Il metadata dichiara `start_time` 2026-07-11 00:10 UTC e `end_time` 2026-10-11 11:00 UTC, 288 stazioni e 53 parametri. Per Sillian (11201), `valid_from` 1997-03-04 non dimostra che il prodotto TAWES storico abbia dati continui da quella data; l'intervallo dichiarato del resource copre circa tre mesi.
- Salvato il metadata pubblico per riproducibilita'; nessun valore osservativo acquisito. Aggiornate scheda e README; `fonti.csv` intatto. I limiti del periodo e first/last record restano distinti.

## 2026-10-11 - campione al bordo inferiore TAWES

- Query historical limitata a Sillian (11201), RR/TL/SCHNEE e finestra 2026-07-11 00:10-00:20 UTC, al `start_time` dichiarato dal metadata: HTTP 200, 522 B, due timestamp restituiti.
- Al timestamp iniziale RR e TL sono non mancanti; SCHNEE e' mancante. Valori non conservati e sample temporaneo cancellato; la prova `prove/geosphere-tawes-archive-start-metrics.json` contiene solo metriche aggregate e booleani.
- Il test conferma dati al bordo per due parametri, non continuita' dell'archivio o copertura pluriennale. Aggiornati scheda e README; `fonti.csv` intatto.

## 2026-10-11 - campioni storici API Bolzano

- Query giornaliere limitate per Sesto (91510MS), sensore N: 2002-01-01, 2018-01-01 e 2019-01-01 hanno restituito HTTP 200, 3 B e zero record; non si inferisce l'assenza dei rispettivi anni interi.
- Il controllo positivo 2026-10-10 ha restituito HTTP 200, 14.690 B e 288 record/timestamp non mancanti, da 00:00 a 23:55 CEST a intervalli di 5 minuti. Un precedente campione dello stesso giorno aveva 281/283 record: i conteggi variano tra richieste.
- I valori osservativi e i payload temporanei sono stati eliminati. Aggiornati collector parametrico, scheda e README; `fonti.csv` intatto. Continuita', data iniziale e parita' con i feed live restano non verificate.

## 2026-10-11 - controllo accesso corrente IMS

- Il collector IMS originario eseguiva HEAD/GET senza il robots/rate-limit condiviso; aggiunta la chiamata a `_attendi_e_verifica_robots` prima di ciascuna richiesta. `py_compile` superato.
- Eseguito il collector aggiornato: `robots.txt` ha vietato il path del campione iniziale per entrambe le risoluzioni (4 km e 1 km). Entrambi i task si sono fermati prima di HEAD/GET ai dati; 0 byte scaricati, nessun mirror tentato e directory temporanea rimossa.
- Metriche d'esito registrate in `prove/ims-4km/sample-metrics.json` e `prove/ims-1km/sample-metrics.json`; README e schede avvertono che l'ultimo asset riuscito e' quello del 10/10 e non prova disponibilita' attuale. Stati CSV non modificati.

## 2026-10-11 - secondo snapshot feed stazioni Bolzano

- Ricampionati i feed valley, mountain e watercourse e il dizionario sensori: 123 stazioni, una con sensore N entro 30 km (Sesto, 23,00 km). Tutti i tre feed dichiarano snapshot 09:40 UTC; ultimo valid-time precipitazione 09:45 UTC, retrieval 09:52:33, HTTP Date 09:52:31.
- Eta' valid-time all'HTTP Date: 453 s, rispetto ai 793 s del campione del 10/10. Dimensioni payload decodificate valley/mountain/watercourse: 106.595/60.221/27.959 B; non sono dimensioni di archivio. Nessun valore osservativo conservato, sample temporanei cancellati.
- La coppia di snapshot mostra disponibilita' recente in due istanti, ma non misura latenza di pubblicazione o cadenza. Termini di riuso dei feed statici e parita' con l'archivio restano da verificare.
- Aggiornati scheda e README; `fonti.csv` non modificato e stato `VERIFICATO_PARZIALE` invariato.

## 2026-10-11 - copertura candidati precipitazione nel README

- Letto il CSV corrente prima di intervenire: e' un file non tracciato, 124 righe x 37 campi, strutturalmente valido; non e' stato rigenerato o modificato.
- Aggiunta al README una tabella supplementare per 27 candidati radar, satellitari e pluviometrici, con ID, periodo, latenza, risoluzione/copertura, compatibilita' archivio/tempo reale, GB su H e stato.
- Per le misure non presenti nella matrice sono riportati `n.d.` e la lacuna specifica; la tabella dichiara che non e' possibile ordinare i candidati per idoneita' con le prove attuali.
- Controllo automatico: 27 ID nell'ordine atteso, sette colonne uniformi e stati coincidenti con il CSV corrente. L'idoneita' scientifica e il ranking restano da verificare con dati reali.
- MeteoSwiss CPC: tre HEAD anonimi HTTP 200 (654417/190749/354812 B), tre proxy `created-valid_time` (4,89/4,89/5,65 min), 288 asset/giorno nei giorni completi e campione HDF5 da 354812 B; file temporaneo cancellato. Il listing ha 16 date, l'ultimo item e' senza CPC e la collezione dichiara una finestra di 14 giorni. Il parser HDF5 non e' disponibile; scheda e README aggiornati senza modificare `fonti.csv`.
- OPERA: collector reindirizzato alla pagina ufficiale della rete radar (HTTP 200, 280868 B). Documentati compositi NIMBUS pioggia/accumulo 1 h a 2 km e 15 min, CIRRUS riflettivita' a 1 km e 5 min, formato ODIM-HDF5 e licenza richiesta ai terzi. Scheda e README classificano l'accesso come bloccato; costo e tempi della licenza non pubblicati. `fonti.csv` resta non modificato e quindi disallineato su questa fonte.
- ARPAV radar: controllate pagina meteo live e catalogo open data ufficiali. Il live espone osservazioni automatiche di stazione degli ultimi 2 giorni; il dataset open data descritto e' CSV per stazione, mensile/annuale 1994-2025, CC BY 4.0. Nessuno dei due prova un mosaico radar; la scheda non e' promossa a `NON_DISPONIBILE` e resta esplicitamente non verificata, con lo stato del CSV segnalato come non conforme ai gate quantitativi.
- ARPAV stazione PREC Domegge: richieste GET alle route XML e CSV pubblicate dal viewer, entrambe HTTP 200, `text/html`, corpo 0 B; prove salvate in `prove/arpav-hourly-xml/` e `prove/arpav-hourly-csv/`. Il viewer pubblico campionato il 2026-10-10 aveva ultimo token 2026-10-02; nessun valore grezzo e' stato usato. Aggiornate scheda e README: stato entro 24 h negativo per il campione, export fino a 5 anni via email non richiesto.

## 2026-10-10 - doppio audit strutturale

- Eseguiti due audit strutturali consecutivi: 124 righe/37 campi, ID univoci, cinque stati ammessi con conteggi 118/3/1/2/0, campi valorizzati, 124 schede presenti e riferimenti alle prove esistenti; tutti i JSON collegati sono parseabili.
- Verificate le otto sezioni numerate del README, la tabella delle tre fonti bloccate, l'assenza della directory campioni in `%TEMP%` e 101,48 GB liberi su C:.
- Entrambi gli audit strutturali sono passati senza differenze; non equivalgono ai due audit scientifici richiesti dal prompt. Dimensioni/periodi/latenze dei prodotti restano incompleti per la maggior parte delle fonti e la localizzazione dell'intero dossier non e' terminata.

## 2026-10-10 - localizzazione delle note su precipitazione e stazioni

- Tradotte le note Bolzano delle sezioni 2/4 e le conclusioni su copertura locale, Meteotrentino e latenza nella sezione 7 del README.
- Conservati i conteggi (281/283 record Bolzano; 656 aggregati Meteotrentino), le distanze e le distinzioni fra eta' valid-time, cadenza e latenza di pubblicazione.
- Verifiche mirate sul testo superate; non e' stata eseguita alcuna nuova richiesta di rete o acquisizione di valori osservativi.

## 2026-10-10 - elenco delle stazioni ARPAV entro 30 km

- Analizzato il catalogo XML pubblico gia' salvato (`prove/arpav-hourly-precip-stations/risposta.json`) con parser XML; filtro per sensore `PREC` e distanza haversine dal punto Vigo di Cadore (raggio 6371,0088 km).
- Ricalcolati 20 record entro 30 km, con ID, nome, quota e distanza; il README non presenta piu' la sola stazione piu' vicina come elenco completo.
- Le stazioni sono metadata 2026; il CSV storico fino a 5 anni richiede richiesta email non inviata. Nessuna serie osservativa nuova o valore meteo e' stato acquisito.
- Controllo strutturale superato: 20 ID distinti e schema uniforme della tabella stazioni.

## 2026-10-10 - schema decisionale della tabella neve

- Estesa la sezione 3 del README a otto prodotti e otto colonne: copertura/risoluzione, periodo, latenza, tipo di misura nevosa, parita' archivio/NRT, GB su H e stato.
- Mantenuta la distinzione tra snow cover, classe IMS e SWE; i volumi IMS su H sono marcati come stime uint8, non regridding eseguiti.
- Controllo strutturale superato: 8 righe prodotto, 8 colonne e stati `VERIFICATO_PARZIALE` espliciti. La latenza NRT e la parita' restano non dimostrate per le fonti senza asset.

## 2026-10-10 - campi decisionali nella tabella precipitazione

- Estesa la tabella della sezione 2 del README con compatibilita' archivio/tempo reale, GB su griglia H e stato esplicito per 10 candidati.
- `n.d.` indica i casi senza regridding o senza dimensione di prodotto; i proxy CMR/STAC e l'eta' valid-time delle stazioni restano distinti dalla latenza di pubblicazione.
- Controllo strutturale superato: 10 fonti, 7 colonne; H90, export ARPAV e IMERG Early sono gli unici tre record bloccati elencati.

## 2026-10-10 - tabella comparativa rianalisi e analisi

- Sostituiti i punti elenco della sezione 5 del README con una tabella training/archivio, disponibilita' entro 24 ore e coerenza tra prodotto storico e operativo.
- Inclusi i principali candidati gia' presenti nell'inventario; i campioni HTTP sono distinti dalla latenza di pubblicazione e gli estremi di catalogo dai file reali enumerati.
- Controllo strutturale superato: 13 righe tabellari, candidati principali presenti e caveat di misura espliciti. La verifica quantitativa delle fonti resta incompleta.

## 2026-10-10 - localizzazione e verifica del record H SAF H90

- Tradotte in italiano le descrizioni H90 nel generatore e nel catalogo sorgente, mantenendo la distinzione tra disponibilita' dichiarata, redirect osservato a `need_login.php` e asset non scaricato.
- Registrati il requisito di autenticazione e il fatto che costo e tempi di approvazione non sono dichiarati nelle prove; non sono stati creati account.
- Rigenerazione completata: 124 fonti, 37 campi, cinque stati ammessi. H90 resta `BLOCCATO_DA_ACCESSO`; le prove collegate esistono.
- `py_compile`, Ruff mirato (`E9,F63,F7,F82`) e diagnostica VS Code superati.

## 2026-10-10 - riclassificazione accessi con autenticazione o richiesta formale

- Riclassificate `imerg-early`, `hsaf-h90` e `arpav-stations` come `BLOCCATO_DA_ACCESSO`: rispettivamente il GET anonimo reindirizza a Earthdata Login, H SAF Quick download reindirizza a `need_login.php`, e il CSV storico ARPAV fino a cinque anni e' richiesto via email.
- Distinti i cataloghi/metadati e le viste pubbliche dal payload IMERG e dall'export storico ARPAV; nessun account e' stato creato e nessuna richiesta ARPAV e' stata inviata.
- Costi e tempi di approvazione/accesso restano non dichiarati o non verificati dove le prove non li specificano; nessun valore e' stato inferito.
- Rigenerati CSV e schede: 124 fonti, 37 campi; `VERIFICATO_PARZIALE` 118, `BLOCCATO_DA_ACCESSO` 3, `NON_DISPONIBILE` 1, `SCARTATO` 2, `VERIFICATO` 0. I conteggi del README e la sezione 8 sono stati aggiornati.
- Le verifiche di dimensione prodotto e latenza end-to-end restano incomplete; i proxy timestamp esistenti non sono presentati come latenza di pubblicazione.

## 2026-10-10 - normalizzazione dei campi enum

- Il generatore normalizza ora i prefissi dei campi enum dopo tutti gli override, traducendo le categorie inglesi e preservando le motivazioni. Un prefisso non mappato interrompe la generazione.
- Rigenerati CSV e schede: 124 righe, 37 campi; nessun prefisso enum fuori vocabolario, nessuna scheda mancante o non corrispondente, nessun percorso prova mancante o inesistente e tutti i JSON referenziati sono parseabili.
- Restano da verificare gli stati rispetto alla definizione del prompt: `VERIFICATO_PARZIALE` richiede dimensioni misurate, requisito non dimostrato per la maggior parte delle fonti.

## 2026-10-10 - README set-weight total

- Added a provisional, explicitly estimated allocation for the proposed final set: 50% historical ERA5 fields, 25% observed precipitation, 15% snow observations/cover, and 10% local-station calibration and verification. The components sum to 100%; the allocation is not a model blend and remains conditional on unresolved source gates.
- Kept the existing per-workstream priority scores separate from the normalized set allocation to avoid presenting their 165% sum as a total weight.

## 2026-10-10 - inventory acceptance audit

- Re-audited the generated inventory: 124 source rows, 37 fields, 124 matching per-source sheets (excluding the `fonti.md` index), valid status/type enums, no field mismatches, and no missing or dangling proof references. All referenced JSON proofs parsed successfully.
- A targeted scan found no credential-like assignments in the dossier; this is a pattern check, not proof that every possible secret format is absent.
- Substantive verification remains incomplete: zero sources are `VERIFICATO`; the README reports four sources with measured product-file samples and three with repeated timestamp proxies, but these do not establish end-to-end publication latency or archive/NRT parity.
- No source was promoted. Exact acceptance against the original pasted prompt remains unconfirmable because its attachment payload is absent from the transcript and session resource store.

## 2026-10-10 - bounded Bolzano time-series API samples and license scope

- Recorded two bounded anonymous requests to the CKAN-listed Bolzano time-series API: HTTP 200 responses with 281 records/14,333 bytes and 283 records/14,435 bytes. No observation values or raw responses were retained.
- The second response contained 283 distinct `DATE` timestamps at uniform five-minute spacing across 2026-10-10 00:00-23:30 CEST. This is observed timestamp spacing in one response, not publication latency or a sustained service guarantee; differing counts do not establish repeatable availability.
- CKAN declares CC0 for its listed station, sensor, and time-series API resources. The separately hosted static frontend JSON URLs are not listed CKAN resources, so their license remains undetermined.
- Linked the proof to the Bolzano source row and documented the distinction in the README. Status remains partial: repeated latency, archive parity, and static-feed reuse terms remain unverified.

## 2026-10-10 - correction of unsupported access-blocked statuses

- The generator previously classified every missing proof or non-200 response as `BLOCCATO_DA_ACCESSO`. It now reserves that status for observed HTTP 401/403 responses; missing proof, DNS/TLS failures, and other HTTP statuses remain `VERIFICATO_PARZIALE`. Evidence text distinguishes observed access control from inconclusive transport/HTTP outcomes.
- Four base sources with only TLS failures, unidentified endpoints, or missing endpoint evidence were reclassified as partial. The nine candidates whose status was inferred from non-200 responses are now partial, not blocked.
- AEMET remains partial: its official home offers an API key request flow, but the saved FAQ extract contains no answers and the requirement for the specific station API is unverified; the candidate-path 404 does not prove denial.
- Regenerated inventory and source sheets: 124 sources, 37 fields; `VERIFICATO_PARZIALE` 121, `BLOCCATO_DA_ACCESSO` 0, `NON_DISPONIBILE` 1, `SCARTATO` 2, `VERIFICATO` 0. No source was promoted to `VERIFICATO`; scientific gates remain open.
- Quantitative-gate audit from the CSV: four sources report sampled file sizes (ERA5, CombiPrecip, IMS 4 km and 1 km; the ERA5 sample is a 1-degree subset). Three report repeated time proxies across three timestamps/days (CombiPrecip and IMS); none is an end-to-end latency measurement. The other 121 sources have no three-time measured latency distribution; product-file size remains unmeasured for most sources.

## 2026-10-10 - verify IMS access and reuse terms

- Added one bounded collector request to NSIDC's official OAI metadata record for G02156. HTTP 200; parsed `Access_Constraints`, `Use_Constraints`, and `Data_Set_Citation` from the saved XML proof.
- Official metadata states unrestricted public access and reuse subject to citation, with DOI `10.7265/N52R3PMC`; it does not specify a CC/SPDX license. It describes typical near-real-time processing within 24 hours but explicitly does not guarantee timely delivery from the NSIDC/USNIC archive.
- Linked this proof to the 1 km and 4 km IMS rows and recorded the terms in their generated sheets. Their status remains partial: no Vigo cell value, reliable operational delivery, or historical/operational parity was established.

## 2026-10-10 - verify the Sillian historical precipitation series

- Parsed GeoSphere's official OpenAPI contract and corrected the route distinction: `/station/{mode}/{resource_id}/filter` filters station metadata; historical values use `/station/historical/{resource_id}` with `parameters`, `station_ids`, `start`, `end`, and `output_format`.
- Retrieved one bounded CSV sample for Sillian station 19505, parameter `RSX`, covering 2024-08-31 00:00 through 2024-09-01 23:00 UTC. The 1,601-byte response contained 48 hourly rows, all non-missing, consistent with the product metadata end time.
- The CSV was held temporarily, summarized, and deleted. Only byte count, checksum, timestamps, completeness counts, and value range are retained; no observation values are stored. The 2.22-second request duration is not publication latency.
- Linked the OpenAPI and aggregate sample metrics to the GeoSphere station source. The product remains partial and fails the <=24-hour operational-data gate because its latest verified time is 2024-09-01 23:00 UTC.

## 2026-10-10 - redact persisted TAWES observation values

- Audit found that the existing TAWES measurement script copied a full GeoJSON feature, including numeric readings, into its persistent metrics proof and generated source sheet, despite deleting the temporary response file.
- Changed the measurement summary and proof to retain station coordinates, timestamp, parameter names/units, and completeness counts only; no observation values or raw data arrays remain.
- The existing one-snapshot result still establishes that GeoSphere served an RR observation for Sillian at 2026-10-10 19:10 UTC. Its 10.85-minute valid-time age at HTTP Date is a freshness observation, not a measured publication-latency distribution or cadence.

## 2026-10-10 - raccolta iniziale

- Verificati prima del lavoro: processi CPU/XPU gia' attivi (non toccati), bundle CA presente, disco C: circa 101.5 GB liberi e directory di destinazione assente.
- Creato il collector in `script/raccogli_prove_pubbliche.py`. Controllo `py_compile` superato.
- Primo tentativo: le richieste fatte con `Session.send()` ignoravano le CA d'ambiente e fallivano la verifica TLS. Corretto il client usando le impostazioni ambiente standard di Requests. Una richiesta diagnostica singola al catalogo ERA5 ha poi risposto HTTP 200 con catena CA verificata.
- Hardened collector: URL solo HTTPS; redirect consentiti solo sullo stesso hostname; `raise_for_status`; retry per 429/503 con `Retry-After` limitato a 600 secondi; risposta chiusa anche a errore; body massimo 1 MB; estratto massimo 20 kB; GET seriali; filtro `--ids`; durata HTTP registrata.
- Lotto prioritario: CDS ERA5, ERA5-Land e CERRA, ECMWF Open Data/S3, GPM CMR, MODIS CMR, NOAA GHCN-D, DWD RADOLAN, NOAA IMS.
  - HTTP 200: 8/10. Fallimenti: DWD handshake TLS; URL NOAA IMS 404.
  - Il listing S3 ha restituito un oggetto IFS GRIB2 da 135,697,784 byte e il relativo index da 40,568 byte; nessun GRIB e' stato scaricato.
  - La prima query GPM usava uno short name non corretto e tornava feed vuoto. La query e' stata corretta a `short_name=GPM_3IMERGHH&version=07` e successivamente ha risposto HTTP 200.
- Lotto regionale/API: CDSE STAC, NOAA ISD, DWD RADKLIM, EUMETSAT Data Store API/docs, H SAF, E-OBS, GeoSphere, MeteoSwiss, Meteo-France, CLMS, JAXA GSMaP, AEMET, MeteoGalicia, IPMA.
  - HTTP 200: CDSE STAC, H SAF, E-OBS, GeoSphere root API, GeoSphere open data page, MeteoSwiss docs, Meteo-France portal, JAXA GSMaP landing, MeteoGalicia landing, IPMA API landing.
  - Non raggiunti da questo contesto: NOAA ISD e DWD RADKLIM per TLS, EUMETSAT Data Store API per TLS, CLMS per TLS, AEMET per errore di rete/TLS.
  - La root GeoSphere restituisce JSON e dichiara tipi `grid`, `timeseries`, `station` e modalita `historical/current`.
- Lotto complementare: GPM CMR corretto, NASA MERRA-2 landing, JRA-3Q, DWD COSMO-REA6, DWD ICON, documentazione EUMETSAT Data Store, WIS2, Copernicus DEM, CLMS snow/ice.
  - HTTP 200: GPM CMR, MERRA-2 landing, EUMETSAT user guide, Copernicus DEM.
  - Non raggiunti: JRA-3Q, COSMO-REA6, ICON, WIS2, CLMS per errori TLS/rete.
- Evidenza documentale: CMR MOD10A1 identifica `MODIS/Terra Snow Cover Daily L3 Global 500m SIN Grid V061`, versione 61 e inizio 2000-02-24. Il catalogo CDS descrive ERA5 orario dal 1940, ERA5-Land orario dal 1950 e CERRA europeo dal 1984.
- Limite: le verifiche HTTP certificano pagine/cataloghi/listing, non la decodifica o qualita' del campo geofisico. Nessun account/licenza attivato e nessun prodotto binario scaricato.

## 2026-10-10 - approfondimento Vigo e stazioni

- Rieseguiti i cataloghi GeoSphere storico/corrente: entrambi HTTP 200. Il catalogo corrente elenca TAWES 10-minute e quello storico include Klima 10-minute, hourly, daily e annual, con CSV/GeoJSON. Le serie e i metadati delle singole stazioni non sono stati richiesti; i 0.234-0.516 s registrati sono tempi di catalogo, non latency osservativa.
- Aggiunti al collector FAQ AEMET, pagine ufficiali MeteoGalicia rete/servizi/aggiornamenti e inventario IPMA. Tutti gli endpoint provati in questo batch hanno risposto HTTP 200.
- IPMA: il catalogo GeoJSON integrale, 49,864 byte, contiene 227 stazioni. Distanza haversine dal centro di Vigo (-8.7226, 42.2406): 6 stazioni entro 50 km, 25 entro 100 km; la piu vicina e V.N. Cerveira (30.8 km). Il conteggio e stato ricalcolato dal file prova salvato. Il catalogo non prova variabili, disponibilita o periodo delle serie.
- MeteoGalicia: la documentazione ufficiale annuncia un servizio JSON per lo storico orario della rete dal 28-10-2025 e pubblica una pagina di rete; il route e i parametri non sono stati individuati/provati. Le richieste HTTP raw sulle pagine Angular restituiscono la shell applicativa, non il contenuto rendered. La pagina MeteoSIX descrive previsioni da modelli e richiede una chiave gratuita: non e un archivio di osservazioni.
- AEMET: FAQ OpenData raggiunta; per chiamare l'API e richiesta una API key. Nessuna chiave e nessun endpoint osservativo sono stati usati.
- AEMET: salvata anche la home OpenData ufficiale (HTTP 200). Il path candidato `/productosAEMETopendata` risponde 404; classificato come URL specifico non valido, non come indisponibilita del servizio.
- La matrice CSV e stata ricreata con schema uniforme: 32 righe, 15 colonne, nessuna riga malformata o ID duplicato; intestazione e URL ufficiali verificati semanticamente, tutte le prove referenziate esistono. Il catalogo IPMA e completo nel file prova e tutti i JSON delle prove sono parseabili.
- Ricalcolo con Python: `261*401*4 = 418644` byte per campo; `418644*15*21 = 131872860` byte, pari a 125.76 MiB. Stima float32 teorica, non volume sorgente.
- Nessun dato meteorologico di stazione, radar, GRIB, NetCDF o GeoTIFF scaricato. Restano da testare il route storico MeteoGalicia, serie IPMA/AEMET, product ID H SAF/CLMS/EUMETSAT e latenza/volume end-to-end.

## Decisioni di classificazione

- Un endpoint HTTPS fallito resta `NON_ACCESSIBILE_QUI`, non `assente`.
- Un catalogo HTTP 200 resta `VERIFICATA` solo per il catalogo. I dati grezzi richiedono test separato.
- Valori di risoluzione/periodo provenienti dalla scheda generale e non dal record preciso sono marcati da verificare nelle note CSV.
- I numeri di volume per H sono formule float32 di regridding, non misure dei download originali.

## Prossimi controlli scientifici

- Identificare endpoint dati e licenza storica delle reti MeteoGalicia/AEMET/IPMA e misurare completezza delle stazioni intorno a Vigo.
- Selezionare product ID H SAF, EUMETSAT e CLMS; confrontare periodi, flag qualita', griglia, data latency e formati.
- Acquisire un campione per ciascuna fonte solo dopo aver verificato dimensione prevista e mantenuto i limiti indicati nella richiesta.
- Misurare latenza end-to-end e volume su campioni; i tempi HTTP nelle prove non rappresentano il tempo di disponibilita dei dati meteorologici.

## 2026-10-10 - rettifica scope e inventario esteso

- La ricognizione e' stata riallineata a **Vigo di Cadore** (46.5004 N, 12.4726 E, 951 m). Tutti i conteggi IPMA/distanze del precedente capitolo riferiti a Vigo, Spagna sono storici e non pertinenti; non vanno usati per decidere copertura locale.
- Sostituita la matrice preliminare di 32 righe/15 colonne con un generatore riproducibile e 73 candidati, 25 colonne e una scheda per ID. Stati finali presenti: VERIFICATO_PARZIALE 65, BLOCCATO_DA_ACCESSO 5, NON_DISPONIBILE 1, SCARTATO 2, VERIFICATO 0.
- I 65 parziali sono candidati identificati con almeno una lacuna decisiva; non sono prodotti pronti. Nessun file di prodotto, serie stazionale o asset satellitare e' stato richiesto in questa fase. Byte/file, byte/giorno, GB del periodo e latenza prodotto restano n.d.; non confondere questi valori con tempi/byte dei cataloghi nelle prove pregresse.
- Il conteggio delle stazioni entro 30 km da Vigo di Cadore non e' determinabile dai dati raccolti. Il piano locale riporta 13 stazioni GeoSphere entro 60 km e serie orarie dal 2002, ma non e' stato consultato lo store e il dato non prova quante stazioni siano entro 30 km.
- Ricalcolo teorico eseguito: `261*401*4 = 418644` byte per campo float32; `418644*15*21 = 131872860` byte, pari a 125.76 MiB. Non e' un volume di fonte scaricata.
- Il README distingue le priorita' di lavoro (pesi percentuali normalizzati) dai pesi del modello/blend scientifico. Non usare tali percentuali come coefficienti o prova di accuratezza.
- Vincolo di accesso rispettato: nessun campione binario o store fuori dalla cartella prove e' stato letto/modificato; nessuna installazione o operazione Git in scrittura.
- GeoSphere API ufficiale: salvati metadata `klima-v1-1h` (HTTP 200, 152,839 byte, 60 parametri, 517 stazioni, frequenza 1H, formati GeoJSON/CSV, periodo dichiarato 1880-04-01/2024-09-01 23 UTC), filtro storico completo (517/517 record, 151,923 byte) e pagine endpoint/licenza (HTTP 200; CC BY 4.0 per dati accessibili senza autenticazione).
- Distanze haversine da 46.5004 N, 12.4726 E, raggio 6,371.0088 km: SILLIAN ID 19505 e' l'unico record metadata entro 30 km (27.61 km; quota 1,081.4 m; valid_from 1996-11-01; valid_to 2100-12-31). Quindici record sono entro 60 km. Questi sono metadata stazionali, non prova di valori osservati; il metadata di prodotto termina nel 2024 e non prova il requisito operativo <=24h.
- ERA5: misurati 3 GRIB storici per tp/sf, quattro orari e box 1 grado attorno al punto: 1,264 byte ciascuno; turnaround retrieval 36.229/37.047/37.406 s. I campioni (<=50 MiB ciascuno) sono stati cancellati da `%TEMP%\\fonti_dati_campioni`; restano hash, tempi e dimensioni nel JSON di prova, non i dati binari.
- Stima raw float32 eseguita con 8,989 giorni inclusivi: `261*401*4*15*4*8989 = 225791454960` byte (225.791 GB decimali, 210.285 GiB). E' una proxy H non compressa, non il volume GRIB CDS.

## 2026-10-10 - verifica asset IMS, INCA e inventario finale

- NOAA NSIDC G02156: la scheda ufficiale documenta mappe daily di neve/ghiaccio dell'emisfero nord, ASCII/GeoTIFF/NetCDF e date dal 1997-02-05; avverte che il server archivio non garantisce disponibilita' o consegna tempestiva.
- Listing NOAA 4 km: primo filename `ims2004056_00UTC_4km_v1.2.asc.gz` (2004-02-25) e ultimo osservato `ims2026283_00UTC_4km_v1.3.asc.gz` (2026-10-10). Header campione: data interna 2004-02-24 e 2026-10-09.
- Listing NOAA 1 km: primo filename `ims2014337_00UTC_1km_v1.3.asc.gz` (2014-12-03) e ultimo osservato `ims2026283_00UTC_1km_v1.3.asc.gz` (2026-10-10). Header campione: data interna 2014-12-02 e 2026-10-09.
- Campionati 4 file per risoluzione (inizio archivio + 3 giorni recenti), tutti GET/HEAD HTTP 200 senza autenticazione; campioni compressi per risoluzione: 1,780,659 byte a 4 km e 11,950,413 byte a 1 km. Totale temporaneo 13,731,072 byte; checksum e header registrati in `prove/ims-*/sample-metrics.json`; tutti i file binari rimossi.
- Formato campione IMS: gzip ASCII `I1`, tipo BYTE, classi 0-4, coordinate Polar Stereographic, (1,1) lower left; 6144x6144 a 4 km e 24576x24576 a 1 km. Parametri proiezione assenti, quindi nessun valore cella Vigo dichiarato.
- Size misurate su tre file giornalieri recenti: 446,840/449,152/454,958 byte per 4 km; 3,000,192/3,021,280/3,062,370 byte per 1 km. Stime archive rispettivamente 3.721417 e 13.111012 GB; stime annuali 0.164366 e 1.105201 GB, estrapolate dalla media di tre file, non scansioni complete.
- Su tre data day recenti, `Last-Modified - data interna` risulta 37.171 h per entrambe le risoluzioni. E' solo proxy dell'archivio; i campioni storici mostrano `Last-Modified` nel 2022 e non consentono di ricostruire la latency originale.
- GET misurati: mediana 0.887 s e 0.486 MiB/s a 4 km; 1.263 s e 2.343 MiB/s a 1 km. Trasferimento teorico dei volumi archive stimati: circa 2.03 h e 1.49 h su questa sessione/rete, senza overhead o retry.
- GeoSphere INCA API/OpenAPI: `inca-v1-1h-1km`, tipo historical; 1H, griglia 1 km, EPSG:31287, bbox comprende Vigo, response GeoJSON/NetCDF; `RR` e' somma oraria kg m-2. Metadata dichiara 2011-03-15 00 UTC/2026-10-10 17 UTC. Risorsa e licenza CC BY 4.0 documentate.
- Campione INCA limitato a `RR`, 2026-10-10 16/17 UTC e bbox locale: HTTP 200, GeoJSON 409 byte, checksum `15db58569ca160ea1ba34a19fb806cb63942886e7198ad3753b5bcd16bb9506e`; cella 46.497421 N, 12.472733 E a 0.331 km, due record presenti. I valori grezzi sono stati rimossi dalla prova persistente; il campione binario era temporaneo e cancellato. Tempo GET 0.397 s, ma nessun `Last-Modified`, quindi nessuna latency misurata.

## 2026-10-10 - redact persisted INCA observations

- A proof audit found that the INCA metrics JSON retained the two sampled `RR` values even though the GeoJSON itself was temporary and deleted.
- Changed the measurement script and persisted proof to retain only value and non-missing counts; removed the numeric observations from the README and iteration history. The generated source sheet is updated from these aggregate fields.
- Re-scanned all 10 `*sample-metrics.json` proofs: all parse as JSON and none contains raw-payload keys such as `data`, `values`, `features`, `observations`, or `readings`.
- A follow-up literal scan found one stale INCA value in the README precipitation table; replaced it with the two-record completeness summary. Targeted proof/document/sheet scan now finds none of the sampled INCA or TAWES readings.
- H SAF Product Download Centre e map embedded HTTP 200: H90 `P-AC-SEVIRI_E` precipitazione accumulata MW/IR, 30 min dichiarati; H68 `P-IN-PMW` rate istantaneo PMW, 4 h; H65 `SN-SWE-HH`, SWE emisferica 25 km, 4 h. Schede dettaglio accessibili; PUM/PVR PDF linkati ma non estratti per assenza parser locale. Nessun file, unita', licenza o latency reale verificati.
- CMR NASA: MOD10A1 Terra V061 globale 500 m dal 2000-02-24; MYD10A1 Aqua V061 500 m dal 2002-07-04; VNP10A1 V002 globale 375 m dal 2012-01-19; VJ110A1 V002 globale 375 m dal 2018-01-05. Sono metadati collection, non granuli/file o valori al punto.
- Batch dei 51 candidati aggiuntivi: 46 endpoint HTTP 200, 1 HTTP 404, 4 errori DNS/TLS senza status. Gli esiti non-200 restano `BLOCCATO_DA_ACCESSO`, non `NON_DISPONIBILE`; i 200 danno solo `VERIFICATO_PARZIALE`.
- Matrice rigenerata: 124 fonti, 36 campi, 124 schede; stati `VERIFICATO_PARZIALE` 111, `BLOCCATO_DA_ACCESSO` 10, `NON_DISPONIBILE` 1, `SCARTATO` 2, `VERIFICATO` 0; nessun ID duplicato/cella vuota e nessun `IN_VERIFICA`.
- README riallineato alle 8 sezioni richieste, con sintesi di 15 righe, tabelle precipitazione/neve/stazioni/analisi, set e costi separati per misurati/stimati/dichiarati, rischi e procedura dei bloccati.
- Spazio C: 103.12 GB liberi (96.04 GiB), oltre il minimo di 80 GB. `%TEMP%\fonti_dati_campioni` assente al controllo finale; nessun asset binario conservato. La stima float32 H 225.791 GB supera lo spazio libero attuale e richiede chunking o storage autorizzato.
- Questo aggiornamento supersede le note precedenti che dicevano che nessun prodotto binario fosse stato campionato: i campioni sono stati scaricati temporaneamente e cancellati, non archiviati nel repository.

## 2026-10-10 - audit conformita' e correzioni schema

- Audit campo-per-campo: 124 righe CSV e 124 schede, zero mismatch, zero prove referenziate mancanti; 64 righe non hanno un percorso prova prodotto-specifico collegato.
- Corretto il generatore: solo le nove categorie e i cinque stati ammessi; tipologie radiosondaggi/scambio osservativo mappate a `stazioni`, prodotti multi-source a `griglia_pluviometri`; errore esplicito su tipologie sconosciute.
- Aggiunta la colonna `data_accesso`, estratta dai timestamp `rilevato_utc` delle prove collegate. In seguito alla raccolta dei 64 endpoint aggiuntivi, tutte le 124 righe riportano una data di raccolta della prova; questa non implica accesso al prodotto scientifico.
- Normalizzati i token enum `copre_vigo`, `fonte_latenza` e `tempo_reale_entro_24h` per IMS, INCA e H SAF; rigenerati CSV e schede: 124 fonti, 37 campi, cinque soli stati ammessi.
- Validazione: generatore eseguito con successo; confronto schede/CSV senza mismatch; enum e percorsi esistenti conformi; Ruff mirato `E9,F63,F7,F82` superato. Il controllo Ruff completo segnala numerose righe E501 preesistenti nel generatore.
- Non conformita' scientifiche ancora aperte: 106 fonti `VERIFICATO_PARZIALE` senza byte/file misurati, 109 senza latency numerica; le dieci fonti `BLOCCATO_DA_ACCESSO` non hanno requisito account/formale determinato. README aggiornato per non presentare tali stati come validi o pronti.

## 2026-10-10 - verifica paginata MeteoSwiss CombiPrecip

- Esteso il collector STAC a salvare il JSON completo della risposta entro 1 MB in un sidecar, preservando l'estratto leggibile; listing recuperato: 6 pagine, 16 item. L'item `20261011-ch` e' privo di asset CPC e non e' contato come dato.
- La finestra paginata visibile contiene asset dal 2026-09-26 00:00 al 2026-10-10 19:25 UTC. Il 10/10 era parziale; non si usa l'item vuoto dell'11/10 come fine dati, né si afferma di avere verificato un archivio storico oltre i 14 giorni dichiarati.
- Il prodotto CPC `_00060` e' un accumulo rolling di 60 minuti, con file ogni 5 minuti: 288 asset/giorno; nei giorni completi sono stati osservati 288-291 asset contando anche varianti aggiuntive. Il 10/10 aveva 234 asset al momento del listing.
- Tre HEAD di asset CPC a valid-time 00Z (08-10/10): 654.417, 190.749 e 354.812 byte, HTTP 200. Proxy STAC `created-valid`: 5,65/4,89/4,89 min; `Last-Modified-valid`: 0,09/0,08/0,08 h. Nessuno dei due certifica la latenza end-to-end del servizio.
- Un HDF5 da 354.812 byte e' stato scaricato temporaneamente, firma HDF5 verificata a offset 0, SHA-256 registrato e file cancellato. `h5py`/`netCDF4` non disponibili: dataset, attributi, unità, pixel e valore a Vigo restano n.d.
- Stime aggiornate nel generatore: mediana 354.812 B x 288 file/giorno = 37,297837 GB/anno e 1,430602 GB/14 giorni; entrambe estrapolazioni da tre HEAD, non volumi archivio misurati. Una variabile float32 su H a 4 slot/giorno vale teoricamente 0,023444064 GB/14 giorni, prima del mapping e limitata alla copertura svizzera.
- Misurato un solo GET: 354.812 B in 0,250 s, circa 1,35 MiB/s. Non e' rappresentativo di un trasferimento bulk; la stima di tempo per la finestra e' solo aritmetica, esclusi overhead e variabilità.
- MeteoSwiss non copre Vigo: bbox longitudinale massima 10,49 E contro 12,4726 E. Resta escluso come fonte target nonostante asset accessibili e recenti; nessuna promozione a `VERIFICATO`.
- Rigenerati CSV e schede: 124 fonti, 37 campi, cinque stati ammessi. Generatore eseguito; Ruff `--select F` sui quattro script di raccolta/misura/generazione superato. Campione TEMP assente, spazio libero 102,72 GB.
- Audit scientifico complessivo ancora aperto: non sono stati colmati i gap delle altre fonti, delle serie stazionali locali, delle procedure account/formali e del controllo in due passaggi. Il prompt non e' dichiarato rispettato.

## 2026-10-10 - ARPAV precipitation stations and IMERG granules

- Added targeted collector requests for ARPAV's live page, hourly-history form, climate catalog, station endpoint, legacy map, and the latest CMR granule from IMERG Early and Late. Requests were serial and limited to these IDs.
- ARPAV's legacy catalog returned HTTP 200 with 194 stations carrying the `PREC` sensor for 2026, coordinates in EPSG:4258, precipitation in mm, and a CC BY 4.0 notice. Haversine distance from Vigo di Cadore identifies 20 catalog stations within 30 km; the nearest is Domegge di Cadore, station 59, 822 m, 6.48 km away.
- The official history form states a maximum five-year request, data availability through eight days before submission, and CSV delivery by email. No form or email was submitted. The legacy client links a public annual HTML view; its Domegge PREC page returned HTTP 200, gzip, Content-Length 13,112 bytes and 257,241 decoded HTML bytes. It contained 746 table rows, 6,710 cells, and date tokens 2026-09-01/2026-10-02; values were not semantically decoded. These HTML bytes are not source-file size or publication latency. The sample was stored only in `%TEMP%` and deleted; only structural metrics remain.
- The separately tested `getXmlSensore.php` routes returned HTTP 200 with zero-byte bodies. The public page's HTML view remains the only sampled response containing the observation table; the emailed CSV export was not requested.
- CMR returned one online-listed HDF5 granule per stream: Early valid 13:30-13:59 UTC, updated 18:23:24 (4.39 h after valid end); Late valid 03:30-03:59 UTC, updated 18:23:34 (14.39 h). These are single metadata-update proxies, not measured publication times. CMR `granule_size` values were retained without asserting units; no file request, headers, authentication, pixel, or license were tested.
- The live ARPAV temperature response used to identify station locations was reduced to a summary of 222 records and three temperature sensor types; its raw JSON body was deleted. No observation values remain in that proof.
- The generator now links ARPAV and IMERG evidence to the existing source rows. Regeneration succeeded with 124 sources and 37 fields; all referenced proof paths exist. The audit remains partial: no ARPAV raw file size or <=24 h series, no three-point latency, and no actual IMERG granule access were established.

## 2026-10-10 - South Tyrol live station snapshot

- Checked the official Meteo Trentino and South Tyrol homepages through the bounded collector. Trentino returned HTTP 200; its linked WordPress page JSON describes a homepage map, but no station feed was identified in the examined resources.
- The South Tyrol homepage explicitly references `/shp.js`; the same-host script exposed the production static-data host and four JSON paths for valley, mountain, watercourse, and sensor types. Those exact resources returned HTTP 200 without authentication.
- One live fetch of the three station feeds returned 57 valley, 40 mountain, and 26 watercourse stations (123 total). The sensor dictionary contains 15 types and identifies precipitation code `N` in mm. One station with `N` is within 30 km: Sesto (`91510MS`), 1322 m, 23.00 km from the Vigo di Cadore point. Sixty station records had an `N` valid-time in the snapshot.
- The newest precipitation valid-time was 2026-10-10 19:55 UTC; the second fetch had HTTP `Date` 20:08:12 UTC, an observation age of 793 seconds. This is one comparable `Date - sensorLastValidDate` sample, not publication latency, cadence, or a three-time distribution. The feed snapshot marker was 19:50 UTC.
- Decoded response sizes were 27,973/60,185/106,426 bytes for the three station snapshots and 3,640 bytes for the sensor dictionary. These are live JSON snapshot sizes, not archive-file sizes. No archive or retention listing was queried, and reuse terms/license were not verified.
- Samples were parsed under `%TEMP%\\fonti_dati_campioni` and deleted. Raw station values were removed from the collector proof JSON; the repository retains only HTTP metadata, station counts, nearest-station metadata, timestamps, sizes, and aggregate freshness. The proof records `observation_values_retained=false` and `sample_deleted=true`.
- Added `script/misura_campione_bolzano.py` and connected its safe metrics to the existing source row. The generator succeeded with 124 sources and 37 fields; Bolzano remains `VERIFICATO_PARZIALE`. Full inventory compliance is not claimed: repeated latency, archive parity, license, and end-to-end product dimensions remain open.

## 2026-10-10 - Meteo Trentino daily and snow feeds

- The official map client references `valorigiornalieriaggregati.json`, `campineve.json`, and `mappahome.json`. HEAD checks returned HTTP 200; bounded GET samples also returned HTTP 200 and were parsed from `%TEMP%\\fonti_dati_campioni`.
- The daily aggregate response was 142,031 decoded bytes with 656 records dated 2026-10-04 through 2026-10-09. The official map client uses `Minima`, `Massima`, `PrecTotale`, and `vento_max` for station daily summaries. No reading values were retained; dataset units were not verified from a data dictionary.
- The snow map contained 55 GeoJSON features with `HN`/`HS` property names and coordinates, but no valid-time field. The nearest point was 46.04 km from Vigo; none were within 30 km. Field definitions, units, and observation freshness remain unknown.
- The station-location layer contained 104 GeoJSON points. The latest aggregate day had 109 distinct station IDs, of which 104 matched location codes; none of the matched stations were within 30 km. The nearest was Marmolada (Sas Del Mul), code `T0404`, elevation 2606 m, 45.76 km away.
- One daily snapshot with the latest aggregate day 2026-10-09 does not establish publication latency, a repeated <=24 h service, archive retention, historical/live product parity, or licensing. HTTP `Last-Modified` is not treated as observation publication time. Response sizes are snapshot sizes, not archive-file sizes.
- The three downloaded bodies were deleted after parsing. The retained metrics contain counts, dates, coordinates, HTTP metadata, and explicitly no observation values. Generator remains at 124 sources and 37 fields; the Trentino row remains `VERIFICATO_PARZIALE`, and full prompt compliance is not claimed.

## 2026-10-10 - H SAF H90 access and reuse terms

- The official H SAF precipitation page states that H SAF products are available under CC BY 4.0 and require attribution; it links to EUMETSAT attribution guidance.
- H90's official detail page describes Quick download as covering the last two months. An anonymous request to that endpoint returned HTTP 200 with a 77-byte HTML/JavaScript redirect to `need_login.php`; no scientific asset was requested or downloaded. An authenticated H SAF account is therefore required for asset access.
- Updated the H90 source record and generated fields for account, license, attribution, and access. H90 remains `VERIFICATO_PARZIALE`: its 30-minute availability is catalog-declared, not independently measured; accumulation window, units, grid, archive/NRT parity, and actual asset access remain unverified. H90 is a satellite-derived estimate, not a ground-gauge observation.
- Removed a duplicate, mismatched header from the precipitation table; all four Markdown tables now have consistent column counts.

## 2026-10-10 - IMERG Early granule access

- NASA GPM's official Data Usage Policy states that processed GPM/TRMM data are freely available and asks users to acknowledge and cite the dataset; no CC/SPDX license identifier is stated on that page.
- The public CMR granule link returned HTTP 303 to a CloudFront URL; anonymous HEAD on that redirect returned HTTP 200 and Content-Length 7,173,944 bytes. This measures object metadata, not payload retrieval.
- An anonymous `Range: bytes=0-7` GET returned HTTP 303 to CloudFront and then HTTP 302 to `urs.earthdata.nasa.gov/oauth/authorize`; zero payload bytes were received. The Earthdata redirect was not followed, no credentials were used, and no signed URL or response body was retained.
- Updated the IMERG Early evidence and generated fields to distinguish public metadata/HEAD from authenticated content GET. It remains `VERIFICATO_PARZIALE`: the 4.39-hour CMR metadata-update lag is not publication latency, and archive parity, pixel values, repeated latency, and coverage above 60N remain open.

## 2026-10-10 - Bolzano CKAN license scope and historical API sample

- The official CKAN record `misure-meteo-e-idrografiche` declares `cc-zero` / Creative Commons CCZero and lists the `stations`, `sensors`, and `timeseries` API endpoints. Each listed resource carries license type `A11_CCO10`; the dataset notes identify `geoservices.buergernetz.bz.it` as the current service domain.
- The sampled frontend snapshots use separate `static-meteo.provincia.bz.it/stations-data/website/*.json` URLs. Those exact URLs are not listed among CKAN resources, and no explicit metadata link establishing that the frontend snapshots inherit the CKAN license was found. Their license remains undetermined; CC0 is scoped only to the CKAN-listed resources.
- A bounded unauthenticated one-day request to the CKAN-listed time-series endpoint for Sesto (`91510MS`), sensor `N`, returned HTTP 200, 14,333 bytes, and 281 records. The response was not saved; no observation values were retained. This confirms API access, not repeated latency or archive/frontend parity.
- Added a curated metadata/metrics proof at `prove/bolzano-ckan-license-evidence.json`, linked it from the Bolzano source row, and kept the status `VERIFICATO_PARZIALE`.
- Added a curated metadata/metrics proof at `prove/bolzano-ckan-license-evidence.json`, linked it from the Bolzano source row, and kept the status `VERIFICATO_PARZIALE`.
- Repeated the same bounded one-day API query: one response contained 283 distinct `DATE` timestamps with uniform 5-minute gaps from 00:00 to 23:30 CEST; the other contained 281 records. The count difference and single-day coverage preclude claims of guaranteed cadence or publication latency. Values were not retained.

## 2026-10-11 - DPC WMTS tile access probe

- The official OGC documentation identifies a distinct WMTS endpoint at `/service/wmts?REQUEST=getcapabilities`. A first request incorrectly sent WMTS parameters to the WMS endpoint and returned an 8,674-byte WMS document without WMTS layers; this failed probe is retained in `prove/dpc-radar/wmts-capabilities-summary.json`.
- The documented WMTS endpoint returned HTTP 200 and 248,145 bytes. Its `radar:srt1` layer advertises PNG/JPEG tiles, default style `srt`, and EPSG:4326/EPSG:900913 matrix sets. At EPSG:4326 level 10, the advertised resolution is 0.0006866455078125 degrees/pixel.
- Computed from the declared matrix origin and dimensions, tile row 247 / column 1094 at level 10 contains Vigo; its bounds are 12.3046875..12.48046875 E and 46.40625..46.58203125 N. This is tile geometry, not proof that the cell contains a valid radar observation.
- Three bounded tile retrieval paths failed: advertised REST template returned HTTP 200 XML `No such workspace 'gwc'`; WMS GetMap using the exact aligned tile bounds returned HTTP 400 `Problem communicating with GeoServer`; documented WMTS KVP GetTile for the same tile also returned HTTP 400 with that GeoServer error.
- No raster was obtained, no observation value was read or retained, and the temporary-sample directory was empty after the probes. Proofs: `prove/dpc-radar/wmts-capabilities-official-endpoint.json`, `prove/dpc-radar/wmts-srt1-vigo-tile-metrics.json`, `prove/dpc-radar/wms-srt1-aligned-vigo-metrics.json`, and `prove/dpc-radar/wmts-srt1-kvp-vigo-metrics.json`. DPC remains `VERIFICATO_PARZIALE`; `fonti.csv` was not modified.

## 2026-10-11 - GeoSphere INCA current-mode catalog check

- Robots was checked before querying the official GeoSphere Dataset API. The unfiltered grid catalog returned HTTP 200, 5,246 bytes, and 27 grid entries; its only INCA entry is `inca-v1-1h-1km` in `historical` mode.
- The filtered `type=grid&mode=current` catalog returned HTTP 200 and an empty JSON list (2 bytes). The saved OpenAPI schema allows `historical`, `current`, and `forecast` modes; it documents historical and forecast grid routes, but this current catalog contains no matching INCA current resource.
- This narrows the product-parity finding: the sampled 1 km `RR` grid is historical-only in the observed catalog. It does not establish publication latency or prove that no other operational INCA interface exists outside this API. No observation data were requested. Proofs: `prove/geosphere-inca-grid-catalog-modes.json`, `prove/geosphere-inca-current-catalog.json`, and `prove/geosphere-api-openapi/risposta.json`.
- INCA remains `VERIFICATO_PARZIALE`; its existing `end_time` metadata is not a publication timestamp. `fonti.csv` was not modified.

## 2026-10-11 - NOAA CMORPH archive paths and sample

- NOAA CPC's official page documents CMORPH at 30-minute/~8 km and says the 3-hour/0.25-degree record begins in December 2002; it describes ordinary CMORPH as about 18 hours behind real time and QMORPH as a distinct forward-only method available within about 3 hours. The page links to FTP directories, not a direct HTTP API.
- The official termination notice says the old `global_CMORPH` locations stopped receiving data on 2017-04-13 and identifies replacements under `CMORPH_V0.x/RAW`. Old directory indexes currently expose 2017 data and the termination notice; their observed listing does not verify a complete archive.
- The V0.x root exposes three raw streams. For the matching 3-hour/0.25-degree stream, the year index contains 2023-2026 only; the 2002 and 2017 year paths returned 404. The 2023-01 listing begins with file `...20230101.gz` (HEAD HTTP 200, 2,887,168 bytes). The October 2026 listing ended at 2026-10-09; therefore the documented V0.x start date is not the observed start of files at this endpoint.
- V0.x CTL describes `cmorph`, 1440 x 480 at 0.25 degrees, one level, 3-hour steps, little-endian, unit mm/3hr; its own TDEF begins 2010-01-01, a discrepancy with the version README's December 2002 start. Three recent daily-file HEAD sizes were 1,981,012 / 1,933,093 / 1,948,433 bytes. For the nominal last step at 21Z, `Last-Modified - valid-time` proxies were 22.938 / 22.938 / 22.944 hours; these use filename date and CTL cadence, not an independently confirmed publication timestamp.
- One 2026-10-09 `.bz2` file returned HTTP 200, 1,948,433 bytes, and expanded successfully to 22,118,400 bytes = 8 x 1440 x 480 x 4. Its sample was stored only in `%TEMP%`, then deleted; no precipitation values were inspected or retained. The month listing for the separate 8 km/30-minute stream reached 2026-10-10 16 UTC, while its 2002/12 path returned 404; do not treat it as the 3-hour archive.
- The V1.0 README describes a reprocessed fixed-algorithm product from 1998 onward, with differences from evolving V0.x inputs/algorithm. The public V1.0 root lists only `CTL/` and `REF/`; both 1998 and 2026 data paths prescribed by its CTL returned 404. V1.0 archive/current compatibility is therefore not established.
- CMORPH remains `VERIFICATO_PARZIALE`: one official satellite-only stream is accessible and sampled, but the observed 3-hour archive does not reach the required pre-2019 period; licensing, full archive size, complete date continuity, and exact archive/NRT homogeneity remain open. Proofs include `prove/cmorph-links.json`, `prove/cmorph-location-notice.json`, `prove/cmorph-v0x-month-listings.json`, `prove/cmorph-3hour-year-listings.json`, `prove/cmorph-v0x-raw-3hour-control-file.json`, `prove/cmorph-v0x-3hour-head-metrics.json`, `prove/cmorph-v0x-3hour-sample-metrics.json`, `prove/cmorph-v0x-first-asset-head.json`, `prove/cmorph-v1-root-listing.json`, `prove/cmorph-v1-raw-3hour-control-file.json`, and `prove/cmorph-v1-data-path-listings.json`. `fonti.csv` was not modified.
