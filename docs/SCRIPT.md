# Script: cosa fa ognuno e quando si usa

Stato al 02/12/2026 (al 27/10 le righe non toccate dopo). Ogni script ha la descrizione completa e l'uso nel proprio docstring;
qui l'elenco per scopo. Interpreti: `.venv-local` per tutto, tranne l'addestramento e le
misure di passo (`.venv-xpu`). "Supervisore" = lanciato da `scripts/supervisore.ps1`
([OPERATIVITA.md](OPERATIVITA.md)).

## Esercizio e automazione

| Script | Cosa fa | Chi lo lancia |
|---|---|---|
| `supervisore.ps1` | tiene vive le raccolte e lancia i lavori periodici; `-Quadro` stampa lo stato una volta (`-Quadro -Segui` lo ridisegna ogni 30 s, con barre e verdetto: tutto ok / torna in chat / problema), `-ConCoda` lancia anche la coda, `-UnGiro` un solo giro | l'autore, un solo comando |
| `coda_prove.ps1` + `coda_prove.txt` | corse sulla XPU in ordine, con ripresa e valutazione; `-Elenco scripts\coda_a.txt -Worker 2` per una coda per terminale | a mano (dal 18/10) o supervisore con `-ConCoda` |
| `catena_perdita.ps1` (lancia `ricerca_perdita.py --catena`) + `coda_loss.txt` | catena della prova C (todo A14): aspetta la coda satellite, valuta A e B con ingressi IFS sulla CPU, misura le norme dei termini di perdita, cerca termine e peso sulla validazione (estensioni di T0 di una epoca, controlli a peso 0, dimezzamenti successivi, tetto 24 h) e, se vince un termine, scrive `configs/h_6h_prova_loss40.yaml` e lancia la coda `coda_loss.txt`; `ricerca_perdita.py --a-secco` stampa piano e ore senza lanciare nulla ([OPERATIVITA.md](OPERATIVITA.md), sezione 2bis) | l'autore, un solo comando (entro il 29/10 sera) |
| `raccogli_operativo.py` | archivia in continuo analisi (e step di previsione) IFS | supervisore |
| `converti_archivio_ifs.py` | analisi IFS archiviate -> `era5_slots_ifs_oper.zarr`, allunga l'asse | supervisore, ogni 6 h |
| `scarica_imerg.py` | IMERG Late a 6 ore sul reticolo di WindowGist; allunga lo store fino a oggi | supervisore, ogni 6 h |
| `scarica_meteotrentino.py` | stazioni (ultime 168 h) e rilievi dei campi neve | supervisore, ogni giorno |
| `scarica_stazioni_{arpav,bolzano,dwd,geosphere,meteoswiss}.py` | stazioni attorno al punto | supervisore, ogni settimana |
| `costruisci_stazioni_ingresso.py` | store delle stazioni d'ingresso (GeoSphere, Bolzano, MeteoSvizzera, DWD) sull'asse ERA5 e store recente | a mano, una volta |
| `aggiorna_stazioni_ingresso.py` | ultimi giorni delle stazioni d'ingresso dai servizi in tempo reale | `giornata_p.ps1`, per le config con `include_stazioni` |
| `previsione_operativa.py` | previsione dalle ultime analisi IFS, serie al punto; i campi in quota si leggono dall'archivio di `scarica_campi_quota_ifs.py`; con la config della versione con INCA (`h_6h_5g_innesto.yaml`) aggiunge le uscite a 1 km (`<emissione>_h_6h_5g_innesto_1km.npz` e le colonne `*_1km` della tabella) | `giornata_p.ps1`, o a mano con `--emissione` |
| `giornata_p.ps1` | giornata di P: impronte del congelamento, archivi, campi in quota, nuvole, neve e stazioni d'ingresso, poi le previsioni mancanti del modello congelato e di quello di sicurezza (fino a 14 giorni indietro); log `%TEMP%\dwf_bench\giornata_p.log` | attivita' pianificata `\dwf\giornata_p`, ogni giorno alle 09:30 e alle 13:30 UTC (il secondo giro calcola solo cio' che manca) |
| `congela_p.py` | impronte del congelamento (`configs/congelamento_p.json`): `--scrivi` una volta, senza opzioni le verifica ed esce con 1 se una e' cambiata o sparita | `giornata_p.ps1`, a ogni avvio (09:30 e 13:30 UTC); a mano dopo un intervento |
| `controlla_archivi.py` | buchi recenti negli archivi IFS e IMERG con i comandi di recupero; `--piano` elenca le emissioni da calcolare | `giornata_p.ps1` |
| `scarica_campi_quota_ifs.py` | campi IFS in quota (u/v a 850 e 700 hPa, q a 850) in un archivio parallelo; `--incrementale` dalle analisi piu' recenti | supervisore, ogni 6 h, e `giornata_p.ps1` |
| `scarica_arpav_tempo_reale.py` | archivio delle stazioni ARPAV in tempo reale (il servizio tiene circa 2,5 giorni) | supervisore, ogni 6 h |
| `aggiorna_nuvole_meteosat.py` | nuvole Meteosat (CLM) degli slot d'ingresso di P | `giornata_p.ps1`, per le config con `include_nuvole_satellite` |
| `scarica_neve_satellite.py` | copertura nevosa giornaliera MODIS/VIIRS sul reticolo di WindowGist; `--incrementale` i giorni nuovi | `giornata_p.ps1`, per le config con `include_neve_satellite`; a mano per lo storico |
| `riparti_dopo_riavvio.ps1` | dopo un riavvio: rilancia il supervisore, toglie i blocchi delle corse del formato di prima (il solo PID) se non e' vivo nessun addestramento o rifinitura (i blocchi vivi restano), controlla l'attivita' di P e apre il quadro; `-Prova` elenca soltanto | a mano, dopo ogni riavvio |
| `guardia_coda.ps1`, `avvia_dopo.ps1` | guardia di una coda di prove: la rilancia se e' ferma (per esempio per memoria esaurita) e restano corse da fare; `avvia_dopo.ps1` la avvia quando la corsa precedente e' chiusa | a mano, per le code lunghe |
| `archivio_operativo.py` | scarica e verifica l'archivio IFS senza ingerirlo | a mano |

## Dati ERA5

| Script | Cosa fa |
|---|---|
| `check_cds_access.py` | verifica credenziali, licenze e ultima data ERA5 disponibile |
| `download_era5.py`, `ingest_era5.py`, `refresh_data.py` | scarico e ingestione ERA5 (prima versione a 3 slot) |
| `stage_ingest_g4.py`, `finalize_g4.py`, `assemble_g_raw.py` | store ERA5 a 4 slot (00/06/12/18) |
| `aggiorna_accumulo_6h.py`, `verifica_accumulo_6h.py`, `verifica_pilota_6h.py` | accumuli `tp`/`sf` a 6 ore e loro verifica (store in uso `era5_slots_g_6h.zarr`) |
| `scarica_storico.ps1` | scarico ERA5 storico anno per anno |
| `costruisci_store_quota.py`, `scarica_quota_era5.py` | store ERA5 a 6 ore con vento e umidita' in quota (`era5_slots_g_6h_quota.zarr`, quello del modello congelato) |
| `verifica_copia.py`, `verifica_e_cancella_grib.py` | integrita' delle copie e pulizia dei GRIB gia' ingeriti |
| `analyze_data.py` | analisi esplorativa (-> `docs/DATA_ANALYSIS.md`) |

## Addestramento, rifinitura, valutazione

| Script | Cosa fa |
|---|---|
| `train_model.py` | addestra un fold (`--resume`, `--estendi-da`: prosegue un'altra corsa con le sue statistiche, senza ricalcolarle; `--solo-pesi-medi`: a fine epoca valida solo la media dei pesi, in meta' tempo); rifiuta corse doppie |
| `rifinisci_modello.py` | rifinitura sugli ingressi IFS veri (config con `rifinitura:`) |
| `media_pesi_epoche.py` | media dei pesi delle ultime 5 epoche come modello a parte |
| `verifica_campagna.py`, `preflight_addestramento.py` | controlli prima di lanciare una corsa |
| `valuta_per_quota.py` | valutazione per fascia di quota e Dolomiti, confronto appaiato; `--ingressi-ifs` |
| `valuta_periodo_r.py` | valutazione unica di R (fold 82, ingressi ERA5): WindowGist contro persistenza diurna e climatologia dell'addestramento sulla griglia, BSS della neve, campi neve Meteotrentino; senza `--apri-r` rifiuta R (prove fuori), con `--apri-r` registra l'apertura e non la ripete |
| `verifica_p.py` | verifica di P contro ERA5 sul cerchio delle Dolomiti: i due modelli dai `_dolomiti.npz` della giornata, la corsa IFS delle 00 UTC dagli step archiviati, persistenza e climatologia del fold 94, metriche di `valuta_per_quota.py` per fascia e giorno, BSS della neve; ERA5 dallo store di `configs/verifica_era5_p.yaml` |
| `verifica_p_stazioni.py` | verifica di P alle stazioni d'ingresso del cerchio delle Dolomiti (prodotto al punto contro lo store recente, per le ARPAV contro la t2m all'istante dai loro archivi orari, decisione del 06/12: t2m MAE, bias e percentili, Brier della pioggia a 6 h oltre 0,1 mm, con 0,1 mm esatti fuori dall'evento, MAE delle 24 h) e ai campi neve Meteotrentino (SWE attesa 06-06 UTC: POD, FAR, SEDI, MAE), contro IFS, persistenza, climatologia della stazione ed ERA5 |
| `valuta_innesto.py` | valutazione della versione con INCA: le uscite a 1 km contro INCA sui pixel del riquadro e contro le stazioni (temperatura, per rete e entro 10 km da PDI), confrontate col prodotto al punto di un riferimento (`--riferimento`, di solito la finale); `--ingressi-ifs` come in esercizio; `--rivale-1km` mette a confronto due teste a 1 km e giudica la regola (2) di D45 e D46 alle stazioni ARPAV |
| `scarica_confronto_ecmwf.py` | scarica e misura le corse di ECMWF del confronto, IFS HRES (base) e AIFS Single (bersaglio): circa 90 MB di rete e 0,3 MB su disco a corsa, si riprende rilanciando; di default le 80 corse delle 00 UTC nel test del fold 94 |
| `confronta_ecmwf.py` | rapporto a 1-5 giorni contro quelle corse, alle stazioni, contro ERA5 e contro l'analisi IFS, con intervalli appaiati; con `--config` fa prevedere anche la nostra rete dagli stessi T0, senza confronta solo AIFS con IFS ([agent/research/2026-12-24_confronto_ecmwf.md](../agent/research/2026-12-24_confronto_ecmwf.md)) |
| `calibra_soglie_neve.py` | soglie di decisione della neve a 24 h tarate sulla validazione (S0) |
| `frequenze_soglie_neve.py` | frequenza climatologica su terra degli eventi delle teste per soglia della neve a 24 h |
| `costruisci_differenze_ifs.py` | differenze IFS - ERA5 di t2m, u10, v10 per l'aumento dei dati della prova B |
| `confronta_corse.py`, `elenca_corse.py` | confronto fra corse, elenco delle corse salvate |
| `evaluate_model.py`, `predict_forecast.py`, `report_forecast.py` | valutazione, previsione e report della prima versione |
| `previsione_punto.py` | previsione di un checkpoint al punto, con quota reale |
| `misura_passo.py`, `misura_dataloader.py`, `misura_norme_perdita.py`, `benchmark_model.py` | misure di costo e di gradienti |
| `misura_passo_igpu.py` | passo di A27 (con INCA, griglia globale e stazioni) su CPU o iGPU senza FP64 con `--ripiego` (`dwf.ripiego_xpu`); `--confronta` controlla uscite, gradienti e aggiornamento contro la CPU ([agent/research/2026-12-09_igpu_iris_xe.md](../agent/research/2026-12-09_igpu_iris_xe.md)) |
| `esegui_esperimenti.ps1`, `lancia_addestramento.ps1` | lanciatori delle campagne di agosto (superati dalla coda) |

### Addestramento sulla iGPU (`scripts/igpu/`)

Nati per A27, portati qui da `ztemp/` il 21/12/2026. Log, PID, istantanee di validazione e cache dei
kernel restano in `ztemp/`: si possono perdere senza perdere la corsa, che riprende da `models/`.

| Script | Cosa fa | Quando |
|---|---|---|
| `addestramento.ps1` | addestra e, dopo una caduta, riprende dallo snapshot (fino a 1000 tentativi); `-Config`, `-Cartella`, `-Nome`, `-Fold`, `-Device` | a mano o dalla sorveglianza |
| `sorveglianza.ps1` | termina un addestramento fermo da 20 minuti, riavvia il lanciatore chiuso, evita la sospensione del PC; si spegne creando `ztemp/log/a27_FERMA` | a mano, accanto al lanciatore |
| `progresso.ps1` | cruscotto: stato, ora di fine, errori ed epoche (anche della corsa proseguita con un'altra perdita), ritmo, memoria e protezioni; sola lettura, `-UnaVolta` per il riepilogo in testo | a mano |
| `campiona_sistema.ps1` | memoria del sistema, della iGPU e del processo ogni 5 s in CSV | dal lanciatore |
| `addestra_xpu_con_tetto.py` | `train_model.py` invariato, con il tetto all'allocatore e le leve qui sotto | dal lanciatore |
| `opzioni_xpu.py` | le leve e i valori collaudati: serializzazione dei comandi, snapshot ogni 64 passi, lettura anticipata | importato |
| `anticipo_xpu.py` | legge il lotto successivo mentre la iGPU calcola (13,6 -> 11,6 s a passo) | importato |
| `riprese_fini_xpu.py` | riprende la validazione dal lotto interrotto, con lo stesso risultato | importato |
| `diagnosi_xpu.py` | `UR_L0_SERIALIZE` e registratore delle operazioni per capire le cadute del driver | importato |

Prove su CPU in `tests/test_igpu.py`.

## Ingressi IFS e osservazioni

| Script | Cosa fa |
|---|---|
| `stima_correzione_ifs.py` | scarto medio IFS - ERA5 per variabile, ora UTC e cella (`correzione_ifs_era5.npz`) |
| `sonda_mirror_ifs.py` | copertura storica delle analisi IFS Open Data sulla copia Planetary Computer e sul mirror AWS (giorni presenti, buchi, indici di date campione), senza scaricare GRIB; `python -m scripts.sonda_mirror_ifs` |
| `confronta_ingressi_ifs_era5.py`, `valuta_ingressi_ifs.py` | quanto costa prevedere da IFS invece che da ERA5 |
| `confronta_neve_meteotrentino.py` | neve fresca 24 h: ERA5 contro i campi neve Meteotrentino |
| `controlla_stazioni.py`, `verifica_stazioni.py` | qualita' delle serie di stazione; checkpoint contro stazioni |
| `verifica_neve_dopo.ps1` | aspetta la fine di una corsa e la macchina libera, poi lancia `verifica_neve_campi.py` (A10) con ingressi IFS ed ERA5 |
| `scarica_copertura_neve.py` | copertura nevosa CLMS SCE 500 m sul reticolo di WindowGist |
| `converti_campi_quota_ifs.py` | store IFS con i campi in quota (`era5_slots_ifs_oper_quota.zarr`) per valutare con ingressi IFS e stimare la correzione; P non lo usa |
| `stima_correzione_neve.py` | correzione ERA5 -> neve osservata sui campi neve, per fascia di quota (A10, scartata) |
| `confronta_neve_viirs.py` | VIIRS di SNPP contro NOAA-20 negli stessi giorni |
| `scarica_inca.py` | analisi INCA a 1 km di GeoSphere Austria attorno a PDI dai file mensili, sull'asse degli slot ERA5 (`inca_pdi_6h.zarr` per la v1, `--versione 2` per `inca_v2_pdi_6h.zarr`); `--orografia` aggiunge la quota; lo lancia l'attivita' `\dwf\inca_storico` ogni giorno alle 06:30 UTC |
| `stima_raccordo_inca.py` | raccordo fra INCA v2 e v1 per variabile sulla sovrapposizione (scarto, fattore), con validazione a settimane alterne (`datasets/raccordo_inca_v2_v1.npz`) |

## Correzione locale sopra IFS (D40, fuori da P)

| Script | Cosa fa |
|---|---|
| `scarica_storico_ifs.py` | storico delle corse IFS delle 00 UTC dal 29/02/2024 sul riquadro delle Dolomiti (`datasets/ifs_corse_dolomiti`, ~37 KB a corsa): dall'archivio locale degli step se c'e', altrimenti dalla copia di ECMWF Open Data del Planetary Computer (il mirror AWS risponde 503 alle GET), con le sole richieste HTTP Range dei sei campi; riprende da dove si era fermato |
| `correzione_locale.py` | correzione statistica di IFS alle 382 stazioni del cerchio e ai campi neve Meteotrentino (t2m per stazione e scadenza, occorrenza di pioggia a 6 h, pioggia a 24 h, SWE 06-06), a origine mobile mensile; sceglie fra variante base e ricca sui mesi di sviluppo (gennaio-agosto 2025), poi la prova pre-registrata contro IFS, persistenza e climatologia (regola in `agent/DECISIONS.md`, D40) |

## Presentazione (`scripts/presentazione/`)

Diapositive in inglese, GIF con dati reali e note del relatore: elenco delle figure con il
proprio script, regole del contenuto e comandi per ricostruire tutto in
[presentazione/README.md](presentazione/README.md). In breve: un script per figura
(`gif_titolo.py`, `gif_problema.py`, `diagramma_idea.py`, `gif_dati.py`, `gif_verifica.py`,
`traccia_rete.py` + `gif_architettura.py`, `grafico_addestramento.py` + `gif_addestramento.py`,
`grafici_risultati.py`, `retroprevisioni.py` + `confronto_ifs.py`, `gif_innesto.py`,
`grafico_traiettorie.py`), stile comune
in `grafica.py`, testi in `contenuti.py` e `note_relatore.py`, poi `costruisci_presentazione.py`
(ODP intermedio) ed `esporta.ps1` (PowerPoint, anteprime e PDF delle note);
`punto_della_situazione.py` scrive con le stesse figure il punto della situazione in italiano.

## Satellite (nuvole e neve, ingressi del modello congelato)

`download_meteosat_cloud_masks.py`, `download_meteosat_cloud_masks_direct.py`,
`download_meteosat_pilot.py`, `costruisci_maschere_griglia.py`, `verifica_maschere.py`,
`verifica_geolocalizzazione_clm.py`, `misura_passo_fusione_satellite.py`: maschere nuvole
SEVIRI riproiettate sulla griglia ERA5 (prima versione, fase B). `scarica_nuvole_2004.py`,
`costruisci_nuvole_2004.py`, `verifica_nuvole_2004.py`: store storico delle nuvole con gli slot
2004-2008 (`msg_clm_griglia_2004.zarr`, quello del modello congelato). In P nuvole e neve si
aggiornano con `aggiorna_nuvole_meteosat.py` e `scarica_neve_satellite.py` (sezione Esercizio).

## Studi di agosto (generano i report in `docs/`)

`compare_variants.py` (-> VARIANTS.md), `screen_input_days.py` (-> INPUT_DAYS.md),
`screen_occurrence_anchor.py` (-> OCCURRENCE_ANCHOR.md), `screen_features.py`
(-> FEATURES.md), `build_notebooks.py` (notebook), `dashboard_app.py` (Streamlit),
`generate_era5_heatmap.py` (immagine del README).
