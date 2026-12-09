# Stato della repository â€” 19 agosto 2026

## Scopo
Le attivita pianificate sono raccolte in `agent/todo.md`.


Fotografia operativa alla data del titolo. Distingue fatti verificati, attivita pianificate e decisioni condizionate dai risultati. Dettagli metrici: `docs/ESPERIMENTI.md`; storia tecnica: `docs/PROGRESS.md`.

## Stato sintetico

| Area | Stato | Evidenza |
|---|---|---|
| Riferimento | completato | `models/notte_357/fold_00/` e `configs/esteso.yaml` |
| A: regolarizzazione | interrotto | checkpoint epoca 2 in `models/_interrotti/` |
| B: piu dati | in esecuzione | `exp_piu_dati.yaml`, fold 13 |
| C: peso neve | pianificato | nessuna run osservata |
| D: drop path + LayerScale | pianificato | nessuna run osservata |
| E: dinamica minima | configurato | `exp_dinamica.yaml`, nessun artefatto |
| F: stato completo | configurato | `exp_stato_completo.yaml`, nessun artefatto |
| Download storico | in esecuzione | download ERA5 2020 |
| Misura lunga della loss | da ripetere | nessun JSON persistente recuperato |

La correzione locale non committata di F rimuove il secondo `gaussian_per_target`: prima YAML applicava i pesi ereditati da E; ora resta una sola mappa uniforme a 1,0 per le undici teste gaussiane. `tests/test_pesi_per_bersaglio.py` passa.

## Riferimento e limiti

`notte_357` raggiunge 1,892 Â°C di RMSE t2m a +24 h contro 2,404 Â°C della persistenza. Il fold 0 contiene 961 finestre, circa 320 giorni indipendenti, contro 1,99 milioni di parametri: il limite dominante e la quantita di dati. Una variante vince sotto 1,833 Â°C; 0,059 Â°C e il rumore fra semi. Su fold diversi confrontare il guadagno relativo sulla persistenza del medesimo test split, non gli RMSE assoluti.

## Bracci sperimentali

### Riferimento â€” esteso.yaml

- Completato; non rilanciarlo come concorrente.
- Artefatti: `models/notte_357/fold_00/`.

### A â€” regolarizzazione a dati fissi

- Configurazione: `configs/exp_regolarizzazione.yaml`, fold 0.
- Cambia weight decay, scheduler cosine, EMA e rumore in ingresso; i dati restano fissi.
- Interrotto all epoca 2 per liberare la macchina. Il checkpoint e archiviato ma non e valutabile.
- Non riprenderlo ora: tornarci solo se B/F lasciano una domanda isolabile sul sovradattamento.

### B â€” piu dati, ricetta fissa

- Configurazione: `configs/exp_piu_dati.yaml`, fold 13.
- Usa 4.471 finestre invece di 961, a parita di `samples_per_epoch`; misura meno ripetizione degli stessi giorni.
- In esecuzione. Al termine valutare con `evaluate_model.py`: persistenza del fold 13, lead time, componenti di validazione, calibrazione e costo.

### C â€” peso della neve

- Configurazione: `configs/exp_neve.yaml`, fold 0.
- Cambia `snow_fraction` da 0,5 a 2,0; il valore deriva da norme dei gradienti su lotti reali.
- Pianificato. Deve migliorare la neve senza portare t2m +24 h oltre 1,951 Â°C.

### D â€” profondita stocastica e LayerScale

- Variante costruibile sui campi gia presenti in `ModelConfig`.
- Non osservata come run. Il beneficio noto e modesto: drop path risparmia circa 2,7% per passo; LayerScale richiede partire da zero.
- Bassa priorita: non risolve il limite di dati o di stato previsto.

### E â€” dinamica minima

- Configurazione: `configs/exp_dinamica.yaml`.
- Aggiunge u10, v10 e msl ai bersagli, gia presenti negli ingressi e nello store.
- Serve a rendere possibile un futuro controllo advettivo basato sulle sole uscite.
- Configurato ma non avviato. I pesi delle nuove teste sono ridotti e derivati da norme dei gradienti.
- E una ablation utile per isolare i campi dinamici di superficie; F estende lo stesso principio.

### F â€” stato atmosferico completo

- Configurazione: `configs/exp_stato_completo.yaml`.
- Predice t2m, tp, sf, u10, v10, msl, d2m, tcc, sd, z500, t500, t850 e q700.
- Obiettivo: prevedere lo stato che il modello consuma, non solo pochi campi di superficie.
- Configurato ma non avviato; output atteso in `models/exp_stato_completo/`.
- `gradient`, `tendency`, `water_budget` ed `elevation_bias` restano intenzionalmente a 0,0.

## Perche la custom loss non e ancora fissata

Il valore numerico di un termine non misura la sua influenza sull ottimizzatore. La grandezza utile e il rapporto tra norme dei gradienti:

$$ r_i(t) = ||âˆ‡_Î¸ L_i(t)||_2 / ||âˆ‡_Î¸ L_guida(t)||_2. $$

La scala cambia durante il training e un solo batch e risultato troppo rumoroso. `scripts/misura_norme_perdita.py` misura una traiettoria breve e media sei lotti. La misura lunga prevista, 150 passi con rilevazioni ogni 20 passi, non e recuperabile dagli artefatti presenti e va ripetuta sul layout F, non su un modello con altri bersagli.


## Fonti operative

- `docs/ESPERIMENTI.md`: criteri e interpretazione Aâ€“E.
- `docs/PROGRESS.md`: dati in quota e verifiche della loss.
- `scripts/misura_norme_perdita.py`: protocollo della misura esplorativa.
- `configs/exp_stato_completo.yaml`: configurazione F.
- `delete_me_droid_last_session.txt`: transcript precedente; termina durante la correzione di F e non prova il completamento delle attivita.

### Feed realtime e recovery

- ERA5/ERA5T dal Climate Data Store resta la fonte di rianalisi: ERA5T copre i giorni preliminari pubblicati dal CDS e viene poi sostituita dal prodotto finale.
- Alla verifica del 21 agosto 2026 il catalogo CDS dichiarava disponibilita fino al 15 agosto; `configs/realtime_full.yaml` recupera i 15 campi operativi fino a quella frontiera in uno store separato.
- Per i giorni successivi alla frontiera ERA5T usare ECMWF Open Data (`https://data.ecmwf.int/forecasts/`), che espone run operative fino al giorno corrente. E un forecast IFS, non una label ERA5: mantenerne fonte, run time, step e valid time separati e non fonderlo nel corpus di training senza provenienza esplicita.


## Aggiornamento operativo successivo â€” 19 agosto 2026

### Misura esplorativa F completata

La misura `scripts/misura_norme_perdita.py` su `exp_stato_completo.yaml`, fold 0, e completata: 150 passi, otto punti di misura e sei lotti mediati per punto. Gli artefatti locali sono `logs/norme_perdita_f_fold00.json` e `logs/misura_norme_perdita_f_fold00.log`.

Risultato: `tp_water_budget` e il solo termine dinamico con una quota non trascurabile del gradiente guida, circa 1,85% al primo punto e 6,89% al massimo. `t2m_gradient` e `t2m_tendency` restano circa due o tre ordini di grandezza piu piccoli; `t2m_elevation_bias` resta sotto circa 0,53%.

Interpretazione corretta: il termine denominato `water_budget` non implementa un bilancio idrologico completo. Confronta il totale spaziale di precipitazione previsto con quello osservato e puo evitare totali di pioggia errati, ma non protegge la localizzazione. Per scelta operativa corrente resta spento nella baseline F; potra essere valutato in una ablation separata solo dopo i risultati della baseline.

### F baseline attiva

E stato avviato `configs/exp_stato_completo.yaml` sul fold 13, con tutti i termini fisici a 0,0 incluso `water_budget`. Il log aggiornato in tempo reale e `logs/F_baseline_fold13.log`; gli artefatti sono attesi in `models/exp_stato_completo/fold_13/`.

Il fold 13 usa train dal 1 gennaio 2022 al 8 febbraio 2026, validation dal 19 febbraio al 19 aprile 2026 e test dal 30 aprile al 28 luglio 2026. Usa 4.471 finestre train e permette il confronto piu pulito con B, che usa lo stesso fold.

### B e download storico

B (`exp_piu_dati.yaml`, fold 13) era ancora attivo al momento dell ultimo controllo. Il download storico non e finito: il downloader sta lavorando sul 2019 e prosegue verso il 2002. Il download storico usa ancora `slot_hours: [6, 12, 18]`.


### Vincoli fisici: lavoro rimasto

Il controllo online ha confermato che `d2m <= t2m` e una relazione fisica utile, mentre `q700 >= 0`, `sd >= 0` e `0 <= tcc <= 1` sono soprattutto vincoli di supporto. Questi ultimi, se risultassero violati da F addestrato, sono candidati migliori per una parametrizzazione delle teste di output che per una loss punitiva. Nessun secondo test da 150 passi per questi vincoli e stato avviato.

Non usare ancora advezione, geostrofia, saturazione a 700 hPa o bilanci energetici: con le uscite attuali mancano campi necessari, quali venti in quota e temperatura a 700 hPa.
