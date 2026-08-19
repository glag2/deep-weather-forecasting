# Stato della repository — 19 agosto 2026

## Scopo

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

`notte_357` raggiunge 1,892 °C di RMSE t2m a +24 h contro 2,404 °C della persistenza. Il fold 0 contiene 961 finestre, circa 320 giorni indipendenti, contro 1,99 milioni di parametri: il limite dominante e la quantita di dati. Una variante vince sotto 1,833 °C; 0,059 °C e il rumore fra semi. Su fold diversi confrontare il guadagno relativo sulla persistenza del medesimo test split, non gli RMSE assoluti.

## Bracci sperimentali

### Riferimento — esteso.yaml

- Completato; non rilanciarlo come concorrente.
- Artefatti: `models/notte_357/fold_00/`.

### A — regolarizzazione a dati fissi

- Configurazione: `configs/exp_regolarizzazione.yaml`, fold 0.
- Cambia weight decay, scheduler cosine, EMA e rumore in ingresso; i dati restano fissi.
- Interrotto all epoca 2 per liberare la macchina. Il checkpoint e archiviato ma non e valutabile.
- Non riprenderlo ora: tornarci solo se B/F lasciano una domanda isolabile sul sovradattamento.

### B — piu dati, ricetta fissa

- Configurazione: `configs/exp_piu_dati.yaml`, fold 13.
- Usa 4.471 finestre invece di 961, a parita di `samples_per_epoch`; misura meno ripetizione degli stessi giorni.
- In esecuzione. Al termine valutare con `evaluate_model.py`: persistenza del fold 13, lead time, componenti di validazione, calibrazione e costo.

### C — peso della neve

- Configurazione: `configs/exp_neve.yaml`, fold 0.
- Cambia `snow_fraction` da 0,5 a 2,0; il valore deriva da norme dei gradienti su lotti reali.
- Pianificato. Deve migliorare la neve senza portare t2m +24 h oltre 1,951 °C.

### D — profondita stocastica e LayerScale

- Variante costruibile sui campi gia presenti in `ModelConfig`.
- Non osservata come run. Il beneficio noto e modesto: drop path risparmia circa 2,7% per passo; LayerScale richiede partire da zero.
- Bassa priorita: non risolve il limite di dati o di stato previsto.

### E — dinamica minima

- Configurazione: `configs/exp_dinamica.yaml`.
- Aggiunge u10, v10 e msl ai bersagli, gia presenti negli ingressi e nello store.
- Serve a rendere possibile un futuro controllo advettivo basato sulle sole uscite.
- Configurato ma non avviato. I pesi delle nuove teste sono ridotti e derivati da norme dei gradienti.
- E una ablation utile per isolare i campi dinamici di superficie; F estende lo stesso principio.

### F — stato atmosferico completo

- Configurazione: `configs/exp_stato_completo.yaml`.
- Predice t2m, tp, sf, u10, v10, msl, d2m, tcc, sd, z500, t500, t850 e q700.
- Obiettivo: prevedere lo stato che il modello consuma, non solo pochi campi di superficie.
- Configurato ma non avviato; output atteso in `models/exp_stato_completo/`.
- `gradient`, `tendency`, `water_budget` ed `elevation_bias` restano intenzionalmente a 0,0.

## Perche la custom loss non e ancora fissata

Il valore numerico di un termine non misura la sua influenza sull ottimizzatore. La grandezza utile e il rapporto tra norme dei gradienti:

$$ r_i(t) = ||∇_θ L_i(t)||_2 / ||∇_θ L_guida(t)||_2. $$

La scala cambia durante il training e un solo batch e risultato troppo rumoroso. `scripts/misura_norme_perdita.py` misura una traiettoria breve e media sei lotti. La misura lunga prevista, 150 passi con rilevazioni ogni 20 passi, non e recuperabile dagli artefatti presenti e va ripetuta sul layout F, non su un modello con altri bersagli.

## Piano operativo consigliato

### 0. Rendere riproducibile lo stato

1. Creare un commit atomico della sola correzione F.
2. Escludere `logs/`, `report_modello.pdf`, `delete_me_droid_last_session.txt` e file temporanei.
3. Salvare ogni misura delle norme con data, configurazione, fold e commit di provenienza.

### 1. Chiudere e valutare B

1. Lasciare completare B senza altri backward pass pesanti concorrenti.
2. Valutare B sul fold 13 contro la persistenza del suo test split.
3. Registrare metriche per lead time, componenti di validazione, calibrazione e costo.
4. Decidere se il dato aggiuntivo e il fattore dominante prima di spendere molte ore su regolarizzazione o architettura.

### 2. Gate tecnico F

1. Eseguire uno smoke test di pochi batch con `exp_stato_completo.yaml`.
2. Verificare 13 target, output, backward su tutti i parametri, assenza di NaN/inf, memoria e tempo per passo.
3. Se fallisce, correggere solo il difetto osservato e ripetere il gate.

### 3. Run esplorativa della loss sul layout F

1. A macchina libera da B, eseguire `misura_norme_perdita.py` con F, fold fisso, 150 passi, misura ogni 20 e sei lotti per misura.
2. Salvare, ad esempio, `logs/norme_perdita_f_fold00.json`.
3. Per gradient, tendency, water_budget ed elevation_bias calcolare mediana, minimo, massimo, dispersione e andamento temporale di r_i(t).
4. Tenere a 0 termini senza gradiente stabile, definizione fisica verificabile o test di segno/unita.

### 4. F baseline senza loss fisica nuova

1. Lanciare F con i quattro candidati ancora a 0,0.
2. Valutare target, lead time, calibrazione, vento, pressione, umidita e campi in quota; confrontare con B ed eventualmente E.
3. Accettare un possibile peggioramento di t2m: F distribuisce la massa di ottimizzazione su molti campi.

### 5. Un termine fisico per volta

1. Scegliere un solo termine con scala stabile e uscite adeguate.
2. Derivare il peso dalla misura, non dall intuizione.
3. Confrontare F base e F piu un termine con stessi seed, fold e budget.
4. Passare al termine seguente solo dopo una ablation interpretabile.

Ordine prudente: tendency, poi controllo advettivo se vento e gradienti sono affidabili, poi water_budget dopo audit di unita e finestre di accumulo. Elevation_bias e locale e va considerato solo se il bias residuo e misurabile e isolabile.

## Attivita non prioritarie

- Riavviare A senza una domanda nuova e isolabile.
- Lanciare C, D, E e F insieme: renderebbe impossibile attribuire gli effetti.
- Accendere tutti i vincoli fisici nella prima run F.
- Considerare il download come dato utilizzabile prima di ingestione e ricostruzione dei fold.

## Fonti operative

- `docs/ESPERIMENTI.md`: criteri e interpretazione A–E.
- `docs/PROGRESS.md`: dati in quota e verifiche della loss.
- `scripts/misura_norme_perdita.py`: protocollo della misura esplorativa.
- `configs/exp_stato_completo.yaml`: configurazione F.
- `delete_me_droid_last_session.txt`: transcript precedente; termina durante la correzione di F e non prova il completamento delle attivita.

## Sequenza obbligatoria prima della custom loss

La run F lunga non basta da sola per costruire una custom loss affidabile. Servono quattro evidenze, nell ordine seguente:

1. **Smoke test F.** Eseguire pochi batch con `configs/exp_stato_completo.yaml` e verificare 13 target, forward, backward, memoria, tempo per passo e assenza di NaN/inf.
2. **Run esplorativa sul layout F.** Prima della run lunga, eseguire `scripts/misura_norme_perdita.py` su F per circa 150 passi, con misure ogni 20 passi e medie su sei lotti. Questo raccoglie le scale e la stabilita dei gradienti dei termini candidati.
3. **F baseline valutata.** Allenare F completo mantenendo `gradient`, `tendency`, `water_budget` ed `elevation_bias` a 0,0. Valutare la qualita reale di vento, pressione, umidita e campi in quota, oltre alla temperatura.
4. **Custom loss controllata.** Solo con le misure esplorative e la baseline F si sceglie un primo termine, il suo peso e un confronto a parita di seed, fold e budget: `F base` contro `F + un termine`.

La custom loss viene quindi conservata soltanto se migliora metriche e coerenza senza regressioni non accettabili; non e un componente da aggiungere per principio.

## Decisione temporale: cadenza uniforme a 6 ore

Dopo F baseline, la prossima ablation temporale deve valutare sette giorni con quattro stati al giorno, inclusa mezzanotte: `00:00`, `06:00`, `12:00`, `18:00`. L obiettivo e rimuovere il salto notturno di 12 ore della cadenza attuale `06/12/18` e usare intervalli tutti di 6 ore.

Questa scelta non va implementata come sola modifica YAML. Il progetto usa oggi accumuli su finestre di 8 ore e la validazione rifiuta uno slot a mezzanotte, perche una finestra centrata su 00:00 uscirebbe dal giorno. La variante a 6 ore richiede quindi:

1. definizione esplicita di accumuli coerenti con gli intervalli di 6 ore;
2. download o ricostruzione dei dati agli istanti 00/06/12/18;
3. nuova ingestione Zarr e ricostruzione del catalogo/fold;
4. nuova configurazione sperimentale, incompatibile con i checkpoint correnti;
5. confronto controllato fra 21 stati attuali e 28 stati regolari su sette giorni.

La scelta di non passare subito a 24 stati al giorno resta intenzionale: prima si misura se la cadenza uniforme di 6 ore aggiunge segnale utile senza moltiplicare drasticamente memoria, I/O e ridondanza temporale.
