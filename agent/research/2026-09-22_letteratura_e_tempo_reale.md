# Letteratura e dati in tempo reale (settembre 2026)

Note per chi riprende il lavoro. Fonti lette direttamente su arXiv il 22/09/2026, salvo
dove indicato.

## Attenzione locale contro globale: cosa dice la letteratura

Confermato dalle fonti:

- **Swin** (arXiv:2103.14030): finestre locali non sovrapposte con connessione fra
  finestre, costo lineare. E' il meccanismo di H.
- **MaxViT** (arXiv:2204.01697): locale a blocchi piu' globale dilatata, costo lineare.
  E' la tesi di H, gia' pubblicata nel 2022.
- **SFNO** (arXiv:2306.03838): lungo raggio via convoluzioni globali spettrali, non via
  attenzione densa.
- **FuXi**: SwinV2 a 0,25 gradi, meglio di GraphCast sulle lunghe scadenze.

**Non verificato**: che Pangu-Weather e Aurora usino finestre stile Swin. Gli abstract
non lo dicono. Non citarlo senza aver letto il corpo dei paper.

## Stormer (arXiv:2312.03876, NeurIPS 2024)

Contresempio al consenso: parte da un **ViT standard**, attenzione globale densa come G,
e batte Pangu e GraphCast oltre i 7 giorni con 190 volte meno dati. Il campo, dicono, usa
architetture su misura "con studi di ablazione minimi".

Cosa conta secondo le loro ablazioni, e dove stiamo noi:

| leva | noi |
|---|---|
| predire la variazione invece dello stato | **gia' fatto**, e meglio: scarto dalla persistenza diurna (`anchor_diurnal`, `heads.py`) |
| perdita pesata | parziale: pesi per variabile in `loss_weights`, non per pressione (abbiamo 4 livelli) |
| intervalli casuali 6/12/24 h mediati in inferenza | **non applicabile**: loro fanno rollout iterativo, noi 9 scadenze in un colpo |
| incorporamento per variabile con cross-attention | **assente**, idea da valutare |
| patch piu' piccola | migliora sempre, indipendente dalla taglia: motivo dell'allineamento di G2 a patch 4 |

Regime: Stormer usa attenzione globale piena su ~8.200 token. G2 ne ha 6.666, G 1.683.
Su un dominio regionale come il nostro **l'argomento "il globale non scala" non vale**.

Stormer **non e' lo stato dell'arte**: su WeatherBench 2 dopo di lui compaiono Excarta
HEAL-ViT, ArchesWeather, Baguan, WeatherMesh 4, Aurora, FGN, Tianji. Utile per il metodo,
e come riferimento a basso calcolo. "Basso" significa comunque 128 A100 per meno di un
giorno.

## Valore del nostro lavoro, in onesta'

Non e' stato dell'arte: WeatherBench 2 e' globale e su variabili diverse, il nostro
compito regionale a +54 h non ha un benchmark. E' un'**ablazione controllata in un regime
trascurato** (7 M parametri, CPU, dominio regionale). Per una sede tipo workshop CCAI o
abstract EGU/AMS servirebbero almeno: 3 semi per braccio, convergenza, valutazione su
test, baseline di persistenza e climatologia.

## Dati in tempo reale

### ERA5 non basta per prevedere

ERA5 e' pubblicato con mesi di ritardo (`DECISIONS.md` D9). Serve per addestrare.

### ECMWF Open Data, pilota verificato (esperimento I)

Codice non committato sul branch `esperimento-i-archivio-operativo`:
`src/dwf/data/operational.py`, `scripts/archivio_operativo.py`,
`tests/test_operational.py` (6 test verdi).

- indice di una corsa: 187 messaggi, **15 variabili su 15**, `z` a 500 hPa diretto
- download per HTTP Range usando gli offset dell'indice: **15/15 messaggi identici byte a
  byte**, 8,47 MB contro 135,7 MB (**16x**), 16,4 s per corsa
- archivio disponibile da circa **2024-02-29**. A giugno 2023 lo 0,25 non esisteva
- corse 06/18: stream **`scda`**, solo **11/15 variabili** (mancano `tcc`, `sd`, `sf`,
  `z500`) fino a circa 2026-05-12, poi `oper` con 15/15
- S3 risponde `503 Slow Down` a raffiche: serve backoff

Errori gia' commessi da non ripetere: dichiarare l'archivio "rolling" senza storia (falso);
dichiarare assenti le corse 06/18 prima di maggio 2026 (esistono, in `scda`).

### Il "traduttore" satellite -> campi stile ERA5

Si chiama **assimilazione dati appresa** ed esiste:

- **GraphDOP** (ECMWF, arXiv:2412.15687): previsioni apprese e inizializzate solo da
  osservazioni. Approfondimenti: arXiv:2508.18018, 2510.20416, 2510.27388.
- **Aardvark Weather** (arXiv:2404.00411): end to end da osservazioni grezze.
- arXiv:2608.30795 (agosto 2026): incertezza nei sistemi end to end. Non letto.

Vincolo fisico: i satelliti misurano **radianze**, non temperatura o vento. Invertire e'
sottodeterminato e richiede un campo di partenza. Un traduttore puro satellite -> ERA5
**non puo' funzionare**; la forma realistica e' previsione precedente piu' correzione
dalle osservazioni, cioe' un ciclo di assimilazione.

### Fonti osservative per il dominio euro-atlantico (da verificare)

| fonte | cosa da' | limite |
|---|---|---|
| Meteosat MSG/MTG, NWC SAF | radianze, prodotti nuvole, 10-15 min | nuvole si', stato completo no |
| Metop ASCAT | vento al suolo sul mare | strisce orbitali |
| ATMS, AMSU, IASI, CrIS | profili temperatura e umidita' | strisce orbitali |
| radio occultazione GNSS | profili di temperatura | punti sparsi |
| OPERA (EUMETNET) | radar di precipitazione | solo terra, solo pioggia |
| SYNOP, METAR, boe | misure dirette | punti sparsi |

Nessuna da' lo stato completo su griglia: le analisi operative gia' pronte (IFS Open
Data, GFS/GDAS) restano la via praticabile.
