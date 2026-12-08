# WindowGist - architettura della rete dell'esperimento H

Data: 2026-09-17. Rinominata il 2026-09-25: prima si chiamava ATLAS (`architecture: atlas`,
nome ancora accettato in lettura).

WindowGist e' un modello separato dal baseline G. G resta intatto e serve da termine di
paragone: nessuna affermazione di miglioramento e' lecita prima di una valutazione
controllata sugli stessi fold, semi e budget.

Lo stato corrente di WindowGist nella pipeline condivisa e' isotropo: patch embedding,
blocchi alla stessa risoluzione, attenzione locale a finestre e ramo globale con KV
compressi. Non usa piramide, U-Net, skip cross-scale o un percorso satellite.

## 1. La domanda: come fondere ERA5 e maschere nuvole

Tre alternative erano sul tavolo: rete convoluzionale, transformer a finestre sulla
griglia, mesh icosaedrica.

### Perche' non la mesh

WeatherNext 3 usa una mesh icosaedrica perche' e' un modello **globale**: deve trattare i
poli senza singolarita' e avere celle di area quasi uniforme su tutta la sfera. Il nostro
dominio e' N75 / W-40 / S10 / E60, un rettangolo regolare 261x401 a 0.25 gradi, senza poli
e senza discontinuita' di longitudine. In queste condizioni la mesh non risolve alcun
problema che abbiamo e ne introduce tre:

- gather/scatter irregolari invece di accessi contigui alla memoria;
- nessun kernel convoluzionale ottimizzato utilizzabile;
- artefatti di precipitazione a forma di mesh, che gli stessi autori di WN3 riportano fra
  i difetti noti del loro modello.

La proprieta' utile della mesh non e' la sua topologia sferica ma il fatto di essere
**multiscala**. Quella proprieta' si ottiene su un rettangolo con una piramide.

### Perche' non una CNN pura

Ottimo bias induttivo di localita' e invarianza per traslazione, costo basso. Ma il raggio
d'azione cresce linearmente con la profondita': per rappresentare l'advezione di un getto
su un centinaio di gradi di longitudine in 48 ore servirebbero stack molto profondi, con
un percorso di gradiente lungo e nessun meccanismo di accoppiamento diretto fra regioni
lontane.

### Perche' non un transformer denso

261 x 401 = 104.661 punti. Anche con patch 4x4 restano 6.666 token: l'attenzione densa e'
quadratica e su questo hardware non e' praticabile a risoluzione nativa.

### Scelta

**Ibrido isotropo: stem convoluzionale a patch + blocchi ripetuti alla stessa risoluzione
con attenzione locale a finestre e attenzione globale su chiavi/valori compressi.**

Con patch 4 la griglia diventa 66 x 101 token. Ogni blocco mantiene questa griglia:
il ramo locale usa finestre spostate alternate, mentre il ramo globale comprime solo
chiavi e valori con pooling. Le coordinate RoPE delle chiavi sono i centri reali dei
blocchi fine, compreso l'ultimo blocco parziale; l'uscita torna alla griglia originale
con pixel shuffle.

## 2. Proposta satellite separata

Questa sezione descrive una proposta satellite precedente e non fa parte della pipeline
condivisa G/H. Il codice sta in `src/dwf/fusione_satellite/`. Non introdurre questo
percorso in `WindowGistNet` senza un nuovo contratto di
dataset, una configurazione separata e una valutazione controllata.

Encoder separati a risoluzione nativa, uno per modalita', **sommati** nel latente
condiviso. E' il principio di WN3, trasportato su un substrato rettangolare.

La somma, invece della concatenazione, ha una conseguenza pratica decisiva: l'assenza di
una modalita' e' un addendo nullo e non cambia la forma del latente. Il satellite assente
diventa un embedding appreso `satellite_missing`, non uno zero arbitrario. Questo rende il
modality dropout in addestramento e il servizio in tempo reale lo stesso codice.

Le maschere nuvole entrano come:

- one-hot delle classi (`satellite_classes`, incluso il valore "nessun dato");
- un canale di **disponibilita'** per pixel e per istante;
- un canale di **eta' della sorgente** in minuti, normalizzato.

L'eta' e' informazione, non rumore: 11 slot delle nostre maschere sono riempiti in avanti
da un'osservazione precedente, e il modello deve poterli pesare diversamente da
un'osservazione fresca. Il canale di eta' e quello di disponibilita' sono anche il
prerequisito per la validazione corretta della latenza.

Lo `satellite_scale` e' inizializzato a zero: all'inizio dell'addestramento il modello e'
esattamente il ramo ERA5, e l'apporto satellitare cresce solo se riduce la perdita. Evita
che un canale rumoroso destabilizzi le prime fasi.

## 3. Componenti scelti e motivo

| Componente | Motivo |
|---|---|
| Pre-norm RMSNorm | stabilita' a profondita' elevata, costo inferiore a LayerNorm |
| Normalizzazione di query e key | evita la crescita dei logit di attenzione |
| SwiGLU con clipping | FFN efficace, con i due rami limitati per evitare attivazioni estreme |
| RoPE 2D | posizione relativa continua sulle due dimensioni, nessuna tabella di bias da imparare |
| Finestre spostate | comunicazione fra finestre senza costo quadratico |
| Attenzione densa al collo di bottiglia | raggio d'azione globale a costo trascurabile |
| Predizione residuale | il modello impara la tendenza, non il campo |
| Limiti fisici in inferenza | niente precipitazione negativa o copertura oltre 1 |
| Normalizzazione condizionata dal rumore | ensemble generativo senza decoder stocastico separato |
| CRPS fair su due membri | stimatore non distorto: il modello non collassa sulla media |
| CRPS su campi mediati | struttura spaziale di `tp` e `tcc`, non solo valore puntuale |
| Dropout epistemico con maschera condivisa | incertezza di modello separata da quella generativa |
| Muon con Newton-Schulz | passo indipendente dal condizionamento del gradiente sulle matrici |
| Muon per testa su Q/K/V | le teste sono blocchi indipendenti, ortogonalizzarle insieme mescolerebbe sottospazi |

Cio' che non e' stato ripreso e perche':

- **mesh icosaedrica**: risolve un problema che non abbiamo (vedi sopra);
- **Engram / n-gram hashing** di DeepSeek V4.1: nessun equivalente fisico stabilito per i
  campi continui;
- **cache KV in FP4**: non abbiamo una cache autoregressiva di token da comprimere;
- **mHC a piu' flussi residui**: richiede la lettura del paper dedicato prima di
  introdurre complessita' non validata;
- **bilanciamento Sinkhorn degli aggiornamenti**: candidato, non implementato, perche'
  non e' stato ancora individuato un collo di bottiglia che lo giustifichi.

## 4. Cosa e' implementato e cosa no

Implementato e testato:

- `src/dwf/models/window_gist/rete.py` - WindowGistNet isotropa con contratto G condiviso;
- `src/dwf/models/window_gist/attenzione.py` - attenzione locale e globale compressa;
- `src/dwf/models/window_gist/layers.py` - RoPE 2D, padding e primitive condivise;
- `src/dwf/train.py` - factory comune, statistiche cacheabili e ciclo di training;
- `tests/test_window_gist_rete.py` e `tests/test_window_gist_correzioni.py` - contratto,
  gradienti, coordinate RoPE, bordi parziali e shift;
- `tests/test_norm_stats_cache.py` - round-trip, invalidazione, corruzione e condivisione
  della cache G/H.

Opzionale e disattivato per default:

- temporal mixer costruito da `InputLayout.channels`;
- rifinitura residua 3x3 dopo pixel shuffle;
- configurazione H ridotta con `embed_channels: 256` in `configs/h_lungo.yaml`.

Confronto G/H fatto il 2026-09-25 sul fold 94: WindowGist batte G su tutte le metriche
e a ogni scadenza, anche contro G2 con gli stessi parametri. Dettagli in
`agent/research/2026-09-25_confronto_g_h_g2.md`.

Nessun confronto con G e' stato ancora eseguito. Il numero di parametri e la spesa di
calcolo vanno misurati sulla configurazione effettiva prima di scegliere la taglia.
