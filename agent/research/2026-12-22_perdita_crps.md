# Revisione della perdita gaussiana: CRPS e nuvolosita' limitata (22/12/2026)

**Esito.** Il difetto piu' grande e' nella nuvolosita': la perdita la tratta come una grandezza senza
limiti, ma in ERA5 (dominio H) il 16,4% dei valori e' esattamente 0 e il 17,5% esattamente 1. Con una
gaussiana censurata a [0, 1] il MAE di test scende dell'8,3%. Su temperatura e vento la CRPS al posto
della NLL da' -2,5 / -2,8%, da circa meta' a oltre l'80% per la scelta dell'epoca. Prove su un banco piccolo,
non sul modello vero. **Per decisione dell'autore A27 prosegue con la perdita nuova dal 22/12 alle 18:04**
(`configs/h_6h_5g_globale_crps.yaml`), dai pesi dell'epoca 14 piu' 576 passi della 15.

## Perche'

Nel modello di novembre la `val_loss` risaliva mentre il MAE scendeva ancora. La NLL gaussiana cresce col
quadrato dello scarto in unita' di sigma: quando il sigma previsto diventa troppo stretto domina la
perdita, e l'epoca scelta e' quella in cui il sigma e' ancora prudente, non quella con la previsione
migliore. La CRPS cresce in modo lineare
([Gebetsberger et al. 2018](https://journals.ametsoc.org/view/journals/mwre/146/12/mwr-d-17-0364.1.xml):
piu' robusta se la distribuzione assunta e' sbagliata, poco meno efficiente se e' giusta).

## Banco

Rete densa piccola su ERA5, stessi dati, semi e rete per ogni perdita, pesi medi (EMA) come A27. L'epoca si
sceglie sulla validazione, i numeri sono sul test 2022-2025, mai usato per scegliere. Due semi per le righe
con due valori. Variazioni rispetto alla NLL di oggi, negative = meglio.

**Nuvolosita'** (20 x 20 punti del dominio H, train 2012-2019, validazione 2020-2021; media prevista
riportata in [0, 1] per tutte, come in esercizio):

| Perdita | MAE, epoca scelta con la perdita propria | MAE, epoca scelta per tutte con la CRPS |
|---|---|---|
| NLL (oggi) | 26,3 punti | 25,8 punti |
| CRPS senza limiti (un seme) | -5,7% | -3,9% |
| NLL censurata | -7,4 / -7,4% | -6,1 / -6,3% |
| **CRPS censurata** | **-8,3 / -8,3%** | **-6,6 / -6,7%** |

Conta soprattutto la censura: la NLL censurata ottiene quasi lo stesso. Probabilita' media di cielo sereno
(<= 5%) 0,25 contro 0,24 osservato, con la NLL 0,13; coperto (>= 95%) 0,30 contro 0,28, con la NLL 0,15.

**Temperatura e vento** (2 gradi, 20 scadenze, train 2010-2019, validazione 2020-2021; media geometrica di
t2m, u10, v10):

| Perdita | MAE, epoca con la perdita propria | MAE, epoca per tutte con la CRPS |
|---|---|---|
| NLL (oggi) | riferimento | -2,1 / -1,3% |
| **CRPS pesata** | **-2,5 / -2,8%** | -2,5 / -2,8% |
| CRPS scalata (un seme) | -1,7% | -2,8% |
| beta-NLL (un seme) | -2,8% (epoca 7, dispersione/errore 0,66 su t2m) | -2,5% |

- A parita' di criterio per l'epoca la CRPS vale 0,4 e 1,4 punti: guadagno piccolo e variabile col seme.
- beta-NLL scartata: con la perdita propria sceglie epoche con la dispersione molto troppo stretta. CRPS
  scalata non scelta: un solo seme e guadagno minore con la propria `val_loss`, che e' quella che decide.

**Che cosa la CRPS non risolve.** La dispersione resta troppo stretta, anzi piu' che con la NLL all'epoca
scelta (dispersione/errore di t2m 0,81-0,83 contro 0,90), e la rete si sovradatta lo stesso. Un fattore del
sigma per variabile e scadenza stimato sulla validazione la corregge senza riaddestrare: copertura
dell'intervallo al 90% da 0,85-0,87 a 0,90, CRPS -0,3% (seme 1, sia NLL sia CRPS). Non e' nel codice.

## Codice (ramo `perdita-gaussiana`)

- `loss_weights.gaussian_form`: `nll` (predefinita) o `crps`, anche per le uscite a 1 km; `limiti` sul
  bersaglio (solo con `crps`); `innesto_per_target` per i pesi a 1 km. Coi valori predefiniti risultati e
  impronte delle corse esistenti non cambiano.
- **Pesi.** La CRPS dipende dalle unita': senza pesi la temperatura, che ha il sigma piu' piccolo, conterebbe
  circa 4 volte meno del vento. Peso = 1 / CRPS di A27 all'epoca 14 in unita' normalizzate, cosi' un
  miglioramento dell'1% dell'errore vale quanto con la NLL. Controllato sulla perdita vera con le statistiche
  di A27: sensibilita' 1,0 per t2m, u10, v10 e 0,98-1,0 a 1 km. Il peso di tcc (2,4) viene dal banco.
- Per il backward l'autograd terrebbe 75 MB per variabile, 209 con i limiti, contro 42 della NLL. Le derivate
  sono quindi scritte in forma chiusa (`_CrpsGaussiana`): 42 MB anche con i limiti, uguali a quelle numeriche.
  Sulla iGPU le otto perdite gaussiane costano 0,29 s a passo contro 0,28 della NLL. La prima versione, che
  ricalcolava nel backward, ne costava 0,75.
- `scripts/cambia_perdita.py` prosegue una corsa fermata con un'altra perdita in una cartella nuova: pesi,
  ottimizzatore, media dei pesi e passo della sorgente; migliore, pazienza, plateau e cronologia da capo,
  perche' la `val_loss` ha un'altra scala. Rifiuta config che differiscono in altro.
- Metriche di validazione uguali per ogni forma (`*_crps_fisica`, `*_z2`, `*_copertura_90`,
  `tcc_mae_limitata_pp`): la `val_loss` della prova **non** si confronta con quella di A27.
- `supervisore.ps1` leggeva solo le voci `*_nll` e ignorava `gaussian_per_target`: con la CRPS avrebbe
  mostrato zeri. `dashboard_app.py` si fermava con pesi non scalari.

## Verifiche

- Suite completa sul codice finale: 2390 test, nessun fallimento, 5 saltati, senza il limite di 200 ms di
  Hypothesis, che col PC carico due test di proprieta' superavano. `ruff` pulito.
- iGPU, configurazione vera: picco allocato 4,49 GiB su un tetto di 4,82, perdite finite.
- `tests/test_supervisore.py` ha un test nuovo ma **non e' stato eseguito**; le funzioni cambiate sono state
  provate a parte sulla cronologia di A27 (quadro identico, somma delle voci uguale alla `val_loss`).

## Che cosa il cambio a meta' corsa non dimostra

Manca una corsa di confronto: i miglioramenti dopo la 14 uniscono perdita nuova e altre epoche. Lo stato
della corsa con la NLL e' conservato, quindi il confronto si puo' fare riprendendola.

Resta aperta la quantita' di pioggia (Huber sul logaritmo: accumuli sottostimati), non toccata qui.
