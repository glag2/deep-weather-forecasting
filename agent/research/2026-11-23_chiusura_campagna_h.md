# Chiusura della campagna H (19/08 -> 23/11/2026): dal banco al modello congelato per P

Rapporto di chiusura della fase di progettazione e scelta del modello H, scritto il 23/11/2026 al
congelamento. Si chiude qui la ricerca della ricetta; restano aperte la verifica prospettica P
(01/12/2026-30/04/2027) e la valutazione unica sul periodo riservato R (01/10/2023-30/09/2025).
Le prove e le decisioni sono in [DECISIONS.md](../DECISIONS.md) (D13-D35), la cronologia in
[../../docs/STORIA_DEL_PROGETTO.md](../../docs/STORIA_DEL_PROGETTO.md), ogni prova nel suo rapporto
datato in questa cartella.

## 1. Il percorso nelle misure che hanno deciso

Confronti appaiati sulla validazione del fold 94 con bootstrap a blocchi di 5 giorni; dal 02/11 con
la regola pre-registrata (ingressi IFS, dominio e Dolomiti intere). Variazioni relative: negative =
meglio.

| Data | Passo | Misura | Esito |
|---|---|---|---|
| 25/09 | H contro G e G2 | MAE di t2m sul test 0,87 C (G 1,02, persistenza 1,65); G2, a parita' di parametri con H, ~30% peggiore a ogni epoca | architettura H |
| 02/10 | difetto di `masked_mean` | alcuni termini pesavano 9 volte gli altri | perdita corretta; confronti solo fra corse dello stesso gruppo |
| 06/10 | attenzione con porta (H_9) | val -0,83% per +4,2% di costo | adottata |
| 12/10 | Muon per testa sulla XPU | T -5,8%, vento -5,3%, pioggia -4,9% | adottato |
| 16/10-24/10 | XSA, LayerScale, MUDD, media dei pesi contro T0 (val 2,9156) | +0,7%, +2,1%, +0,19%, peggio | respinti |
| 25/10 | rifiniture su ingressi IFS (F0-F2) | F0 recupera ~8% dello scarto ERA5 -> IFS; neve sopra 1700 m +7,4% | respinte |
| 01/11 | satellite al posto di `tcc`/`sd` (A, B); termine di perdita (C) | neve nelle Dolomiti +3,9% / +2,2%; C +0,25% contro un rumore dello 0,71% | respinti |
| 02/11 | orizzonte e regola | 5 giorni; regola di scelta fissata prima dei risultati | decisione dell'autore |
| 03/11 | regolarizzazione (D) | val -0,33%, ma neve nelle Dolomiti +4,05% [+0,82; +8,10] | respinta |
| 08/11 | teste di soglia pesate (E) | neve nelle Dolomiti +2,70% [+0,06; +4,98] | respinta |
| 10/11 | campi in quota (u, v 850/700, q 850) | vento -0,97%, quantita' di pioggia -0,19% sul dominio | adottati |
| 14/11 | replica con un altro seme | 7 caselle di fascia su 60 "significative" per solo rumore | si giudicano solo i gruppi interi |
| 14/11 | stazioni aggregate per cella (A22) | nessun miglioramento sui gruppi interi, Dolomiti t2m +1,14% | respinte; l'autore tiene le stazioni |
| 16/11 | stazioni come punti (A23, 1.470 stazioni) | Brier della pioggia nelle Dolomiti -1,27% [-2,43; -0,19] | adottate |
| 20/11 | finale (al piu' 200 epoche, passo sul plateau) | migliore all'epoca 45, val 2,3579; contro la quota migliora 5 metriche sul dominio e 2 nelle Dolomiti, nessuna peggiore oltre l'1% | congelata |
| 20/11 | correzione della neve al punto (A10) | BSS a 1 mm -0,032 [-0,045; -0,022] | respinta |
| 21/11 | estensione 76-80 con rumore sugli ingressi | val 2,416-2,431, sale il vento | fermata, resta la 45 |
| 23/11 | correzione IFS solo invernale | cella di Vigo meglio (MAE 2,02 -> 1,73 C), Dolomiti t2m +2,25% [+0,9; +3,6] | scartata |

## 2. La ricetta congelata

`h_6h_5g_finale`, epoca 45 del fold 94: 5 giorni di uscita a 6 ore; 687 canali a griglia (stato e
tendenze ERA5/IFS, IMERG, nuvole Meteosat, neve da satellite, campi in quota, statici, geometria
solare) piu' 1.470 stazioni come token; `window_gist` con 10,56 milioni di parametri; Muon per
testa, passo sul plateau, EMA. In esercizio: analisi IFS corrette verso ERA5 per cella e ora UTC e
osservazioni in tempo reale, mai previsioni di altri modelli. Rete di sicurezza: `h_6h_5g_base40`.
Descrizione completa: [WINDOWGIST.md](../../docs/WINDOWGIST.md), sezione 0; impronte:
`configs/congelamento_p.json` (commit `61ac345`, codice `5bdcb67`).

## 3. Cosa ha funzionato nel metodo

- **Regole prima dei risultati.** La pre-registrazione del 02/11 ha deciso D, E, quota, A22, A23 e la
  finale senza discussioni a posteriori; le decisioni dell'autore contro una raccomandazione (le
  stazioni del 14/11, niente media di pesi il 21/11) sono annotate con la data, prima dei risultati
  che governano.
- **Giudicare con gli ingressi dell'esercizio.** ERA5 e IFS coincidono quasi ovunque ma non su `tcc`,
  `sd` e, di notte d'inverno, sulla temperatura in valle: le prove si sono decise con ingressi IFS.
- **Misurare il rumore.** La replica ha mostrato che le fasce di quota e le teste per soglia
  oscillano dell'1-2% fra due corse uguali: decidono solo dominio e Dolomiti intere.
- **Misurare prima di adottare.** Molte idee ragionevoli (G2, XSA, LayerScale, MUDD, media dei pesi,
  termini fisici, regolarizzazione, rifiniture su IFS) non hanno retto alla misura.
- **Ripristinare tutto lo stato alle riprese.** Due difetti di ripresa (campionatore il 23/10,
  ottimizzatore il 27/10) avevano falsato confronti gia' fatti: rilette le conclusioni colpite.

## 4. Limiti misurati e domande aperte

- **Il punto.** Ai fondovalle vicino a Vigo l'errore di temperatura a +24 h ha P50 1,75 C e P95
  4,74 C, quanto ERA5 stesso portato al punto (MAE 2,05 C); la persistenza della stazione a 24 h fa
  1,71 C. Il limite e' la griglia a 0,25 gradi con un gradiente fisso: serve una correzione
  statistica sulle stazioni, da costruire e verificare fuori da P.
- **La correzione degli ingressi IFS.** E' una media per cella e ora su giorni per lo piu'
  primaverili ed estivi; alla cella di Vigo, di notte d'inverno, gli ingressi restano 2-4 C piu'
  freddi di ERA5. Una media per stagione non si trasferisce fra parti diverse dell'inverno: lo scarto
  dipende dal regime (inversioni, neve).
- **L'incertezza.** Dopo l'epoca 45 la validazione risale soprattutto per il vento: l'incertezza
  stimata si stringe piu' degli errori. Al punto, dentro +-1,96 sigma cade il 77% delle osservazioni
  a +24 h (95% atteso), il 95% a +120 h.
- **La quota alta.** Con le stazioni la temperatura sopra 1700 m nelle Dolomiti peggiora contro ERA5
  (A22, A23, finale): effetto delle stazioni o della verita' ERA5 in quota, da distinguere con le
  osservazioni di P.
- **Un solo seme.** Ogni prova e' una corsa sola; la regola protegge dal rumore solo sui gruppi
  interi.
- **R e P.** Il giudizio indipendente arriva da R (una volta, ingressi ERA5) e da P (ingressi reali,
  stazioni e campi neve come verita').

## 5. Dopo la campagna

1. P dal 01/12/2026 al 30/04/2027, giornata automatica alle 09:30 UTC con verifica delle impronte;
   primo rapporto a inizio gennaio.
2. R: strumenti scritti e provati fuori da R, piano annotato nel contratto, una sola corsa.
3. Ricerca solo in moduli nuovi, senza toccare il prodotto congelato: correzione degli ingressi IFS
   dipendente dal regime, correzione statistica al punto sulle stazioni, taratura dell'incertezza
   del primo giorno, perdita CRPS al posto della NLL gaussiana per il vento.
