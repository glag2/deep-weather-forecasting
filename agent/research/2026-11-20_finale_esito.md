# Corsa finale a 5 giorni con le stazioni puntuali: esito (20/11/2026)

**Ricetta.** `h_6h_5g_finale` (impronta 750c26951e69): la quota con satelliti e le 1.470 stazioni
come punti di A23, stesso seme 1234, fold 94; al piu' 200 epoche col passo che si dimezza dopo 4
epoche senza miglioramento della validazione (minimo 5%), arresto dopo 30 epoche senza miglioramento.

**Addestramento.** Dal 16/11 10:20 al 19/11 20:44, ~55 min a epoca; ripresa dall'ultima epoca
salvata dopo il riavvio del PC (16/11, dall'epoca 4) e dopo la pausa chiesta dall'autore (19/11,
dall'epoca 71). Migliore all'epoca 45: validazione 2,3579 contro 2,3759 della quota (-0,76%),
2,3896 di A23 e 2,3916 della replica. Dopo la 45 la validazione risale (2,4217 alla 75) mentre gli
errori medi scendono ancora un poco (t2m 1,498 -> 1,496 C, vento 2,29 -> 2,22 m/s): eccesso di
adattamento nelle parti probabilistiche. Passo ridotto 5 volte fino al minimo, arresto anticipato
dopo l'epoca 75.

**Valutazione con ingressi IFS (decide): finale contro quota** (200 finestre, 10 blocchi da 5
giorni, 1000 ripetizioni; negativa = finale meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | **-0,64% [-1,31; -0,00]** | +0,84% [-0,59; +2,35] |
| MAE della frazione di neve | **-1,51% [-3,05; -0,16]** | +2,49% [-0,59; +6,04] |
| Brier dell'occorrenza di pioggia | -0,28% [-0,76; +0,29] | -0,11% [-2,01; +1,95] |
| MAE della quantita' di pioggia | **-0,41% [-0,55; -0,27]** | **-1,28% [-2,61; -0,16]** |
| MAE di tcc | **-0,97% [-1,29; -0,71]** | -0,79% [-2,72; +1,19] |
| MAE del vento | **-1,05% [-1,68; -0,30]** | **-0,96% [-1,87; -0,13]** |

- Fasce: sul dominio quasi tutte meglio; peggio nelle Dolomiti la temperatura sopra 1700 m (+3,81%
  [+1,54; +6,07], come A22 e A23 contro ERA5) e la neve sotto 700 m (+9,74%, 34 celle).
- Teste per soglia al giorno 1: dominio 1 mm -3,4% e 10 mm -4,3%, fascia di Vigo 1 mm -8,2%
  [-16,0; -3,4], tutte significative; al giorno 5 sul dominio 1 mm +2,0% [+0,4; +3,9].
- Controllo con ingressi ERA5: lo stesso quadro (neve -1,63%, quantita' di pioggia -0,42%, tcc
  -0,99%, vento -1,04% sul dominio, significative; Dolomiti sopra 1700 m t2m +4,37%).

**Esito: la finale vince** con la regola del 02/11 (punto 2): cinque metriche migliorano con
intervallo che esclude lo zero sul dominio (t2m al limite) e due nelle Dolomiti, nessuna peggiora oltre
l'1% (la peggiore e' t2m nelle Dolomiti, +0,84%), la neve non peggiora in modo significativo (+2,49%
nelle Dolomiti, intervallo che contiene lo zero). Si congela il punto migliore, l'epoca 45 (contratto,
14/11).

**A10, correzione della neve al punto: respinta.** Verifica contro i campi neve Meteotrentino sulla
validazione (50 finestre, 33 campi, 2.681 coppie): al primario 1 mm la correzione peggiora il BSS di
0,032 [0,022; 0,045] con ingressi IFS (0,033 con ERA5); a 10 mm lo migliora di 0,071 [0,038; 0,090],
ma con 11 giorni indipendenti con evento la soglia e' solo descrittiva. Resta spenta in
`giornata_p.ps1`. Le teste grezze hanno BSS 0,23 al giorno 1 e 0,08 al giorno 2 a 1 mm, negativo dal
giorno 3 (significativo ai giorni 4 e 5); la SWE nei giorni nevosi e' sottostimata (bias -5,9 mm).

**Descrittivi, non cambiano il prodotto.** Insieme di finale, A23, quota e replica contro la sola
finale: Dolomiti t2m -1,97%, neve -3,00%, Brier -1,89%; dominio t2m -1,14%, Brier -1,30%, ma vento
+1,17% e tcc +0,40% (la media appiattisce i campi). Pesi mediati sulle epoche 71-75 contro la quota
(solo ingressi ERA5): dominio neve -3,47%, vento -3,78%, tcc -1,29%, Dolomiti vento -2,22%, meglio
dell'epoca 45 sugli errori medi pur con validazione peggiore. Con ingressi IFS, contro l'epoca 45
(20/11): neve -2,03% sul dominio e -2,96% nelle Dolomiti, vento -2,64% e -0,60%, Brier della pioggia
nelle Dolomiti -1,19%, tutte significative, nessuna peggiore oltre l'1%; teste per soglia meglio al
giorno 1 (dominio 1 mm -1,2%), peggio al giorno 5 (+1,5%).

**Estensione (21/11), decisa dall'autore al posto della media.** Epoche 76-80 dal latest della 75,
passo costante 1,5e-5 e rumore 0,03 sugli ingressi dinamici: validazione 2,416, 2,427, 2,426,
2,424, 2,431, fermata dopo l'epoca 80 invece che alla 115. Dalla 45 alla 80 la perdita sale di
0,073: vento +0,057, temperatura +0,015, nuvole, pioggia e neve ferme; il MAE del vento intanto
scende da 2,29 a 2,22 m/s. Il modello sbaglia meno ma stima un'incertezza troppo stretta, e il
rumore sugli ingressi non la allarga. Resta l'epoca 45.

**Errori in valore assoluto, alla griglia e al punto (23/11, descrittivo).** Finale congelata con
ingressi IFS, 200 finestre di validazione (emissioni ogni 6 h dal 6/02 al 28/03/2026); percentili di
|errore| P50/P90/P95/P99, intervalli con bootstrap a blocchi di 5 giorni; script e tabelle in
`%TEMP%\dwf_bench\percentili\` (solo lettura, nessun file del congelamento toccato).

- Temperatura contro ERA5: cella di Vigo +24 h 1,35/4,87/6,32/7,68 C (bias -1,58), +120 h
  2,01/5,64/7,07/8,78 (bias -0,98); fascia di Vigo (47 celle) +24 h 1,22/3,20/3,86/5,35 (bias
  -0,20), +120 h 1,95/5,17/6,23/9,11. Le MAE della fascia rifanno quelle della valutazione (1,50 e
  2,43 C).
- Temperatura al punto, col prodotto di P (bilineare e gradiente -0,56 C/100 m), contro Domegge,
  Auronzo e Santo Stefano di Cadore (822-902 m, nella cella di Vigo): +24 h 1,75/4,16/4,74/5,92
  (MAE 2,01, bias -0,72), +120 h 2,18/4,69/5,46/6,63 (MAE 2,38). Riferimenti sugli stessi istanti:
  ERA5 con lo stesso prodotto MAE 2,05 (bias +0,81), persistenza della stazione a 24 h 1,71,
  climatologia 2010-2025 (stessa ora, +-15 giorni) 2,17-2,19. Al punto il limite e' la
  rappresentativita' della griglia, non la previsione: senza una correzione statistica sulle
  stazioni il prodotto non batte in MAE la persistenza a 24 h ne' la climatologia dal giorno 3
  (nelle code fa meglio della persistenza: P99 a +24 h 5,92 contro 7,00).
- Coda fredda alla cella di Vigo: gli ingressi IFS corretti sono piu' freddi di ERA5 all'istante
  d'analisi di -2,14 C alle 00 e -4,37 C alle 06 UTC (minimo -13,4), oltre la correzione per ora
  (-1,62 e -0,54 C) stimata su 184 giorni dal 21/11/2025 all'11/08/2026 fuori dalla validazione,
  quindi soprattutto primavera ed estate; l'errore a +24 h ha correlazione 0,79 con quello scarto.
  Ai fondovalle il freddo compensa di notte il gradiente (00 UTC MAE 1,59 contro 1,97 di ERA5), a
  mezzogiorno e sulle 14 stazioni entro 20 km peggiora (MAE 2,24 contro 1,54 di ERA5, bias -1,40).
  In P (dicembre-aprile) va atteso lo stesso.
- Colonna "+-": dentro +-1,96 sigma il 77% delle osservazioni di fondovalle a +24 h e il 95% a
  +120 h (atteso 95%); contro ERA5 nella fascia 88,6% e 94,9%. Il primo giorno e' troppo stretta.
- Altre variabili contro ERA5 nella fascia, P90 a +24/+120 h: vento 1,23/1,62 m/s, nuvolosita'
  56/63 punti, pioggia di 6 h sulle celle bagnate 2,9/3,8 mm, frazione di neve 0,40/0,61. Pioggia
  di 24 h ai fondovalle nei 99 giorni con almeno 1 mm al giorno 1: MAE 4,7 mm, bias -2,6.

**Correzione IFS invernale (23/11, misurata e scartata; richiesta dall'autore).** La correzione in
uso toglie per cella e ora lo scarto IFS - ERA5 medio di 184 giorni fuori dalla validazione, quasi
tutti primaverili ed estivi. Alla cella di Vigo lo scarto delle 06 UTC vale -3,7 C a dicembre, -2,3
a gennaio, -5,4 a febbraio e -3,7 a marzo, contro +0,5...+1,2 d'estate; dopo la correzione resta
d'inverno -0,7...-1,2 C nella fascia di Vigo e -0,5...-1,3 nelle Dolomiti. Prova: correzione
stimata solo sui 66 giorni dal 21/11/2025 al 25/01/2026 (`stima_correzione_ifs.py --quota
--escludi-a 2026-12-31`, file in `%TEMP%\dwf_bench\correzione_inverno\`) contro quella in uso,
sulle stesse 200 finestre, confronto appaiato con bootstrap a blocchi di 5 giorni.

- Alla cella di Vigo il residuo delle 06 UTC passa da -4,37 a -2,60 C e la MAE contro ERA5 a +24 h
  da 2,02 a 1,73 C.
- Ma t2m peggiora nelle Dolomiti, +2,25% [+0,9; +3,6] (fascia 700-1200 +3,04%, sopra 1700 m
  +6,88%), e sul dominio, +0,38% [+0,0; +0,8]; tcc +0,18% sul dominio; il vento migliora di poco
  (-0,17%).
- Al punto: fondovalle 2,01 -> 2,05 C a +24 h e 2,38 -> 2,48 a +120 h (meglio alle 06 UTC,
  peggio a mezzogiorno); 14 stazioni entro 20 km 2,24 -> 2,11 a +24 h.

Uno scarto medio stimato su un'altra parte dell'inverno non si trasferisce, soprattutto in quota:
il congelamento resta invariato. Lo scarto notturno dipende dal regime (inversioni, neve); servirebbe
una correzione che ne tenga conto, o una correzione statistica sulle stazioni, da studiare fuori
da P.
