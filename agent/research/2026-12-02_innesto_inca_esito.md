# Innesto INCA a 1 km (A24): esito (02/12/2026)

**Ricetta.** La finale (`h_6h_5g_finale`) con l'innesto INCA (`configs/h_6h_5g_innesto.yaml`,
impronta 46642dbde8d3): seconda griglia di token da 4 km (43 x 51) sul riquadro INCA di Vigo
(172 x 203 pixel da 1 km), ingresso a 1 km di t2m, td2m, u10, v10 e radiazione globale sui 21 slot
con le disponibilita' e due statici di quota; scambio con i token grossi dopo ognuno dei 4 blocchi;
uscite a 1 km di t2m, td2m, u10, v10 per le 20 scadenze, ancorate alla persistenza diurna INCA e
addestrate su INCA (`PerditaInnesto`, peso 1). Pioggia INCA esclusa dagli ingressi (rapporto coi
pluviometri ARPAV fra 0,32 e 0,86 secondo l'anno). INCA spenta per l'intera finestra nel 10% delle
finestre di addestramento. 13,43 M parametri (+2,86 M), seme e fold della finale (94).

**Addestramento.** Lanciata il 26/11 10:48, fermata a mano il 02/12 durante l'epoca 76 (decisione
dell'autore: la validazione saliva da 23 epoche). 76 epoche in 140 h: 110 min a epoca in media
contro i 61 della finale, 58-90 min nelle ultime 16. Migliore
all'epoca 52: validazione 2,4743, di cui 2,3851 la parte grossa (stessa perdita della finale) e
0,089 la NLL media delle quattro uscite fini. Istantanee delle epoche 0-11 e 40 in
`models/h_6h_5g_innesto/fold_94/istantanee/`; pesi mediati delle epoche 71-75 in
`models/h_6h_5g_innesto_media/`.

**Validazione per epoca** (200 finestre, ingressi ERA5; la parte grossa e' la perdita totale meno
la NLL fine, quindi la stessa perdita della finale; MAE in gradi e m/s sul dominio, la colonna a
1 km contro INCA sul riquadro):

| Epoca | Grossa innesto | Finale | Scarto | MAE t2m innesto / finale | MAE vento innesto / finale | MAE t2m a 1 km |
|---|---|---|---|---|---|---|
| 0 | 4,3514 | 4,3548 | -0,003 | 2,248 / 2,232 | 2,736 / 2,739 | 2,270 |
| 10 | 2,7211 | 2,6846 | +0,037 | 1,637 / 1,623 | 2,548 / 2,521 | 1,955 |
| 20 | 2,5127 | 2,4763 | +0,036 | 1,563 / 1,551 | 2,424 / 2,394 | 1,825 |
| 40 | 2,3979 | 2,3725 | +0,025 | 1,522 / 1,512 | 2,346 / 2,327 | 1,723 |
| 45 | 2,3873 | 2,3579 | +0,029 | 1,516 / 1,498 | 2,329 / 2,286 | 1,706 |
| 52 | 2,3851 | 2,3734 | +0,012 | 1,507 / 1,497 | 2,308 / 2,262 | 1,658 |
| 75 | 2,5139 | 2,4217 | +0,092 | 1,511 / 1,496 | 2,230 / 2,223 | 1,649 |

La parte grossa dell'innesto resta sopra la finale a ogni epoca dalla 1 in poi, di 0,006-0,044
fino alla 60, poi di 0,045-0,092 perche' sale prima (minimo 2,3786 all'epoca 48 contro 2,3579
all'epoca 45: +0,88%). Fra due semi della stessa ricetta (quota e replica, 14/11) la distanza alla stessa epoca
arriva a 0,032 e fra i minimi e' 0,016 (0,66%): lo scarto e' al limite del rumore, ma ha sempre lo
stesso segno. L'errore a 1 km contro INCA scende fino alla fine (1,64 °C), mentre la parte grossa
risale dall'epoca 48: le due teste vorrebbero fermarsi in momenti diversi, e il criterio di arresto
guarda la somma. All'epoca 40 la parte grossa vale 2,3979 contro 2,3901 di A23 all'epoca 39 (la sua
ultima): confronto solo descrittivo, perche' A23 aveva il passo di una corsa da 40 epoche.

**Griglia grossa contro la finale: con ingressi IFS decide, ERA5 e' il controllo** (regola del
02/11; migliore dell'innesto contro finale, 200 finestre, 10 blocchi da 5 giorni, 1000
ripetizioni; variazione %, negativa = innesto meglio; in grassetto gli intervalli che escludono lo
zero):

| Metrica | IFS, dominio | IFS, Dolomiti intere | ERA5, dominio | ERA5, Dolomiti intere |
|---|---|---|---|---|
| MAE di t2m | +0,60% [-0,23; +1,37] | +0,45% [-2,50; +3,67] | +0,61% [-0,28; +1,43] | -1,79% [-4,69; +1,13] |
| MAE della frazione di neve | **+1,07% [+0,36; +1,98]** | +0,56% [-1,82; +3,36] | **+1,12% [+0,39; +1,90]** | +1,09% [-0,76; +3,36] |
| Brier dell'occorrenza di pioggia | +0,07% [-0,28; +0,40] | -0,02% [-2,57; +3,47] | +0,06% [-0,30; +0,39] | -0,32% [-2,84; +2,95] |
| MAE della quantita' di pioggia | **+0,16% [+0,10; +0,22]** | **+1,92% [+0,64; +2,94]** | **+0,19% [+0,12; +0,24]** | **+1,95% [+0,77; +2,87]** |
| MAE di tcc | +0,16% [-0,24; +0,54] | +0,06% [-1,38; +1,40] | +0,18% [-0,25; +0,59] | +0,29% [-1,30; +1,88] |
| MAE del vento | **+0,96% [+0,19; +1,70]** | +0,65% [-0,48; +1,97] | **+0,97% [+0,16; +1,77]** | -0,41% [-1,87; +1,34] |

- Teste di neve nelle Dolomiti al giorno 1, con IFS: 1 mm **+7,5% [+3,2; +12,1]**, 10 mm **+11,0%
  [+1,1; +16,2]** (con ERA5 +7,9% e +8,7%); sul dominio nessuna casella oltre il 2%.
- Il solo segnale a favore, la temperatura nelle Dolomiti sopra 1700 m con ERA5 (-4,94% [-9,18;
  -0,35]), con gli ingressi IFS sparisce (-0,57% [-4,94; +4,77]).
- I pesi mediati delle epoche 71-75 (solo ERA5) spostano gli errori invece di toglierli: vento
  sul dominio -2,37% [-3,49; -1,30] e neve nelle Dolomiti -3,07% [-5,08; -0,55], ma Brier della
  pioggia sul dominio +1,05% [+0,49; +1,57] e teste di neve sul dominio peggiori dal giorno 3
  (10 mm g4 +2,7% [+1,7; +3,6]).

**La griglia grossa perde** con la regola del 02/11: nessuna metrica migliora con intervallo che
esclude lo zero, due secondarie peggiorano oltre l'1% (frazione di neve sul dominio +1,07%,
quantita' di pioggia nelle Dolomiti +1,92%) e la neve peggiora in modo significativo nelle Dolomiti
al giorno 1. Il controllo ERA5 dice lo stesso. Le uscite a 1 km sono un prodotto nuovo, che la
regola non copre: si giudicano a parte, qui sotto.

**Uscite a 1 km** (`scripts/valuta_innesto.py`, ingressi IFS come in esercizio; stesse 200 finestre
dal 06/02 al 28/03/2026, stessi blocchi). La temperatura a 1 km dell'innesto contro il prodotto
al punto della finale (griglia grossa interpolata e riportata alla quota col gradiente di -0,56
°C/100 m), alle stazioni del riquadro; le uscite fini dal pixel piu' vicino, riportate alla quota
della stazione. Solo ARPAV e' indipendente: GeoSphere e Bolzano entrano nell'analisi INCA, come
mostra l'errore di INCA stessa (`analisi`).

| Stazioni | giorno 1 | giorno 2 | giorno 3 | giorno 4 | giorno 5 |
|---|---|---|---|---|---|
| ARPAV (67), variazione | **-14,8% [-20,7; -8,8]** | **-10,8% [-15,8; -6,2]** | **-8,0% [-15,2; -0,0]** | -5,6% [-15,1; +6,0] | -2,4% [-12,9; +9,8] |
| ARPAV, MAE innesto / finale (°C) | 1,76 / 2,07 | 1,90 / 2,13 | 2,02 / 2,20 | 2,19 / 2,32 | 2,37 / 2,43 |
| Entro 10 km da Vigo (4), variazione | -9,4% [-21,0; +0,8] | -6,5% [-15,2; +2,4] | -3,6% [-13,9; +8,8] | -2,9% [-17,7; +14,9] | +0,8% [-15,3; +19,3] |
| Entro 10 km da Vigo, MAE innesto / finale | 1,90 / 2,10 | 2,03 / 2,17 | 2,17 / 2,25 | 2,35 / 2,42 | 2,50 / 2,48 |
| Bolzano (69), variazione | **-24,8%** | **-18,0%** | **-13,3%** | -9,0% | -6,8% |
| GeoSphere (54), variazione | **-24,4%** | **-17,3%** | **-11,6%** | -9,2% | -6,3% |

- Le stazioni entro 10 km da Vigo sono Domegge, Auronzo, Santo Stefano di Cadore e Sella
  Ciampigotto (ARPAV). Li' INCA stessa e' troppo calda di 1,07 °C (MAE 1,63-1,68 °C) e l'innesto ne
  eredita lo scarto (bias +1,17 °C contro -0,63 della finale): il guadagno dei primi due giorni non
  e' significativo. Su tutte le ARPAV INCA ha MAE 1,59 °C e bias +0,15; l'innesto +0,49, la finale
  -0,60.
- Il punto di partenza conta: la persistenza diurna di INCA alle ARPAV vale gia' quanto la finale
  al giorno 1 (2,10 contro 2,07 °C), e l'innesto la batte del 16-21% nei giorni 1-3.
- Contro INCA sui pixel del riquadro (il bersaglio dell'addestramento, quindi un confronto a favore
  dell'innesto) t2m migliora del 43% al giorno 1 e del 17% al giorno 4 rispetto alla finale, il
  vento del 21% al giorno 1 e del 14-16% nei giorni 2-5, u10 e v10 dell'11% al giorno 1; td2m
  batte la persistenza INCA del 38% al giorno 1 (la griglia grossa non prevede td2m). Al pixel di
  Vigo (927 m nell'orografia INCA) la finale e' 1,9 °C piu' fredda di INCA.

**Controllo con ingressi ERA5** (stesse finestre e blocchi, 02/12): alle ARPAV l'innesto e la finale
si equivalgono (-1,3% [-6,7; +4,5] al giorno 1, giorni 2-5 fra -0,0% e +1,4%, nessun intervallo
esclude lo zero), come entro 10 km da Vigo (-3,1% [-12,1; +7,2]). L'innesto sbaglia quasi uguale
con i due ingressi (MAE ARPAV 1,76 / 1,90 / 2,02 / 2,17 / 2,35 °C con ERA5, 1,76 / 1,90 / 2,02 /
2,19 / 2,37 con IFS), la finale no (1,78 al giorno 1 con ERA5, 2,07 con IFS). Il guadagno del
prodotto a 1 km viene quindi dall'ancora INCA, che non risente dello scarto degli ingressi IFS da
ERA5, non da una scala fine migliore in se': vale in esercizio, dove gli ingressi sono IFS, e si
ridurrebbe con ingressi piu' vicini a ERA5. Bolzano e GeoSphere, che INCA assimila, restano a
-19% e -23% al giorno 1 anche con ERA5.

**Esito.** L'innesto cosi' com'e' non entra nel prodotto: la griglia grossa peggiora con la regola
del 02/11 (e P resta comunque congelata fino al 30/04). Le uscite a 1 km invece funzionano con gli
ingressi IFS dell'esercizio: alle stazioni ARPAV, che INCA non assimila, la temperatura dei giorni
1-3 sbaglia dall'8 al 15% meno del prodotto al punto di oggi; nei giorni 4-5 non si distingue, e
attorno a Vigo il guadagno resta dentro il rumore perche' li' INCA e' troppo calda di un grado. Con
ingressi ERA5 il vantaggio sparisce: viene dall'ancora INCA, non dalla scala fine. Limiti: un seme
solo, 50 giorni di validazione (10 blocchi), alle stazioni solo la temperatura.

**Seguito proposto, da decidere con l'autore.**

1. Un innesto che non possa toccare la griglia grossa: scambio a senso unico, dalla griglia grossa
   a quella fine, e pesi grossi presi dalla finale e tenuti fermi, cosi' la previsione grossa resta
   quella di P e le uscite a 1 km diventano un prodotto in piu'. L'ipotesi da verificare e' che il
   danno venga dallo scambio a due vie. Serve codice nuovo in `src/dwf`, fermo fino al 30/04: dopo P,
   o in una copia di lavoro separata che la giornata di P non importa. Un'epoca costa di piu' di
   quella della finale (mediana 74 contro 55 min) e la memoria va divisa con le giornate di P.
2. Il bias caldo di INCA nelle valli del Cadore va corretto prima di usare la cella di Vigo, per
   esempio con le stazioni ARPAV come secondo bersaglio delle uscite fini.
3. In esercizio servirebbe INCA v2 in tempo reale (la v1 finisce a dicembre), col raccordo
   ristimato sull'intera sovrapposizione.
4. L'ablazione chiesta il 26/11 (accoppiamento solo all'ingresso, token da 2 km) diventa secondaria:
   il difetto misurato e' l'effetto sulla griglia grossa, non la qualita' delle uscite fini.

**Decisione dell'autore (02/12, D39).** P resta sulla finale; l'innesto (epoca 52) gira ogni giorno
accanto, fuori da P, per le uscite a 1 km: la giornata lo calcola dopo finale e sicurezza e salva,
oltre ai file di sempre, `<emissione>_h_6h_5g_innesto_1km.npz` e le colonne `*_1km` della tabella
(cella a 1 km piu' vicina a Vigo, t2m riportata alla quota reale). I punti 1-3 restano aperti.
