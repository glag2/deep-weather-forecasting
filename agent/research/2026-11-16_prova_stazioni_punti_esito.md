# Prova delle stazioni come punti (A23): esito (16/11/2026)

**Ricetta.** La quota (`h_6h_5g_sat_quota40`) con le stazioni come punti: 1.470 stazioni attive
(DWD 771, comprese quelle di sola pioggia entro 400 km da Vigo; GeoSphere 271; ARPAV 202;
MeteoSvizzera 150; Bolzano 76), ognuna un token con posizione, quota, scarto dalla quota ERA5, rete
e i 21 slot di t2m e tp6 con le disponibilita'; ogni patch le guarda con un'attenzione che decade
con la distanza; stazioni spente a caso in addestramento (0,5). Config `h_6h_5g_stazioni_punti40`
(impronta e02f48e7b05b), 687 canali come la quota, 10,56 M parametri (353 mila per le stazioni),
seme 1234, fold 94, 40 epoche.

**Addestramento.** Due cadute per memoria nella prima validazione (14/11 20:33 e 22:27, errore
1455); la coda la riparte alle 23:46, poi 40 epoche senza interruzioni fino al 16/11 08:16, 48 min
a epoca (42-53), come la quota. Migliore all'epoca 38: validazione 2,3896 contro 2,3759 della
quota (+0,58%), 2,3916 della replica (-0,08%) e 2,4047 di A22 (-0,63%). La differenza con la quota
sta dentro il rumore fra semi (0,66%).

**Valutazione con ingressi IFS (decide): stazioni puntuali contro quota** (200 finestre, 10
blocchi da 5 giorni, 1000 ripetizioni; negativa = stazioni meglio). A destra A22 (stazioni nelle
celle, respinta il 14/11) contro la stessa quota:

| Metrica | Dominio | Dolomiti intere | A22 dominio | A22 Dolomiti |
|---|---|---|---|---|
| MAE di t2m | +0,29% [-0,18; +0,88] | +0,34% [-0,85; +1,60] | +0,67% | +1,14% |
| MAE della frazione di neve | +0,17% [-0,64; +0,96] | +0,73% [-2,25; +4,59] | +0,73% | +2,55% |
| Brier dell'occorrenza di pioggia | +0,26% [-0,17; +0,70] | **-1,27% [-2,43; -0,19]** | +0,15% | +0,74% |
| MAE della quantita' di pioggia | +0,05% [-0,07; +0,18] | -0,07% [-0,93; +0,70] | +0,09% | -0,14% |
| MAE di tcc | -0,04% [-0,36; +0,22] | -0,74% [-2,04; +0,53] | +0,22% | +0,59% |
| MAE del vento | +0,51% [-0,18; +1,21] | -0,35% [-0,86; +0,17] | **+0,73%** | -0,41% |

- Fasce di quota: 8 caselle significative su 60, quante la replica (7): da sole non distinguono.
  Due segnali pero' si ripetono con A22 e non con la replica. La pioggia in montagna migliora:
  dominio sopra 1700 m Brier -1,51% [-2,63; -0,26] e quantita' -0,25% [-0,48; -0,05], Dolomiti
  sopra 1700 m Brier -3,22% [-5,41; -0,98] (A22 dominio sopra 1700 m -1,20%, replica +0,91% non
  significativa). La temperatura nelle Dolomiti sopra 1700 m peggiora: +1,99% [+0,53; +3,41] (A22
  +3,06%, replica +0,31%). La verita' e' ERA5: che la rete si avvicini alle stazioni di vetta e si
  allontani da ERA5 e' una lettura plausibile, non verificata contro le osservazioni.
- Vento nelle Dolomiti: meglio fra 1200 e 1700 m (-1,10%) e sopra 1700 m (-1,15%), peggio sotto
  700 m (+0,87%), tutte significative.
- Teste per soglia: dominio 10 mm g1 -1,9% [-2,7; -1,1] e g3 +1,3% [+0,2; +2,3]; sopra 1700 m
  giorni 1-2 meglio (1 mm g1 -3,2%, 10 mm g2 -3,4%). La replica ha la stessa taglia nelle stesse
  caselle (dominio 1 mm g1 -1,4%, 10 mm g3 +1,1%, significative): le teste non distinguono. Fascia
  di Vigo (Dolomiti 700-1200 m), giorno 1: 1 mm -5,7% [-16,0; +1,2], 10 mm -10,1% [-15,8; +5,8].
- Con ingressi ERA5 (controllo) la stessa direzione, nulla di significativo sui gruppi interi:
  Dolomiti Brier -0,95% [-2,26; +0,35], vento sul dominio +0,60% [-0,09; +1,33]; dominio sopra
  1700 m quantita' di pioggia -0,33% [-0,54; -0,14]; Dolomiti sopra 1700 m t2m +2,27% [-0,47;
  +5,06] e vento -1,70% [-3,08; -0,58]. I pesi mediati sulle epoche 35-39 danno lo stesso quadro.

**Esito: le stazioni puntuali vincono** con la regola del 02/11 (punto 2), di poco: una metrica
migliora con intervallo che esclude lo zero (Brier della pioggia nelle Dolomiti, -1,27%, estremo
-0,19%), nessuna secondaria peggiora oltre l'1% (la peggiore e' la neve nelle Dolomiti, +0,73%, non
significativa) e la neve non peggiora in modo significativo. Il controllo ERA5 va nella stessa
direzione senza significativita': come per la quota il 10/11, non e' un veto. Contro A22 (respinta)
A23 sta meglio in 9 caselle su 12 dei gruppi interi, le altre entro 0,11 punti: conta il modo di
dare le stazioni. Limiti: un seme solo; la validazione non distingue; il guadagno e' la pioggia in
montagna, che si ripete con A22; la temperatura sopra 1700 m nelle Dolomiti peggiora contro ERA5
con entrambe le prove.

**In esercizio (controllo del 02/12).** Copertura delle stazioni d'ingresso per rete e ora UTC,
validazione (06/02-28/03/2026) contro lo store recente di P (19/11-02/12): la temperatura arriva
come in validazione (79%), la pioggia no.

- Bolzano: nessuna pioggia dal 15/11 (0% contro 62%, ~48 stazioni). L'API in tempo reale da' le
  righe dalla piu' recente: `serie_bolzano` ne ricava un passo di -5 minuti e nessuna ora risulta
  completa.
- DWD: la pioggia dello slot dell'emissione (00 UTC) mancava sempre il giorno della previsione,
  per tutte le 734 stazioni con pioggia: gli orari `recent` finiscono alle 23 del giorno prima e i
  10 minuti `now` partono dalle 00, quindi l'ora 23-00 non e' mai completa.
- Insieme al buco GeoSphere del 26/11-02/12, le previsioni calcolate in giornata avevano la pioggia
  di ~580 stazioni su 1470 nell'ultimo slot (324 il 02/12), contro ~93% in validazione.

Corretti il 02/12 senza toccare `src/dwf` (`90c8138`): righe di Bolzano in ordine di tempo, ora
23-00 DWD dai 10 minuti `recent`. Dopo il riempimento dello store recente l'ultimo slot ha la
pioggia di 1357 stazioni su 1470 e Bolzano torna a 48 stazioni per slot. Sulla previsione della
finale del 02/12 00 (giornata asciutta) gli ingressi completi cambiano t2m nel cerchio delle
Dolomiti di 0,02-0,04 °C in media e quasi nulla la pioggia; spegnendo tutte le stazioni il t2m
cambia di 0,13-0,27 °C (massimo 0,54) e le probabilita' di pioggia entro 0,005: il modello le usa,
ma poco. Il solo guadagno significativo di questa prova, la pioggia nelle Dolomiti, viene proprio
dalla pioggia delle stazioni: le emissioni dal 21/11 al 02/12 l'hanno avuta solo in parte.
