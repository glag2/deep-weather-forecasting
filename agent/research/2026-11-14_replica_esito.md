# Replica della prova in quota (A21.1): rumore fra corse, esito (14/11/2026)

**Ricetta.** `h_6h_5g_sat_quota40` con il seme 4321 invece di 1234 (inizializzazione della rete e
ordine delle finestre), unica differenza oltre alle cartelle: config
`h_6h_5g_sat_quota40_replica`, 687 canali, 10,21 M parametri, fold 94, 40 epoche, pazienza 12.

**Addestramento.** Dal 10/11 10:47 al 12/11 08:35. Due riprese utili dopo cadute per memoria (da
epoca 8 e da epoca 22); l'11/11 cinque tentativi falliti all'epoca 22, la coda si arrende alle
16:34 e `scambio_replica.ps1` la riparte alle 20:04. La ripresa fa avanzare il campionatore
(40e30c2, 23/10): dopo una ripresa le epoche vedono finestre nuove, la replica e' pulita. Migliore
all'epoca 39: validazione 2,3916 contro 2,3759 della quota (+0,66%) e 2,4060 della satellite
(-0,60%).

**Rumore fra semi: replica contro quota, ingressi IFS** (200 finestre, 10 blocchi da 5 giorni,
1000 ripetizioni; negativa = replica meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | +0,05% [-0,53; +0,75] | +0,19% [-1,47; +1,97] |
| MAE della frazione di neve | -1,08% [-2,74; +0,34] | -1,72% [-4,49; +0,88] |
| Brier dell'occorrenza di pioggia | -0,01% [-0,50; +0,35] | -0,19% [-2,26; +1,87] |
| MAE della quantita' di pioggia | -0,03% [-0,18; +0,11] | -0,38% [-1,10; +0,20] |
| MAE di tcc | +0,04% [-0,16; +0,23] | +0,34% [-1,07; +1,77] |
| MAE del vento | +0,48% [-0,04; +1,09] | -0,39% [-1,12; +0,18] |

- Sui gruppi interi nessuna differenza significativa, con IFS e con ERA5: la regola del 02/11, che
  giudica dominio e Dolomiti intere, non scatta sul solo rumore. La soglia dell'1% sulle secondarie
  pero' sta sotto il rumore della neve nelle Dolomiti (-1,72% con IFS, -1,78% con ERA5).
- Nelle fasce di quota il rumore esce dall'intervallo: 7 caselle su 60 significative con IFS
  (attese ~3), per esempio neve Dolomiti 1200-1700 m -3,29% [-5,74; -1,01] e tcc sopra 1700 m
  +0,85% [+0,09; +1,62]. Teste per soglia Dolomiti sopra 1700 m, 20 mm: g1 -10,8%, g2 +4,9%,
  entrambe significative. Il bootstrap misura il campionamento delle finestre, non il seme:
  differenze di questa taglia nelle fasce e nelle teste non sono effetti.
- Pesi mediati sulle epoche 35-39 contro i migliori (ERA5): su dominio e Dolomiti intere
  differenze entro lo 0,4%, quasi tutte a sfavore della media, per entrambi i semi: a fine coseno
  la media delle epoche non aggiunge nulla.

**La quota contro la satellite con due semi** (ingressi ERA5, valutazioni salvate riusate il 14/11;
con IFS la cache non vale piu' perche' lo store IFS e' cresciuto):

| Metrica, dominio | quota (seme 1234) | replica (seme 4321) |
|---|---|---|
| MAE del vento | -1,11% [-1,88; -0,42] | -0,64% [-1,46; +0,23] |
| MAE della quantita' di pioggia | -0,19% [-0,30; -0,08] | -0,25% [-0,37; -0,13] |
| MAE della frazione di neve | +1,00% [+0,07; +1,93] | -0,18% [-1,48; +1,42] |
| Brier 20 mm al giorno 1 | -4,1% [-5,6; -2,1] | -4,2% [-6,1; -2,4] |
| Brier 10 mm al giorno 1 | -1,4% [-2,6; -0,2] | -2,9% [-4,7; -1,1] |

**Esito.** Il rumore fra semi vale ~0,7% sulla validazione e ~0,5% sul vento del dominio; nelle
fasce e nelle teste per soglia arriva a qualche punto con intervalli che escludono lo zero. Il
vantaggio della quota sulla satellite si ripete con il secondo seme (pioggia e teste al giorno 1
significative con entrambi, vento nella stessa direzione), piu' piccolo di quanto diceva il primo
(-0,60% contro -1,25% sulla validazione). Il peggioramento della neve sul dominio con ERA5 (+1,00%)
non si ripete (-0,18%): era rumore. **La ricetta resta la quota.** Per i prossimi giudizi: una
differenza sotto ~0,7% di validazione, o nelle sole fasce, non distingue due ricette con un seme.
