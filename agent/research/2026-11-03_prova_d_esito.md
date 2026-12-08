# Prova D (A15): weight decay 0,1 e rumore sugli ingressi dinamici, esito (03/11/2026)

**Ricetta.** T0 (`h_6h_prova_base40`) con weight decay 0,1 (T0: 1e-5) e rumore gaussiano 0,03
sui 333 canali dinamici di 547 (stato, tendenze, velocita' del vento). Config
`h_6h_prova_reg40` (impronta cfc82a101724), 7 giorni (28 slot), fold 94, seme 1234.

**Addestramento.** Dal 01/11 alle 12:18 al 03/11 alle 10:33, con molte riprese per memoria
esaurita (errore 1455) e nessuna epoca persa. Migliore all'epoca 31, come T0: validazione
2,9060 contro 2,9156 (-0,33%). Arresto anticipato alla 39.

| Epoca | 28 | 30 | 31 | 33 | 35 | 37 | 39 |
|---|---|---|---|---|---|---|---|
| T0 | 2,9249 | 2,9218 | 2,9156 | 2,9260 | 2,9232 | 2,9244 | 2,9282 |
| D | 2,9149 | 2,9117 | 2,9060 | 2,9150 | 2,9102 | 2,9126 | 2,9141 |

A pari epoca D sta sotto T0 dalla 28 in poi (-0,33...-0,48%; alla 22 erano pari). Il minimo
resta all'epoca 31; dopo, D risale meno (+0,28% contro +0,43% alla 39). La regolarizzazione
abbassa un poco la curva ma non sposta il minimo. All'epoca 31 il guadagno viene dalla
temperatura (MAE 1,760 contro 1,774 C, -0,8%); nuvole, vento, pioggia e frazione di neve sono
pari entro lo 0,2%.

**Valutazione con ingressi ERA5 (controllo).** 192 finestre di validazione, bootstrap a
blocchi di 5 giorni, variazione di D contro T0 con IC 95% (negativa = meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | -0,81% [-1,38; -0,18] | +1,23% [-0,41; +2,92] |
| MAE della frazione di neve | +0,28% [-0,38; +1,09] | **+3,96% [+0,70; +8,13]** |
| Brier dell'occorrenza di pioggia | +0,08% [-0,12; +0,26] | +0,11% [-1,86; +1,68] |
| MAE della quantita' di pioggia | +0,01% [-0,06; +0,09] | -0,22% [-1,14; +0,33] |
| MAE di tcc | +0,01% [-0,18; +0,20] | -0,06% [-0,99; +0,83] |
| MAE del vento | -0,09% [-0,97; +0,72] | -0,24% [-0,89; +0,62] |

- Neve nelle Dolomiti per scadenza: D e' meglio nelle prime 12 ore (-2,5% e -3,3%), pari al
  primo giorno e peggio dal secondo in poi (+3...+6%). Nelle fasce: 1200-1700 m +5,98%
  [+2,75; +10,08].
- Teste per soglia (Brier): Dolomiti 1 mm, giorno 3, +2,6% [+0,1; +5,4]; dominio 10 mm,
  giorno 1, +1,8% [+0,4; +2,9]; meglio solo a 20 mm sopra 1700 m, giorno 1 (-4,6%).
- Media dei pesi delle epoche (`media_pesi_epoche.py`): sul dominio t2m -0,57%, neve -0,84%,
  vento -1,21%, tutti con intervallo che esclude lo zero; nelle Dolomiti t2m +2,46%
  [+0,15; +4,94] e neve +4,07% [+0,06; +9,15].

**Valutazione con ingressi IFS (decide).** Stesse finestre e blocchi, ingressi delle analisi
IFS come in P:

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | -0,82% [-1,41; -0,21] | +1,10% [-0,22; +2,52] |
| MAE della frazione di neve | +0,20% [-0,47; +1,01] | **+4,05% [+0,82; +8,10]** |
| Brier dell'occorrenza di pioggia | +0,08% [-0,11; +0,25] | -0,19% [-2,15; +1,44] |
| MAE della quantita' di pioggia | +0,00% [-0,08; +0,08] | -0,25% [-1,18; +0,31] |
| MAE di tcc | -0,00% [-0,17; +0,15] | -0,20% [-1,07; +0,61] |
| MAE del vento | -0,13% [-0,95; +0,60] | -0,22% [-0,94; +0,66] |

- Fasce delle Dolomiti, frazione di neve: 1200-1700 m +6,05% [+2,88; +10,14]; sopra 1700 m
  +4,15% [-0,99; +9,67]. Sul dominio sopra 1700 m +2,19% [+0,64; +3,71], sotto 700 m -1,73%
  [-3,07; -0,49].
- Teste per soglia (Brier): dominio 10 mm, giorno 1, +1,3% [+0,2; +2,5]; Dolomiti 1200-1700 m
  1 mm, giorno 3, +3,6% [+0,3; +7,6]; nessun miglioramento con intervallo che esclude lo zero.
- Con ingressi ERA5 e IFS il quadro e' lo stesso: il risultato non dipende dagli ingressi.

**Verdetto (regola pre-registrata il 02/11): D respinta.**

- Migliora almeno una metrica con intervallo che esclude lo zero: si' (t2m sul dominio, -0,82%).
- Validazione sotto T0: si' (2,9060 contro 2,9156).
- La neve non peggiora in modo significativo: **no**, frazione di neve nelle Dolomiti +4,05%
  [+0,82; +8,10]. Anche per la sezione 5 del contratto una neve peggiore di oltre l'1% respinge.
- Nessuna secondaria oltre l'1%: no, t2m nelle Dolomiti +1,10% (intervallo che include lo zero).

Conseguenza (emendamento del 02/11 notte): niente finale a 5 giorni con la regolarizzazione di
D; la scelta resta fra la base e la prova satellite a 5 giorni. Ipotesi, non verificata: il
rumore di 0,03 deviazioni standard sugli ingressi dinamici insegna a ignorare piccole
differenze di temperatura, proprio quelle che separano neve e pioggia in quota.

**Per la domanda "come far imparare oltre l'epoca 21".** Il weight decay e il rumore
abbassano la curva di validazione dalla 25 in poi ma lasciano il minimo all'epoca 31: il
minimo segue il coseno e l'esposizione ai dati, non un sovradattamento che la regolarizzazione
ritarda. La leva resta l'orizzonte (5 giorni, in coda).

**Cautela.** Fra due corse con la stessa ricetta (finale e T0) le fasce di quota delle
Dolomiti cambiano fino al 13%: una parte delle differenze qui sopra puo' essere rumore fra
corse. Per questo la regola giudica le Dolomiti intere ed e' stata fissata prima dei risultati.
