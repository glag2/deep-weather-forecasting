# Prova delle stazioni come ingressi (A22): esito (14/11/2026)

**Ricetta.** La quota (`h_6h_5g_sat_quota40`) con temperatura e pioggia a 6 ore di 104 stazioni
(GeoSphere 8, Bolzano 21, MeteoSvizzera 24, DWD 51) in 66 celle, piu' la loro disponibilita': 84
canali in piu', 771 in tutto, 10,67 M parametri. Config `h_6h_5g_stazioni40`, stesso seme 1234,
fold 94, 40 epoche.

**Addestramento.** Dal 12/11 09:40 al 14/11 06:23 senza cadute (statistiche ricalcolate
all'avvio). Migliore all'epoca 38: validazione 2,4047 contro 2,3759 della quota (+1,21%) e 2,3916
della replica (+0,55%).

**Valutazione con ingressi IFS (decide): stazioni contro quota** (200 finestre, 10 blocchi da 5
giorni, 1000 ripetizioni; negativa = stazioni meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | +0,67% [-0,07; +1,43] | +1,14% [-0,20; +2,37] |
| MAE della frazione di neve | +0,73% [-0,36; +1,94] | +2,55% [-0,94; +5,92] |
| Brier dell'occorrenza di pioggia | +0,15% [-0,28; +0,68] | +0,74% [-1,09; +2,71] |
| MAE della quantita' di pioggia | +0,09% [-0,05; +0,27] | -0,14% [-0,75; +0,67] |
| MAE di tcc | +0,22% [-0,09; +0,49] | +0,59% [-0,78; +1,82] |
| MAE del vento | **+0,73% [+0,15; +1,43]** | -0,41% [-1,04; +0,27] |

- Fasce, peggio: t2m 700-1200 m +1,03% [+0,25; +1,83]; Dolomiti sopra 1700 m t2m +3,06% [+0,71;
  +5,28] e neve +3,76% [+0,70; +6,01]; Dolomiti sotto 700 m neve +8,57% [+2,07; +13,22]. Meglio:
  sopra 1700 m sul dominio Brier -1,20% [-1,63; -0,65] e pioggia -0,29%; tcc 1200-1700 m -0,61%.
- Teste per soglia: giorno 1 nella fascia di Vigo (Dolomiti 700-1200 m) 1 mm -4,7% [-10,1; -0,8];
  giorni 3-5 sul dominio peggio (1 mm g5 +1,9%, 10 mm g3 +1,8%, significative). Nella stessa casella
  di Vigo la replica differisce dalla quota di +3,9% (IFS) e +5,8% (ERA5): il guadagno e' della
  taglia del rumore fra semi.
- Con ingressi ERA5 (controllo) lo stesso quadro: vento sul dominio +0,76% [+0,19; +1,49];
  Dolomiti sopra 1700 m t2m +4,15% e neve +4,78%, significative; vento nelle Dolomiti -0,98%
  [-2,01; -0,07].
- Disponibilita' delle stazioni (frazione di celle-slot con t2m): 46% nel 2002-2004, 78-85% nel
  2008-2020, ~91% dal 2022 (pioggia 32%, 70-80%, ~85%). La rete le ha viste nella maggior parte
  dell'addestramento: la poca disponibilita' negli anni vecchi non spiega l'esito. Lettura
  plausibile, non verificata: le temperature delle stazioni sinottiche entrano gia' nelle analisi
  ERA5 e IFS a 2 m, quindi l'informazione nuova e' poca e locale.

**Esito: stazioni respinte** con la regola del 02/11 (punto 2): nessuna metrica migliora con
intervallo che esclude lo zero su dominio o Dolomiti intere; due secondarie peggiorano oltre l'1%
nelle Dolomiti (t2m +1,14%, neve +2,55%); il vento sul dominio peggiora in modo significativo. Sulla
validazione la differenza (+1,21%) e' circa il doppio del rumore fra semi (0,66%), e IFS ed ERA5
vanno nella stessa direzione. I guadagni locali (pioggia sopra 1700 m, giorno 1 a Vigo) sono della
taglia del rumore delle fasce misurato dalla replica (`2026-11-14_replica_esito.md`). **La finale
resta sulla quota senza stazioni**: `h_6h_5g_finale.yaml` non cambia e la verifica A10 in attesa
(`verifica_neve_dopo.ps1 -Dopo h_6h_5g_finale`) resta valida. Le stazioni restano per la verifica
descrittiva di P (decisione del 10/11); `giornata_p.ps1` le aggiorna solo per le config che le usano.

## Aggiunta del 14/11 pomeriggio: correzione e decisione dell'autore

**Correzione.** La frase "la rete le ha viste nella maggior parte dell'addestramento" vale per la
media delle celle, non per le Dolomiti. Controllo sugli slot d'ingresso del fold 94 (frazione di
celle-slot con t2m, addestramento contro validazione): Bolzano 0,18 contro 1,00 (dati dal
30/06/2021), MeteoSvizzera 0,86 contro 1,00, GeoSphere 0,92 contro 0,99, DWD 0,79 contro 0,85.
Le celle di Bolzano sono quelle delle Dolomiti: la validazione le ha accese sempre, l'addestramento
in meno di una finestra su cinque. Nelle stesse celle la media mescolava vette e fondovalle (fino a
2985 e 828 m in celle a 1600-1970 m), ridotte alla quota con -6,5 C/km proprio nelle inversioni di
febbraio-marzo della validazione. Allineamento e unita' sono corretti: pioggia correlata con ERA5
0,72-0,83 allo stesso slot (0,41-0,54 a uno slot di distanza), temperatura 0,92-0,99.

**Decisione dell'autore: le stazioni si tengono**, con due correzioni, nella finale da 200 epoche:
1. una stazione per cella e variabile, la piu' vicina alla quota ERA5 della cella fra quelle con un
   dato negli ultimi 30 giorni della propria rete (`una_per_cella`, store
   `stazioni_ingresso_una_6h.zarr`): 63 stazioni in 61 celle (5 delle 66 avevano solo stazioni
   chiuse, tutte DWD); in due celle temperatura e pioggia
   vengono da stazioni diverse perche' la piu' vicina alla quota non ha il pluviometro;
2. celle spente a caso nelle sole finestre di addestramento (`stazioni_spente_addestramento` 0,5:
   per finestra p uniforme in [0; 0,5], ogni cella spenta su tutta la finestra con probabilita' p),
   cosi' la disponibilita' non identifica l'epoca dei dati e la rete impara a fare a meno di una
   stazione.

Lo store della prova (`stazioni_ingresso_6h.zarr`, con la media) resta com'era: la prova si
ripete con la sua config. Copertura del nuovo store (addestramento contro validazione): Bolzano
0,18 contro 1,00, DWD 0,81 contro 0,97, GeoSphere 0,81 contro 0,99, MeteoSvizzera 0,65 contro 1,00;
le stazioni piu' vicine alla quota hanno spesso storie piu' corte.
