# Prova E a 5 giorni (A18): teste per soglia pesate e solo terra, esito (08/11/2026)

**Ricetta.** La satellite a 5 giorni (`h_6h_5g_sat40`, ricetta di riferimento) con le teste per
soglia della neve pesate H(p0)/H(pk) sulle frequenze di base del fold 94
(`soglie_24h_frequenze: [0.0634, 0.00422, 0.000779]`) e calcolate solo su terra
(`soglie_neve_solo_terra: true`). Config `h_6h_5g_sat_neve40`, fold 94, seme 1234, 40 epoche.

**Addestramento.** Dal 05/11 al 07/11 alle 19:27, tutte le 40 epoche (riprese dopo le cadute per
`PermissionError` del 05/11 senza epoche perse). Epoche normali di 42-48 min; la 22-24 sono durate
66, 170 e 90 min per la RAM piena del 06/11. La validazione di E non e' confrontabile con le altre:
la perdita ha pesi diversi.

**Valutazione con ingressi IFS (decide).** 200 finestre di validazione in 10 blocchi da 5 giorni,
1000 ripetizioni, variazione di E contro la satellite con IC 95% (negativa = meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | +0,91% [+0,24; +1,65] | **+2,18% [+1,21; +3,25]** |
| MAE della frazione di neve | +0,63% [-0,46; +1,73] | **+2,70% [+0,06; +4,98]** |
| Brier dell'occorrenza di pioggia | **+0,62% [+0,31; +0,90]** | +0,19% [-1,62; +2,32] |
| MAE della quantita' di pioggia | +0,11% [+0,01; +0,22] | -0,10% [-1,05; +0,68] |
| MAE di tcc | +0,23% [-0,09; +0,54] | +1,81% [+0,21; +3,48] |
| MAE del vento | +0,10% [-0,22; +0,45] | +1,04% [+0,42; +1,69] |

- Frazione di neve nelle Dolomiti sopra 1700 m: **+10,93% [+4,47; +18,78]**.
- Teste per soglia (Brier) sul dominio: peggio a ogni soglia e giorno (1 mm da +3,5% a +13,0%,
  10 mm da +12,1% a +19,9%, 20 mm da +16,7% a +32,6%). Nelle Dolomiti meglio solo 1 mm al
  giorno 1, -10,2% [-16,8; -3,8]; il resto con intervallo che contiene lo zero o peggio.
- Con ingressi ERA5 (controllo) il quadro e' lo stesso: Dolomiti neve +2,44% [+0,14; +4,47],
  sopra 1700 m +11,37% [+4,63; +18,99], t2m +1,99% [+0,65; +3,30].

**Esito: E respinta.** Peggiora proprio la neve nelle Dolomiti, che doveva migliorare, e le teste
per soglia sul dominio. La prova in quota (A19) parte senza le due righe di E.

**Base senza satelliti (rete di sicurezza in P).** `h_6h_5g_base40` contro la satellite, ingressi
IFS: Dolomiti t2m +2,02% [+0,10; +3,71], il resto con intervallo che contiene lo zero; la base
resta vicina alla satellite e va bene come modello di riserva.
