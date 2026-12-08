# Prova in quota a 5 giorni (A19): vento e umidita' a 850 e 700 hPa, esito (10/11/2026)

**Ricetta.** La satellite a 5 giorni (`h_6h_5g_sat40`, ricetta di riferimento) con cinque campi in
quota in piu' fra gli ingressi: u e v a 850 e 700 hPa, q a 850 hPa (ERA5 da
`era5_slots_g_6h_quota.zarr`; in P le analisi IFS con la correzione `correzione_ifs_era5_quota.npz`).
Config `h_6h_5g_sat_quota40` (impronta e0a0a74ce792), 687 canali contro 567, 10,21 M parametri
contro 9,57 M, fold 94, seme 1234, 40 epoche.

**Addestramento.** Dall'08/11 alle 21:09 al 10/11 mattina, 40 epoche senza interruzioni, ~52 min a
epoca in media (47-80 min). Migliore all'epoca 38 con validazione 2,3759 contro 2,4060 della
satellite (-1,25%, stessa perdita e stesse 200 finestre); l'ultima, 2,3761, non risale.

**Valutazione con ingressi IFS (decide).** 200 finestre di validazione in 10 blocchi da 5 giorni,
1000 ripetizioni, variazione della quota contro la satellite con IC 95% (negativa = meglio):

| Metrica | Dominio | Dolomiti intere |
|---|---|---|
| MAE di t2m | -0,07% [-0,94; +0,80] | +0,52% [-0,95; +2,20] |
| MAE della frazione di neve | +0,76% [-0,15; +1,71] | -1,19% [-3,16; +0,70] |
| Brier dell'occorrenza di pioggia | -0,02% [-0,35; +0,34] | -0,33% [-2,13; +1,88] |
| MAE della quantita' di pioggia | **-0,19% [-0,29; -0,10]** | -0,03% [-0,70; +0,61] |
| MAE di tcc | -0,01% [-0,28; +0,25] | +0,84% [-0,26; +1,90] |
| MAE del vento | **-0,97% [-1,65; -0,35]** | -0,07% [-0,90; +0,83] |

- Dolomiti sopra 1700 m: frazione di neve +3,82% [-2,42; +11,04], t2m -1,11% [-2,83; +0,75], vento
  -1,41% [-2,56; -0,05].
- Teste per soglia (Brier) sul dominio, giorno 1: 1 mm -1,2% [-2,3; -0,0], 10 mm -2,7% [-3,8; -1,5],
  20 mm -4,3% [-5,5; -2,6]; giorni 2-5 con intervallo che contiene lo zero. Dolomiti intere: 10 mm
  al giorno 2 -3,2% [-9,8; -0,2], il resto con intervallo che contiene lo zero. Peggio in modo
  significativo solo due fasce, 20 mm al giorno 3 (700-1200 m +3,6%, 1200-1700 m +2,3%).
- Con ingressi ERA5 (controllo) lo stesso quadro (vento sul dominio -1,11% [-1,88; -0,42], pioggia
  -0,19%, Dolomiti neve -1,38% [-3,25; +0,25]) con un'eccezione: frazione di neve sul dominio
  **+1,00% [+0,07; +1,93]**, appena significativa.

**Esito: la prova in quota vince** con la regola del 02/11 (punto 2): due metriche migliorano con
intervallo che esclude lo zero, nessuna secondaria peggiora oltre l'1% (la peggiore e' tcc nelle
Dolomiti, +0,84%), la neve non peggiora in modo significativo con gli ingressi IFS. Il guadagno e'
piccolo e sta sul dominio (vento, pioggia, teste neve al giorno 1); nelle Dolomiti nulla di
significativo, con la neve in calo con entrambi gli ingressi. Il controllo ERA5 segnala la neve sul
dominio (+1,0%) nella stessa direzione degli ingressi IFS (+0,8%): la regola non ne fa un veto. Con un
solo seme il rumore fra corse non e' misurato: lo misura la replica (A21.1).

**Ricetta della replica e della finale: la quota** (regola del 02/11; l'autore il 10/11 preferisce
piu' ingressi). Costo in P: cinque campi IFS in piu' ogni giorno (`scarica_campi_quota_ifs.py
--incrementale` in `giornata_p.ps1`) e la correzione `_quota`; l'archivio dei campi in quota e' fermo
al 03/11 18 UTC e si recupera dal mirror AWS, dal piu' recente.
