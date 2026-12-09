# D41, WindowGist con INCA e le corse IFS a 1 km: esito del test unico (06/12/2026)

**Che cosa si e' provato.** D41 ([DECISIONS.md](../DECISIONS.md), D41) e' WindowGist con INCA piu'
la corsa IFS delle 00 UTC come ingressi a 1 km: t2m, u10, v10 e pioggia a 6 h alle 20 scadenze
(+6...+120 h), dal riquadro a 0,25 gradi ai pixel INCA, con un canale di disponibilita'. Parte
dall'epoca 52 della versione con INCA e addestra solo la parte INCA della rete; le uscite a 1 km sono
temperatura a 2 m, punto di rugiada e vento a 10 m (pioggia e neve in una v2). La rifinitura e'
finita il 06/12 alle 13:51 UTC con l'arresto anticipato dopo l'epoca 39; la migliore e' l'epoca 9
(perdita a 1 km di validazione 0,032603, pesi medi). La regola e' stata fissata il 03/12, prima di
ogni addestramento, e precisata prima di ogni risultato il 04/12, il 05/12, il 06/12 e la sera del
06/12 (testo intero in DECISIONS D41 e D44):

- **vince** se la variazione relativa del MAE di t2m sui giorni 1-5 (D41 / rivale - 1) ha il
  limite superiore dell'intervallo al 95% sotto lo zero contro **entrambi** i rivali, IFS al punto e
  la versione con INCA (epoca 52), su **entrambe** le verita', stazioni ARPAV e pixel INCA-v1:
  quattro condizioni;
- guardia vincolante (04/12): punto di rugiada e velocita' del vento ai pixel non oltre il 2% peggio
  della versione con INCA, in stima puntuale;
- intervalli jackknife-t a blocchi (D44, 05/12) di 10 giorni di T0, quindi 8 blocchi (decisione del
  05/12 notte, confermata il 06/12 dopo aver valutato i blocchi di 5 giorni);
- analisi IFS degli ingressi corrette con una ristima della correzione di P che lascia fuori tutto
  il blocco di test, e controllo con ingressi ERA5 sempre nella stessa esecuzione (05/12);
- verita' alle stazioni ARPAV: il valore all'istante dello slot, stimato dalle medie orarie come
  (m(t) + m(t + 1 h)) / 2; esito scritto prima di stampare i numeri (06/12);
- IFS al punto portato alla quota del punto dall'orografia di IFS invece che dalla z di ERA5 (06/12
  sera);
- i risultati per giorno, per fascia di quota e con ingressi ERA5 sono descrittivi e non cambiano
  l'esito.

**Come.** Una sola esecuzione, il 06/12 dalle 19:36:37 alle 19:58:30 UTC, sul commit `38fd619`,
subito dopo il ricongelamento di P delle 19:35 UTC, con `.venv-local`:
`scripts\valuta_corse_ifs.py --blocco test --test-unico --ingressi-era5`.

- Finestre: le 80 con T0 alle 00 UTC dal 15/04 al 03/07/2026, cioe' quelle del blocco di test del
  fold 94 (10/04-08/07/2026) con la corsa IFS del giorno, tutte coperte dalle analisi IFS; 8 blocchi
  da 10 giorni di T0.
- Verita': 67 stazioni ARPAV entro 1 km da un pixel INCA (31 sotto 1000 m, 25 fra 1000 e 1700 m, 11
  sopra 1700 m), indipendenti da INCA, con la t2m all'istante stimata come sopra (le reti dal pixel
  piu' vicino, portate alla quota della stazione come in `valuta_innesto.py`); i 172 x 203 pixel di
  INCA-v1 del riquadro (34.916 per scadenza).
- Rivali: IFS al punto, cioe' la corsa IFS delle 00 UTC dal riquadro a 0,25 gradi, bilineare, con
  -0,56 K ogni 100 m dalla quota della griglia, che e' l'orografia di IFS (geopotenziale al suolo
  diviso per 9,80665 della corsa del 15/04/2026 00 UTC, step 0;
  `datasets/orografia_ifs_0p25_dolomiti.npz`, sha256 `24456e3f...900e`); la versione con INCA
  all'epoca 52, con gli stessi ingressi tranne i canali delle corse IFS.
- Ingressi come in esercizio: analisi IFS di `era5_slots_ifs_oper_quota.zarr` corrette con
  `datasets/correzione_ifs_era5_senza_test_d41_quota.npz` (sha256 `3b2c88d4...a069`, stimata
  escludendo il 10/04-08/07/2026), INCA-v1 e stazioni fino a T0, corsa IFS delle 00 UTC.
- Controllo: le due reti con le analisi ERA5 al posto di quelle IFS; le corse IFS restano fra gli
  ingressi di D41, come nella rifinitura.
- 160 previsioni in 1.261 s, 1.313,8 s in tutto. Sotto: MAE in °C (vento in m/s), variazione
  negativa = D41 meglio, in grassetto gli intervalli al 95% che escludono lo zero.

**La regola** (MAE di t2m sui giorni 1-5, sulle coppie con tutte e tre le previsioni):

| Verita' | Coppie | D41 | IFS al punto | Versione con INCA | D41 contro IFS | D41 contro la versione con INCA |
|---|---|---|---|---|---|---|
| Stazioni ARPAV (67) | 106.440 | 1,866 | 1,800 | 2,051 | +3,7% [-7,8; +16,5]: non rispettata | **-9,0% [-13,2; -4,7]**: rispettata |
| Pixel INCA-v1 (172 x 203) | 55.865.600 | 1,672 | 1,843 | 1,873 | -9,3% [-23,2; +7,1]: non rispettata | **-10,8% [-14,3; -7,1]**: rispettata |

Guardia ai pixel, giorni 1-5: punto di rugiada 2,151 contro 2,250 della versione con INCA, **-4,4%
[-7,0; -1,7]**; velocita' del vento 1,239 contro 1,282, **-3,3% [-4,5; -2,2]**: rispettata per
entrambi. Il vento batte anche IFS (1,475): **-16,0% [-18,0; -13,9]** (descrittivo; l'archivio IFS
non ha il punto di rugiada).

**Esito: D41 NON VINCE.** Mancano le due condizioni contro IFS: il limite superiore e' +16,5% alle
stazioni ARPAV e +7,1% ai pixel INCA. Le due condizioni contro la versione con INCA e la guardia
passano. Riga dell'esito: "ESITO D41: NON VINCE (contro IFS alle stazioni ARPAV: limite superiore
+16.5%; contro IFS ai pixel INCA: limite superiore +7.1%)".

**Per giorno** (descrittivo; MAE di D41 / IFS / versione con INCA):

| Giorno | Stazioni | D41 contro IFS | D41 contro la versione con INCA | Pixel | D41 contro IFS | D41 contro la versione con INCA |
|---|---|---|---|---|---|---|
| 1 | 1,560 / 1,707 / 1,645 | -8,6% [-18,1; +2,0] | **-5,1% [-8,1; -2,1]** | 1,053 / 1,736 / 1,128 | **-39,3% [-50,3; -26,0]** | **-6,6% [-8,9; -4,2]** |
| 2 | 1,583 / 1,728 / 1,723 | -8,4% [-17,2; +1,4] | **-8,1% [-12,3; -3,7]** | 1,320 / 1,759 / 1,432 | **-24,9% [-36,6; -11,1]** | **-7,8% [-11,2; -4,3]** |
| 3 | 1,793 / 1,766 / 1,979 | +1,5% [-11,8; +16,9] | **-9,4% [-13,7; -4,8]** | 1,642 / 1,807 / 1,810 | -9,1% [-23,9; +8,5] | **-9,3% [-12,5; -5,9]** |
| 4 | 2,045 / 1,833 / 2,308 | +11,6% [-3,4; +28,9] | **-11,4% [-18,1; -4,1]** | 2,003 / 1,885 / 2,282 | +6,3% [-12,0; +28,2] | **-12,2% [-17,7; -6,4]** |
| 5 | 2,347 / 1,965 / 2,602 | **+19,4% [+6,6; +33,7]** | **-9,8% [-16,7; -2,4]** | 2,341 / 2,030 / 2,716 | +15,4% [-0,1; +33,2] | **-13,8% [-20,3; -6,7]** |

Ai pixel il punto di rugiada migliora sulla versione con INCA ogni giorno (da -3,4% al giorno 1 a
-5,2% al giorno 5; nei giorni 4 e 5 l'intervallo comprende lo zero), il vento pure (da -2,0% a
-4,3%, sempre fuori dallo zero); contro IFS il vento migliora del 23,6% al giorno 1 e dell'11,7% al
giorno 5.

**Per fascia di quota** (stazioni ARPAV, giorni 1-5, descrittivo):

| Fascia | Coppie | D41 | IFS | D41 contro IFS | Versione con INCA | D41 contro la versione con INCA |
|---|---|---|---|---|---|---|
| sotto 1000 m (31 stazioni) | 49.470 | 1,827 | 1,750 | +4,4% [-8,8; +19,5] | 2,019 | **-9,5% [-13,8; -5,1]** |
| 1000-1700 m (25) | 39.370 | 1,913 | 1,811 | +5,6% [-5,5; +18,0] | 2,094 | **-8,7% [-12,8; -4,3]** |
| sopra 1700 m (11) | 17.600 | 1,870 | 1,913 | -2,3% [-10,9; +7,2] | 2,045 | **-8,6% [-12,8; -4,1]** |

**Controllo con ingressi ERA5** (giorni 1-5, descrittivo; IFS e' la stessa del test):

| Verita' | D41 con ERA5 | IFS | D41 contro IFS | Versione con INCA con ERA5 | D41 contro la versione con INCA |
|---|---|---|---|---|---|
| Stazioni ARPAV | 1,858 | 1,800 | +3,2% [-7,7; +15,5] | 2,047 | **-9,2% [-13,5; -4,7]** |
| Pixel INCA-v1 | 1,662 | 1,843 | -9,8% [-22,8; +5,3] | 1,866 | **-10,9% [-14,6; -7,1]** |

Scarto medio (previsto - vero) della t2m sui giorni 1-5 con gli ingressi del test: alle stazioni
D41 +0,45 °C, IFS -0,28, versione con INCA +0,61; ai pixel -0,15, -0,85 e -0,08.

**Limiti.**

- 8 blocchi, sotto i 10 che il progetto considera sufficienti per una decisione ferma: limite
  dichiarato prima del test (D44). A 10 giorni la copertura simulata dell'intervallo al 95% e'
  circa del 92,5% alle stazioni e dell'83% ai pixel (D44): ai pixel gli intervalli possono essere
  troppo stretti.
- Un solo blocco di test, in primavera-estate (T0 15/04-03/07/2026): nessun inverno, la stagione in
  cui, nella prova a secco di febbraio (sotto), IFS sbagliava molto di piu'.
- La verita' alle stazioni e' una stima dell'istante dalle medie orarie ARPAV, non una misura
  istantanea.
- I pixel INCA sono anche il bersaglio dell'addestramento delle due reti: e' la verita' piu'
  favorevole a loro contro IFS; quella indipendente sono le stazioni ARPAV.
- IFS entra come prodotto al punto grezzo (bilineare e gradiente fisso, nessuna correzione
  statistica), come vuole il piano.
- Orografia di IFS: i byte del messaggio GRIB vengono dalla copia dei dati aperti ECMWF sul
  Planetary Computer, perche' il mirror AWS rispondeva 503, mentre il campo `url` del file
  dell'orografia e dell'esito riporta l'indirizzo AWS (rilievo r6-oro-01 del giro 6). Il contenuto
  e' fissato dagli sha256 del messaggio (`496975b7...7e4f`) e del file (`24456e3f...900e`),
  registrati in D41 prima del test.
- Un seme solo.

**Lettura.**

- Le corse IFS come ingressi a 1 km migliorano la versione con INCA in modo netto: -9,0% alle
  stazioni e -10,8% ai pixel sui giorni 1-5, con intervalli fuori dallo zero in ogni giorno e in
  ogni fascia di quota; migliorano anche punto di rugiada e vento. Con le analisi ERA5 al posto di
  quelle IFS il guadagno resta lo stesso (-9,2% e -10,9%): non dipende dalle analisi di partenza.
- Contro IFS l'esito cambia con la scadenza: D41 e' meglio nei giorni 1-2 (ai pixel -39,3% e
  -24,9%, intervalli fuori dallo zero; alle stazioni -8,6% e -8,4%, intervalli che comprendono lo
  zero) e peggio nei giorni 4-5 (al giorno 5 +19,4% [+6,6; +33,7] alle stazioni, +15,4% [-0,1;
  +33,2] ai pixel). Alle stazioni il suo errore cresce da 1,560 a 2,347 °C dal giorno 1 al giorno
  5, quello di IFS da 1,707 a 1,965. Sulla media dei giorni 1-5 vantaggio e svantaggio si
  compensano: +3,7% alle stazioni e -9,3% ai pixel, con intervalli larghi che comprendono lo zero.
  Per fascia di quota nessuna differenza con IFS esclude lo zero (D41 peggio in media sotto 1700 m,
  meglio sopra).
- Contrasto con la prova a secco sulla validazione (20 finestre con T0 dal 07 al 26/02/2026, 2
  blocchi; rifatta con l'orografia di IFS alle 18:48-18:55 UTC,
  `%TEMP%\dwf_bench\valuta_corse_ifs_val_20_orografia.log` e `esito_val.json`): li' IFS sbagliava
  molto di piu' (2,859 alle stazioni e 2,903 ai pixel, contro 1,978 e 1,524 di D41: -30,8% e
  -47,5%, con intervalli larghissimi) e aveva uno scarto freddo di -2,09 e -2,26 °C; nel test IFS
  sbaglia 1,800 e 1,843 con uno scarto di -0,28 e -0,85 °C, mentre D41 resta su valori vicini
  (1,866 e 1,672). Stagione diversa e 2 soli blocchi: la prova a secco non anticipava l'esito e non
  va generalizzata, come il test non dice come andrebbe d'inverno.

**Conseguenza.** Con la regola fissata prima, D41 non vince: le corse IFS come ingressi a 1 km
migliorano la versione con INCA ma non battono IFS. D41 resta un modello di ricerca, fuori da P,
come prevedeva il piano ("Not a P product", DECISIONS D41). P non cambia: resta congelato dalle
19:35 UTC del 06/12 (`38fd619`, 128 impronte) e conta dall'emissione delle 00 UTC del 07/12/2026 al
30/04/2027; il test legge i modelli e scrive solo in `datasets/valutazioni_corse_ifs/` e nel
registro, e alle 20:08 UTC `congela_p.py` dava ancora "128 invariate" (verifica del correttore
FIX7-OPS).

**Provenienza.**

- Esito: `datasets/valutazioni_corse_ifs/esito_test.json` (fuori da git), 40.496 byte, sha256
  `bef4ef753dc5341da7ee52c67d4add76ce1b90af27abb8a8ce4d959c7f754d04`, scritto una volta sola
  (apertura esclusiva) il 06/12/2026 alle 19:58:30 UTC.
- Codice: commit registrato nell'esito `38fd6196a7ef6a7078cd054df5496ed4ea345980` (`38fd619`,
  "Refreeze P after the fixes of 6 December"), branch `sposta-su-onedrive`. Albero pulito all'avvio
  (registro: "albero 0 file modificati"); alla scrittura dell'esito un file modificato
  (`albero_sporco` vero, `file_modificati` 1): `scripts/supervisore.ps1`, cambiato alle 19:55-19:56
  UTC dal correttore FIX7-OPS (quadro del supervisore, che il test non legge; committato poi in
  `f0961a3`).
- Script: `scripts/valuta_corse_ifs.py`, sha256
  `292f381f47d673c0ed61b08f36c218acf3eab0378f82fe4cf34e699125ab1d8d` (`sha256_script` dell'esito),
  lo stesso nello zip del codice dell'esecuzione e nel repository (ultimo commit che lo tocca:
  `7bf4aa6`).
- Registro dell'esecuzione (fuori da git): `registro/20261206_193630_62308_valuta_corse_ifs.log`
  (inizio 19:36:37, fine 19:58:30, 1.313,8 s, esito "riuscita"; `.venv-local`, Python 3.12.14,
  torch 2.13.0+cpu) e il codice in `registro/20261206_193630_62308_valuta_corse_ifs_codice.zip`
  (401 file, sha256 `e7684b756f0f65edd3639bdd03f9f6b153863e0854dd3276c4561830cb1fc2d7`); la stessa
  uscita in `%TEMP%\dwf_bench\valuta_corse_ifs_test_unico.log`.
- Modelli: D41 `models/h_6h_5g_innesto_corse_ifs/fold_94/best` (epoca 9, pesi medi, sha256
  `309d4c839f0b47751a0d1ccaac5c46ca75b475459d0b3e5de1003a6a54818ee9`); versione con INCA
  `models/h_6h_5g_innesto/fold_94` (epoca 52, sha256
  `26e008ecc7236f7e2d8589f8373dd7317fe3fa68b1791ce9efa28d2f6399b354`). Previsioni per finestra in
  `datasets/valutazioni_corse_ifs/cache/test_f7899a01f86bc5a1`.
