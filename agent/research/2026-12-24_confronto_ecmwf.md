# Confronto con ECMWF: IFS HRES come base, AIFS Single come bersaglio (24/12/2026)

**Decisione dell'autore (23/12, D49).** A fine addestramento A27 si misura anche contro ECMWF, da 1 a 5
giorni: la base e' IFS HRES, il modello fisico; il bersaglio da battere e' AIFS Single, il loro modello AI
deterministico. Le loro previsioni restano un riferimento e non entrano mai in H (D17).

**Esito finora.** Gli script sono pronti e provati su corse vere; la parte che fa prevedere A27 e' provata
solo con una rete finta di errore noto. AIFS batte IFS di circa un quarto sulla temperatura. A27, all'epoca
23, e' lontana da entrambi sulla griglia.

## Quanto e' alta l'asticella

Inverno, 11 partenze delle 00 UTC dal 06/02 al 28/03/2026 (una ogni 5 giorni, nel periodo di validazione di
A27), media dei giorni 1-5:

| Misura | IFS HRES (base) | AIFS Single (bersaglio) | AIFS contro IFS |
|---|---:|---:|---:|
| Temperatura alle 1501 stazioni, MAE | 1,96 C | 1,52 C | -22,5% [-31,5; -12,4] |
| Temperatura alle ARPAV, MAE | 2,13 C | 1,54 C | -27,9% [-38,9; -14,9] |
| Temperatura entro 10 km da PDI, MAE | 3,01 C | 1,93 C | -36,0% [-46,0; -24,0] |
| Temperatura contro ERA5, MAE | 1,12 C | 0,83 C | -25,8% [-31,5; -19,6] |
| Temperatura contro l'analisi IFS, MAE | 0,84 C | 0,88 C | +5,6% [+0,5; +10,9] |
| Vento contro ERA5, MAE | 1,14 m/s | 0,91 m/s | -20,1% [-22,5; -17,6] |
| Nuvole contro ERA5, MAE | 18,6 punti | 15,1 punti | -18,8% [-19,7; -17,8] |
| Pioggia si' o no in 6 ore contro ERA5, Brier | 0,136 | 0,128 | -6,1% [-9,5; -2,5] |

Contro l'analisi IFS il vantaggio di AIFS sulla temperatura sparisce: li' IFS parte dal proprio stato, e
AIFS paga un'orografia diversa (102 m in media nel riquadro delle Dolomiti). Contro ERA5 succede il
contrario: l'orografia di IFS ne dista 115 m, quella di AIFS 56. Alle stazioni, dove ogni modello si riporta
alla quota giusta, AIFS vince.

**Il test** (80 partenze, 15/04-03/07/2026): misurate 68 corse su 160, quelle fino al 17/05 e quelle del
01/06. Lo scarico si e' fermato il 24/12 alle 17:48 perche' accanto ad A27 la RAM non basta. Si riprende
rilanciando: ne restano 92, circa 55 minuti ai 34 s l'una misurati finora.

## Dove sta A27 oggi

Metriche di validazione dell'epoca 23 (200 finestre, tutte e quattro le ore di partenza, stesso periodo),
con le stesse definizioni: tutte le celle, tutte le scadenze, contro ERA5.

| Misura | A27, epoca 23 | contro IFS | contro AIFS |
|---|---:|---:|---:|
| Temperatura, MAE | 1,58 C | +42% | +91% |
| Vento, MAE | 2,30 m/s | +101% | +152% |
| Nuvole, MAE | 22,4 punti | +20% | +48% |
| Pioggia si' o no in 6 ore, Brier | 0,128 | -6% | pari |

I campioni non sono gli stessi (200 finestre contro 11), quindi vale l'ordine di grandezza. In media sui 5
giorni A27 sbaglia la temperatura piu' di quanto IFS sbagli al quinto (1,43 C); le ultime epoche la
migliorano di circa 0,01 C l'una. Sulla pioggia si' o no A27 da' una probabilita' e IFS e AIFS un si' o un
no: il Brier la avvantaggia per costruzione.

Per battere AIFS in montagna la strada con piu' prove e' un'altra: la correzione locale sopra le previsioni
IFS (D40) aveva abbassato l'errore di temperatura del 34,5% alle 382 stazioni delle Dolomiti. Lo stesso
sopra AIFS non e' mai stato provato, ed e' fuori da H "puro".

## Come si misura

- **Stessi T0, stessa griglia, stesse formule** (`src/dwf/confronto_ecmwf.py`): una sola catena di conti per
  IFS, AIFS e la nostra rete. Griglia a 0,25 gradi del dominio H, scadenze da +6 a +120 ore.
- **Tre giudici**, perche' nessuno e' neutrale su tutto: le stazioni (1501, temperatura e pioggia); ERA5, che
  favorisce la nostra rete e AIFS, addestrate li' sopra; l'analisi IFS, che favorisce ECMWF. Un vantaggio e'
  solido se regge con tutti.
- **Alle stazioni** ogni modello si interpola e si porta dalla quota della *sua* orografia a quella della
  stazione, 0,56 C ogni 100 m; la temperatura vera e' quella all'istante della scadenza (D43).
- **Intervalli** al 95% jackknife-t appaiati, blocchi di 10 giorni (D44): "meglio" o "peggio" solo se non
  toccano lo zero.
- **Dettaglio spaziale** accanto agli errori: un campo piu' liscio del vero abbassa MAE e RMSE senza essere
  migliore. Quello di AIFS vale 0,92 volte quello di ERA5 per la temperatura e 0,88 per il vento.
- Il rapporto separa le corse con le **ultime versioni**: il 13/05/2026 cambiano insieme IFS (49r1 -> 50r1) e
  AIFS (1.1 -> 2.0), lette dai GRIB.

## Come si lancia a fine corsa

Tutto ad addestramento fermo: la rete su CPU ha preso 6-8 GB di RAM nella misura del 19/12, e accanto ad A27
non c'e' posto nemmeno per gli scarichi.

```
python scripts/scarica_confronto_ecmwf.py
python scripts/costruisci_ifs_globale.py --da 2026-04-10T00 --fino 2026-07-03T00
python scripts/stima_correzione_mensile.py --config configs/h_6h_5g_globale_crps.yaml
    --escludi 2026-04-10 2026-07-08 --uscita datasets/correzione_ifs_era5_mensile_senza_test.npz
python scripts/confronta_ecmwf.py --config configs/h_6h_5g_globale_crps.yaml --nome A27
```

I primi tre preparano i dati, una volta sola. L'ultimo scrive `rapporto.md` e `rapporto.csv` accanto ai pesi,
in `confronto_ecmwf_ifs_test/`; se si interrompe riprende dalle corse gia' fatte. Prima del test conviene una
prova con `--split val`, che usa le 11 partenze invernali.

## Limiti da dichiarare

- Il test e' solo primavera-estate, e 8 blocchi sono sotto i 10 che il progetto considera decisivi (D44).
- Le stazioni sono anche ingressi di A27, fino al T0: giudice neutrale fra i modelli, non estraneo.
- L'aumento dei dati di A27 usa le differenze IFS - ERA5 fino al 31/07/2026, mesi del test compresi. Non
  contengono il tempo di quei giorni, solo lo scarto fra le due analisi: sulla correzione mensile della
  temperatura spostano 0,06 C in media su 0,42. Gli ingressi del test usano la correzione stimata senza quel
  periodo; l'addestramento no.
- Sulla griglia la differenza di orografia non si corregge: contro ERA5 la paga soprattutto IFS, contro
  l'analisi IFS la pagano AIFS e A27.
- L'avversario giusto per le probabilita' sarebbe AIFS ENS (51 membri): non e' nel confronto.

## Che cosa dicono ECMWF e la letteratura

- AIFS Single fa errori piu' bassi di IFS del 5-15% a medio termine, circa il 10% sulla pioggia
  ([Newsletter 187](https://www.ecmwf.int/en/newsletter/187/news/forecast-performance-2025)); la differenza
  di temperatura alle nostre stazioni e' maggiore, su un'area diversa e poche partenze.
- Nelle zone di orografia complessa, a 5 giorni in inverno, AIFS va invece peggio
  ([UEF 2026](https://events.ecmwf.int/event/524/contributions/6111/attachments/3689/6234/UEF2026_ECMWF%20updates.pdf)):
  nel nostro campione non si vede.
- MAE e RMSE possono favorire i modelli AI, che lisciano i campi; serve la doppia verita'
  ([arXiv 2506.03744](https://arxiv.org/html/2506.03744v1)).
- AIFS 2.0 e' addestrata su ERA5 1979-2022 e rifinita su analisi 2018-2024
  ([scheda](https://huggingface.co/ecmwf/aifs-single-2.0)): nessuna sovrapposizione col test.
