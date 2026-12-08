# Neve fresca a 24 h: perche' la baseline non vede 10 e 20 mm e come si risolve (11/10)

Modello: `h_6h_base` (H9 + sole, accumuli a 6 h, senza `tp`/`sf` in ingresso), fold 94,
211 finestre di validazione (01/02-02/04/2026), verita' ERA5. Misura con
`scripts/valuta_per_quota.py` (contingenze salvate in `valutazione_quota_val.npz`, chiave
`neve24`). SWE fresca a 24 h = somma di 4 slot da 6 h (+6...+24 h e +30...+48 h); conteggi
per cella-giorno.

## Misura

Decodifica "attesa" = probabilita' di precipitazione x quantita' condizionata x frazione di
neve (come `dwf.predict`); "p>=0,5" = quantita' x frazione dove la probabilita' e' almeno 0,5;
"persistenza" = neve delle ultime 24 h dell'ingresso.

| Gruppo | Soglia | Eventi | POD attesa | FAR | Bias | SEDI | SEDI persistenza |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dolomiti, tutte | 1 mm | 15.403 | 0,751 | 0,234 | 0,98 | 0,839 | 0,542 |
| Dolomiti, tutte | 10 mm | 2.974 | 0,195 | 0,214 | 0,25 | 0,583 | 0,218 |
| Dolomiti, tutte | 20 mm | 432 | 0,002 | 0,000 | 0,00 | n.d. | n.d. |
| Dolomiti, >1700 m | 10 mm | 764 | 0,195 | 0,203 | 0,24 | 0,560 | 0,097 |
| Dominio, >1700 m | 10 mm | 26.815 | 0,246 | 0,204 | 0,31 | 0,659 | 0,398 |
| Dominio, >1700 m | 20 mm | 6.439 | 0,110 | 0,253 | 0,15 | 0,593 | 0,325 |

La decodifica p>=0,5 alza appena la POD (Dolomiti 10 mm: 0,209). A 1 mm il modello e' buono e
batte la persistenza ovunque; a 10 mm prevede un quarto degli eventi (bias 0,25) ma quando li
prevede ha ragione (FAR ~0,2); a 20 mm sulle Dolomiti non li prevede mai.

## Diagnosi

Il difetto non e' nella fase (la frazione di neve ha bias +0,025 sulle Dolomiti e MAE 0,111)
ma nella **quantita'**, per quattro motivi che si sommano:

1. **La testa della quantita' stima un valore centrale.** `hurdle_amount_loss`
   (`src/dwf/models/losses.py`) e' una Huber sul valore normalizzato con `log1p`, solo dove
   piove: minimizzarla porta verso la mediana condizionata nello spazio logaritmico, che
   riportata in mm sta sotto la media e molto sotto le code.
2. **La decodifica attesa restringe ancora.** p x quantita' x frazione e' un valore atteso:
   con p = 0,7 e una quantita' gia' centrale, 24 h da 4 slot difficilmente superano 10 mm.
3. **Lisciatura.** Con una perdita puntuale la previsione migliore, se la posizione e'
   incerta, e' un campo piu' smussato (doppia penalizzazione). La perdita spettrale che la
   contrasta esiste (`spectral_amplitude_loss`) ma nella config ha peso 0,0.
4. **Eventi rari.** 432 celle-giorno sopra 20 mm sulle Dolomiti in tutta la validazione:
   pesano pochissimo nella perdita media.

Non e' un limite della verita' ERA5 (e' la stessa con cui si addestra) ne' della griglia:
ERA5 stesso contiene gli eventi da 10 e 20 mm che il modello non riproduce.

## Soluzione, in ordine

| # | Intervento | Cosa risolve | Costo | Criterio di adozione |
|---|---|---|---|---|
| S0 | **Soglie di decisione calibrate** sulla SWE attesa (frequency matching: la soglia del previsto che da' bias ~1), stimate sulla prima meta' della validazione e giudicate sulla seconda | misura subito quanta capacita' di ordinamento c'e' gia' (SEDI a bias ~1) | nessun riaddestramento | riferimento per S1, non prodotto finale |
| S1 | **Teste per soglia** (todo 7.1): per ogni cella e giorno +24/+48 h, logit di SWE >= 1/10/20 mm; bersaglio dalla somma `sf` ERA5 sugli slot di uscita; entropia incrociata con peso per le classi rare | probabilita' dirette e calibrabili degli eventi del contratto, senza passare dalla quantita' media | una corsa sulla XPU | POD/SEDI a 10 e 20 mm nettamente sopra la baseline, Brier e affidabilita' a posto, nessuna altra metrica peggiore > 1% |
| S2 | Quantita' distribuzionale (quantili con pinball o Bernoulli-gamma) al posto della Huber | mm credibili anche nelle code, per mostrare "quanta" neve | modifica di testa e perdita | errore sui giorni nevosi e copertura dei quantili |
| S3 | **IMERG in ingresso** (todo 4.2) | tempi e presenza della precipitazione dall'osservato: recupera il 3,1% perso togliendo `tp`/`sf` | download in corso, poi una corsa | neve Dolomiti almeno al livello della ricetta con pioggia ERA5 |
| S4 | Perdita spettrale > 0 o altri rimedi alla lisciatura (todo 7.4) | campi meno smussati, massimi piu' alti | una corsa | come S1 |
| S5 | Verifica contro neve misurata: neve fresca 6-6 UTC MeteoSvizzera (`hns000d0`), DWD (`NSH_TAG`), GeoSphere (`shneu_manu`), altezza neve Bolzano | il contratto si giudica sull'osservato; ERA5 smussa le precipitazioni orografiche | lettore e conversione cm -> mm (densita') o soglie in cm | scarto ERA5/stazioni documentato per quota |
| S6 | Orizzonte a 7 giorni (todo 9.1) | la SWE a 72 h oggi non si puo' calcolare (orizzonte 54 h) | una corsa piu' lunga | contratto completo |

Ordine scelto: S0 subito (costa minuti), S1 sulla XPU libera mentre IMERG si scarica, poi S3
con S1 se adottata, quindi S6. S2 e S4 sono alternative se S1 non basta. S5 corre in parallelo
perche' serve a tutti.
