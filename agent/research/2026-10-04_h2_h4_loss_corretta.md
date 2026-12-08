# H2 e H4 con loss corretta (XPU)

## Ricetta

`configs/h_2_loss_corretta.yaml` e `configs/h_4_loss_corretta.yaml`: identiche a H2 e
H4 storiche tranne le cartelle di output; `masked_mean` corretta il 02/10 (commit
03ce409). Fold 94, seed 1234, 40 epoche, coseno. Entrambe su XPU in parallelo, 4 worker
ciascuna; epoca 0 da avvio pulito, poi `--resume` (H2 dall'epoca 2, H4 dall'epoca 1,
dopo l'esaurimento di memoria con 8+8 worker). Il campionatore riparte dal seme a ogni
ripresa: stesso effetto su entrambe.

## Risultati finali (epoca 39, migliore per entrambe)

| Metrica | H2 | H4 (EMA) | H4 storica (loss vecchia) |
|---|---:|---:|---:|
| val_loss | 1,3306 | **1,3245** | non confrontabile |
| t2m MAE (C) | 1,069 | **1,066** | 1,070 |
| tcc MAE (pp) | 21,31 | **21,25** | 21,34 |
| vento MAE (m/s) | 1,612 | 1,605 | 1,604 |
| tp Brier | 0,0855 | 0,0855 | 0,0868 |
| tp MAE bagnato (mm) | 0,2590 | 0,2590 | 0,2650 |
| sf frazione MAE | 0,0778 | **0,0776** | 0,0841 |

H4 sceglie i pesi EMA all'epoca 39.

## Lettura

- **Loss corretta:** rispetto a H4 storica, pioggia e neve migliorano (Brier -1,5%,
  MAE bagnato -2,3%, frazione neve -7,7%) senza regressioni su t2m, nuvole e vento.
  Vantaggio stabile dall'epoca 2.
- **EMA:** a fine corsa vantaggio piccolo ma su tutte le metriche tranne pioggia, pari
  (val -0,0061, cioe' -0,46%; t2m -0,003 C). A meta' corsa e' ampio (epoca 23: t2m
  -0,030 C, val -6%): l'EMA accelera la convergenza. Con la loss vecchia il guadagno
  finale (-0,102) era gonfiato dai termini gaussiani x9, come previsto.
- **Riferimento per le prove successive:** H4 con loss corretta.

## Costo

In parallelo 2.130-3.460 s per epoca ciascuna (escluse due epoche anomale da circa
14.300 s, H4 epoca 27 e H2 epoca 31, probabilmente sospensioni o paginazione), contro
3.300-5.800 s di H2 storica da sola su CPU. Memoria impegnata fino a 79/85 GB con 4+4
worker: e' il limite pratico del parallelo.

## Limiti

Singolo seme; riprese con ordine dei campioni ripetuto; scelta del checkpoint sulla
validazione. Differenze finali H2/H4 entro la variabilita' attesa fra semi: il valore
dell'EMA qui e' soprattutto la convergenza piu' rapida a costo nullo.
