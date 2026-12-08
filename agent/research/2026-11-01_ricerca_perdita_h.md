# Ricerca del termine di perdita per la prova C (2026-11-01)

Generato da `scripts/ricerca_perdita.py`; i dati completi sono in `logs/ricerca_perdita_h.json`.

## Esito

**Nessun vincitore: la prova C non si fa** (loss fisica scartata con prova, ~30 h risparmiate).

Motivo: best improvement over control_a 0.251% (tendency_q030) does not exceed the threshold 0.713% (noise |a - b| / |a| 0.713%, floor 0.1%).

## Quote misurate a peso 1

| Termine | Quota del gradiente guida |
|---|---|
| `spectral` | 54.65% |
| `gradient` | 2.26% |
| `tendency` | 0.21% |
| `elevation_bias` | 11.98% |

## Epoca 40

Riferimento `control_a` (stesso seme e stessi dati dei candidati): 2.9531; rumore |a - b| / |a| 0.225%; soglia 0.225%.

| Corsa | Peso | Quota | Val senza termine | Miglioramento | Vincoli |
|---|---|---|---|---|---|
| `gradient_q030` | 13.26 | 30% | 2.9438 | +0.315% | wind_speed_mae_m_s +1.83% |
| `gradient_q010` | 4.421 | 10% | 2.9454 | +0.261% | ok |
| `control_b` | 0 | - | 2.9464 | +0.225% | ok |
| `tendency_q030` | 144.8 | 30% | 2.9464 | +0.225% | ok |
| `gradient_q003` | 1.326 | 3% | 2.9491 | +0.136% | ok |
| `tendency_q010` | 48.26 | 10% | 2.9506 | +0.084% | ok |
| `gradient_q100` | 44.21 | 100% | 2.9514 | +0.058% | wind_speed_mae_m_s +3.73%; tcc_mae_percentage_points +1.31%; sf_soglia_2 +1.32% |
| `elevation_bias_q030` | 2.503 | 30% | 2.9521 | +0.034% | ok |
| `tendency_q003` | 14.48 | 3% | 2.9523 | +0.027% | ok |
| `elevation_bias_q010` | 0.8344 | 10% | 2.9528 | +0.008% | ok |
| `elevation_bias_q003` | 0.2503 | 3% | 2.9530 | +0.002% | ok |
| `control_a` | 0 | - | 2.9531 | +0.000% | ok |
| `spectral_q003` | 0.0549 | 3% | 2.9553 | -0.076% | ok |
| `spectral_q010` | 0.183 | 10% | 2.9641 | -0.374% | ok |
| `spectral_q030` | 0.549 | 30% | 2.9939 | -1.383% | tcc_mae_percentage_points +1.60% |

## Epoca 42

Riferimento `control_a` (stesso seme e stessi dati dei candidati): 2.9478; rumore |a - b| / |a| 0.713%; soglia 0.713%.

| Corsa | Peso | Quota | Val senza termine | Miglioramento | Vincoli |
|---|---|---|---|---|---|
| `tendency_q030` | 144.8 | 30% | 2.9405 | +0.251% | ok |
| `gradient_q030` | 13.26 | 30% | 2.9418 | +0.207% | wind_speed_mae_m_s +1.98% |
| `gradient_q010` | 4.421 | 10% | 2.9420 | +0.200% | ok |
| `gradient_q003` | 1.326 | 3% | 2.9444 | +0.118% | ok |
| `tendency_q010` | 48.26 | 10% | 2.9445 | +0.113% | ok |
| `control_a` | 0 | - | 2.9478 | +0.000% | ok |
| `elevation_bias_q030` | 2.503 | 30% | 2.9500 | -0.074% | ok |
| `gradient_q100` | 44.21 | 100% | 2.9542 | -0.216% | wind_speed_mae_m_s +3.78%; tcc_mae_percentage_points +1.19% |
| `control_b` | 0 | - | 2.9689 | -0.713% | ok |

## Non portati al secondo giro

- `elevation_bias_q100`: does not fit in the time cap

## Finiti dopo il piano del secondo giro (`--riprova-fallite`)

- `spectral_q030`: -1.383% al primo giro, sotto il piu' debole degli entrati, scartato
- `tendency_q003`: +0.027% al primo giro, sotto il piu' debole degli entrati, scartato
- `tendency_q010`: +0.084% al primo giro, portato al secondo giro
- `tendency_q030`: +0.225% al primo giro, portato al secondo giro
- `elevation_bias_q003`: +0.002% al primo giro, sotto il piu' debole degli entrati, scartato

## Note

- Punteggio: perdita di validazione meno `peso x somma delle componenti del termine`, contro `control_a` (peso 0, stesso seme e stesso ordine dei dati di ogni candidato: confronto appaiato), in proporzione a |control_a|; `control_b` (seme + 1) stima solo il rumore |a - b| / |a|. Una metrica leggibile mancante blocca il candidato.
- A pari merito (entro 0,1%) vince la quota minore, poi il peso minore: i pesi di termini diversi non sono confrontabili, le quote si'.
- Ogni corsa estende T0 di una epoca (da 40), passo costante 3e-5, EMA spenta.
