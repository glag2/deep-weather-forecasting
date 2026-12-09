# A27 sulla iGPU Iris Xe (Tiger Lake) del portatile

## Cosa

Il portatile ha una Intel Iris Xe (Tiger Lake, Xe-LP, device 0x9A49, 80 EU, memoria condivisa),
non la Arc del Core Ultra di `2026-10-01_xpu_esito.md`. PyTorch XPU non la supporta
ufficialmente e la sua GPU non ha FP64 (`has_fp64` = 0). Con un livello esterno al codice di
addestramento A27 gira e il passo coincide con quello su CPU.

## Ambiente

- Driver grafico 32.0.101.7095: con quello del 2021 (Level Zero 1.2.3, senza `ze_intel_gpu`)
  `torch.xpu.is_available()` chiudeva il processo per access violation.
- `.venv-xpu`: `torch 2.13.0+xpu`, le altre dipendenze come `.venv`. Manifest e lockfile
  invariati.
- I kernel per questa GPU non sono precompilati (lista AOT di torch: mtl, mtl-h, bmg, dg2, arl-h,
  lnl-m, ptl): il primo lancio di ogni modulo li compila, circa 100 s ciascuno. Con
  `SYCL_CACHE_PERSISTENT=1` e `NEO_CACHE_DIR`/`SYCL_CACHE_DIR` su una cartella che resta (circa
  2 GB) i lanci successivi partono subito. Un passo "fermo" al primo avvio e' la compilazione,
  non un blocco.

## I due difetti e il ripiego

1. **Conversioni di tipo.** I kernel di cast (`_to_copy`, `pow`/`add` con cast) contengono FP64:
   il compilatore li marca e il lancio fallisce con `UR_RESULT_ERROR_INVALID_ARGUMENT`
   (pytorch #153996, chiuso "not planned"; torch-xpu-ops #5855). Non bastano
   `-ze-fp64-gen-emu` in `SYCL_PROGRAM_COMPILE_OPTIONS` ne' `OverrideDefaultFP64Settings=1`
   (che rende vero `has_fp64` ma non cambia l'esito); `igc64.dll` non contiene la chiave
   `EnableDPEmulation`, quindi una chiave di registro non serve.
2. **Kernel `_foreach_*`.** Risultati sbagliati senza errore (`_foreach_norm` fuori di un fattore
   2 o radice di 2) o `DEVICE_LOST` nel backward lungo.

`src/dwf/ripiego_xpu.py`: `RipiegoConversioni` (modo di dispatch) rifa' su CPU le operazioni che
il driver rifiuta e manda sempre su CPU le `_foreach_*`; `disattiva_foreach_xpu` fa usare a
ottimizzatori e `clip_grad_norm_` il percorso per singolo tensore, che resta sulla XPU. Nessuna
modifica a modello, dati o addestramento. Test: `tests/test_ripiego_xpu.py` (l'ultimo solo con
una XPU).

## Misure (09/12/2026, `scripts/misura_passo_igpu.py`, ingressi sintetici con le forme reali)

A27 (`configs/h_6h_5g_grezzi_globale.yaml`): 13.880.528 parametri, 760 canali, griglia 261 x 401,
INCA 172 x 203, 1470 stazioni, griglia globale 91 x 180, ottimizzatore cmuon.

| Misura | CPU (8 thread) | iGPU con ripiego |
|---|---:|---:|
| Passo di addestramento, mediana di 3 | 11,4 s | 7,6 s (7,1 s in una misura precedente) |
| Picco memoria del processo | 4,63 GiB | 9,3-9,9 GiB |
| Picco memoria XPU | - | 3,89 GiB |

Sincronizzare la XPU ogni N operazioni non serve dopo il ripiego delle `_foreach_*` e rallenta
(ogni 10: 8,4 s).

Equivalenza con la CPU, un passo in eval con pesi perturbati (`--confronta`): uscite con errore
relativo 1,3e-6, gradienti mediano 1,9e-6 e massimo 4,1e-6 su 88 tensori, norma dei gradienti
uguale alla settima cifra, aggiornamento dei pesi massimo 7,6e-5 (mediano 1,1e-5). Ripieghi in
quel passo: 63 chiamate, quasi tutte `_to_copy` e `pow`, piu' le `_foreach_*` prima di
`disattiva_foreach_xpu`.

## Non verificato

- Caricamento dei dati veri, loss vere, validazione ed EMA sulla iGPU: serve un confronto CPU /
  iGPU su dati reali prima di una corsa lunga.
- `scripts/train_model.py` non usa ancora il ripiego: va attivato (decisione da prendere).
- Memoria: il processo arriva a circa 10 GiB e il file di paging del portatile e' di 1,5 GB;
  addestramento e altri programmi pesanti insieme non ci stanno.
