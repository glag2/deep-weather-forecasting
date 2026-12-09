# H5: preparazione embedding per variabile

## Ipotesi e ricetta

Confrontare il solo embedding per variabile con H1 (nessun mixer) e H2 (solo mixer).
Config: `configs/h_5_embedding.yaml`; output: `models/h_5_embedding/fold_94`.
Mixer, EMA, rumore e rifinitura spenti. Stesso dataset, fold 94, seed 1234, 40 epoche,
1024 campioni/epoca, batch 1, loss e nove scadenze di H1. Nessuna correzione alla loss.
Il parser conferma che rispetto a H1 cambiano solo embedding e due percorsi di output.

## Implementazione e verifiche

Riutilizzato `_VariableEmbedding` in `src/dwf/models/window_gist/rete.py`, senza
cambiarne l'algoritmo. Collegato il flag da `ModelConfig` a `build_network`.
`provenienza.py` omette il nuovo campo dall'impronta quando spento; quando acceso lo
include. H2 e H4 mantengono le impronte dei loro snapshot. H1 aveva gia' un mismatch
per il rinomina atlas/window_gist e relativi alias; non modificato in questo task.

- Test rete e provenienza: 33 passati. Lint dei quattro file Python toccati: pulito.
- Prova sintetica full-grid 261x401, batch 1, channels-last, 406 ingressi e 99 uscite:
  forward/backward/AdamW con gradienti finiti; tutte le 45 proiezioni ricevono gradiente.
- Parametri: H5 7.437.488, H2 7.480.852. Nessun dato meteorologico letto per lo smoke.

Comandi di verifica (dalla radice, interprete `.venv-local/Scripts/python.exe`):

```powershell
& .\.venv-local\Scripts\python.exe -m pytest tests/test_window_gist_rete.py tests/test_provenienza.py -q
& .\.venv-local\Scripts\python.exe -m ruff check src/dwf/config.py src/dwf/train.py src/dwf/provenienza.py tests/test_window_gist_rete.py
```

## Costo esplorativo, non benchmark conclusivo

Protocollo eseguito nella sessione: torch a 4 thread, seed 1328, rete costruita dai
due YAML con `build_network`, input e target normali casuali, loss MSE sintetica,
AdamW lr 0,0003, tre passi forward/backward/update cronometrati con `perf_counter`;
primo passo warmup, nessuna lettura Zarr o validazione. H2 misurata prima di H5.

| Modello | Passi in secondi (primo warmup) |
|---|---|
| H2 | 6,022; 6,146; 6,626 |
| H5 | 9,258; 11,274; 11,852 |

Circa +81% sulla media dei soli due passi dopo warmup: pochi campioni e condizioni
non stabilizzate, non una previsione della durata d'epoca a 16 thread. Nessuna misura
del picco RAM; il successo dello smoke non certifica il margine nel training reale.
Il costo e' un rischio concreto da comunicare prima di una corsa lunga.

## Esito e avvio

H5 tecnicamente pronta, nessun training avviato e nessuna qualita' misurata. Non
interpretare lo smoke MSE come test della loss meteo o della bontà delle previsioni.
Non viene creato un checkpoint di prova nella destinazione della corsa.

```powershell
Set-Location "<cartella del repo>"; & .\.venv-local\Scripts\python.exe -u .\scripts\train_model.py --config .\configs\h_5_embedding.yaml --fold 94
```

Avvio da zero, senza `--resume`. `train_model.py` registra comando, stato Git, log e
snapshot del codice in `registro/`; usare questi artefatti, dato il worktree sporco.
Nessun commit o push eseguito. A training concluso/interrotto produrre il report esito.