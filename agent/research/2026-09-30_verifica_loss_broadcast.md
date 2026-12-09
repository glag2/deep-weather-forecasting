# Verifica rapida della loss: pesi spaziali e scadenze

Data: 30/09/2026. Domanda: la loss corrente rende interpretabili i confronti H?
Verifica locale su tensori sintetici, non training, non valutazione meteorologica.

## Risultato

- Configurazioni H1 (`h_lungo`), H2, H3 e H4: stessi `loss_weights`, `targets` e
  `windows`, verificati con `Config.load` nel parser del progetto.
- `CompositeLoss` con nove scadenze e pesi spaziali tutti uno non coincide con la
  versione senza pesi: gaussiane e occorrenza pioggia sono moltiplicate per nove;
  quantita' pioggia e frazione neve restano identiche. Gradienti finiti.
- Causa locale: `masked_mean` somma il numeratore dopo broadcasting ma divide per
  `mask.sum()` non espanso. `WeatherWindowDataset.__getitem__` fornisce pesi spaziali;
  `CompositeLoss.__call__` li estende da `(B,H,W)` a `(B,1,H,W)`. Le maschere amount
  e fraction sono invece gia' per scadenza. Il percorso reale usa quindi le forme
  coinvolte nella riproduzione, anche se qui non e' stato letto un batch ERA5 reale.
- I test esistenti dei due moduli sotto terminano al 100%; il controllo aggiuntivo
  espone un caso non garantito da quei test. Nessuna modifica a loss o checkpoint.

## Riproduzione

Dalla radice del repository, con `.venv-local/Scripts/python.exe`:

```python
import torch
from pathlib import Path
from dwf.config import Config
from dwf.models.heads import OutputLayout
from dwf.models.losses import CompositeLoss

root = Path.cwd()
config = Config.load(root / 'configs/h_2_mixer_temporale.yaml', project_root=root)
layout = OutputLayout.from_targets(config.targets, config.windows.output_slots)
criterion = CompositeLoss(layout, config.training.loss_weights)
shape = (1, config.windows.output_slots, 4, 4)
prediction = torch.zeros(1, layout.total_channels, 4, 4, requires_grad=True)
batch = {
    f'target_{variable}': torch.ones(shape)
    for variable in ('t2m', 'tcc', 'u10', 'v10')
}
batch.update(
    target_tp_occurrence=torch.ones(shape), target_tp_amount=torch.ones(shape),
    mask_tp_amount=torch.ones(shape), target_sf_fraction=torch.ones(shape) * 0.5,
    mask_sf_fraction=torch.ones(shape),
)
plain = criterion(prediction, batch)
weighted = criterion(prediction, {**batch, 'spatial_weight': torch.ones(1, 4, 4)})
print({
    name: round(float(weighted.components[name].detach() / value.detach()), 5)
    for name, value in plain.components.items()
})
weighted.total.backward()
assert torch.isfinite(prediction.grad).all()
```

Output osservato: `t2m_nll`, `tcc_nll`, `u10_nll`, `v10_nll`, `tp_occurrence` = 9;
`tp_amount`, `sf_fraction` = 1. Caso gaussiano zero isolato: 0,9189385 senza maschera,
8,2704468 con maschera spaziale uno.

Comando test eseguito:

```powershell
& .\.venv-local\Scripts\python.exe -m pytest tests/test_losses.py tests/test_pesi_per_bersaglio.py -q
```

## Limiti e decisione

Controllati codice e configurazioni correnti, non tutti gli zip storici in `registro/`.
Non misurati impatto meteorologico, tempi o RAM: il controllo e' funzionale, non un
benchmark. La comparabilita' storica va confermata sul codice effettivo delle corse.
La ricetta comune non e' una penalita' selettiva di una sola architettura, ma il
bilanciamento cambia e puo' influenzare anche l'ordine dei modelli dopo una correzione.

Non modificare H4 in corso, non includere la correzione in H6 come ottimizzazione
equivalente, non cancellare risultati. Prima di nuove corse: regressione dedicata,
batch reale, verifica snapshot e decisione con l'autore tra riferimento storico
esplicitamente documentato e nuovo riferimento corretto con controlli coerenti.
Il task corrente aggiorna solo documentazione; nessuna correzione ancora applicata.