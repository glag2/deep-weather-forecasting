# Guida rapida

Progetto: previsione meteo (WindowGist) per le Dolomiti, ramo `terza-griglia` (include il giudizio di D46).

## Installazione
1. Python 3.12 e `uv`: `uv sync` (dipendenze in `pyproject.toml` / `uv.lock`). Per la XPU Intel serve un ambiente a parte (`.venv-xpu`, vedi `agent/ENVIRONMENT.md`).
2. I dati (`datasets/`) e i modelli (`models/`) NON sono nello zip: si rigenerano con gli script indicati nel `README.md` e in `docs/OPERATIVITA.md` (credenziali CDS in `.cdsapirc`, mai nel repository).

## Cartelle
- `src/dwf/`: libreria (dati, modelli, addestramento, previsione).
- `scripts/`: comandi (scarico dati, `train_model.py`, `previsione_operativa.py`, valutazioni `valuta_*.py`, `supervisore.ps1`, `giornata_p.ps1`).
- `scripts/presentazione/`: script che rigenerano grafici, GIF e note della presentazione (i media escono in `docs/presentazione/media/`).
- `configs/`: una YAML per corsa (finale, INCA, D46 `h_6h_5g_grezzi.yaml`, prova terza griglia `h_6h_5g_grezzi_globale.yaml`).
- `tests/`: `pytest -q`.
- `docs/`: documentazione; `agent/`: piano (`todo.md`), decisioni (`DECISIONS.md`), stato.

## Comandi principali (dalla radice, con `PYTHONPATH=src;.`)
- Addestrare: `python scripts/train_model.py --config configs/<corsa>.yaml --fold 94 --device xpu`
- Prevedere: `python scripts/previsione_operativa.py --config configs/h_6h_5g_finale.yaml`
- Quadro dello stato: `powershell -File scripts\supervisore.ps1 -Quadro -Segui`
- Giudizio D46: `python scripts/valuta_per_quota.py --config configs/h_6h_5g_finale.yaml --config configs/h_6h_5g_grezzi.yaml --ingressi-ifs` e `python scripts/valuta_innesto.py --config configs/h_6h_5g_grezzi.yaml --rivale-1km configs/h_6h_5g_innesto.yaml --ingressi-ifs`
- Presentazione: gli script in `scripts/presentazione/` (vedi i loro docstring).

Escluso per peso: la presentazione `.pptx` e il PDF delle note (si rigenerano).
