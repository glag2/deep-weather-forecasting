# Deep Weather Forecasting

A compact neural weather model for **regional forecasts in the Alps**, with a focus on the
weak spots of numerical prediction: **snow** and **mountain terrain**. It forecasts every 6 hours
for 5 days over the Euro-Atlantic domain at 0.25°, with particular attention to the Dolomites.

The research is independent and ongoing. "State of the art" is the goal, not a result already
shown: the numbers below say where the model stands and where it does not.

## Examples

Mean ERA5 fields of the kind the model is trained on (2022-2025, 12 UTC, 60N-30N, 17W-25E).
The captions inside the images are in Italian.

| 2 m air temperature | Total cloud cover |
|:---:|:---:|
| <img src="image/heatmap_t2m_mean_20220101_20251231_12z_lat60N_30N_lon17W_25E.png" width="420" alt="Mean 2 m temperature over Europe and the Mediterranean"> | <img src="image/heatmap_tcc_mean_20220101_20251231_12z_lat60N_30N_lon17W_25E.png" width="420" alt="Mean total cloud cover over Europe and the Mediterranean"> |

A sample ERA5 field (2 m temperature, 1 December 2023):

<img src="image/README/1730719737389.png" width="360" alt="ERA5 2 m temperature field over Europe, North Africa and the Middle East">

## What it does

- **Model:** `window_gist` (WindowGist), about 10.6 million parameters, with global attention over
  the domain so that a forecast at day 3 can use information thousands of kilometres away.
- **Outputs:** temperature, rain, snow (with the probability of fresh snow of at least
  1, 10 and 20 mm in 24 h), cloud cover and wind. Probabilistic heads, so each forecast says
  how sure it is.
- **Training:** 24 years of ERA5 with rolling-origin validation (no fold mixes future and past).
- **Operation:** at forecast time it receives **only data that exists in real time**: ECMWF IFS
  analyses (bias-corrected towards the ERA5 climate), NASA IMERG rain, Meteosat clouds,
  satellite snow and about 1,500 weather stations.

## Results so far

| Check | Outcome |
|---|---|
| Reserved period (Oct 2023 - Sep 2025), against persistence | temperature error **-42%**, rain Brier score **-55%**; snow beats persistence for three days |
| Against ECMWF IFS at 423 stations in the eastern Alps | on par on day 1, **IFS ahead afterwards** |
| Prospective verification (daily forecasts judged on later observations) | running until 30 April 2027 |

Limits that matter: the model does not assimilate observations the way operational systems do;
the grid is about 25 km while a station measures a point; and a comparison with commercial
weather services has not been measured, so none is claimed.

## Quick start

Python 3.12, [`uv`](https://docs.astral.sh/uv/), a free Copernicus CDS account, no GPU needed.

```bash
uv sync --extra notebooks
uv run python scripts/check_cds_access.py     # token, licences, last available ERA5 date
uv run python scripts/download_era5.py        # resumable
uv run python scripts/ingest_era5.py
uv run python scripts/train_model.py --fold 0
uv run python scripts/evaluate_model.py --fold 0 --split test
uv run python scripts/predict_forecast.py --fold 0
```

Credentials are read from `CDSAPI_URL` and `CDSAPI_KEY` (environment or an uncommitted `.env`).
Tests: `uv run pytest tests -q`; lint: `uv run ruff check src tests scripts`.

## Documentation

Most of the detailed documentation is in Italian.

- [`docs/WINDOWGIST.md`](docs/WINDOWGIST.md): the current model recipe, inputs, training and results.
- [`docs/OPERATIVITA.md`](docs/OPERATIVITA.md): real-time operation and data sources.
- [`docs/SCRIPT.md`](docs/SCRIPT.md): every script, by purpose.
- [`docs/presentazione/`](docs/presentazione/README.md): slide deck in English.
- [`agent/todo.md`](agent/todo.md): current plan and decisions.

## Licence

See [LICENSE](LICENSE). ERA5 data is subject to the Copernicus licence.
