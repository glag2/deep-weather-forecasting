# WindowGist: 5-day regional weather forecasting, built from scratch

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C) ![License: non-commercial](https://img.shields.io/badge/License-non--commercial-informational)

**A probabilistic neural weather model that learns from 24 years of reanalysis, forecasts from
real-time observations and analyses only, and trains on a laptop's integrated GPU.**

![Animated architecture of WindowGist: three grids of real inputs become tokens, pass through four attention blocks and produce 20 forecast lead times](image/README/architettura.gif)

*One network reads three nested grids at once (the globe at 2°, Europe and the North Atlantic at
0.25°, the eastern Alps at 1 km) plus 1,501 weather stations, and forecasts every 6 hours up to
5 days ahead. The maps are real data of 12 March 2026; the attention lines are illustrative.*

Large AI weather models are trained on data-centre hardware. This project asks how far a compact
network, with careful data work and honest evaluation, can go on a single consumer machine. It covers
the whole chain: data ingestion, model design, training, real-time operation and verification
against station measurements. The hardest cases, snowfall and mountain weather, are the focus.

## Highlights

| | |
|---|---|
| **Accuracy** | **42% lower temperature error** and **55% lower rain Brier score** than persistence, on two held-out years evaluated only once |
| **Against ECMWF IFS** | On par for day-1 temperature at 423 Alpine stations; the operational physical model leads from day 2 |
| **Custom architecture** | ~13.9 M parameters, no pretrained weights: windowed plus compressed global attention shared by three resolutions |
| **Real-time by design** | Every operational input exists at issue time, with its true delay and gaps reproduced during training |
| **Uncertainty included** | Spread for temperature, cloud and wind; probabilities for rain and for 1, 10 and 20 mm of snowfall (water equivalent) in 24 h |
| **Runs on a laptop** | Full training within a 4.8 GiB GPU memory cap, with mid-epoch checkpoints to resume after a crash |
| **Tested** | 2,000+ test functions, including property-based tests of the data pipeline |

## Results

Temperature error by forecast day on the held-out period, October 2023 to September 2025:

![Temperature error by forecast day: WindowGist stays below persistence and climatology on all five days, over the whole domain and over the Dolomites](image/README/risultati_temperatura.png)

Average over days 1-5 on the whole domain (104,661 grid cells), against ERA5; lower is better:

| | WindowGist | Persistence | Climatology |
|---|---:|---:|---:|
| Temperature, MAE | **1.27 °C** | 2.17 °C | 2.35 °C |
| Rain yes/no in 6 h, Brier score | **0.127** | 0.281 | 0.156 |
| Rain amount, MAE | **1.02 mm** | 1.52 mm | 1.28 mm |
| Cloud cover, MAE | **23.2 points** | 30.3 points | 26.7 points |

- **Snow in the Dolomites:** forecasts of at least 1 mm of fresh snow (water equivalent) in 24 h
  beat climatology for four days, with a Brier skill score of 0.58 on day 1 and 0.24 on day 3.
- **1 km detail:** at independent stations that the 1 km analysis does not use, the 1 km output cuts
  the temperature error by 15% on day 1 and 11% on day 2, compared with the 28 km grid.

These figures come from the November 2026 model (10.6 M parameters, regional grid; the 1 km result
from its variant with the 1 km input). The network shown above adds the global grid and is
**currently training**; its results will be published here when the run ends.

### Where it falls short

- **ECMWF IFS is better beyond day 1** at the stations: over days 1-5 its temperature error is lower
  on average, though the gap is not statistically significant with only 53 forecasts.
- **Wind is the weakest variable:** from day 3 it no longer beats climatology.
- **Heavy snow is underestimated by the ERA5 training target itself**, compared with local
  snow observations.

## How it works

1. **Tokens.** A temporal mixer blends 21 past times, then every grid is cut into 4 × 4 patches of
   256 channels. Stations enter as points, at their exact position and elevation, by cross-attention.
2. **Attention at two scales.** Each of the four blocks looks closely through a shifted 8 × 8 window,
   then globally through compressed keys and values. Dense attention would be too expensive;
   convolutions alone would not reach the weather systems that matter days ahead.
3. **Physically sensible outputs.** Snow is a fraction of precipitation, so it can never exceed it.
   Rain separates *will it rain* from *how much*. Temperature, cloud and wind are learned as changes
   from the same hour of the last input day.

Design rationale: [docs/window_gist_architettura.md](docs/window_gist_architettura.md).

## The data

![Real input layers stacked one by one: terrain, ERA5, ECMWF analysis, satellite rain, clouds, snow, stations and the 1 km analysis](image/README/dati_strati.gif)

Eight public sources with different grids, formats and delays become one aligned dataset: 760 channels
on the regional grid and 35,120 training windows from 2002 to January 2026. ERA5 is the training
history and target. In operation the model receives ECMWF analyses, satellite rain, clouds and snow,
stations and a 1 km Alpine analysis. **Forecasts from other models are never used as inputs**, so
ECMWF stays a fair benchmark.

![The three nested grids: global at 2 degrees, regional at 0.25 degrees with the stations, Alpine at 1 km](image/README/dati_griglie.png)

<details>
<summary><b>More on the data: coverage, delays, forecast window and channels</b></summary>

![Time coverage and real-time delay of each source, with the training, validation and test split](image/README/dati_fonti.png)

![Input times per source and output lead times of one forecast](image/README/dati_finestra.png)

![Input channels by group and by grid](image/README/dati_canali.png)

</details>

## Engineering and method

- **Leak-free evaluation.** Splits are strictly chronological, and the two held-out years were opened
  once, after the recipe was frozen.
- **Statistics that respect the weather.** Comparisons are paired and use block-jackknife confidence
  intervals, because errors on nearby days are correlated. Rejected experiments are documented too.
- **Reproducible runs.** Each checkpoint records a fingerprint of its configuration and data.
- **Training performance.** Moving from CPU to the integrated GPU made training about 11 times faster;
  batching the Muon optimizer's orthogonalization cut that stage from 3.1 s to 0.035 s per step.
- **Real operation.** A supervised pipeline collected live data and issued daily forecasts during a
  real-time trial in November and December 2026.

**Stack:** Python, PyTorch (Intel XPU), xarray, Zarr, Dask, Polars, Pydantic, pytest, Hypothesis, uv.

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/glag2/deep-weather-forecasting.git
cd deep-weather-forecasting
uv sync
uv run pytest -q tests
```

Training also needs the datasets, which are not in the repository because of their size, and free
Copernicus CDS and NASA Earthdata accounts, with credentials in an uncommitted `.env` file:

```powershell
uv run python scripts/train_model.py --config configs/h_6h_5g_grezzi_globale.yaml --fold 94 --device xpu
```

## Find your way around

| Path | Contents |
|---|---|
| [src/dwf/](src/dwf/) | the package; the network is in [models/window_gist/](src/dwf/models/window_gist/) |
| [scripts/](scripts/) | download, training, evaluation and operation, indexed in [docs/SCRIPT.md](docs/SCRIPT.md) |
| [configs/](configs/) | one YAML file per experiment |
| [docs/WINDOWGIST.md](docs/WINDOWGIST.md) | full model recipe and results |
| [docs/OPERATIVITA.md](docs/OPERATIVITA.md) | real-time operation, data sources and licences |
| [docs/STORIA_DEL_PROGETTO.md](docs/STORIA_DEL_PROGETTO.md) | project history, decisions and lessons learned |
| [agent/research/](agent/research/) | dated reports of experiments, including the rejected ones |

The detailed documentation is in Italian.

## Licence

Code: free for non-commercial use, under the terms in [LICENSE](LICENSE). Data: ERA5 under the Copernicus licence; ECMWF open data and
GeoSphere Austria INCA under CC BY 4.0; IMERG and satellite snow from NASA; stations from ARPAV,
GeoSphere Austria, MeteoSwiss, DWD and the Province of Bolzano. Details in
[docs/OPERATIVITA.md](docs/OPERATIVITA.md).
