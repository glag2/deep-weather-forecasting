# WindowGist: 5-day regional weather forecasting, built from scratch

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C) ![License: non-commercial](https://img.shields.io/badge/License-non--commercial-informational)

**A probabilistic neural weather model that learns from 24 years of reanalysis, forecasts from
real-time observations and analyses only, and trains on a laptop's integrated GPU.**

![What goes into the network, and where: the regional grid with ECMWF analyses, satellites, terrain and sun, the weather stations, the 1 km INCA analysis and the globe, then the tokens, the four blocks and the outputs](image/README/what_goes_in.gif)

*What goes in, and where. The maps are the real inputs of one forecast, source by source. The strip
below them follows each source from its grid to the tokens, the four shared blocks and the forecast.
Click to see it at full size.*

Large AI weather models are trained on data-centre hardware. This project asks how far a compact
network, with careful data work and honest evaluation, can go on a single consumer machine. It covers
the whole chain: data ingestion, model design, training, real-time operation and verification
against station measurements. The hardest cases, snowfall and mountain weather, are the focus.

## Highlights

| | |
|---|---|
| **Measured against ECMWF** | On par with ECMWF's operational IFS model on day 1 at 423 Alpine stations: 1.89 °C vs 1.88 °C temperature error, and 5% lower rain Brier score |
| **Custom architecture** | ~13.9 M parameters, no pretrained weights: windowed plus compressed global attention shared by three resolutions |
| **Real-time by design** | Every operational input exists at issue time, with its true delay and gaps reproduced during training |
| **Uncertainty included** | Spread for temperature, cloud and wind; probabilities for rain and for 1, 10 and 20 mm of snowfall (water equivalent) in 24 h |
| **Runs on a laptop** | Full training within a 4.8 GiB GPU memory cap, with mid-epoch checkpoints to resume after a crash |
| **Tested** | 1,800+ test functions covering data, model, training and operation |

## Results

The benchmark is **IFS, the operational physical model of ECMWF**, one of the world's leading weather
services. Both models forecast the same 53 days (6 October to 27 November 2026) and are judged
against the same measurements at 423 stations in the eastern Alps. Lower is better.

![Error of WindowGist and ECMWF IFS by forecast day: equal on day 1, then IFS is ahead for both temperature and rain](image/README/confronto_ecmwf.png)

- **Day 1: on par.** Temperature error is practically the same (+0.3%) and the rain score is 5%
  better; neither difference is statistically significant.
- **Days 2-5: IFS is ahead.** Over the five days its temperature error is 13% lower and its rain
  score is also better. The rain gap is statistically significant, the temperature gap is not yet.

IFS runs on a supercomputer; WindowGist is trained and run on a laptop. These figures come from the
November 2026 model (10.6 M parameters, regional grid only). The network shown above adds the global
grid, to see the weather coming from outside the domain. It is **still in development** and has no
score here yet.

**Next target: AIFS**, ECMWF's own AI model. When the new network is ready, it will be compared with
both IFS and AIFS on the same dates, and the results published here.

### Known limits

- **Wind** is the weakest variable beyond day 2.
- **Heavy snow is underestimated by the ERA5 training target itself**, compared with local
  snow observations.

## How it works

![How the network behaves on one real forecast: the last day seen plus a learned change, all outputs of the same pass beside what happened, the uncertainty, where a token looks, the forecast without each source, and how far back it reads](image/README/how_it_behaves.gif)

*How it behaves, on one real forecast set beside what then happened: how a forecast is built, what
comes out together, how sure it is, where a token looks, how far the forecast moves without each
source, and how far back it reads. One case shows behaviour, not skill.*

1. **Tokens.** A temporal mixer blends 21 past times, then every grid is cut into 4 × 4 patches of
   256 channels. Stations enter as points, at their exact position and elevation, by cross-attention.
2. **Attention at two scales.** Each of the four blocks looks closely through a shifted 8 × 8 window
   and, in parallel, globally through compressed keys and values. Dense attention would be too
   expensive; convolutions alone would not reach the weather systems that matter days ahead.
3. **Physically sensible outputs.** Snow is a fraction of precipitation, so it can never exceed it.
   Rain separates *will it rain* from *how much*. Temperature, cloud and wind are learned as changes
   from the same hour of the last input day.

![One real training step, layer by layer: on the left every layer with its operation, tensor shapes and weights; on the right the three input grids, the attention weights, the outputs, the loss and the gradients](image/README/training_step.gif)

*One real training step of the same network (13.9 M weights), operation by operation: the inputs,
the four shared blocks, the forecasts, the loss, the gradients and the update. Every map, weight and
curve is computed by the model, not drawn.*

Design rationale: [docs/window_gist_architettura.md](docs/window_gist_architettura.md).

## The data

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

**Stack:** Python, PyTorch (Intel XPU), xarray, Zarr, Dask, Polars, Pydantic, pytest, uv.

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
