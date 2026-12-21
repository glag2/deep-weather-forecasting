# Design and evaluation of an efficient architecture for state-of-the-art regional weather forecasting, with particular attention to climate change and to the weak spots such as snowfall and the highest-risk mountain situations.

Independent research (working title for a possible bachelor's thesis in computer engineering and
artificial intelligence): "state of the art" is the goal, not a proven record.
**WindowGist** is a neural network written from scratch that forecasts the weather every 6 hours for
5 days over the Euro-Atlantic domain, with a focus on snow and the Dolomites, and runs on a laptop.

![WindowGist schema: three grids of real inputs, tokens, attention blocks, outputs](image/README/architettura.gif)

*Animated schema of the network (A27 recipe): real inputs of 12/03/2026, tokens as 4 x 4 means
of the same fields, blocks with an 8 x 8 local window and a global step (the lines are examples,
not measured weights), 20 output lead times.*

## In short

- **What it forecasts**: 2 m temperature, rain (probability and amount), snow (fraction and
  probability of fresh snow >= 1/10/20 mm in 24 h), cloud cover and 10 m wind, every 6 hours from +6
  to +120 h, with an uncertainty for every value; over the Dolomites also at 1 km (temperature, dew
  point, wind).
- **What it learns from**: 24 years of ERA5 (2002-2026), the Copernicus reanalysis.
- **What it uses to forecast**: only data that exist at issue time (rule D6): ECMWF IFS analyses,
  NASA IMERG rain, Meteosat clouds, satellite snow, 1,501 stations and the INCA analysis at 1 km.
  Never forecasts from other models: IFS is the rival, not an input.
- **How**: a single network (`window_gist`, about 13.9 million weights) reads three grids together,
  global at 2 degrees, regional at 0.25 degrees and INCA at 1 km, with the same attention blocks.

## The dataset

Eight public sources, all mapped onto the ERA5 grid of the domain or read as points. Below are the
real layers of one validation time, with the measured real-time delay of each source: the six of
the regional grid merge into a single input, stations and INCA stay separate.

![The real data layers WindowGist receives, stacked and then merged](image/README/dati_strati.gif)

**Three grids, one network.** The global grid at 2 degrees brings in the flow from beyond the
western edge of the domain (40 W); the regional grid at 0.25 degrees is the forecast grid, with the
stations of five networks; INCA (GeoSphere Austria) gives the 1 km detail over the Dolomites.

![The three grids at the same time: global, regional with the stations, INCA at 1 km](image/README/dati_griglie.png)

**Periods and delays.** Each bar runs from the first to the last time with data in the project
stores; on the right, the delay with which the source arrives in real time. At the bottom, the split
of the fold used for training: 35,120 windows from 2002 to 24/01/2026, then 200 for validation
(February-March 2026, with the real IFS analyses as inputs) and 320 for test.

![Time coverage of the sources, real-time delays and the training, validation, test split](image/README/dati_fonti.png)

**One window.** Each forecast reads 21 times 6 hours apart (5 days and 6 hours) and writes 20 lead
times. At issue time some sources are not out yet: the last two IMERG times are missing and the
satellite snow is the last clear-sky map from at least two days earlier. In training these gaps are
simulated at random (1 to 3 IMERG times, snow 1 or 2 days old).

![The window of one forecast: input times per source and output lead times](image/README/dati_finestra.png)

**Channels.** 760 channels per cell of the regional grid (18 fields over 21 times, tendencies,
IFS -> ERA5 correction by month and hour, observed rain and clouds with their availability, solar
geometry, relief); 339 per cell of the global grid, 212 per INCA pixel and one token per station.

![Input channels by group and by grid](image/README/dati_canali.png)

Details: [docs/WINDOWGIST.md](docs/WINDOWGIST.md) (recipe), [docs/OPERATIVITA.md](docs/OPERATIVITA.md)
(sources, licences, real-time collection), [docs/INGESTION.md](docs/INGESTION.md) (from GRIB to Zarr).
The figures are regenerated with `scripts/presentazione/figure_dati.py --readme`,
`gif_dati.py --readme` and `gif_schema_rete.py --readme`.

## Current status (21/12/2026)

- **Training: A27** ([configs/h_6h_5g_grezzi_globale.yaml](configs/h_6h_5g_grezzi_globale.yaml)),
  the D46 recipe (raw IFS analyses as inputs, alongside the IFS -> ERA5 correction per cell, month
  and hour) plus the global grid at 2 degrees; INCA at 1 km sits in the same blocks. It runs on the
  laptop's integrated GPU since 19/12 and is at epoch 8 of at most 200 (stopping after 30 epochs
  without improvement); best validation loss so far 3.5359, at epoch 7. These are intermediate
  numbers: the verdict is decided at the end of the run.
- **A27 data ingestion complete** (19/12): regional and global ERA5, upper-air fields, 6-hour
  accumulations, IMERG, clouds, satellite snow, stations, INCA v1, IFS analyses and IFS - ERA5
  differences ([agent/todo.md](agent/todo.md)).
- **Live verification (P)**: the one of the November model closed with no verified issues (D48,
  11/12); the next one starts with A27, after its verdict.
- **What was measured with the November model** (`h_6h_5g_finale`, details in
  [docs/WINDOWGIST.md](docs/WINDOWGIST.md), section 0): on the two held-out years (10/2023-09/2025,
  opened once) -42% temperature error and -55% rain Brier score against persistence; against ECMWF
  IFS at the 423 stations of the eastern Alps on par on the first day, then IFS ahead; with INCA, at
  the independent ARPAV stations, the 1 km temperature is 15% and 11% less wrong than the point
  product of the 28 km grid on days 1 and 2.

Plan and decisions in [agent/todo.md](agent/todo.md), history in
[docs/STORIA_DEL_PROGETTO.md](docs/STORIA_DEL_PROGETTO.md), presentation (in English, with speaker
notes) in [docs/presentazione/](docs/presentazione/README.md). Most project documents are in Italian.

## Running it

Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Two environments: `.venv` (CPU: data, tests,
evaluations) and `.venv-xpu` (training on the integrated GPU).

```powershell
uv sync                                              # .venv environment
.\.venv\Scripts\python.exe -m pytest -q tests        # tests
.\.venv-xpu\Scripts\python.exe -u scripts\train_model.py --config configs\h_6h_5g_grezzi_globale.yaml --fold 94 --device xpu [--resume]
```

On this laptop the A27 training goes through a wrapper that caps the memory of the GPU allocator
([agent/todo.md](agent/todo.md)). Credentials (CDS, Earthdata) live in an uncommitted `.env` in the
root. The data root is `datasets/` and not `data/`: on Windows `data` would coincide with the
`Data/` folder already in the repository. All scripts, by purpose: [docs/SCRIPT.md](docs/SCRIPT.md).

## Documentation

| File | Contents |
|---|---|
| [docs/WINDOWGIST.md](docs/WINDOWGIST.md) | current recipe: inputs, network, training, evaluation, results |
| [docs/window_gist_architettura.md](docs/window_gist_architettura.md) | why the `window_gist` architecture |
| [docs/OPERATIVITA.md](docs/OPERATIVITA.md) | real-time operation, data sources, rules of the P verification |
| [docs/STORIA_DEL_PROGETTO.md](docs/STORIA_DEL_PROGETTO.md) | how the project got here, decisions and lessons |
| [docs/SCRIPT.md](docs/SCRIPT.md) | all scripts, by purpose |
| [agent/research/](agent/research/) | dated reports of every experiment and decision |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/ESPERIMENTI.md](docs/ESPERIMENTI.md) | state of the art read and experimental arms |
| [docs/INGESTION.md](docs/INGESTION.md), [docs/NEARTIME.md](docs/NEARTIME.md) | ERA5 ingestion and near-real-time sources |

The August 2026 model (`GlobalContextNet`, 3 days from ERA5, superseded by WindowGist) is described
in [docs/PLAN.md](docs/PLAN.md), [docs/PROGRESS.md](docs/PROGRESS.md) and in the project history;
its full version of this README is in the git history.

## Licence

See [LICENSE](LICENSE). Data: ERA5 under the Copernicus licence; IFS open data CC BY 4.0; IMERG and
satellite snow from NASA; INCA GeoSphere Austria CC BY 4.0; stations ARPAV, GeoSphere, MeteoSwiss,
DWD CC BY, Bolzano CC0. Details in [docs/OPERATIVITA.md](docs/OPERATIVITA.md), section 3.
