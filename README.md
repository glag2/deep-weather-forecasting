# Progettazione e valutazione di un'architettura efficiente per la previsione meteorologica regionale state of the art, con particolare attenzione nel considerare il cambiamento climatico, osservando le parti deboli come nevosità e le situazioni montanare a maggiore rischio.

Titolo di lavoro scelto dall'autore per il progetto e per una possibile futura tesi
triennale in ingegneria informatica e intelligenza artificiale. La ricerca e' autonoma,
senza relatore al momento: "state of the art" esprime l'obiettivo, non un primato gia'
dimostrato. Focus applicativo: neve, Dolomiti e robustezza ai regimi climatici recenti.

Obiettivo: consolidare l'architettura WindowGist (esperimenti A-H) confrontando qualita', costo e
robustezza su un banco di prova riproducibile; poi congelarne una versione per studiare
dati, target e loss operativi. Ogni esperimento concluso produce un report breve con
risultati, costi, limiti e riferimenti a log, configurazione e versione del codice.

**Guida attuale:** [agent/todo.md](agent/todo.md) (piano, decisioni, calendario). Le sezioni
da "Descrizione storica" in poi descrivono il modello di agosto 2026, superato.

## Stato attuale (05/12/2026)

**Cosa fa.** WindowGist (`window_gist`, risultato degli esperimenti A-H, 10,6 milioni di parametri) prevede a 6 ore, per 5
giorni, temperatura, pioggia, neve (con probabilita' di neve fresca >= 1/10/20 mm in 24 h),
nuvolosita' e vento sul dominio euro-atlantico a 0,25 gradi, con attenzione alle Dolomiti e
al punto di Vigo di Cadore (46,5004 N, 12,4726 E, 951 m). Si addestra su 24 anni di ERA5 e
in esercizio riceve **solo dati che esistono in tempo reale**: analisi IFS di ECMWF (corrette
verso il clima di ERA5), pioggia osservata NASA IMERG, nuvole Meteosat, neve da satellite e
1.470 stazioni meteo. Dettagli in [docs/WINDOWGIST.md](docs/WINDOWGIST.md), sezione 0.

**Dove siamo.**

- Modello scelto il 23/11 (`h_6h_5g_finale`, epoca 45). Codice e modelli di P ricongelati il 07/12/2026
  alle 12:02 UTC (D43 e D45, dopo le correzioni dati-07 e nucleo-02 e l'opzione di INCA negli stessi
  blocchi): dall'emissione del 08/12/2026 al 30/04/2027 la verifica prospettica P giudica le previsioni
  quotidiane contro le osservazioni (prove a secco dal 20/11 al 07/12; l'emissione del 01/12 e' persa per
  buchi di IMERG). Se il modello D45 vince la regola fissata prima, sostituisce la finale con un nuovo
  ricongelamento entro il 20/12.
- Periodo riservato R (01/10/2023-30/09/2025), aperto una volta il 23/11: rispetto alla
  persistenza -42% di errore di temperatura e -55% di Brier della pioggia; la neve ha abilita'
  per tre giorni.
- Contro ECMWF IFS alle 423 stazioni delle Alpi orientali (retro-previsioni dal 06/10 al 27/11):
  alla pari il primo giorno, poi IFS davanti: sui giorni 1-5 meglio per l'occorrenza della pioggia,
  per la temperatura solo in media (con blocchi di 10 giorni, che tengono conto della correlazione
  fra giorni vicini, l'intervallo comprende lo zero, D44); attorno a Vigo IFS e' avanti in media, ma
  con tre stazioni la differenza non e' significativa.
- Fonte INCA a 1 km: la versione con INCA peggiora sulla griglia da 28 km e resta fuori da P, ma la temperatura a
  1 km sbaglia il 15, 11 e 8% in meno del prodotto al punto nei giorni 1-3 alle stazioni ARPAV
  (significativo nei giorni 1-2 con l'intervallo jackknife-t adottato il 05/12, D44).
  Gira ogni mattina accanto a P dal 02/12.
- Correzione locale sopra IFS alle stazioni (D40, fuori da P): il 03/12 ha superato la prova con la
  regola fissata in anticipo; da decidere se farla girare ogni giorno accanto a P.

Sintesi in [docs/2026-12-02_punto_della_situazione.pdf](docs/2026-12-02_punto_della_situazione.pdf);
stato in [agent/STATE.md](agent/STATE.md), prossimi passi in [agent/todo.md](agent/todo.md), come
riprendere il lavoro in [agent/HANDOFF.md](agent/HANDOFF.md); presentazione (14 diapositive in
inglese, con le note del relatore) in [docs/presentazione/](docs/presentazione/README.md).

**Come si usa.** La giornata di P parte da sola ogni giorno alle 09:30 UTC e, dal 07/12, di nuovo
alle 13:30 per cio' che manca (attivita' pianificata `\dwf\giornata_p`); il supervisore tiene vive
le raccolte di dati 24/7. Dopo un
riavvio del PC:

```powershell
cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\riparti_dopo_riavvio.ps1
```

Dettagli, fonti di dati e regole dell'esercizio in [docs/OPERATIVITA.md](docs/OPERATIVITA.md).
Ambienti: `.venv-local` (CPU: dati, test, valutazioni) e `.venv-xpu` (addestramento su Intel
Arc). Test: `.\.venv-local\Scripts\python.exe -m pytest -q tests`.

## Descrizione storica su ERA5

Forecast of the **next 3 days** (morning, midday, evening) over the Euro-Atlantic area,
starting from the **previous 7 days** of ERA5 reanalysis, with a network written from
scratch and no pretrained weights.

Forecast variables: **temperature**, **precipitation**, **snow**, each with its own
calibrated **uncertainty**.

![Example of an ERA5 field: 2 m temperature](image/README/1730719737389.png)

| | |
|---|---|
| Area | lat 10 N - 75 N, lon 40 W - 60 E |
| Resolution | 0.25 degrees (ERA5 native) |
| Grid | **261 x 401 = 104,661 points** |
| Daily slots | 06, 12, 18 UTC |
| Input | 21 slots (7 days) |
| Output | 9 slots (3 days) |

The slots are not equidistant: the gaps are 6, 6 and 12 hours. One consequence is easy to
get wrong and worth stating, because it decides which numbers below can carry an hour
label at all. The lead time of a given output slot depends on the hour the window ends
on, which varies across samples: the first output slot is +12 h when the window ends at
18 UTC and +6 h otherwise. Three slots, however, make exactly one day, so the **third,
sixth and ninth output slots are always +24, +48 and +72 hours**, whatever the phase.
Those three are the only horizons this project quotes in hours.

Data source: [ERA5 hourly data on single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels).
It is stored on two levels: **Zarr** for the numeric tensors, on which training performs
random access to spatiotemporal windows, and **Polars/Parquet** as the registry of clean
data (slot catalogue, quality checks, normalization statistics, metrics, calibration,
forecast). Details in [docs/INGESTION.md](docs/INGESTION.md).

## The model in use

`GlobalContextNet`, in [`src/dwf/models/global_network.py`](src/dwf/models/global_network.py),
selected with `model.architecture: global` (see [`configs/esteso.yaml`](configs/esteso.yaml)).

| | |
|---|---|
| Input channels | **357** |
| Parameters | **1,993,629** |
| Global attention blocks | 4 |
| Output | 45 channels over 9 lead times |
| Hardware | CPU only |

The path through the network: a **convolutional stem** at full resolution, which keeps the
local detail where it belongs; a **projection to tokens**, a strided convolution that
reduces the grid by a factor `patch` (8 by default) so the whole domain becomes 33 x 51
tokens, because attention over all 104,661 pixels would be quadratic and impossible;
**four global attention blocks**, in which every position sees **all** the others in a
single operation, with position injected by a depthwise convolution instead of a table of
absolute positions, so no weight depends on the number of tokens and the network can be
trained on a crop and applied to the whole domain; a **return to the grid**, interpolating
the tokens to full resolution and merging them with the convolutional shortcut; an
**output head**, a 1x1 convolution initialized to zero so the network starts from a flat
forecast instead of from noise.

**Why global attention.** The *effective* receptive field of the previous convolutional
network was measured on the trained model: 50 % of the influence on a forecast came from a
radius of only 130 km. A synoptic structure at mid latitudes travels 500 to 1000 km per
day, so at three days the information that matters starts 1500 to 3000 km away. A
convolution can reach that far in theory; the weights it learned say that in practice it
decides by looking nearby.

## What is implemented that is not standard

Each of these is in the code and each is there for a reason.

- **Global attention over the domain** instead of convolutions alone, so a forecast at
  three days can use information that is thousands of kilometres away (above).
- **Probabilistic heads.** Temperature does not come out as a single number but as a mean
  and a standard deviation (`gaussian` head, `mean` + `log_var`), so the forecast can say
  how sure it is and the uncertainty can be verified against the observed error.
- **`hurdle` head for rain**, which separates two questions that a single regression
  mixes up: *will it rain* (an occurrence logit) and *how much* (an amount). Rain is zero
  most of the time, and a single output forced to fit both ends up forecasting a
  permanent drizzle.
- **Snow as a fraction of precipitation** (`fraction_of` head) rather than as an
  independent field. It cannot then forecast more snow than total precipitation, which is
  physically impossible and which an independent field does not prevent.
- **Anchoring to a diurnal reference** (`model.anchor_diurnal`): the network forecasts the
  *departure* from yesterday at the same hour, not the absolute value, so it does not
  spend capacity relearning the daily cycle.
- **Exponential moving average of the weights** (`training.ema_decay`), which evaluates a
  smoothed trajectory instead of the single noisy final step.
- **Stochastic depth and LayerScale** in the global blocks. With batch 1, the real case
  here, a dropped residual branch is not computed at all, so the regularization also
  makes the step *faster*. LayerScale gives every channel of every branch its own gain,
  starting near zero, so a new contribution has to earn its weight.
- **Gaussian noise on the input** as a regularizer (`training.input_noise_std`), applied
  only while training: in validation it would falsify the measurement.
- **Early stopping** on validation loss with an explicit patience.
- **Rolling origin validation**: the origin advances in time and every fold has its own
  train, validation and test, always in that chronological order, so no fold ever mixes
  future and past. A single contiguous test block would fall entirely in the tail of the
  period, which is summer: snow would not be measurable at all. With the reference
  configuration 6 folds cover all twelve months.
- **Spectral term in the loss** (`spectral_amplitude_loss`), which penalizes a forecast
  whose spatial spectrum is too smooth, that is the blurring a mean squared error
  rewards. It is implemented and wired, but its weight is **0 in every shipped config**:
  the reasoning is in [docs/RESEARCH.md](docs/RESEARCH.md) section 4.

Regularization values (EMA, stochastic depth, LayerScale, input noise) are enabled in
[`configs/exp_regolarizzazione.yaml`](configs/exp_regolarizzazione.yaml) and off by
default, so their effect can be measured against a baseline instead of assumed.

## What it is worth

The absolute error does not tell whether a model is useful. The comparison that tells it
is against **diurnal persistence**, that is "tomorrow like yesterday at the same hour",
which costs nothing and on this domain is a very strong opponent.

**Temperature**, mean absolute error, and the gain over diurnal persistence:

Both error measures are given, because they answer different questions and are easy to
quote for one another: the mean absolute error says how much the forecast is usually off,
the root mean squared error weighs the worst cases more heavily.

| lead time | MAE | diurnal MAE | gain | RMSE | diurnal RMSE | gain |
|---|---:|---:|---:|---:|---:|---:|
| +24 h | **1.300 C** | 1.654 C | +21.4 % | **1.892 C** | 2.404 C | +21.3 % |
| +48 h | **1.799 C** | 2.248 C | +20.0 % | **2.579 C** | 3.237 C | +20.3 % |
| +72 h | **2.060 C** | 2.586 C | +20.4 % | **2.932 C** | 3.685 C | +20.4 % |
| all leads | **1.622 C** | 2.165 C | +25.1 % | **2.387 C** | 3.160 C | +24.5 % |

Measured on the `test` split of fold 0, checkpoint `models/notte_357/fold_00`, read from
its `metrics.parquet`. Only the three fixed horizons are quoted, for the reason given in
the domain section above.

The forecast interval is **overconfident at every horizon**, and this is the clearest
weakness in the table: the band that promises to contain the truth 90 % of the time
contains it 88.6 % at +24 h and 85.4 % at +72 h, and the spread-to-error ratio stays below
1 throughout. The fix belongs to the variance calibration, not to the mean.

**Rain as an event.** Calibration error **0.009** against 0.261 for persistence. This is
the number that matters for deciding: a probability you can act on, not just a yes/no
that happens to be right.

**Rain in millimetres, where it rains.** 1.193 mm against 1.668 for persistence, a 28 %
improvement, but with a systematic **underestimate of 0.693 mm**. It rains, and the model
knows it rains, but it forecasts too little.

**Snow: worse than persistence on every metric** (F1 0.544 against 0.590). This is a
negative result and it is stated as such. Snow appears in about 9 % of the cases, so
accuracy on snow must not be read as a result either: always answering "no" would already
score above 90 %.

Metrics come from `scripts/evaluate_model.py`, which writes `metrics.parquet`; the
thresholds are chosen on validation and never on the test split.

## Forecast, observation, difference

Four panels, each with **forecast, observation and difference** side by side. The
difference panel is the one that counts: the other two look alike whenever the field is
dominated by climatology, and only the residual shows where the model actually adds or
loses information.

| Panel | File | What it will show |
|---|---|---|
| Temperature | `image/README/panel_t2m.png` | Whether the residual is a uniform bias or is concentrated on coasts and relief. |
| Rain | `image/README/panel_tp.png` | The systematic underestimate of the amount, as a mostly one-signed residual. |
| Snow | `image/README/panel_sf.png` | Where the excess of snow warnings sits, which is what the F1 loss against persistence is made of. |
| Air mass movement | `image/README/panel_dinamica.png` | Wind and pressure, and the displacement of the synoptic structures. |

The air mass panel is **not producible yet**: it requires wind, and the current model does
not forecast it. It becomes available with the experimental arm that adds `u10`, `v10` and
`msl` among the targets, [`configs/exp_dinamica.yaml`](configs/exp_dinamica.yaml).

## Known limits

- **ERA5 has about 5 days of latency.** A forecast started from the last available data
  concerns days that have already passed: it is a verifiable hindcast, useful for
  validating, not an operational forecast. For real time a different source would be
  needed, such as <https://data.ecmwf.int>. See [docs/NEARTIME.md](docs/NEARTIME.md).
- **There is no assimilation of observations.** The model sees reanalysis only, so it
  cannot correct itself with what a station measured an hour ago, which is exactly what an
  operational system does.
- **The grid is 25 km, a station measures a point.** Part of the residual against a local
  measurement is not model error but the difference between a cell average and a point.
- **The comparison with commercial weather sites has not been measured.** No claim is made
  about it, in either direction.
- **Snow loses to persistence**, as stated above.

## Running it

Python 3.12, [`uv`](https://docs.astral.sh/uv/), a free Copernicus CDS account, no GPU.

```bash
uv sync --extra notebooks
uv run python scripts/check_cds_access.py     # token, licences, last available ERA5 date
uv run python scripts/download_era5.py        # resumable
uv run python scripts/ingest_era5.py
uv run python scripts/train_model.py --fold 0
uv run python scripts/evaluate_model.py --fold 0 --split test
uv run python scripts/predict_forecast.py --fold 0
uv run python scripts/report_forecast.py --fold 0
```

Credentials are read from `CDSAPI_URL` and `CDSAPI_KEY`, from the environment or from an
uncommitted `.env` in the project root, with the same precedence as `cdsapi`. The dataset
*Terms of Use* have to be accepted separately from creating the token, otherwise every
request fails even with a valid one; `check_cds_access.py --accept-licences` does it.

Development: `uv run pytest tests -q`, `uv run ruff check src tests scripts`,
`uv run python scripts/build_notebooks.py`.

The data root is `datasets/` and not `data/`: on Windows `data` would resolve to the
`Data/` folder already in the repository, mixing tens of generated GB with tracked files.
Everything else is declared in [`configs/default.yaml`](configs/default.yaml) and validated
at runtime.

## Documentation

Reports live in `docs/`. Those regenerated by a script must not be edited by hand, because
the next run overwrites them.

| File | What it contains | Who produces it |
|---|---|---|
| [`docs/WINDOWGIST.md`](docs/WINDOWGIST.md) | **Ricetta corrente di WindowGist**: ingressi, rete, addestramento, rifinitura, valutazione, risultati | by hand |
| [`docs/OPERATIVITA.md`](docs/OPERATIVITA.md) | **Esercizio**: supervisore, coda delle corse, fonti di dati, previsione operativa, regole di P | by hand |
| [`docs/SCRIPT.md`](docs/SCRIPT.md) | Tutti gli script, per scopo, e chi li lancia | by hand |
| [`docs/window_gist_architettura.md`](docs/window_gist_architettura.md) | Perche' l'architettura `window_gist` | by hand |
| [`agent/research/`](agent/research/) | Report datati di ogni esperimento e decisione | by hand |
| [`docs/PLAN.md`](docs/PLAN.md) | Work plan of August (historical) | by hand |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Work status of August (historical) | by hand |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | State of the art read and what was taken from it | by hand |
| [`docs/ESPERIMENTI.md`](docs/ESPERIMENTI.md) | The experimental arms and what each one tests | by hand |
| [`docs/INGESTION.md`](docs/INGESTION.md) | How the GRIB files become Zarr, and the anomalies found | by hand |
| [`docs/NEARTIME.md`](docs/NEARTIME.md) | Real ERA5 latency and sources for near real time | by hand |
| [`docs/DATA_ANALYSIS.md`](docs/DATA_ANALYSIS.md) | Analysis of the ingested dataset | `scripts/analyze_data.py` |
| [`docs/VARIANTS.md`](docs/VARIANTS.md) | Comparison between network variants | `scripts/compare_variants.py` |
| [`docs/INPUT_DAYS.md`](docs/INPUT_DAYS.md) | How many days of input history | `scripts/screen_input_days.py` |
| [`docs/OCCURRENCE_ANCHOR.md`](docs/OCCURRENCE_ANCHOR.md) | Anchoring of the rain probability | `scripts/screen_occurrence_anchor.py` |
| [`docs/FEATURES.md`](docs/FEATURES.md) | Which channel families help to predict change | `scripts/screen_features.py` |

Notebooks are generated by `scripts/build_notebooks.py`, so they must not be edited by
hand: `01_training.ipynb` trains a fold, `02_inference.ipynb` produces and reads a
forecast, `03_collaudo.ipynb` tests a trained model (consistency of the artifacts, gain per
lead time, reliability of the probabilities, error map, blurring check).

## Licence

See [LICENSE](LICENSE). ERA5 data is subject to the Copernicus licence.
