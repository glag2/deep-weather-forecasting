# Project state

## 06/12/2026, current state

P re-frozen and the D41 one-shot test done (evening of 06/12). Adversarial review of 05-06/12
(register `%TEMP%\dwf_bench\avversaria\registro.md`): the fixes of the findings of the round 1-5
checks are committed (`afc629c` to `aed99a1`; the deck, the speaker notes and the status PDF were
last rendered at 09:50 UTC, `8057b87`); the round-6 check is done (reports in
`%TEMP%\dwf_bench\avversaria\round_6\`) and its board fixes are in `f0961a3`, outside the freeze
manifest. The dry run of `scripts/valuta_corse_ifs.py` on validation ran at 16:13-16:19 UTC and
again with the IFS orography at 18:48-18:55 UTC, both with exit code 0 (67 ARPAV stations, 172 x 203
INCA pixels, 2 blocks; only the IFS numbers changed, decision 6). The full test suite ran at
16:47-17:23 UTC (124 test files) and again before the re-freeze, at 18:50-19:23 UTC: 125 test files,
all green except `tests/test_congela_p.py`, which waited for the re-freeze, and a transient WinError
5 in TEMP of `tests/test_neve_operativa.py` (7 passed alone). P was re-frozen at 19:35 UTC
(`e09bf94` "Unfreeze", `38fd619` "Refreeze": 128 fingerprints, code commit `e09bf94`): P counts
from the 07/12/2026 00 UTC emission to 30/04/2027, and the daily forecasts until 06/12 are dry runs.
Any later change to a file listed in `configs/congelamento_p.json` needs a new re-freeze, which
moves the start of P to the next 00 UTC emission (`controlla_archivi.inizio_di_p`). The D41
one-shot test ran at 19:37-19:58 UTC on `38fd619` (`datasets/valutazioni_corse_ifs/esito_test.json`;
report [research/2026-12-06_corse_ifs_esito.md](research/2026-12-06_corse_ifs_esito.md); DECISIONS
D41): NOT WIN. Over days 1-5 the 2-m temperature MAE of D41 beats the version with INCA on both
truths (-9.0% [-13.2, -4.7] at the 67 ARPAV stations, -10.8% [-14.3, -7.1] on the INCA pixels) but
not IFS at the point (1.866 vs 1.800 C at the stations, +3.7% [-7.8, +16.5]; 1.672 vs 1.843 C on the
pixels, -9.3% [-23.2, +7.1]): better than IFS on days 1-2, worse on days 4-5; dew point and wind
pass the guard. D41 stays a research model, outside P, and P does not change. D41 had finished at
13:51 UTC with exit code 0: early stop after epoch 39 (30 epochs without improvement), best epoch 9
(1-km validation loss 0.032603, averaged weights). The launcher wrote "rifinitura conclusa" at 14:35
and the hourly task `\dwf\rifinitura_corse_ifs` has been disabled since 14:53 UTC. Disk: C: had 0.72
GiB free at 20:17 UTC; at about 20:20 UTC the author made the OneDrive folder `Desktop\Lavoro`
online-only, and C: had 0.21-0.39 GiB free at 20:31-20:48 UTC.

Author's decisions of 06/12, before the one-shot test (1 and 2 in DECISIONS D41, D43 and D44 and in
the dated annotation of the contract, `research/2026-10-06_contratto_prodotto.md`; 3-5 in D43):

1. The D41 one-shot test keeps 10-day blocks of T0 (8 blocks over its 80 windows, below the project's
   decisive threshold of 10: declared as a limit), after weighing 5-day blocks (16 blocks, but
   simulated coverage of the 95% interval ~86.5%/69.5% against ~92.5%/83% with 10-day blocks). The P
   verification uses 10-day blocks of emissions (D44).
2. At stations that publish hourly means (ARPAV, MeteoSwiss), the truth of the D41 test and of the P
   verification is the value at the instant, estimated as the mean of the two hours around the slot.
   The mean of the hour before, used so far, was 0.9 K below it at 06 UTC and 0.8 K above it at
   18 UTC on average (195 ARPAV stations, test period). Model inputs do not change; past numbers
   keep the truth of their time.
3. The P day gets a second daily start at 13:30 UTC besides 09:30, and the day ends in error if
   today's emission is not computed.
4. The archive of the IFS steps stays as it is (everything is still downloaded).
5. Disk: no action for now. C: had ~1.9 GiB free in the afternoon (Windows paging file at 60 GB,
   security software cache +1.3 GB today); below 3 GB the IMERG and upper-air downloads that P
   needs refuse to run (the snow update checks the disk only every 25 processed days, so its daily
   step still runs), so P may have no forecast tomorrow.

Author's decisions of the 06/12 evening, after the round-5 check and before the one-shot test:

6. In the D41 one-shot test the "IFS at the point" competitor brings the IFS 2-m temperature to the
   height of the point from the IFS orography instead of the ERA5 static z (on the nodes of the box
   the two differ by 115 m on average in absolute value); in the dry run on validation, repeated with
   the IFS orography at 18:48-18:55 UTC, the IFS MAE drops by 2.3% at the stations and by 4.6% on the
   pixels (2.926 -> 2.859 and 3.042 -> 2.903 C).
7. P is re-frozen on the evening of 06/12 and counts from the first 00 UTC emission after the
   re-freeze (07/12), accepting that with less than 3 GB free on C: the first emissions may stay
   without a forecast (the supervisor's IMERG download does not start; the P day retries a missed
   emission for up to 14 days). Done at 19:35 UTC (`38fd619`).
8. Disk: again no action (at 17:37 UTC C: had 1.40 GiB free, falling by ~0.2 GiB per hour).

Next ([todo.md](todo.md), state of 06/12): a new render of the presentation, with the D41 outcome on
slide 13; only with more than 3 GB free on C:, the rebuild of the pre-2018 MeteoSwiss hours in the
station store and the download of the 15 missing IFS runs of 26/01-09/02/2025 (`esito_test.json`
now exists; below 3 GB the download stops before the first run). The open findings nucleo-02
(`src/dwf/train.py`) and dati-07 (`src/dwf/data/corse_ifs.py`) touch files frozen for P and wait
until after P (r6-pops-02): fixing them now would need a new re-freeze and move the start of P.

## 05/12/2026, in one paragraph

WindowGist (`h_6h_5g_finale`, epoch 45 of fold 94, val 2.3579, with the safety net `h_6h_5g_base40`)
issues the P forecast every day at 09:30 UTC, and the version with INCA runs beside it for its 1-km
outputs (D39). D43 (05/12): code and models of P are frozen by 20/12/2026 and may change until
then only with tests and a recorded re-freeze; the prospective verification counts from the first
emission after the freeze (at the latest 21/12/2026) to 30/04/2027, and the forecasts from 01/12
until then are dry runs. The 21 fixes of the 03/12 review (R01-R21) were applied and committed on
05/12; the round-1 fixes of the adversarial review of the 05/12 evening (register
`%TEMP%\dwf_bench\avversaria\registro.md`) are committed too (`afc629c` to `7bd7349`) and round 2 is
under way, but nothing is re-frozen yet, so `tests/test_congela_p.py` fails until the re-freeze, to be
done by hand after the review rounds.
From 05/12 (author) the 95% intervals of paired relative differences are block jackknife-t
(`dwf.valutazione_quota.intervallo_variazione_relativa`); the percentile bootstrap of the earlier
decisions (`intervallo_percentile_storico`) stays only to reproduce past numbers. D40, the local
correction over IFS, passed its pre-registered test on 03/12; D41 (WindowGist with INCA and IFS
forecasts at 1 km) is fine-tuning on the XPU with the 200-epoch logic (epoch 25 on the evening of
05/12); D42 archives the 1-km C-LAEF runs from 04/12. Next steps: [todo.md](todo.md) (state of
05/12); decisions: [DECISIONS.md](DECISIONS.md).

## 03/12/2026, in one paragraph

The P emission of 03/12 was computed at 09:45-09:49 (not late) after two fixes: the supervisor's
IMERG and upper-air disk floors went from 8 to 3 GB (author, `1b2c51b`; with 3.9 GB free IMERG had
stopped on the 02/12 evening), and the IFS analysis collector, whose hourly wait had paused while the
PC slept (07:30-09:20), was restarted at 09:35 and the P day rerun. The INCA daily update floor is 3
GB too (cmd in TEMP, author). The D40 local correction over IFS wins its pre-registered test (t2m MAE
-34.5%, 6-h Brier -53.2%, all bands better; outcome and caveats in DECISIONS D40). Author rules of
03/12: there is no "model H", only WindowGist (the result of experiments A-H); INCA is part of
WindowGist, a data source with 1-km outputs, never "new", never a "nest"/"innesto" (code ids stay, frozen in P). At
12:52 and 13:48 stale editor buffers wrote the 27/10 versions of six files (HANDOFF, todo,
OPERATIVITA, supervisore.ps1, ricerca_perdita.py and its test); restored from HEAD at 14:29 (copies
in `%TEMP%\dwf_bench\ripristino_20261203`).

## 02/12/2026, in one paragraph

P runs every day (dates superseded by D43, see 05/12 above) with `h_6h_5g_finale` (epoch 45 of fold 94, val
2.3579) and the safety net `h_6h_5g_base40`; the P day runs by itself every day at 09:30 UTC and
first checks the 119 freeze fingerprints (refrozen on 26/11 with the INCA nest code, switched off).
The first P emission (01/12 00 UTC) is missing: five IMERG Late gaps at NASA (24-27/11) leave its
inputs incomplete, and the P days of 27/11-01/12 had also stopped because the nest training kept
the committed memory above 85%. The archives were recovered on 02/12 and the 02/12 emission was
computed late. GeoSphere (271 of the 1470 input stations) was missing from the P inputs from 26/11
to 02/12, because the API returns inconsistent series for 7 stations: fixed and refilled on 02/12
(`e56df00`). Station rain was also short in the P inputs: Bolzano rain missing since 15/11 (the
real-time API returns rows newest first) and DWD rain missing at the emission slot every day; fixed
on 02/12 (`90c8138`, refrozen `16e832e`), refilled only from 25/11: the recent point store has no
Bolzano rain on 15-24/11 and no ARPAV data on 06-11/11. R was opened once on 23/11 (D36). The 1-km
INCA nest (A24) trained 76 epochs and was stopped on 02/12: its coarse grid loses against the final
run (D38), while its 1-km
temperature beats the point product at the independent ARPAV stations on days 1-3 (significant on
days 1-2 with the D44 interval of 05/12) with the operational IFS inputs (equal with ERA5 inputs:
the gain is the INCA anchor); outcome in
[research/2026-12-02_innesto_inca_esito.md](research/2026-12-02_innesto_inca_esito.md). Since
02/12 it runs every day after the two P models, outside P, adding 1-km fields and a 1-km Vigo
series (D39); P stays on the final run, refrozen with identical outputs (`94f5a0a`, `16e832e`,
then `2af614b` for the P day disk floor, lowered to 3 GB).
Next steps: [todo.md](todo.md) (state of 02/12); decisions with their proof:
[DECISIONS.md](DECISIONS.md); runs: [RUNS.md](RUNS.md).

## 23/11/2026, in one paragraph

WindowGist is chosen for the prospective verification P (dates superseded by D43, see 05/12 above): `h_6h_5g_finale`,
epoch 45 of fold 94 (val 2.3579), a 5-day recipe with IFS analyses corrected towards ERA5,
IMERG, satellite clouds and snow, upper-air winds and humidity and 1,470 stations as inputs; the
safety net `h_6h_5g_base40` runs next to it. The P day runs by itself every day at 09:30 UTC and
checks the 117 freeze fingerprints first. The same recipe trained on fold 82 (best epoch 35) waits
for its single evaluation on the reserved period R. Details, next steps and commands:
[HANDOFF.md](HANDOFF.md) sections 2-4; decisions with their proof: [DECISIONS.md](DECISIONS.md);
runs: [RUNS.md](RUNS.md).

> **Everything below is historical.** On 2026-10-21 the state moved to HANDOFF.md section 2
> (trials T0-T3, fine-tunes F0-F2, memory incident of 21/10).
>
> **2026-09-25: the sections below describe August and are outdated.** State at that date:
> repository in `<cartella del repo>` (in `C:\dev` until 21/10/2026), interpreter `.venv-local`, four-slot
> dataset, fold 94. Architecture H (`AtlasNet`) beats G (`GlobalContextNet`) and the
> advantage is architectural, not size: see `research/2026-09-25_confronto_g_h_g2.md`.
> Next work in `todo.md`.

Updated: 2026-08-19, morning. Whoever changes something substantial rewrites this file.

## In one sentence

The complete pipeline exists and runs: download, ingestion, channel construction,
training, evaluation, forecast, calibration, PDF, local site. The full scale training is
**finished and evaluated on the test set**: the model now **beats diurnal persistence on
temperature at all nine lead times** (2.917 against 3.160 degrees of RMSE). Two measured
weaknesses remain: **it loses as a classifier on snow** and its **rain probability depends
too little on the lead time**.

## Numbers needed to get oriented

| quantity | value | where it is verified |
|---|---|---|
| Grid | 261 x 401, 0.25 degree step | `configs/default.yaml` |
| Catalogued slots | 2862 | `scripts/analyze_data.py` |
| Slots present in the store | 1458 | same command, `usable` column |
| Input channels (7 days) | 245 | `InputLayout.from_config` |
| Output channels | 45 | `OutputLayout` |
| Model parameters | 9 979 053 | `scripts/benchmark_model.py` |
| Time per epoch at full scale | 266 s (median over 24) | `models/fold_00/history.json` |
| Best epoch / validation | 16 / -0.7567 | same file |
| Windows in the test block | 241 | `models/fold_00/metrics.parquet` |
| Noise between seeds on the bench | 0.059 degrees | `docs/varianti.md` |
| Noise between seeds on the days bench | 0.045 degrees | `INPUT_DAYS.md` |
| Automated tests | about 740 | `pytest -q` |

**The slots are not equally spaced**: 06, 12, 18 UTC means 6, 6 and 12 hours. Three slots
are a day, not eighteen hours. A labelling error on this point has already made the
correlation with the lead time look non monotonic.

## What is running now

| process | status |
|---|---|
| 2024 download | **finished**, 23 months out of 23 |
| Comparison on the input days | **finished**, all four settings |
| Full scale training | **finished**, 24 epochs, best is 16 with -0.7567 |
| Evaluation on the test set | **finished**, 241 windows, fold 0 |

No long process is running.

The model that came out finished at epoch 16 **was destroyed** by a bench run that was
writing into the same folder. The folder is kept as `models/fold_00_contaminato` for
testing purposes and the dashboard now has a check, `coerenza_artefatti`, that recognizes
exactly that situation. The training relaunched from scratch reproduced **exactly** the
same result (same seed): best epoch 16, validation -0.7567. Reproducibility is therefore
verified by accident.

## Results on the test set, fold 0, 241 windows

The two references are `persistence` (repeat the last slot) and `persistence_diurnal`
(repeat the same slot of the previous day). The second one is the serious one.

| quantity | model | diurnal | naive |
|---|---|---|---|
| t2m RMSE (degrees) | **2.917** | 3.160 | 4.733 |
| t2m MAE (degrees) | **2.058** | 2.165 | 3.144 |
| rain Brier | **0.181** | 0.274 | 0.261 |
| rain calibration error | **0.053** | 0.274 | 0.261 |
| rain F1 | **0.635** | 0.609 | 0.624 |
| snow Brier | **0.066** | 0.081 | 0.075 |
| snow F1 | 0.493 | 0.561 | **0.590** |
| snow accuracy | 0.847 | 0.919 | **0.925** |

On temperature it wins at **all nine** lead times: 2.02 against 2.43 at the first, 3.40
against 3.68 at the last. The error grows in steps of three slots, that is at the change
of day, as is expected with the diurnal anchoring.

The accuracy on snow **must not be used**: the base rate is 0.091, so always answering
"no" would give 0.909, more than the model and than both references.

## Recently decided, with the measurement that supports it

| decision | measurement |
|---|---|
| Input window of **7 days** | gains: 3 d -0.033; 7 d +0.065; 10 d -0.050; 14 d +0.001. Seven and fourteen are indistinguishable (margin 0.063 against uncertainty 0.090), so the cheapest one wins: 245 channels instead of 455. |
| The 13-14 August gap **is recoverable** | the AWS mirror of ECMWF Open Data has those days and goes back to at least mid 2023, with all 11 variables in the index. |
| The training is commanded from the site | every run is a separate process with its own folder and configuration, verified by starting a real one from the browser. |
| Every checkpoint carries the **fingerprint of the data** it was trained on | `data_fingerprint` records window lengths, catalogued and usable slots and the boundaries per split; `confronta_impronte` reports the deviation. It is needed because reingesting 2024 **shifts the fold boundaries**: without the fingerprint, models trained on different data would be compared silently. |

## Open problems

1. ~~The model loses on temperature against diurnal persistence.~~ **Solved and verified
   at full scale**: 2.917 against 3.160 degrees on the test set, a win at all nine lead
   times. The diurnal anchoring was the right fix.
1-bis. **The rain probability depends too little on the lead time.** The Brier of the
   model goes from 0.168 at the first lead time to 0.188 at the last, that is it worsens by
   12 % in three days, while naive persistence goes from 0.165 to 0.297, that is by
   80 %. At the **first** lead time the model therefore **loses** against simply
   repeating the last observation. The probability field is rich in space but almost
   static in time: it resembles a climatology conditioned on the initial state. It is the
   behavior predicted by the literature on the double penalty
   (`RESEARCH.md`): blurring minimizes the squared error on a chaotic field. It is
   fixed by changing the objective function, not the data. **This is now the most
   interesting open problem.**
1-ter. **On snow the model loses as a classifier**: F1 0.493 against 0.590. It has
   recall 0.818 against 0.595 but precision 0.352 against 0.585, that is it signals a lot
   and is often wrong. Its *probability* stays better though (Brier 0.066 against
   0.075): the information is there, it is the threshold that is shifted towards caution.
   Before "fixing it", decide whether a cautious alarm or a balanced classifier is wanted:
   they are different objectives.
2. ~~The site does not behave as it should.~~ **Solved.** Diagnosis carried out section by
   section with the times measured: the fold structure returned 12 690 rows, the table of
   the validation metrics was empty without saying so, the error map cost 46 s at every
   interaction and the model page read keys that the checkpoint does not write. All fixed;
   the Climate and Training pages added.
3. **The architectures are not distinguishable** from each other: the spread between the
   five variants is 0.024 degrees against a noise between seeds of 0.059. Declaring a
   winner would mean reading the seed.
4. **Vigo di Cadore is at 1463 metres in the model against 951 real ones.** No network
   change compensates 512 metres of elevation.
5. **The CDS token has to be rotated**: it was pasted in clear text in a conversation.

## Defects found and fixed, not to be reintroduced

Partial list, the most instructive ones. Details in `DECISIONS.md`.

- `paths.artifacts_subdir` did not affect `fold_dir`: every bench run wrote into the same
  folder. It broke the comparison on the days when a second training was running in
  parallel. Fixed with `paths.models_subdir` and two tests.
- `scripts/download_era5.py` had its own copy of the manifest reader, the strict one,
  while in `freshness` the tolerant one already existed. The backfill died on an old
  manifest.
- `persistence.py` rejected `complex64`, so the spectral variants were not saved. The
  right criterion is not "real" but "fixed size binary representation".
- The dashboard counted the **catalogued** slots instead of the ones present: 2862 instead
  of 1458.
- `.streamlit/config.toml` written by PowerShell with the BOM was ignored silently. It
  holds for any configuration file written by PowerShell.
- The dashboard was reachable from the network. Now it is bound to 127.0.0.1.
- `folds.parquet` freezes the window length used at the time of the ingestion. Making it
  longer afterwards caused reading starts validated for a shorter window, whose tails fell
  on slots never ingested: non finite loss from the first epoch and no checkpoint,
  silently. Visible only at 10 and 14 days (14 % and 33 % of the windows), invisible at 3
  and 7. Now `sample_starts` rechecks and a non finite loss raises.
- `model_copy(update=...)` **does not revalidate**: it would have accepted zero epochs and
  a negative learning rate from the web module. The parameters are rebuilt with
  `model_validate`.
- The variant name was not validated: a nonexistent name failed only at the construction
  of the network, after reading the data. Now the schema checks it.
- A process number, by itself, does not identify a process: they get recycled. The state of
  a run uses the pair number plus birth instant.
- The bench verdict on the days compared a difference between **means** with the
  dispersion of a **single** measurement, declaring real half of the noise.

## Where to restart from

`PLAN.md`, Phase 0. The steps are in order and each one says when it is finished.

Recommended order now that the evaluation is frozen:

1. **Ingest the 2024 already downloaded.** It has to be done now, not before: it shifts
   the fold boundaries and invalidates the numbers above. The data fingerprint will make
   the shift visible instead of silent. After the ingestion **all** the metrics have to be
   regenerated and this file rewritten.
2. **Attack the flatness of the rain probability** (problem 1-bis). It is work on the
   objective function. The spectral loss in `weighting.py` already exists but it is not
   active in the default configuration.
3. Fill 13-15 August from the AWS mirror and measure the departure of ERA5 against IFS on
   the overlap, which is now much wider.
4. Consolidate the twelve branches. **It requires a decision from the user**: no merge and
   no push have been performed.
