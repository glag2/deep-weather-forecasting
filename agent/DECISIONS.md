# Decision log

Why the project is built this way. Append only: a superseded decision is annotated as
superseded, not deleted, because knowing what was tried and did not work is worth as much
as knowing what works.

Every entry reports the **proof**, not the opinion.

---

## D1 — The data root is called `datasets/`

Windows is not case sensitive: `data/` would have collided with the `Data/` tracked in
the repository, mixing generated gigabytes and versioned sources. The rule in
`.gitignore` is anchored (`/datasets/`) because without the anchor it also hid
`src/dwf/data/`, which is code.

## D2 — Zarr for the tensor, Polars for the registry

The proposal to keep everything in Polars was evaluated. The tensor is a dense
dimensional array of hundreds of millions of cells: a columnar format would represent it
as a long table with the coordinates repeated for every value, multiplying the footprint.
Zarr preserves the shape and allows reading a crop without touching the rest.
Polars stays where it is good: the slot catalog, the download manifest, the metrics.

## D3 — The slots are not equally spaced

06, 12, 18 UTC are 6, 6 and 12 hours apart. Discovered because the correlation with the
lead time looked non monotonic, with maxima at positions 3, 6 and 9: it was not a
physical phenomenon, they were the multiples of a day. The label `lead x 6 ore` was
wrong.

Direct consequence: the serious reference is not repeating the last slot, it is repeating
**the same slot of the previous day**. Measured at 24 hours: naive persistence 4.535
degrees, diurnal persistence 2.401.

## D4 — The diurnal anchoring is the only effect outside the noise

The model predicts the departure from diurnal persistence instead of the absolute value.
On the bench: without anchoring 6.613 degrees, with anchoring about 3.625. That is about
fifty times the dispersion between seeds. No other architectural choice comes close.

## D5 — The architectures are not distinguishable, and no winner is declared

Five variants (convolutional, attention, spectral, recurrent, hybrid) cover the range
3.642-3.666 degrees, that is 0.024 of spread. Repeating the convolutional variant alone
with three different seeds: 3.652, 3.557, 3.665, that is a dispersion of 0.059.

**The noise is more than twice the signal.** Naming a winner would mean reporting which
seed was lucky. The variants all stay available in the registry; the default is the
convolutional one because it is the cheapest among the equivalent ones (99 seconds per
epoch against 428 for the recurrent one).

Consistent with the literature read: in `docs/ricerca.md`, arXiv:2407.14129 and
arXiv:2501.19374 report that the backbones saturate and that the gain comes from the data
and from the formulation, not from the block.

## D6 — The model loses on temperature, and that has to be said

Fold 0, test block, before the anchoring: t2m RMSE 4.45 for the model, 4.73 for naive
persistence, **3.16 for the diurnal one**.

The model wins clearly instead on the probabilities: rain Brier 0.182 against 0.274,
skill gain +0.193; snow Brier 0.061.

Reporting only the comparison with naive persistence would have given a false picture.

## D7 — Models are saved in `.npz`, not with pickle

A checkpoint is a file that can come from outside. With pickle, loading it means
executing it. The defense is `numpy.savez` read with `allow_pickle=False`.

Demonstrated with a genuinely malicious payload: under pickle it is executed, through the
project reader it is rejected.

The criterion is not "real numbers only" but **fixed size binary representation**. The
narrow formulation excluded complex numbers and prevented saving the spectral variants;
after verifying that NumPy handles them without pickle, they were allowed.

## D8 — The `sf > tp` anomaly is packing, not an error

In 12.26 per cent of the points the snow comes out higher than the total precipitation,
which is physically impossible. Cause: GRIB quantizes **each field separately** on
integers, so the two fields have different quantization steps.

Proofs: the violation never exceeds one and a half times the packing step, and its
correlation with the precipitation intensity is 0.013, that is absent. If it were a
physical error it would grow with the intensity.

The data is not corrected. It is true: if something does not add up, the error is ours.

## D9 — The ERA5 latency was probed, not quoted

Collection metadata: end at 2026-08-11. Real download probes: 2026-08-12 delivered,
08-14 and 08-16 rejected with HTTP 400. The five day latency is real.

For recent dates the CDS serves ERA5T, preliminary; definitive ERA5 arrives after two or
three months.

## D10 — The 13-14 August gap is filled from the AWS mirror

The ECMWF portal keeps only the last twelve runs, two or three days. But **the AWS mirror
of the same source keeps much more**: the archive goes back to at least mid 2023.

Verified on 2026-08-17: the 13 August run is present for all four cycles, step 0 of the
`oper` stream weighs 130.9 MB, and its index contains 187 fields including **all eleven**
variables of the project.

The scientific point remains: the IFS analysis is not the ERA5 reanalysis, and replacing
it in the most recent slots shifts the distribution exactly where the model is most
sensitive. The departure has to be measured in the overlap window before using the two
sources together.

## D11 — Every run isolates its own checkpoints

`paths.artifacts_subdir` lives under the data root and did not affect `fold_dir`: setting
it in the bench runs had no effect at all and all the runs wrote into `models/fold_00`.

The defect was invisible as long as the runs were sequential and with the same number of
channels, because each one read back what it had just written. It came out when a full
scale training was running in parallel and overwrote the checkpoint between the training
of a run and its evaluation: error
`il checkpoint attende 245 canali, la configurazione ne produce 335`.

Fixed by introducing `paths.models_subdir`, which enters `fold_dir`, with a check that
the resolved path stays under the models folder, because the value can come from the
command line.

## D12 — The site listens only on 127.0.0.1

At startup Streamlit also announced a network address: the dashboard was reachable from
other machines and it exposes internal structure and paths. Bound to the loopback and
verified with `netstat`.

The first configuration attempt had no effect because PowerShell had written the file
with the BOM. It is the second time the BOM costs time in this project.

---

Entries D13 onwards were added on 21/10/2026 from the chat history (`CHAT_HISTORY.md`). The
author's dated decisions of October are numbered D1-D7 **inside `todo.md`**: that numbering is
separate from this file and is referred to here as "todo D1" etc.

## D13 — Four slots per day, then 6-hour accumulations (22/08, 25/09, 06/10)

The August data had 06/12/18 UTC (unequal spacing, see D3). Model G moved to 00/06/12/18
(uniform 6 h). Then the rain accumulation was moved from 1 h before the slot to 6 h, because
IFS publishes cumulative precipitation in 3-hour steps and has no 1-hour value: the inputs and
targets must be built the same way in training and in operation. Store
`era5_slots_g_6h.zarr`, verified with no violation of `tp_6h >= tp_1h` on 3.76 billion cells.

## D14 — H (window_gist) instead of G, because of the architecture (25/09)

H beat G (val 6.82 vs 12.42, test MAE 0.87 vs 1.02 C, persistence 1.65). G2, G enlarged to
the same 7.3 M parameters as H, stayed ~30% worse than H at every epoch: the gap is not size.
Report: `research/2026-09-25_confronto_g_h_g2.md`.

## D15 — Loss corrected mid-campaign, results split in two groups (02/10)

`masked_mean` weighted some loss terms 9x relative to others (9 output slots). Fixed and
verified in float64; runs before 02/10 are compared only among themselves (`RUNS.md`).

## D16 — Recipe: H_4 EMA + H_9 gated attention + sun geometry, Muon per head (06/10-12/10)

Each element passed the adoption rule (val <= -0.5%, at least one physical metric <= -0.5%,
cost <= +5%, or equal quality and cheaper). Rejected on measurements: input noise (H_3),
per-variable embedding (H_5, H_5.1), drop path + LayerScale (H_7, +14%), attention sink + 3x3
refinement (H_8, -0.5% for +19%), slope and coast features. Muon, rejected on CPU on 18/09
(16-24x AdamW per update), adopted on the XPU per attention head: T -5.8%, wind -5.3%, rain
-4.9% (`h_6h_muon_testa`).

## D17 — "H puro", public sources, observed rain only (08/10, todo)

In operation H receives only past data: IFS analyses (the same kind of data as ERA5) and
IMERG Late observed precipitation. No forecast of another model enters as input, no hybrid
post-processing. IFS forecasts are archived only to verify against them.

## D18 — 150 epochs for the final run (14/10)

60 epochs improved on 40 by ~2% on every variable and T0 was still improving its physical
metrics at epoch 40; with cosine decay the stopping criterion does not choose the length. The
author refused intermediate limits ("non mettere limiti tipo 60").

## D19 — A12 trials: XSA, LayerScale and weight soup rejected (16/10-20/10)

40-epoch trials against T0 (val 2.9156, best epoch 31). Soup of the last 5 epochs: worse than
the best epoch (T +0.5% domain, +1.1% Dolomites). T3 LayerScale: +2.1% at epoch 27, worse on T,
wind and snow. T1 XSA: best 2.9361 (+0.7%), worse at every epoch. T2 MUDD pending.

## D20 — Validation in the main process, no heavy work next to a training (16/10)

Validation with its own loader workers cost ~9 GB on a 31 GB machine whose GPU uses the same
RAM; with evaluations and tests next to it a run died of `MemoryError` and another went three
times slower in swap.

## D21 — Parallel runs launched by hand, supervisor only for data (18/10)

The author preferred two trainings in parallel in two terminals to one queue. Measured: T1
4.7 s/step and T2 7.5 s/step together, ~2.9 s/step combined, same throughput as one run.

## D22 — Feed the GPU: prefetch thread, batched Muon, no host syncs (18/10)

py-spy showed 39-55% of the main thread in synchronous batch copies and ~1 s/step in Muon
launches. Prefetch to the device in a thread with pinned memory, Muon on stacks of same-shape
blocks (3.1 s -> 0.035 s per step on XPU, differences ~1e-6), `masked_mean` decided on the
device, per-step losses read at epoch end. bf16 measured: no speed-up, rejected.

## D23 — Project inside OneDrive (21/10)

The PC showed signs of failure; the author wanted a cloud copy. Moved by rename (239 GB,
324k files), pinned offline. Costs accepted: statistics recomputed at the first start of each
run (~50 min), `UV_LINK_MODE=copy`, quoted paths, OneDrive upload using RAM.

## D24 — 3-hour slots postponed (21/10)

Asked by the author. Costs: ~190 GB store, 42 input / 56 output slots, IFS analyses exist only
at 00/06/12/18, many 6-hour assumptions in code. Not before P; measure the value first
(todo B5).

Entries D25 onwards were added on 23/11/2026 from `todo.md`, the contract annotations
(`research/2026-10-06_contratto_prodotto.md`) and the dated reports in `research/`.

## D25 — MUDD off, no fine-tune on IFS inputs (24/10-25/10)

MUDD, clean rerun: best val 2.9210 against T0 2.9156 (+0.19%). Fine-tunes on IFS inputs,
validated with corrected IFS inputs (T0: 3.1611): F0 (half IFS) improves only at epoch 0
(3.1424) and then memorizes the ~11 months of IFS; F1 (IFS only) is worse at once; F2 without
the IFS-ERA5 correction is 3.2050, so the correction is needed. Per altitude with IFS inputs F0
worsens the Dolomites snow fraction above 1700 m by 7.4% [+4.5; +11.3]: no fine-tune on the
final model. IMERG latency (A7): 6 masked slots instead of 2 cost +0.1% val, masking unchanged.

## D26 — Two bugs of 27/10 and the rule "long runs only with a closed recipe"

`HybridOptimizer.load_state_dict` kept stale parameter groups, so every `--resume` froze the
Muon learning rate (fixed in afba72d): the readings of A4 (60 epochs) and T1 (XSA) are
confounded. Trials A and B had removed `tcc` from the inputs while the head stayed anchored on
the window `tcc` (fixed with `model.ancora_solo_ingressi`, rerun). The 7-day final run started
on 25/10 while satellites and loss were still being decided (the assistant's recommendation)
and was stopped on 27/10: a long run starts only when every trial that can change its data,
model or loss has been judged.

## D27 — Satellite clouds and snow replacing `tcc`/`sd` rejected, then added as inputs (01/11-03/11)

A (Meteosat cloud mask) and B (plus satellite snow) against T0 with IFS inputs: clouds -1/-3%,
but Dolomites snow +2/+4% and above 1700 m +8/+12%. Loss search for trial C: no winner (best
+0.25% against a 0.71% noise floor between controls), C not run. The author then made the
satellites additional inputs (`tcc`, `sd` kept, 02/11) and part of every recipe (03/11);
operational snow from VIIRS NOAA-20 because Suomi NPP stopped delivering on 02/11.

## D28 — 5-day horizon and pre-registered choice rule for P (02/11)

Decided before the 5-day results: 20 output slots (+6...+120 h), P metrics per lead day 1-5,
P from 01/12/2026 to 30/04/2027. A trial wins against its reference, with IFS inputs and ERA5
inputs as control, on the whole domain and the whole Dolomites, if at least one metric improves
with an interval that excludes zero, no secondary metric worsens by more than 1% and snow does
not worsen significantly. R: the frozen recipe trained on fold 82, ERA5 inputs, evaluated once.

## D29 — D and E rejected, upper-air inputs adopted (03/11-10/11)

D (weight decay 0.1 + input noise 0.03): val 2.9060 (-0.33%) but Dolomites snow fraction +4.05%
[+0.82; +8.10] with IFS inputs. E (snow threshold heads weighted, land only): Dolomites snow
+2.70% [+0.06; +4.98], above 1700 m +10.9%. Upper-air u/v 850 and 700 hPa and q 850 hPa: wins
(domain wind -0.97%, rain -0.19%, snow not significant; val 2.3759 against 2.4060); the author:
"piu' ingressi meglio e'". In P they come from IFS with their own correction (`_quota`).

## D30 — Noise between runs: judge the whole domain and the whole Dolomites (14/11)

A replica of the upper-air trial with another seed made 7 of 60 altitude-band cells and the
domain threshold heads (~1-2%) "significant" by chance, and the earlier final and T0 (same
recipe) differed by 13% above 1700 m. Bands and heads are descriptive; only the whole groups
decide.

## D31 — Stations as inputs kept by the author, then as points (14/11-16/11)

A22 (stations aggregated per cell) failed the rule; the author kept the stations anyway ("le
stazioni si tengono"). Audit: Bolzano exists only from 30/06/2021, present in 18% of the
training input slots against 100% of validation. A23 (each station a token with exact position
and altitude; all active stations of all networks, 1,470, ARPAV with its real-time API, random
stations switched off during training) won narrowly: Dolomites rain Brier -1.27% [-2.43; -0.19].
All stations stay verification truth in P: the forecast is compared with observations after
the issue time.

## D32 — The final run wins, epoch 45 frozen; snow correction A10 rejected (20/11)

Final = upper-air recipe + point stations, at most 200 epochs, learning rate halved on plateau,
stop after 30 epochs without improvement; best epoch 45 (val 2.3579). Against the upper-air
trial with IFS inputs: domain rain amount -0.41%, tcc -0.97%, wind -1.05%, snow -1.51%, t2m
-0.64%; Dolomites rain amount -1.28%, wind -0.96%; nothing worse than 1%. A10 (ERA5 -> observed
snow correction per altitude band) worsens the primary BSS at 1 mm by 0.032 [0.022; 0.045].

## D33 — No averaged weights; the extension is stopped (21/11)

The weights averaged over epochs 71-75 had lower MAEs than epoch 45 with IFS inputs, but the
author refused to freeze an average of epochs already overfitting. Extension 76-80 (constant
learning rate, input noise 0.03): val 2.416-2.431, none beats 2.3579. The rise after epoch 45
comes mostly from the wind NLL: the predicted spread shrinks faster than the errors, and input
noise does not cure it.

## D34 — P runs by itself; the freeze is checked every morning (21/11-23/11)

Scheduled task `\dwf\giornata_p` every day at 09:30 UTC (author, 21/11). Freeze on 23/11: 117
SHA-256 fingerprints in `configs/congelamento_p.json` (code of `src/dwf` and of the P scripts,
configs, weights, statistics, IFS corrections, statics, DEM, station list, packages), checked
by the P day every morning; frozen files pinned on the device. During P no existing module of
`src/dwf` is edited and the station stores are not rebuilt.

## D35 — Winter-only IFS correction rejected; point errors dominated by the grid (23/11)

The IFS-ERA5 correction is per cell and UTC hour, estimated on 184 days mostly of spring and
summer; at the PDI cell the corrected IFS inputs of February-March are 2.1 C (00 UTC) and
4.4 C (06 UTC) colder than ERA5, and the +24 h error follows that residual (correlation 0.79).
A correction estimated on 21/11/2025-25/01/2026 only fixes the PDI cell (+24 h MAE 2.02 ->
1.73 C) but worsens the Dolomites t2m by 2.25% [+0.9; +3.6] (above 1700 m +6.9%): freeze
unchanged. At the valley stations near PDI the +24 h |error| is P50/P90/P95/P99
1.75/4.16/4.74/5.92 C, while ERA5 with the same downscaling has MAE 2.05 C and the stations'
24 h persistence 1.71 C: a station-based correction, outside P, is the next lever.

## D36 — R opened once; P also saves the Dolomiti fields and is refrozen (23/11 evening)

The R tooling (`scripts/valuta_periodo_r.py`, tested on the validation of fold 82, plan in the
contract) was opened with the author's go-ahead at 22:02 UTC: 726 daily 00 UTC windows against
ERA5, persistence and the training climatology, then the winter 06 UTC windows against the
Meteotrentino snow fields; the opening is registered and cannot be repeated. The P day saved only
the series at PDI, so P could not be verified against ERA5 like R: the author chose to save also
the forecast fields on the box of the Dolomiti circle (`<emission>_<model>_dolomiti.npz`, 160
cells, ~0.2 MB) before 01/12. The forecast is unchanged; the freeze was rewritten (`0658be8`,
code `e9cfd41`) and only the fingerprint of `previsione_operativa.py` changed.

## D37 — P verified at all the stations of the Dolomiti circle and at the snow fields (24/11)

Pre-registered before 01/12 (contract, annotation of 24/11). Stations: all the input stations
of the circle inside the saved box (382: ARPAV, Bolzano, GeoSphere, DWD), by station elevation
band, with the point product (bilinear plus lapse rate) against the observations after the
emission; references IFS (indicative), diurnal persistence and climatology of the station, ERA5
as a measure of grid representativeness. Snow: the author first chose a second emission at
06 UTC, then corrected it to the expected SWE over the 24 h of the morning reading (06-06 UTC,
days 1-4) at the nearest cell, with POD, FAR, SEDI and MAE and no BSS of the heads, so no new
freeze is needed. Only Meteotrentino: the Alto Adige readings are not collected.

## D38 — The 1-km INCA nest costs the coarse grid (25/11-02/12)

The author wanted the GeoSphere INCA analysis (1 km, hourly) inside the model without losing its
resolution, with 1-km outputs of t2m, td2m, u10 and v10 and no rain output (25-26/11). It was
built as a second grid of 4-km tokens over the INCA box around PDI, exchanging with the coarse
tokens after each of the four blocks, with the exchange and the 1-km head initialised at zero and
the head anchored on the INCA diurnal persistence (`0fb0d2b`); it is off in the frozen models and
P was refrozen bit-identical (`490444c`). INCA rain stayed out of the inputs by a rule fixed before
the check (the INCA/ARPAV ratio had to stay within ±25% across 2012-2026; it ranged 0.32-0.86).
The trial with the final recipe was stopped by the author at epoch 75 on 02/12 (best epoch 52).
With IFS inputs (rule of 02/11) the coarse grid loses against the final run: no metric improves,
the snow fraction over the domain (+1.07%) and the rain amount over the Dolomites (+1.92%) get
worse, and so do the snow heads over the Dolomites on day 1 (1 mm +7.5%, 10 mm +11.0%), all with
intervals excluding zero; ERA5 inputs agree. The nest is not adopted in this form. A likely cause,
not yet tested, is the two-way coupling, through which the 1-km loss also pulls the shared coarse
weights. The 1-km temperature itself beats the current point product at the independent ARPAV
stations on days 1-3 (-14.8%, -10.8%, -8.0%), but not significantly at the four stations within
10 km of PDI, where INCA is 1.07 C too warm. With ERA5 inputs the two are equal at ARPAV (-1.3%
[-6.7, +4.5] on day 1): the gain comes from the INCA anchor, which does not suffer the IFS input
shift (final day-1 MAE 2.07 C with IFS inputs, 1.78 with ERA5; nest 1.76 with both), so it holds
in operation, where the inputs are IFS. Proposed next step, for the author to decide: a
one-way nest on top of the frozen final model, after P or in a separate working copy. Report:
`research/2026-12-02_innesto_inca_esito.md`.

## D39 — The nest runs every day alongside the final run (02/12)

The author chose to keep P on `h_6h_5g_finale` and to run the nest (`h_6h_5g_innesto`, epoch 52)
every day as well, outside P, for its 1-km outputs. The P day computes it after the final and
safety models (`giornata_p.ps1 -ConfigAggiuntiva`, `2729c26`): the operational script reads INCA
from the training stores on the same slots, records how many INCA slots it found, saves the 1-km
fields as `<emission>_h_6h_5g_innesto_1km.npz` (t2m, td2m, u10, v10, t2m spread, int16
hundredths) and adds to the table the series of the 1-km cell nearest PDI, with t2m brought to
the real height. Final and safety outputs stay identical (CSV and npz compared on 02/12 00), and
P was refrozen (`29e4868`). Its coarse-grid fields are not a P product (D38).

## D40 — IFS forecasts as inputs of a local correction, outside P (02/12)

The first station check against IFS (24-26/11, three dry-run emissions) had the model behind IFS
on temperature from day 4, in the low valleys and on rain and snow. The author then decided to use
the IFS forecasts as inputs and build on top of them, to beat IFS at least locally. The rule of
D17 (operational inputs are analyses and observations only) is lifted for this product only; P
stays frozen on the final run. Choices of the author: a statistical correction at the 382 input
stations of the Dolomites circle and at the Meteotrentino snow fields, trained on their
observations (`scripts/correzione_locale.py`); temperature, rain and snow together; IFS history
from ECMWF Open Data (00 UTC runs since 29/02/2024, +6...+120 h, t2m tcc u10 v10 tp sf on the box
of the P Dolomites files, `scripts/scarica_storico_ifs.py`), kept under 1 GB on disk; nothing
deleted to make room. The history comes from the Microsoft Planetary Computer copy, because the
AWS mirror answers 503 SlowDown to every GET; on 06/10/2026 its decoded fields equal those of the
local archive. tcc and sf are published only from 21/11/2025 (NaN before), so the rain model uses
IFS rain and the station's climatological frequency, without cloud cover, and IFS snow exists
only from that day. Rule fixed before any result: on the rolling-origin test (monthly
refits on earlier days only, with the days whose observations reach the test month left out) from
01/09/2025 to 30/11/2026, the correction beats IFS locally if, over all the 382 stations, the t2m
MAE of days 1-5 and the Brier of 6-h rain occurrence are both lower than IFS with 95% intervals
(5-day block bootstrap) that exclude zero, and no elevation band has a t2m MAE more than 2% above
IFS. The 24-h rain MAE and the snow fields are descriptive. Only then does it run every day next
to P. A mechanics check on November 2026 with 20 training days from the local archive ran before
the history was complete; nothing was changed after it.
Review of the evening of 02/12, before any result of the test or of the development months:
- the station stores are float32, so a reading of exactly 0.1 mm, once read as float64, passed the
  0.1 mm threshold in `verifica_p_stazioni.py` (observed occurrence, persistence, climatology) but
  not in the correction. Both now use `soglia_osservata_mm` (threshold + 1e-6 mm), the documented
  "> 0.1 mm" event. On 24-26/11 the two scripts give identical IFS, persistence and climatology
  scores (t2m MAE 2.364, 6-h Brier 0.112, 24-h MAE 1.925); the dry-run Brier moves from 0.193 to
  0.199 for H and from 0.110 to 0.112 for IFS;
- each variable has two variants. The base is the model above. The rich t2m adds the seasonal
  modulation of the IFS anomaly, the IFS 10-m wind and the error of yesterday's run at the same
  hour (already observed at emission); the rich rain adds the IFS rain maximum over the
  neighbouring cells and leads. The variant used in the test is chosen on the development months
  January-August 2025, with the same rolling origin: the rich one only if it lowers the t2m MAE or
  the 6-h Brier over all stations, days 1-5, by at least 1%. The test rule does not change.

Morning of 03/12, still before any result:
- 15 runs of 26/01-09/02/2025 are in neither copy: the Planetary Computer has their indexes but
  not their GRIB files (404; 03/02 has neither), and the AWS mirror answers 503 SlowDown to 85% of
  the GETs. They are recorded as absent (`scarica_storico_ifs.py` now treats a missing GRIB like a
  missing index instead of retrying it) and drop out of the development months only (05/12: the AWS
  mirror does have them; they are downloaded only after the D41 test, because they would change
  the D41 training windows and the D40 results);
- `correzione_locale.py` ends by printing the verdict of the rule (`esito_della_regola`), from the
  same bootstrap replicates as the tables; nothing in the computation changes.

Outcome (03/12, 989 IFS runs from 29/02/2024 to 28/11/2026, 15 test months 09/2025-11/2026, log
`%TEMP%\dwf_bench\correzione_locale_d40.log`): the rich variants were chosen on the development months
(t2m MAE -4.20%, Brier -2.29% vs base). The correction beats IFS under the rule: t2m MAE of days 1-5
over the 382 stations 1.452 vs 2.218 C, -34.5% [-36.6, -32.2]; 6-h rain Brier 0.086 vs 0.183, -53.2%
[-55.7, -50.9]; every elevation band better (-26.0% below 700 m to -48.3% above 1700 m); within 10 km
of PDI t2m -38.6%. Descriptive: 24-h rain MAE -10.9% [-14.8, -7.1]; at the snow fields MAE equal
(3.84 vs 3.81 mm) but fewer 10-mm events caught (POD 0.33 vs 0.51). Caveats: IFS enters as the raw
deterministic point product (t2m bias -0.64 C, rain as 0/1, so its Brier is worse than climatology,
0.138): much of the gain is calibration, which the rule did not separate. Next step per D40, for the
author: run it every day next to P.
Note of 05/12: 382 stations are listed; in each test month 6,680-6,758 station-lead combinations have
temperature (334-338 stations' worth over 20 leads) and on average 324.7 stations report per day and
lead (log above, lines 13-30: 2,948,392 pairs over 454 days x 20 leads); the rule was applied to all
stations with data.

## D41 - WindowGist with INCA and IFS forecasts as inputs, at 1 km, with rain and snow (03/12)

Author's choices (03/12): a third model, WindowGist with INCA plus the IFS 00 UTC forecasts as new
inputs, fine-tuned from the INCA version (epoch 52), aiming to beat IFS at 1 km. Outputs at 1 km:
2-m temperature, 10-m wind and dew point, plus precipitation with rain and snow kept apart, at high
resolution. Judged both at the ARPAV stations (independent of INCA) and on the INCA pixels, with a
rule to be fixed before any result. Not a P product: P stays frozen until 30/04/2027.
Feasibility (code reading, 03/12): it can be built from new files only (new files are only listed by
the freeze check; never write into `models/h_6h_5g_innesto`, which runs daily next to P): IFS
forecasts as extra INCA input channels with zero-initialised weights, a dataset subclass, its own
fine-tuning script and config without new keys. Only ~676 training windows (00 UTC runs from
29/02/2024, 15 missing), 50 validation windows; the IFS training period overlaps R and the D40
test, so neither can judge this model. Precipitation (web search, 03/12): no open observed 1-km
product splits rain and snow. Candidate target: the Protezione Civile radar SRI (1 km, 5 min,
archive IT-DPC-SRI 2010-2025 and live API, CC BY-SA 4.0), possibly scaled by JRC EMO-1 (1.8 km,
6 h, station-based, yearly updates), split into rain and snow with the wet-bulb temperature from
INCA t2m and dew point; INCA rain is far too low in Veneto. First step: a one-week test of the radar
against the ARPAV gauges with a pass rule fixed in advance.
Radar test (03/12, `scripts/prova_radar_dpc.py`, week 15-21/11/2025 chosen on the gauges alone, 56 ARPAV
gauges, 1,560 six-hour pairs; rule: ratio of sums 0.75-1.25, r >= 0.75, no altitude band ratio < 0.6):
FAIL on bias only. Raw SRI is 1.42 times the gauges (bands 1.50 / 1.31 / 1.40) with r = 0.88; INCA v1
is 0.55 with r = 0.74. SRI tracks timing and pattern well but reads ~40% high in rain (1.45), less in
snow (1.21, r 0.65). Next: a second week to see if the excess is systematic, then a gauge- or
EMO-1-based adjustment judged with a new rule fixed before its result.
Plan v1, fixed before any training (03/12, author: "facciamolo"):
- Outputs v1: the existing 1-km heads (2-m temperature, dew point, 10-m wind). Precipitation joins in v2,
  once a target passes its own test (radar: second week, then a gauge-based adjustment).
- Inputs: everything the INCA version reads plus the IFS 00 UTC run of the reference day: t2m, u10, v10 and
  6-h precipitation at steps 6-120 h (the 20 lead times), bilinear from the 0.25 deg box onto the 1-km INCA
  pixels, normalised like the matching INCA channels (precipitation like the coarse tp), plus one
  availability channel. tcc and sf are left out (missing before 21/11/2025). No run: zeros, availability 0.
- Start: epoch 52 of the INCA version with the INCA embedding widened by zero weights (step 0 must equal
  epoch 52 on a real window). Only the INCA part trains (embedding, its blocks, both exchanges, 1-km head);
  the rest stays frozen. Same losses and weights as the INCA run, ERA5 inputs as in its training, IFS
  channels dropped at random in 10% of training samples.
- Data: fold-94 training windows at 00 UTC with a run (29/02/2024-19/01/2026, ~676); validation: the
  00 UTC windows of 01/02-02/04/2026 with a run (~50).
- Optimiser: AdamW at the learning rate in effect at epoch 52 of the INCA run, constant; at most 30
  epochs, patience 6; selection = lowest validation 1-km loss. No training 09:00-10:30 UTC (P day).
- Test, once, after selection: fold-94 test block (00 UTC windows of 10/04-08/07/2026 with a run, ~80),
  inputs as in operation (IFS analyses with the P correction, INCA-v1 at the reference time, IFS 00 UTC
  run). Truths: ARPAV stations in the INCA box (independent of INCA; 1-km temperature brought to station
  height as in `valuta_innesto.py`) and INCA-v1 pixels at each lead time. Competitors: raw IFS (point
  product: bilinear plus -0.56 K/100 m from the 0.25 deg orography) and the INCA version (epoch 52) with
  the same inputs.
- WIN if the 2-m temperature MAE over days 1-5 has a 95% block-bootstrap upper bound (5-day blocks) below
  0 for the relative difference against BOTH IFS and the INCA version, on BOTH truths. Dew point and wind
  speed: reported with intervals, guard = not worse than the INCA version by more than 2% (point
  estimate). Per-day, altitude-band and ERA5-input results are descriptive and cannot overturn it.
Clarifications before the first training epoch (03/12): weight averaging as in the INCA run (EMA 0.999,
the project's MediaEsponenziale on the INCA part; validation, selection and `best` use the averaged
weights); learning rate read from the INCA run = 3e-4 (no plateau reduction before epoch 56); gradient
clipping 1.0 on the trainable part. Built from new files only (`src/dwf/data/corse_ifs.py`,
`src/dwf/models/window_gist/corse_ifs.py`, `scripts/rifinisci_corse_ifs.py`, config
`h_6h_5g_innesto_corse_ifs.yaml`): 676 training and 50 validation windows, 3,030,848 trainable weights of
13,590,897; step 0 equals epoch 52 exactly (max difference 0 on coarse and 1-km outputs).
Test script fixed before any training result (04/12, `scripts/valuta_corse_ifs.py`): the 2% guard on dew
point and wind speed is binding (if it fails, the model does not win); dew point and wind are judged on
the INCA pixels only (the ARPAV reader has temperature and rain); IFS orography = ERA5 static z, as in
the D40 point product; ARPAV stations within 1 km of an INCA pixel, as in `valuta_innesto.py`; the
ERA5-input control runs inside the one-shot test (descriptive). The test refuses to run before the
fine-tuning has finished and never overwrites its result.
Author's change before any result (04/12 evening): the fine-tuning follows the project's 200-epoch logic
from its config (at most 200 epochs, plateau lr x0.5 after 4 epochs without improvement, floor 0.05,
early stop after 30), monitored on the validation 1-km loss as before; it resumes after epoch 6 (epochs
0-6 ran at constant lr 3e-4 and every one improved, so the replayed plateau state is identical). The
supervisor board shows it like the other runs.
Clarifications of 05/12 (adversarial review, at epoch 26, before any test result):
- the test's paired intervals are the block jackknife-t of D44 instead of the block-bootstrap percentile,
  on 10-day T0 blocks (8 blocks; author's decision of 05/12 night, D44) instead of 5-day ones; the WIN
  rule is otherwise unchanged;
- the IFS analyses in the test inputs are corrected with a refit of the P correction that leaves out
  the whole test block 10/04-08/07/2026 (`datasets/correzione_ifs_era5_senza_test_d41_quota.npz`,
  sha256 3b2c88d4...a069; the same procedure reproduces the P file byte for byte); the test refuses a
  correction whose recorded excluded range does not cover its inputs. The fine-tuning itself reads
  ERA5 analyses and raw IFS run channels, with no IFS-to-ERA5 correction;
- `--test-unico` always computes the ERA5-input control in the same run.
Clarifications of 06/12 (author, after the end of the fine-tuning and before any test result):
- the truth at the ARPAV stations is the value at the instant of the slot, estimated as the mean of
  the two hourly means around it, (m(t) + m(t + 1 h)) / 2, missing if either hour is missing
  (`dwf.osservazioni.verita_agli_slot`). ARPAV publishes the mean of the hour ending at t, while the
  three forecasts are instantaneous; over the test period that mean differs from the estimate by
  -0.9 K at 06 UTC and +0.8 K at 18 UTC on average (195 stations, observations only). The station
  truth cache is version 3;
- in the one-shot run the outcome file is written before any number is printed.
Clarification of 06/12 evening (author, before any test result): the "IFS at the point" competitor
brings the IFS 2-m temperature to the point height from the IFS orography, the height that temperature
refers to, instead of the ERA5 static z (line "IFS orography = ERA5 static z" above): surface
geopotential `z` / 9.80665 of the 0.25 deg open-data run of 15/04/2026 00 UTC (step 0, GRIB message
sha256 496975b7...7e4f; the same field, value by value, in the 03/07/2026 run after Cycle 50r1) on the
box nodes, in `datasets/orografia_ifs_0p25_dolomiti.npz` (sha256 24456e3f...900e, written by
`scripts/scarica_orografia_ifs.py`). The two heights differ by 115 m on average in absolute value
(-398 to +479 m). Bilinear interpolation, -0.56 K/100 m, points and windows are unchanged; the test
refuses to run without that file or if its nodes differ from those of the runs.
Outcome of the one-shot test (06/12, 19:37-19:58 UTC, after the P re-freeze;
`datasets/valutazioni_corse_ifs/esito_test.json`; report `research/2026-12-06_corse_ifs_esito.md`; 80
windows, 8 blocks of 10 days): NOT WIN. 2-m temperature MAE over days 1-5: against IFS 1.866 vs 1.800 K
at the ARPAV stations, +3.7% [-7.8, +16.5], and 1.672 vs 1.843 K on the INCA pixels, -9.3% [-23.2, +7.1]
(not met); against the INCA version -9.0% [-13.2, -4.7] at the stations and -10.8% [-14.3, -7.1] on the
pixels (met). Guards met: dew point -4.4% and wind speed -3.3% against the INCA version. Descriptive:
better than IFS on days 1-2 (pixels -39.3% and -24.9%), worse on days 4-5 (stations, day 5: +19.4%
[+6.6, +33.7]); with ERA5 inputs +3.2% at the stations and -9.8% on the pixels against IFS. Limits: 8
blocks, below the 10 the project treats as enough for a firm decision; a single spring-summer block; the
IFS orography bytes came from the Planetary Computer copy of the open data (the AWS mirror answered
503), their content fixed by the sha256 above. Consequence: the IFS runs as 1-km inputs improve on the
INCA version but do not beat IFS; D41 stays a research model, outside P.

## D42 - Archive the 1-km C-LAEF forecasts over the Dolomites from 04/12/2026 (04/12)

No 1-km IFS exists: IFS runs at about 9 km (ENS control since Cycle 50r1), its open data are 0.25 deg
(0.1 deg only from 20/10/2026), and the DestinE 4.4-km runs keep 15 start dates behind upgraded access
(web research 04/12). Open 1-km forecasts covering the box: GeoSphere C-LAEF AlpeAdria (1 km, +60 h
every 3 h, rain and snowfall apart, CC BY 4.0; the Data Hub keeps the last 6 runs, no archive) and
MeteoSwiss ICON-CH1-EPS (1 km, +33 h, 24 h retention, native icosahedral grid). Histories with lead
times at about 2 km are scarce (ICON-2I on MeteoHub 29/09/2024-26/05/2025; Open-Meteo keeps stitched
series without lead times). Decision: archive the C-LAEF 00 UTC run from today
(`scripts/scarica_claef.py`, task `\dwf\claef` hourly from 05:15 UTC, `datasets/claef_pdi/`, ~3 MB
per run): 2-m temperature and humidity, 10-m wind, cloud cover and snow limit every 6 h, 6-h rain,
snowfall and total precipitation, on 45.75-47.47 N 10.9-14.0 E (191 x 230 cells). It is a competitor
in the live comparison at once and a 1-km input once a season is archived. Not a P input.

## D43 - P freeze moved to 20/12/2026 to fix the review findings (05/12)

The fixes of the 03/12 code review (`agent/research/2026-12-03_revisione_completa.md`, R01-R21) were
applied overnight on 05/12 also to 11 files frozen for P, so the 05/12 09:30 UTC P run used modified
code (giornata_p: "le previsioni di oggi non sono del modello congelato"). Author's decision (05/12):
the new deadline to freeze P is 20/12/2026; until then the P code and models may change, with tests and
a recorded re-freeze (`congela_p.py`) after each validated change set. The daily forecasts from 01/12
until the freeze are a dry run; the prospective verification counts from the first emission after the
freeze (at the latest 21/12/2026) to 30/04/2027.
Status 05/12 evening: all 21 findings fixed and tested (commits 4a18a35, 4cb8229, 2678c82, 8684258,
59d1309, d54e331 overnight; 08ffd1f, b266456, e711375, b3d5e0c, 8b01e6e in the afternoon). By design R10
changes the published temperature spread (sigma) and R12 the 1-km quantisation; the resume plan of the
running D41 fine-tuning is unchanged. The re-freeze follows the full test suite.
Adversarial review of 05/12 evening (inspectors and fixers in rounds, registry
`%TEMP%\dwf_bench\avversaria\registro.md`): round-1 fixes in afc629c, 58bc263, 0029d51, 8959593,
1932031 and the next commits; several touch files frozen for P, so the re-freeze waits for the end of
the review rounds and a full suite.
Author's decisions of 06/12, before the freeze: (1) in the station verification of P the truth for
sources that publish hourly means is the same instantaneous estimate as in the D41 test (ARPAV; no
MeteoSwiss station is in the P area); GeoSphere, Bolzano and DWD already give the value at the full
hour; precipitation and the model inputs do not change. Climatology uses the same estimate;
persistence uses only observations available at the emission time. Numbers already published (D38,
D40, the 23/11 valley-station percentiles of the final run, the hindcast comparison with IFS on slides
11-12 and the 1-km station table of slide 13) keep the hourly mean, with this note.
(2) The daily P run also starts at 13:30 UTC (same idempotent task) and ends with an error when
today's emission was not computed. (3) The archive of IFS forecast steps keeps all runs and steps.
(4) No action on the disk for now: C: is below the 3 GB floor of the IMERG and quota downloads (the
Windows page file has grown to 60 GB), so those downloads are refused. (5) Evening: P is re-frozen on
the evening of 06/12 after the review rounds and a full suite, so it counts from the first 00 UTC
emission after the freeze (07/12/2026) to 30/04/2027, knowing that with the disk below 3 GB the first
emissions may have no forecast. The hindcast comparison with IFS on slides 11-12 keeps its IFS height
from the ERA5 static z (see the D41 clarification of 06/12 evening), with this note.

## D44 - Paired relative differences judged with a block jackknife-t interval (05/12)

The adversarial review (finding val-01) measured the 95% block-bootstrap percentile interval used so
far on synthetic series with the project's block counts: it covers 89-93% at 10-30 blocks, too narrow.
From 05/12 every paired relative difference (candidate against reference error on the same windows)
uses one shared function, `dwf.valutazione_quota.intervallo_variazione_relativa`: block jackknife on
the log of the ratio of sums with a Student t quantile on blocks - 1 degrees of freedom (commit
0029d51). In the simulations of 05/12 (`%TEMP%\dwf_bench\avversaria\fix_eval1\simula_intervalli.txt`,
4,000 trials per row) its coverage at 10, 16 and 30 blocks is 94.5-94.8% with normal errors and
93.2-96.2% over the scenarios with independent blocks and a near-normal statistic; 90.0-92.3% for
rare-event Brier scores, 92.2-93.2% for small samples with a large effect, like PDI (+25%), and lower
when adjacent blocks are correlated. Past blocks do
not change (5 days of emissions or windows); the percentile stays only to reproduce past numbers
(`intervallo_percentile_storico`).
Decisions already taken stand as taken, with the method of their time. Recomputed from the saved
evaluation sums (`scripts/presentazione/grafici_decisioni.py`, `confronto_ifs.py`), these intervals
now include zero: A23 stations as tokens, Dolomites rain Brier -1.27% [-2.63, +0.11] (was
[-2.43, -0.19]); D, Dolomites snow +4.05% [-0.28, +8.57]; E, Dolomites snow +2.70% [-0.14, +5.62] (D and
E also failed the 1% temperature limit); the 1-km output of the INCA version at ARPAV on day 3, -8.0%
[-17.3, +2.2]; in the hindcast comparison with IFS (06/10-27/11), Eastern Alps temperature on day 2,
+10.1% [-0.6, +22.0], and PDI rain on
day 3, +48.9% [-10.3, +147.2]. The D38 coarse-grid losses still exclude zero (domain snow +1.07%
[+0.11, +2.03], Dolomites rain amount +1.92% [+0.35, +3.52]). The D41 test and the P verification
use the new interval.
Block length, author's decision (05/12 night, before any D41 test or P verification result): on the
D41 truths adjacent 5-day blocks are correlated (lag-1 block correlation +0.32 at the ARPAV stations,
+0.41 on the INCA pixels; simulated coverage of the 95% interval 86.5% and 69.5%; round-2 report
`%TEMP%\dwf_bench\avversaria\round_2\valutazioni\rapporto.md`), and in the hindcast comparison with IFS
+0.26. So the D41 one-shot test uses 10-day blocks of T0 (8 blocks; simulated coverage about 92.5% and
83%) and the prospective P verification uses 10-day blocks of emissions. Numbers already published
keep their 5-day blocks with this note; with 10-day blocks the hindcast temperature difference of
days 1-5 against IFS becomes [-6.9, +40.8] and no longer excludes zero (rain stays [+4.8, +26.2]), so
slide 11 no longer calls it significant.
Confirmation of 06/12 (before any D41 test or P verification result): the author weighed 5-day blocks
for the D41 test again (16 blocks, more degrees of freedom) and kept 10-day blocks after seeing the
coverage above. 8 blocks are below the 10 blocks the project treats as enough for a firm decision;
the D41 report states this as a limit.

## D45 - INCA inside the same blocks, trained from scratch, pre-registered to replace the final run (07/12)

Author's request (07/12): INCA must be part of the input and output of the default model, not a
nest between layers, with a new 200-epoch run; the result must be able to replace the final run in
P (one-shot rule fixed now, before training; if it wins it replaces the final run before 20/12 and P
restarts from the new freeze); design chosen by the author: one network, INCA inside the same blocks
from the start. Built as `dwf.models.window_gist.inca_integrata` (`model.innesto_integrato`, config
`configs/h_6h_5g_inca_integrata.yaml`): the 1-km INCA inputs become 4-km tokens as wide as the coarse
ones (256 channels) with a learned resolution vector, and go through the same four blocks with the
same weights: windowed local attention on their own grid, one global attention whose keys are the
compressed coarse blocks, the coarse tokens around the box and the compressed INCA blocks (RoPE
positions in coarse-token units), the same feed-forward; the coarse grid reads INCA through the same
keys from the first step. A 1-km head after the shared output norm predicts t2m, td2m, u10 and v10
like the INCA version. 12.09 M parameters (final run 10.57 M, INCA version 13.43 M). Everything else
is the INCA version's recipe (D38): fold 94, seed 1234, same data, losses and weights, INCA off for
10% of the training windows, at most 200 epochs, step halved after 4 epochs without improvement
(floor 0.05), stop after 30. Known risk, stated before training: D38 blamed the two-way coupling for
the INCA version's coarse-grid loss, and here the 1-km loss reaches every shared weight.
Rule (one shot, on the best epoch by validation loss, as for every earlier candidate; the fold-94
test block is not used):
(1) Coarse grid against the final run (epoch 45): the rule of 02/11 (D28) exactly as in D32 and D38,
200 validation windows, IFS inputs decide and ERA5 inputs are the control, whole domain and whole
Dolomites, 5-day blocks with the D44 interval. It passes if at least one metric improves with an
interval excluding zero, no secondary metric worsens by more than 1% and snow does not worsen
significantly.
(2) 1-km temperature against the INCA version (epoch 52): `scripts/valuta_innesto.py` extended to
compare two 1-km heads, IFS inputs, the same windows, at the independent ARPAV stations with the
instantaneous truth of D43 (1), days 1-3, 5-day blocks with the D44 interval. It passes if the MAE of
days 1-3 together is at most 1% above the INCA version and no day is worse with an interval
excluding zero. td2m and wind are reported, not judged.
Win = (1) and (2): the new model replaces the final run in P and the daily 1-km run of the INCA
version, with a re-freeze by 20/12; P then counts from the first 00 UTC emission after it. Otherwise
P keeps the final run. If the run has not stopped by 16/12 12:00 UTC it is judged with its best epoch
at that time, so that the decision and a re-freeze fit before 20/12.
Re-freeze of 07/12 12:02 UTC, before the run (`10c0de4` Unfreeze, `2e25564` Refreeze, 129
fingerprints, full suite green): monotone IFS cumulative rain (dati-07), mid-epoch snapshots
(nucleo-02), the `innesto_integrato` option, and the P day now stops the D45 run instead of the ended
D41 one when it needs memory. P counts from the first 00 UTC emission after the freeze of 07/12/2026 to 30/04/2027. The run
starts from the hourly task `\dwf\addestra_inca_integrata`.
Stopped on 07/12 at 17:58 UTC after epoch 3 (validation 3.6468, falling) by the author's decision, to
free the XPU for D46; not judged. The hourly task is disabled; its weights stay in
`models/h_6h_5g_inca_integrata`. At the time the PC was paging (0.9 GB of RAM free, about 12,000
pages/s): epoch 3 ran at about 4.6 s per batch instead of 2.2.

## D46 - Raw inputs with the IFS correction beside them, on the D45 recipe, from scratch (07/12)

Author's decisions (07/12, about 17:30 UTC), before any result: fix the gap between training inputs
(ERA5) and operating inputs (IFS analyses), the largest loss measured so far (final run, day 1 at the
ARPAV stations: 2.07 C with IFS inputs against 1.78 with ERA5, D38); the corrections are added to
the input and do not replace it, so that the raw data are always available; D45 is stopped to free
the XPU; the new run starts from scratch on the D45 recipe; the IFS - ERA5 differences also come from
the 0.25-degree Open Data history from 29/02/2024. Two changes against the final run (INCA inside
the blocks and the new inputs) are judged together, so a loss cannot be split between them.
Built in `configs/h_6h_5g_grezzi.yaml` on the branch `ingressi-grezzi`, in a separate worktree, so
that the code frozen for P does not change:
- inputs: the 18 state variables stay raw, ERA5 in training and IFS analyses without correction in
  validation and in operation. Beside them, for each variable, the expected IFS -> ERA5 correction at
  the UTC hours of the last input slot and of the three before (72 channels; the slot k steps back
  uses channel k mod 4), divided by the variable's standard deviation, so that raw + correction is
  the corrected analysis also after normalisation; and one provenance channel, 1 with IFS analyses
  and 0 with ERA5, where the corrections are 0. Input channels go from 687 to 760, parameters from
  12.09 M to 12.49 M.
- correction (`scripts/stima_correzione_mensile.py`, `datasets/correzione_ifs_era5_mensile.npz`): for
  each variable, cell, UTC hour and month the mean IFS - ERA5 difference over the three months
  centred on it, interpolated linearly between month centres; where those three months have fewer
  than 60 instants at that hour (tcc, sd) the mean of the whole year.
- training: half of the windows (`differenze_ifs_probabilita` 0.5) get a real sequence of 21
  consecutive IFS - ERA5 differences on all 18 variables, starting at the same UTC hour and weighted
  towards the same season (sigma 30 days), with provenance 1 and the correction; the other half stays
  ERA5 with provenance 0. Targets are always ERA5 over the whole history, unlike the fine-tunes of D25,
  which reused about 11 months of IFS windows and memorised them. Differences
  (`scripts/costruisci_differenze_complete.py`, `datasets/differenze_ifs_era5_complete.zarr`): every
  6 h from 29/02/2024 to 31/07/2026, the last usable ERA5 slot, without the fold-94 validation and 30 slots on
  each side (25/01-09/04/2026); before 21/11/2025 from the Microsoft Planetary Computer copy of ECMWF
  Open Data (the AWS mirror answers 503), then from the local IFS store. Open Data had no tcc and sd
  before 20/11/2025 and no 2d before late 2024: there the variable stays ERA5 and its correction 0.
- validation, which picks the epoch: the same 200 windows with the real raw IFS analyses, the
  correction and provenance 1.
- everything else as D45: fold 94, seed 1234, data, losses and weights, INCA off for 10% of the
  training windows, at most 200 epochs, step halved after 4 epochs without improvement (floor 0.05),
  stop after 30.
Known limits, stated before training: (a) the epoch is chosen on the same windows, with IFS inputs,
that then decide rule (1), while earlier candidates were chosen with ERA5 inputs; (b) the differences
span the IFS cycles 48r1, 49r1 and 50r1, and the correction is their mean, while P runs on 50r1 or
later; (c) tcc and sd have IFS errors only in about a fifth of the augmented windows.
Rule (one shot, on the best epoch by validation loss; the fold-94 test block is not used): (1) and
(2) exactly as in D45, where IFS inputs mean raw IFS analyses with the correction and provenance 1
for the new model and corrected IFS analyses (as in P) for the final run and the INCA version, and
the ERA5 control means provenance 0 for the new model. Win = (1) and (2): the new model replaces the
final run in P and the daily 1-km run of the INCA version, with a re-freeze by 20/12, and P then
counts from the first 00 UTC emission after it; otherwise P keeps the final run. If the run has not
stopped by 16/12 12:00 UTC it is judged with its best epoch at that time. Before the judgement the
operational forecast and the evaluation scripts must read raw IFS analyses with the correction.

## D47 - Rule (2) of D46 judged on the upper bound of the interval (December 2026)

Author's decisions (December 2026), before any evaluation of D46: the judgement tools
(commits `6d7e4eb`, `7c76aaf` and `18516e6` on the branch `giudizio-d46`) had only run on synthetic
data. Rule (2) of D45, which D46 reuses, is read as follows:
- the MAE of days 1-3 together passes if the upper bound of the D44 interval of the paired relative
  difference against the INCA version is at most +1%, bound included; the point estimate, first
  implemented the same day, is no longer enough;
- "no day is worse with an interval excluding zero" concerns days 1-3; days 4-5 are reported, not
  judged;
- a quantity whose interval cannot be estimated is judged on its point estimate alone (the interval
  collapses onto it): a day is then worse if its estimate is above zero, and the 1% condition
  applies to the estimate. Without any pair there is no estimate either, and the rule does not pass.
Rule (1) and the rest of D46 are unchanged.
## D48 - P closed without verified emissions; the next prospective check starts with A27 (11/12)

Author's decision (11/12, evening). The weights, metadata and statistics of the frozen P models
(h_6h_5g_finale, h_6h_5g_base40, and the INCA version h_6h_5g_innesto) are not available on
the machine that now runs the project, and congela_p.py reports 62 of 129 fingerprints changed
(missing weights, code changed since 07/12, a different Python environment). Any refreeze moves the
start of P past 07/12 anyway, and retraining the D43 recipe would need the same missing stores as
A27 at about the same cost. Therefore:
- P as frozen on 06/12 is closed: no emission from 07/12 onwards is part of it, and no result of it
  will be reported;
- the next prospective verification starts with A27, after its pre-registered judgement, with its
  own freeze written by congela_p.py --scrivi on this machine;
- configs/congelamento_p.json stays as the record of the closed P until that freeze replaces it;
- the collection of short-lived station data (scripts/raccolta_stazioni.ps1) continues, since
  the next P needs the same inputs.

## D49 - ECMWF as the yardstick for A27: IFS HRES is the baseline, AIFS Single the target (23/12)

Author's decision (23/12, evening). At the end of its training A27 is also compared with ECMWF, from 1
to 5 days ahead: the physical model, IFS HRES, is the baseline and the deterministic AI model, AIFS
Single, is the target to beat. Both stay a reference outside H (D17): their forecasts are never inputs.

How it is measured was chosen in the implementation and is open to revision:
- same start times (00 UTC on the 80 days from 15/04 to 03/07/2026, inside the fold 94 test), same 0.25
  degree grid, same formulas (`src/dwf/confronto_ecmwf.py`), our inputs as in operation (IFS analyses);
- three judges, because none is neutral on everything: the stations; ERA5, which favours our network
  and AIFS, both trained on it; the IFS analysis, which favours ECMWF;
- paired differences with the block jackknife-t of D44, blocks of 10 days;
- it is a measurement, not a promotion rule: the author wants no rules before the run ends (19/12).
