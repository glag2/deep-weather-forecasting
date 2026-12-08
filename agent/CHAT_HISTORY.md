# Chat history (19/08 -> 23/11/2026)

Chronology of the conversations that built the project, for an agent with no memory of them.
Sources: the VS Code chats "Il meteo" (`498ab3e3...`), its fork "Forked: Il meteo"
(`a7a29a2b...`) and "executor dwf" (`17dbfe90...`), exported to
`%TEMP%\dwf_bench\chat_meteo\chat_01..08.md` and `%TEMP%\dwf_bench\chat_executor_dwf\` and
summarized part by part on 21/10 (see [HANDOFF.md](HANDOFF.md) section 5). Numbers quoted here
come from those chats; where a number is in a committed report, the report is the reference
(`research/`). "Il meteo" is the planning/analysis chat (the "orchestrator"); "executor dwf"
received long prompts written in "Il meteo" and executed them.

Dates are 2026, times local (CEST/CET).

## Part 1 - 19/08 -> 21/08: remote machine, August campaign (models A-F)

- The project then lived on a remote Windows machine reached over SSH,
  downloading ERA5 2002-2026 (`scripts\scarica_storico.ps1 -DaAnno 2021 -AAnno 2002`) and
  training in parallel. Repo copied by SCP to `Desktop\Altro\dwf - ssh - cp` for reading.
- Experiment branches A-F on 3 slots per day (06/12/18 UTC), fold 0 / fold 13:
  B (`exp_piu_dati`, more data) and F (`exp_stato_completo`, the whole 13-variable state as
  output, 225 output channels).
- F's config had a duplicated YAML block (only the last applies): fixed. 150-step gradient
  norm probe of the physical loss terms: only `water_budget` had signal (1.9-6.9% of the guide
  gradient); `gradient`, `tendency` inert, `elevation_bias` weak. Decision: F baseline with all
  physical terms at 0; custom loss deferred.
- B on test (241 windows): t2m RMSE 1.851 C vs persistence 4.205; rain F1 0.656; snow F1 0.428
  with calibrated thresholds 0.34/0.31.
- F crashed silently three times (no traceback): checkpoint **resume** implemented (optimizer,
  scheduler, EMA, RNG, no pickle) and a `.run.log` with start/end/exit code.

## Part 2 - 21/08 -> 22/08: F parked, model G specified

- F beat B on loss (-3.96 vs -3.65) but was worse on the targets that matter (t2m RMSE 1.987
  vs 1.851, snow F1 0.288 vs 0.428): **multitask dilution**; F parked, B the reference.
- Per-target metrics and human-readable metrics (MAE C, sMAPE, cloud out-of-bounds) added to
  the evaluator, logged but never used for optimization.
- New ERA5 inputs `sp`, `tcwv` (backfill 2002-2026). Longitude encoding `lon_norm`.
- **Model G** specified: 15 input variables, 4 slots per day **00/06/12/18** (uniform 6 h,
  new raw download `raw_g_00z`, ~40 GB), 21 input slots (5 days and 6 h at 4 slots per day), 6
  targets (t2m, tp, sf, tcc, u10, v10) with Gaussian/hurdle/fraction heads,
  `GlobalContextNet`, 40 epochs. **Solar geometry channels** (declination, cos zenith, TOA
  insolation) implemented and verified on equinox/solstice/poles/night.
- ERA5 latency: ~5 days (ERA5T); the gap to "today" needs another source.

## Part 3 - 22/08 -> 17/09: data, satellite, ATLAS design

- IFS **excluded** as a bridge at that time (different statistics from ERA5). This was later
  reversed for inputs only (D3/D4 of October), never for forecasts.
- Satellite: Meteosat MSG Cloud Mask (`EO:EUM:DAT:MSG:CLM`) 2009-2026, 25,743 products,
  ~13 GB; MFG 2002 blocked (403). Geolocation bugs fixed: 272-byte header before `GRIB` in
  MSG4 files, nominal `dy` 83.84 microrad, `y_sign = -1` with `jScansPositively`; coastal
  correlation 0.94-0.95 proves it. Grid aggregation to 4-class fractions on the ERA5 grid
  (`msg_clm_griglia.zarr`). Satellite is **prototype, not in the current model** (phase B).
- ERA5 4-slot store built in 60-month tranches with per-tranche QC: **295 months**
  (2002-01 -> 2026-07; 2026-08 excluded for GRIB misalignment), 35,912 usable slots, 95 folds.
  **Fold 94**: 35,131 train / 211 val / 331 test windows (~9,000 independent days).
- Literature (WeatherNext 3, DeepSeek V4.1, Ornith 1.5): take empirical lessons, not
  architectures. ATLAS design (CNN stem patch 4 + shifted-window attention + global
  attention, satellite encoder fused by sum, satellite scale initialized at 0).

## Part 4 - 17/09 -> 18/09: move to the laptop

- Whole project copied from the remote machine to the laptop
  `C:\dev\deep-weather-forecasting`: SFTP too slow (latency per file), SMB + `robocopy /MT:32`,
  network ~1.5 Mbps, ~1 MB/s; **111.27 GB, 140,929 files, 0 failures**, verified bit-exact by
  recomputing `slot_stats.parquet` locally (max deviation 0). 1,320 raw GRIB (72.65 GB)
  deleted before the transfer with explicit approval.
- `.venv-local` created with `uv` (Python 3.12, torch CPU); proxy fixed with the Windows
  certificate store.
- Mistake: an ATLAS dataloader was written duplicating the existing `ZarrWindowReader`;
  lesson: read the repo before writing infrastructure. Sample = 197 MB, load 0.85 s.
- Muon measured 16-24x AdamW per update on CPU: **AdamW chosen on CPU** (Muon came back on XPU
  in October).
- G launched on fold 94; the integration of H into the same pipeline was delegated to the
  executor chat (comparability: same data, fold, seed, loop).

## Executor part 1 - 18/09 -> 10/10

- H implemented as `AtlasNet` (`src/dwf/atlas/`, later renamed `window_gist`): isotropic
  transformer, patch 4, local 8x8 shifted windows + compressed global branch, ~10.8 M
  parameters at first, same I/O contract as G. Bugs fixed: RoPE centre of partial blocks,
  window shift `window // 2`.
- Persistent **normalization statistics cache** (cold 62 s -> warm 5.7 s in the test),
  `--recalculate-stats`; preflight script with anti-leakage check (train/val/test disjoint);
  G ~26.7 h and H ~40.7 h estimated for 40 epochs on CPU.
- ECMWF open data study: archive from 29/02/2024; 06/18 UTC runs under stream `scda` with
  11/15 variables until **12/05/2026**, then `oper` 15/15; HTTP Range download of the 15 fields
  (8.5 MB instead of 136 MB per run); `src/dwf/data/operational.py`,
  `scripts/archivio_operativo.py`. Docs in `docs/NEARTIME.md`.
- Inventory of 124 candidate data sources (`agent/research/2026-10-10_fonti_dati/`): HTTP
  proofs, robots.txt respected, no raw values stored; 118 partially verified, none fully.

## Part 5 - 19/09 -> 26/09: G vs H, the architecture result

- Data loading: Dask removed (1.94x on window reads), topography cache (1.68x); epoch 58 -> 48
  min on CPU. Laptop thermal throttling (covered vents) visible in epoch times.
- **G 40 epochs: val 12.42, t2m MAE 1.29 C.** H at epoch 11-12 already better than G final.
- **G2** (G enlarged to 7.31 M parameters, same as H) stayed ~30% worse than H at every epoch:
  the advantage is the **architecture, not size** (`research/2026-09-25_confronto_g_h_g2.md`).
- **H test (fold 94, 331 windows): t2m MAE 0.87 C vs persistence 1.65; G 1.02.** H wins on
  every variable and lead time.
- Rename `atlas` -> `window_gist`; all code in git; `registro/` logging of every run
  (command, git state, output, zip of the code).
- Rain accumulation mismatch: ERA5 1 h per slot vs IFS cumulative 3-hourly steps -> decision to
  move to **6-hour accumulations** (new store; done 06/10).
- H_2 (temporal mixer) started; ECMWF open data collector `raccogli_operativo.py` started.

## Part 6 - 26/09 -> 04/10: H campaign, loss bug, XPU

- H_2 mixer kept (val 5.99, MAE 1.071 C); H_3 input noise rejected.
- **Loss bug** in `masked_mean`: with 9 output slots some terms were weighted 9x relative to
  others; fixed 02/10 and verified in float64 on 411 windows. Losses before and after are **not
  comparable** (RUNS.md groups B and C).
- H_4 = H_2 + **EMA 0.999** (EMA weights win every epoch): with the corrected loss val 1.3245,
  new reference.
- 30/09: thesis-style title adopted as the project direction (see todo "Direzione"); the
  author wants a well-studied architecture, ablations included, not a quick product.
- **01/10: Intel Arc XPU discovered** (`.venv-xpu`, torch 2.13.0+xpu): forward+backward ~11x
  CPU, epoch 2-4x faster because data loading becomes the bottleneck -> `--num-workers`.
  8+8 workers for two parallel runs ran out of RAM; 4+4 worked.
- H_5 (per-variable embedding) and H_5.1 rejected (slower and worse); H_6 geometric caches
  adopted (4% faster, bit-identical); H_7 (drop path + LayerScale) and H_8 (attention sink +
  3x3 refinement) launched.

## Part 7 - 04/10 -> 11/10: recipe fixed, real-time chain, data

- H_7 rejected (+14%), H_8 rejected (-0.5% for +19% cost). **H_9 gated attention adopted**
  (1.3135; adoption rule: val <= -0.5%, one physical metric <= -0.5%, cost <= +5%).
- Feature trials: **sun geometry kept** (1.2980), slope ("versante") and coast excluded
  (cheaper at equal quality). Timezone bug in the solar feature fixed.
- Product contract written (`research/2026-10-06_contratto_prodotto.md`) and evaluation
  `valuta_per_quota.py` (bootstrap 95% by altitude band, Dolomites).
- **ERA5 6-hour store** completed (296 months; no violation of `tp_6h >= tp_1h`). IFS archive
  backfill from 21/11/2025 (1212/1212 runs by 10/10; before cycle 50 `gh500` -> `z500` x 9.80665).
- 08/10: **"H puro"** (no hybrid with IFS forecasts); only public sources; observed rain
  input only. The author rejected the hybrid model explicitly.
- **IMERG Late** chosen as observed precipitation (archive 2002+, ~15 h nominal latency; same
  product for training and real time). Pilot: in Dolomites winter IMERG sees ~25% of ERA5
  precipitation, correlation 0.48 (seasonal bias).
- DEM Copernicus GLO-30 at the point: Vigo cell ~1,480 m vs real 951 m -> +3 C correction
  (`src/dwf/punto.py`, `scripts/previsione_punto.py`).
- Station networks downloaded: GeoSphere (AT), ARPAV (Veneto), Bolzano, MeteoSwiss, DWD. On 13
  Austrian stations within 60 km model MAE 2.20 C ~ ERA5 2.18 C: the limit is the 0.25 degree
  grid, not the forecast.
- `h_6h_base` (H_9 + sun on the 6 h store, AdamW): val 1.0350. `previsione_operativa.py`
  (forecast from the last 21 IFS analyses) working; IFS -> ERA5 mean correction (A1):
  Dolomites T MAE 1.80 -> 1.56 C (ERA5 inputs 1.29).
- Snow at 10/20 mm underestimated (Huber in log space pulls to the median, few cases):
  plan S0-S6 (`research/2026-10-11_neve_soglie.md`) -> threshold heads 1/10/20 mm.
- **Muon per head (`cmuon`) back on XPU**: `h_6h_muon_testa` 0.7932 (T -5.8%, wind -5.3%,
  rain -4.9%); `h_6h_muon_60` 0.7086 (60 vs 40 epochs, ~-2% more) -> 150 epochs for the final.
- Decisions D1-D4 (in todo): P from 01/11 with model frozen 31/10 (later moved, see D7);
  operation started by hand; Meteotrentino included; inputs = IFS analyses + direct
  observations.

## Executor part 2 - 10/10 -> 11/10

- Audit of the data-source inventory against an 11-point brief (access, archive span,
  latency, NRT vs archive parity, no raw values persisted). Notable: Bolzano API from
  30/06/2021 (CC0), GeoSphere TAWES live (~4-10 min), MeteoSwiss CombiPrecip does not cover
  Vigo, IMS robots-denied, CMORPH/GSMaP/CHIRPS/E-OBS unsuitable (latency or archive).
- **Bug hunt** (`research/2026-10-12_caccia_errori.md`): bootstrap blocks may leak across
  lead times; statistics cache identity hashes structure not content; per-altitude evaluation
  cache has no checkpoint fingerprint; BSS climatology from the validation split; snow
  metrics without independent days; forecast output lacks `tcc` and wind; non-atomic
  checkpoint writes; run lifecycle checks. Two were fixed (`f4b4498` and a test), the rest
  is open (not blocking the trials).

## Part 8 - 12/10 -> 21/10: single repo, final recipe, trials, GPU, OneDrive

- 12/10: duplicated training folder `C:\dev\dwf-train` removed (single code folder); guard in
  `train_model.py` against two live runs on one folder and fresh starts over unfinished
  snapshots. Keep `era5_slots_g_4slot.zarr` and `raw_meteosat_clm_full`.
- 12-13/10: **Meteotrentino** snow fields 2003-today (91,760 measurements, 54 stations):
  ERA5 underestimates fresh snow (on snowy days with density 12.0 mm vs 21.3 mm observed;
  ratio of days above 20 mm 0.51). D3, D4, D5 (IMERG input and 7-day horizon enter P).
- 14/10: D6 (only inputs that exist in real time: the 13 dynamic fields are all in IFS open
  data since 21/11/2025); D7 (assistant credits end in late October: **freeze 30/11, P
  01/12/2026 -> 30/04/2027**). Recipe E: 28 output slots, threshold heads, IMERG with the last
  1-3 slots masked at random (2 in validation), cmuon; `h_6h_finale.yaml` 150 epochs.
  Supervisor (`scripts/supervisore.ps1`) built: one command for all collectors and the queue.
  IMERG real latency measured **42+ h** (catalog), todo A7.
- A11 fine-tune plan (F0-F2) and A12 trials from the "Limite 1B" report (residual tricks
  from an Italian 1B LLM): T0 base, T1 XSA, T2 MUDD, T3 LayerScale on 40 epochs; soup, value
  embeddings, softcap rejected or not applicable.
- 15/10: IMERG complete. 16/10: **T0 done (best epoch 31, val 2.9156, ~47 min/epoch on XPU,
  so 150 epochs ~5 days)**; weight soup of the last 5 epochs worse -> rejected. T1 died with
  `MemoryError` (assistant ran evaluations/tests next to it), T2 ran at a third of the speed
  in swap (8 loader processes + Windows Terminal 10 GB): validation moved into the main
  process (-9 GB, commit `087d6b1`); rule "no heavy CPU work during a training".
  Dashboard (`-Quadro`) redesigned to be readable.
- 18/10: T3 stopped at epoch 27 (+2.1%) and dropped. Stats recomputed (~50 min) because the
  cache key includes the IMERG store identity; values identical. Author: **two queues in
  parallel, one per terminal** (`coda_a.txt`, `coda_b.txt`, `-Elenco/-Worker`), supervisor
  without queue unless `-ConCoda`; then he launched T1 and T2 by hand. py-spy profile: 47-55%
  of the main thread in synchronous batch copy under swap; Muon per-block launches. Fixes
  `7e01232`, `a481865` (see ENVIRONMENT.md). Combined throughput ~2.9 s/step. After the
  restart with new code T2 measured 11.2 s/step vs 8.2 before (not investigated). The author
  wrote "c'e' qualcosa che non va con gli script adesso"; the follow-up was lost in a crash.
- 20/10: **T1 done: 2.9361 (+0.7%) -> discarded** (author: "Non tenerla"). T2 at epoch 16,
  +0.2% vs T0 at the same epoch.
- 21/10: the author, needing the PC for a work project and fearing hardware failure, asked
  to **move everything into OneDrive** (`Desktop\Altro`): done by rename, `.pth` and docs
  updated (`ae1ef1b`), pinned offline, VS Code watcher exclusions. Incident: `Move-Item`
  turned into copy+delete for locked files (no loss). XSA kept off in the final
  (`1d3decf`). Question on **3-hour windows**: costs analysed and added to the todo as B5
  (`89a3ed9`): ~190 GB store, 42/56 slots, IFS analyses only at 00/06/12/18, many 6 h
  assumptions in code (`neve24.py`, `osservazioni.py` `ORE_PER_SLOT`, threshold heads,
  converters); measure the value first. Dashboard wording fixed (`427f1f4`).
- 21/10 evening: T2 and F0 relaunched by the author; T2 died four times with `MemoryError`;
  a VS Code ripgrep leak (~6,600 `rg.exe`) was found exhausting the commit charge (HANDOFF
  2.3). Documentation for handoff written (this file and its siblings).

## Part 9 - 21/10 -> 10/11: trials A-E, 5-day horizon, satellite and upper-air inputs

Sources: `todo.md` dated notes 22/10 -> 10/11, `research/2026-10-25_piano_ingressi_satellite.md`,
`research/2026-11-0*_*.md`, `research/2026-11-10_prova_quota_esito.md`, the 02/11 and 03/11
annotations of `research/2026-10-06_contratto_prodotto.md`.

- 22-23/10: OneDrive read-only folders broke T2 (`83054fd`). **Sampler bug**: `--resume`
  restarted the train sampler from its seed, replaying early windows (`40e30c2`); T2 rerun
  clean: 2.9210 vs T0 2.9156 (+0.19%), MUDD off. IFS conversion broken since 21/10 by absolute
  manifest paths (`8a70093`).
- 25/10: F0-F2 fine-tunes on IFS inputs fail A11 (F0 recovers ~8% of the 2.9156 -> 3.1611 gap,
  Dolomites snow above 1700 m +7.4%): no fine-tune on the final. A7 closed (IMERG delay costs
  ~+0.1%). **7-day final `h_6h_finale` started 13:58**; stopped by hand after epoch 51 on 27/10,
  best epoch 33, val 2.9004.
- 25/10: ERA5 vs IFS inputs: 11/13 fields correlate 0.95-1.00, `tcc` and `sd` do not (Alps winter
  `sd` 0.08). All-IFS inputs: T0 2.9156 -> 3.1611 (+8.4%), 97% from t2m/u10/v10/tcc. Plan:
  **trial A** (Meteosat CLM + MODIS/VIIRS snow replacing `tcc`/`sd`), **trial B** (A + real
  IFS-ERA5 difference augmentation). Snow history 2002-01-01 -> 2026-10-24 (9063 days) downloaded.
- 27/10: first A discarded (tcc head still anchored to the input `tcc`); fix
  `model.ancora_solo_ingressi` (`5d81067`). **HybridOptimizer bug** (`afba72d`): after resume
  the lr stayed frozen; affected T1, old `prova_mudd40`, `h_6h_muon_60`. Validation minimum at
  epochs 31-36 in every run = overfitting to data seen, not a bug. Rule: long runs only with a
  closed recipe.
- 30/10-01/11: loss search for trial C: **no winner** (best `tendency_q030` +0.25% vs noise
  threshold 0.71%); C not run. Memory crashes (error 1455) no longer counted (`df9ea32`).
- 01/11: **A and B rejected** with IFS inputs vs T0: clouds better (Dolomites -3.0/-2.5%), snow
  worse (Dolomites +3.9/+2.2%, above 1700 m +11.8/+8.5%).
- 02/11 evening, author decisions (contract annotation): **pre-registered choice rule** (paired,
  IFS inputs, ERA5 as control, domain + whole Dolomites; win = >= 1 metric improved with CI
  excluding 0, no secondary worse than 1%, snow not significantly worse); P 01/12/2026 ->
  30/04/2027; R = frozen recipe on fold 82. A10 estimate: observed/ERA5 snow 0.84 / 1.31 / 1.54
  by altitude band.
- 02/11 night amendment: **horizon 5 days (20 slots)**; satellite inputs **added** (`tcc`/`sd`
  kept). Suomi NPP stopped (VNP10C1 ends 28/10): operational snow from **VJ110C1** (NOAA-20; MAE
  0.006 domain, 0.033 Dolomites vs VNP10C1 on 12 days). PDF `docs/2026-11-02_dati_in_ingresso_H.pdf`.
- 03/11: **trial D rejected** (wd 0.1 + input noise 0.03, 7 days): val 2.9060 vs 2.9156, t2m
  domain -0.82%, but Dolomites snow fraction +4.05% [+0.82; +8.10] with IFS inputs.
- 03/11 evening: author keeps satellites always: `h_6h_5g_sat40` (567 ch, 9.57 M) is the
  reference without the non-inferiority test planned on 02/11; `h_6h_5g_base40` (523 ch, 9.34 M)
  is the P safety net. Meteosat clouds backfilled from 29/01/2004. Lighter training at identical
  numbers (`0da2377`), `OPENBLAS_NUM_THREADS=1`.
- 05/11: `PermissionError` on hard-linked chunks OneDrive was uploading; blocked reads retried up
  to ~1 min (`b76717d`).
- 08/11: **trial E rejected** (weighted land-only snow threshold heads): Dolomites snow +2.70%
  [+0.06; +4.98], above 1700 m +10.93%. Base vs sat: only Dolomites t2m +2.02% significant.
- 10/11: **upper-air trial wins** (`h_6h_5g_sat_quota40`, u850 v850 q850 u700 v700, 687 ch,
  10.21 M): best epoch 38, val 2.3759 vs 2.4060; IFS inputs wind -0.97% [-1.65; -0.35], rain
  amount -0.19% on the domain; Dolomites snow not significantly different (ERA5 control: domain
  snow +1.00% [+0.07; +1.93]). Recipe for replica and final = upper-air (author prefers more inputs).
- 10/11 audit: 1,681 tests (1,679 passed, 2 skipped); 15 GB free on C:, 7.9 GB freed; incremental
  update disk threshold 8 GB; IFS upper-air archive stuck at 03/11 18 UTC. Replica
  `h_6h_5g_sat_quota40_replica` (seed 4321) launched; then `h_6h_5g_finale` (200 epochs, patience
  20) by hand. PDF `docs/2026-11-10_punto_della_situazione_H.pdf`. Before 30/11: A10, S0, dry run of
  `giornata_p.ps1`, freeze commit; R on fold 82 after the freeze.
- 10/11 afternoon (author's requests): real-time probe of the station networks (GeoSphere,
  Bolzano, Meteotrentino, MeteoSwiss, DWD publish within ~1 h; ARPAV ~8.6 days late). Trial A22
  `h_6h_5g_stazioni40`: upper-air recipe + station temperature (lapse-adjusted to the ERA5 cell) and
  6 h rain per cell from GeoSphere, Bolzano, MeteoSwiss, DWD (104 stations, 66 cells, 84 channels,
  771 total; `src/dwf/data/stazioni_ingresso.py`, stores `stazioni_ingresso_6h.zarr` and
  `_recente.zarr`); queued with `avvia_dopo.ps1` after the replica, judged vs the upper-air run; the
  final waits for it. ARPAV and Meteotrentino snow fields stay independent for verification.
  Real-time audit: upper-air IFS, Meteosat clouds and satellite snow had stopped on 02-03/11 (only
  `giornata_p.ps1` updates them); caught up, and the supervisor now downloads upper-air fields every
  6 h. A10 verification queued behind a memory gate; opt-in `previsione_operativa.py
  --correzione-neve` output ready. History in Italian: `docs/STORIA_DEL_PROGETTO.md`.

## Part 10 - 10/11 -> 23/11: stations, final run, extension, R, P dry runs, freeze

Sources: `todo.md` notes 10/11 -> 23/11, the contract annotations of 10/11 -> 23/11,
`research/2026-11-14_*.md`, `research/2026-11-16_prova_stazioni_punti_esito.md`,
`research/2026-11-20_finale_esito.md` (with the addenda of 21/11 and 23/11), DECISIONS D30-D35.

- 12-14/11: replica (seed 4321): val 2.3916 vs 2.3759; no whole-group difference, but 7 of 60
  altitude-band cells and the domain threshold heads came out "significant" by chance, and the
  Dolomites snow noise (~1.7%) is above the 1% threshold on secondary metrics.
- 14/11: **A22** (stations per cell): val 2.4047, rejected by the rule (Dolomites t2m +1.14%, snow
  +2.55%, domain wind worse). The assistant recommended dropping the stations; the **author
  overruled** ("le stazioni si tengono") and asked why they hurt: data alignment and units fine,
  but Bolzano exists only from 30/06/2021 (18% of training slots vs 100% of validation) and cells
  mixed summit and valley stations after a fixed lapse rate. The final started with one station
  per cell and random cell dropout, then the author stopped it before epoch 1 for A23.
- 14/11: **A23** (each station a token with exact position and altitude), relaunched with ARPAV
  (real-time API archived every 6 h by the supervisor) and, in the evening, with all active
  stations of all networks (1,470).
- 16/11: **A23 wins narrowly** (Dolomites rain Brier -1.27% [-2.43; -0.19]); final
  `h_6h_5g_finale` relaunched at 10:18 with point stations (fingerprint 750c26951e69). Same day:
  PC reboot (resumed from epoch 4, restart script in TEMP); Windows had made 16 GB of project
  files online-only with the disk nearly full; venvs pinned.
- 19/11: the author paused the final at epoch 71; it stopped by itself after epoch 75: **best
  epoch 45, val 2.3579**.
- 20/11: **the final wins** against the upper-air run with IFS inputs (domain rain amount -0.41%,
  tcc -0.97%, wind -1.05%, snow -1.51%, t2m -0.64%; Dolomites rain -1.28%, wind -0.96%); epoch
  45 to be frozen. **A10 rejected** (BSS at 1 mm -0.032). Ensemble and weights averaged over
  epochs 71-75 descriptive. **R started** on fold 82 at 09:16 next to the first P dry run (the
  author's choice); the dry run found the OneDrive store-rewrite bug (`86a4fa4`).
- 21/11: the author refused averaged weights; **extension** 76-115 pre-registered (`67f364b`), R
  paused after its epoch 30; extension stopped after epoch 80 (val 2.416-2.431, the wind NLL
  rises), epoch 45 stays, R resumed. **P day scheduled** every day at 09:30 UTC (`67d4e0d`).
  Supervisor board rewritten fold-aware (`9cba9f9`, `d651ba6`).
- 22/11: the P day stopped at the memory gate (91% with R training); recovered on 23/11.
- 23/11: **R finished** (best epoch 35, val 2.3646). **Freeze**: `congela_p.py` and the daily check
  (`5bdcb67`), manifest with 117 fingerprints (`61ac345`). Percentiles of the errors
  (`22c97b8`): at the valley stations near Vigo the +24 h |error| is P50/P90/P95/P99
  1.75/4.16/4.74/5.92 C, as large as ERA5's own; the Vigo cell has a cold tail from the IFS
  winter-night residual. A winter-only IFS correction, measured at the author's request, was
  rejected (`2197d77`). The P day run from the scheduler passed; restart script moved into
  `scripts/` (`714f5f5`), tests for the freeze check (`5982e1a`), documentation brought up to
  date. The author does not want the branch on GitHub.

## Recurring themes

- Measurements overturned reasonable expectations several times (diurnal persistence beating
  the August model, architectures within seed noise, G2 vs H, soup, XSA): keep measuring.
- Memory on a 31 GB machine with an integrated GPU is the main operational constraint.
- VS Code instability (crashes, stale re-saves, now the ripgrep leak) is the main source of
  lost work; git and the transcripts are the safety net.
- The author decides against a recommendation when he values the data (stations kept on 14/11,
  no averaged weights on 21/11): record his decisions with the date, before the results they
  govern.
