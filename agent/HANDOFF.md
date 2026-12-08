# Handoff: how to pick this project up cold

Written 21/10/2026 at the request of the author, so that an agent with no memory of the previous
chats can resume the work; sections 1-4 rewritten on 23/11/2026, at the P freeze. Everything
stated in sections 1-4 was verified on disk or in git on 23/11; the state of 21/10 is kept below
as history. What changed after 23/11 (P under way, INCA at 1 km and its outcome) is in
[STATE.md](STATE.md) and in the state section of [todo.md](todo.md); the latest is the state of 06/12
(adversarial review, end of D41, the author's decisions of 06/12, the re-freeze of P at 19:35 UTC,
so that P counts from the 07/12 00 UTC emission, the D41 one-shot test at 19:37-19:58 UTC, not won:
[research/2026-12-06_corse_ifs_esito.md](research/2026-12-06_corse_ifs_esito.md); next steps in
order).

Read in this order:

| order | file | what it gives you |
|---|---|---|
| 1 | this file | purpose, state at 23/11, what to do next, commands |
| 2 | [WORKING_WITH_THE_AUTHOR.md](WORKING_WITH_THE_AUTHOR.md) | the author's rules and preferences (violating them has cost trust before) |
| 3 | [ENVIRONMENT.md](ENVIRONMENT.md) | machine, paths, interpreters, XPU, proxy, OneDrive, PowerShell traps, memory |
| 4 | [todo.md](todo.md) | the live plan, in Italian, in order of execution; binding decisions D1-D7 |
| 5 | [RUNS.md](RUNS.md) | every training run on disk with its result and what it was for |
| 6 | [CHAT_HISTORY.md](CHAT_HISTORY.md) | chronology of the chats: what was tried, decided, measured, and why |
| 7 | [../docs/WINDOWGIST.md](../docs/WINDOWGIST.md), [../docs/OPERATIVITA.md](../docs/OPERATIVITA.md), [../docs/SCRIPT.md](../docs/SCRIPT.md) | current model, operations, scripts (Italian) |
| 8 | [DECISIONS.md](DECISIONS.md), [STATE.md](STATE.md), [CONVENTIONS.md](CONVENTIONS.md) | decision log and older state |

Dated reports live in [research/](research/); the most useful now are
`2026-10-06_contratto_prodotto.md` (what "good" means, with the dated annotations that fixed
the rules of P, the freeze and R), `2026-11-20_finale_esito.md` (the frozen model, with the
percentiles of its errors and the rejected winter IFS correction of 23/11),
`2026-11-16_prova_stazioni_punti_esito.md`, `2026-11-10_prova_quota_esito.md` and
`2026-11-14_replica_esito.md` (the trials that built the recipe and the noise between runs).
The decisions with their proof are in [DECISIONS.md](DECISIONS.md) (D25-D35 cover 24/10-23/11).

## 1. What the project is

Personal research project of Gabriele:
**design and evaluation of an efficient data-driven regional weather model, state of the art,
with attention to climate change and to weak spots such as snowfall and mountain situations**.

- WindowGist (model **H** in older notes; `window_gist` architecture; the frozen recipe has 687 input channels and
  10.56 M parameters) trained on ERA5 at 6 hours, domain 10-75 N, 40 W-60 E, 0.25 degrees
  (261 x 401 cells), with satellite clouds and snow, upper-air winds and humidity and 1,470
  weather stations as extra inputs.
- Product: forecasts up to **5 days** (20 slots of 6 h, decided on 02/11) for a chosen point,
  **Vigo di Cadore** (46.5004 N, 12.4726 E, 951 m), with priority on **fresh snow** (24/72 h,
  thresholds 1/10/20 mm water equivalent), issued **in real time** from data published within
  24 hours, comparable with public services (reference to beat: ECMWF IFS).
- "**WindowGist puro**" ("H puro" in older notes): in operation WindowGist gets only past data
  (IFS analyses + IMERG observed rain), never another model's forecast for the target instants.
  IFS is the competitor, not an input.
- Prospective verification **P: 08/12/2026 -> 30/04/2027**, from the first 00 UTC emission after
  the re-freeze of 07/12/2026 at 12:02 UTC (`10c0de4` "Unfreeze", `2e25564` "Refreeze", 129
  fingerprints; the one of 06/12 at 19:35 UTC, `38fd619`, gave 07/12; D45 may replace the final
  model with one more re-freeze by 20/12; D43, 05/12: the freeze had moved to 20/12/2026 at the latest, with tests and a
  recorded re-freeze for every change; the daily forecasts until 06/12 are dry runs, and any later
  change to a file listed in the freeze manifest needs a new re-freeze, which moves the start of P;
  the verification uses block jackknife-t intervals over 10-day blocks of emissions, D44,
  and, at stations that publish hourly means (ARPAV, MeteoSwiss), takes as truth the value at the
  instant, estimated as the mean of the two hours around the slot, author's decision of 06/12);
  model, IFS correction and forecast code first frozen on 23/11/2026 (commit 61ac345,
  117 SHA-256 fingerprints in
  `configs/congelamento_p.json`), refrozen the same evening when the P day started saving the
  Dolomiti fields (`0658be8`, code `e9cfd41`; only `previsione_operativa.py` changed). Reserved
  test period **R: 01/10/2023 -> 30/09/2025**, opened once on 23/11 at 22:02 UTC (D36).

## 2. State at 23/11/2026

### 2.1 Repository and git

- Path: `<cartella del repo>` (quote it).
- Branch `sposta-su-onedrive`, never pushed: the author does not want it on GitHub (23/11). The
  seven older local branches are all contained in it. Full test suite on 23/11 evening: 1730
  tests, one transient WinError 5 in TEMP (`test_neve_operativa.py`, passes on rerun).

### 2.2 The frozen product and P

| item | value |
|---|---|
| model | `h_6h_5g_finale`, fold 94, epoch 45, val 2.3579 (config fingerprint 750c26951e69) |
| safety net | `h_6h_5g_base40` (same 5-day recipe without satellites, stations and upper air), run every day next to it |
| inputs in P | last 21 IFS analyses (00/06/12/18 UTC) corrected towards ERA5 per cell and UTC hour (`datasets/correzione_ifs_era5_quota.npz`, sha 09ebd8516f6a; base40: `correzione_ifs_era5.npz`, sha 203fe2be42c6), IMERG Late, Meteosat clouds, VIIRS snow, 1,470 stations (DWD, GeoSphere, MeteoSwiss, Bolzano, ARPAV real time) |
| output | 20 slots at the point, bilinear interpolation and lapse rate -0.56 C/100 m to 951 m, in `datasets/previsioni/<YYYYMMDDHH>_<model>.json/.csv`; from 23/11 evening also `<YYYYMMDDHH>_<model>_dolomiti.npz`, the fields on the box of the Dolomiti circle (160 cells) for the verification against ERA5 |
| schedule | task `\dwf\giornata_p` every day at 09:30 UTC and, from 07/12, again at 13:30 UTC (second start decided by the author on 06/12: it computes only what is still missing; the day ends in error if today's emission is not computed); dry runs until the re-freeze of 06/12 19:35 UTC (D43); every emission from 07/12 counts to 30/04/2027 |
| freeze check | `scripts/congela_p.py` at every start of the P day; a changed fingerprint makes the day exit with 1 |

Dry runs: 20/11 without stations (store bug, fixed in 86a4fa4), 21/11 complete, 22/11 stopped
by the memory gate while R was training (recovered on 23/11 as "in ritardo"), 23/11 complete.
Measured limits of the product (23/11, `research/2026-11-20_finale_esito.md`): at the valley
stations near Vigo the +24 h temperature |error| has P50 1.75 C and P95 4.74 C, no better than
ERA5 itself with the same downscaling; the IFS inputs are 2-4 C colder than ERA5 at night in
winter at the Vigo cell; the predicted spread is too narrow on day 1.

### 2.3 R

The frozen recipe trained on fold 82 (training up to 09/02/2023) finished on 23/11 at 07:14:
best epoch 35, val 2.3646. The tooling was written and tested outside R on 23/11 evening
(`scripts/valuta_periodo_r.py`, plan annotated in the contract) and R was opened with the
author's go-ahead at 22:02 UTC (register `models/h_6h_5g_finale/fold_82/periodo_r/apertura_r.json`,
log `%TEMP%\dwf_bench\valuta_periodo_r.log`, ~2 h). Report pending.

### 2.4 Background processes, disk, memory

Supervisor (data collection, since 16/11 15:35) with its two IFS collectors, the board
(`supervisore.ps1 -Quadro -Segui`, since 21/11) and the scheduled P day. No training; the XPU is
idle. ~38 GB free on C:; committed memory ~70-76% without training (VS Code alone takes 13+ GB),
and the P day waits up to 2 h above 85%.

## 3. What to do next (from 23/11)

1. Watch the P day every morning (board, section P; log
   `%TEMP%\dwf_bench\giornata_p.log`); the emissions count from 07/12, after the re-freeze of 06/12 (D43).
2. ARPAV `TEMP_MED`: checked on 06/12 (adversarial review, round-4 check,
   `%TEMP%\dwf_bench\avversaria\round_4\dati_nucleo\rapporto.md`): it is the mean of the real-time
   10-minute values of the hour ending at the label, within 0.05 K, with identical rain (stations 100
   and 59, 12/11/2026); the instantaneous truth of 06/12 rests on it (D41, D43).
3. R: read the log of the single run (opened 23/11 22:02 UTC; never rerun it: the script only
   rereads the saved sums) and write a one-page report; the plan is in the contract.
4. Tooling for the first P report (January): done on 23/11 night for ERA5 on the Dolomiti
   circle (`scripts/verifica_p.py`, `0ba5b5f`: the two models against ERA5 with the IFS 00 UTC
   run, persistence and the fold-94 climatology as references; monthly store
   `configs/verifica_era5_p.yaml`, procedure in `docs/OPERATIVITA.md` section 5), and on 24/11
   at the stations and snow fields (`scripts/verifica_p_stazioni.py`: the 382 input stations of
   the circle by elevation band, the 55 Meteotrentino snow fields with the expected SWE 06-06
   UTC; design in the contract, 24/11). First run end to end in early December on the dry-run
   emissions 24-30/11 (`--da 2026-11-24 --a 2026-11-30`, once ERA5 of November is out). The station
   part ran on 02/12 on 24-26/11 (the only dry runs with Dolomiti fields): indicative outcome in
   todo, state of 02/12.
5. Research outside P, only in new modules: a regime-dependent IFS correction or a
   station-based correction of the point product, spread calibration on day 1. The station
   correction over IFS is D40 (`scripts/correzione_locale.py`, history from
   `scripts/scarica_storico_ifs.py`): it passed its pre-registered test on 03/12 (DECISIONS D40);
   running it every day next to P is the author's call (todo).

## 4. Commands (from 23/11)

```powershell
# after a reboot: supervisor, orphan locks, check of the scheduled P day, board (-Prova only lists)
cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\riparti_dopo_riavvio.ps1

# board only
cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\supervisore.ps1 -Quadro -Segui

# P day by hand (normally the scheduled task runs it; already computed days are skipped; since
# 02/12 the version with INCA runs after the two P models, outside P)
cd "<cartella del repo>"; powershell -NoProfile -ExecutionPolicy Bypass -File scripts\giornata_p.ps1 -Config configs\h_6h_5g_finale.yaml -ConfigSicurezza configs\h_6h_5g_base40.yaml -ConfigAggiuntiva configs\h_6h_5g_innesto.yaml

# freeze check alone (~30 s)
cd "<cartella del repo>"; .\.venv-local\Scripts\python.exe scripts\congela_p.py

# P against ERA5 on the Dolomiti circle, monthly, after the download and ingest of the month
# (docs/OPERATIVITA.md section 5)
cd "<cartella del repo>"; $env:OPENBLAS_NUM_THREADS='1'; .\.venv-local\Scripts\python.exe -u scripts\verifica_p.py --a AAAA-MM-GG

# R: opened once on 23/11 22:02 UTC; the same command now only rereads the saved sums and prints
# the tables again (a different setting is refused)
cd "<cartella del repo>"; $env:OPENBLAS_NUM_THREADS='1'; Start-Process -FilePath .\.venv-local\Scripts\python.exe -ArgumentList '-u', 'scripts\valuta_periodo_r.py', '--apri-r' -RedirectStandardOutput "$env:TEMP\dwf_bench\valuta_periodo_r.log" -RedirectStandardError "$env:TEMP\dwf_bench\valuta_periodo_r.err" -WindowStyle Hidden
```

## Historical: the state at 21/10/2026 23:55 (superseded; do not use its commands)

### 21/10: repository and git

- Path: `<cartella del repo>`
  (moved from `C:\dev\deep-weather-forecasting` on 21/10; **quote it**, it has spaces).
- Branch: `sposta-su-onedrive` (created from `campagna-h-xpu`). Nothing is pushed; never push.
- Commits of 16-21/10, newest first:

| commit | branch | content |
|---|---|---|
| `427f1f4` | sposta-su-onedrive | dashboard line "programma esterno al progetto: X usa N GB di RAM" |
| `89a3ed9` | sposta-su-onedrive | todo B5: 3-hour slots proposal with costs (not started) |
| `1d3decf` | sposta-su-onedrive | todo: T1/XSA discarded |
| `ae1ef1b` | sposta-su-onedrive | paths updated after the move to OneDrive |
| `a481865` | campagna-h-xpu | batched Muon, `masked_mean` without host sync, losses read at epoch end, pinned prefetch |
| `7e01232` | campagna-h-xpu | `batch_anticipati` prefetch thread in `train.py` |
| `03e6a2e` | campagna-h-xpu | two parallel queues (`coda_prove.ps1 -Elenco/-Worker`), supervisor launches queue only with `-ConCoda` |
| `f77f5f9`, `1250d53`, `9c90b1a` | campagna-h-xpu | dashboard, T3 dropped from queue |

- Plus the documentation commits written with this file.

### 21/10: experiments (A12 trials, 40 epochs each, fold 94, compare with T0)

| trial | config | status | result |
|---|---|---|---|
| T0 base | `h_6h_prova_base40.yaml` | done 16/10 | best epoch 31, val 2.9156 (reference) |
| T1 XSA | `h_6h_prova_xsa40.yaml` | done 20/10 | best 2.9361 (+0.7%), worse than T0 at every epoch: **discarded** by the author |
| T2 MUDD | `h_6h_prova_mudd40.yaml` | stopped 23/10 at epoch 28, **not comparable** | resumed 6 times with the sampler restarting from its seed (bug fixed in `40e30c2`): replayed the windows of the first epochs, +1.4-3% vs T0 after epoch 17 |
| T2 MUDD, clean rerun | `h_6h_prova_mudd40_pulita.yaml` | done 24/10 | best epoch 31, val 2.9210 vs T0 2.9156 (+0.19%), same cost per epoch: not better, MUDD stays off |
| T3 LayerScale | `h_6h_prova_ls40.yaml` | stopped 18/10 at epoch 27 | +2.1% vs T0 at same epoch: **discarded** |
| F0 fine-tune (half IFS, corrected) | `h_6h_rif_f0.yaml` | **interrupted** 21/10 ~18:15 after evaluating the source (marker `.rifinitura_in_corso` still there) | none yet; restarts from scratch |
| F1 (IFS only), F2 (IFS uncorrected) | `h_6h_rif_f1.yaml`, `h_6h_rif_f2.yaml` | not started | |
| weight soup (mean of last 5 epochs) | `media_pesi_epoche.py` | tried on T0 16/10 | worse than best epoch: rejected |

### 21/10: what happened on the evening (memory incident)

After the move the author relaunched supervisor, T2 and F0. **T2 died four times with
`MemoryError`** while recomputing the normalization statistics (which every run recomputes
after the move, ~50 min, see ENVIRONMENT.md):

| start | end | workers | registro log |
|---|---|---|---|
| 17:53 | 18:15 | 4 | `registro/20261021_175313_61960_train_model.log` (F0 was running in parallel) |
| 18:23 | 18:25 | 4 | `registro/20261021_182332_158248_train_model.log` |
| 19:41 | 20:14 | 4 | `registro/20261021_194141_164368_train_model.log` |
| 23:33 | 23:50 | 2 | `registro/20261021_233322_52216_train_model.log` |

Diagnosis at 23:50 (measured): the **commit charge** was 86-90 GB out of a 90.8 GB limit with
only ~20 GB in visible process memory. The cause was **~6,600 leaked `rg.exe` processes (plus
as many `conhost.exe`) holding ~43 GB**, all children of one VS Code utility process
(`Code.exe --utility-sub-type=node.mojom.NodeService`, PID 26084, started 20:25), spawned at
about 2 per second from 22:59 with the command line
`rg.exe --files --hidden ... --no-ignore-parent --follow --no-config` (VS Code file search
listing the workspace). Killing them (`Stop-Process`, ~5 min) brought the commit charge from
86 to 44 GB, but ~570 new ones appeared within seconds: **the leak continues as long as that
VS Code process lives**. Check with `@(Get-Process rg -ErrorAction SilentlyContinue).Count`. The first three failures (17:53-20:14)
happened before the leak started, so they had another cause: F0 and T2 recomputing statistics
at the same time plus OneDrive (~3 GB private) uploading 324k files. Not investigated further.

**What to do before relaunching T2:**

1. Close VS Code completely (it is the parent of the leak), then check that no `rg.exe` is
   left. Reopen VS Code on the `deep-weather-forecasting` folder rather than the whole `Altro`
   workspace if the leak comes back; consider `"search.followSymlinks": false` in the
   workspace settings (`--follow` in the command line suggests a symlink/junction walk).
2. Check memory: `Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit'`. A run needs
   ~21 GB (main process ~11 GB + loaders); the statistics phase needs more.
3. Run **T2 alone** (no F0 in parallel) until the line `epoca 17` appears in its output; then
   F0 can start in another terminal if RAM allows.

### 21/10: background processes

At 22/10 10:20 VS Code had not been restarted and ~1,050 `rg.exe` were alive again (all
started after 10:00), with 3 GB of free RAM and commit charge 43.6 of 65.2 GB. No training
running. Supervisor (PID 93788, started 21/10 23:32) and the IFS collectors (analyses and
forecast steps, since 21/10 17:46) alive. On 21/10 at 23:49 the supervisor started an IMERG
extension (`scarica_imerg.py --to 2026-10-21`).

### 21/10: disk and data

~66-74 GB free on C:. Stores in use: `datasets/era5_slots_g_6h.zarr` (94.1 GB, ERA5 2002-01 ->
11/08/2026), `datasets/imerg_late_6h.zarr` (6.0 GB, extended every 6 h),
`datasets/era5_slots_ifs_oper.zarr` (2.5 GB, IFS analyses from 21/11/2025, extended every 6 h).
`era5_slots_g_4slot.zarr` (93 GB, shares 88.6 GB via hard links with the 6 h store) must be
kept: `aggiorna_accumulo_6h.py` uses it as source.

### Next steps as written on 21/10 (all done or superseded)

1. Fix the memory problem (2.3), then **finish T2** with the command in section 4.
2. Evaluate T2 against T0 per altitude band:
   `.\.venv-local\Scripts\python.exe -u scripts\valuta_per_quota.py --config configs\h_6h_prova_base40.yaml --config configs\h_6h_prova_mudd40.yaml --threads 3`
   (CPU, only while the XPU is idle or with RAM to spare). Adoption rule: paired comparison
   with no variable worse by more than 1%, Dolomites snow not worse, and lower val.
3. Run the fine-tunes F0, F1, F2 (in that order, one at a time), then evaluate them with
   `valuta_per_quota.py --ingressi-ifs` (IFS inputs = the operational situation). Criterion
   (todo A11): recover at least 1/3 of the ERA5 -> IFS gap without degrading snow, rain or wind
   by more than 1%.
4. Decide the final recipe and update `configs/h_6h_finale.yaml` (MUDD only if T2 wins;
   XSA, LayerScale off). Decide IMERG masking before the final run: real IMERG latency
   measured 42+ h (todo A7) while training masks only the last 1-3 slots.
5. Measure the validation cost (64 vs 49 min per epoch, todo) because 150 epochs at ~47 min
   is ~5 days.
6. Final 150-epoch run, then fine-tune on IFS inputs, then **freeze by 30/11** (SHA-256 of
   weights, IFS correction and forecast-code commit in a dated commit).
7. Open items not urgent for P: 3-hour slots (todo B5, costs listed, measure value first),
   the 18/10 remark of the author "c'e' qualcosa che non va con gli script adesso" (his answer
   to the follow-up question was lost in a VS Code crash: ask him), the T2 slowdown after the
   new code on 18/10 (11.2 s/step vs 8.2 before, not investigated), known bugs in
   `research/2026-10-12_caccia_errori.md`.

### Restart commands of 21/10-29/10 (obsolete: runs finished, queues dismissed)

Three plain PowerShell windows (**not Windows Terminal**: it leaked ~10 GB of GPU-shared RAM
on 16/10). Supervisor first, then trainings.

```powershell
# 1. supervisor (data collection; safe to rerun, a second copy does not start)
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\supervisore.ps1

# 2. T2 (resume; the first start recomputes normalization statistics, ~50 min)
cd "<cartella del repo>"; .\.venv-xpu\Scripts\python.exe -u scripts\train_model.py --config configs\h_6h_prova_mudd40.yaml --fold 94 --device xpu --num-workers 2 --resume

# 3. fine-tunes, one after the other (restart from scratch if interrupted)
cd "<cartella del repo>"; .\.venv-xpu\Scripts\python.exe -u scripts\rifinisci_modello.py --config configs\h_6h_rif_f0.yaml --fold 94 --device xpu --num-workers 2
# then the same with configs\h_6h_rif_f1.yaml and configs\h_6h_rif_f2.yaml

# 4. satellite queue (26/10; final stopped 27/10, A relaunched 27/10 14:19 after the tcc-anchor fix): trial A then trial B
cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\coda_prove.ps1 -Elenco scripts\coda_sat.txt -Worker 2' -WindowStyle Hidden
# 4b. guard of that queue (29/10): relaunches it when it stopped (e.g. memory exhausted) with runs left
cd "<cartella del repo>"; Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\guardia_coda.ps1 -Elenco scripts\coda_sat.txt -Worker 2' -WindowStyle Hidden

# 5. chain of trial C (27/10, todo A14), relaunched on 27/10 at 14:38 after hardening (python PID 92664); relaunch it after any
#    reboot (resumes by itself; a second copy does not start). It waits for the satellite queue, evaluates
#    A and then B with IFS inputs on the CPU, measures the loss-term gradient norms on the XPU,
#    searches term and weight on the validation loss, writes configs\h_6h_prova_loss40.yaml if a term
#    wins and starts coda_prove.ps1 -Elenco scripts\coda_loss.txt (trial C). State: logs\ricerca_perdita_h.json,
#    log: %TEMP%\dwf_bench\ricerca_perdita.log; dry run: .\.venv-local\Scripts\python.exe scripts\ricerca_perdita.py --a-secco
cd "<cartella del repo>"; powershell -ExecutionPolicy Bypass -File scripts\catena_perdita.ps1
```

Status at a glance (does not launch anything):
`powershell -ExecutionPolicy Bypass -File scripts\supervisore.ps1 -Quadro`; live, redrawn
every 30 s in its own terminal, with a verdict at the bottom (all OK / come back to the chat /
problem): add `-Segui`.

## 5. Where the history is

**Archive outside VS Code (use this first):**
`<cartella fuori dal repo>\deep-weather-forecasting_chat\` (created
22/10, ~674 MB, not in git, secrets redacted; see its `LEGGIMI.md`). It holds the raw
transcripts, the full VS Code chat session files (which also contain the part-by-part
summaries made on 21/10), the readable dialogue exports, the assistant's memory notes, the
helper scripts and the logs of `%TEMP%\dwf_bench`. Refresh it with
`strumenti\archivia_chat.py` before any VS Code reinstall.

Originals (lost if VS Code or its user data is removed):

- VS Code chat transcripts (JSONL, one event per line):
  `%APPDATA%\Code\User\workspaceStorage\b03be1e9f99e44af8777441f5bf2b50e\GitHub.copilot-chat\transcripts\`
  - `498ab3e3-5767-4923-86be-de6dec134788.jsonl`: "Il meteo" (19/08 -> 21/10, ~2,800 user
    and assistant entries; the fork kept appending here).
  - `a7a29a2b-8506-4930-990c-506e3a1b27da`: "Forked: Il meteo" (chat session file in
    `..\chatSessions\`).
  - `17dbfe90-ba55-4e8e-90e3-7c667a4521e2.jsonl`: "executor dwf" (18/09 -> 11/10; the
    executor received precise prompts written in "Il meteo" and executed them).
- Readable exports (dialogue only, no tool output), produced by
  `%TEMP%\dwf_bench\esporta_chat.py <transcript.jsonl> <dest_dir> 220000`:
  `%TEMP%\dwf_bench\chat_meteo\chat_01..08.md` and
  `%TEMP%\dwf_bench\chat_executor_dwf\chat_01..03.md` (copies in the archive under
  `esportazioni\`).
- [CHAT_HISTORY.md](CHAT_HISTORY.md) summarizes all of them.

Helper scripts in `%TEMP%\dwf_bench\` (outside git, copied to the archive under `strumenti\`): `esporta_chat.py`
(transcript -> markdown parts), `riassunto_chat.py`, `cerca_transcript.py`,
`righe_transcript.py`, `ultima_domanda.py` (recover the last question lost in a VS Code crash),
`passi_pyspy.py` and `riassumi_pyspy.py` (py-spy profile summaries), `ultime_epoche.py`,
`controllo_sorgente.py` (checks that a fine-tune source model loads), `controllo_avvio.py`
(pre-launch check; **has a bug**: it looks for the source model in the wrong path and prints
"MANCA modello sorgente" falsely), `tabella_corse.py` (the table in RUNS.md).

## 6. Things that went wrong before and must not repeat

- VS Code re-saved stale copies of `todo.md`, `losses.py`, `operational.py` (25/09, 07/10,
  08/10, 13/10, 14/10): always `git status` at resume; restore from HEAD when a file equals an
  old commit.
- Editing `src/dwf` during the first ~30-50 minutes of a run killed a run on 12/10 (loader
  workers import the code from disk at start and at first validation).
- Running heavy CPU work (evaluations, full test suite, forecasts) next to a training caused
  `MemoryError` on 16/10 and swap at a third of the speed.
- `Move-Item` of a folder locked by VS Code silently became copy+delete (21/10, 114 files of
  `.git`, no loss, `git fsck` clean). Use `[System.IO.Directory]::Move`.
- A CDS API token was once pasted in the chat (rotated right after, confirmed 25/10); never print `.env`.
- Rewriting a zarr store in place (`to_zarr(mode="w")`) fails on the read-only folders OneDrive
  leaves behind and half-deletes the store (20/11, the P dry run ran without stations): write
  next to it and swap with retried renames (`_sostituisci_store`, 86a4fa4). Freshly written
  files get transient locks from scanners: always retry renames.
- During P, editing an existing module of `src/dwf` or a P script breaks the freeze check at the
  start of every P day: analyses go into new scripts (in `%TEMP%\dwf_bench\` for one-off work)
  that import `dwf` and load `scripts/valuta_per_quota.py` with importlib.
- Heavy jobs around 09:30 UTC (from 07/12 also around 13:30 UTC, the second start) can push the
  committed memory over 85% and stop the P day (22/11).
