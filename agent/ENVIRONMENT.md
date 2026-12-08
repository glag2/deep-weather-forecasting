# Environment

Machine, paths, interpreters, accelerators, network and the traps that cost time. State at
21/10/2026.

## Machine

- Windows laptop, **31.4 GB RAM**, pagefile ~59 GB (commit
  limit ~90.8 GB), disk C: with ~66-74 GB free on 21/10.
- GPU: **Intel Arc integrated** (XPU in PyTorch). Its memory **is system RAM** (shared): every
  GB used by a training on the XPU, by Windows Terminal, by VS Code or by OneDrive is taken
  from the same pool. When RAM goes to swap the GPU waits for host copies (the "0% GPU" gaps
  of 17-18/10).
- The author reported the PC showing signs of failure: this is why the project was moved into
  OneDrive on 21/10 (cloud copy).
- Earlier (August - mid September) the project ran on a remote Linux machine over SSH
  (on the local network); everything was transferred to the laptop on
  17-18/09 (SMB/robocopy, 111 GB, verified bit-exact). The remote machine is no longer used.

## Paths

| what | path |
|---|---|
| repo | `<cartella del repo>` |
| rest of the old `C:\dev` | `<cartella fuori dal repo>\C_dev_resto` |
| leftovers | `C:\dev\deep-weather-forecasting` holds 5 empty folders locked by VS Code (`.git`, `agent`, `src`, `src\dwf`, `src\dwf\models`); delete them after a VS Code restart |
| logs and state of background jobs | `%TEMP%\dwf_bench\` (outside OneDrive on purpose) |
| supervisor state | `%TEMP%\dwf_bench\supervisore\` |
| run logs with code snapshot | `registro\<date>_<time>_<pid>_<script>.log` and `_codice.zip` |
| data | `datasets\` (gitignored) |
| models | `models\<run>\fold_94\` (best), `latest\` (last), `epoche\` (last 5) |

The path contains spaces: **always quote it**; in PowerShell prefer `Set-Location -LiteralPath`.

## Interpreters

| venv | use |
|---|---|
| `.venv-local` | CPU: data, tests, evaluations, forecasts, collectors |
| `.venv-xpu` | torch 2.13.0+xpu: training and step measurements on the Arc |
| `.venv` | removed on 10/11 to free disk (old, unused; the August launchers `esegui_esperimenti.ps1`, `lancia_addestramento.ps1`, `scarica_storico.ps1` still point to it) |

- Python 3.12 managed by `uv` (`%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none`).
- Editable install: each venv has `Lib\site-packages\_editable_impl_deep_weather_forecasting.pth`
  pointing to the repo `src`; it was rewritten for the new path on 21/10. If imports of `dwf`
  fail after a move, that file is the first suspect.
- Installing with `uv` inside OneDrive fails with **os error 396** (hard links): set
  `$env:UV_LINK_MODE = 'copy'` first. Do not add dependencies without asking.
- Tests: `.\.venv-local\Scripts\python.exe -m pytest -q` (~1,340 tests in mid October). Not
  while a training runs (RAM).

## Network (TLS-inspecting proxy)

- HTTPS goes through a MITM proxy. Every downloading process needs
  `$env:REQUESTS_CA_BUNDLE = Join-Path $env:TEMP 'dwf_bench\windows_roots.pem'` (and
  `SSL_CERT_FILE` for some tools). The PEM is an export of the Windows root store; the
  supervisor and the station scripts read it from that fixed path, so if `%TEMP%` is cleaned
  the collectors fail on TLS until it is regenerated (command used on 06/10):

  ```powershell
  New-Item -ItemType Directory -Force (Join-Path $env:TEMP 'dwf_bench') | Out-Null; $pem = Join-Path $env:TEMP 'dwf_bench\windows_roots.pem'; $certi = @(Get-ChildItem Cert:\LocalMachine\Root) + @(Get-ChildItem Cert:\CurrentUser\Root) + @(Get-ChildItem Cert:\LocalMachine\CA); $testo = foreach ($c in ($certi | Sort-Object Thumbprint -Unique)) { '-----BEGIN CERTIFICATE-----'; [Convert]::ToBase64String($c.RawData, 'InsertLineBreaks'); '-----END CERTIFICATE-----' }; [IO.File]::WriteAllLines($pem, [string[]]$testo)
  ```
- `uvx py-spy` additionally needs `$env:UV_NATIVE_TLS = 1`.
- Hugging Face and some portals may be blocked; data portals used by the project work.

## OneDrive

- Moved on 21/10 by renaming (no copy): 239 GB, ~324,000 files, above Microsoft's ~300k files
  guidance for a synced library. Upload runs in the background; `OneDrive.exe` used 2.6-3 GB.
- The whole project is pinned "always keep on this device" (`attrib +P`, took 643 s): files
  must never become online-only placeholders, or the zarr stores would be downloaded on read.
- **OneDrive marks every folder read-only** (`attrib` shows `R`; files are not). Windows then
  refuses `rmdir` with `PermissionError: [WinError 5]`. On 22/10 this killed T2 after a 5-hour
  epoch, when it pruned the oldest `epoche\epoca_*`. Fixed in `83054fd`:
  `dwf.persistence.rimuovi_cartella` clears the flag; use it for any folder deletion. Git's
  automatic cleanup hits the same problem and asks "Deletion of directory '.git/objects/xx'
  failed. Should I try again? (y/n)". Answer `n`, which is harmless, or clear the flag first:
  `Get-ChildItem .git\objects -Directory -Force | ForEach-Object { $_.Attributes = $_.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly) }`.
- Workspace settings in `Altro\.vscode\settings.json` exclude from the watcher and search:
  `**/deep-weather-forecasting/{datasets,models,registro,logs,tmp,Data}/**`, `**/.venv*/**`,
  `**/C_dev_resto/**`.
- On 21/10 evening a VS Code file-search service spawned ~6,600 `rg.exe --files --follow`
  processes in an hour (~43 GB of committed memory), which made trainings die with
  `MemoryError`. If `Get-Process rg` shows more than a handful, close VS Code. See HANDOFF 2.3.

## Normalization statistics cache

- `datasets/tables_g_4slot/norm_stats_cache/`. The key includes the **absolute paths of the
  stores** and the **identity of the IMERG store** (which the supervisor extends every 6 h).
- Consequence: after the move, and every time IMERG has grown, a new run (or a `--resume`)
  recomputes the statistics (~50 min, heavy on RAM). Values were verified identical (18/10,
  difference 0 on mean and std of the 27 variables), so runs stay comparable. Fine-tunes reuse
  the statistics stored in the source checkpoint.
- Known weakness (bug hunt 12/10): the identity hashes chunk names and shapes, not content.

## Memory budget (measured 16-18/10)

| item | GB |
|---|---|
| training main process (model, optimizer, batch on XPU) | ~11 |
| each DataLoader worker | ~2.4 |
| validation, since 16/10 in the main process | 0 extra (was ~9 with workers) |
| Windows Terminal (16/10, leak) | ~10 |
| OneDrive during upload | ~3 |
| VS Code (several processes) | ~5-8 |

Two trainings in parallel with 2 workers each fit only with swap (18/10: T1 4.7 s/step and
T2 7.5 s/step, combined ~2.9 s/step, the same throughput as one run without swap).

## GPU feeding (17-18/10)

Profiled with py-spy (`uvx py-spy record`/`dump`, summaries with `passi_pyspy.py`):
- 39-55% of the main thread time was the **synchronous copy of the batch** (~0.3 GB) to the
  XPU, slowed by swap: those were the 0% GPU gaps.
- Muon launched one orthogonalization per block (164 blocks): ~1-3 s per step on XPU.

Fixes (commits `7e01232`, `a481865`, active from the next start of each run):
`batch_anticipati` thread prefetching the next batch to the device through pinned memory;
Muon orthogonalizing blocks of the same shape in one batched call (`ortogonalizza_pila`,
3.1 s -> 0.035 s per step, differences ~1e-6); `masked_mean` choosing on the device instead
of reading on the host; per-step losses read at the end of the epoch. bf16 mixed precision was
measured: no speed-up on the Arc, rejected.

Epoch times: T0 ~45-49 min, T1 ~49, T3 ~64 (validation without workers, to be measured), T2
~59 at 2 workers. 150 epochs at ~47 min is ~5 days.

## Supervisor and dashboard

- `scripts\supervisore.ps1`: every 5 minutes keeps the collectors alive and runs periodic jobs
  (IFS conversion and IMERG extension every 6 h, Meteotrentino every 24 h, other station
  networks every 7 days). Prints a status board every 30 minutes.
- `-Quadro`: print the board once, launch nothing (works while a supervisor runs). Named
  `-Quadro` because PowerShell variables are case-insensitive and `-Stato` clashed with an
  internal `$stato`.
- `-Quadro -Segui`: live board redrawn every 30 s (`-OgniSecondi` to change); also shows
  runs launched by hand (`registro\*_<pid>_train_model.log`), long downloads with ETA and a
  stall warning, next periodic runs, committed memory, the phase-A programme with the freeze
  margin, and progress bars. A verdict at the bottom (TUTTO OK / E' ORA DI TORNARE IN CHAT /
  PROBLEMA) is built from signals each section raises (`Segnala`), copied to the window
  title, with a beep when it changes. The phase-A steps, their chat actions and the configs
  that mark the trial code as ready are data at the top of the script (`$programma`,
  `$configProve`): update them when the plan changes. Ctrl+C closes only the board.
- `-ConCoda`: also launch the training queue (`coda_prove.ps1`). Off by default since 18/10.
- `-UnGiro`: one cycle only. `-InstallaAvvioAutomatico` / `-RimuoviAvvioAutomatico`: run at
  logon (may be blocked on that laptop; not installed).
- `scripts\coda_prove.ps1 -Elenco scripts\coda_a.txt -Worker 2`: one queue per terminal;
  skips finished runs, resumes interrupted ones, waits if the run is alive elsewhere.

## PowerShell 5.1 traps

- Variables are case-insensitive (`$Stato` == `$stato`).
- `*>` and `>` redirection write **UTF-16**; read with `Get-Content -Encoding Unicode` or
  re-save as UTF-8.
- Scripts must be **ASCII** (no accented letters) or 5.1 misreads them.
- `&&` does not exist; use `;`.
- `Move-Item` of a directory that cannot be renamed (lock) falls back to copy+delete without
  saying so. Use `[System.IO.Directory]::Move(src, dst)` item by item; for a locked directory,
  create the destination and move its children.
- Paths with spaces: quote, or `-LiteralPath`.
- The terminal tool of the assistant times out on slow `Get-CimInstance` queries when tens of
  thousands of processes exist (21/10): keep queries narrow.

## VS Code

- Crashed several times (out of memory, 10/10 and 16-21/10); each crash may lose the last
  question of the author and may **re-save stale buffers** over newer files.
- The chat transcripts are the memory of the project (HANDOFF section 5).
