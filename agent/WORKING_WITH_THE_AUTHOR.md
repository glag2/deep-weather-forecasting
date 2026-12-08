# Working with the author

Rules and preferences of Gabriele, collected from two months of chat (19/08 -> 21/10/2026).
Most of them were stated after something went wrong; the reason is given so that the rule can
be applied to cases it does not literally cover. The general repository rules are in
`../AGENTS.md` (and, for this workspace, `Altro\AGENTS.md` and `Altro\CLAUDE.md`); this file
adds what is specific to this project and this author.

## Communication

- **Chat in Italian**, concise, results first. He reads on the phone at times: no walls of text.
- **Choices between options go through the structured question tool** (vscode_askQuestions),
  never as "option A / B / C" inside the text. Recommend one option and say why.
- **Give one set of commands, direct, copy-pasteable, with full quoted paths.** He said
  "non darmi comandi strani": no wrapper scripts, no `Start-Process` gymnastics when he asked
  for a training command; the plain `python.exe -u scripts\train_model.py ...` line.
- Always use **the exact paths** he gives; never shorten them or invent an equivalent.
- Explain in plain words when he asks "what does this mean": he asked several times for the
  dashboard and the reports to be readable by a person (e.g. "altro carico" was unclear; it
  became "programma esterno al progetto: X usa N GB di RAM").
- Do not state success without proof. Separate measured, documented, estimated.
- When VS Code crashes and a question of his is lost, recover it from the transcript
  (`%TEMP%\dwf_bench\ultima_domanda.py`) and ask it again rather than guessing.

## Files and language

- Code, comments, commit messages: **English**. Files in `agent/` (except `todo.md`): English.
- `docs/`, `todo.md`, research reports, dashboard text: **Italian without accented letters**
  (apostrophes instead: `e'`, `piu'`), because the PowerShell 5.1 scripts must stay ASCII and
  the files are read in consoles with mixed encodings.
- Comments only where a constraint is not obvious; no narrative docstrings.
- Run naming: `<architecture>_<version>_<word>`; config file, `models_subdir` and
  `artifacts_subdir` (prefixed `artifacts_`) coincide. **Never modify the config of a run that
  is finished or in progress**: each trial is a new config.

## Git

- Commit **file by file** (`git add path/a path/b`), never `git add -A`, `.` or a directory.
- Messages short, imperative, English, no tool attribution or trailers.
- **Never push**, merge, rebase, amend, reset or cherry-pick without an explicit request
  right before the action.
- Commit right after each piece of work: VS Code has repeatedly overwritten files with stale
  buffers, and git is the only reliable copy.
- At every resume: `git status`; a file changed "by itself" may be a stale overwrite
  (`git log --find-object=<blob>` tells which old commit it equals).

## Secrets

- Credentials are in `.env` (CDS, CDSE, NASA Earthdata, EUMETSAT). Never print, log or ask
  for them in chat. A CDS token was pasted in the chat once; it was rotated right after
  (confirmed 25/10).

## Running jobs

- He wants the machine to work **while he is away** and accepts that RAM goes to swap ("la
  RAM puo' anche andare in swap, non c'e' problema"), but swap starves the GPU (integrated
  Intel Arc uses system RAM): explain the trade-off with numbers when it matters.
- He prefers **parallel runs in separate terminals** over a sequential queue (decided 18/10):
  the supervisor now only does data collection; trainings are launched by him by hand.
- Long jobs must survive the editor: detached processes, logs in `%TEMP%\dwf_bench\`.
- **Not Windows Terminal** for long jobs (leaked ~10 GB GPU-shared RAM on 16/10); plain
  PowerShell windows.
- While a training runs: no heavy CPU work from the assistant (evaluations, full test suite,
  forecasts), and no edits to `src/dwf` until the first `epoca N` line of the run has appeared.
- Before launching anything, check that it is not already running
  (`Get-CimInstance Win32_Process`): never two processes on the same checkpoint or manifest.

## Scientific rules he set

- **H puro** (08/10): no other model's forecasts as input, no hybrid post-processing. IFS is
  only the competitor.
- **Only public / research data sources** (official portals; the ECMWF-run AWS mirror of open
  data is accepted). No private companies' services.
- **Only inputs that exist in real time** (D6, 14/10).
- Decide on fold 94 validation with the contract limits and `valuta_per_quota.py`; one
  declared seed; at equal quality, the cheaper solution; fold 94 test only diagnostic; period
  R opened once.
- He wants improvements from the literature tested on **40-epoch trials before** the expensive
  final run ("non mettere limiti tipo 60" for the final: 150 epochs).
- He rejected the weight soup, the XSA and the LayerScale on measurements, not on taste: keep
  presenting measurements.

## Budget and calendar

- He runs out of assistant credits around the end of October (D7): in that period spend
  effort on code that November needs, and let the XPU work alone.
- Freeze by 30/11/2026 is a hard constraint: missing it moves P to winter 2027-28.

## Tone

- He appreciates the assistant noticing problems proactively (the 0% GPU gaps, the memory
  leak) and fixing their root cause, and dislikes being given workarounds or vague estimates.
  Estimates that turned out wrong (e.g. "14 s per step" read from GPU peaks, 18/10) were
  corrected openly in the todo; keep doing that.
