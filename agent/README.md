# Agent folder

Documents meant for whoever **develops** the project, human or agent. They are not
reading material for someone who only wants to use the forecaster: that lives in the
root (`README.md`) and in `docs/`.

The separation is deliberate. A document that has to explain to a user how to get a
forecast and a document that has to let an agent pick the work back up cold have
different readers, different lifetimes and different criteria of truth: keeping them
together means neither one stays up to date.

## What to read, and in what order

If you are picking the project back up without having seen anything of what happened
before, read in this sequence:

| order | file | answers |
|---|---|---|
| 1 | [`HANDOFF.md`](HANDOFF.md) | where we are now (21/10/2026), what to do next, restart commands |
| 2 | [`WORKING_WITH_THE_AUTHOR.md`](WORKING_WITH_THE_AUTHOR.md) | the author's rules and preferences |
| 3 | [`ENVIRONMENT.md`](ENVIRONMENT.md) | machine, paths, interpreters, XPU, OneDrive, memory, PowerShell traps |
| 4 | [`todo.md`](todo.md) | the live plan (Italian), binding decisions D1-D7 |
| 5 | [`RUNS.md`](RUNS.md) | every training run and its result |
| 6 | [`CHAT_HISTORY.md`](CHAT_HISTORY.md) | chronology of the chats 19/08 -> 21/10 |
| 7 | [`DECISIONS.md`](DECISIONS.md) | why things are the way they are, with the measurements that prove it |
| 8 | [`CONVENTIONS.md`](CONVENTIONS.md) | how work is done here, and which traps have already cost time |

`STATE.md` and `PLAN.md` describe August-September and are kept for history.

Dated reports on finished work live in [`research/`](research/). Start from
`research/2026-09-25_confronto_g_h_g2.md` for the current architecture result and
`research/2026-09-22_letteratura_e_tempo_reale.md` for literature and realtime data.
[`todo.md`](todo.md) holds only future work.

`STATE.md` must be rewritten every time something really changes. `PLAN.md` must be
updated by marking the finished steps and adding the ones that come up. `DECISIONS.md`
is append only: a superseded decision is annotated as superseded, not deleted.

## The rule that counts more than the others

The statements in these documents must be **verifiable**. If a number is written here,
somewhere there is the command that produces it, and it is stated. If something has not
been measured, it must be written that it has not been measured.

The project has already changed direction three times because a measurement contradicted
a reasonable expectation: the diurnal persistence beating the model, the architectures
indistinguishable from the noise between seeds, the ERA5 latency confirmed only after
probing it. A document reporting impressions instead of measurements would have hidden
all three.
