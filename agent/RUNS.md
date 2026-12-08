# Training runs

Every run folder under `models/`, generated on 21/10/2026 with
`%TEMP%\dwf_bench\tabella_corse.py` (reads `fold_*/history.json` or
`latest/training_state.json` and `latest/metadata.json`; run from the repo root with
`.venv-local`). "completed" means the checkpoint metadata says so; "median min/epoch" is the
median wall time of the recorded epochs.

**Validation losses are comparable only inside the same group**: the loss definition, the
store, the output horizon and the heads changed several times. The groups are listed after the
table.

| run | fold | best epoch | best val_loss | last epoch | completed | median min/epoch | last write | group |
|---|---|---|---|---|---|---|---|---|
| `ab_base` | fold_00 | 17 | 0.6776 | 19 | yes | 3 | 2026-08-18 | A |
| `ab_suolo` | fold_00 | 18 | 0.5307 | 19 | yes | 4 | 2026-08-18 | A |
| `exp_piu_dati` | fold_13 | 18 | -3.6480 | 19 | yes | 30 | 2026-08-19 | A |
| `exp_stato_completo` | fold_13 | 19 | -4.3399 | 19 | yes | 38 | 2026-08-21 | A |
| `notte_357` | fold_00 | 11 | -3.2448 | 19 | yes | 22 | 2026-08-19 | A |
| `prova_notte` | fold_00 | 0 | 1.0000 | 1 | yes | 0 | 2026-08-18 | A (smoke) |
| `prova_operai` | fold_00 | 1 | 10.4822 | 1 | yes | 3 | 2026-08-18 | A (smoke) |
| `sfida_global` | fold_00 | 9 | 0.9755 | 11 | yes | 5 | 2026-08-18 | A |
| `g_4slot` | fold_94 | 0 | 51.6355 | 0 | yes | 0 | 2026-09-18 | B (smoke) |
| `g_lungo` | fold_94 | 39 | 12.4203 | 39 | yes | 46 | 2026-09-20 | B |
| `h_lungo` | fold_94 | 39 | 6.8209 | 39 | yes | 69 | 2026-09-23 | B |
| `g2_lungo` | fold_94 | 11 | 15.8762 | 11 | no | 190 | 2026-09-25 | B |
| `h_3_rumore_ingresso` | fold_94 | 39 | 6.1272 | 39 | yes | 86 | 2026-09-29 | B |
| `h_2_mixer_temporale` | fold_94 | 39 | 5.9909 | 39 | yes | 78 | 2026-09-30 | B |
| `h_2_xpu_40_50` | fold_94 | 40 | 5.9293 | 44 | yes | 75 | 2026-10-01 | B |
| `h_5_embedding` | fold_94 | 6 | 15.4709 | 6 | no | 153 | 2026-10-01 | B |
| `h_4_ema` | fold_94 | 39 | 5.8887 | 39 | yes | 32 | 2026-10-02 | B |
| `h_2_loss_corretta` | fold_94 | 39 | 1.3306 | 39 | yes | 42 | 2026-10-03 | C |
| `h_4_loss_corretta` | fold_94 | 39 | 1.3245 | 39 | yes | 45 | 2026-10-04 | C |
| `h_5_embedding_ema` | fold_94 | 5 | 2.3878 | 5 | no | 43 | 2026-10-04 | C (stopped) |
| `h_5_1_embedding_mixer_ema` | fold_94 | 2 | 2.8415 | 2 | no | 48 | 2026-10-04 | C (stopped) |
| `h_7_drop_path_layerscale` | fold_94 | 39 | 1.5139 | 39 | yes | 46 | 2026-10-05 | C |
| `h_8_sink_rifinitura` | fold_94 | 39 | 1.3182 | 39 | yes | 53 | 2026-10-06 | C |
| `h_9_gated_attention` | fold_94 | 39 | 1.3135 | 39 | yes | 29 | 2026-10-06 | C |
| `h_feat_1_sole` | fold_94 | 39 | 1.2980 | 39 | yes | 29 | 2026-10-07 | C |
| `h_feat_2_versante` | fold_94 | 39 | 1.3142 | 39 | yes | 32 | 2026-10-08 | C |
| `h_feat_3_costa` | fold_94 | 39 | 1.3132 | 39 | yes | 32 | 2026-10-09 | C |
| `h_feat_4_senza_pioggia` | fold_94 | 39 | 1.2913 | 39 | yes | 31 | 2026-10-10 | C' |
| `h_6h_base` | fold_94 | 39 | 1.0350 | 39 | yes | 27 | 2026-10-11 | D |
| `h_6h_muon_testa` | fold_94 | 39 | 0.7932 | 39 | yes | 26 | 2026-10-12 | D |
| `h_6h_muon_60` | fold_94 | 59 | 0.7086 | 59 | yes | 29 | 2026-10-14 | D |
| `h_6h_prova_base40` (T0) | fold_94 | 31 | 2.9156 | 39 | yes | 45 | 2026-10-16 | E |
| `h_6h_prova_base40_media` | fold_94 | 31 | 2.9156 | 39 | yes | 45 | 2026-10-16 | E (soup of T0) |
| `h_6h_prova_ls40` (T3) | fold_94 | 27 | 2.9838 | 27 | no | 64 | 2026-10-18 | E |
| `h_6h_prova_xsa40` (T1) | fold_94 | 36 | 2.9361 | 39 | yes | 49 | 2026-10-20 | E |
| `h_6h_prova_mudd40` (T2) | fold_94 | 16 | 2.9986 | 16 | no | 59 | 2026-10-21 | E |
| `h_6h_rif_f0` (F0) | fold_94 | - | - | - | no (interrupted) | - | 2026-10-21 | F |

Notes on the table:

- Epochs are 0-based in `history.json` (epoch 39 = the 40th).
- `h_6h_prova_base40_media` copies the history of T0; its own evaluation (16/10) was worse
  than the best epoch (T +0.5% domain, +1.1% Dolomites): soup rejected.
- `h_6h_rif_f0` has `weights.npz`/`metadata.json` written at 18:12 on 21/10: that is the
  **source model evaluated as epoch -1** (the fine-tune keeps the source if it does not
  improve). The marker `.rifinitura_in_corso` means it was interrupted; the script restarts
  it from scratch. The table script prints "yes" for it because of the top-level metadata;
  ignore that.

## Groups

- **A (August, remote Linux machine, fold 0/13).** First pipeline: 3 slots per day
  (06/12/18 UTC, unequally spaced), 7 input days, diurnal-persistence anchoring, Gaussian NLL
  (hence negative values). Models B/C/D/E of the August campaign; baseline B t2m RMSE 1.851.
  Details: `docs/ESPERIMENTI.md`, `docs/PROGRESS.md`, `docs/VARIANTS.md`.
- **B (4-slot store 00/06/12/18, fold 94, loss with the broadcast bug).** Until 02/10
  `masked_mean` had a broadcasting bug that inflated the loss (details in
  `research/2026-09-30_verifica_loss_broadcast.md` and `research/2026-10-04_h2_h4_loss_corretta.md`). G = `GlobalContextNet`, H = `AtlasNet`
  renamed `window_gist`. H beat G (val 6.82 vs 12.42; test MAE 0.87 vs persistence 1.65); G2
  (7.3 M parameters) confirmed the advantage is architectural (`research/2026-09-25_confronto_g_h_g2.md`).
  H_2 temporal mixer kept, H_3 input noise rejected, H_4 EMA kept, H_5 embedding rejected.
- **C (corrected loss, 4-slot store, 1-hour accumulations).** H_2/H_4
  re-run with the fixed loss; H_4 EMA became the reference (1.3245). H_5/H_5.1 stopped early
  (worse). H_7 drop path + LayerScale rejected (+14%). H_8 attention sink + refinement
  rejected (-0.5% for +19% cost). **H_9 gated attention adopted** (1.3135, -0.83%, +4.2% cost).
  Feature trials on H_9: sun geometry kept (1.2980), slope ("versante") and coast dropped.
  C' (`h_feat_4_senza_pioggia`): no `tp`/`sf` in input; Dolomites snow +0.6%, val lower only
  because the input set differs.
- **D (6-hour store `era5_slots_g_6h.zarr`, 9 output slots, no `tp`/`sf` in input).**
  `h_6h_base` = H_9 + sun with AdamW (1.0350). Muon per head (`cmuon`) gave T -5.8%,
  wind -5.3%, rain -4.9% on the domain (0.7932). 60 epochs vs 40: further -2% (0.7086), which
  led to the decision of 150 epochs for the final run.
- **E (current recipe: 28 output slots = 7 days, snow threshold heads 1/10/20 mm, IMERG
  input with masking, cmuon).** The A12 trials (ideas from the "Limite 1B" LLM report):
  T0 base, T1 XSA (discarded +0.7%), T2 MUDD (clean rerun +0.19%, off), T3 LayerScale
  (discarded +2.1% at epoch 27). From 25/10: the 7-day final (stopped 27/10, recipe still
  open), trials A and B (satellite clouds/snow replacing `tcc`/`sd`, rejected 01/11), D
  (regularization, rejected 03/11) and E (weighted threshold heads, stopped after 2 epochs:
  its val is not comparable).
- **F (fine-tunes on real IFS inputs, A11).** Source: T0 (`models\h_6h_prova_base40\fold_94`,
  9,921,865 parameters, 27 statistics). F0 half IFS corrected, F1 only IFS, F2 IFS without A1
  correction; lr 3e-5, 8 epochs, validation with IFS inputs. None adopted (25/10, DECISIONS
  D25).
- **G (5 days: 20 output slots, from 02/11).** Base, satellites, upper air, its replica,
  stations per cell (A22), stations as points (A23), the final run and its extension; vals
  comparable inside G except `h_6h_5g_sat_neve40` (weighted heads). Fold 82 of the final
  recipe is the R model: its val is on February-April 2023, not comparable with fold 94.

## Runs from 22/10 to 23/11/2026

Same columns, from the same table script on 23/11; `*_media` folders hold averaged weights
(descriptive), `*_scartata_*` folders are discarded starts.

| run | fold | best epoch | best val_loss | last epoch | completed | median min/epoch | last write | group |
|---|---|---|---|---|---|---|---|---|
| `h_6h_prova_mudd40_pulita` | fold_94 | 31 | 2.9210 | 39 | yes | 41 | 2026-10-24 | E (T2 clean) |
| `h_6h_rif_f0` | fold_94 | 0 | 3.1424 | 4 | yes | 68 | 2026-10-25 | F |
| `h_6h_rif_f1` | fold_94 | 0 | 3.1727 | 3 | yes | 64 | 2026-10-25 | F |
| `h_6h_rif_f2` | fold_94 | 0 | 3.2050 | 4 | yes | 69 | 2026-10-25 | F |
| `h_6h_finale` | fold_94 | 33 | 2.9004 | 51 | no | 49 | 2026-10-27 | E (7-day final, stopped) |
| `h_6h_prova_sat40` | fold_94 | 22 | 2.9401 | 30 | yes | 47 | 2026-10-28 | E (A) |
| `h_6h_prova_sat_aum40` | fold_94 | 22 | 2.9567 | 30 | yes | 61 | 2026-10-30 | E (B) |
| `h_6h_prova_neve40` | fold_94 | 2 | 4.0162 | 2 | no | 55 | 2026-11-02 | E (E, stopped) |
| `h_6h_prova_reg40` | fold_94 | 31 | 2.9060 | 39 | yes | 44 | 2026-11-03 | E (D) |
| `h_6h_5g_sat40` | fold_94 | 38 | 2.4060 | 39 | yes | 52 | 2026-11-05 | G (satellites) |
| `h_6h_5g_sat_neve40` | fold_94 | 38 | 2.7186 | 39 | yes | 54 | 2026-11-07 | G (E at 5 days) |
| `h_6h_5g_base40` | fold_94 | 38 | 2.4227 | 39 | yes | 35 | 2026-11-08 | G (base, safety net of P) |
| `h_6h_5g_sat_quota40` | fold_94 | 38 | 2.3759 | 39 | yes | 50 | 2026-11-10 | G (upper air) |
| `h_6h_5g_sat_quota40_replica` | fold_94 | 39 | 2.3916 | 39 | yes | 48 | 2026-11-12 | G (replica, other seed) |
| `h_6h_5g_stazioni40` | fold_94 | 38 | 2.4047 | 39 | yes | 64 | 2026-11-14 | G (A22) |
| `h_6h_5g_stazioni_punti40` | fold_94 | 38 | 2.3896 | 39 | yes | 49 | 2026-11-16 | G (A23) |
| `h_6h_5g_finale` | fold_94 | 45 | 2.3579 | 75 | yes | 55 | 2026-11-19 | G (final, frozen epoch 45) |
| `h_6h_5g_finale_estesa` | fold_94 | 45 | 2.3579 | 80 | no | 53 | 2026-11-21 | G (extension 76-80, stopped) |
| `h_6h_5g_finale` | fold_82 | 35 | 2.3646 | 65 | yes | ~58 | 2026-11-23 | G (R model) |

## Runs from 26/11/2026

The 1-km INCA nest (A24, `configs/h_6h_5g_innesto.yaml`): its val_loss adds the mean NLL of the
four 1-km outputs, so only its coarse part (val_loss minus the mean of `innesto_*` in
`val_components`) compares with group G. Report: `research/2026-12-02_innesto_inca_esito.md`.

| run | fold | best epoch | best val_loss | last epoch | completed | median min/epoch | last write | group |
|---|---|---|---|---|---|---|---|---|
| `h_6h_5g_innesto` | fold_94 | 52 | 2.4743 (coarse 2.3851) | 75 | no | 74 | 2026-12-02 | G + 1-km term (A24, stopped by the author) |

## Frozen configuration (23/11/2026)

`configs/h_6h_5g_finale.yaml` (fingerprint 750c26951e69), epoch 45 of fold 94, with the safety
net `configs/h_6h_5g_base40.yaml`; fingerprints in `configs/congelamento_p.json`. The 7-day
`configs/h_6h_finale.yaml` is history.

## How to compare two runs

```powershell
.\.venv-local\Scripts\python.exe -u scripts\valuta_per_quota.py --config configs\h_6h_5g_sat_quota40.yaml --config configs\<other>.yaml --ingressi-ifs --threads 3
```

Paired comparison on 5-day blocks with 95% bootstrap intervals, whole domain and Dolomites,
altitude bands <700, 700-1200, 1200-1700, >1700 m; `--ingressi-ifs` for IFS inputs. Run it on
the CPU only when RAM allows (not next to a training that is near its memory limit).
