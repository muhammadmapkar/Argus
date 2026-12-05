# Safwaan: validation inference, unseen grid, extra seeds (GPU)

Task ids (journal/TASKS.md on branch `remaining-tasks`). Do them in this order:
1. **S1 = B0 (top priority).** All 15 checkpoints on the 37 validation patients. Unblocks Mayank's conformal ranges and flag (RQ1-RQ3).
2. **S2 = B7.** All 15 checkpoints on the 74 test patients, DEC-J02 unseen grid (RQ2).
3. **S3 = B6.** Train seeds 3 and 4 for M1 and M4, then run them on test (RQ5: is M4 vs M1 under combined stress above the 0.014 noise threshold?).

Paper slots you feed: PLANNED boxes "Validation calibration (WP1)", "finer grid of unseen conditions", "Five seeds for M1 and M4".
Read `team/README.md` first.

## 0. Setup (once, ~1 h)

```bash
git clone -b safwaan https://github.com/muhammadmapkar/Argus.git argus && cd argus
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
# PyTorch with CUDA first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt scikit-learn
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must say True
ls results/train_v3/*/seed_*/best_model.pt | wc -l           # expect 15
# BraTS 2020 (~4 GB). Kaggle token: kaggle.com > Settings > API > Create token > ~/.kaggle/kaggle.json
pip install kaggle
kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p data/raw --unzip
export RAW=$(find data/raw -type d -name MICCAI_BraTS2020_TrainingData | head -1); echo $RAW
OUT=team/results/safwaan; mkdir -p $OUT
```
Windows PowerShell: replace `export RAW=...` with `$env:RAW = (Get-ChildItem data/raw -Recurse -Directory -Filter MICCAI_BraTS2020_TrainingData)[0].FullName` and use `$env:RAW` below.

## S1. B0: validation inference (~8-12 h, start now, no wait needed)

Validation patients are safe to run any time, any number of times.
```bash
# (a) 13 trained conditions, 15 checkpoints
python -m evaluation.evaluate_v2 --raw_dir $RAW --split val --no_nifti --out_csv $OUT/val_full.csv
# (b) 7 conference stress + 7 DEC-J02 grid conditions
python -m paper2_scripts.stress_test --raw_dir $RAW --split val --grid all --no_nifti --out_csv $OUT/stress_val.csv
```
Both resume if stopped: re-run the same line. Do (a) first and push it as soon as it is done, Mayank is waiting on it.
If DEC-J02 changes when Muhammad freezes it: `git pull`, re-run (b). New ids get added, old ones are kept.

Expected:
- `val_full.csv`: 37 x 13 x 15 = 7215 rows. `stress_val.csv`: 37 x 14 x 15 = 7770 rows.
- Mean `dice_mean` on val (test numbers for reference; val can differ by ~0.03):

| Condition | M0 | M1/M4/M5/M6 |
|---|---|---|
| clean | 0.76-0.82 | 0.81-0.84 |
| kspace_snr3_r0.5_t5 (worst) | 0.50-0.60 | 0.73-0.78 |
| stress_all | 0.33-0.43 | 0.60-0.66 |

- Cross-check: last row of each `results/train_v3/<m>/seed_<k>/log.csv` has `val_clean` and `val_kspace_snr3_r0.5_t5` from training. Your val means should be within ~0.02 of those (training val used the same 37 patients).

Push right away:
```bash
git add team/results/safwaan/val_full.csv && git commit -m "B0: val_full.csv" && git push origin safwaan
```

## S2. B7: test set, DEC-J02 grid (~3-5 h, run ONCE)

Wait until Muhammad has frozen the decision log:
```bash
git fetch origin remaining-tasks && git show origin/remaining-tasks:journal/DECISIONS_JOURNAL.md | grep "Frozen on"
```
It must show a date. Then `git pull origin safwaan` and:
```bash
python -m paper2_scripts.stress_test --raw_dir $RAW --split test --confirm_test --grid fine \
       --no_nifti --out_csv $OUT/stress_grid.csv
```
Crash? Re-run the same line: it skips finished pairs. That is not a second run.

Expected: 74 x 7 x 15 = 7770 rows. Mean `dice_mean`:

| Condition | M0 | M1 (M4/M5/M6 within ~0.015) |
|---|---|---|
| grid_snr2.5_r1.0_t1 | 0.57-0.63 | 0.79-0.81 |
| grid_snr2_r1.0_t1 | 0.50-0.60 | 0.76-0.80 |
| grid_snr1.5_r1.0_t1 | 0.38-0.55 | 0.70-0.78 |
| grid_bias20 | 0.70-0.79 | 0.80-0.83 |
| grid_bias40 | 0.65-0.79 | 0.79-0.83 |
| grid_bias60 | 0.55-0.78 | 0.77-0.83 |
| grid_combined_snr2_r0.5_t5_bias40 | 0.38-0.48 | 0.68-0.73 |

Must hold (else bug): Dice at SNR 1.5 < SNR 2 < SNR 2.5 < 0.814 (SNR 3, r 1.0, 1 mm, paper) for M1. Bias 20 ≥ 40 ≥ 60 roughly. M1 above M0 everywhere.

## S3. B6: seeds 3 and 4 for M1 and M4

### Train (~3-5 h total)
Same code, same 20 epochs, same settings as the 15 paper runs. Only the seed changes.
```bash
python -m training.prepare --raw_dir $RAW --work data/cache                # ~20-30 min, ~15 GB disk
for s in 3 4; do for m in M1 M4; do
  python -m training.train_v2 --model $m --seed $s --epochs 20 --work data/cache --out results/train_v3
done; done
```
Each run writes `results/train_v3/<model>/seed_<k>/{best_model.pt,last.pt,log.csv}`. Interrupted? Re-run: it resumes.

Expected, last row of each `log.csv`:

| Column | M1 s0-2 | M4 s0-2 | OK range for s3-4 |
|---|---|---|---|
| val_clean | 0.825-0.827 | 0.826-0.829 | 0.815-0.835 |
| val_kspace_snr3_r0.5_t5 | 0.753-0.760 | 0.745-0.753 | 0.735-0.765 |
| val_mean | 0.801-0.804 | 0.796-0.800 | 0.790-0.810 |
| val_false_tumor_cm3 | 0.2 | 0.2-0.3 | under 1.0 |

Off by more than 0.01: stop, prompt 2.

### Evaluate seeds 3-4 (after DEC-J01 frozen, each command ONCE)
```bash
# val first (safe), so Mayank has 5-seed calibration data
python -m evaluation.evaluate_v2 --raw_dir $RAW --split val --models M1,M4 --seeds 3,4 --no_nifti --out_csv $OUT/val_seeds34.csv
# test: 13 trained conditions
python -m evaluation.evaluate_v2 --raw_dir $RAW --split test --confirm_test --allow_partial \
       --models M1,M4 --seeds 3,4 --no_nifti --out_csv $OUT/test_13cond_seeds34.csv
# test: conference stress + DEC-J02 grid
python -m paper2_scripts.stress_test --raw_dir $RAW --split test --confirm_test --allow_partial --grid all \
       --models M1,M4 --seeds 3,4 --no_nifti --out_csv $OUT/stress_seeds34.csv
```
Expected rows: val 37 x 13 x 4 = 1924. Test 74 x 13 x 4 = 3848. Stress 74 x 14 x 4 = 4144.
Expected: M1, M4 at `kspace_snr3_r0.5_t5` 0.755-0.780; at `stress_all` 0.61-0.66. M4 vs M1 may go either way. Do not re-run to change it.

## S4. Quick table for SUMMARY.md

```bash
python - <<'EOF'
import pandas as pd, glob
for f in sorted(glob.glob("team/results/safwaan/*.csv")):
    d = pd.read_csv(f)
    print("\n==", f, len(d), "rows")
    print(d.groupby(["model","seed","condition_id"]).patient_id.nunique().unstack().min(axis=1).to_string())  # all 37 or 74
    print(d.groupby(["condition_id","model"]).dice_mean.mean().unstack().round(3))
EOF
```

## What to deliver (commit to `safwaan`)

`team/results/safwaan/`
- S1: `val_full.csv`, `stress_val.csv`.
- S2: `stress_grid.csv`.
- S3: `val_seeds34.csv`, `test_13cond_seeds34.csv`, `stress_seeds34.csv`, and `logs/M1_seed3_log.csv` etc.
- `SUMMARY.md`: GPU name, hours per step, S4 tables, row counts, checks passed.

New checkpoints (17 MB each, fine for git). Do not commit `last.pt` or `data/cache`:
```bash
git add results/train_v3/M1/seed_[34]/best_model.pt results/train_v3/M4/seed_[34]/best_model.pt \
        results/train_v3/M1/seed_[34]/log.csv results/train_v3/M4/seed_[34]/log.csv team/results/safwaan
git commit -m "B6: seeds 3-4" && git push origin safwaan
```
After each step, message Muhammad and Mayank.

## Ask your Claude (copy-paste)

Paste this first, then the specific prompt:

> Context: brain tumor segmentation journal paper, BraTS 2020, simulated low-field MRI degradation. Repo muhammadmapkar/Argus, branch `safwaan`. Read `team/TASKS_SAFWAAN.md`, `training/train_v2.py`, `evaluation/evaluate_v2.py`, `paper2_scripts/stress_test.py`. Models M0-M6 are 2D U-Net variants trained 20 epochs, checkpoints in `results/train_v3/<model>/seed_<k>/`. The test set (74 patients) is run once per command; never suggest tuning on it. I must not change the training protocol, epochs, or conditions.

1. **Setup errors** (CUDA, import errors, `No checkpoints found`, `Missing: [...]`):
   > Full error: [paste]. Output of `python -c "import torch;print(torch.__version__, torch.cuda.is_available())"` and `ls results/train_v3/*/seed_*`: [paste]. Fix my environment or command. Note `--allow_partial` exists for seeds 3-4 test runs, `--grid` for stress_test.

2. **Seed 3/4 training off** (val numbers outside the range):
   > New run [model, seed] ended with log.csv last rows: [paste]. Seeds 0-2 ended at [paste from results/train_v3/<model>/seed_0..2/log.csv]. Compare. Is it within seed noise? Check that degradation augmentation was ON (training prints it), batch 32, 20 epochs, same --work cache. Do not change hyperparameters.

3. **Out of GPU memory**:
   > CUDA OOM in [training/evaluation], GPU [name, GB]. Log: [paste]. For evaluation I may lower `--batch`. For training, tell me if lowering `--batch` changes results versus the paper runs (it does, so suggest gradient accumulation or tell me to use Kaggle T4 with `training/train_kaggle.ipynb` instead).

4. **Row counts wrong**:
   > [file] has [N] rows, expected [M]. Write a pandas check grouping by model, seed, condition_id counting patients. Find which pairs are missing and the exact command to fill them (the scripts resume).

5. **Monotonic check fails** (e.g. SNR 1.5 Dice higher than SNR 2):
   > Mean Dice by condition: [paste S5 table]. SNR 1.5 should be worst. Read `STRESS_FINE` in stress_test.py and `degrade_volume` in pilot/pilot.py. Is the condition built correctly? Is my CSV mixing files? Do not re-run the test set until we find a code bug.

6. **Numbers differ from expected, no bug**:
   > S5 tables: [paste]. Expected ranges: [paste from TASKS]. Say in 5 lines which differences matter and which are seed noise (noise threshold 0.014 Dice).
