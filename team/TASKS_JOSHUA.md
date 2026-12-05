# Joshua: nnU-Net baselines (GPU)

Goal: answer RQ4. "Does degradation-aware training help a strong standard model too, or only our small U-Nets?"
You train nnU-Net 2D twice: N0 on clean images, N1 on degraded images. Then score both on all test conditions.
Task ids (journal/TASKS.md on branch `remaining-tasks`): B4 = N0, B5 = N1.
Paper slots you fill: Table "Mean 3D Dice at selected conditions" (the two `TBD` columns), the unseen-degradation table, PLANNED box "nnU-Net baseline (WP4)".

Read `team/README.md` first.

## 0. Setup (once, ~1 h)

Linux or WSL2 recommended. nnU-Net on plain Windows works but is slower and fussier.

```bash
git clone -b joshua https://github.com/muhammadmapkar/Argus.git argus && cd argus
python -m venv .venv && source .venv/bin/activate
# PyTorch with CUDA first: pick your CUDA at https://pytorch.org/get-started/locally/
pip install -r requirements.txt scikit-learn nnunetv2
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must say True
# BraTS 2020 (~4 GB). Kaggle token: kaggle.com > Settings > API > Create token > ~/.kaggle/kaggle.json
pip install kaggle
kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p data/raw --unzip
export RAW=$(find data/raw -type d -name MICCAI_BraTS2020_TrainingData | head -1); echo $RAW
ls $RAW | wc -l             # expect 371 (369 patients + 2 csv)
# nnU-Net folders. Put them on a disk with >= 120 GB free.
export nnUNet_raw=$HOME/nnunet/raw nnUNet_preprocessed=$HOME/nnunet/pre nnUNet_results=$HOME/nnunet/results
mkdir -p $nnUNet_raw $nnUNet_preprocessed $nnUNet_results
```
Put the four `export` lines in `~/.bashrc` so new terminals keep them.

## J1. N0: nnU-Net on clean images (~3-5 h)

```bash
python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode train            # 295 cases, ~30 min, CPU
nnUNetv2_plan_and_preprocess -d 520 -c 2d --verify_dataset_integrity
cp $nnUNet_raw/Dataset520_BraTS20crop/splits_final.json $nnUNet_preprocessed/Dataset520_BraTS20crop/
nnUNetv2_train 520 2d 0 -tr nnUNetTrainer_100epochs
```
Fold 0 = our exact train/val split. Do not use 5-fold. Do not change epochs.

Check while it trains: `$nnUNet_results/Dataset520_BraTS20crop/nnUNetTrainer_100epochs__nnUNetPlans__2d/fold_0/progress.png`.

Expected:
- Pseudo-Dice (EMA) on val climbs past 0.75 by epoch 30, ends about 0.80-0.88.
- Final `validation/summary.json` mean Dice about 0.78-0.88 (it is on clean val images).
- If below 0.70: stop, see "Ask your Claude" prompt 2.

## J2. N1: nnU-Net on degraded images (~5-8 h)

```bash
python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode train --degraded_copies 3   # 885 cases, ~1-2 h, GPU helps
nnUNetv2_plan_and_preprocess -d 521 -c 2d --verify_dataset_integrity
cp $nnUNet_raw/Dataset521_BraTS20deg/splits_final.json $nnUNet_preprocessed/Dataset521_BraTS20deg/
nnUNetv2_train 521 2d 0 -tr nnUNetTrainer_100epochs
```
What it does: every train/val patient gets 3 copies. Each copy is degraded by one of the 13 paper-1 conditions (clean included), picked by a fixed seed. Same k-space model as M1.
Disk: about 15 GB raw + 40-60 GB preprocessed. Short on disk? Use `--degraded_copies 2` and write that in SUMMARY.md.
The script resumes: re-running skips copies already written.

Expected:
- Val pseudo-Dice lower than N0 (val images are degraded too): about 0.70-0.82.
- If N1 val Dice is above N0's: fine. If below 0.60: prompt 2.

## J3. Smoke test before the test set

Before J4, confirm the scoring path on one condition:
```bash
python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode test --condition clean
nnUNetv2_predict -i $nnUNet_raw/Dataset520_BraTS20crop/imagesTs_clean -o /tmp/p_clean -d 520 -c 2d -f 0 -tr nnUNetTrainer_100epochs
ls /tmp/p_clean/*.nii.gz | wc -l        # expect 74
```
Do NOT score it yet. Only check 74 files exist and one opens (e.g. ITK-SNAP) with labels 1, 2, 3 on the tumor.

## J4. Test set: both models, 25 conditions (~4-8 h)

Wait until Muhammad has frozen the journal decision log (DEC-J01/J02). Check:
`git fetch origin remaining-tasks && git show origin/remaining-tasks:journal/DECISIONS_JOURNAL.md | grep "Frozen on"` must show a date.
Then `git pull origin joshua` (in case the grid list changed) and run once:

```bash
CONDS="clean kspace_snr8_r1.0_t1 kspace_snr8_r1.0_t5 kspace_snr8_r0.5_t1 kspace_snr8_r0.5_t5 \
kspace_snr5_r1.0_t1 kspace_snr5_r1.0_t5 kspace_snr5_r0.5_t1 kspace_snr5_r0.5_t5 \
kspace_snr3_r1.0_t1 kspace_snr3_r1.0_t5 kspace_snr3_r0.5_t1 kspace_snr3_r0.5_t5 \
stress_snr2_r0.5_t5 stress_snr3_r0.35_t5 stress_snr3_r0.5_t7 stress_bias40_snr3_r0.5_t5 stress_all \
grid_snr1.5_r1.0_t1 grid_snr2_r1.0_t1 grid_snr2.5_r1.0_t1 grid_bias20 grid_bias40 grid_bias60 \
grid_combined_snr2_r0.5_t5_bias40"
R=$nnUNet_raw/Dataset520_BraTS20crop
OUT=team/results/joshua; mkdir -p $OUT
for c in $CONDS; do
  python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode test --condition $c
  for N in N0:520 N1:521; do
    name=${N%%:*}; d=${N##*:}
    nnUNetv2_predict -i $R/imagesTs_$c -o /tmp/preds_${name}_$c -d $d -c 2d -f 0 -tr nnUNetTrainer_100epochs
    python -m paper2_scripts.nnunet_eval --pred_dir /tmp/preds_${name}_$c --labels_dir $R/labelsTs \
           --condition $c --model nnUNet2d_$name --out_csv $OUT/nnunet_metrics.csv
    rm -rf /tmp/preds_${name}_$c
  done
  rm -rf $R/imagesTs_$c
done
```
That is 25 condition ids: 13 trained + 5 conference stress + 7 DEC-J02 grid. Test images are the same noisy images M0-M6 saw (same seed per patient and condition).
If it crashes halfway: remove the half-done condition's rows from the CSV, restart the loop from that condition.

Expected (mean of `dice_mean` per model and condition):

| Condition | N0 | N1 | Paper M0 / M1 for reference |
|---|---|---|---|
| clean | 0.78-0.86 | 0.77-0.86 | 0.786 / 0.830 |
| SNR 5, r 1.0, 1 mm | 0.60-0.80 | 0.76-0.85 | 0.674 / 0.822 |
| worst (SNR 3, r 0.5, 5 mm) | 0.45-0.70 | 0.72-0.82 | 0.549 / 0.768 |
| stress_all | 0.25-0.55 | 0.55-0.72 | 0.376 / 0.629 |

Any result is publishable. If N1 ≈ N0 under noise, that is a finding too. Do not re-train to make numbers nicer.
Hard red flags (bug, not science): clean N0 below 0.70; any condition with all Dice = 1.0 or 0.0; fewer than 74 rows per model per condition.

## J5. Quick table for SUMMARY.md

```bash
python - <<'EOF'
import pandas as pd
d = pd.read_csv("team/results/joshua/nnunet_metrics.csv")
print(d.groupby(["model","condition_id"]).size().unstack(0))          # every cell must be 74
t = d.groupby(["condition_id","model"]).dice_mean.mean().unstack().round(3)
print(t); t.to_csv("team/results/joshua/nnunet_dice_table.csv")
EOF
```

## What to deliver (commit to `joshua`)

`team/results/joshua/`
- `nnunet_metrics.csv`: 2 models x 25 conditions x 74 patients = 3700 rows.
- `nnunet_dice_table.csv`: from J5.
- `progress_N0.png`, `progress_N1.png`: copied from each `fold_0/`.
- `summary_N0.json`, `summary_N1.json`: each `fold_0/validation/summary.json`.
- `SUMMARY.md`: GPU name, hours per step, `--degraded_copies` used, nnunetv2 version (`pip show nnunetv2`), J5 table, any red flag seen.
- Optional (Google Drive link in SUMMARY.md, not git): `fold_0/checkpoint_final.pth` for both models.

```bash
git add team/results/joshua && git commit -m "nnU-Net N0/N1 test results" && git push origin joshua
```
Then message Muhammad (he fills table C4).

## Ask your Claude (copy-paste)

Paste this first in any new Claude chat, then the specific prompt:

> Context: I am running nnU-Net v2 (2D, fold 0, nnUNetTrainer_100epochs) on BraTS 2020 for a journal paper. Repo: muhammadmapkar/Argus, branch `joshua`. Read `team/TASKS_JOSHUA.md` and `paper2_scripts/nnunet_prepare.py` and `paper2_scripts/nnunet_eval.py`. Images are cropped to 192x192x155, 4 channels (T1, T1ce, T2, FLAIR), labels 0/1/2/4 remapped to region-based training (whole tumor, tumor core, enhancing). Dataset520 = clean training, Dataset521 = degraded copies. Our split is fixed in `splits_final.json` (258 train, 37 val). Do not change the split, epochs or the test set. Do not suggest tuning on the test set.

1. **Install / env errors** (`nnUNet_raw is not defined`, CUDA not found, `nnUNetTrainer_100epochs` not found):
   > Here is the full error and the output of `pip show nnunetv2 torch` and `echo $nnUNet_raw $nnUNet_preprocessed $nnUNet_results`: [paste]. Fix the environment only. Do not change repo code unless the bug is in it.

2. **Val Dice too low (N0 below 0.70, or N1 below 0.60)**:
   > nnU-Net fold-0 validation Dice is [X], expected 0.78-0.88 for clean. Here is progress.png description, the last 30 lines of training_log, `dataset.json`, and `nnUNetv2_plan_and_preprocess` output: [paste]. Check: labels in labelsTr are only {0,1,2,3}? Images not all zero? Intensity range sane? splits_final.json copied to nnUNet_preprocessed before training? regions_class_order right? Give me a check script, do not retrain yet.

3. **`verify_dataset_integrity` fails**:
   > nnUNetv2_plan_and_preprocess -d [520/521] fails: [paste]. Write a Python check that opens 3 images and labels from imagesTr/labelsTr and prints shape, dtype, spacing, unique labels. Find the mismatch.

4. **Out of disk / RAM**:
   > Preprocessing for Dataset521 runs out of [disk/RAM]. Free: [df -h output]. Options I am allowed: fewer copies (`--degraded_copies 2`), `-np 2` for fewer workers, moving nnUNet_preprocessed to another disk. Tell me the exact commands.

5. **Test Dice red flag** (all 1.0, all 0.0, or clean N0 < 0.70):
   > nnunet_eval gives [paste table]. Write a script that loads one prediction and its label from labelsTs, prints unique values, voxel counts per label, shapes and affines. Check the prediction file names match `labelsTs` names and that label 2/1/3 mapping matches `regions()` in nnunet_eval.py.

6. **Numbers look odd but no bug found**:
   > Here is my J5 table [paste] and the expected ranges from TASKS_JOSHUA.md. Explain in 5 lines what could cause the difference, which are bugs and which are real results. Do not suggest changing the test protocol.
