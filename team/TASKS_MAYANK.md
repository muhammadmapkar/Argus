# Mayank: quality score, calibrated ranges, do-not-trust flag, data search (no GPU)

Task ids (journal/TASKS.md on branch `remaining-tasks`):
- **B9** low-field dataset search. Start now.
- **B2** label-free image-quality score. Start now. Quality-conditioned ranges need B0.
- **B1** validation-calibrated conformal ranges, WT/TC/ET. Blocked on Safwaan's B0 (`val_full.csv`).
- **B3** do-not-trust flag, sensitivity/specificity/ROC. Blocked on B0.
- **B8** shape descriptors.

Muhammad owns the decision log and writing. You deliver tables, figures and 4-6 sentence result paragraphs; he puts them in the paper.
All your work runs on a laptop CPU. Read `team/README.md` first.

What the paper promises (DEC-J01, `journal/DECISIONS_JOURNAL.md` on `remaining-tasks`):
- RQ1: 90% ranges calibrated on 37 val patients cover ≥ 88% of test patients, each model, each trained condition.
- RQ2: quality-scaled ranges keep ≥ 88% coverage on unseen conditions where pooled ranges fall below 85%.
- RQ3: a quality-based flag catches patients with WT volume error > 20% at sensitivity ≥ 0.8 while flagging < 20% of clean scans. Cutoff fixed on validation.
- Coverage CIs: Clopper-Pearson 95%.

## 0. Setup (once, ~20 min)

```bash
git clone -b mayank https://github.com/muhammadmapkar/Argus.git argus && cd argus
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt scikit-learn
mkdir -p team/results/mayank
```
For B2 and B8 you also need BraTS on disk (~4 GB, CPU is fine):
```bash
pip install kaggle      # token: kaggle.com > Settings > API > Create token > ~/.kaggle/kaggle.json
kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p data/raw --unzip
export RAW=$(find data/raw -type d -name MICCAI_BraTS2020_TrainingData | head -1)
```

## Input files

- `results/raw_metrics_v2.csv`: here already (test, 13 conditions, 15 checkpoints).
- `results/stress_test.csv`: Dec-4 conference stress run. Muhammad commits it. Ask if missing.
- From Safwaan: `git fetch origin safwaan && git checkout origin/safwaan -- team/results/safwaan`
  - `val_full.csv` (B0, val, 13 conditions), `stress_val.csv` (val, 14 unseen), later `stress_grid.csv` (test, DEC-J02 grid), `val_seeds34.csv`.

All CSVs share columns: `model, seed, patient_id, grade, condition_id, dice_wt/tc/et, dice_mean, vol_pred_{wt,tc,et}_cm3, vol_gt_{wt,tc,et}_cm3, false_tumor_cm3, n_components_wt, hd95_*`.

---
## B9. Public low-field labelled tumor data (start now, ~1 day)

Find any public MRI at < 1 T (or paired low/high-field) with brain tumor labels. Even 10-20 patients would let us test on real data.
Search: Google Scholar, Zenodo, OpenNeuro, TCIA, Kaggle, PhysioNet, Synapse. Terms: "low-field MRI glioma dataset", "0.064 T Hyperfine tumor", "portable MRI brain tumor segmentation", "paired 0.55T 3T brain", "BraTS-Africa" (low-resource, older scanners, partly 1.5 T), "M4Raw" (0.3 T, no tumors but real low-field noise).
Deliver `team/results/mayank/B9_lowfield_datasets.md`: table with name, link, field strength, n patients, tumor labels (yes/no, which), licence, access (open / request / DUA), usable for us (yes/no/why).
"None found" is a valid result. Also list near-misses (low-field without labels; tumors at 1.5 T from low-resource sites).

## B2. Label-free quality score (start now, ~2-4 h CPU after the script works)

New script `paper2_scripts/quality_estimate.py` (your Claude writes it, prompt Q). It must:
- For each patient (val 37 + test 74) and condition (13 trained + 14 unseen), rebuild the exact degraded image the models saw: `evaluation.evaluate_v2.load_patient` + the degradation in `paper2_scripts.stress_test.degraded_volume` (same seed per patient and condition), BEFORE normalisation. CPU.
- From the image only (no labels), compute:
  - `snr_est`: background noise. Voxels outside the brain mask follow a Rayleigh law: sigma = mean_bg / sqrt(pi/2). snr_est = mean brain intensity / sigma, median over 4 channels.
  - `blur_est`: share of in-plane spectral energy above half Nyquist, brain slices only.
  - `thick_est`: mean correlation between adjacent axial slices.
- Output `team/results/mayank/quality.csv`: `patient_id, split, condition_id, snr_est, blur_est, thick_est`.

Needs BraTS on disk (see Setup). Checks (put in SUMMARY.md):
- snr_est falls with true SNR (clean > 8 > 5 > 3 > 2.5 > 2 > 1.5) for nearly every patient. Spearman with true SNR > 0.8.
- blur_est lower at r 0.5 / 0.35 than r 1.0. thick_est higher at 5-7 mm than 1 mm.
- Bias-only conditions (`grid_bias*`): snr_est should stay near clean. If it drops a lot, say so (bias inflates background? check).

## B1. Validation-calibrated ranges (after B0)

```bash
O=team/results/mayank
for s in 0 1 2; do for r in wt tc et; do
  python paper2_scripts/conformal_volume.py --calib_csv team/results/safwaan/val_full.csv \
         --test_csv results/raw_metrics_v2.csv --region $r --seed $s --out $O/conf_val_main_${r}_s$s.csv
  python paper2_scripts/conformal_volume.py --calib_csv team/results/safwaan/val_full.csv \
         --test_csv results/stress_test.csv --region $r --seed $s --out $O/conf_val_stress_${r}_s$s.csv
done; done
```
(The second loop applies pooled val ranges to unseen conditions: the RQ2 baseline. Add `stress_grid.csv` when Safwaan has it.)
Then one table: coverage (with Clopper-Pearson 95% CI) and width, mean ± SD over 3 seeds, per model x condition x region, pooled vs per-condition. One figure: coverage vs condition, M0 vs M1, 90% line.

Expected (WT, exploratory v0.1): augmented models 87-91% coverage, width ~45-55 cm3; M0 ~80-85% at worst. ET is hard when true ET ≈ 0 (5 LGG patients have none; `s = max(v,1)` handles it; say so).
Red flag: M1 coverage at a trained condition below 80% with val calibration. Then check val and test CSVs use the same `condition_id` names and seed filter.

## B2b + B3. Quality-conditioned ranges and do-not-trust flag (after B0 + B2)

Prompt Q2. What it does:
- **Quality-conditioned ranges:** bin `snr_est` into 3 groups using validation terciles. One conformal q per bin (Mondrian conformal), calibrated on val (`val_full.csv` only: the 13 trained conditions; unseen conditions stay unseen). Apply to test, all conditions. Compare to pooled.
- **Flag:** flag a scan if snr_est is below the lowest val value, OR range width is above the val 90th percentile. Cutoffs from val only. Large error = |pred - true| WT > 20% of true. Report sensitivity, specificity, AUC (score = width; score = 1/snr_est), share of clean scans flagged. Per model, trained vs unseen.

Expected: on trained conditions conditioned ≈ pooled (M1 pooled already ~89%). On unseen ones (SNR 1.5, combined), pooled coverage drops for M0 and maybe M1; conditioned ranges widen and recover. If not, that is a finding: report it honestly against the RQ2/RQ3 thresholds.

Deliver: `quality_ranges.csv`, `flag_roc.csv`, `flag_roc.png` (300 dpi, readable at IEEE column width), `coverage_vs_condition.png`.

## B8. Shape descriptors (Jan, after B7)

Surface area, sphericity, elongation (principal-axis ratio) of predicted vs true WT, per patient.
Masks available: seed-0 NIfTI masks for `clean`, `kspace_snr3_r0.5_t5`, `stress_all` from the Dec-4 Kaggle run (`predictions_seed0.zip`, Muhammad has it; ask him for a Drive link). True masks from BraTS (`*_seg.nii`, cropped the same way: use `python.data.preprocess.preprocess_patient`).
Script `paper2_scripts/shape_descriptors.py` (prompt Q3), skimage marching cubes, voxel spacing from the NIfTI header.
Report: per model x condition, median |error| of each descriptor, and Bland-Altman for sphericity M0 vs M1. Seed 0 only, say so.
If more masks are needed (all seeds), tell Muhammad: Safwaan would re-run without `--no_nifti`.

## Support for Muhammad (only if asked)

Five-seed M1 vs M4 (C5) once Safwaan's seeds land:
```bash
python - <<'EOF'
import pandas as pd
a = pd.concat([pd.read_csv("results/stress_test.csv"), pd.read_csv("team/results/safwaan/stress_seeds34.csv")])
a = a[a.model.isin(["M1","M4"]) & a.condition_id.isin(pd.read_csv("results/stress_test.csv").condition_id.unique())]
a.to_csv("team/results/mayank/stress_5seed_M1M4.csv", index=False)
print(a.groupby(["model","seed"]).patient_id.nunique().unstack())    # each 74
EOF
python paper2_scripts/stats_plus.py --csv team/results/mayank/stress_5seed_M1M4.csv --pairs M4:M1 --out team/results/mayank/stats_5seed_stress.csv
```

## What to deliver (commit to `mayank`)

`team/results/mayank/`: `B9_lowfield_datasets.md`, `quality.csv`, `conf_val_*.csv` + combined table, `coverage_vs_condition.png`, `quality_ranges.csv`, `flag_roc.csv`, `flag_roc.png`, `shape_descriptors.csv`, `SUMMARY.md` (one short paragraph + key table per task, plus a 4-6 sentence result paragraph per RQ for Muhammad).
New scripts in `paper2_scripts/`, each with a docstring and usage line like the others.
```bash
git add team/results/mayank paper2_scripts && git commit -m "B2: quality score" && git push origin mayank
```
After each task, message Muhammad.

## Ask your Claude (copy-paste)

Paste this first:

> Context: journal paper on brain tumor segmentation under simulated low-field MRI (BraTS 2020). Repo muhammadmapkar/Argus, branch `mayank`. Read `team/README.md`, `team/TASKS_MAYANK.md`, `journal/draft/main_journal.tex`, and the scripts in `paper2_scripts/` (especially `stress_test.py`, `conformal_volume.py`). I have no GPU; everything must run on CPU. Rules: the patient is the unit (average seeds per patient before paired tests); never tune anything on the test set; calibrate on validation (37 patients); label new analyses post hoc; do not change numbers already in the paper.

- **Q (write quality_estimate.py):**
  > Write `paper2_scripts/quality_estimate.py` exactly as specified in TASKS_MAYANK.md B2. Reuse `evaluation.evaluate_v2.load_patient`, `paper2_scripts.stress_test.degraded_volume` logic BEFORE normalisation (use `pilot.pilot.degrade_volume` + `stress_test.bias_field` with `seed_for(pid, cond_id)`), `ALL_CONDS` and `STRESS`/`STRESS_FINE`. Brain mask = `P["brain"]`. Add `--max_patients` for a quick test, resume by skipping rows already in the output CSV, and print progress. Then give me a 2-patient test command and the checks to run.

- **Q2 (conditioned ranges + flag):**
  > Using quality.csv, val CSVs and test CSVs, write `paper2_scripts/quality_conformal.py`: Mondrian split-conformal on snr_est terciles from validation, score |v - t| / max(v,1) as in conformal_volume.py, alpha 0.1, per model and seed. Output coverage and width per condition vs pooled. Then the flag from TASKS_MAYANK.md B3 (cutoffs from validation only) with sensitivity, specificity, AUC (sklearn), per model, trained vs unseen. Save CSVs and one ROC figure (matplotlib, 300 dpi, readable in a 2-column IEEE paper).

- **Q3 (shape descriptors):**
  > Write `paper2_scripts/shape_descriptors.py`: for each predicted WT mask (NIfTI, labels as in evaluate_v2 output) and the matching true WT mask (BraTS seg cropped with `python.data.preprocess.preprocess_patient`), compute volume, surface area (skimage marching_cubes with voxel spacing), sphericity = pi^(1/3) (6V)^(2/3) / A, elongation = sqrt(lambda2/lambda1) of voxel-coordinate covariance. Empty mask -> NaN. Output one CSV row per model/condition/patient. First confirm shapes and orientation match on 1 patient.

- **Numbers do not match expected:**
  > My result: [paste table]. Expected in TASKS_MAYANK.md: [paste]. Check for: wrong seed filter, condition_id names differing between CSVs, seeds counted as patients, duplicated rows from concatenation, vol columns in mm3 vs cm3. Give me a check script before any conclusion.

- **Reference check:**
  > For each of these references [paste], confirm title, authors, venue, year and DOI exist. Mark any you cannot verify. Do not invent references.

- **Writing a results paragraph:**
  > Write 4-6 sentences for the [RQ] result using only these numbers: [paste]. Short sentences. State the CI. Say "post hoc". No claims beyond the numbers.
