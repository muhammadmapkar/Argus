# ARGUS journal: team work split

Paper: "Trustworthy Brain Tumor Volumetry Under Simulated Low-Field MRI" (draft v0.1, `journal/draft/main_journal.tex`).
Every blue PLANNED box in the draft needs a result. This folder says who makes which result.
Master task list: `journal/TASKS.md` on branch `remaining-tasks`. Task ids below (A*, B*, C*) match it.

## Who does what

| Person | GPU | Branch | Tasks | File |
|---|---|---|---|---|
| Joshua | yes | `joshua` | B4 nnU-Net N0 (clean), B5 nnU-Net N1 (degraded), both on all test conditions | `team/TASKS_JOSHUA.md` |
| Safwaan | yes | `safwaan` | B0 validation inference (top priority), B7 test inference on DEC-J02 grid, B6 seeds 3-4 for M1/M4 | `team/TASKS_SAFWAAN.md` |
| Mayank | no | `mayank` | B9 low-field data search, B2 quality score, B1 val-calibrated ranges, B3 do-not-trust flag, B8 shape descriptors | `team/TASKS_MAYANK.md` |
| Muhammad | no | `remaining-tasks` | A1-A11 decision log + writing, C1-C7 filling results, integration | `journal/TASKS.md` |

GPU priority: **B0 → B4/B5 → B7 → B6.**

## Hand-offs (who waits for whom)

```
Muhammad freezes DEC-J01/J02 (journal/DECISIONS_JOURNAL.md)  ──►  any NEW test-set run (Joshua J4, Safwaan S2, S3)
Safwaan S1 = B0 (val_full.csv, stress_val.csv)                ──►  Mayank B1, B2 ranges, B3
Safwaan S2/S3 = B7, B6 CSVs                                   ──►  Muhammad C1, C2, C5
Joshua J4 = B4/B5 nnunet_metrics.csv                          ──►  Muhammad C4
Mayank B1-B3, B8 tables + figures                             ──►  Muhammad C1-C3
Muhammad: commit Dec-4 Kaggle stress_test.csv to results/stress_test.csv
```

## Timeline (from journal/TASKS.md)

| When | What |
|---|---|
| 5-7 Dec | Muhammad: A1-A10, v0.2 to Ayesha |
| 8-20 Dec | AICCONF submission. Safwaan B0 first. Mayank B9, B2 quality score. Joshua nnU-Net setup + N0 |
| 21 Dec-10 Jan | Mayank B1-B3 on val CSV. Joshua B4/B5 training + test |
| Jan wk 2-4 | Safwaan B7, B6. Mayank B8 |
| 1-14 Feb | Muhammad C1-C6 |
| 16-28 Feb | Internal review, submit |

## Rules for everyone

1. Work only on your own branch. Never push to `master`, `nazir-step-d` or `remaining-tasks`.
2. Pull first: `git pull origin <your-branch>`.
3. Results go in `team/results/<yourname>/`. CSVs and PNGs only. No NIfTI, no zips over 50 MB (use Google Drive, put the link in SUMMARY.md).
4. Every result folder has a `SUMMARY.md`: what you ran, exact command, time taken, the main table, the sanity checks passed.
5. Test set (74 patients) is touched only by runs listed in your TASKS file, after DEC-J01/J02 are frozen. Each test run once. Debug on `--split val` or `--max_patients 2`.
6. Calibration and cutoffs use the 37 validation patients only. Never tune on test.
7. If a number is far outside the "expected" range in your TASKS file, stop. Use the "Ask your Claude" prompts.
8. Never edit numbers already in the paper. New analyses are labelled post hoc.

## Shared facts (from paper 1, 74 test patients, seeds 0-2)

- Mean 3D Dice (WT, TC, ET averaged). M0 clean 0.786, worst trained (SNR 3, r 0.5, 5 mm) 0.549.
- M1 clean 0.830, worst 0.768. M4 0.822 / 0.765. M5 0.819 / 0.763. M6 0.826 / 0.769.
- SNR 3, r 1.0, 1 mm: M0 0.635, M1 0.814.
- Conference stress: SNR 2 (r 0.5, 5 mm) M0 0.454, M1 0.720. Combined (`stress_all`) M0 0.376, M1 0.629, M4 0.640.
- Training-noise threshold for architecture claims: 0.014 Dice.
- Split: 258 train, 37 val, 74 test (`data/splits/split_v1.json`). BraTS 2020, Kaggle `awsaf49/brats20-dataset-training-validation`.
- Checkpoints for 5 models x 3 seeds: `results/train_v3/<model>/seed_<k>/best_model.pt` (in git).
- WT volume = voxel count of the WT output channel (DEC-J04).

## Condition ids

- 13 trained: `clean`, `kspace_snr{8,5,3}_r{1.0,0.5}_t{1,5}`.
- 7 conference stress (`--grid base`): `clean`, `kspace_snr3_r0.5_t5`, `stress_snr2_r0.5_t5`, `stress_snr3_r0.35_t5`, `stress_snr3_r0.5_t7`, `stress_bias40_snr3_r0.5_t5`, `stress_all`.
- 7 DEC-J02 grid (`--grid fine`): `grid_snr1.5_r1.0_t1`, `grid_snr2_r1.0_t1`, `grid_snr2.5_r1.0_t1`, `grid_bias20`, `grid_bias40`, `grid_bias60`, `grid_combined_snr2_r0.5_t5_bias40`.
- `--grid all` = base + grid (14).
- If the frozen DEC-J02 changes, Muhammad updates `STRESS_FINE` in `paper2_scripts/stress_test.py` on all three branches first.

## Code added for the journal (on every team branch)

- `evaluation/evaluate_v2.py --allow_partial`: test run with only some checkpoints (seeds 3-4).
- `paper2_scripts/stress_test.py --grid base|fine|all`: DEC-J02 grid.
- `paper2_scripts/nnunet_prepare.py --degraded_copies K`: N1 training set (Dataset521). Test mode accepts every condition id.
- `journal/draft/`: copy of draft v0.1 (tex, bib, figures, tables) for reference.
