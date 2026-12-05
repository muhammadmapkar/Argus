# ARGUS journal paper: remaining tasks

Source: journal draft v0.1 (4 Dec 2026), "Trustworthy Brain Tumor Volumetry Under Simulated Low-Field MRI".
Built 5 Dec 2026 from every `[PLANNED]`, `[TEAM]` and `TBD` mark in the draft.
Ayesha wants the final draft before **Mon 7 Dec 2026, morning**.

Owner `?` = not assigned yet. GPU work goes to the GPU assignment list.

## Priority key
- **P0**: blocks a submittable draft. Do before Mon 7 Dec.
- **P1**: needed for submission. Experiments, GPU time.
- **P2**: polish, admin.

## A. Before Mon 7 Dec (writing, no GPU)

| # | Task | Draft location | Owner | Pri | Due |
|---|------|----------------|-------|-----|-----|
| A1 | Write RQ1–RQ5 into dated `docs/DECISIONS.md` **before** any new run | Methods, RQs | ? | P0 | Sat 5 Dec |
| A2 | Fix unseen-condition grid (SNR 1.5–2.5, bias 20–60%, combined) in decision log | Methods | ? | P0 | Sat 5 Dec |
| A3 | Reconcile M0 worst-condition median % error: Python 21.9% vs MATLAB 25.8% | Volumetry agreement | ? | P0 | Sun 6 Dec |
| A4 | Add 3–5 low-field segmentation papers (2024–2026); one-line position vs Alijani et al. (arXiv 2610.09392) | Related Work | ? | P0 | Sun 6 Dec |
| A5 | Add conformal-in-medical-imaging refs (arXiv 2407.19938; Guennoun et al. 2026) | Related Work | ? | P0 | Sun 6 Dec |
| A6 | Cite AICCONF 2027 companion paper (placeholder until acceptance, 15 Feb 2027) | Intro, footnote | ? | P0 | Sun 6 Dec |
| A7 | Label all conformal numbers "exploratory, test-set calibrated (37/37)" in abstract + results | Abstract, Results | ? | P0 | Sun 6 Dec |
| A8 | CRediT roles per author | Ethics | each author | P2 | Sun 6 Dec |
| A9 | Funding + compute (Kaggle) acknowledgement | Acknowledgment | ? | P2 | Sun 6 Dec |
| A10 | Decide: send v0.2 as "co-author review copy", not "final" | Cover note | Muhammad | P0 | Sun 6 Dec |

## B. Experiments (GPU, after Mon 7 Dec)

| # | Task | WP / RQ | Compute | Owner | Pri |
|---|------|---------|---------|-------|-----|
| B1 | Validation calibration: recalibrate on 37 val patients, evaluate on 74 test; WT, TC, ET; trained + unseen conditions | WP1 / RQ1 | CPU, needs predictions | ? | P1 |
| B2 | Quality-conditioned ranges: label-free SNR + blur estimate per input | WP2 / RQ2 | CPU | ? | P1 |
| B3 | Do-not-trust flag: quality out of range or width over val cutoff; sens, spec, ROC | WP2 / RQ3 | CPU | ? | P1 |
| B4 | nnU-Net 2D baseline N0 (clean), ~100 epochs | WP4 / RQ4 | Kaggle T4 | ? | P1 |
| B5 | nnU-Net 2D baseline N1 (13-condition degraded), ~100 epochs | WP4 / RQ4 | Kaggle T4 | ? | P1 |
| B6 | Seeds 3 and 4 for M1 and M4, then rerun stress tests | WP5 / RQ5 | GPU, 4 runs × 20 epochs | ? | P1 |
| B7 | Run all models (incl. N0, N1) on unseen grid from A2 | RQ2, RQ4 | GPU inference | ? | P1 |
| B8 | Shape descriptors (surface area, sphericity, elongation), all seeds + conditions | WP7 | CPU | ? | P2 |
| B9 | Search public low-field (<1 T) labelled tumor set or paired scans (10–20 pts enough) | WP6 | none | ? | P1 |

## C. Fill results into draft (after B)

| # | Task | Depends on |
|---|------|-----------|
| C1 | Table: validation-calibrated coverage, WT/TC/ET, per model, all conditions | B1, B7 |
| C2 | Figure: range width vs estimated quality; table: quality-conditioned vs pooled coverage | B2, B7 |
| C3 | Figure: flag ROC for large WT errors; table: sens/spec at val cutoff | B3 |
| C4 | Table: N0 vs N1 vs M1 Dice (clean, SNR 5, worst, combined), N1−N0 CI, ICC, false tumor; fill `TBD` cols in main table | B4, B5, B7 |
| C5 | Five-seed M1 vs M4 under combined stress | B6 |
| C6 | Rewrite Discussion + Conclusion with RQ1–RQ5 outcomes | C1–C5 |
| C7 | Remove all blue PLANNED boxes and draft banner | C1–C6 |

## Notes
- nnU-Net scripts (`nnunet_prepare.py`, `nnunet_eval.py`) named in draft are **not in this repo**. Push them.
- This fork is behind upstream since Phase 0–5 commit. Sync before new runs.
- Hypothesis results stay as pre-registered. New analyses marked post hoc.
