# Journal decision log (FROZEN)

Status: **frozen 8 Dec 2026**, approved by Muhammad. Drafted 5 Dec 2026. Muhammad freezes it by editing "Frozen on" and committing. No journal run before that.

| ID | Date | Decision |
|----|------|----------|
| DEC-J01 | 2026-12-05 | Research questions RQ1–RQ5, below. |
| DEC-J02 | 2026-12-05 | Unseen-condition grid, below. |
| DEC-J03 | 2026-12-05 | Calibration on the 37 validation patients only. Test set (74) used once for final numbers. |

Frozen on: 2026-12-08 (before any journal test-set run)

## DEC-J01 Research questions
- **RQ1 Coverage.** Split-conformal 90% volume ranges, calibrated on 37 validation patients, cover ≥ 88% of test patients for each model and trained condition.
- **RQ2 Quality conditioning.** Ranges scaled by estimated scan quality keep ≥ 88% coverage on unseen conditions where pooled ranges fall below 85%.
- **RQ3 Flag.** A quality-based flag detects patients with WT volume error > 20% at sensitivity ≥ 0.8 while flagging < 20% of clean scans.
- **RQ4 Baseline.** Degradation-aware training improves nnU-Net (N1 − N0) at the worst condition by more than its training-noise threshold.
- **RQ5 Architecture.** With 5 seeds, M4 − M1 under combined stress exceeds the 0.014 Dice noise threshold. (3-seed estimate: +0.011.)

Tests: paired Wilcoxon, Holm, α = 0.05; bootstrap 95% CI (10,000); coverage with Clopper–Pearson 95% CI.

## DEC-J02 Unseen-condition grid
- Noise: SNR ∈ {1.5, 2.0, 2.5}, r = 1.0, 1 mm.
- Bias field: amplitude ∈ {20, 40, 60}%, otherwise clean.
- Combined: SNR 2.0 + r 0.5 + 5 mm + bias 40%.
- Same noise seed rule as the conference stress test.

## DEC-J04 WT volume definition
WT volume = voxel count of the WT output channel (same mask as WT Dice). MATLAB label-map WT (union of channels) reported only for cross-check.
