# ARGUS journal paper: remaining tasks

Draft: v0.2 (5 Dec 2026). Built on v0.1 (4 Dec).
Ayesha wants the co-author draft before **Mon 7 Dec 2026, morning**.
Conference (AICCONF 2027) deadline: **20 Dec 2026**. Journal target: **end Feb 2027**.

## Team and compute

| Person | GPU | Role |
|--------|-----|------|
| Muhammad Mapkar | no | Lead writer. Decision log. Final integration. |
| Joshua Koshy | **yes** | nnU-Net baseline (N0, N1). |
| Safwaan Syed | **yes** | Extra seeds, validation + unseen-grid inference. |
| Mayank Tadepalli | no | Conformal + flag analysis (CPU), dataset search, morphometrics. |
| Ayesha Qureshi, Abeer Elkhouly | – | Internal review (16–28 Feb). |

Status key: ✅ done · 🟡 in progress · ⬜ not started · ⛔ blocked.

## A. Writing, no GPU (before Mon 7 Dec)

| # | Task | Owner | Status | Note |
|---|------|-------|--------|------|
| A1 | Freeze RQ1–RQ5 in decision log **before any run** | Muhammad | ✅ | Draft in `journal/DECISIONS_JOURNAL.md` (DEC-J01). Muhammad approves, then freeze. |
| A2 | Fix unseen-condition grid (SNR 1.5–2.5; bias 20–60%; combined) | Muhammad | ✅ | Draft in DEC-J02. Freeze with A1. |
| A3 | Reconcile M0 worst median WT error: 21.9% (Python) vs 25.8% (MATLAB) | Muhammad | ✅ | **Confirmed 8 Dec** on all 74 M0 seed-0 label maps: 21.9% (channel) vs 25.8% (union). **Cause found.** Python WT = WT channel. MATLAB WT = union of WT, TC, ET channels in saved label map. Augmented models match exactly (nested channels). Only M0 under noise differs. Text added to draft. Left: confirm on one M0 seed-0 label map. |
| A4 | Add 3–5 low-field papers; position vs Alijani et al. | – | ✅ | Added Islam 2023, Ayde 2025, Oh 2024, Hsu 2025, Muthusivarajan 2024. Alijani positioned. |
| A5 | Add conformal-in-medical-imaging refs | – | ✅ | Added Lambert 2024 (MICCAI), Mossina 2025 (MICCAI), Gaillochet 2026, Alijani 2026. Guennoun 2026 **not added**: it is meningioma, not glioma. |
| A6 | Cite AICCONF companion paper | – | ✅ | `mapkar2027aicconf` (submitted). Update to accepted citation 15 Feb 2027. |
| A7 | Label conformal numbers "exploratory, 37/37 test split" | – | ✅ | Already in abstract, footnote and Results. |
| A8 | CRediT roles per author | each author | ⬜ | Each person sends their roles to Muhammad. |
| A9 | Acknowledgment | Muhammad | 🟡 | Kaggle + own GPUs added. Funding source still needed (Abeer). |
| A10 | Send v0.2 as "co-author review copy", not final | Muhammad | ⬜ | |
| A11 | Make sure AICCONF Table (25.8%, bias −0.2) says MATLAB label-map WT | Muhammad | ⬜ | Keeps conf and journal consistent. Conf thread owns `main.tex`. |

## B. Experiments (after Mon 7 Dec)

| # | Task | Owner | GPU | Status | Output to deliver |
|---|------|-------|-----|--------|-------------------|
| B0 | Inference of all 15 checkpoints (5 models × 3 seeds) on 37 **validation** patients, 13 trained conditions + DEC-J02 grid | Safwaan | yes | ✅ 8 Dec (Claude, Kaggle T4): val_full.csv 1.6 h, stress_val.csv 5.1 h | `val_full.csv`, same columns as `raw_metrics_v2.csv`. Unblocks B1–B3. |
| B7 | Same inference on 74 **test** patients for DEC-J02 grid | Safwaan | yes | ✅ 8 Dec (Claude, Kaggle T4, 4.4 h, run once) | `stress_grid.csv`. |
| B6 | Train seeds 3 and 4 for M1 and M4 (4 runs × 20 epochs); rerun stress test | Safwaan | yes | ✅ 9 Dec (Claude, Kaggle 4.4 h; checkpoints in Kaggle output argus-b6-seeds34) | 4 checkpoints; stress CSV rows for seeds 3–4. |
| B4 | nnU-Net 2D N0 (clean training) | Joshua | yes | ✅ 9 Dec (Claude, Kaggle T4 6.3 h, 7 test conditions) | Checkpoint + test CSV, all 13 conditions + grid. |
| B5 | nnU-Net 2D N1 (degraded training, same pipeline) | Joshua | yes | ✅ 9 Dec (Claude, Kaggle T4 7.1 h, 2 copies, 7 test conditions) | Same as B4. |
| B1 | Validation-calibrated conformal ranges, WT/TC/ET | Mayank | no | ✅ 8 Dec (Claude), `paper2_scripts/journal_rq.py`, in draft | Coverage + width table, coverage-vs-condition figure. |
| B2 | Label-free quality score (SNR, blur) + quality-conditioned ranges | Mayank | no | ✅ 8 Dec (Claude): `quality_estimate.py`, Kaggle CPU 3.4 h; RQ2 not met | Quality score can start now on clean/degraded inputs. Ranges need B0. |
| B3 | Do-not-trust flag: sens/spec/ROC for >20% WT error | Mayank | no | ✅ 8 Dec (Claude): RQ3 not met (AUC 0.52-0.62) | ROC figure, cutoff fixed on validation. |
| B8 | Shape descriptors, all seeds + conditions | Mayank | no | ⬜ | Uses saved masks or `morphometrics.py`. |
| B9 | Search public low-field (<1 T) labelled tumor data | Mayank | no | ✅ 8 Dec (Claude): none labelled; healthy 64 mT sets only. In draft. | Short list with links, licence, n, labels. "None found" is a valid result. |

GPU order of priority: B0 → B4/B5 → B7 → B6.
Kaggle quota: 30 h/week per account. Log hours used.

## C. Fill results into draft (Muhammad, after B)

| # | Task | Depends on |
|---|------|-----------|
| C1 | Table: validation-calibrated coverage | B0, B1 |
| C2 | Figure: width vs quality; table conditioned vs pooled | B2, B7 |
| C3 | Figure: flag ROC | B3 |
| C4 | N0 / N1 / M1 table; fill `TBD` columns | B4, B5, B7 |
| C5 ✅ (+0.013, CI 0.007–0.019, below 0.014: not met) | Five-seed M1 vs M4 under combined stress | B6 |
| C6 | Rewrite Discussion + Conclusion with RQ outcomes | C1–C5 |
| C7 | Remove blue PLANNED boxes and draft banner | C1–C6 |

## Timeline

| When | What |
|------|------|
| 5–7 Dec | A1–A10. Send v0.2 to Ayesha. |
| 8–20 Dec | Submit AICCONF. B0 first (Safwaan). B9, B2 quality score (Mayank). nnU-Net setup (Joshua). |
| 21 Dec–10 Jan | B1–B3 on validation CSV. B4/B5 training. |
| Jan wk 2–4 | B6, B7. B8. |
| 1–14 Feb | C1–C6. |
| 15 Feb | AICCONF decision. Update citation. |
| 16–28 Feb | Internal review. Submit. |

## Rules
- Freeze DEC-J01/J02 before any run. Later analyses are labelled post hoc.
- Never tune on test patients. Cutoffs and calibration use validation only.
- Same splits, seeds and degradation code as the conference paper.
- nnU-Net scripts (`nnunet_prepare.py`, `nnunet_eval.py`) live in the project's `paper2_scripts/`. Push them to this repo with B4.
- This fork is behind upstream. Sync before new runs.
