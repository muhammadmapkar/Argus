# ARGUS journal — literature review

Written 5 Dec 2026. Branch `lit-review`.

## Files
- `related_work.tex` — new Related Work section. Drop into `main_journal.tex`, replacing the old one.
- `references_litreview.bib` — 37 new entries. Append to `journal_draft/references.bib`.
- `README.md` — this file: themes, gap table, risks, checks left.

## How to merge
1. Append `references_litreview.bib` to `references.bib`. No key clashes.
2. Replace `\section{Related Work}` ... up to `\section{Methods}` with `related_work.tex`.
3. Add `\usepackage{booktabs}` to the preamble.
4. Replace `\cite{TEAM_aicconf2027}` with the conference paper key once accepted.
   Before then, cite it as "anonymous, under review" or remove.

## Six themes
1. **Low-field MRI quality.** Cheap, portable, low SNR. Work so far is anatomy and MS lesions. 64 mT MS lesion volume: r = 0.89 but LoA about −19 to +16 ml (Arnold 2022). No tumour volume ranges.
2. **Low-field simulation.** k-space noise scaling (Wu 2016), IQT decimation (Lin 2019). Used to train enhancement, not to stress-test tumour volume.
3. **Tumour robustness.** Artifact stress tests (Wang 2022; Kaliaperumal 2026, phantoms only). Fixes: data (TorchIO, SynthSeg, augmentation) or architecture (DABSeg, ROXSI). MRI-specific augmentation adds little over standard (Westfechtel 2025). Data vs architecture rarely compared fairly.
4. **Frequency networks.** HFF-Net, SF-UNet, FDA, FIESTA. Tested on clean data only.
5. **Conformal volume ranges.** Lambert 2024 (weighted CP, latent density ratio). Alijani 2026 (asymmetric class-wise bounds, BraTS 2020). COMPASS, ConVOLT, CONSeg. None stratifies by acquisition quality or tests coverage beyond calibration range.
6. **QC flags.** Dice prediction, shape priors, ensemble pairwise Dice (Zenk 2024). Not tied to volume range or to false ET.

## Gap table

| Study | Glioma | Acq. degradation | Data vs arch (matched) | Unseen degr. | Volume range + coverage | Coverage by quality level | QC flag |
|---|---|---|---|---|---|---|---|
| Wang 2022 | ✓ | ✓ | – | ✓ | – | – | – |
| Kaliaperumal 2026 | phantom | ✓ | – | ✓ | – | – | ✓ |
| DABSeg 2026 | ✓ | blur | – | – | – | – | – |
| Shao 2025 (HFF-Net) | ✓ | – | – | – | – | – | – |
| BraTS-Africa entries | ✓ | real | – | – | – | – | – |
| Guennoun 2026 | meningioma | partial | – | partial | Bayesian | – | – |
| CONSeg 2025 | ✓ | site shift | – | – | voxel sets | – | partial |
| Lambert 2024 | – | cov. shift | – | – | ✓ | partial | – |
| Alijani 2026 | ✓ | cov. shift | – | – | ✓ | partial | – |
| Zenk 2024 | – | partial | – | ✓ | – | – | ✓ |
| **ARGUS** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | pilot |

## Our novelty claim (hedged)
No prior glioma study combines all four:
1. matched test of degradation-aware training vs a band-split architecture;
2. unseen-degradation test;
3. conformal volume ranges with coverage and width per degradation level;
4. a do-not-trust flag tested on the same degradations.

## Risks reviewers will raise
- **Alijani 2026** is closest on conformal volume for BraTS 2020. We must say clearly how we differ: quality-level stratification, M0 vs M1 contrast, unseen degradations. Run their weighted CP as a baseline if time allows.
- **Lambert 2024** weighted CP is the obvious baseline for "coverage under shift". Code is public (github.com/benolmbrt/wcpmiccai).
- **Kaliaperumal 2026** does stress test + uncertainty flag, but on phantoms. Our patient data is the edge.
- **Westfechtel 2025** found MRI-specific augmentation adds little. Ours says training data is the main effect. Discuss both.
- Our flag pilot failed (component count). Table says "pilot". Do not overclaim.
- Our conformal results are exploratory (37/37 split of test set). Say so.

## Checks left (before submission)
- Confirm venues marked "from memory" in `verified`: Chen 2020 (MICCAI), Yang 2020 (CVPR), Robinson 2018 (MICCAI), Liu 2019 (ICCV), Lambert 2024 (MICCAI), QU-BraTS (MELBA volume/pages).
- Swap arXiv entries for published versions where they exist (CONSeg → AJNR; Gibbs → JRSS-B).
- Old v0.1 entries were verified in the earlier thread; untouched here.

## Verification method
Each new entry was found in a paper index (arXiv / PubMed / PMC) on 5 Dec 2026. Abstracts were read. DOIs came from index records. Crossref was not reachable from the build machine, so page ranges are missing for some journal entries.
