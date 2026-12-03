"""
STEP 6. Failure-case figures.

Picks the cases where the models fail (lowest M1 Dice at the worst condition, plus false-ET cases),
then draws one row per case: FLAIR slice | ground truth | M0 | M1 (| M4), coloured by label.
Needs: the raw BraTS folder (for FLAIR), the seed-0 predictions folder, and the metrics CSV.
Where to run: Kaggle or Colab, CPU is enough.
Usage:
  python paper2_scripts/failure_figures.py --raw_dir <MICCAI_BraTS2020_TrainingData> \
         --pred_dir <OUT>/predictions --csv <OUT>/stress_test.csv --cond stress_all --out figures/failures_stress_all.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

CMAP = ListedColormap([(0, 0, 0, 0), (1, 0.2, 0.2, 0.6), (0.2, 1, 0.2, 0.5), (1, 1, 0, 0.7)])  # NCR, edema, ET


def load(p):
    return np.asanyarray(nib.load(str(p)).dataobj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--cond", default="kspace_snr3_r0.5_t5")
    ap.add_argument("--models", default="M0,M1,M4")
    ap.add_argument("--n_worst", type=int, default=3)
    ap.add_argument("--out", default="figures/failure_cases.png")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    g = df[(df.model == "M1") & (df.seed == 0) & (df.condition_id == a.cond)]
    worst = g.nsmallest(a.n_worst, "dice_mean").patient_id.tolist()
    fet = g[(g.vol_gt_et_cm3 == 0) & (g.vol_pred_et_cm3 > 0)].nlargest(1, "vol_pred_et_cm3").patient_id.tolist()
    cases = list(dict.fromkeys(worst + fet))
    models = a.models.split(",")
    pdir = Path(a.pred_dir)
    fig, axes = plt.subplots(len(cases), 2 + len(models), figsize=(3 * (2 + len(models)), 3 * len(cases)))
    axes = np.atleast_2d(axes)
    for i, pid in enumerate(cases):
        flair = load(next((Path(a.raw_dir) / pid).glob("*flair.nii*")))
        gt = load(pdir / "ground_truth" / f"GT_{pid}.nii.gz")
        z = int(np.argmax((gt > 0).sum((0, 1)))) if gt.any() else flair.shape[2] // 2
        panels = [("FLAIR", None), ("truth", gt)] + [(m, load(pdir / f"{m}_{pid}_{a.cond}.nii.gz")) for m in models]
        for j, (name, lab) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.rot90(flair[:, :, z]), cmap="gray")
            if lab is not None:
                ax.imshow(np.rot90(lab[:, :, z]), cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
            r = g[g.patient_id == pid].iloc[0]
            title = name if j else f"{pid[-3:]}  {name}"
            if name in models:
                d = df[(df.model == name) & (df.seed == 0) & (df.condition_id == a.cond) & (df.patient_id == pid)]
                title += f"  Dice {d.dice_mean.iloc[0]:.2f}"
            elif name == "truth":
                title += f"  ET {r.vol_gt_et_cm3:.1f} cm3"
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"Failure cases at {a.cond} (red NCR, green edema, yellow ET)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("Saved", a.out, "cases:", cases)


if __name__ == "__main__":
    main()
