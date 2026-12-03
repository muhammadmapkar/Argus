"""
STEP 5b. Score nnU-Net predictions in the same CSV format as raw_metrics_v2.csv.

Usage:
  python -m paper2_scripts.nnunet_eval --pred_dir preds_stress_all --labels_dir $nnUNet_raw/Dataset520_BraTS20crop/labelsTs \
         --condition stress_all --model nnUNet2d --out_csv /kaggle/working/nnunet_metrics.csv
"""
import argparse
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def dice(p, g):
    if p.sum() == 0 and g.sum() == 0:
        return 1.0
    return 2 * (p & g).sum() / (p.sum() + g.sum())


def regions(lab):
    return [lab > 0, (lab == 1) | (lab == 3), lab == 3]          # WT, TC, ET  (1 NCR, 2 edema, 3 ET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--labels_dir", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--model", default="nnUNet2d")
    ap.add_argument("--out_csv", required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.pred_dir).glob("*.nii.gz")):
        pid = f.name.replace(".nii.gz", "")
        pi, gi = nib.load(str(f)), nib.load(str(Path(a.labels_dir) / f.name))
        p, g = np.asanyarray(pi.dataobj), np.asanyarray(gi.dataobj)
        vox = float(np.prod(gi.header.get_zooms()[:3])) / 1000.0
        r = dict(model=a.model, seed=0, patient_id=pid, grade="", condition_id=a.condition)
        ds = []
        for name, pr, gt in zip(["wt", "tc", "et"], regions(p), regions(g)):
            r[f"dice_{name}"] = dice(pr, gt)
            ds.append(r[f"dice_{name}"])
            r[f"vol_pred_{name}_cm3"], r[f"vol_gt_{name}_cm3"] = pr.sum() * vox, gt.sum() * vox
        r["dice_mean"] = float(np.mean(ds))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(a.out_csv, mode="a", header=not os.path.exists(a.out_csv), index=False)
    print(f"{a.condition}: {len(df)} patients, mean Dice {df.dice_mean.mean():.4f}")


if __name__ == "__main__":
    main()
