"""
STEP 4b. Size-threshold fix at the blob level, on the saved seed-0 NIfTI masks.

Removes every predicted ET blob (26-connected component) smaller than N voxels, then recomputes ET Dice.
N is picked on validation masks and reported on test masks.
Where to run: Colab CPU (no GPU) with the predictions folder on Google Drive, or Mac if the folder is there.
Usage:
  python paper2_scripts/false_et_components.py --pred_dir <val_out>/predictions  --pick
  python paper2_scripts/false_et_components.py --pred_dir <test_out>/predictions --min_voxels 50
"""
import argparse
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

GRID = [0, 10, 25, 50, 100, 200, 400]
S26 = np.ones((3, 3, 3), bool)


def dice(p, g):
    if p.sum() == 0 and g.sum() == 0:
        return 1.0
    return 2 * (p & g).sum() / (p.sum() + g.sum())


def drop_small(mask, n):
    if n == 0 or mask.sum() == 0:
        return mask
    lab, k = ndimage.label(mask, structure=S26)
    sizes = ndimage.sum(mask, lab, range(1, k + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes >= n)[0])
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--pick", action="store_true", help="try every N in the grid (use on validation)")
    ap.add_argument("--min_voxels", type=int, default=50)
    ap.add_argument("--out", default="tables/false_et_components.csv")
    a = ap.parse_args()
    pdir = Path(a.pred_dir)
    grid = GRID if a.pick else [0, a.min_voxels]
    rows = []
    for f in sorted(pdir.glob("M*_BraTS20_Training_*.nii.gz")):
        m = re.match(r"(M\d)_(BraTS20_Training_\d+)_(.+)\.nii\.gz", f.name)
        model, pid, cond = m.groups()
        gt = np.asanyarray(nib.load(pdir / "ground_truth" / f"GT_{pid}.nii.gz").dataobj) == 3
        pr = np.asanyarray(nib.load(f).dataobj) == 3
        for n in grid:
            rows.append(dict(model=model, patient_id=pid, condition=cond, min_voxels=n,
                             gt_et_empty=gt.sum() == 0, dice_et=dice(drop_small(pr, n), gt)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["model", "condition", "min_voxels"]).dice_et.mean().unstack("min_voxels").round(4).to_string())


if __name__ == "__main__":
    main()
