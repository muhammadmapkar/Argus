"""
STEP 4a. False enhancing tumour (ET) analysis and a size-threshold fix, from the CSV only.

Part A: patients whose true ET volume is 0. How often does each model still predict ET, and how much?
Part B: volume gate. If the predicted ET volume is below T cm3, call it "no ET".
        Effect on ET Dice (BraTS rule: both empty = 1, one empty = 0):
          true ET empty and gated -> Dice becomes 1;  true ET present and gated -> Dice becomes 0.
        T is CHOSEN on the calibration CSV (validation set) and only REPORTED on the test CSV.
Where to run: Mac (CPU, seconds).
Usage:
  python paper2_scripts/false_et.py --test_csv results/raw_metrics_v2.csv --calib_csv results/val_full.csv
  python paper2_scripts/false_et.py --test_csv results/raw_metrics_v2.csv          # no val CSV: exploratory
"""
import argparse

import numpy as np
import pandas as pd

GRID = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def gated_dice(df, T):
    d = df.dice_et.to_numpy().copy()
    gate = df.vol_pred_et_cm3.to_numpy() < T
    empty = df.vol_gt_et_cm3.to_numpy() == 0
    d[gate & empty] = 1.0
    d[gate & ~empty] = 0.0
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--calib_csv", default="")
    ap.add_argument("--out", default="tables/false_et.csv")
    a = ap.parse_args()
    te = pd.read_csv(a.test_csv)

    # Part A
    e = te[te.vol_gt_et_cm3 == 0]
    print(f"Part A: {e.patient_id.nunique()} test patients have NO true ET.")
    A = e.groupby(["model", "condition_id"]).agg(pct_with_false_et=("vol_pred_et_cm3", lambda v: 100 * (v > 0).mean()),
                                                 mean_false_et_cm3=("vol_pred_et_cm3", "mean"),
                                                 max_false_et_cm3=("vol_pred_et_cm3", "max")).round(2)
    print(A.unstack("model")["mean_false_et_cm3"].to_string())
    A.to_csv(a.out)

    # Part B
    if a.calib_csv:
        ca, label = pd.read_csv(a.calib_csv), "validation"
    else:
        ids = sorted(te.patient_id.unique())
        ca = te[te.patient_id.isin(ids[::2])]
        te = te[~te.patient_id.isin(ids[::2])]
        label = "EXPLORATORY: half of test used to pick T, other half reported"
    print(f"\nPart B: choose T on {label}.")
    rows = []
    for m, g in ca.groupby("model"):
        scores = {T: gated_dice(g, T).mean() for T in GRID}
        best = max(scores, key=scores.get)
        h = te[te.model == m]
        for c, hc in h.groupby("condition_id"):
            rows.append(dict(model=m, T_cm3=best, condition=c, dice_et_before=hc.dice_et.mean(),
                             dice_et_after=gated_dice(hc, best).mean()))
    B = pd.DataFrame(rows)
    B["gain"] = B.dice_et_after - B.dice_et_before
    B.round(4).to_csv(a.out.replace(".csv", "_gate.csv"), index=False)
    print(B.groupby("model")[["T_cm3", "dice_et_before", "dice_et_after", "gain"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
