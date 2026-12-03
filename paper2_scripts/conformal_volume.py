"""
STEP 7. Calibrated tumour-volume ranges (split conformal prediction) + a "don't trust" check.

For each model, a range  [v - q*s, v + q*s]  around the predicted volume v, with s = max(v, 1 cm3).
q is set on the calibration CSV (validation patients) so that 90% of true volumes fall inside.
Two versions:
  pooled      one q for all conditions
  per-quality one q per condition (needs the condition label, i.e. image quality, at test time)
Then report coverage (% of true volumes inside) and average width on the test CSV, per condition.
On UNSEEN stress conditions the per-quality q does not exist, so the pooled q is used: this shows
whether the range still holds when the scan is worse than anything seen.
Where to run: Mac (CPU, seconds).
Usage:
  python paper2_scripts/conformal_volume.py --calib_csv results/val_full.csv --test_csv results/raw_metrics_v2.csv
  python paper2_scripts/conformal_volume.py --calib_csv results/val_full.csv --test_csv results/stress_test.csv
  python paper2_scripts/conformal_volume.py --test_csv results/raw_metrics_v2.csv     # exploratory half split
"""
import argparse

import numpy as np
import pandas as pd


def qhat(scores, alpha):
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return np.sort(scores)[k - 1]


def score(df, reg):
    v, t = df[f"vol_pred_{reg}_cm3"].to_numpy(), df[f"vol_gt_{reg}_cm3"].to_numpy()
    s = np.maximum(v, 1.0)
    return np.abs(v - t) / s, v, t, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib_csv", default="")
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--region", default="wt")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0, help="which training seed to use")
    ap.add_argument("--out", default="tables/conformal_volume.csv")
    a = ap.parse_args()
    te = pd.read_csv(a.test_csv)
    te = te[te.seed == a.seed]
    if a.calib_csv:
        ca = pd.read_csv(a.calib_csv)
        ca = ca[ca.seed == a.seed]
    else:
        ids = sorted(te.patient_id.unique())
        ca, te = te[te.patient_id.isin(ids[::2])], te[~te.patient_id.isin(ids[::2])]
        print("EXPLORATORY: calibrating on half of the test patients.")
    rows = []
    for m in sorted(te.model.unique()):
        cm = ca[ca.model == m]
        q_pool = qhat(score(cm, a.region)[0], a.alpha)
        q_cond = {c: qhat(score(g, a.region)[0], a.alpha) for c, g in cm.groupby("condition_id")}
        for c, g in te[te.model == m].groupby("condition_id"):
            _, v, t, s = score(g, a.region)
            for kind, q in [("pooled", q_pool), ("per_quality", q_cond.get(c, np.nan))]:
                if np.isnan(q):
                    continue
                lo, hi = v - q * s, v + q * s
                rows.append(dict(model=m, condition=c, kind=kind, q=q, coverage_pct=100 * ((t >= lo) & (t <= hi)).mean(),
                                 mean_width_cm3=(hi - lo).mean(), seen_in_calibration=c in q_cond))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(a.out, index=False)
    print(out.pivot_table(index=["model", "condition"], columns="kind",
                          values=["coverage_pct", "mean_width_cm3"]).round(1).to_string())
    print(f"\nTarget coverage: {100 * (1 - a.alpha):.0f}%. Wrote {a.out}")


if __name__ == "__main__":
    main()
