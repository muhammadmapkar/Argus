"""
STEP 2. Paired statistics with effect sizes and confidence intervals.

For every (test model vs reference model, condition):
  - average the 3 seeds per patient (the patient is the unit; seeds are not extra patients)
  - paired Wilcoxon signed-rank test on the per-patient differences
  - effect sizes: rank-biserial r and Cohen's dz
  - 95% bootstrap CI of the mean and median difference (10,000 resamples, fixed seed)
  - Holm correction over all tests in the run
Where to run: Mac (CPU, seconds). Input: any CSV with the raw_metrics_v2 columns.
Usage:
  python paper2_scripts/stats_plus.py --csv results/raw_metrics_v2.csv --out tables/stats_plus_main.csv
  python paper2_scripts/stats_plus.py --csv results/stress_test.csv   --out tables/stats_plus_stress.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PAIRS = [("M1", "M0"), ("M4", "M1"), ("M5", "M1"), ("M6", "M1"), ("M4", "M0")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d, stat, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = stat(d[idx], axis=1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return (wp - wm) / (wp + wm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric", default="dice_mean")
    ap.add_argument("--pairs", default="", help="e.g. M1:M0,M4:M1 (default: built-in list)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    pl = df.groupby(["model", "patient_id", "condition_id"])[a.metric].mean().unstack("model")
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",")] if a.pairs else PAIRS
    rows = []
    for cond in df.condition_id.unique():
        sub = pl.xs(cond, level="condition_id")
        for t, r in pairs:
            if t not in sub or r not in sub:
                continue
            d = (sub[t] - sub[r]).dropna().to_numpy()
            if len(d) < 6 or np.all(d == 0):
                continue
            stat, p = wilcoxon(d)
            lo, hi = boot_ci(d, np.mean)
            mlo, mhi = boot_ci(d, np.median)
            rows.append(dict(test=t, ref=r, condition=cond, n_patients=len(d),
                             mean_diff=d.mean(), mean_ci_lo=lo, mean_ci_hi=hi,
                             median_diff=np.median(d), median_ci_lo=mlo, median_ci_hi=mhi,
                             wilcoxon_W=stat, p_raw=p, rank_biserial=rank_biserial(d),
                             cohens_dz=d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
                             pct_patients_better=100 * (d > 0).mean()))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_raw)
    out["significant_0.05"] = out.p_holm < 0.05
    out.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out[["test", "ref", "condition", "mean_diff", "mean_ci_lo", "mean_ci_hi",
                   "rank_biserial", "cohens_dz", "p_holm"]].round(4).to_string(index=False))
    print(f"\nWrote {len(out)} tests to {a.out}")


if __name__ == "__main__":
    main()
