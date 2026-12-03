"""
STEP 3. Tumour volume agreement (morphometrics) for ALL seeds and ALL conditions.

For every (model, seed, condition, region WT/TC/ET):
  bias (mean predicted - true volume, cm3), Bland-Altman 95% limits of agreement,
  mean absolute error, median absolute % error, ICC(2,1) absolute agreement.
Then a seed summary: mean and SD across the 3 seeds (shows how much seeds matter).
Optional Bland-Altman plot for one model / condition / region.
Where to run: Mac (CPU, seconds).
Usage:
  python paper2_scripts/morphometrics.py --csv results/raw_metrics_v2.csv --out tables/morpho_main.csv
  python paper2_scripts/morphometrics.py --csv results/raw_metrics_v2.csv --out tables/morpho_main.csv \
         --plot M0,M1 --plot_cond kspace_snr3_r0.5_t5 --plot_region wt --plot_out figures/ba_wt_worst.png
"""
import argparse

import numpy as np
import pandas as pd


def icc_2_1(a, b):
    """Two-way random, absolute agreement, single measure (Shrout & Fleiss ICC(2,1)), raters = pred, truth."""
    Y = np.column_stack([a, b]).astype(float)
    n, k = Y.shape
    g = Y.mean()
    ssr = k * ((Y.mean(1) - g) ** 2).sum()
    ssc = n * ((Y.mean(0) - g) ** 2).sum()
    sse = ((Y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agreement(pred, gt):
    d = pred - gt
    sd = d.std(ddof=1)
    pct = np.abs(d)[gt > 0] / gt[gt > 0] * 100
    return dict(n=len(d), bias_cm3=d.mean(), loa_lo=d.mean() - 1.96 * sd, loa_hi=d.mean() + 1.96 * sd,
                mae_cm3=np.abs(d).mean(), median_abs_pct_err=np.median(pct) if len(pct) else np.nan,
                icc_2_1=icc_2_1(pred, gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", default="", help="models to plot, e.g. M0,M1")
    ap.add_argument("--plot_cond", default="kspace_snr3_r0.5_t5")
    ap.add_argument("--plot_region", default="wt")
    ap.add_argument("--plot_out", default="figures/bland_altman.png")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    rows = []
    for (m, s, c), g in df.groupby(["model", "seed", "condition_id"]):
        for reg in ["wt", "tc", "et"]:
            rows.append(dict(model=m, seed=s, condition=c, region=reg,
                             **agreement(g[f"vol_pred_{reg}_cm3"].to_numpy(), g[f"vol_gt_{reg}_cm3"].to_numpy())))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(a.out, index=False)
    summ = (per_seed.groupby(["model", "condition", "region"])[["bias_cm3", "mae_cm3", "icc_2_1"]]
            .agg(["mean", "std"]).round(3))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ_path = a.out.replace(".csv", "_seed_summary.csv")
    summ.to_csv(summ_path)
    print(summ.xs("wt", level="region").to_string())
    print(f"\nWrote {a.out} and {summ_path}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        models = a.plot.split(",")
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, models):
            g = df[(df.model == m) & (df.seed == 0) & (df.condition_id == a.plot_cond)]
            p, t = g[f"vol_pred_{a.plot_region}_cm3"], g[f"vol_gt_{a.plot_region}_cm3"]
            mean, diff = (p + t) / 2, p - t
            b, sd = diff.mean(), diff.std(ddof=1)
            ax.scatter(mean, diff, s=12)
            for y, ls in [(b, "-"), (b + 1.96 * sd, "--"), (b - 1.96 * sd, "--")]:
                ax.axhline(y, ls=ls, color="k", lw=1)
            ax.set_title(f"{m} seed 0, {a.plot_cond}, {a.plot_region.upper()}")
            ax.set_xlabel("mean of predicted and true volume (cm3)")
        axes[0].set_ylabel("predicted - true (cm3)")
        fig.tight_layout()
        fig.savefig(a.plot_out, dpi=200)
        print("Saved", a.plot_out)


if __name__ == "__main__":
    main()
