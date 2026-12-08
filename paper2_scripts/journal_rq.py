"""
RQ1-RQ3 (DEC-J01, frozen 8 Dec 2026). Calibration on the 37 validation patients only (DEC-J03).

RQ1 pooled split-conformal 90% volume range:   v +- q * max(v, 1)            (one q per model/seed/region)
RQ2 quality-conditioned range:                 v +- q' * g(quality) * max(v, 1)
    g = exp(OLS fit of log score on log snr_est (clipped to 0.1-50: clean scans have no background noise), blur_est,
    thick_est), fitted on validation, trained conditions.
RQ3 flag: "do not trust" when the quality-conditioned WT relative range exceeds its 80th percentile on clean
    validation scans (cutoff fixed on validation, so about 20% of clean scans are flagged by design).
Coverage: Clopper-Pearson 95% CI. Rows of one patient under different conditions are not independent; the
conformal guarantee is per (patient, condition) draw and is reported as such.
Usage:
  python -m paper2_scripts.journal_rq --val val_full.csv --test raw_metrics_v2.csv stress_test.csv stress_grid.csv \
         --quality quality.csv --out_dir tables/journal
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ALPHA = 0.10
QCOLS = ["snr_est", "blur_est", "thick_est"]


def qhat(scores, alpha=ALPHA):
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return np.sort(scores)[k - 1]


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def design(df):
    q = df[QCOLS].to_numpy(float)
    return np.column_stack([np.ones(len(df)), np.log(np.clip(q[:, 0], 0.1, 50.0)), q[:, 1], q[:, 2]])


def fit_ranges(cal, reg):
    v, t = cal[f"vol_pred_{reg}_cm3"].to_numpy(), cal[f"vol_gt_{reg}_cm3"].to_numpy()
    s = np.abs(v - t) / np.maximum(v, 1.0)
    out = dict(q_pool=qhat(s))
    if all(c in cal for c in QCOLS):
        X = design(cal)
        beta_, *_ = np.linalg.lstsq(X, np.log(s + 1e-3), rcond=None)
        out.update(beta=beta_, q_qual=qhat(s / np.exp(X @ beta_)))
    return out


def apply_ranges(df, fit, reg):
    v, t = df[f"vol_pred_{reg}_cm3"].to_numpy(), df[f"vol_gt_{reg}_cm3"].to_numpy()
    sc = np.maximum(v, 1.0)
    r = pd.DataFrame(dict(model=df.model.values, seed=df.seed.values, patient_id=df.patient_id.values,
                          condition_id=df.condition_id.values, region=reg, v=v, t=t,
                          rel_err=np.abs(v - t) / np.maximum(t, 1e-6)))
    r["half_pool"] = fit["q_pool"] * sc
    r["in_pool"] = np.abs(v - t) <= r.half_pool
    if "beta" in fit and all(c in df for c in QCOLS):
        r["half_qual"] = fit["q_qual"] * np.exp(design(df) @ fit["beta"]) * sc
        r["in_qual"] = np.abs(v - t) <= r.half_qual
        r["rel_half_qual"] = r.half_qual / np.maximum(v, 1.0)
    return r


def summarise(r, col):
    g = r.groupby(["model", "region", "condition_id"])[col]
    k, n = g.sum(), g.size()
    out = pd.DataFrame(dict(n=n, coverage=k / n))
    ci = [cp(int(a), int(b)) for a, b in zip(k, n)]
    out["ci_lo"], out["ci_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return out.reset_index()


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan


def run(val, tests, quality, out_dir, trained_ids):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if quality is not None:
        val = val.merge(quality, on=["patient_id", "condition_id"], how="left")
        tests = tests.merge(quality, on=["patient_id", "condition_id"], how="left")
    rows = []
    for (m, s), cal in val.groupby(["model", "seed"]):
        te = tests[(tests.model == m) & (tests.seed == s)]
        for reg in ["wt", "tc", "et"]:
            fit = fit_ranges(cal, reg)
            rt = apply_ranges(te, fit, reg)
            if "rel_half_qual" in rt:                                # RQ3 cutoff: 80th pct on validation clean scans
                rv = apply_ranges(cal[cal.condition_id == "clean"], fit, reg)
                rt["flag_cut"] = np.quantile(rv.rel_half_qual, 0.8)
            rows.append(rt)
    r = pd.concat(rows, ignore_index=True)
    r["seen"] = r.condition_id.isin(trained_ids)
    r.to_csv(out / "rq_rows.csv", index=False)
    cov = summarise(r, "in_pool").rename(columns=dict(coverage="cov_pool", ci_lo="pool_lo", ci_hi="pool_hi"))
    if "in_qual" in r:
        cq = summarise(r, "in_qual")[["model", "region", "condition_id", "coverage", "ci_lo", "ci_hi"]]
        cov = cov.merge(cq.rename(columns=dict(coverage="cov_qual", ci_lo="qual_lo", ci_hi="qual_hi")))
    cov["seen"] = cov.condition_id.isin(trained_ids)
    cov.to_csv(out / "coverage.csv", index=False)
    flag = None
    if "rel_half_qual" in r:
        w = r[r.region == "wt"].copy()
        w["bad"], w["flag"] = w.rel_err > 0.20, w.rel_half_qual > w.flag_cut
        f = []
        for (m, seen), g in w.groupby(["model", "seen"]):
            f.append(dict(model=m, seen=seen, n=len(g), bad=int(g.bad.sum()),
                          sens=g.flag[g.bad].mean() if g.bad.any() else np.nan,
                          spec=1 - g.flag[~g.bad].mean(), auc=auc(g.rel_half_qual.values, g.bad.values)))
        for m, g in w[w.condition_id == "clean"].groupby("model"):
            f.append(dict(model=m, seen="clean", n=len(g), bad=int(g.bad.sum()), flag_rate=g.flag.mean()))
        flag = pd.DataFrame(f)
        flag.to_csv(out / "flag.csv", index=False)
    return cov, flag


def self_check():
    rng = np.random.default_rng(0)
    rows = []
    for split, n in [("val", 37), ("test", 74)]:
        for p in range(n):
            for c, snr in [("clean", 30.0), ("noisy", 5.0), ("unseen", 2.0)]:
                t = rng.uniform(20, 120)
                e = rng.normal(0, 0.02 * 30 / snr)
                rows.append(dict(split=split, model="M1", seed=0, patient_id=f"{split}{p}", condition_id=c,
                                 snr_est=snr * rng.uniform(.9, 1.1), blur_est=.02, thick_est=.9,
                                 **{f"vol_pred_{k}_cm3": t * (1 + e) for k in "wt tc et".split()},
                                 **{f"vol_gt_{k}_cm3": t for k in "wt tc et".split()}))
    d = pd.DataFrame(rows)
    val = d[(d.split == "val") & (d.condition_id != "unseen")]
    cov, _ = run(val, d[d.split == "test"], None, "/tmp/journal_rq_selfcheck", ["clean", "noisy"])
    q = pd.DataFrame(dict(patient_id=d.patient_id, condition_id=d.condition_id, snr_est=d.snr_est,
                          blur_est=d.blur_est, thick_est=d.thick_est))
    cov, flag = run(val.drop(columns=QCOLS), d[d.split == "test"].drop(columns=QCOLS), q,
                    "/tmp/journal_rq_selfcheck", ["clean", "noisy"])
    u = cov[(cov.condition_id == "unseen") & (cov.region == "wt")].iloc[0]
    assert u.cov_qual > u.cov_pool + 0.2, u      # quality scaling must widen ranges on the unseen level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--quality", default="")
    ap.add_argument("--out_dir", default="tables/journal")
    a = ap.parse_args()
    self_check()
    val = pd.concat([pd.read_csv(f) for f in a.val], ignore_index=True)
    trained = sorted(c for c in val.condition_id.unique() if c == "clean" or c.startswith("kspace_"))
    assert len(trained) == 13, trained                              # DEC-005 trained conditions only
    val = val[val.condition_id.isin(trained)]                       # calibrate on trained conditions only
    tests = pd.concat([pd.read_csv(f) for f in a.test], ignore_index=True).drop_duplicates(
        ["model", "seed", "patient_id", "condition_id"])
    quality = pd.read_csv(a.quality).drop(columns=["split"], errors="ignore") if a.quality else None
    cov, flag = run(val, tests, quality, a.out_dir, trained)
    pd.set_option("display.width", 200)
    print(cov[cov.region == "wt"].groupby(["seen", "model"])[[c for c in cov if c.startswith("cov")]].agg(["mean", "min"]).round(3))
    if flag is not None:
        print(flag.round(3))


if __name__ == "__main__":
    main()
