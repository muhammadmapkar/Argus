"""Seed-averaged summary tables from journal_rq rq_rows.csv (coverage in %, width in cm3)."""
import sys
import pandas as pd

WORST, STRESS_ALL = "kspace_snr3_r0.5_t5", "stress_all"


def table(rows_csv, col="in_pool", half="half_pool", region="wt"):
    r = pd.read_csv(rows_csv)
    r = r[r.region == region]
    r["width"] = 2 * r[half]
    s = r.groupby(["model", "seed", "condition_id", "seen"]).agg(cov=(col, "mean"), width=("width", "mean")).reset_index()
    out = {}
    for m, g in s.groupby("model"):
        per = g.groupby("condition_id").agg(cov=("cov", "mean"), width=("width", "mean"), seen=("seen", "first"))
        per["seen"] = per["seen"].astype(bool)
        out[m] = dict(clean=per.loc["clean", "cov"], worst=per.loc[WORST, "cov"], min_seen=per[per.seen]["cov"].min(),
                      stress_all=per.loc[STRESS_ALL, "cov"] if STRESS_ALL in per.index else float("nan"),
                      min_unseen=per[~per.seen]["cov"].min() if (~per.seen).any() else float("nan"),
                      width_clean=per.loc["clean", "width"], width_worst=per.loc[WORST, "width"],
                      median_gt=g.shape[0] and r[(r.model == m) & (r.condition_id == "clean")].t.median())
    t = pd.DataFrame(out).T
    for c in ["clean", "worst", "min_seen", "stress_all", "min_unseen"]:
        t[c] = 100 * t[c]
    return t


if __name__ == "__main__":
    for reg in ["wt", "tc", "et"]:
        print("==", reg); print(table(sys.argv[1], *sys.argv[2:4], region=reg).round(1).to_string()) if len(sys.argv) > 2 else print(table(sys.argv[1], region=reg).round(1).to_string())
