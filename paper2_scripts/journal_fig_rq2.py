"""RQ2 figure: pooled vs quality-conditioned WT coverage per condition, and range width vs estimated SNR."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

rows, quality, out = sys.argv[1:4]
r = pd.read_csv(rows)
r = r[r.region == "wt"].merge(pd.read_csv(quality).drop(columns="split"), on=["patient_id", "condition_id"])
order = r.groupby("condition_id").snr_est.median().clip(upper=50).sort_values().index
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for m, col in [("M0", "tab:red"), ("M1", "tab:blue")]:
    g = r[r.model == m].groupby("condition_id")[["in_pool", "in_qual"]].mean().reindex(order)
    ax[0].plot(range(len(order)), 100 * g.in_pool, "--o", color=col, ms=3, label=f"{m} pooled")
    ax[0].plot(range(len(order)), 100 * g.in_qual, "-o", color=col, ms=3, label=f"{m} quality")
    w = r[r.model == m].assign(snr=lambda d: d.snr_est.clip(upper=50)).groupby("condition_id")[["snr", "half_qual", "half_pool"]].median()
    ax[1].scatter(w.snr, 2 * w.half_qual, color=col, s=12, label=f"{m} quality")
    ax[1].scatter(w.snr, 2 * w.half_pool, color=col, s=12, marker="x", label=f"{m} pooled")
seen = [c == "clean" or c.startswith("kspace_") for c in order]
for i, s in enumerate(seen):
    if not s:
        ax[0].axvspan(i - .5, i + .5, color="0.9", lw=0)
ax[0].axhline(90, ls=":", c="k")
ax[0].set_xticks(range(len(order)), [c.replace("kspace_", "").replace("stress_", "s:") for c in order], rotation=90, fontsize=6)
ax[0].set_ylabel("WT coverage (%)"); ax[0].legend(fontsize=7)
ax[1].set_xscale("log"); ax[1].set_xlabel("estimated SNR (clean capped at 50)"); ax[1].set_ylabel("median WT range width (cm$^3$)")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(out, dpi=200)
