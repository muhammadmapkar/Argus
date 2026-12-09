"""Validation-only: how much of the WT conformity score (log) is patient vs condition, and the oracle per-condition
90% quantile. Usage: python -m paper2_scripts.error_floor results/journal/val_full.csv"""
import sys
import numpy as np
import pandas as pd

v = pd.read_csv(sys.argv[1])
v["s"] = np.abs(v.vol_pred_wt_cm3 - v.vol_gt_wt_cm3) / v.vol_pred_wt_cm3.clip(lower=1)
v["ls"] = np.log(v.s + 1e-3)
rows = []
for m, g in v.groupby("model"):
    gm = g.ls.mean()
    pe = g.groupby("patient_id").ls.transform("mean") - gm
    ce = g.groupby("condition_id").ls.transform("mean") - gm
    tot = g.ls.var()
    q = g.groupby("condition_id").s.quantile(0.9)
    rows.append(dict(model=m, patient_pct=100 * pe.var() / tot, condition_pct=100 * ce.var() / tot,
                     residual_pct=100 * (g.ls - gm - pe - ce).var() / tot,
                     clean_err_gt20_pct=100 * (g[g.condition_id == "clean"].s > 0.2).mean(),
                     oracle_q90_min=q.min(), oracle_q90_max=q.max()))
print(pd.DataFrame(rows).round(2).to_string(index=False))
