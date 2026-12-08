"""
B2. Label-free scan-quality estimate for every (patient, condition) the models saw.

Rebuilds the exact degraded volume (same seed per patient and condition, bias field included) BEFORE
normalisation, and measures, from the image only (no labels, no model):
  snr_est   : mean brain intensity / Rayleigh sigma of the background (sigma = mean_bg / sqrt(pi/2)),
              median over the 4 channels.
  blur_est  : share of in-plane spectral energy above half Nyquist, brain slices, median over channels.
  thick_est : mean Pearson correlation between adjacent axial slices inside the brain.
Usage (CPU is fine, ~1-2 h for val + test):
  python -m paper2_scripts.quality_estimate --raw_dir <MICCAI_BraTS2020_TrainingData> --out_csv quality.csv
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluation.evaluate_v2 as ev
from paper2_scripts.stress_test import STRESS, STRESS_FINE, bias_field
from pilot.pilot import degrade_volume, seed_for


@torch.no_grad()
def raw_degraded(P, cond):
    """stress_test.degraded_volume without the final normalise."""
    gen = torch.Generator(device=P["device"]).manual_seed(seed_for(P["pid"], cond["id"]))
    x = P["x"]
    if cond.get("bias"):
        Z, C, H, W = x.shape
        x = x * bias_field(Z, H, W, cond["bias"], gen, x.device)[:, None]
    return degrade_volume(x, P["mu"], cond, gen)


def quality(x: np.ndarray, brain: np.ndarray) -> dict:
    """x: (Z, C, H, W) magnitude, brain: (Z, H, W) bool."""
    x = np.abs(x)
    bg = ~brain
    snr, blur = [], []
    zs = np.where(brain.sum(axis=(1, 2)) > 200)[0]
    for c in range(x.shape[1]):
        xc = x[:, c]
        sigma = xc[bg].mean() / math.sqrt(math.pi / 2) if bg.any() else np.nan
        snr.append(xc[brain].mean() / max(sigma, 1e-6))
        F = np.abs(np.fft.fftshift(np.fft.fft2(xc[zs]), axes=(-2, -1))) ** 2
        H, W = F.shape[-2:]
        yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
        hi = np.sqrt(yy ** 2 + xx ** 2) > 0.5
        blur.append(F[:, hi].sum() / max(F.sum(), 1e-12))
    m = brain[zs]
    a, b = x[zs[:-1]], x[zs[1:]]
    corr = []
    for c in range(x.shape[1]):
        for k in range(len(zs) - 1):
            mk = m[k] & m[k + 1]
            if mk.sum() > 100:
                corr.append(np.corrcoef(a[k, c][mk], b[k, c][mk])[0, 1])
    return dict(snr_est=float(np.median(snr)), blur_est=float(np.median(blur)), thick_est=float(np.nanmean(corr)))


def self_check():
    rng = np.random.default_rng(0)
    brain = np.zeros((10, 64, 64), bool)
    brain[:, 16:48, 16:48] = True
    clean = brain[:, None].repeat(4, 1) * 100.0
    q1 = quality(clean + np.abs(rng.normal(0, 5, clean.shape)), brain)
    q2 = quality(clean + np.abs(rng.normal(0, 20, clean.shape)), brain)
    assert q1["snr_est"] > 2 * q2["snr_est"], (q1, q2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--splits", default="data/splits/split_v1.json")
    ap.add_argument("--split", default="val,test")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--max_patients", type=int, default=0)
    a = ap.parse_args()
    self_check()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conds = {c["id"]: c for c in ev.DEC005 + STRESS + STRESS_FINE}
    mapping = pd.read_csv(Path(a.raw_dir) / "name_mapping.csv")
    grade = dict(zip(mapping["BraTS_2020_subject_ID"], mapping["Grade"]))
    out = Path(a.out_csv)
    done = set(map(tuple, pd.read_csv(out)[["patient_id", "condition_id"]].values)) if out.exists() else set()
    for split in a.split.split(","):
        ids = json.load(open(a.splits))[split]
        ids = ids[: a.max_patients] if a.max_patients else ids
        for i, pid in enumerate(ids, 1):
            todo = [c for c in conds.values() if (pid, c["id"]) not in done]
            if not todo:
                continue
            P = ev.load_patient(a.raw_dir, pid, grade[pid], device)
            brain = P["brain"].cpu().numpy()
            rows = [dict(patient_id=pid, split=split, condition_id=c["id"],
                         **quality(raw_degraded(P, c).cpu().numpy(), brain)) for c in todo]
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"{split} {i}/{len(ids)} {pid}", flush=True)


if __name__ == "__main__":
    main()
