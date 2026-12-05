"""
STEP 1. Unseen, harsher degradations. Inference only (no training).

Runs the 15 frozen checkpoints (M0, M1, M4, M5, M6 x seeds 0-2) on conditions the models never saw:
  SNR 2, in-plane r 0.35, 7 mm slices, a smooth bias field, and all of them together.
It reuses evaluation/evaluate_v2.py unchanged: same crop, same normalisation, same metrics,
same per-(patient, condition) noise seed, same CSV columns, same resume logic.

Where to run: Kaggle (GPU T4) or Colab (GPU). Needs the BraTS 2020 raw folder.
Usage (from the repo root):
  python -m paper2_scripts.stress_test --raw_dir <MICCAI_BraTS2020_TrainingData> --split val \
         --out_csv <OUT>/stress_val.csv --out_dir <OUT> --max_patients 2        # smoke test
  python -m paper2_scripts.stress_test --raw_dir <...> --split val  --out_csv <OUT>/stress_val.csv  --out_dir <OUT>
  python -m paper2_scripts.stress_test --raw_dir <...> --split test --confirm_test \
         --out_csv <OUT>/stress_test.csv --out_dir <OUT>                          # run ONCE
  Journal DEC-J02 grid: add  --grid fine  (7 conditions) or  --grid all  (7 base + 7 grid).
"""
import math
import sys

import torch

import evaluation.evaluate_v2 as ev
from pilot.pilot import degrade_volume, normalise, seed_for

CLEAN = ev.DEC005[0]                       # clean, as in paper 1
WORST = ev.VAL_CONDS[2]                    # SNR 3, r 0.5, 5 mm: worst condition SEEN in training

STRESS = [
    CLEAN,
    WORST,
    dict(id="stress_snr2_r0.5_t5",       noise="kspace", snr=2, r=0.5,  thick=5),             # more noise
    dict(id="stress_snr3_r0.35_t5",      noise="kspace", snr=3, r=0.35, thick=5),             # blurrier
    dict(id="stress_snr3_r0.5_t7",       noise="kspace", snr=3, r=0.5,  thick=7),             # thicker slices
    dict(id="stress_bias40_snr3_r0.5_t5", noise="kspace", snr=3, r=0.5, thick=5, bias=0.4),   # uneven brightness
    dict(id="stress_all",                noise="kspace", snr=2, r=0.35, thick=7, bias=0.4),   # everything at once
]


# Journal unseen grid, DEC-J02 (journal/DECISIONS_JOURNAL.md on branch remaining-tasks).
# If the frozen DEC-J02 differs, edit this list BEFORE any test run.
STRESS_FINE = [
    dict(id="grid_snr1.5_r1.0_t1", noise="kspace", snr=1.5, r=1.0, thick=1),
    dict(id="grid_snr2_r1.0_t1",   noise="kspace", snr=2,   r=1.0, thick=1),
    dict(id="grid_snr2.5_r1.0_t1", noise="kspace", snr=2.5, r=1.0, thick=1),
    dict(id="grid_bias20", noise="none", snr=None, r=1.0, thick=1, bias=0.2),
    dict(id="grid_bias40", noise="none", snr=None, r=1.0, thick=1, bias=0.4),
    dict(id="grid_bias60", noise="none", snr=None, r=1.0, thick=1, bias=0.6),
    dict(id="grid_combined_snr2_r0.5_t5_bias40", noise="kspace", snr=2, r=0.5, thick=5, bias=0.4),
]
GRIDS = {"base": STRESS, "fine": STRESS_FINE, "j02": STRESS_FINE, "all": STRESS + STRESS_FINE}
ALL_CONDS = {c["id"]: c for c in ev.DEC005 + STRESS + STRESS_FINE}   # every condition id, for nnunet_prepare


def bias_field(Z: int, H: int, W: int, strength: float, gen: torch.Generator, device) -> torch.Tensor:
    """Smooth multiplicative field in [1/(1+s), 1+s]: exp of a random 2nd-order polynomial in x, y, z."""
    z = torch.linspace(-1, 1, Z, device=device)
    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    zg, yg, xg = torch.meshgrid(z, y, x, indexing="ij")
    terms = [xg, yg, zg, xg * yg, xg * zg, yg * zg, xg ** 2, yg ** 2, zg ** 2]
    c = torch.randn(len(terms), generator=gen, device=device)
    f = sum(ci * t for ci, t in zip(c, terms))
    f = f / f.abs().max().clamp(min=1e-6)
    return torch.exp(f * math.log(1.0 + strength))                     # (Z, H, W)


@torch.no_grad()
def degraded_volume(P, cond):
    """Same as evaluate_v2.degraded_volume, plus an optional bias field applied BEFORE the scanner model."""
    gen = torch.Generator(device=P["device"]).manual_seed(seed_for(P["pid"], cond["id"]))
    x = P["x"]
    if cond.get("bias"):
        Z, C, H, W = x.shape
        x = x * bias_field(Z, H, W, cond["bias"], gen, x.device)[:, None]
    return normalise(degrade_volume(x, P["mu"], cond, gen), P["brain"])


def patch(grid: str = "base"):
    conds = GRIDS[grid]
    ev.DEC005 = conds                                      # the condition list evaluate_v2.run() loops over
    ev.degraded_volume = degraded_volume
    ev.HD95_CONDS = [c["id"] for c in conds]               # HD95 for every stress condition
    ev.NIFTI_CONDS = ["clean", WORST["id"], "stress_all"]  # seed-0 masks saved for failure figures


if __name__ == "__main__":
    argv = sys.argv[1:]
    grid = "base"
    if "--grid" in argv:                                   # --grid base|fine|all (default base = paper-1 stress set)
        i = argv.index("--grid")
        grid = argv[i + 1]
        del argv[i:i + 2]
    patch(grid)
    ev.main(argv)
