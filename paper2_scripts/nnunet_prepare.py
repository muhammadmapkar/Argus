"""
STEP 5. Stronger baseline: nnU-Net (2D). Data preparation in nnU-Net's folder format.

Uses the SAME 192x192 crop, the SAME train/val/test split (split_v1.json) and, for the test set,
the SAME degraded images our models saw (same noise seed per patient and condition).
So nnU-Net results can go straight into stats_plus.py next to M0/M1.

--mode train : writes imagesTr / labelsTr (train + val patients, CLEAN images), dataset.json,
               and splits_final.json (fold 0 = our train / val split).
--mode test  : writes imagesTs_<condition> / labelsTs for the test patients, one condition at a time
               (delete the folder after predicting to save disk).
Where to run: Kaggle or Colab (GPU recommended for --mode test; train mode is CPU work).
Usage (from the repo root, with $nnUNet_raw set):
  python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode train
  python -m paper2_scripts.nnunet_prepare --raw_dir $RAW --mode test --condition stress_all
"""
import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

import evaluation.evaluate_v2 as ev
from paper2_scripts.stress_test import STRESS, bias_field
from pilot.pilot import degrade_volume, seed_for
from python.data.preprocess import preprocess_patient
from training.prepare import patient_row

DATASET = "Dataset520_BraTS20crop"


def save(arr, zooms, path, dtype):
    img = nib.Nifti1Image(arr.astype(dtype), np.diag(list(zooms) + [1.0]))
    nib.save(img, str(path))


def to_int16(a):
    return np.clip(np.rint(a), -32768, 32767)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--mode", choices=["train", "test"], required=True)
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--splits", default="data/splits/split_v1.json")
    a = ap.parse_args()
    root = Path(os.environ["nnUNet_raw"]) / DATASET
    sp = json.load(open(a.splits))

    if a.mode == "train":
        (root / "imagesTr").mkdir(parents=True, exist_ok=True)
        (root / "labelsTr").mkdir(exist_ok=True)
        ids = sp["train"] + sp["val"]
        for i, pid in enumerate(ids, 1):
            d = preprocess_patient(patient_row(Path(a.raw_dir), pid))
            for c in range(4):
                save(to_int16(d["modalities"][c]), d["zooms"], root / "imagesTr" / f"{pid}_{c:04d}.nii.gz", np.int16)
            save(d["seg"], d["zooms"], root / "labelsTr" / f"{pid}.nii.gz", np.uint8)
            print(f"[{i}/{len(ids)}] {pid}", flush=True)
        json.dump(dict(channel_names={"0": "T1", "1": "T1ce", "2": "T2", "3": "FLAIR"},
                       labels={"background": 0, "whole_tumor": [1, 2, 3], "tumor_core": [1, 3], "enhancing_tumor": [3]},
                       regions_class_order=[2, 1, 3], numTraining=len(ids), file_ending=".nii.gz"),
                  open(root / "dataset.json", "w"), indent=2)
        json.dump([{"train": sp["train"], "val": sp["val"]}], open(root / "splits_final.json", "w"), indent=2)
        print("Done. Next: nnUNetv2_plan_and_preprocess, then copy splits_final.json into nnUNet_preprocessed/" + DATASET)
        return

    cond = next(c for c in STRESS if c["id"] == a.condition)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_dir, lab_dir = root / f"imagesTs_{cond['id']}", root / "labelsTs"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(exist_ok=True)
    for i, pid in enumerate(sp["test"], 1):
        P = ev.load_patient(a.raw_dir, pid, "", device)
        gen = torch.Generator(device=device).manual_seed(seed_for(pid, cond["id"]))   # same seed as our models
        x = P["x"]
        if cond.get("bias"):
            Z, C, H, W = x.shape
            x = x * bias_field(Z, H, W, cond["bias"], gen, device)[:, None]
        xd = degrade_volume(x, P["mu"], cond, gen).cpu().numpy()                       # (Z, C, H, W)
        for c in range(4):
            save(to_int16(np.transpose(xd[:, c], (1, 2, 0))), P["d"]["zooms"], img_dir / f"{pid}_{c:04d}.nii.gz", np.int16)
        if not (lab_dir / f"{pid}.nii.gz").exists():
            save(P["d"]["seg"], P["d"]["zooms"], lab_dir / f"{pid}.nii.gz", np.uint8)
        print(f"[{i}/{len(sp['test'])}] {pid} {cond['id']}", flush=True)


if __name__ == "__main__":
    main()
