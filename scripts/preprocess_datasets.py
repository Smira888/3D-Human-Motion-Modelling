"""
Dataset preprocessing scripts for MotionPlex.

Converts raw AMASS .npz files → processed .pt shards,
and parses Human3.6M annotations → consolidated JSON.

Usage:
    python scripts/preprocess_datasets.py --amass_root /data/amass --out_root /data/processed/amass
    python scripts/preprocess_datasets.py --h36m_root /data/h36m   --out_root /data/processed/h36m
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import json
import glob
from typing import Dict, List

import numpy as np
import torch


# ---------------------------------------------------------------------------
# AMASS preprocessing
# ---------------------------------------------------------------------------

def preprocess_amass(amass_root: str, out_root: str, fps_target: int = 30) -> None:
    """Convert raw AMASS .npz files to .pt shards at ``fps_target`` FPS.

    Args:
        amass_root: Root directory containing AMASS dataset folders.
        out_root:   Output directory for processed shards.
        fps_target: Target sample rate (default 30 FPS).
    """
    os.makedirs(out_root, exist_ok=True)
    npz_files = sorted(glob.glob(os.path.join(amass_root, "**", "*.npz"), recursive=True))
    print(f"[preprocess_amass] Found {len(npz_files)} npz files")

    n_written = 0
    for npz_path in npz_files:
        try:
            data = np.load(npz_path, allow_pickle=True)

            pose = data.get("poses", None)  # (T, 156) or (T, 72)
            trans = data.get("trans", None)  # (T, 3)
            betas = data.get("betas", None)  # (10,) or (16,)

            if pose is None:
                continue

            # Take only 72 pose parameters (body)
            if pose.shape[1] > 72:
                pose = pose[:, :72]

            # Sub-sample to target FPS
            orig_fps = int(data.get("mocap_frame_rate", fps_target))
            if orig_fps != fps_target:
                step = max(1, orig_fps // fps_target)
                pose  = pose[::step]
                if trans is not None:
                    trans = trans[::step]

            # Build output dict
            out: Dict = {"pose": torch.from_numpy(pose.astype(np.float32))}
            if trans is not None:
                out["trans"] = torch.from_numpy(trans.astype(np.float32))
            if betas is not None:
                out["betas"] = torch.from_numpy(betas[:10].astype(np.float32))

            # Output path mirrors input structure
            rel = os.path.relpath(npz_path, amass_root)
            out_path = os.path.join(out_root, rel.replace(".npz", ".pt"))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save(out, out_path)
            n_written += 1

        except Exception as e:
            print(f"  Skip {npz_path}: {e}")

    print(f"[preprocess_amass] Written {n_written} shards to {out_root}")


# ---------------------------------------------------------------------------
# Human3.6M preprocessing
# ---------------------------------------------------------------------------

def preprocess_h36m(h36m_root: str, out_root: str) -> None:
    """Parse Human3.6M annotation files into a single JSON.

    Expects the standard H3.6M preprocessed structure with per-subject
    .npz annotation files from the HMR repo (or similar).

    Args:
        h36m_root: Root directory of raw H3.6M data.
        out_root:  Output directory; writes ``annotations.json``.
    """
    os.makedirs(out_root, exist_ok=True)
    train_subjects = {"S1", "S5", "S6", "S7", "S8"}
    test_subjects  = {"S9", "S11"}

    records: Dict[str, List] = {"train": [], "test": []}

    annot_files = sorted(glob.glob(os.path.join(h36m_root, "**", "*.npz"), recursive=True))
    print(f"[preprocess_h36m] Found {len(annot_files)} annotation files")

    for npz_path in annot_files:
        try:
            data  = np.load(npz_path, allow_pickle=True)
            fname = os.path.basename(npz_path)               # e.g. S1_Directions_1.npz
            subj  = fname.split("_")[0]                       # "S1"
            split = "train" if subj in train_subjects else "test"

            joints_3d = data.get("joint_3d", data.get("joints_3d", None))
            if joints_3d is None:
                continue

            record = {
                "subject":   subj,
                "file":      os.path.relpath(npz_path, h36m_root),
                "joints_3d": joints_3d.tolist(),
            }
            records[split].append(record)

        except Exception as e:
            print(f"  Skip {npz_path}: {e}")

    out_path = os.path.join(out_root, "annotations.json")
    with open(out_path, "w") as f:
        json.dump(records, f)
    print(f"[preprocess_h36m] Wrote {len(records['train'])} train + "
          f"{len(records['test'])} test samples to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess MotionPlex datasets")
    parser.add_argument("--amass_root", default="", help="Raw AMASS data root")
    parser.add_argument("--h36m_root",  default="", help="Raw H3.6M data root")
    parser.add_argument("--out_root",   default="data/processed",
                        help="Processed data output root")
    parser.add_argument("--fps",        default=30, type=int)
    args = parser.parse_args()

    if args.amass_root:
        preprocess_amass(
            args.amass_root,
            os.path.join(args.out_root, "amass"),
            fps_target=args.fps,
        )

    if args.h36m_root:
        preprocess_h36m(
            args.h36m_root,
            os.path.join(args.out_root, "h36m"),
        )

    if not args.amass_root and not args.h36m_root:
        print("[preprocess_datasets.py] Provide --amass_root or --h36m_root.")
