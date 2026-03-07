"""
Evaluation script for MotionPlex.

Usage:
    python scripts/evaluate.py --config configs/base.yaml --ckpt checkpoints/motionplex_best.pt
    python scripts/evaluate.py --config configs/experiment/full_motionplex.yaml --ckpt <path> --split test
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import torch
from omegaconf import OmegaConf

from src.data.masking import HIC_TASKS
from src.utils.metrics import EvaluationAccumulator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MotionPlex")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--ckpt",   default="", help="Checkpoint path")
    parser.add_argument("--split",  default="test", choices=["val", "test"])
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Data
    from src.data.unified_dataset import MotionDataModule
    dm = MotionDataModule(cfg)
    if args.split == "test":
        loader = dm.build_test_loader()
    else:
        loader = dm.build_val_loader()

    # Model
    from src.models.core.motionplex import MotionPlex
    model = MotionPlex(cfg).to(device)
    if args.ckpt and os.path.isfile(args.ckpt):
        from src.utils.checkpoint import load_checkpoint
        load_checkpoint(args.ckpt, model)
        print(f"[evaluate.py] Loaded checkpoint: {args.ckpt}")
    model.eval()

    accum = EvaluationAccumulator(HIC_TASKS)

    with torch.no_grad():
        for batch in loader:
            q_in   = batch["input"].to(device)
            target = batch["target"].to(device)
            task   = batch.get("task", "MP_P")
            if isinstance(task, list):
                task = task[0]

            pred = model(q_in)

            # Per-frame metric on last-frame joints
            pred_j = pred[:, -1, :, :]
            gt_j   = target[:, -1, :, :]
            accum.update(task, pred_j, gt_j)

    print(f"\n=== Evaluation on {args.split} split ===")
    accum.print_table()


if __name__ == "__main__":
    main()
