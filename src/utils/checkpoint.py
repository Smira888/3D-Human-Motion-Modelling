"""
Checkpoint utilities for MotionPlex.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimiser=None,
    scheduler=None,
    epoch: int = 0,
    metrics: Optional[Dict] = None,
    cfg_dict: Optional[Dict] = None,
) -> None:
    """Save a full training checkpoint.

    Persists model weights, optimiser and scheduler states, epoch number,
    and metrics to *path*.  Also updates a JSON log file in the same directory.

    Args:
        path:       Full ``.pt`` checkpoint file path.
        model:      The model to save.
        optimiser:  Optimiser (optional).
        scheduler:  LR scheduler (optional).
        epoch:      Current training epoch.
        metrics:    Dict of validation metrics (optional).
        cfg_dict:   Serialisable config dict (optional).
    """
    payload: Dict[str, Any] = {
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "metrics":     metrics or {},
        "cfg":         cfg_dict or {},
    }
    if optimiser is not None:
        payload["opt_state"] = optimiser.state_dict()
    if scheduler is not None:
        payload["sched_state"] = scheduler.state_dict()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)

    # Append to JSON log
    ckpt_dir = os.path.dirname(os.path.abspath(path))
    log_path = os.path.join(ckpt_dir, "checkpoint_log.json")
    log: list = []
    if os.path.isfile(log_path):
        with open(log_path) as f:
            log = json.load(f)
    log.append({"epoch": epoch, "path": path, **(metrics or {})})
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)


def load_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    optimiser=None,
    scheduler=None,
) -> Dict:
    """Load a checkpoint from disk, optionally restoring model/optimiser state.

    Args:
        path:      Checkpoint ``.pt`` file path.
        model:     If provided, model weights are restored.
        optimiser: If provided, optimiser state is restored.
        scheduler: If provided, scheduler state is restored.

    Returns:
        The full checkpoint dict.
    """
    payload = torch.load(path, map_location="cpu")

    if model is not None and "model_state" in payload:
        model.load_state_dict(payload["model_state"])
    if optimiser is not None and "opt_state" in payload:
        optimiser.load_state_dict(payload["opt_state"])
    if scheduler is not None and "sched_state" in payload:
        scheduler.load_state_dict(payload["sched_state"])

    return payload


def find_best_checkpoint(
    ckpt_dir: str,
    metric: str = "mpjpe",
    mode: str = "min",
) -> Optional[str]:
    """Find the best checkpoint in *ckpt_dir* by reading the JSON log.

    Args:
        ckpt_dir: Directory containing ``checkpoint_log.json``.
        metric:   Metric name to optimise.
        mode:     ``'min'`` (lower is better) or ``'max'``.

    Returns:
        Path to the best checkpoint, or ``None`` if log is missing.
    """
    log_path = os.path.join(ckpt_dir, "checkpoint_log.json")
    if not os.path.isfile(log_path):
        return None

    with open(log_path) as f:
        log = json.load(f)

    valid = [e for e in log if metric in e]
    if not valid:
        return None

    best = min(valid, key=lambda e: e[metric]) if mode == "min" \
        else max(valid, key=lambda e: e[metric])
    return best.get("path")
