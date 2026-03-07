"""
Evaluation metrics for MotionPlex.

Implements MPJPE, PA-MPJPE, MPVE, bone variance, velocity jitter,
and an EvaluationAccumulator for epoch-level metric tracking.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Helper: root alignment
# ---------------------------------------------------------------------------

def root_align(joints: Tensor) -> Tensor:
    """Subtract the root joint position from all joints.

    Args:
        joints: ``(B, J, 3)`` or ``(B, F, J, 3)``.

    Returns:
        Root-aligned tensor of the same shape.
    """
    if joints.dim() == 3:
        return joints - joints[:, :1, :]       # (B, J, 3)
    elif joints.dim() == 4:
        return joints - joints[:, :, :1, :]    # (B, F, J, 3)
    return joints


# ---------------------------------------------------------------------------
# 2. MPJPE
# ---------------------------------------------------------------------------

def mpjpe(pred: Tensor, gt: Tensor) -> float:
    """Mean Per-Joint Position Error (millimetres).

    Args:
        pred: ``(B, J, 3)`` after root alignment.
        gt:   ``(B, J, 3)`` after root alignment.

    Returns:
        MPJPE in mm (float).
    """
    pred_ra = root_align(pred)
    gt_ra   = root_align(gt)
    err = (pred_ra - gt_ra).pow(2).sum(-1).sqrt()   # (B, J)
    return (err.mean() * 1000.0).item()


# ---------------------------------------------------------------------------
# 3. PA-MPJPE
# ---------------------------------------------------------------------------

def pa_mpjpe(pred: Tensor, gt: Tensor) -> float:
    """Procrustes-Aligned MPJPE (millimetres).

    Applies optimal rotation / scale / translation alignment per sample.

    Args:
        pred: ``(B, J, 3)``.
        gt:   ``(B, J, 3)``.

    Returns:
        PA-MPJPE in mm (float).
    """
    B = pred.shape[0]
    pred_c = pred - pred.mean(dim=1, keepdim=True)
    gt_c   = gt   - gt.mean(dim=1, keepdim=True)

    errors = []
    for b in range(B):
        A = pred_c[b]   # (J, 3)
        B_ = gt_c[b]    # (J, 3)
        H  = A.T @ B_   # (3, 3)
        try:
            U, S, Vh = torch.linalg.svd(H)
        except Exception:
            errors.append((A - B_).pow(2).sum(-1).sqrt().mean().item())
            continue
        R = Vh.T @ U.T
        # Handle reflection
        if torch.det(R) < 0:
            Vh_neg = Vh.clone()
            Vh_neg[-1, :] *= -1
            R = Vh_neg.T @ U.T
        A_aligned = A @ R.T
        err = (A_aligned - B_).pow(2).sum(-1).sqrt().mean().item()
        errors.append(err)

    return float(np.mean(errors)) * 1000.0


# ---------------------------------------------------------------------------
# 4. MPVE
# ---------------------------------------------------------------------------

def mpve(pred_verts: Tensor, gt_verts: Tensor) -> float:
    """Mean Per-Vertex Error (millimetres).

    Args:
        pred_verts: ``(B, V, 3)``.
        gt_verts:   ``(B, V, 3)``.

    Returns:
        MPVE in mm (float).
    """
    pred_ra = pred_verts - pred_verts[:, :1, :]
    gt_ra   = gt_verts   - gt_verts[:, :1, :]
    err = (pred_ra - gt_ra).pow(2).sum(-1).sqrt()
    return (err.mean() * 1000.0).item()


# ---------------------------------------------------------------------------
# 5. Bone variance
# ---------------------------------------------------------------------------

def bone_variance(pred: Tensor, edges: Optional[List] = None) -> float:
    """Mean variance of bone lengths over time.

    Lower values indicate more physically consistent motion.

    Args:
        pred:  ``(B, F, J, 3)``.
        edges: List of ``(parent, child)`` joint index pairs.
               Defaults to SMPL edges.

    Returns:
        Mean bone-length variance (float).
    """
    if edges is None:
        from src.innovations.pcval import SMPL_EDGES
        edges = SMPL_EDGES
    vars_ = []
    for (i, j) in edges:
        bone = (pred[:, :, i, :] - pred[:, :, j, :]).norm(dim=-1)  # (B, F)
        vars_.append(bone.var(dim=1).mean().item())
    return float(np.mean(vars_)) if vars_ else 0.0


# ---------------------------------------------------------------------------
# 6. Velocity jitter
# ---------------------------------------------------------------------------

def velocity_jitter(pred: Tensor) -> float:
    """Mean L2 norm of the jerk (second derivative of velocity).

    Args:
        pred: ``(B, F, J, 3)``.

    Returns:
        Mean jerk magnitude (float).
    """
    vel   = pred[:, 1:, :, :]  - pred[:, :-1, :, :]     # (B, F-1, J, 3)
    accel = vel[:, 1:, :, :]   - vel[:, :-1, :, :]       # (B, F-2, J, 3)
    jerk  = accel[:, 1:, :, :] - accel[:, :-1, :, :]     # (B, F-3, J, 3)
    return jerk.norm(dim=-1).mean().item()


# ---------------------------------------------------------------------------
# 7. EvaluationAccumulator
# ---------------------------------------------------------------------------

class EvaluationAccumulator:
    """Accumulates per-batch metrics and computes epoch averages.

    Args:
        task_names: List of HiC task names to track.
    """

    def __init__(self, task_names: List[str]) -> None:
        self.task_names = task_names
        self._store: Dict[str, Dict[str, List[float]]] = {
            t: {"mpjpe": [], "pa_mpjpe": []} for t in task_names
        }

    def update(
        self,
        task: str,
        pred: Tensor,
        gt: Tensor,
        beta_pred: Optional[Tensor] = None,
        beta_gt:   Optional[Tensor] = None,
    ) -> None:
        """Add per-batch results for a single task.

        Args:
            task:      HiC task name.
            pred:      ``(B, J, 3)`` or ``(B, F, J, 3)`` predictions.
            gt:        Ground-truth tensor (same shape).
        """
        if task not in self._store:
            self._store[task] = {"mpjpe": [], "pa_mpjpe": []}

        # Collapse temporal dim if present
        if pred.dim() == 4:
            B, F_len, J, C = pred.shape
            pred_j = pred.reshape(B * F_len, J, C)
            gt_j   = gt.reshape(B * F_len, J, C)
        else:
            pred_j = pred
            gt_j   = gt

        self._store[task]["mpjpe"].append(mpjpe(pred_j, gt_j))
        self._store[task]["pa_mpjpe"].append(pa_mpjpe(pred_j, gt_j))

    def summarise(self) -> Dict[str, Dict[str, float]]:
        """Compute mean metrics per task.

        Returns:
            Nested dict ``{task: {metric: mean_value}}``.
        """
        result = {}
        for task, metrics in self._store.items():
            result[task] = {
                k: float(np.mean(v)) if v else float("nan")
                for k, v in metrics.items()
            }
        return result

    def print_table(self) -> None:
        """Print a human-readable ASCII table of results."""
        summary = self.summarise()
        col_w = 12
        header = f"{'Task':<10}" + f"{'MPJPE':>{col_w}}" + f"{'PA-MPJPE':>{col_w}}"
        print("\n" + "=" * len(header))
        print(header)
        print("-" * len(header))
        for task in self.task_names:
            m = summary.get(task, {})
            row = (
                f"{task:<10}"
                f"{m.get('mpjpe', float('nan')):>{col_w}.2f}"
                f"{m.get('pa_mpjpe', float('nan')):>{col_w}.2f}"
            )
            print(row)
        print("=" * len(header))
