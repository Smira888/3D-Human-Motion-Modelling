"""
Combined loss functions for MotionPlex training.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def mpjpe(pred_joints: Tensor, gt_joints: Tensor) -> Tensor:
    """Mean Per-Joint Position Error after root alignment.

    Args:
        pred_joints: ``(B, J, 3)`` predicted joint positions.
        gt_joints:   ``(B, J, 3)`` ground-truth joint positions.

    Returns:
        Scalar MPJPE in millimetres (assuming input in metres → ×1000).
    """
    pred_ra = pred_joints - pred_joints[:, :1, :]
    gt_ra   = gt_joints   - gt_joints[:, :1, :]
    err = (pred_ra - gt_ra).pow(2).sum(-1).sqrt()  # (B, J)
    return err.mean() * 1000.0


def pa_mpjpe(pred_joints: Tensor, gt_joints: Tensor) -> Tensor:
    """Procrustes-Aligned MPJPE.

    Aligns each prediction to its ground-truth via SVD optimal rotation,
    then computes MPJPE.

    Args:
        pred_joints: ``(B, J, 3)``.
        gt_joints:   ``(B, J, 3)``.

    Returns:
        Scalar PA-MPJPE in mm.
    """
    B, J, _ = pred_joints.shape
    pred_ra = pred_joints - pred_joints.mean(dim=1, keepdim=True)
    gt_ra   = gt_joints   - gt_joints.mean(dim=1, keepdim=True)

    errors = []
    for b in range(B):
        A = pred_ra[b]   # (J, 3)
        B_ = gt_ra[b]    # (J, 3)
        H   = A.T @ B_   # (3, 3)
        U, S, Vh = torch.linalg.svd(H)
        R = Vh.T @ U.T
        if torch.det(R) < 0:
            Vh[-1, :] *= -1
            R = Vh.T @ U.T
        A_aligned = A @ R.T
        err = (A_aligned - B_).pow(2).sum(-1).sqrt().mean()
        errors.append(err)

    return torch.stack(errors).mean() * 1000.0


def mpve(pred_verts: Tensor, gt_verts: Tensor) -> Tensor:
    """Mean Per-Vertex Error.

    Args:
        pred_verts: ``(B, V, 3)`` predicted vertices.
        gt_verts:   ``(B, V, 3)`` ground-truth vertices.

    Returns:
        Scalar MPVE in mm.
    """
    pred_ra = pred_verts - pred_verts[:, :1, :]
    gt_ra   = gt_verts   - gt_verts[:, :1, :]
    err = (pred_ra - gt_ra).pow(2).sum(-1).sqrt()
    return err.mean() * 1000.0


def motionplex_total_loss(
    pred:        Tensor,
    target:      Tensor,
    physics_mlp: Optional[object] = None,
    epoch:       int = 0,
    cfg=None,
) -> Dict[str, Tensor]:
    """Assemble all MotionPlex training loss components.

    Args:
        pred:        ``(B, F, J, C)`` predictions.
        target:      ``(B, F, J, C)`` ground truth.
        physics_mlp: Optional ``PhysicsPriorMLP``.
        epoch:       Current epoch.
        cfg:         OmegaConf config (for weights + warmup).

    Returns:
        Dict with keys ``'pos'``, ``'total'``, and optional PCVAL keys.
    """
    pos = F.l1_loss(pred, target)
    total = pos
    result: Dict[str, Tensor] = {"pos": pos}

    if cfg is not None and cfg.innovations.pcval.enabled:
        warmup = cfg.training.pcval_warmup_epoch
        if epoch >= warmup:
            from src.innovations.pcval import pcval_loss
            pcval = pcval_loss(
                pred, target,
                physics_mlp=physics_mlp,
                lv=cfg.innovations.pcval.lambda_v,
                la=cfg.innovations.pcval.lambda_a,
                lb=cfg.innovations.pcval.lambda_b,
            )
            total = total + pcval["total"]
            result["pcval_vel"]  = pcval["vel"]
            result["pcval_acc"]  = pcval["acc"]
            result["pcval_bone"] = pcval["bone"]

    result["total"] = total
    return result
