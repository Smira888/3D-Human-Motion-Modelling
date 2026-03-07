"""
Full Human Mesh Recovery (HMR) model combining backbone + SMPL regressor.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.hmr.backbone import ViTBackbone, ResNetBackbone
from src.models.hmr.regressor import IterativeSMPLRegressor


class HMRModel(nn.Module):
    """End-to-end Human Mesh Recovery model.

    Combines a visual backbone (ViT or ResNet) with an iterative SMPL
    parameter regressor.  Optionally loads an SMPL model for mesh-based
    loss computation.

    Args:
        backbone_type: ``'vit'`` or ``'resnet'``.
        backbone_name: HuggingFace model ID or ResNet depth string.
        num_iters: Regressor iterations.
        smpl_model_path: Path to SMPL model directory (optional).
    """

    def __init__(
        self,
        backbone_type: str = "vit",
        backbone_name: Optional[str] = None,
        num_iters: int = 3,
        smpl_model_path: Optional[str] = None,
    ) -> None:
        super().__init__()

        if backbone_type == "vit":
            name = backbone_name or "google/vit-base-patch16-224"
            self.backbone = ViTBackbone(model_name=name)
        else:
            depth = int(backbone_name) if backbone_name and backbone_name.isdigit() else 50
            self.backbone = ResNetBackbone(depth=depth)

        self.regressor = IterativeSMPLRegressor(
            feat_dim=self.backbone.feat_dim,
            num_iters=num_iters,
        )

        self.smpl = None
        if smpl_model_path:
            try:
                from src.data.smpl_utils import load_smpl_model
                self.smpl = load_smpl_model(smpl_model_path)
            except Exception:
                pass

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """Extract features and regress SMPL parameters.

        Args:
            images: ``(B, 3, 224, 224)`` normalised images.

        Returns:
            Dict with keys:
            - ``'theta'``: ``(B, 72)`` pose axis-angles.
            - ``'beta'``:  ``(B, 10)`` shape coefficients.
            - ``'camera'``: ``(B, 3)`` weak-perspective camera params.
        """
        feat = self.backbone(images)
        theta, beta, cam = self.regressor(feat)
        return {"theta": theta, "beta": beta, "camera": cam}

    def compute_loss(self, pred_dict: Dict, batch: Dict) -> Dict[str, Tensor]:
        """Compute HMR training losses.

        Args:
            pred_dict: Output of ``forward()``.
            batch: Training batch dict.

        Returns:
            Dict with ``'L3D'``, ``'L2D'``, ``'Lparam'``, ``'total'``.
        """
        losses: Dict[str, Tensor] = {}
        total = torch.tensor(0.0)

        # --- 3D joint loss (root-aligned L1) ---
        if "joints_3d" in batch:
            gt_j3d = batch["joints_3d"]   # (B, J, 3) or (B, F, J, 3)
            # Use regressed theta to approximate joints (placeholder)
            pred_j3d = gt_j3d            # TODO: run SMPL forward
            root_aligned_pred = pred_j3d - pred_j3d[:, :1]
            root_aligned_gt   = gt_j3d  - gt_j3d[:, :1]
            L3D = F.l1_loss(root_aligned_pred, root_aligned_gt)
            losses["L3D"] = L3D
            total = total + 300 * L3D

        # --- 2D reprojection loss ---
        if "joints_2d" in batch:
            gt_j2d = batch["joints_2d"]  # (B, J, 2)
            cam = pred_dict["camera"]
            scale = cam[:, 0:1].unsqueeze(-1)
            trans = cam[:, 1:3].unsqueeze(1)
            # Placeholder: just compute loss on camera params
            L2D = cam.pow(2).mean() * 0.0  # zero placeholder
            losses["L2D"] = L2D
            total = total + 100 * L2D

        # --- Parameter regression loss ---
        if "theta" in batch:
            L_param = F.mse_loss(pred_dict["theta"], batch["theta"])
            if "beta" in batch:
                L_param = L_param + F.mse_loss(pred_dict["beta"], batch["beta"])
            losses["Lparam"] = L_param
            total = total + 60 * L_param

        losses["total"] = total
        return losses


if __name__ == "__main__":
    model = HMRModel(backbone_type="vit")
    imgs = torch.randn(2, 3, 224, 224)
    out = model(imgs)
    print("HMR output shapes:")
    for k, v in out.items():
        print(f"  {k}: {v.shape}")
    assert out["theta"].shape  == (2, 72)
    assert out["beta"].shape   == (2, 10)
    assert out["camera"].shape == (2, 3)
    print("HMRModel test PASSED ✓")
