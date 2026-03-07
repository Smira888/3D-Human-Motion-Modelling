"""
Iterative SMPL parameter regressor for Human Mesh Recovery.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class IterativeSMPLRegressor(nn.Module):
    """Iteratively regresses SMPL pose, shape, and camera parameters.

    Starting from mean pose parameters, the regressor refines predictions
    over ``num_iters`` iterations by conditioning on image features.

    Args:
        feat_dim: Input feature dimension from backbone.
        num_iters: Number of iterative refinement steps.
        n_pose: SMPL pose parameters (default 72 = 24 joints × 3).
        n_shape: SMPL shape parameters.
        n_cam: Weak-perspective camera parameters (scale + 2D translation).
    """

    def __init__(
        self,
        feat_dim: int = 768,
        num_iters: int = 3,
        n_pose: int = 72,
        n_shape: int = 10,
        n_cam: int = 3,
    ) -> None:
        super().__init__()
        self.num_iters = num_iters
        param_dim = n_pose + n_shape + n_cam   # 85
        self.param_dim = param_dim
        self.n_pose  = n_pose
        self.n_shape = n_shape
        self.n_cam   = n_cam

        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + param_dim, 1024),
            nn.Dropout(0.5),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, param_dim),
        )

        # Initialise output layer to zero (identity-like initialisation)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # Mean parameters buffer (pose≈0, shape≈0, cam=(1,0,0))
        mean = torch.zeros(1, param_dim)
        mean[0, n_pose + n_shape]     = 1.0   # scale
        self.register_buffer("mean_params", mean)

    def forward(self, feat: Tensor) -> tuple:
        """Iteratively regress SMPL parameters.

        Args:
            feat: Image feature vector ``(B, feat_dim)``.

        Returns:
            Tuple of ``(theta, beta, cam)`` tensors:
            - ``theta``: ``(B, n_pose)`` pose axis-angles.
            - ``beta``:  ``(B, n_shape)`` shape coefficients.
            - ``cam``:   ``(B, n_cam)`` camera parameters.
        """
        B = feat.shape[0]
        params = self.mean_params.expand(B, -1).clone()

        for _ in range(self.num_iters):
            delta = self.mlp(torch.cat([feat, params], dim=-1))
            params = params + delta

        theta = params[:, : self.n_pose]
        beta  = params[:, self.n_pose : self.n_pose + self.n_shape]
        cam   = params[:, self.n_pose + self.n_shape :]
        return theta, beta, cam
