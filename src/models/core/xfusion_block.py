"""
X-Fusion Block: Spatio-Temporal Self-Attention + Skeleton Graph Conv + Temporal SSM.

These components form the building blocks of the dual-branch in-context
learning network at the core of MotionPlex.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# SpatioTemporalSelfAttention
# ---------------------------------------------------------------------------

class SpatioTemporalSelfAttention(nn.Module):
    """Interleaved spatial (joint) and temporal (frame) multi-head attention.

    For each input ``(B, F, J, d)``:
    - Spatial attention is applied per frame across J joints.
    - Temporal attention is applied per joint across F frames.
    Both use residual connections and LayerNorm.

    Args:
        d_model: Feature dimension per token.
        nhead: Number of attention heads.
        dropout: Dropout rate.
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.spatial_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.temporal_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_t = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H: Tensor) -> Tensor:
        """Apply spatial then temporal attention with residuals.

        Args:
            H: Input tensor ``(B, F, J, d)``.

        Returns:
            Output tensor ``(B, F, J, d)``.
        """
        B, F_len, J, d = H.shape

        # --- Spatial attention: per frame, across J joints ---
        H_s = H.reshape(B * F_len, J, d)  # (B*F, J, d)
        out_s, _ = self.spatial_attn(H_s, H_s, H_s)
        H = self.norm_s(H + self.dropout(out_s).reshape(B, F_len, J, d))

        # --- Temporal attention: per joint, across F frames ---
        H_t = H.permute(0, 2, 1, 3).reshape(B * J, F_len, d)  # (B*J, F, d)
        out_t, _ = self.temporal_attn(H_t, H_t, H_t)
        H = self.norm_t(
            H + self.dropout(out_t).reshape(B, J, F_len, d).permute(0, 2, 1, 3)
        )

        return H


# ---------------------------------------------------------------------------
# SkeletonGraphConv
# ---------------------------------------------------------------------------

class SkeletonGraphConv(nn.Module):
    """Graph convolution on the SMPL skeleton adjacency structure.

    Computes ``H_out = A @ H_flat`` then applies a learned linear projection,
    where A is the normalised skeleton adjacency matrix.

    Args:
        d_model: Feature dimension.
        adj: ``(J, J)`` normalised adjacency matrix.
    """

    def __init__(self, d_model: int, adj: Tensor) -> None:
        super().__init__()
        self.register_buffer("adj", adj)
        self.W = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: Tensor) -> Tensor:
        """Graph convolution across joints (within each frame).

        Args:
            H: Input ``(B, F, J, d)``.

        Returns:
            Output ``(B, F, J, d)``.
        """
        B, F_len, J, d = H.shape
        # Apply adj for each frame: (B*F, J, d) @ (J, J)^T  → (B*F, J, d)
        H_flat = H.reshape(B * F_len, J, d)
        out = torch.bmm(
            self.adj.unsqueeze(0).expand(B * F_len, -1, -1),
            H_flat,
        )  # (B*F, J, d)
        out = self.W(out)  # learned projection
        out = out.reshape(B, F_len, J, d)
        return self.norm(H + out)


# ---------------------------------------------------------------------------
# TemporalSSM
# ---------------------------------------------------------------------------

class TemporalSSM(nn.Module):
    """Simplified causal State-Space Model applied along the temporal axis.

    Computes a recurrent hidden state:
        h_t = clamp(decay) * h_{t-1} + proj_in(x_t)
    then projects back:
        out_t = proj_out(h_t)

    The decay is a learnable scalar, clamped to [0.5, 0.99].

    Args:
        d_model: Feature dimension.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj_in  = nn.Linear(d_model, d_model)
        self.proj_out = nn.Linear(d_model, d_model)
        self.log_decay = nn.Parameter(torch.log(torch.tensor(0.9)))
        self.norm = nn.LayerNorm(d_model)

    @property
    def decay(self) -> Tensor:
        return self.log_decay.exp().clamp(0.5, 0.99)

    def forward(self, H: Tensor) -> Tensor:
        """Run the SSM recurrently along the F axis.

        Args:
            H: Input ``(B, F, J, d)``.

        Returns:
            Output ``(B, F, J, d)``.
        """
        B, F_len, J, d = H.shape
        decay = self.decay

        hidden = torch.zeros(B * J, d, device=H.device, dtype=H.dtype)
        outs = []

        # Process F steps
        for t in range(F_len):
            x_t = H[:, t, :, :]                          # (B, J, d)
            x_flat = x_t.reshape(B * J, d)
            hidden = decay * hidden + self.proj_in(x_flat)
            out_t = self.proj_out(hidden)
            outs.append(out_t.reshape(B, J, d))

        out_seq = torch.stack(outs, dim=1)  # (B, F, J, d)
        return self.norm(H + out_seq)


# ---------------------------------------------------------------------------
# XFusionBlock
# ---------------------------------------------------------------------------

class XFusionBlock(nn.Module):
    """X-Fusion block combining attention, graph conv, and SSM branches.

    Three parallel branches process the input:
    1. ``SpatioTemporalSelfAttention``
    2. ``SkeletonGraphConv``
    3. ``TemporalSSM``

    A learned 3-way cross-level gating mechanism selects the contribution
    of each branch per position.

    Args:
        d_model: Feature dimension.
        adj: ``(J, J)`` adjacency matrix.
        dropout: Dropout rate.
    """

    def __init__(self, d_model: int, adj: Tensor, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn  = SpatioTemporalSelfAttention(d_model, nhead=max(1, d_model // 32), dropout=dropout)
        self.graph = SkeletonGraphConv(d_model, adj)
        self.ssm   = TemporalSSM(d_model)

        # Cross-level gate: 3*d → 3 gate logits
        self.W_compress = nn.Linear(3 * d_model, 3, bias=True)
        nn.init.zeros_(self.W_compress.weight)
        nn.init.constant_(self.W_compress.bias, 1.0 / 3.0)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: Tensor) -> Tensor:
        """Compute fused output with learned cross-branch gating.

        Args:
            H: Input ``(B, F, J, d)``.

        Returns:
            Gated output ``(B, F, J, d)`` with residual + LayerNorm.
        """
        Y1 = self.attn(H)
        Y2 = self.graph(H)
        Y3 = self.ssm(H)

        Y_cat = torch.cat([Y1, Y2, Y3], dim=-1)  # (B, F, J, 3d)
        scores = self.W_compress(Y_cat)            # (B, F, J, 3)
        alpha  = F.softmax(scores, dim=-1)

        Z = (
            alpha[..., 0:1] * Y1
            + alpha[..., 1:2] * Y2
            + alpha[..., 2:3] * Y3
        )
        return self.norm(Z + H)
