"""
C1 — Multi-Anchor Soft Blending (MASB) for MotionPlex.

Blends the top-K most similar prompt anchors (instead of a single anchor)
using temperature-scaled softmax weights, providing richer conditioning
context for the dual-branch XFusion network.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiAnchorSoftBlending(nn.Module):
    """Blend the top-K nearest anchors with learnable temperature.

    Given a query motion and a bank of anchor (input, target) pairs,
    this module:
    1. Computes geometric similarity scores (HiC SIM function).
    2. Selects the top-Kr most similar anchors.
    3. Computes softmax-weighted blend using a learnable temperature τ.
    4. Returns blended input, target, and soft anchor embeddings.

    Args:
        Kr: Number of top anchors to blend.
        tau_init: Initial temperature value (positive float).
    """

    def __init__(self, Kr: int = 5, tau_init: float = 1.0) -> None:
        super().__init__()
        self.Kr = Kr
        self.log_tau = nn.Parameter(torch.tensor(float(tau_init)).log())

    @property
    def tau(self) -> Tensor:
        """Learnable temperature, clamped to (0.01, 10.0)."""
        return self.log_tau.exp().clamp(min=0.01, max=10.0)

    # ------------------------------------------------------------------
    def _sim(self, query: Tensor, anchor: Tensor) -> float:
        """HiC similarity: -(mean L2 distance per frame per joint)."""
        from src.sampling.sps import compute_similarity
        return compute_similarity(query, anchor)

    def forward(
        self,
        query_input: Tensor,
        anchor_inputs: List[Tensor],
        anchor_targets: List[Tensor],
        soft_anchor_bank: nn.Module,
        anchor_indices: List[int],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute the blended prompt as a weighted combination of top-Kr anchors.

        Args:
            query_input: ``(F, J, C)`` observed query motion.
            anchor_inputs: List of N ``(F, J, C)`` anchor input tensors.
            anchor_targets: List of N ``(F, J, C)`` anchor target tensors.
            soft_anchor_bank: ``SoftAnchorBank`` module for soft embeddings.
            anchor_indices: Global indices for each anchor in the bank.

        Returns:
            Tuple ``(blended_input, blended_target, blended_soft_anchor)``
            with shapes ``(F, J, C)``, ``(F, J, C)``, ``(F, J, H)``.
        """
        N = len(anchor_inputs)
        Kr = min(self.Kr, N)

        # 1. Compute similarity scores
        sims = torch.tensor(
            [self._sim(query_input, anchor_inputs[k]) for k in range(N)],
            dtype=torch.float32,
        )

        # 2. Top-Kr
        topk_vals, topk_idxs = torch.topk(sims, Kr)

        # 3. Softmax with temperature
        alphas = F.softmax(topk_vals / self.tau, dim=0)  # (Kr,)

        # 4. Weighted sum
        blended_input  = torch.zeros_like(anchor_inputs[0])
        blended_target = torch.zeros_like(anchor_targets[0])
        blended_soft   = None

        for rank, k in enumerate(topk_idxs.tolist()):
            w = alphas[rank]
            blended_input  = blended_input  + w * anchor_inputs[k]
            blended_target = blended_target + w * anchor_targets[k]
            soft = soft_anchor_bank.forward(anchor_indices[k])  # (F, J, H)
            blended_soft = soft * w if blended_soft is None else blended_soft + w * soft

        return blended_input, blended_target, blended_soft

    # ------------------------------------------------------------------
    def retrieve_single(
        self,
        query: Tensor,
        anchor_inputs: List[Tensor],
        anchor_targets: List[Tensor],
        soft_anchor_bank: nn.Module,
        anchor_indices: List[int],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Retrieve a single nearest-neighbour anchor (Kr=1 mode).

        Args:
            query: ``(F, J, C)`` query motion.
            anchor_inputs: List of N ``(F, J, C)`` anchors.
            anchor_targets: List of N ``(F, J, C)`` targets.
            soft_anchor_bank: Bank of soft learnable anchors.
            anchor_indices: Global indices into the bank.

        Returns:
            ``(P_in, P_gt, U_star)`` — nearest anchor triplet.
        """
        N = len(anchor_inputs)
        sims = [self._sim(query, anchor_inputs[k]) for k in range(N)]
        best = int(torch.tensor(sims).argmax().item())
        soft = soft_anchor_bank.forward(anchor_indices[best])
        return anchor_inputs[best], anchor_targets[best], soft

    def extra_repr(self) -> str:
        return f"Kr={self.Kr}, tau={self.tau.item():.3f}"


# ---------------------------------------------------------------------------
# Unit test
# ---------------------------------------------------------------------------

def test_masb() -> None:
    """Quick unit test for MultiAnchorSoftBlending."""
    masb = MultiAnchorSoftBlending(Kr=3)
    query   = torch.randn(16, 24, 3)
    anchors = [torch.randn(16, 24, 3) for _ in range(10)]
    targets = [torch.randn(16, 24, 3) for _ in range(10)]

    class MockBank:
        def forward(self, idx: int) -> Tensor:
            return torch.randn(16, 24, 128)

    b_in, b_tgt, b_soft = masb(query, anchors, targets, MockBank(), list(range(10)))
    assert b_in.shape == (16, 24, 3), f"Expected (16,24,3), got {b_in.shape}"
    assert b_tgt.shape == (16, 24, 3), f"Expected (16,24,3), got {b_tgt.shape}"
    assert b_soft.shape == (16, 24, 128), f"Expected (16,24,128), got {b_soft.shape}"
    print("MASB test PASSED ✓")


if __name__ == "__main__":
    test_masb()
