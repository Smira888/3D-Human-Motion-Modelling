"""
Max-Min Similarity Prompt Sampling (SPS) for MotionPlex.

Implements Algorithm 1 from the HiC paper: iteratively selects maximally
diverse motion anchors from a dataset using a similarity-based max-min
criterion.  Also provides the learnable SoftAnchorBank.
"""

from __future__ import annotations

import os
import pickle
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# 1. compute_similarity
# ---------------------------------------------------------------------------

def compute_similarity(Xi: Tensor, Xk: Tensor) -> float:
    """Compute the HiC similarity score between two motion sequences.

    SIM(Xi, Xk) = -(1 / (F*J)) * Σ_{f,j} ||Xi[f,j] - Xk[f,j]||₂

    A higher (less negative) value indicates greater similarity.

    Args:
        Xi: Motion tensor of shape ``(F, J, C)``.
        Xk: Motion tensor of shape ``(F, J, C)``.

    Returns:
        Scalar similarity score (float, ≤ 0).
    """
    F, J, C = Xi.shape
    diff = (Xi - Xk).pow(2).sum(-1).sqrt()  # (F, J)
    return -(diff.sum() / (F * J)).item()


# ---------------------------------------------------------------------------
# 2. build_relative_similarity_space
# ---------------------------------------------------------------------------

def build_relative_similarity_space(
    sequences: List[Tensor],
    t_body: Optional[Tensor] = None,
) -> Tensor:
    """Project sequences to 2-D via PCA of their similarity to T-pose.

    Args:
        sequences: List of N tensors each of shape ``(F, J, C)``.
        t_body: Canonical T-pose (zeros). If None, uses ``torch.zeros_like``.

    Returns:
        Tensor of shape ``(N, 2)`` with 2D PCA coordinates.
    """
    from sklearn.decomposition import PCA  # type: ignore

    if t_body is None:
        t_body = torch.zeros_like(sequences[0])

    N = len(sequences)
    # Feature: similarity of each sequence to every other (or just t_body)
    # Use pairwise similarity as feature matrix for PCA
    feats = torch.zeros(N, N)
    for i in range(N):
        for j in range(N):
            feats[i, j] = compute_similarity(sequences[i], sequences[j])

    feats_np = feats.numpy()
    pca = PCA(n_components=min(2, N, feats_np.shape[1]))
    coords = pca.fit_transform(feats_np)  # (N, 2)
    return torch.from_numpy(coords.astype(np.float32))


# ---------------------------------------------------------------------------
# 3. max_min_similarity_sps
# ---------------------------------------------------------------------------

def max_min_similarity_sps(
    sequences: List[Tensor],
    K: int = 800,
    verbose: bool = True,
    resume_checkpoint: str = "sps_checkpoint.pkl",
) -> Tuple[List[int], List[Tensor]]:
    """Algorithm 1: Max-Min Similarity Prompt Sampling.

    Selects K maximally diverse anchors from *sequences* starting from
    the T-pose (all-zero anchor).  At each step, the next anchor is the
    sequence that has the **maximum** similarity to the **least similar**
    existing anchor.

    Args:
        sequences: Dataset pool — list of N tensors each ``(F, J, C)``.
        K: Target number of anchors.
        verbose: Print progress every 100 anchors.
        resume_checkpoint: Path to save/load intermediate state.

    Returns:
        Tuple of ``(anchor_indices, anchor_data)``:
        - ``anchor_indices``: List of K integer indices into *sequences*.
        - ``anchor_data``: List of K tensors, each ``(F, J, C)``.
    """
    N = len(sequences)
    K = min(K, N)

    # Try to resume from checkpoint
    anchor_indices: List[int] = []
    if os.path.isfile(resume_checkpoint):
        try:
            with open(resume_checkpoint, "rb") as f:
                ckpt = pickle.load(f)
            anchor_indices = ckpt.get("anchor_indices", [])
            if verbose:
                print(f"[SPS] Resumed from checkpoint with {len(anchor_indices)} anchors.")
        except Exception:
            anchor_indices = []

    # T-pose (all zeros) is always the first anchor
    if len(sequences) > 0:
        F, J, C = sequences[0].shape
    else:
        return [], []

    t_body = torch.zeros(F, J, C)

    # min_sim[n] = min similarity of sequence n to any anchor chosen so far
    min_sim = torch.full((N,), float("-inf"))

    # Initialise min_sim using t_body
    for n in range(N):
        min_sim[n] = compute_similarity(sequences[n], t_body)

    # If resuming, update min_sim with already-chosen anchors
    selected_set = set(anchor_indices)
    for idx in anchor_indices:
        for n in range(N):
            if n in selected_set:
                continue
            sim = compute_similarity(sequences[n], sequences[idx])
            if sim > min_sim[n]:
                min_sim[n] = sim

    while len(anchor_indices) < K:
        # Pick the sequence with the maximum min-sim (most diverse)
        for idx in anchor_indices:
            min_sim[idx] = float("-inf")  # exclude already selected

        best_n = int(min_sim.argmax().item())
        anchor_indices.append(best_n)
        selected_set.add(best_n)

        # Update min_sim
        new_anchor = sequences[best_n]
        for n in range(N):
            if n in selected_set:
                continue
            sim = compute_similarity(sequences[n], new_anchor)
            if sim > min_sim[n]:
                min_sim[n] = sim

        k = len(anchor_indices)
        if verbose and k % 100 == 0:
            print(f"[SPS] Selected {k}/{K} anchors ...")

        # Checkpoint every 200 anchors
        if k % 200 == 0:
            with open(resume_checkpoint, "wb") as f:
                pickle.dump({"anchor_indices": anchor_indices}, f)

    anchor_data = [sequences[i] for i in anchor_indices]
    return anchor_indices, anchor_data


# ---------------------------------------------------------------------------
# 4. load_or_compute_sps
# ---------------------------------------------------------------------------

def load_or_compute_sps(
    sequences: List[Tensor],
    K: int = 800,
    cache_path: str = "data/sps_anchors.pkl",
) -> Tuple[List[int], List[Tensor]]:
    """Load cached SPS anchors or compute and cache them.

    Args:
        sequences: Full dataset pool of motion tensors.
        K: Number of target anchors.
        cache_path: Path to save/load the computed anchors.

    Returns:
        ``(anchor_indices, anchor_data)`` as returned by SPS.
    """
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        print(f"[SPS] Loaded {len(data['anchor_indices'])} anchors from {cache_path}")
        return data["anchor_indices"], data["anchor_data"]

    print("[SPS] Computing anchors from scratch ...")
    anchor_indices, anchor_data = max_min_similarity_sps(sequences, K=K)

    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"anchor_indices": anchor_indices, "anchor_data": anchor_data}, f)
    print(f"[SPS] Saved anchors to {cache_path}")

    return anchor_indices, anchor_data


# ---------------------------------------------------------------------------
# 5. SoftAnchorBank
# ---------------------------------------------------------------------------

class SoftAnchorBank(nn.Module):
    """Learnable bank of soft anchors for in-context conditioning.

    Each anchor k is parameterised as the outer product:
        U_k = W1_k ⊗ W2_k → shape (F, J, H)

    where W1_k has shape (F, J, 1) and W2_k has shape (1, 1, H).

    Args:
        K: Number of anchors.
        F: Number of frames per anchor.
        J: Number of joints per anchor.
        H: Hidden/embedding dimension.
    """

    def __init__(self, K: int, F: int, J: int, H: int) -> None:
        super().__init__()
        self.K = K
        self.F = F
        self.J = J
        self.H = H

        # W1: (K, F, J, 1), W2: (K, 1, 1, H)
        self.W1 = nn.Parameter(torch.randn(K, F, J, 1) * 0.01)
        self.W2 = nn.Parameter(torch.randn(K, 1, 1, H) * 0.01)

    def forward(self, anchor_idx: int) -> Tensor:
        """Return the soft anchor for a given index.

        Args:
            anchor_idx: Integer index in ``[0, K)``.

        Returns:
            Learnable anchor of shape ``(F, J, H)``.
        """
        # Outer product broadcasting
        return (self.W1[anchor_idx] * self.W2[anchor_idx]).squeeze(0)  # (F, J, H)


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    N = 100
    F, J, C = 16, 24, 3
    sequences = [torch.randn(F, J, C) for _ in range(N)]

    print("Running SPS on 100 random sequences with K=10 ...")
    anchor_idx, anchor_data = max_min_similarity_sps(sequences, K=10, verbose=True)
    print(f"Selected anchor indices: {anchor_idx}")
    assert len(anchor_idx) == 10, "Expected 10 anchors"
    assert len(set(anchor_idx)) == 10, "Anchors must be unique"

    print("\nTesting SoftAnchorBank ...")
    bank = SoftAnchorBank(K=10, F=F, J=J, H=128)
    out = bank.forward(0)
    assert out.shape == (F, J, 128), f"Expected ({F},{J},128), got {out.shape}"
    print(f"SoftAnchorBank output shape: {out.shape}")

    print("\nSPS tests PASSED ✓")
