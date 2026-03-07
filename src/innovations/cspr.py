"""
C3 — CLIP-Semantic Prompt Retrieval (CSPR) for MotionPlex.

Trains a MotionCLIPEncoder to align motion sequences with natural-language
descriptions in CLIP embedding space.  During inference, retrieved anchors
are weighted by a combination of geometric similarity and semantic similarity.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# MotionCLIPEncoder
# ---------------------------------------------------------------------------

class MotionCLIPEncoder(nn.Module):
    """Encodes a motion sequence into CLIP-compatible embedding space.

    Architecture:
    1. Flatten joints: ``(B, F, J, C)`` → ``(B, F, J*C)``
    2. Temporal average pooling → ``(B, J*C)``
    3. Three-layer MLP with GELU + LayerNorm → ``(B, clip_dim)``
    4. Final LayerNorm

    Args:
        J: Number of SMPL joints.
        C: Spatial channels.
        clip_dim: Output embedding dimension (matches CLIP, default 512).
        hidden: Hidden MLP width.
    """

    def __init__(
        self,
        J: int = 24,
        C: int = 3,
        clip_dim: int = 512,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        in_dim = J * C
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, clip_dim),
        )
        self.out_norm = nn.LayerNorm(clip_dim)

    def forward(self, X: Tensor) -> Tensor:
        """Encode a batch of motion sequences.

        Args:
            X: Motion tensor ``(B, F, J, C)``.

        Returns:
            CLIP-space embeddings ``(B, clip_dim)``.
        """
        B, F, J, C = X.shape
        # Reshape to (B, F, J*C) then pool over time
        flat = X.reshape(B, F, J * C)                     # (B, F, J*C)
        pooled = self.temporal_pool(flat.transpose(1, 2))  # (B, J*C, 1)
        pooled = pooled.squeeze(-1)                         # (B, J*C)
        emb = self.mlp(pooled)                              # (B, clip_dim)
        return self.out_norm(emb)


# ---------------------------------------------------------------------------
# InfoNCE contrastive loss
# ---------------------------------------------------------------------------

def clip_motion_contrastive_loss(
    motion_emb: Tensor,
    text_emb: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    """Symmetric InfoNCE (CLIP-style) loss.

    Both embeddings must already be L2-normalised.

    Args:
        motion_emb: ``(B, D)`` L2-normalised motion embeddings.
        text_emb:   ``(B, D)`` L2-normalised text embeddings.
        temperature: Scaling temperature.

    Returns:
        Scalar contrastive loss.
    """
    logits = (motion_emb @ text_emb.T) / temperature  # (B, B)
    labels = torch.arange(motion_emb.shape[0], device=motion_emb.device)
    loss_m2t = F.cross_entropy(logits, labels)
    loss_t2m = F.cross_entropy(logits.T, labels)
    return (loss_m2t + loss_t2m) / 2.0


# ---------------------------------------------------------------------------
# CSPRTrainer
# ---------------------------------------------------------------------------

class CSPRTrainer:
    """Trains the MotionCLIPEncoder via contrastive learning with frozen CLIP.

    Args:
        motion_enc: ``MotionCLIPEncoder`` to train.
        clip_model_name: HuggingFace model identifier for CLIP.
        device: Compute device.
    """

    def __init__(
        self,
        motion_enc: MotionCLIPEncoder,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
    ) -> None:
        self.motion_enc = motion_enc.to(device)
        self.device = device
        self.clip_model_name = clip_model_name

        try:
            from transformers import CLIPModel, CLIPTokenizer  # type: ignore
            self.clip = CLIPModel.from_pretrained(clip_model_name).to(device)
            self.tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
            # Freeze all CLIP parameters
            for p in self.clip.parameters():
                p.requires_grad_(False)
            self.clip.eval()
            self._clip_available = True
        except Exception as e:
            print(f"[CSPR] CLIP not available: {e}. Text features will be zeros.")
            self.clip = None
            self.tokenizer = None
            self._clip_available = False

    @torch.no_grad()
    def get_text_features(self, texts: List[str]) -> Tensor:
        """Tokenise and encode text descriptions with frozen CLIP.

        Args:
            texts: List of B text strings.

        Returns:
            L2-normalised text embeddings ``(B, clip_dim)``.
        """
        if not self._clip_available or self.clip is None:
            return torch.zeros(len(texts), 512, device=self.device)

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)

        feats = self.clip.get_text_features(**inputs)  # (B, D)
        return F.normalize(feats, dim=-1)

    def train_epoch(
        self,
        dataloader,
        optimiser: torch.optim.Optimizer,
        epoch: int,
    ) -> float:
        """Train one epoch of contrastive learning.

        Args:
            dataloader: Yields batches with ``'input'`` and ``'text_label'``.
            optimiser: Optimiser for motion_enc parameters.
            epoch: Current epoch index (for logging).

        Returns:
            Mean epoch loss (float).
        """
        self.motion_enc.train()
        total_loss = 0.0
        n_valid = 0

        for batch in dataloader:
            motion = batch["input"].to(self.device)       # (B, F, J, C)
            texts: List[str] = batch.get("text_label", [""] * motion.shape[0])

            # Skip samples without text annotations
            valid_mask = [t.strip() != "" for t in texts]
            if not any(valid_mask):
                continue

            valid_idxs = [i for i, v in enumerate(valid_mask) if v]
            motion_v = motion[valid_idxs]
            texts_v  = [texts[i] for i in valid_idxs]

            text_feats   = self.get_text_features(texts_v)           # (Bv, D)
            motion_feats = self.motion_enc(motion_v)                  # (Bv, D)
            motion_feats = F.normalize(motion_feats, dim=-1)

            loss = clip_motion_contrastive_loss(motion_feats, text_feats)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            total_loss += loss.item()
            n_valid += 1

        mean_loss = total_loss / max(n_valid, 1)
        print(f"[CSPRTrainer] Epoch {epoch} loss={mean_loss:.4f}")
        return mean_loss

    def save(self, path: str) -> None:
        """Save motion encoder weights."""
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.motion_enc.state_dict(), path)

    def load(self, path: str) -> None:
        """Load motion encoder weights."""
        self.motion_enc.load_state_dict(torch.load(path, map_location=self.device))


# ---------------------------------------------------------------------------
# CSPRRetriever
# ---------------------------------------------------------------------------

class CSPRRetriever:
    """Retrieves and blends anchors using geometric + semantic similarity.

    Args:
        motion_enc: Trained ``MotionCLIPEncoder``.
        clip_model: Frozen CLIP model (or None).
        tokeniser: Corresponding CLIP tokeniser (or None).
        gamma: Blending weight for semantic similarity (0 = geometric only).
        device: Compute device.
    """

    def __init__(
        self,
        motion_enc: MotionCLIPEncoder,
        clip_model=None,
        tokeniser=None,
        gamma: float = 0.4,
        device: str = "cpu",
    ) -> None:
        self.motion_enc = motion_enc.to(device)
        self.clip = clip_model
        self.tokeniser = tokeniser
        self.gamma = gamma
        self.device = device

    # ------------------------------------------------------------------
    def compute_combined_similarity(
        self,
        query: Tensor,
        anchors: List[Tensor],
        text_desc: Optional[str] = None,
    ) -> Tensor:
        """Compute combined geometric + optional semantic similarity scores.

        Args:
            query: ``(F, J, C)`` query motion.
            anchors: List of N ``(F, J, C)`` anchor tensors.
            text_desc: Optional text description for semantic weighting.

        Returns:
            Combined similarity scores ``(N,)`` (higher = more relevant).
        """
        from src.sampling.sps import compute_similarity

        N = len(anchors)
        geom_sim = torch.tensor(
            [compute_similarity(query, a) for a in anchors],
            dtype=torch.float32,
        )  # (N,)

        if text_desc is not None and self.clip is not None and self.tokeniser is not None:
            self.motion_enc.eval()
            with torch.no_grad():
                # Text feature
                inputs = self.tokeniser(
                    [text_desc],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                ).to(self.device)
                text_feat = F.normalize(
                    self.clip.get_text_features(**inputs), dim=-1
                )  # (1, D)

                # Query motion feature
                q = query.unsqueeze(0).to(self.device)
                query_mfeat = F.normalize(self.motion_enc(q), dim=-1)  # (1, D)

                # Anchor motion features
                a_stack = torch.stack(anchors).to(self.device)  # (N, F, J, C)
                anchor_mfeats = F.normalize(
                    self.motion_enc(a_stack), dim=-1
                )  # (N, D)

                motion_cos = (query_mfeat * anchor_mfeats).sum(-1)  # (N,)
                text_cos   = (text_feat   * anchor_mfeats).sum(-1)  # (N,)
                sem_sim    = motion_cos * text_cos                   # (N,)

            combined = (1 - self.gamma) * geom_sim + self.gamma * sem_sim.cpu()
        else:
            combined = geom_sim

        return combined  # (N,)

    def retrieve(
        self,
        query: Tensor,
        anchors: List[Tensor],
        anchor_targets: List[Tensor],
        text_desc: Optional[str] = None,
        Kr: int = 5,
    ) -> Tuple[Tensor, Tensor]:
        """Retrieve and blend top-Kr anchors.

        Args:
            query: ``(F, J, C)`` query.
            anchors: List of N anchor inputs.
            anchor_targets: List of N anchor targets.
            text_desc: Optional text description.
            Kr: Number of anchors to blend.

        Returns:
            ``(blended_input, blended_target)`` — both ``(F, J, C)``.
        """
        combined = self.compute_combined_similarity(query, anchors, text_desc)
        Kr = min(Kr, len(anchors))
        topk_vals, topk_idxs = torch.topk(combined, Kr)
        alphas = F.softmax(topk_vals, dim=0)

        blended_in  = torch.zeros_like(anchors[0])
        blended_tgt = torch.zeros_like(anchor_targets[0])
        for rank, k in enumerate(topk_idxs.tolist()):
            w = alphas[rank]
            blended_in  = blended_in  + w * anchors[k]
            blended_tgt = blended_tgt + w * anchor_targets[k]

        return blended_in, blended_tgt


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torch
    F, J, C = 16, 24, 3
    N = 20

    # Mock motion encoder
    enc = MotionCLIPEncoder(J=J, C=C, clip_dim=512)

    retriever = CSPRRetriever(
        motion_enc=enc,
        clip_model=None,
        tokeniser=None,
        gamma=0.4,
        device="cpu",
    )

    query   = torch.randn(F, J, C)
    anchors = [torch.randn(F, J, C) for _ in range(N)]
    targets = [torch.randn(F, J, C) for _ in range(N)]

    b_in, b_tgt = retriever.retrieve(query, anchors, targets, text_desc=None, Kr=5)
    assert b_in.shape  == (F, J, C), f"Shape error: {b_in.shape}"
    assert b_tgt.shape == (F, J, C), f"Shape error: {b_tgt.shape}"
    print(f"CSPRRetriever blended shapes: {b_in.shape}, {b_tgt.shape}")
    print("CSPR tests PASSED ✓")
