"""
XFusionNet + MotionPlex — full dual-branch in-context motion model.

XFusionNet: dual-branch (query + prompt) network based on XFusion blocks.
MotionPlex: wraps XFusionNet with all four innovations (MASB, PCVAL, CSPR, HTP).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _build_smpl_adj(J: int = 24) -> Tensor:
    """Build normalised SMPL skeleton adjacency matrix."""
    from src.innovations.pcval import SMPL_EDGES
    adj = torch.zeros(J, J)
    for (i, j) in SMPL_EDGES:
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    # Self-loops
    adj = adj + torch.eye(J)
    # Row-normalise
    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return adj / deg


# ---------------------------------------------------------------------------
# XFusionNet
# ---------------------------------------------------------------------------

class XFusionNet(nn.Module):
    """Dual-branch in-context motion learning network (HiC base architecture).

    Runs separate XFusion stacks for the query and prompt branches.
    Context from the prompt branch is injected additively into each
    corresponding query block output.

    Args:
        F: Frames per sequence.
        J: Joints per frame.
        C: Input channels (3 for xyz).
        H: Hidden dimension.
        K_layers: Number of XFusion blocks in each branch.
        adj: ``(J, J)`` adjacency matrix (default: SMPL skeleton).
    """

    def __init__(
        self,
        F: int,
        J: int,
        C: int,
        H: int = 128,
        K_layers: int = 8,
        adj=None,
    ) -> None:
        super().__init__()
        self.F = F
        self.J = J
        self.C = C
        self.H = H

        if adj is None:
            adj = _build_smpl_adj(J)

        from src.models.core.xfusion_block import XFusionBlock

        # Input encoders: concat (input, soft_anchor) → H
        # Query: concatenate Q_in + U_star along C dim → 2*C+H → H
        # For simplicity we encode Q_in (C) and U_star (H) separately
        self.enc_Q    = nn.Linear(C, H)
        self.enc_U    = nn.Linear(H, H)
        self.enc_P_in = nn.Linear(C, H)
        self.enc_P_gt = nn.Linear(C, H)

        # Positional embeddings (frame + joint)
        self.pos_f = nn.Embedding(F, H)
        self.pos_j = nn.Embedding(J, H)

        # K XFusion blocks per branch
        self.Q_blocks = nn.ModuleList([XFusionBlock(H, adj) for _ in range(K_layers)])
        self.P_blocks = nn.ModuleList([XFusionBlock(H, adj) for _ in range(K_layers)])

        # Decoder
        self.decoder = nn.Linear(H, C)

        self._register_pos_idx(F, J)

    def _register_pos_idx(self, F: int, J: int) -> None:
        f_idx = torch.arange(F)          # (F,)
        j_idx = torch.arange(J)          # (J,)
        self.register_buffer("f_idx", f_idx)
        self.register_buffer("j_idx", j_idx)

    def _pos_embed(self, B: int) -> Tensor:
        """Compute positional embedding ``(B, F, J, H)``."""
        pf = self.pos_f(self.f_idx)  # (F, H)
        pj = self.pos_j(self.j_idx)  # (J, H)
        pe = pf.unsqueeze(1) + pj.unsqueeze(0)  # (F, J, H)
        return pe.unsqueeze(0).expand(B, -1, -1, -1)

    def forward(
        self,
        Q_in: Tensor,
        P_in: Tensor,
        P_gt: Tensor,
        U_star: Tensor,
    ) -> Tensor:
        """Forward pass of the dual-branch XFusionNet.

        Args:
            Q_in:   ``(B, F, J, C)`` masked query input.
            P_in:   ``(B, F, J, C)`` masked prompt input.
            P_gt:   ``(B, F, J, C)`` prompt target.
            U_star: ``(B, F, J, H)`` soft anchor embedding.

        Returns:
            Predicted joint positions ``(B, F, J, C)``.
        """
        B, F_len, J, _ = Q_in.shape

        pe = self._pos_embed(B)

        # Encode query: element-wise sum of input, soft anchor, positional
        Hq = self.enc_Q(Q_in) + self.enc_U(U_star) + pe       # (B, F, J, H)
        # Encode prompt: input + target + positional
        Hp = self.enc_P_in(P_in) + self.enc_P_gt(P_gt) + pe   # (B, F, J, H)

        # Dual-branch with cross-branch context injection
        for Q_blk, P_blk in zip(self.Q_blocks, self.P_blocks):
            Zp = P_blk(Hp)
            Zq = Q_blk(Hq)
            Hq = Zq + Zp   # context injection
            Hp = Zp

        return self.decoder(Hq)  # (B, F, J, C)


# ---------------------------------------------------------------------------
# MotionPlex
# ---------------------------------------------------------------------------

class MotionPlex(nn.Module):
    """Full MotionPlex model assembling XFusionNet with all 4 innovations.

    Args:
        cfg: OmegaConf config (``configs/base.yaml``).
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        F = cfg.data.F
        J = cfg.data.J
        C = cfg.data.C
        H = cfg.model.H
        K = cfg.model.K_layers
        n_anchors = cfg.model.n_anchors

        adj = _build_smpl_adj(J)

        # --- Base network ---
        if cfg.innovations.htp.enabled:
            from src.innovations.htp import HierarchicalTemporalPyramid
            scales = tuple(cfg.innovations.htp.scales)
            self.base_net = HierarchicalTemporalPyramid(
                XFusionNet, F=F, J=J, C=C, H=H, K_layers=K, adj=adj, scales=scales
            )
        else:
            self.base_net = XFusionNet(F=F, J=J, C=C, H=H, K_layers=K, adj=adj)

        # --- C1: MASB ---
        self.masb = None
        if cfg.innovations.masb.enabled:
            from src.innovations.masb import MultiAnchorSoftBlending
            self.masb = MultiAnchorSoftBlending(
                Kr=cfg.innovations.masb.Kr,
                tau_init=cfg.innovations.masb.tau_init,
            )

        # --- Soft anchor bank ---
        from src.sampling.sps import SoftAnchorBank
        self.anchor_bank = SoftAnchorBank(K=n_anchors, F=F, J=J, H=H)

        # --- C2: Physics prior MLP ---
        self.physics_mlp = None
        if cfg.innovations.pcval.enabled:
            from src.innovations.pcval import PhysicsPriorMLP
            self.physics_mlp = PhysicsPriorMLP(J=J, C=C)
            ckpt = os.path.join(cfg.paths.checkpoint_dir, "physics_prior_mlp.pt")
            if os.path.isfile(ckpt):
                self.physics_mlp.load_state_dict(
                    torch.load(ckpt, map_location="cpu")
                )

        # --- C3: CSPR ---
        self.cspr = None
        if cfg.innovations.cspr.enabled:
            from src.innovations.cspr import MotionCLIPEncoder, CSPRRetriever
            enc = MotionCLIPEncoder(J=J, C=C, clip_dim=512)
            enc_ckpt = os.path.join(cfg.paths.checkpoint_dir, "motion_clip_encoder.pt")
            if os.path.isfile(enc_ckpt):
                enc.load_state_dict(torch.load(enc_ckpt, map_location="cpu"))
            self.cspr = CSPRRetriever(
                motion_enc=enc,
                clip_model=None,
                tokeniser=None,
                gamma=cfg.innovations.cspr.gamma,
                device="cpu",
            )

        # Anchor storage (filled by load_anchors)
        self.anchor_inputs:  List[Tensor] = []
        self.anchor_targets: List[Tensor] = []
        self.anchor_indices: List[int]    = []

        # Store dims
        self.F = F
        self.J = J
        self.C = C
        self.H = H
        self.pcval_warmup = cfg.training.pcval_warmup_epoch
        self.pcval_lambda_v = cfg.innovations.pcval.lambda_v
        self.pcval_lambda_a = cfg.innovations.pcval.lambda_a
        self.pcval_lambda_b = cfg.innovations.pcval.lambda_b
        self.pcval_enabled  = cfg.innovations.pcval.enabled

    # ------------------------------------------------------------------
    def load_anchors(
        self,
        anchor_inputs:  List[Tensor],
        anchor_targets: List[Tensor],
        anchor_indices: List[int],
    ) -> None:
        """Store SPS-computed anchors for prompt retrieval.

        Args:
            anchor_inputs:  List of N ``(F, J, C)`` anchor input tensors.
            anchor_targets: List of N ``(F, J, C)`` anchor target tensors.
            anchor_indices: Integer indices into the SoftAnchorBank.
        """
        self.anchor_inputs  = anchor_inputs
        self.anchor_targets = anchor_targets
        self.anchor_indices = anchor_indices

    # ------------------------------------------------------------------
    def retrieve_prompt(
        self,
        query_input: Tensor,
        text_desc: Optional[str] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Retrieve a soft-blended prompt for the given query.

        Strategy (in priority order):
        1. CSPR (if enabled + text_desc given + anchors loaded)
        2. MASB (if enabled + anchors loaded)
        3. Single nearest-neighbour anchor.
        4. Random placeholder (if no anchors loaded).

        Returns:
            ``(P_in, P_gt, U_star)`` — blended prompt tensors.
        """
        if not self.anchor_inputs:
            # No anchors — return zeros
            P_in   = torch.zeros(self.F, self.J, self.C)
            P_gt   = torch.zeros(self.F, self.J, self.C)
            U_star = torch.zeros(self.F, self.J, self.H)
            return P_in, P_gt, U_star

        if self.cspr is not None and text_desc is not None:
            P_in, P_gt = self.cspr.retrieve(
                query_input,
                self.anchor_inputs,
                self.anchor_targets,
                text_desc=text_desc,
            )
            # Soft anchor via argmax (best geometric match)
            from src.sampling.sps import compute_similarity
            sims = [compute_similarity(query_input, a) for a in self.anchor_inputs]
            best = int(torch.tensor(sims).argmax().item())
            U_star = self.anchor_bank.forward(self.anchor_indices[best])
            return P_in, P_gt, U_star

        if self.masb is not None:
            P_in, P_gt, U_star = self.masb(
                query_input,
                self.anchor_inputs,
                self.anchor_targets,
                self.anchor_bank,
                self.anchor_indices,
            )
            return P_in, P_gt, U_star

        # Fallback: single best anchor
        from src.sampling.sps import compute_similarity
        sims = [compute_similarity(query_input, a) for a in self.anchor_inputs]
        best = int(torch.tensor(sims).argmax().item())
        P_in   = self.anchor_inputs[best]
        P_gt   = self.anchor_targets[best]
        U_star = self.anchor_bank.forward(self.anchor_indices[best])
        return P_in, P_gt, U_star

    # ------------------------------------------------------------------
    def forward(
        self,
        Q_in:      Tensor,
        P_in:      Optional[Tensor] = None,
        P_gt:      Optional[Tensor] = None,
        U_star:    Optional[Tensor] = None,
        text_desc: Optional[str]   = None,
    ) -> Tensor:
        """Full model forward pass.

        If ``P_in`` is None, prompts are auto-retrieved per sample.

        Args:
            Q_in:      ``(B, F, J, C)`` masked query inputs.
            P_in:      ``(B, F, J, C)`` prompt inputs (optional).
            P_gt:      ``(B, F, J, C)`` prompt targets (optional).
            U_star:    ``(B, F, J, H)`` soft anchors (optional).
            text_desc: Optional text description for CSPR.

        Returns:
            Predicted joint positions ``(B, F, J, C)``.
        """
        B = Q_in.shape[0]

        if P_in is None or P_gt is None or U_star is None:
            # Auto-retrieve prompt for each sample in batch
            pins, pgts, ustars = [], [], []
            for b in range(B):
                pin, pgt, u = self.retrieve_prompt(Q_in[b], text_desc=text_desc)
                pins.append(pin)
                pgts.append(pgt)
                ustars.append(u)
            P_in   = torch.stack(pins,   dim=0).to(Q_in.device)
            P_gt   = torch.stack(pgts,   dim=0).to(Q_in.device)
            U_star = torch.stack(ustars, dim=0).to(Q_in.device)

        return self.base_net(Q_in, P_in, P_gt, U_star)

    # ------------------------------------------------------------------
    def compute_loss(
        self,
        pred:     Tensor,
        target:   Tensor,
        epoch:    int = 0,
    ) -> dict:
        """Compute training loss.

        Components:
        - Position L1 loss (always).
        - PCVAL (velocity + acceleration + bone) when epoch ≥ warmup.

        Args:
            pred:   ``(B, F, J, C)`` predictions.
            target: ``(B, F, J, C)`` ground-truth positions.
            epoch:  Current training epoch.

        Returns:
            Dict with keys ``'total'``, ``'pos'``, and PCVAL sub-losses.
        """
        pos_loss = F.l1_loss(pred, target)
        result   = {"pos": pos_loss, "total": pos_loss}

        if self.pcval_enabled and epoch >= self.pcval_warmup:
            from src.innovations.pcval import pcval_loss
            pcval = pcval_loss(
                pred, target,
                physics_mlp=self.physics_mlp,
                lv=self.pcval_lambda_v,
                la=self.pcval_lambda_a,
                lb=self.pcval_lambda_b,
            )
            result["total"] = result["total"] + pcval["total"]
            result.update({f"pcval_{k}": v for k, v in pcval.items()})

        return result

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

    from omegaconf import OmegaConf

    cfg_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "configs", "base.yaml"
    )
    cfg = OmegaConf.load(cfg_path)

    # Use smaller model for quick test
    cfg.model.K_layers = 2
    cfg.model.H = 64
    cfg.model.n_anchors = 10
    cfg.innovations.htp.enabled = False   # test without HTP first
    cfg.innovations.cspr.enabled = False
    cfg.innovations.masb.enabled = False
    cfg.innovations.pcval.enabled = False

    model = MotionPlex(cfg)
    print(f"Parameters: {model.count_parameters():,}")

    Q_in = torch.randn(2, cfg.data.F, cfg.data.J, cfg.data.C)
    P_in = torch.randn(2, cfg.data.F, cfg.data.J, cfg.data.C)
    P_gt = torch.randn(2, cfg.data.F, cfg.data.J, cfg.data.C)
    U    = torch.zeros(2, cfg.data.F, cfg.data.J, cfg.model.H)

    out = model(Q_in, P_in, P_gt, U)
    assert out.shape == (2, cfg.data.F, cfg.data.J, cfg.data.C), \
        f"Expected (2,{cfg.data.F},{cfg.data.J},{cfg.data.C}), got {out.shape}"
    print(f"Output shape: {out.shape} ✓")

    loss_dict = model.compute_loss(out, P_gt, epoch=0)
    print(f"Loss keys: {list(loss_dict.keys())}")
    print("MotionPlex forward pass PASSED ✓")
