"""
Integration tests for MotionPlex.

Run with: pytest tests/ -v
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def cfg():
    """Minimal OmegaConf config for testing (no real data required)."""
    from omegaconf import OmegaConf

    base_cfg_path = os.path.join(
        os.path.dirname(__file__), "..", "configs", "base.yaml"
    )
    cfg = OmegaConf.load(base_cfg_path)
    # Override to reduce model size for fast tests
    cfg.model.K_layers = 2
    cfg.model.H = 32
    cfg.model.n_anchors = 5
    cfg.data.F = 8
    cfg.data.batch_size = 2
    cfg.data.datasets = ["amass"]

    # Disable external services
    cfg.innovations.cspr.enabled = False
    cfg.innovations.masb.enabled = False
    cfg.innovations.pcval.enabled = False
    cfg.innovations.htp.enabled = False
    return cfg


@pytest.fixture()
def tiny_motion():
    """Tiny random ``(B, F, J, C)`` motion tensor."""
    B, F, J, C = 2, 8, 24, 3
    return torch.randn(B, F, J, C)


@pytest.fixture()
def prompt_trio(tiny_motion):
    """Matching P_in, P_gt, U_star for a test batch."""
    B, F, J, C = tiny_motion.shape
    H = 32
    return (
        torch.randn(B, F, J, C),  # P_in
        torch.randn(B, F, J, C),  # P_gt
        torch.zeros(B, F, J, H),  # U_star
    )


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------

class TestMasking:
    def test_temporal_mask_shape(self):
        from src.data.masking import create_temporal_mask
        mask = create_temporal_mask(F=16, mask_ratio=0.15)
        assert mask.shape == (16,), f"Expected (16,), got {mask.shape}"

    def test_joint_mask_shape(self):
        from src.data.masking import create_joint_mask
        mask = create_joint_mask(J=24, mask_ratio=0.15)
        assert mask.shape == (24,), f"Expected (24,), got {mask.shape}"

    def test_apply_mask(self):
        from src.data.masking import apply_mask, create_temporal_mask
        X = torch.randn(16, 24, 3)
        tmask = create_temporal_mask(16, mask_ratio=0.5)
        Xm = apply_mask(X, temporal_mask=tmask)
        assert Xm.shape == X.shape


class TestSMPLUtils:
    def test_rodrigues(self):
        from src.data.smpl_utils import batch_rodrigues
        aa = torch.randn(4, 3) * 0.1
        R = batch_rodrigues(aa)
        assert R.shape == (4, 3, 3)
        # Check orthogonality: R @ R^T should be close to identity
        I_approx = R @ R.transpose(-1, -2)
        assert torch.allclose(I_approx, torch.eye(3).unsqueeze(0).expand(4, -1, -1), atol=1e-5)

    def test_bone_lengths(self):
        from src.data.smpl_utils import compute_bone_lengths
        from src.innovations.pcval import SMPL_EDGES
        joints = torch.randn(24, 3)
        lengths = compute_bone_lengths(joints, SMPL_EDGES)
        assert len(lengths) == len(SMPL_EDGES)
        assert all(l >= 0 for l in lengths)


# ---------------------------------------------------------------------------
# Innovations
# ---------------------------------------------------------------------------

class TestMASB:
    def test_forward(self):
        from src.innovations.masb import MultiAnchorSoftBlending
        masb = MultiAnchorSoftBlending(Kr=3)
        query   = torch.randn(8, 24, 3)
        anchors = [torch.randn(8, 24, 3) for _ in range(10)]
        targets = [torch.randn(8, 24, 3) for _ in range(10)]

        class MockBank:
            def forward(self, idx):
                return torch.randn(8, 24, 32)

        b_in, b_tgt, b_soft = masb(query, anchors, targets, MockBank(), list(range(10)))
        assert b_in.shape == (8, 24, 3)
        assert b_soft.shape == (8, 24, 32)

    def test_tau_clamped(self):
        from src.innovations.masb import MultiAnchorSoftBlending
        masb = MultiAnchorSoftBlending(Kr=2, tau_init=1.0)
        tau = masb.tau
        assert 0.01 <= tau.item() <= 10.0


class TestPCVAL:
    def test_velocity_loss(self):
        from src.innovations.pcval import velocity_loss
        pred = torch.randn(2, 8, 24, 3)
        tgt  = torch.randn(2, 8, 24, 3)
        loss = velocity_loss(pred, tgt)
        assert loss.item() >= 0.0

    def test_bone_length_loss(self):
        from src.innovations.pcval import bone_length_loss
        pred = torch.randn(2, 8, 24, 3)
        loss = bone_length_loss(pred)
        assert loss.item() >= 0.0

    def test_physics_mlp_shape(self):
        from src.innovations.pcval import PhysicsPriorMLP
        mlp = PhysicsPriorMLP(J=24, C=3)
        inp = torch.randn(4, 24, 3)
        out = mlp(inp)
        assert out.shape == (4, 24, 3)


class TestSPS:
    def test_sps_returns_k_unique_anchors(self):
        from src.sampling.sps import max_min_similarity_sps
        seqs = [torch.randn(8, 24, 3) for _ in range(50)]
        idxs, data = max_min_similarity_sps(seqs, K=10, verbose=False)
        assert len(idxs) == 10
        assert len(set(idxs)) == 10

    def test_soft_anchor_bank_shape(self):
        from src.sampling.sps import SoftAnchorBank
        bank = SoftAnchorBank(K=5, F=8, J=24, H=32)
        out  = bank.forward(0)
        assert out.shape == (8, 24, 32)


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------

class TestXFusionBlock:
    def test_output_shape(self):
        from src.models.core.xfusion_block import XFusionBlock
        adj = torch.eye(24)
        blk = XFusionBlock(d_model=32, adj=adj)
        x   = torch.randn(2, 8, 24, 32)
        out = blk(x)
        assert out.shape == (2, 8, 24, 32)


class TestMotionPlex:
    def test_forward_pass(self, cfg, tiny_motion, prompt_trio):
        from src.models.core.motionplex import MotionPlex
        model = MotionPlex(cfg)
        P_in, P_gt, U_star = prompt_trio
        out = model(tiny_motion, P_in, P_gt, U_star)
        B, F, J, C = tiny_motion.shape
        assert out.shape == (B, F, J, C), f"Shape mismatch: {out.shape}"

    def test_loss_keys(self, cfg, tiny_motion):
        from src.models.core.motionplex import MotionPlex
        model = MotionPlex(cfg)
        out = model(tiny_motion)
        losses = model.compute_loss(out, tiny_motion, epoch=0)
        assert "total" in losses
        assert "pos" in losses


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_mpjpe_positive(self):
        from src.utils.metrics import mpjpe
        pred = torch.randn(4, 24, 3)
        gt   = torch.randn(4, 24, 3)
        val  = mpjpe(pred, gt)
        assert val >= 0.0

    def test_pa_mpjpe_positive(self):
        from src.utils.metrics import pa_mpjpe
        pred = torch.randn(4, 24, 3)
        gt   = torch.randn(4, 24, 3)
        val  = pa_mpjpe(pred, gt)
        assert val >= 0.0

    def test_accumulator_summarise(self):
        from src.utils.metrics import EvaluationAccumulator
        acc = EvaluationAccumulator(["MP_P", "PE"])
        pred = torch.randn(2, 24, 3)
        gt   = torch.randn(2, 24, 3)
        acc.update("MP_P", pred, gt)
        summary = acc.summarise()
        assert "MP_P" in summary
        assert "mpjpe" in summary["MP_P"]


class TestBVH:
    def test_axis_angle_to_euler(self):
        from src.utils.bvh_exporter import axis_angle_to_euler_zxy
        import numpy as np
        aa = np.array([0.1, 0.2, 0.3])
        euler = axis_angle_to_euler_zxy(aa)
        assert euler.shape == (3,)

    def test_write_bvh(self, tmp_path):
        from src.utils.bvh_exporter import write_bvh
        import numpy as np
        out = str(tmp_path / "test.bvh")
        thetas = np.zeros((10, 72), dtype=np.float32)
        write_bvh(out, thetas, fps=30)
        assert os.path.isfile(out)
        content = open(out).read()
        assert "HIERARCHY" in content
        assert "MOTION" in content
        assert "Frames: 10" in content
