"""
C2 — Physics-Consistent Velocity-Acceleration Loss (PCVAL) for MotionPlex.

Implements three physically motivated loss terms:
  1. Velocity loss: targets temporal consistency.
  2. Acceleration loss: uses a learned physics prior MLP.
  3. Bone length variance: penalises unrealistic bone stretching.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# SMPL 24-joint kinematic tree edges  (parent, child)
# ---------------------------------------------------------------------------

SMPL_EDGES: List[tuple] = [
    (0, 1),   # pelvis → left_hip
    (0, 2),   # pelvis → right_hip
    (0, 3),   # pelvis → spine1
    (1, 4),   # left_hip → left_knee
    (2, 5),   # right_hip → right_knee
    (3, 6),   # spine1 → spine2
    (4, 7),   # left_knee → left_ankle
    (5, 8),   # right_knee → right_ankle
    (6, 9),   # spine2 → spine3
    (7, 10),  # left_ankle → left_foot
    (8, 11),  # right_ankle → right_foot
    (9, 12),  # spine3 → neck
    (9, 13),  # spine3 → left_collar
    (9, 14),  # spine3 → right_collar
    (12, 15), # neck → head
    (13, 16), # left_collar → left_shoulder
    (14, 17), # right_collar → right_shoulder
    (16, 18), # left_shoulder → left_elbow
    (17, 19), # right_shoulder → right_elbow
    (18, 20), # left_elbow → left_wrist
    (19, 21), # right_elbow → right_wrist
    (20, 22), # left_wrist → left_hand
    (21, 23), # right_wrist → right_hand
]


# ---------------------------------------------------------------------------
# PhysicsPriorMLP
# ---------------------------------------------------------------------------

class PhysicsPriorMLP(nn.Module):
    """Denoising MLP that learns a physics-consistent acceleration prior.

    Given noisy per-frame joint accelerations of shape ``(B, J, C)``,
    the network reconstructs clean accelerations, enforcing realistic
    motion dynamics.

    Args:
        J: Number of SMPL joints.
        C: Spatial channels (3 for x,y,z).
        hidden: Hidden layer width.
    """

    def __init__(self, J: int = 24, C: int = 3, hidden: int = 256) -> None:
        super().__init__()
        in_dim = J * C
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, in_dim),
        )
        self.J = J
        self.C = C

    def forward(self, acc: Tensor) -> Tensor:
        """Denoise acceleration.

        Args:
            acc: Joint accelerations of shape ``(B, J, C)``.

        Returns:
            Denoised accelerations of shape ``(B, J, C)``.
        """
        B = acc.shape[0]
        flat = acc.reshape(B, self.J * self.C)
        out = self.net(flat)
        return out.view(B, self.J, self.C)

    @classmethod
    def train_on_amass(
        cls,
        amass_sequences: List[Tensor],
        epochs: int = 20,
        lr: float = 1e-3,
        device: str = "cpu",
        save_path: str = "checkpoints/physics_prior_mlp.pt",
    ) -> "PhysicsPriorMLP":
        """Train a PhysicsPriorMLP on AMASS acceleration data.

        Args:
            amass_sequences: List of ``(T, J, C)`` motion tensors.
            epochs: Training epochs.
            lr: Learning rate.
            device: Compute device.
            save_path: Where to save the trained weights.

        Returns:
            Trained ``PhysicsPriorMLP``.
        """
        model = cls().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        # Build acceleration dataset from sequences
        accs = []
        for seq in amass_sequences:
            if seq.shape[0] < 3:
                continue
            vel = seq[1:] - seq[:-1]   # (T-1, J, C)
            acc = vel[1:] - vel[:-1]   # (T-2, J, C)
            accs.append(acc)

        if not accs:
            return model

        all_acc = torch.cat(accs, dim=0).to(device)  # (N, J, C)

        for epoch in range(epochs):
            perm = torch.randperm(len(all_acc))
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(all_acc), 64):
                batch = all_acc[perm[i: i + 64]]
                noisy = batch + torch.randn_like(batch) * 0.01
                opt.zero_grad()
                pred = model(noisy)
                loss = F.mse_loss(pred, batch)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
                n_batches += 1
            if epoch % 5 == 0:
                print(f"[PhysicsMLP] Epoch {epoch}/{epochs} loss={epoch_loss/max(n_batches,1):.6f}")

        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"[PhysicsMLP] Saved to {save_path}")
        return model


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def velocity_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Penalise differences in frame-to-frame velocity.

    Args:
        pred: Predicted joints ``(B, F, J, C)``.
        target: Ground-truth joints ``(B, F, J, C)``.

    Returns:
        Scalar MSE velocity loss.
    """
    pred_vel = pred[:, 1:] - pred[:, :-1]
    gt_vel   = target[:, 1:] - target[:, :-1]
    return F.mse_loss(pred_vel, gt_vel)


def acceleration_loss(pred: Tensor, physics_mlp: nn.Module) -> Tensor:
    """Penalise deviation from learned physics-prior accelerations.

    Args:
        pred: Predicted joints ``(B, F, J, C)``.
        physics_mlp: Trained ``PhysicsPriorMLP``.

    Returns:
        Scalar MSE acceleration loss vs. physics-projected accelerations.
    """
    pred_vel = pred[:, 1:] - pred[:, :-1]           # (B, F-1, J, C)
    pred_acc = pred_vel[:, 1:] - pred_vel[:, :-1]   # (B, F-2, J, C)
    B, Fm2, J, C = pred_acc.shape
    acc_flat  = pred_acc.reshape(B * Fm2, J, C)
    acc_proj  = physics_mlp(acc_flat).view(B, Fm2, J, C)
    return F.mse_loss(pred_acc, acc_proj.detach())


def bone_length_loss(pred: Tensor, edges: List[tuple] = SMPL_EDGES) -> Tensor:
    """Penalise variance in bone lengths over the sequence.

    A physically realistic motion should have near-constant bone lengths.

    Args:
        pred: Predicted joints ``(B, F, J, C)``.
        edges: Skeleton edge list as ``(parent, child)`` index pairs.

    Returns:
        Mean per-bone length variance.
    """
    losses = []
    for (i, j) in edges:
        bone_len = (pred[:, :, i, :] - pred[:, :, j, :]).norm(dim=-1)  # (B, F)
        losses.append(bone_len.var(dim=1).mean())
    return torch.stack(losses).mean()


def pcval_loss(
    pred: Tensor,
    target: Tensor,
    physics_mlp: Optional[nn.Module] = None,
    lv: float = 1.0,
    la: float = 0.5,
    lb: float = 2.0,
    compute_acc: bool = True,
) -> Dict[str, Tensor]:
    """Compute the full Physics-Consistent Velocity-Acceleration Loss.

    Args:
        pred: Predicted joints ``(B, F, J, C)``.
        target: Ground-truth joints ``(B, F, J, C)``.
        physics_mlp: Optional pre-trained ``PhysicsPriorMLP``.
        lv: Weight for velocity loss.
        la: Weight for acceleration loss.
        lb: Weight for bone-length loss.
        compute_acc: Whether to compute acceleration loss.

    Returns:
        Dict with keys ``'total'``, ``'vel'``, ``'acc'``, ``'bone'``.
    """
    vel  = velocity_loss(pred, target)
    bone = bone_length_loss(pred)

    total = lv * vel + lb * bone
    result: Dict[str, Tensor] = {"vel": vel, "bone": bone}

    if compute_acc and physics_mlp is not None:
        acc = acceleration_loss(pred, physics_mlp)
        total = total + la * acc
        result["acc"] = acc
    else:
        result["acc"] = torch.tensor(0.0)

    result["total"] = total
    return result


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    B, F, J, C = 4, 16, 24, 3
    pred   = torch.randn(B, F, J, C)
    target = torch.randn(B, F, J, C)

    print("Testing velocity_loss ...")
    vl = velocity_loss(pred, target)
    assert vl.item() >= 0, "Velocity loss must be non-negative"
    print(f"  velocity_loss = {vl.item():.6f} ✓")

    print("Testing bone_length_loss ...")
    bl = bone_length_loss(pred)
    assert bl.item() >= 0, "Bone loss must be non-negative"
    print(f"  bone_length_loss = {bl.item():.6f} ✓")

    print("Testing PhysicsPriorMLP ...")
    mlp = PhysicsPriorMLP(J=J, C=C)
    acc_in = torch.randn(B, J, C)
    acc_out = mlp(acc_in)
    assert acc_out.shape == (B, J, C), f"Shape mismatch: {acc_out.shape}"
    print(f"  PhysicsMLP output shape: {acc_out.shape} ✓")

    print("Testing acceleration_loss ...")
    al = acceleration_loss(pred, mlp)
    assert al.item() >= 0, "Acceleration loss must be non-negative"
    print(f"  acceleration_loss = {al.item():.6f} ✓")

    print("Testing pcval_loss ...")
    losses = pcval_loss(pred, target, physics_mlp=mlp)
    assert "vel"  in losses and "bone" in losses
    assert all(v.item() >= 0 for v in losses.values())
    print(f"  pcval_loss = {losses} ✓")

    print("\nAll PCVAL tests PASSED ✓")
