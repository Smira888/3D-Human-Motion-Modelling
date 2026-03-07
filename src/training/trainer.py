"""
MotionPlex Trainer — supports single-GPU, multi-GPU DDP (2× H100), and CPU.

DDP usage (2 GPUs):
    torchrun --nproc_per_node=2 scripts/train.py --config configs/experiment/full_motionplex.yaml

Single-GPU usage:
    python scripts/train.py --config configs/experiment/full_motionplex.yaml
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

from src.training.losses import motionplex_total_loss, mpjpe, pa_mpjpe
from src.training.scheduler import build_scheduler


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def is_dist_available() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_available() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_available() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def ddp_barrier() -> None:
    if is_dist_available():
        dist.barrier()


def reduce_dict(d: Dict[str, float], world_size: int) -> Dict[str, float]:
    """All-reduce a dict of scalar losses across all DDP ranks."""
    if world_size == 1 or not is_dist_available():
        return d
    keys = sorted(d.keys())
    values = torch.tensor([d[k] for k in keys], dtype=torch.float32, device="cuda")
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= world_size
    return {k: values[i].item() for i, k in enumerate(keys)}


# ---------------------------------------------------------------------------
# MotionPlexTrainer
# ---------------------------------------------------------------------------

class MotionPlexTrainer:
    """Trainer with full DDP support for multi-GPU training (e.g. 2× H100).

    The class transparently handles:
    - ``torch.distributed`` init / teardown
    - ``DistributedDataParallel`` model wrapping
    - ``DistributedSampler`` epoch shuffling
    - Gradient scaling (AMP)
    - Checkpoint saving only on rank 0
    - W&B logging only on rank 0

    Args:
        model: ``MotionPlex`` model (unwrapped; DDP wrapping happens here).
        cfg: OmegaConf configuration object.
        train_loader: Training DataLoader (must use ``DistributedSampler`` if DDP).
        val_loader: Validation DataLoader.
        physics_mlp: Optional pre-trained ``PhysicsPriorMLP``.
        device: Device string for this process (``'cuda:0'``, ``'cuda:1'``, etc.).
        local_rank: Local GPU rank (passed by ``torchrun``, default 0).
    """

    def __init__(
        self,
        model: nn.Module,
        cfg,
        train_loader: DataLoader,
        val_loader: DataLoader,
        physics_mlp=None,
        device: str = "cuda",
        local_rank: int = 0,
    ) -> None:
        self.cfg         = cfg
        self.local_rank  = local_rank
        self.device      = device
        self.physics_mlp = physics_mlp
        self.rank        = get_rank()
        self.world_size  = get_world_size()
        self.is_main     = is_main_process()

        # Move model to device
        self.model = model.to(device)

        # Wrap with DDP if distributed is initialised
        if is_dist_available() and self.world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,           # faster if all params used
            )
            if self.is_main:
                print(f"[Trainer] DDP enabled across {self.world_size} GPUs.")

        self.train_loader = train_loader
        self.val_loader   = val_loader

        # Optimiser — use parameters of underlying model (not DDP wrapper)
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model
        self.optimiser = AdamW(
            raw_model.parameters(),
            lr=cfg.training.lr,
            weight_decay=cfg.training.weight_decay,
        )
        self.scheduler = build_scheduler(self.optimiser, cfg)
        self.scaler    = GradScaler(enabled=cfg.training.amp)

        # Create checkpoint dir on main process only
        if self.is_main:
            os.makedirs(cfg.paths.checkpoint_dir, exist_ok=True)

        # W&B — only on rank 0 to avoid duplicate runs
        self._wandb = None
        if self.is_main:
            try:
                import wandb  # type: ignore
                if cfg.logging.wandb_project:
                    wandb.init(
                        project=cfg.logging.wandb_project,
                        name=cfg.project.name,
                        config=dict(cfg),
                    )
                    self._wandb = wandb
            except Exception:
                pass

        self.best_mpjpe = float("inf")
        self.best_epoch = 0

    # ------------------------------------------------------------------
    @property
    def raw_model(self) -> nn.Module:
        """Return the unwrapped model (strips DDP if present)."""
        return self.model.module if isinstance(self.model, DDP) else self.model

    # ------------------------------------------------------------------
    def _set_epoch(self, epoch: int) -> None:
        """Tell the DistributedSampler the current epoch for correct shuffling."""
        if hasattr(self.train_loader, "sampler") and isinstance(
            self.train_loader.sampler, DistributedSampler
        ):
            self.train_loader.sampler.set_epoch(epoch)

    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> Dict:
        """Run one training epoch across all ranks.

        Returns:
            Dict of mean (all-reduced) loss components — same value on all ranks.
        """
        self.model.train()
        self._set_epoch(epoch)

        total_loss = 0.0
        loss_acc: Dict[str, float] = {}
        n_steps = 0

        for batch in self.train_loader:
            q_in   = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)

            with autocast(enabled=self.cfg.training.amp):
                pred   = self.model(q_in)
                losses = motionplex_total_loss(
                    pred, target,
                    physics_mlp=self.physics_mlp,
                    epoch=epoch,
                    cfg=self.cfg,
                )

            self.optimiser.zero_grad(set_to_none=True)      # slightly faster than zero
            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimiser)
            torch.nn.utils.clip_grad_norm_(
                self.raw_model.parameters(), self.cfg.training.grad_clip
            )
            self.scaler.step(self.optimiser)
            self.scaler.update()

            total_loss += losses["total"].item()
            for k, v in losses.items():
                loss_acc[k] = loss_acc.get(k, 0.0) + v.item()
            n_steps += 1

            if self.is_main and n_steps % self.cfg.logging.log_interval == 0:
                avg = total_loss / n_steps
                print(
                    f"  [Rank 0] Epoch {epoch} Step {n_steps} "
                    f"loss={avg:.4f}  (world_size={self.world_size})"
                )
                if self._wandb:
                    self._wandb.log({"train/loss": avg, "epoch": epoch, "step": n_steps})

        # Average locally, then all-reduce across ranks
        local_avgs = {k: v / max(n_steps, 1) for k, v in loss_acc.items()}
        return reduce_dict(local_avgs, self.world_size)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict:
        """Run validation on each rank and reduce metrics.

        Returns:
            Globally averaged metrics dict (same on all ranks after reduction).
        """
        self.model.eval()
        all_mpjpe_vals:    list = []
        all_pa_mpjpe_vals: list = []
        total_loss = 0.0
        n_steps    = 0

        for batch in self.val_loader:
            q_in   = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)

            pred   = self.model(q_in)
            losses = motionplex_total_loss(pred, target, epoch=epoch, cfg=self.cfg)
            total_loss += losses["total"].item()

            pred_j = pred[:, -1, :, :]
            gt_j   = target[:, -1, :, :]
            all_mpjpe_vals.append(mpjpe(pred_j, gt_j))
            all_pa_mpjpe_vals.append(pa_mpjpe(pred_j, gt_j))
            n_steps += 1

        local_metrics = {
            "mpjpe":    sum(all_mpjpe_vals)    / max(len(all_mpjpe_vals),    1),
            "pa_mpjpe": sum(all_pa_mpjpe_vals) / max(len(all_pa_mpjpe_vals), 1),
            "loss":     total_loss / max(n_steps, 1),
        }
        metrics = reduce_dict(local_metrics, self.world_size)

        if self.is_main:
            print(
                f"  Val epoch {epoch}: "
                f"MPJPE={metrics['mpjpe']:.2f} mm  "
                f"PA-MPJPE={metrics['pa_mpjpe']:.2f} mm"
            )
            if self._wandb:
                self._wandb.log(
                    {
                        "val/mpjpe":    metrics["mpjpe"],
                        "val/pa_mpjpe": metrics["pa_mpjpe"],
                        "val/loss":     metrics["loss"],
                        "epoch":        epoch,
                    }
                )
        return metrics

    # ------------------------------------------------------------------
    def save_checkpoint(self, epoch: int, metrics: Dict) -> Optional[str]:
        """Save checkpoint — only on rank 0.

        Returns:
            Path to saved file (main process) or ``None`` (other ranks).
        """
        if not self.is_main:
            return None

        path = os.path.join(
            self.cfg.paths.checkpoint_dir,
            f"motionplex_epoch{epoch:03d}.pt",
        )
        torch.save(
            {
                "epoch":       epoch,
                "model_state": self.raw_model.state_dict(),  # unwrapped state dict
                "opt_state":   self.optimiser.state_dict(),
                "sched_state": self.scheduler.state_dict(),
                "metrics":     metrics,
                "world_size":  self.world_size,
            },
            path,
        )

        log_path = os.path.join(self.cfg.paths.checkpoint_dir, "checkpoint_log.json")
        log: list = []
        if os.path.isfile(log_path):
            with open(log_path) as f:
                log = json.load(f)
        log.append({"epoch": epoch, "path": path, **metrics})
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)

        return path

    def load_checkpoint(self, path: str) -> int:
        """Load checkpoint into model, optimiser, and scheduler.

        Returns:
            The epoch number from the checkpoint.
        """
        ckpt = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(ckpt["model_state"])
        self.optimiser.load_state_dict(ckpt["opt_state"])
        self.scheduler.load_state_dict(ckpt["sched_state"])
        epoch = ckpt.get("epoch", 0)
        if self.is_main:
            print(f"[Trainer] Resumed from epoch {epoch} | path={path}")
        return epoch

    # ------------------------------------------------------------------
    def fit(self, start_epoch: int = 0) -> None:
        """Main training loop.

        Args:
            start_epoch: Epoch to start from (non-zero when resuming).
        """
        n_epochs   = self.cfg.training.epochs
        save_every = self.cfg.logging.save_interval

        for epoch in range(start_epoch, n_epochs):
            if self.is_main:
                print(f"\n{'='*60}")
                print(f"  Epoch {epoch}/{n_epochs}  |  World size: {self.world_size}")
                print(f"{'='*60}")

            train_losses = self.train_epoch(epoch)
            val_metrics  = self.validate(epoch)
            self.scheduler.step()

            # Sync before saving
            ddp_barrier()

            if self.is_main:
                if val_metrics["mpjpe"] < self.best_mpjpe:
                    self.best_mpjpe = val_metrics["mpjpe"]
                    self.best_epoch = epoch
                    self.save_checkpoint(epoch, val_metrics)
                    print(
                        f"  ✓ New best MPJPE={self.best_mpjpe:.2f} mm "
                        f"at epoch {epoch}"
                    )
                elif epoch % save_every == 0:
                    self.save_checkpoint(epoch, val_metrics)

            ddp_barrier()

        if self.is_main:
            print(
                f"\nTraining complete. "
                f"Best MPJPE={self.best_mpjpe:.2f} mm at epoch {self.best_epoch}."
            )
