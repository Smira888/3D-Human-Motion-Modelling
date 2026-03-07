"""
MotionPlex training entry-point — works for both single-GPU and DDP.

Single GPU:
    python scripts/train.py --config configs/experiment/full_motionplex.yaml

2× H100 (or any N-GPU) via torchrun:
    torchrun --nproc_per_node=2 scripts/train.py --config configs/experiment/full_motionplex.yaml

Resume a DDP checkpoint:
    torchrun --nproc_per_node=2 scripts/train.py \\
        --config configs/experiment/full_motionplex.yaml \\
        --resume checkpoints/full_run/motionplex_epoch030.pt

One-node, both H100s, background:
    nohup torchrun --nproc_per_node=2 scripts/train.py \\
        --config configs/experiment/full_motionplex.yaml \\
        > logs/train.log 2>&1 &

OmegaConf CLI overrides (append as positional args):
    torchrun --nproc_per_node=2 scripts/train.py \\
        --config configs/base.yaml \\
        training.epochs=5 model.K_layers=2
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import socket

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler


# ---------------------------------------------------------------------------
# DDP initialisation
# ---------------------------------------------------------------------------

def init_distributed() -> tuple[int, int, str]:
    """Initialise process group when launched via torchrun.

    Returns:
        (local_rank, world_size, device_string)
    """
    local_rank  = int(os.environ.get("LOCAL_RANK", 0))
    world_size  = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group(
            backend="nccl",          # NCCL is fastest for NVLink-connected H100s
            init_method="env://",    # torchrun sets MASTER_ADDR / MASTER_PORT
        )
        torch.cuda.set_device(local_rank)
        if local_rank == 0:
            print(
                f"[DDP] Distributed training: {world_size} GPUs on "
                f"host {socket.gethostname()}"
            )
        device = f"cuda:{local_rank}"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    return local_rank, world_size, device


def cleanup_distributed() -> None:
    """Tear down the process group at the end of training."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# DataLoader builder (adds DistributedSampler when DDP is active)
# ---------------------------------------------------------------------------

def build_loaders(cfg, world_size: int, rank: int):
    """Build train / val DataLoaders with DistributedSampler if world_size > 1.

    Args:
        cfg:        OmegaConf configuration.
        world_size: Number of DDP processes.
        rank:       Global rank of this process.

    Returns:
        (train_loader, val_loader)
    """
    from src.data.unified_dataset import MotionDataModule

    dm = MotionDataModule(cfg)
    train_ds = dm.build_train_dataset()
    val_ds   = dm.build_val_dataset()

    if world_size > 1:
        train_sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        val_sampler = DistributedSampler(
            val_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
    else:
        train_sampler = None
        val_sampler   = None

    # Effective per-GPU batch size:
    #   cfg.data.batch_size is the GLOBAL batch size.
    #   Each GPU sees global_batch / world_size samples.
    per_gpu_batch = max(1, cfg.data.batch_size // world_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=per_gpu_batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),   # sampler + shuffle=True → error
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.data.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=per_gpu_batch,
        sampler=val_sampler,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.data.num_workers > 0),
    )

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train MotionPlex (single / DDP)")
    parser.add_argument("--config", default="configs/base.yaml",
                        help="Path to OmegaConf YAML config")
    parser.add_argument("--resume", default="",
                        help="Checkpoint .pt path to resume from")
    parser.add_argument("overrides", nargs="*",
                        help="OmegaConf dot-notation overrides, e.g. training.epochs=50")
    args = parser.parse_args()

    # --- DDP init ---
    local_rank, world_size, device = init_distributed()
    is_main = (local_rank == 0)

    # --- Config ---
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    # Seed — offset by rank for independent data shuffling
    import random, numpy as np
    seed = cfg.project.seed + local_rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if is_main:
        print(f"\n{'='*60}")
        print(f"  MotionPlex Training")
        print(f"  Config     : {args.config}")
        print(f"  Device     : {device}")
        print(f"  World size : {world_size}")
        print(f"  Global batch: {cfg.data.batch_size}  "
              f"(per GPU: {max(1, cfg.data.batch_size // world_size)})")
        print(f"  Epochs     : {cfg.training.epochs}")
        print(f"  AMP        : {cfg.training.amp}")
        print(f"{'='*60}\n")
        os.makedirs("logs", exist_ok=True)

    # --- Data ---
    train_loader, val_loader = build_loaders(cfg, world_size, local_rank)

    # --- Model ---
    from src.models.core.motionplex import MotionPlex
    model = MotionPlex(cfg)
    if is_main:
        print(f"[train.py] Total parameters: {model.count_parameters():,}")

    # --- Trainer ---
    from src.training.trainer import MotionPlexTrainer
    trainer = MotionPlexTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        local_rank=local_rank,
    )

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        start_epoch = trainer.load_checkpoint(args.resume) + 1

    # --- Train ---
    trainer.fit(start_epoch=start_epoch)

    # --- Cleanup ---
    cleanup_distributed()


if __name__ == "__main__":
    main()
