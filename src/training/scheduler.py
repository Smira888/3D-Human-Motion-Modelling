"""
Learning-rate scheduling utilities for MotionPlex.
"""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(optimiser: Optimizer, cfg) -> LambdaLR:
    """Build a per-epoch linear LR decay scheduler.

    Given a decay factor ``d`` per epoch:
        lr_t = lr_0 * d^t

    This is equivalent to exponential decay.

    Args:
        optimiser: The PyTorch optimiser to schedule.
        cfg: OmegaConf config with ``training.lr_decay_per_epoch``.

    Returns:
        ``LambdaLR`` scheduler instance.
    """
    decay = cfg.training.lr_decay_per_epoch

    def lr_lambda(epoch: int) -> float:
        return decay ** epoch

    return LambdaLR(optimiser, lr_lambda=lr_lambda)
