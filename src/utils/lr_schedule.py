from __future__ import annotations

import math


def adjust_learning_rate(param_group, LR, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup.

    Supports per-group differential LR via ``param_group['base_lr']`` and relative
    ``args.min_lr_ratio``, with safe guards when ``warmup_epochs == 0`` or
    ``num_epochs <= warmup_epochs``.
    """
    base_lr = float(param_group.get("base_lr", LR))
    use_relative_min = (
        "base_lr" in param_group
        or float(getattr(args, "lr_gnn", 0.0)) > 0.0
        or str(getattr(args, "rg_grag", "False")).lower() == "true"
    )
    if use_relative_min:
        min_lr = base_lr * float(getattr(args, "min_lr_ratio", 0.05))
    else:
        min_lr = min(5e-6, base_lr)

    warmup = float(getattr(args, "warmup_epochs", 0.0))
    total = float(getattr(args, "num_epochs", 1.0))

    if warmup > 0.0 and epoch < warmup:
        lr = base_lr * (epoch / warmup)
    elif total <= warmup:
        lr = base_lr
    else:
        progress = min(1.0, max(0.0, (epoch - warmup) / (total - warmup)))
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))

    param_group["lr"] = lr
    return lr


def adjust_all_learning_rates(optimizer, default_lr, epoch, args) -> list[float]:
    """Update learning rates for every parameter group in ``optimizer``."""
    return [
        adjust_learning_rate(group, default_lr, epoch, args)
        for group in optimizer.param_groups
    ]
