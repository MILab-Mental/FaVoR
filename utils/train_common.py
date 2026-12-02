"""Shared lightweight utilities for distributed training and checkpointing."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def dist_state():
    """Return ``(distributed, rank, world_size)``."""
    enabled = dist.is_available() and dist.is_initialized()
    if not enabled:
        return False, 0, 1
    return True, dist.get_rank(), dist.get_world_size()


def unwrap_model(model):
    """Return the underlying module if wrapped in DistributedDataParallel."""
    return model.module if isinstance(model, DistributedDataParallel) else model


def atomic_torch_save(payload, path):
    """Atomically save a torch checkpoint using a PID-suffixed temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def reduce_scalar(value, device, distributed=None, world_size=None):
    """All-reduce a scalar mean across ranks and return a Python float."""
    if distributed is None or world_size is None:
        distributed, _, world_size = dist_state()
    if not distributed:
        return float(value.detach().item() if torch.is_tensor(value) else value)
    if torch.is_tensor(value):
        tensor = value.detach().to(device=device, dtype=torch.float32).clone()
    else:
        tensor = torch.tensor(float(value), device=device, dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float((tensor / max(1, int(world_size))).item())


def grads_are_finite(modules_or_params):
    """Return True iff every non-None gradient tensor is completely finite.

    Accepts a module, dict of modules, or iterable of parameters/modules.
    Used to avoid poisoning gradient EMA buffers (e.g. Grokfast) on FP16 overflow steps.
    """
    if isinstance(modules_or_params, dict):
        items = modules_or_params.values()
    elif isinstance(modules_or_params, torch.nn.Module):
        items = (modules_or_params,)
    else:
        items = modules_or_params

    for item in items:
        params = item.parameters() if isinstance(item, torch.nn.Module) else (item,)
        for param in params:
            grad = param.grad
            if grad is not None and not bool(torch.isfinite(grad).all()):
                return False
    return True
