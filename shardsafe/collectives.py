"""Thin wrappers over the two collectives FSDP needs.

Recent PyTorch supports ``all_gather_into_tensor`` and ``reduce_scatter_tensor``
on both NCCL and gloo. Older gloo builds do not, so each wrapper falls back to
the list-based collective (all_gather) or to all_reduce + slice. The fallback
moves more bytes but gives identical results.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

_FAST_PATH_OK: dict[str, bool] = {}


def _try_fast(name: str, fn) -> bool:
    if _FAST_PATH_OK.get(name) is False:
        return False
    try:
        fn()
    except (RuntimeError, NotImplementedError, AttributeError):
        _FAST_PATH_OK[name] = False
        return False
    _FAST_PATH_OK[name] = True
    return True


def all_gather_flat(shard: torch.Tensor, group=None) -> torch.Tensor:
    """Concatenate every rank's equally sized 1-D shard, in rank order."""
    world = dist.get_world_size(group)
    if world == 1:
        return shard.clone()
    out = torch.empty(world * shard.numel(), dtype=shard.dtype, device=shard.device)
    if _try_fast("all_gather", lambda: dist.all_gather_into_tensor(out, shard.contiguous(), group=group)):
        return out
    parts = [torch.empty_like(shard) for _ in range(world)]
    dist.all_gather(parts, shard.contiguous(), group=group)
    return torch.cat(parts)


def reduce_scatter_mean(full: torch.Tensor, group=None) -> torch.Tensor:
    """Sum ``full`` across ranks, keep this rank's slice, divide by world size."""
    world = dist.get_world_size(group)
    if world == 1:
        return full.clone()
    assert full.numel() % world == 0, "caller must pad to a multiple of world size"
    shard_numel = full.numel() // world
    out = torch.empty(shard_numel, dtype=full.dtype, device=full.device)
    full = full.contiguous()
    if not _try_fast("reduce_scatter", lambda: dist.reduce_scatter_tensor(out, full, group=group)):
        buf = full.clone()
        dist.all_reduce(buf, group=group)
        rank = dist.get_rank(group)
        out.copy_(buf[rank * shard_numel : (rank + 1) * shard_numel])
    return out.div_(world)
