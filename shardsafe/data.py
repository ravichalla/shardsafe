"""A stateless, resumable distributed sampler.

The indices for global step ``s`` are a pure function of (seed, epoch, s), so
resuming at step ``s`` needs no saved iterator state and cannot drift: every
rank recomputes the same permutation and slices out its part of the global
batch. This also makes resume independent of world size, because the global
batch is fixed and only the per-rank slice changes.
"""

from __future__ import annotations

import torch


class StepSampler:
    def __init__(self, dataset_size: int, global_batch: int, seed: int, rank: int, world_size: int):
        if global_batch % world_size:
            raise ValueError(f"global_batch={global_batch} not divisible by world_size={world_size}")
        if global_batch > dataset_size:
            raise ValueError("global_batch larger than dataset")
        self.n = dataset_size
        self.global_batch = global_batch
        self.seed = seed
        self.rank = rank
        self.world = world_size
        self.steps_per_epoch = dataset_size // global_batch  # drop_last
        self._cache: tuple[int, torch.Tensor] | None = None

    def _perm(self, epoch: int) -> torch.Tensor:
        if self._cache is None or self._cache[0] != epoch:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
            self._cache = (epoch, torch.randperm(self.n, generator=g))
        return self._cache[1]

    def position(self, step: int) -> tuple[int, int]:
        return divmod(step, self.steps_per_epoch)

    def indices(self, step: int) -> torch.Tensor:
        epoch, batch_in_epoch = self.position(step)
        start = batch_in_epoch * self.global_batch
        global_idx = self._perm(epoch)[start : start + self.global_batch]
        per_rank = self.global_batch // self.world
        return global_idx[self.rank * per_rank : (self.rank + 1) * per_rank]
