"""Data-parallel wrapper written from collectives, with bucketed, overlapped
gradient all-reduce.

What it does, in the order it happens:

1. At construction rank 0 broadcasts every parameter and buffer, so all
   replicas start identical even if they were initialised with different seeds.
2. Parameters are grouped into ~``bucket_cap_mb`` buckets in *reverse*
   registration order, which is roughly the order autograd produces their
   gradients during backward.
3. A post-accumulate-grad hook marks a parameter ready. When a bucket is full
   it is flattened and an async all-reduce is started while backward keeps
   running on earlier layers (communication/computation overlap).
4. Buckets are always *launched in index order* on every rank. Collectives are
   matched by issue order, so letting ranks launch in whatever order their
   gradients happened to finish could pair different buckets and corrupt
   gradients or deadlock.
5. At the end of backward a queued autograd callback waits on every handle,
   divides by world size and copies the averaged values back into ``.grad``.

``no_sync()`` skips communication for gradient-accumulation micro-steps.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn


@dataclass
class _Bucket:
    params: list[nn.Parameter]
    ready: set[int] = field(default_factory=set)
    handle: object | None = None
    flat: torch.Tensor | None = None


class DistributedDataParallel(nn.Module):
    def __init__(self, module: nn.Module, bucket_cap_mb: float = 25.0, process_group=None):
        super().__init__()
        self.module = module
        self.group = process_group
        self.world_size = dist.get_world_size(process_group)
        self._sync_enabled = True
        self._callback_queued = False
        self._next_to_launch = 0

        with torch.no_grad():
            for t in list(module.parameters()) + list(module.buffers()):
                dist.broadcast(t, src=0, group=process_group)

        params = [p for p in module.parameters() if p.requires_grad]
        cap = int(bucket_cap_mb * 1024 * 1024)
        self.buckets: list[_Bucket] = []
        current: list[nn.Parameter] = []
        size = 0
        for p in reversed(params):
            current.append(p)
            size += p.numel() * p.element_size()
            if size >= cap:
                self.buckets.append(_Bucket(current))
                current, size = [], 0
        if current:
            self.buckets.append(_Bucket(current))

        self._where: dict[int, int] = {}
        for b_idx, bucket in enumerate(self.buckets):
            for p in bucket.params:
                self._where[id(p)] = b_idx
                p.register_post_accumulate_grad_hook(self._on_grad_ready)

    # ------------------------------------------------------------------ hooks
    def _on_grad_ready(self, p: nn.Parameter) -> None:
        if not self._sync_enabled:
            return
        if not self._callback_queued:
            torch.autograd.Variable._execution_engine.queue_callback(self._finish)
            self._callback_queued = True
        bucket = self.buckets[self._where[id(p)]]
        bucket.ready.add(id(p))
        self._launch_ready_buckets()

    def _launch(self, bucket: _Bucket) -> None:
        grads = [
            p.grad if p.grad is not None else torch.zeros_like(p) for p in bucket.params
        ]
        bucket.flat = torch.cat([g.reshape(-1) for g in grads])
        bucket.handle = dist.all_reduce(bucket.flat, group=self.group, async_op=True)

    def _launch_ready_buckets(self) -> None:
        while self._next_to_launch < len(self.buckets):
            bucket = self.buckets[self._next_to_launch]
            if len(bucket.ready) < len(bucket.params):
                return
            self._launch(bucket)
            self._next_to_launch += 1

    def _finish(self) -> None:
        # Parameters that received no gradient this step (unused branches) never
        # fire their hook, so launch whatever is left with zeros in their place.
        while self._next_to_launch < len(self.buckets):
            self._launch(self.buckets[self._next_to_launch])
            self._next_to_launch += 1
        for bucket in self.buckets:
            bucket.handle.wait()
            bucket.flat.div_(self.world_size)
            offset = 0
            for p in bucket.params:
                n = p.numel()
                avg = bucket.flat[offset : offset + n].view_as(p)
                if p.grad is None:
                    p.grad = avg.clone()
                else:
                    p.grad.copy_(avg)
                offset += n
            bucket.ready.clear()
            bucket.handle = bucket.flat = None
        self._next_to_launch = 0
        self._callback_queued = False

    # ---------------------------------------------------------------- public
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @contextlib.contextmanager
    def no_sync(self):
        prev, self._sync_enabled = self._sync_enabled, False
        try:
            yield
        finally:
            self._sync_enabled = prev

    # Checkpoints store the unwrapped module's keys, so a DDP checkpoint can be
    # loaded into a plain model (or the other way round) without key surgery.
    def state_dict(self, *args, **kwargs):
        return self.module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        return self.module.load_state_dict(state_dict, strict=strict, assign=assign)
