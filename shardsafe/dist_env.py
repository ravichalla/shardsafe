"""Process-group bring-up and small helpers shared by every module.

Workers are configured through the same environment variables torchrun uses
(RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT), so the training
script runs unchanged under ``torchrun`` or under ``shardsafe.launch``.
"""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistEnv:
    rank: int
    world_size: int
    local_rank: int
    backend: str
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def pick_backend(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "nccl" if torch.cuda.is_available() else "gloo"


def init_distributed(backend: str = "auto", timeout_s: float = 120.0) -> DistEnv:
    """Initialise the default process group from torchrun-style env vars.

    With WORLD_SIZE unset we still create a 1-rank gloo group, which keeps the
    training loop free of ``if distributed:`` branches.
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    backend = pick_backend(backend)
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if not dist.is_initialized():
        kwargs = {}
        if backend == "nccl":
            # Binds the communicator to this rank's GPU up front, which avoids a
            # lazy (and occasionally wrong-device) NCCL init on first collective.
            kwargs["device_id"] = device
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            timeout=_dt.timedelta(seconds=timeout_s),
            **kwargs,
        )
    return DistEnv(rank, world_size, local_rank, backend, device)


def shutdown() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
