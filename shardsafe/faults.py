"""Deterministic fault injection for tests and demos.

Set ``SHARDSAFE_FAULT`` to ``<point>:<step>:<rank>`` and the named rank dies
with ``os._exit(FAULT_EXIT_CODE)`` (no cleanup, no flush, like a SIGKILL or a
node loss) when it reaches that point at that step. Points:

* ``train_step``        before the forward pass of the given step
* ``after_shard_write`` after this rank's shard is on disk, before the manifest
* ``before_commit``     rank 0 only: after manifest written, before the rename

A fault fires at most once per run directory: a marker file is written first,
so the restarted worker does not crash again at the same place.
"""

from __future__ import annotations

import os
from pathlib import Path

FAULT_EXIT_CODE = 137  # what a SIGKILLed process reports through a shell


def maybe_fire(point: str, *, step: int, rank: int) -> None:
    spec = os.environ.get("SHARDSAFE_FAULT")
    if not spec:
        return
    try:
        f_point, f_step, f_rank = spec.split(":")
    except ValueError as e:
        raise ValueError(f"SHARDSAFE_FAULT must be point:step:rank, got {spec!r}") from e
    if f_point != point or int(f_step) != step or int(f_rank) != rank:
        return
    marker_dir = Path(os.environ.get("SHARDSAFE_FAULT_DIR", "."))
    marker = marker_dir / f".fault_fired_{point}_{step}_{rank}"
    if marker.exists():
        return
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("1")
    print(f"[fault] rank {rank} crashing at {point} step {step}", flush=True)
    os._exit(FAULT_EXIT_CODE)
