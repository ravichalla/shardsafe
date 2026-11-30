"""Run a function on N gloo ranks in fresh processes and collect results."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world, port, fn, out_dir, args):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        result = fn(rank, world, *args)
        torch.save(result, Path(out_dir) / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


def run_ranks(fn, world: int, tmp_path, *args):
    out = Path(tmp_path) / f"results_{fn.__name__}_{world}"
    out.mkdir(parents=True, exist_ok=True)
    mp.spawn(_entry, args=(world, _free_port(), fn, str(out), args), nprocs=world, join=True)
    return [torch.load(out / f"{r}.pt", weights_only=False) for r in range(world)]


def launch(nproc: int, train_args: list[str], env_extra: dict | None = None, timeout=240, launcher_args=()):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env.pop("SHARDSAFE_FAULT", None)
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "shardsafe.launch", "--nproc", str(nproc), *launcher_args, "--", *train_args],
        env=env, capture_output=True, text=True, timeout=timeout, cwd=REPO,
    )


def losses(run_dir) -> dict[int, float]:
    """Last logged loss per step (a resumed run re-logs the steps it redid)."""
    import json

    out = {}
    for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines():
        rec = json.loads(line)
        out[rec["step"]] = rec["loss"]
    return out
