"""Measure step time, checkpoint write time and per-rank checkpoint size for
DDP vs FSDP on whatever hardware this runs on. Prints a Markdown table.

    python scripts/bench.py --nproc 2 4 --dim 512 --depth 8

Numbers are only meaningful for the machine they were measured on; the README
says which machine produced the table it shows.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(nproc: int, strategy: str, args) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable, "-m", "shardsafe.launch", "--nproc", str(nproc), "--",
            "--strategy", strategy, "--run-dir", tmp, "--steps", str(args.steps),
            "--ckpt-every", str(args.ckpt_every), "--dim", str(args.dim), "--hidden", str(4 * args.dim),
            "--depth", str(args.depth), "--global-batch", str(args.global_batch), "--backend", args.backend,
        ]
        env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"))
        out = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True, check=True).stdout
        saves = [float(s) for s in re.findall(r"saved in ([0-9.]+)s", out)]
        steps = [json.loads(l)["step_s"] for l in (Path(tmp) / "metrics.jsonl").read_text().splitlines()]
        latest = sorted((Path(tmp) / "ckpt").glob("step_*"))[-1]
        manifest = json.loads((latest / "manifest.json").read_text())
        sizes = [f["bytes"] for f in manifest["files"]]
    return {
        "nproc": nproc,
        "strategy": strategy,
        "step_ms": 1000 * statistics.median(steps[2:]),  # skip warm-up steps
        "save_ms": 1000 * statistics.median(saves),
        "max_rank_mb": max(sizes) / 2**20,
        "total_mb": sum(sizes) / 2**20,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nproc", type=int, nargs="+", default=[2, 4])
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--backend", default="auto")
    args = p.parse_args()

    n_params = args.depth * (2 * args.dim * 4 * args.dim + 5 * args.dim + 4 * args.dim) + 32 * args.dim + 10 * args.dim
    print(f"machine: {platform.platform()}, {os.cpu_count()} logical CPUs, python {platform.python_version()}")
    print(f"model: ~{n_params / 1e6:.1f}M params (dim={args.dim}, depth={args.depth}), AdamW, fp32\n")
    print("| ranks | strategy | median step (ms) | median checkpoint save (ms) | largest rank file (MB) | total on disk (MB) |")
    print("|---:|---|---:|---:|---:|---:|")
    for n in args.nproc:
        for s in ("ddp", "fsdp"):
            r = run(n, s, args)
            print(f"| {n} | {s} | {r['step_ms']:.1f} | {r['save_ms']:.1f} | {r['max_rank_mb']:.1f} | {r['total_mb']:.1f} |", flush=True)


if __name__ == "__main__":
    main()
