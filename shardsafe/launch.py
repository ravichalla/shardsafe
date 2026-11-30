"""A small job supervisor: start N workers, and if any of them dies, stop the
rest and restart the whole group, which then resumes from the last good
checkpoint.

This is the same policy torchrun's elastic agent uses (``--max-restarts``):
in a collective-based job one dead rank leaves every other rank blocked in an
all-reduce, so the only sound recovery is to restart the group with a fresh
rendezvous. Each attempt gets a new MASTER_PORT so a half-closed socket from
the previous attempt cannot be reused by mistake.

Exit codes from a worker:
  0                       done
  75 (PREEMPTED_EXIT_CODE) checkpointed on SIGTERM; restart without counting
  anything else           failure; restart while restarts remain
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time

from .train import PREEMPTED_EXIT_CODE


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop(procs: list[subprocess.Popen], grace_s: float) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + grace_s
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def run_group(nproc: int, worker_argv: list[str], attempt: int) -> list[int]:
    port = _free_port()
    procs = []
    for rank in range(nproc):
        env = os.environ.copy()
        env.update(
            RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(nproc),
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
            SHARDSAFE_ATTEMPT=str(attempt),
        )
        env.setdefault("OMP_NUM_THREADS", "1")
        procs.append(subprocess.Popen([sys.executable, "-m", "shardsafe.train", *worker_argv], env=env))

    try:
        while True:
            codes = [p.poll() for p in procs]
            failed = [(r, c) for r, c in enumerate(codes) if c not in (None, 0)]
            if failed:
                rank, code = failed[0]
                if code == PREEMPTED_EXIT_CODE:
                    # Ranks leave the preemption save together; give peers a moment.
                    try:
                        for p in procs:
                            p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    print(f"[launch] rank {rank} exited with {code}; stopping the group", flush=True)
                _stop(procs, grace_s=5.0)
                return [p.returncode for p in procs]
            if all(c == 0 for c in codes):
                return codes
            time.sleep(0.05)
    except KeyboardInterrupt:
        _stop(procs, grace_s=5.0)
        raise


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        split = argv.index("--")
        own, worker_argv = argv[:split], argv[split + 1 :]
    else:
        own, worker_argv = argv, []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--max-restarts", type=int, default=3)
    args = p.parse_args(own)

    failures = 0
    attempt = 0
    while True:
        print(f"[launch] attempt {attempt}: starting {args.nproc} workers", flush=True)
        codes = run_group(args.nproc, worker_argv, attempt)
        attempt += 1
        if all(c == 0 for c in codes):
            print(f"[launch] job finished after {attempt} attempt(s), {failures} failure restart(s)", flush=True)
            return 0
        if PREEMPTED_EXIT_CODE in codes and all(c in (0, PREEMPTED_EXIT_CODE, -signal.SIGTERM) for c in codes):
            print("[launch] preempted; restarting (not counted as a failure)", flush=True)
            continue
        failures += 1
        if failures > args.max_restarts:
            print(f"[launch] giving up after {failures} failures", flush=True)
            return 1
        print(f"[launch] restart {failures}/{args.max_restarts}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
