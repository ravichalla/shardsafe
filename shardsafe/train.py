"""Training entry point: DDP or FSDP, with periodic sharded checkpoints and
automatic resume.

Run under the bundled supervisor (restarts the whole job when a worker dies)::

    python -m shardsafe.launch --nproc 4 --max-restarts 3 -- \
        --strategy fsdp --steps 200 --ckpt-every 20 --run-dir runs/demo

or under torchrun, which gives the same restart semantics::

    torchrun --nproc-per-node 4 --max-restarts 3 -m shardsafe.train \
        --strategy fsdp --steps 200 --ckpt-every 20 --run-dir runs/demo

Every (re)start looks for the newest *verified* checkpoint in
``<run-dir>/ckpt`` and continues from it, so a crash costs at most
``ckpt-every`` steps of work.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import faults, rng
from .checkpoint import CheckpointManager
from .data import StepSampler
from .ddp import DistributedDataParallel
from .dist_env import DistEnv, init_distributed, shutdown
from .fsdp import FullyShardedUnit, flat_units, fully_shard, reshard_flat
from .model import Block, ResidualMLP, make_dataset

PREEMPTED_EXIT_CODE = 75  # EX_TEMPFAIL: "saved, please restart me"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", choices=["ddp", "fsdp", "none"], default="fsdp")
    p.add_argument("--backend", default="auto", help="auto | gloo | nccl")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dataset-size", type=int, default=8192)
    p.add_argument("--ckpt-every", type=int, default=10)
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--run-dir", default="runs/default")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--step-sleep", type=float, default=0.0, help="artificial per-step delay (demos/tests)")
    return p.parse_args(argv)


# ---------------------------------------------------------------- build
def build(args, env: DistEnv):
    torch.manual_seed(args.seed)  # identical init on every rank; wrappers also broadcast
    model = ResidualMLP(dim=args.dim, hidden=args.hidden, depth=args.depth, dropout=args.dropout).to(env.device)
    if args.strategy == "ddp":
        model = DistributedDataParallel(model)
    elif args.strategy == "fsdp":
        model = fully_shard(model, unit_types=(Block,))
    elif env.world_size != 1:
        raise SystemExit("--strategy none is single-process only")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * torch.pi)).item())

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return model, opt, sched


# ------------------------------------------------------------ checkpoint state
def collect_state(args, env, model, opt, sched, step: int) -> dict:
    state = {"step": step, "sched": sched.state_dict(), "rng": rng.capture()}
    if args.strategy == "fsdp" or env.rank == 0:
        # FSDP: every rank owns a distinct shard of params + optimizer state.
        # DDP: replicas are identical, so only rank 0 writes them.
        state["model"] = model.state_dict()
        state["optim"] = opt.state_dict()
    return state


def _reshard_fsdp(old: list[dict], model, env) -> tuple[dict, dict]:
    """Rebuild this rank's model + AdamW state from a checkpoint written with a
    different world size."""
    units = flat_units(model)
    names = [n for n, _ in model.named_parameters()]
    numel_by_name = {n: u.meta.numel for n, u in zip(names, units)}

    new_model = {}
    for key, val in old[0]["model"].items():
        if key in numel_by_name:
            new_model[key] = reshard_flat([o["model"][key] for o in old], numel_by_name[key], env.world_size, env.rank)
        else:  # replicated buffer
            new_model[key] = val

    new_optim = copy.deepcopy(old[0]["optim"])
    for idx, st in new_optim["state"].items():
        old_shard = old[0]["model"][names[idx]].numel()
        for k, v in st.items():
            if torch.is_tensor(v) and v.dim() == 1 and v.numel() == old_shard:
                st[k] = reshard_flat([o["optim"]["state"][idx][k] for o in old], units[idx].meta.numel, env.world_size, env.rank)
    return new_model, new_optim


def restore(args, env, model, opt, sched, ckpt: CheckpointManager, log) -> int:
    path = ckpt.find_latest_valid(log=log)
    if path is None:
        log("[resume] no valid checkpoint, starting from step 0")
        return 0
    manifest = ckpt.read_manifest(path)
    old_world = manifest["world_size"]
    if manifest["meta"].get("strategy") != args.strategy:
        raise SystemExit(f"checkpoint strategy {manifest['meta'].get('strategy')} != {args.strategy}")

    mine = ckpt.load_rank_file(path, env.rank, manifest) if env.rank < old_world else None
    if args.strategy == "fsdp":
        if old_world == env.world_size:
            model_sd, optim_sd = mine["model"], mine["optim"]
        else:
            old = [ckpt.load_rank_file(path, r, manifest) for r in range(old_world)]
            model_sd, optim_sd = _reshard_fsdp(old, model, env)
            log(f"[resume] resharded FSDP state {old_world} -> {env.world_size} ranks")
        model.load_state_dict(model_sd)
        opt.load_state_dict(optim_sd)
    else:
        r0 = mine if env.rank == 0 else ckpt.load_rank_file(path, 0, manifest)
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["optim"])

    ref = mine or ckpt.load_rank_file(path, 0, manifest)
    sched.load_state_dict(ref["sched"])
    if mine is not None:
        rng.restore(mine["rng"])
    else:
        # A rank that did not exist before has no RNG history; derive one.
        torch.manual_seed(args.seed * 7919 + env.rank * 104729 + manifest["step"])
    step = int(ref["step"])
    log(f"[resume] restored step {step} from {path.name} (written by {old_world} ranks)")
    return step


# --------------------------------------------------------------- preemption
class Preemption:
    """SIGTERM sets a flag; ranks agree on it at step boundaries via an
    all-reduce so they all checkpoint at the same step and exit together."""

    def __init__(self):
        self.flag = False
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum, frame):
        self.flag = True

    def agreed(self, device) -> bool:
        t = torch.tensor([1.0 if self.flag else 0.0], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())


# --------------------------------------------------------------------- main
def main(argv=None) -> int:
    args = parse_args(argv)
    env = init_distributed(args.backend)
    run_dir = Path(args.run_dir)
    os.environ.setdefault("SHARDSAFE_FAULT_DIR", str(run_dir))
    attempt = int(os.environ.get("SHARDSAFE_ATTEMPT", os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")))

    def log(msg: str) -> None:
        if env.is_main:
            print(msg, flush=True)

    model, opt, sched = build(args, env)
    ckpt = CheckpointManager(run_dir / "ckpt", env.rank, env.world_size, keep_last=args.keep_last)
    start = 0 if args.no_resume else restore(args, env, model, opt, sched, ckpt, log)

    x_all, y_all = make_dataset(args.dataset_size, seed=args.seed + 1234)
    x_all, y_all = x_all.to(env.device), y_all.to(env.device)
    sampler = StepSampler(args.dataset_size, args.global_batch, args.seed, env.rank, env.world_size)
    preempt = Preemption()
    metrics = open(run_dir / "metrics.jsonl", "a") if env.is_main else None
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    step = start
    try:
        while step < args.steps:
            if preempt.agreed(env.device):
                t0 = time.perf_counter()
                ckpt.save(step, collect_state(args, env, model, opt, sched, step), meta={"strategy": args.strategy, "reason": "preempt"})
                log(f"[preempt] saved step {step} in {time.perf_counter() - t0:.3f}s, exiting {PREEMPTED_EXIT_CODE}")
                return PREEMPTED_EXIT_CODE

            faults.maybe_fire("train_step", step=step, rank=env.rank)
            t0 = time.perf_counter()
            idx = sampler.indices(step)
            loss = loss_fn(model(x_all[idx]), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # DDP all-reduce / FSDP reduce-scatter happen in here
            opt.step()
            sched.step()
            step += 1

            global_loss = loss.detach().clone()
            dist.all_reduce(global_loss)
            global_loss /= env.world_size
            step_s = time.perf_counter() - t0
            if metrics:
                epoch, _ = sampler.position(step - 1)
                metrics.write(json.dumps({
                    "step": step, "loss": global_loss.item(), "epoch": epoch,
                    "attempt": attempt, "world_size": env.world_size, "step_s": round(step_s, 5),
                }) + "\n")
                metrics.flush()
            if args.step_sleep:
                time.sleep(args.step_sleep)

            if step % args.ckpt_every == 0 or step == args.steps:
                t0 = time.perf_counter()
                ckpt.save(step, collect_state(args, env, model, opt, sched, step), meta={"strategy": args.strategy})
                log(f"[ckpt] step {step} loss {global_loss.item():.4f} saved in {time.perf_counter() - t0:.3f}s")
        return 0
    finally:
        if metrics:
            metrics.close()
        shutdown()


if __name__ == "__main__":
    sys.exit(main())
