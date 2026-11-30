"""End-to-end: crash workers at the worst moments and check that the job
resumes from a good checkpoint and produces the same losses as a run that
never crashed."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from shardsafe.checkpoint import CheckpointError, CheckpointManager
from tests.helpers import REPO, launch, losses, run_ranks

COMMON = ["--steps", "30", "--ckpt-every", "10", "--global-batch", "48", "--depth", "3"]


def _run(tmp_path, name, nproc, strategy, fault=None, extra=()):
    run_dir = tmp_path / name
    env = {"SHARDSAFE_FAULT": fault} if fault else {}
    res = launch(nproc, ["--strategy", strategy, "--run-dir", str(run_dir), *COMMON, *extra], env)
    assert res.returncode == 0, res.stdout + res.stderr
    return run_dir, res.stdout


@pytest.fixture(scope="module")
def baselines(tmp_path_factory):
    base = tmp_path_factory.mktemp("baseline")
    return {s: losses(_run(base, s, 2, s)[0]) for s in ("ddp", "fsdp")}


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_worker_crash_mid_training_resumes_exactly(tmp_path, baselines, strategy):
    run_dir, out = _run(tmp_path, "crash", 2, strategy, fault="train_step:17:1")
    assert "rank 1 exited with 137" in out
    assert "restored step 10" in out
    got = losses(run_dir)
    assert got.keys() == baselines[strategy].keys()
    # same world size, same reduction order, RNG restored: bit-identical
    assert got == baselines[strategy]


@pytest.mark.parametrize("fault", ["after_shard_write:20:1", "before_commit:20:0"])
def test_crash_during_checkpoint_write_keeps_previous(tmp_path, baselines, fault):
    run_dir, out = _run(tmp_path, "crash_save", 2, "fsdp", fault=fault)
    # the half-written step-20 checkpoint was never committed, so the restart
    # had to fall back to step 10
    assert "restored step 10" in out
    assert losses(run_dir) == baselines["fsdp"]
    names = sorted(p.name for p in (run_dir / "ckpt").iterdir())
    assert names == ["step_00000010", "step_00000020", "step_00000030"]


def test_corrupt_latest_checkpoint_is_skipped(tmp_path, baselines):
    run_dir, _ = _run(tmp_path, "corrupt", 2, "fsdp", extra=["--steps", "20"])
    shard = run_dir / "ckpt" / "step_00000020" / "rank_00001.pt"
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0xFF  # one flipped byte
    shard.write_bytes(bytes(data))

    with pytest.raises(CheckpointError, match="sha256 mismatch"):
        CheckpointManager.verify(shard.parent)

    _, out = _run(tmp_path, "corrupt", 2, "fsdp")  # continue to step 30
    assert "skipping step 20" in out and "restored step 10" in out
    assert losses(run_dir) == baselines["fsdp"]


def test_elastic_resume_with_fewer_ranks(tmp_path, baselines):
    """Save with 4 FSDP ranks, lose two, resume on 2. Shards (and AdamW
    moments) are re-cut for the new world size. Reduction order changes with
    world size, so we compare with a tolerance rather than bit-for-bit."""
    run_dir = tmp_path / "elastic"
    # 4 ranks; rank 3 dies at step 25 and we allow no restarts, so the job
    # stops with step 20 as its newest checkpoint.
    res = launch(4, ["--strategy", "fsdp", "--run-dir", str(run_dir), *COMMON, "--dropout", "0"],
                 {"SHARDSAFE_FAULT": "train_step:25:3"}, launcher_args=["--max-restarts", "0"])
    assert res.returncode == 1 and "giving up" in res.stdout, res.stdout + res.stderr
    _, out = _run(tmp_path, "elastic", 2, "fsdp", extra=["--dropout", "0"])
    assert "resharded FSDP state 4 -> 2 ranks" in out
    ref_dir, _ = _run(tmp_path, "elastic_ref", 2, "fsdp", extra=["--dropout", "0"])
    got, ref = losses(run_dir), losses(ref_dir)
    assert "restored step 20" in out
    for step in range(1, 31):
        assert abs(got[step] - ref[step]) < 1e-4, (step, got[step], ref[step])


def _children(pid: int) -> list[int]:
    kids = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = open(f"/proc/{entry}/stat").read()
            except OSError:
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == pid:
                kids.append(int(entry))
    return sorted(kids)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses /proc to find worker pids")
def test_sigterm_preemption_checkpoints_and_restarts(tmp_path, baselines):
    """SIGTERM one worker (what a cluster scheduler sends before evicting a
    node). All ranks agree at the next step boundary, save an off-schedule
    checkpoint, exit 75, and the launcher restarts without counting a failure
    (--max-restarts 0 proves that)."""
    run_dir = tmp_path / "preempt"
    env = os.environ.copy()
    env.update(PYTHONPATH=str(REPO), OMP_NUM_THREADS="1")
    env.pop("SHARDSAFE_FAULT", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "shardsafe.launch", "--nproc", "2", "--max-restarts", "0", "--",
         "--strategy", "fsdp", "--run-dir", str(run_dir), *COMMON, "--step-sleep", "0.05"],
        env=env, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    metrics = run_dir / "metrics.jsonl"
    deadline = time.time() + 120
    while time.time() < deadline:
        if metrics.exists() and len(metrics.read_text().splitlines()) >= 13:
            break
        time.sleep(0.05)
    workers = _children(proc.pid)
    assert len(workers) == 2
    os.kill(workers[-1], signal.SIGTERM)
    out, _ = proc.communicate(timeout=180)
    assert proc.returncode == 0, out
    assert "preempted; restarting" in out
    resumed = [int(m) for m in __import__("re").findall(r"restored step (\d+)", out)]
    assert len(resumed) == 1 and 13 <= resumed[0] < 20, out
    assert losses(run_dir) == baselines["fsdp"]


def test_manifest_rejects_path_escape(tmp_path):
    ck = tmp_path / "step_00000001"
    ck.mkdir()
    (tmp_path / "evil.pt").write_bytes(b"x")
    (ck / "manifest.json").write_text(json.dumps({
        "schema": "shardsafe.ckpt/v1", "step": 1, "world_size": 1,
        "files": [{"file": "../evil.pt", "rank": 0, "sha256": "0" * 64, "bytes": 1}],
    }))
    with pytest.raises(CheckpointError, match="escapes"):
        CheckpointManager.verify(ck)


def _roundtrip(rank, world, root):
    mgr = CheckpointManager(root, rank, world, keep_last=2)
    for step in (1, 2, 3):
        mgr.save(step, {"rank": rank, "w": torch.full((4,), float(step * 10 + rank))})
    path = mgr.find_latest_valid()
    return path.name, CheckpointManager.load_rank_file(path, rank), [s for s, _ in mgr.committed()]


def test_save_load_and_retention(tmp_path):
    for rank, (name, state, kept) in enumerate(run_ranks(_roundtrip, 3, tmp_path, str(tmp_path / "ck"))):
        assert name == "step_00000003"
        assert torch.equal(state["w"], torch.full((4,), 30.0 + rank))
        assert kept == [3, 2]
