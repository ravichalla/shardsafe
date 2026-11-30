"""DDP and FSDP must compute the same thing as one process on the full batch."""

import pytest
import torch
import torch.distributed as dist

from shardsafe.collectives import all_gather_flat, reduce_scatter_mean
from shardsafe.ddp import DistributedDataParallel
from shardsafe.fsdp import FullyShardedUnit, fully_shard, full_state_dict, reshard_flat
from shardsafe.model import Block, ResidualMLP, make_dataset
from tests.helpers import run_ranks

GLOBAL_BATCH = 24  # divisible by 1, 2, 3, 4
STEPS = 5


def _model():
    torch.manual_seed(0)
    return ResidualMLP(dim=16, hidden=40, depth=3, dropout=0.0)


def _batch(step):
    x, y = make_dataset(256, seed=7)
    s = step * GLOBAL_BATCH
    return x[s : s + GLOBAL_BATCH], y[s : s + GLOBAL_BATCH]


def _reference():
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for step in range(STEPS):
        x, y = _batch(step)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, losses


def _local(rank, world, step):
    x, y = _batch(step)
    per = GLOBAL_BATCH // world
    return x[rank * per : (rank + 1) * per], y[rank * per : (rank + 1) * per]


def _global_loss(loss):
    t = loss.detach().clone()
    dist.all_reduce(t)
    return (t / dist.get_world_size()).item()


# ------------------------------------------------------------------ collectives
def _collectives(rank, world):
    shard = torch.arange(5, dtype=torch.float64) + 10 * rank
    gathered = all_gather_flat(shard)
    full = torch.arange(world * 3, dtype=torch.float64) * (rank + 1)
    return gathered, reduce_scatter_mean(full)


@pytest.mark.parametrize("world", [2, 3])
def test_collectives(tmp_path, world):
    results = run_ranks(_collectives, world, tmp_path)
    expect_gather = torch.cat([torch.arange(5, dtype=torch.float64) + 10 * r for r in range(world)])
    scale = sum(r + 1 for r in range(world)) / world
    full = torch.arange(world * 3, dtype=torch.float64) * scale
    for rank, (gathered, rs) in enumerate(results):
        assert torch.equal(gathered, expect_gather)
        torch.testing.assert_close(rs, full[rank * 3 : (rank + 1) * 3])


def test_reshard_flat_roundtrip():
    numel = 23
    data = torch.randn(numel)
    for old_w in (1, 2, 3, 4):
        padded = -(-numel // old_w) * old_w
        old = torch.nn.functional.pad(data, (0, padded - numel)).view(old_w, -1)
        for new_w in (1, 2, 3, 5):
            pieces = [reshard_flat(list(old), numel, new_w, r) for r in range(new_w)]
            assert torch.equal(torch.cat(pieces)[:numel], data)


# -------------------------------------------------------------------------- DDP
def _ddp(rank, world, bucket_cap_mb):
    if rank == 0:
        local = _model()  # same init as the reference
    else:
        torch.manual_seed(100 + rank)  # deliberately different: the broadcast must fix it
        local = ResidualMLP(dim=16, hidden=40, depth=3, dropout=0.0)
    model = DistributedDataParallel(local, bucket_cap_mb=bucket_cap_mb)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses, first_grads = [], None
    for step in range(STEPS):
        x, y = _local(rank, world, step)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        if first_grads is None:
            first_grads = {n: p.grad.clone() for n, p in model.module.named_parameters()}
        opt.step()
        losses.append(_global_loss(loss))
    return model.state_dict(), losses, first_grads, len(model.buckets)


@pytest.mark.parametrize("world,bucket_mb", [(2, 25.0), (3, 0.001), (4, 0.01)])
def test_ddp_matches_single_process(tmp_path, world, bucket_mb):
    ref_state, ref_losses = _reference()
    ref_model = _model()
    x, y = _batch(0)
    torch.nn.functional.cross_entropy(ref_model(x), y).backward()
    ref_grads = {n: p.grad for n, p in ref_model.named_parameters()}

    results = run_ranks(_ddp, world, tmp_path, bucket_mb)
    for state, losses, grads, n_buckets in results:
        if bucket_mb < 1:
            assert n_buckets > 1, "tiny bucket cap should force several buckets"
        for n, g in ref_grads.items():
            torch.testing.assert_close(grads[n], g, atol=1e-6, rtol=1e-5)
        for k, v in ref_state.items():
            torch.testing.assert_close(state[k], v, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.tensor(losses), torch.tensor(ref_losses), atol=1e-5, rtol=1e-5)
    # replicas stay bit-identical to each other
    for k in results[0][0]:
        for other in results[1:]:
            assert torch.equal(results[0][0][k], other[0][k])


def _ddp_no_sync(rank, world):
    model = DistributedDataParallel(_model())
    x, y = _local(rank, world, 0)
    half = x.shape[0] // 2
    with model.no_sync():
        (torch.nn.functional.cross_entropy(model(x[:half]), y[:half]) / 2).backward()
    (torch.nn.functional.cross_entropy(model(x[half:]), y[half:]) / 2).backward()
    return {n: p.grad.clone() for n, p in model.module.named_parameters()}


def test_ddp_no_sync_accumulation(tmp_path):
    ref = _model()
    x, y = _batch(0)
    torch.nn.functional.cross_entropy(ref(x), y).backward()
    for grads in run_ranks(_ddp_no_sync, 2, tmp_path):
        for n, p in ref.named_parameters():
            torch.testing.assert_close(grads[n], p.grad, atol=1e-6, rtol=1e-5)


# ------------------------------------------------------------------------- FSDP
def _fsdp(rank, world, reshard):
    model = fully_shard(_model(), unit_types=(Block,))
    for m in model.modules():
        if isinstance(m, FullyShardedUnit) and m is not model:
            m.reshard_after_forward = reshard
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    shard_sizes = [p.numel() for p in model.parameters()]
    losses = []
    for step in range(STEPS):
        x, y = _local(rank, world, step)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(_global_loss(loss))
    return full_state_dict(model), losses, shard_sizes


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("reshard", [True, False])
def test_fsdp_matches_single_process(tmp_path, world, reshard):
    ref_state, ref_losses = _reference()
    results = run_ranks(_fsdp, world, tmp_path, reshard)
    total = sum(v.numel() for v in ref_state.values())
    for full, losses, shard_sizes in results:
        assert full.keys() == ref_state.keys()
        for k, v in ref_state.items():
            torch.testing.assert_close(full[k], v, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.tensor(losses), torch.tensor(ref_losses), atol=1e-5, rtol=1e-5)
        # each rank holds ~1/world of the parameters (plus at most world-1 pad per unit)
        assert sum(shard_sizes) <= total / world + len(shard_sizes) * world


def _fsdp_dropout_regather(rank, world):
    """With dropout on, the backward-time re-gather/recompute must replay the
    same dropout mask, or gradients silently stop matching the forward."""
    torch.manual_seed(0)
    a = fully_shard(ResidualMLP(dim=16, hidden=40, depth=2, dropout=0.5), (Block,))
    torch.manual_seed(0)
    b = fully_shard(ResidualMLP(dim=16, hidden=40, depth=2, dropout=0.5), (Block,))
    for m in b.modules():
        if isinstance(m, FullyShardedUnit):
            m.reshard_after_forward = False
    x, y = _local(rank, world, 0)
    out = []
    for model in (a, b):
        torch.manual_seed(42 + rank)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        out.append([p.grad.clone() for p in model.parameters()])
    return out


def test_fsdp_recompute_preserves_dropout(tmp_path):
    for with_reshard, without in run_ranks(_fsdp_dropout_regather, 2, tmp_path):
        for g1, g2 in zip(with_reshard, without):
            torch.testing.assert_close(g1, g2)
