# shardsafe

Data-parallel (DDP) and fully sharded (FSDP / ZeRO-3) training built directly on
`torch.distributed` collectives, with crash-consistent sharded checkpoints and
automatic resume after a worker dies.

The point of the project is the failure path. A worker can be hard-killed in the
middle of a training step, in the middle of writing its checkpoint shard, or in
the instant before the checkpoint is committed. Each time, the job restarts, picks
the newest checkpoint that verifies, and continues. The loss curve is
**bit-identical** to a run that never crashed. That claim is checked by the tests.

```
python -m shardsafe.launch --nproc 4 -- --strategy fsdp --steps 200 --ckpt-every 20 --run-dir runs/demo
```

## What is in here

| Module | What it does |
|---|---|
| `shardsafe/ddp.py` | DDP from collectives. Rank 0 broadcasts the initial weights. Gradients go into ~25 MB buckets in reverse layer order, and each bucket's async all-reduce starts as soon as its last gradient lands, so communication overlaps the rest of backward. Buckets are always **launched in the same order on every rank** (collectives pair up by issue order, so launching out of order would mix up buckets). Also has `no_sync()` for gradient accumulation and handles unused parameters. |
| `shardsafe/fsdp.py` | FSDP from collectives. Each wrapped unit flattens its parameters into one padded flat tensor, and every rank keeps a 1/N slice of it. In forward the slices are all-gathered and installed as views. In backward, a custom autograd function reduce-scatters the gradient so each rank gets the averaged gradient for its own slice only. Non-root units **reshard after forward**: the gather and compute run under non-reentrant activation checkpointing, so the full weights are freed and gathered again during backward. Optimizer state is therefore sharded as well. |
| `shardsafe/checkpoint.py` | Sharded checkpoint format and commit protocol (below). |
| `shardsafe/train.py` | Training loop: AdamW, warmup plus cosine LR, a stateless resumable sampler, RNG capture, graceful SIGTERM preemption, and **elastic resume** (FSDP state saved on N ranks can be resumed on M ranks). |
| `shardsafe/launch.py` | A small supervisor using the same policy as torchrun's `--max-restarts`. It runs N workers, and if one dies it stops the rest and restarts the group on a fresh rendezvous port. A preemption exit (75) restarts the group without counting as a failure. |
| `shardsafe/faults.py` | Deterministic fault injection: `SHARDSAFE_FAULT=<point>:<step>:<rank>` makes that rank `os._exit(137)` at that point, the same effect as a SIGKILL or a lost node. |

The training script reads torchrun's environment variables, so
`torchrun --nproc-per-node 8 --max-restarts 3 -m shardsafe.train ...` also works.

## Checkpoint design

```
ckpt/
  step_00000040/          committed
    manifest.json         schema, step, world_size, sha256 + bytes for every rank file
    rank_00000.pt
    rank_00001.pt
  .staging_step_00000050/ in flight: never read; deleted by the next save
```

1. Every rank writes **its own** file in parallel (`tmp`, then `fsync`, then `os.replace`) and hashes it. No tensors are gathered onto rank 0.
2. `all_gather_object` collects the hashes. Rank 0 writes `manifest.json` atomically and fsyncs the directory.
3. Rank 0 renames `.staging_step_X` to `step_X`. **This rename is the commit point.** A crash at any earlier moment leaves only a staging directory, and the previous checkpoint is untouched.
4. Old checkpoints beyond `--keep-last` are pruned.

On restart, rank 0 walks the committed checkpoints from newest to oldest. For each one it checks the schema, checks that every file name stays inside the directory (no `../`), and checks sizes and SHA-256. It uses the first checkpoint that passes and logs why it skipped any others. The choice is **broadcast**, so every rank resumes from the same step. If ranks chose independently, a rank that saw a corrupt file could resume from a different step than its peers. Files are loaded with `torch.load(weights_only=True)`.

What each rank stores:

- **FSDP:** its parameter shard, its AdamW moment shards, LR scheduler state, step, and its RNG state (Python, NumPy, torch CPU, and CUDA when present).
- **DDP:** rank 0 stores the replicated model and optimizer. Every rank stores its own RNG state.
- The data sampler has no state to save. The indices for step `s` are a pure function of `(seed, epoch, s)`, so resume needs no iterator state. Because the global batch is fixed, resume also works when the world size changes.

**Elastic resume (FSDP).** Each flat shard and each AdamW moment of the same shape is concatenated across the old ranks, trimmed of padding, padded again for the new world size, and sliced. A rank that did not exist before gets a derived RNG seed. When the world size changes the result is close but not bit-exact, because the reduction order changes. The test allows a loss difference of at most 1e-4.

## Tests (all run on CPU with gloo)

```
pip install -e ".[test]"
python -m pytest -q        # 23 tests, about 2 minutes on a 4-vCPU machine
```

| Test | What it proves |
|---|---|
| `test_ddp_matches_single_process` (world 2/3/4, one or many buckets) | Gradients, parameters after 5 AdamW steps, and losses match a single process run on the full batch. Replicas stay bit-identical. Ranks start from *different* random inits, so the broadcast is exercised too. |
| `test_ddp_no_sync_accumulation` | Two micro-batches with `no_sync` equal one full batch. |
| `test_fsdp_matches_single_process` (world 2/3/4, reshard on/off) | Same equivalence for FSDP, including uneven padding (world 3), and a check that each rank holds about 1/N of the parameters. |
| `test_fsdp_recompute_preserves_dropout` | The backward-time re-gather and recompute replays the same dropout mask. |
| `test_worker_crash_mid_training_resumes_exactly` (DDP, FSDP) | Rank 1 is killed at step 17. The job restarts from step 10 and the final loss curve is bit-identical to a run that never crashed. |
| `test_crash_during_checkpoint_write_keeps_previous` | A rank is killed after writing its shard, or rank 0 is killed after writing the manifest but before the rename. The half-written step 20 is never used. The job resumes from step 10 and still matches exactly. |
| `test_corrupt_latest_checkpoint_is_skipped` | One flipped byte in a shard causes a SHA-256 mismatch. The loader skips that checkpoint and falls back to the previous one. |
| `test_elastic_resume_with_fewer_ranks` | Train on 4 ranks, lose a rank, resume on 2. FSDP shards and optimizer state are re-cut, and the loss stays within 1e-4 of a run on 2 ranks throughout. |
| `test_sigterm_preemption_checkpoints_and_restarts` | SIGTERM goes to one worker. All ranks agree at the next step, save an off-schedule checkpoint, exit 75, and restart. With `--max-restarts 0` this proves preemption is not counted as a failure. The final loss curve is bit-identical. |
| `test_manifest_rejects_path_escape`, `test_save_load_and_retention` | Path traversal is rejected. Round-trip and keep-last pruning work. |

I also broke the code on purpose to check that the tests catch real bugs.
Removing the gradient averaging in DDP fails 4 tests. Zeroing the resharded
optimizer state fails the elastic test.

Demo: `./scripts/demo_crash_resume.sh fsdp` runs a clean job and a job with rank 1
killed at step 37, then prints the largest difference in loss
(`0.000e+00, bit-identical: True` on the machine below).

## Measured numbers, and where they come from

**Everything in this repository has only been run on CPU with the gloo backend:**
an x86 cloud VM with 4 vCPUs (Intel Xeon @ 2.10GHz), Python 3.13, and PyTorch 2.15
(CPU build). All ranks were processes on that one machine. **No GPU, NCCL, or
multi-node run has been done**, so there are no GPU numbers here.

`python scripts/bench.py --nproc 2 4` (16.8M-parameter model, fp32, AdamW, global batch 64):

| ranks | strategy | median step (ms) | median checkpoint save (ms) | largest rank file (MB) | total on disk (MB) |
|---:|---|---:|---:|---:|---:|
| 2 | ddp | 206.4 | 566.5 | 192.7 | 192.7 |
| 2 | fsdp | 402.8 | 371.0 | 96.3 | 192.6 |
| 4 | ddp | 280.5 | 654.5 | 192.7 | 192.7 |
| 4 | fsdp | 522.8 | 291.0 | 48.2 | 192.7 |

How to read this honestly:
- The FSDP column shows the property that matters. Per-rank checkpoint size, and so per-rank write time, falls as 1/N because each rank writes only its own shard, while DDP funnels the whole state through rank 0.
- FSDP **steps** are slower here. On CPU, the extra all-gathers and the forward recompute caused by resharding cost real compute, and there is no separate communication hardware to overlap them with. Do not read these numbers as a prediction of GPU behaviour.
- With 4 ranks on 4 vCPUs, the machine is fully oversubscribed.

### Running on GPUs (implemented, not yet verified)

`--backend auto` chooses NCCL when CUDA is available. Each rank binds `cuda:LOCAL_RANK`.
The collectives use `all_gather_into_tensor` and `reduce_scatter_tensor`, which NCCL
supports natively. The CUDA RNG state is captured. On one 8-GPU node:

```
torchrun --nproc-per-node 8 --max-restarts 3 -m shardsafe.train --strategy fsdp --backend nccl \
  --dim 2048 --depth 24 --steps 500 --ckpt-every 50 --run-dir runs/gpu
SHARDSAFE_FAULT=train_step:120:3 torchrun ...   # same, with rank 3 killed at step 120
python scripts/bench.py --backend nccl --nproc 8 --dim 2048 --depth 24
```

Until someone runs these and records the output here, treat the GPU path as untested.

## Known limitations

- Checkpoint saves are synchronous. Training waits for the write. An async variant (copy to pinned host memory, then write on a background thread) is the obvious next step.
- No mixed precision, no CPU offload, and no prefetching of the next unit's all-gather in FSDP. The gather happens just before it is needed.
- Only one level of FSDP unit nesting (blocks inside a root unit) is used and tested.
- For DDP the replicated state goes through rank 0. Fine for small models; for big ones, use FSDP.
- The supervisor restarts the whole group on one machine. Across nodes you would use torchrun or an elastic agent with a rendezvous backend. The training script already works with both.
- Commit atomicity relies on POSIX `rename` within one filesystem. Object stores (S3, GCS) need a manifest-last protocol instead of a directory rename.

## Background

Written as an original implementation after studying the DDP/FSDP and checkpoint
save/resume capstones on aiengineeringfromscratch.com. Those lessons cover a manual
gradient all-reduce, a shard/gather round trip, and single-process atomic and sharded
checkpoints. This project adds bucketed overlapped DDP, a trainable FSDP with
reshard-after-forward, a multi-rank commit protocol, a crash supervisor, preemption,
elastic resharding, and fault-injection tests.

MIT licensed.
