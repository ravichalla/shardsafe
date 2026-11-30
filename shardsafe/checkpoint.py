"""Crash-consistent sharded checkpoints.

On-disk layout::

    ckpt_root/
      step_00000040/            <- committed (complete) checkpoint
        manifest.json           <- schema, step, world size, sha256 + size per file
        rank_00000.pt
        rank_00001.pt
      .staging_step_00000050/   <- in-flight; ignored by the loader, cleaned on next save

Commit protocol (every rank runs ``save``):

1. Rank 0 clears any stale staging directory left by an earlier crash. Barrier.
2. Each rank writes its own file to ``<name>.tmp``, fsyncs it, ``os.replace``s
   it into place and hashes it. Files are written in parallel; there is no
   gather of tensors onto one rank.
3. ``all_gather_object`` collects (file, sha256, bytes) from every rank.
4. Rank 0 writes ``manifest.json`` the same atomic way, fsyncs the directory,
   then renames the staging directory to ``step_XXXXXXXX``. That rename is
   the commit point: a crash at any earlier moment leaves only a staging
   directory, which the loader never looks at.
5. Rank 0 prunes old checkpoints beyond ``keep_last``. Barrier.

Loading:

* Rank 0 scans committed checkpoints newest-first, verifies the manifest
  (schema, file names confined to the directory, sizes, sha256) and picks the
  newest one that passes. A corrupt checkpoint is reported and skipped, not
  silently used. The choice is broadcast so every rank loads the *same* step;
  ranks deciding independently could resume from different steps.
* Files are read with ``torch.load(weights_only=True)``; integrity problems
  raise ``CheckpointError`` (a ``ValueError``), never ``assert``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import faults

SCHEMA = "shardsafe.ckpt/v1"
_STEP_RE = re.compile(r"^step_(\d{8})$")


class CheckpointError(ValueError):
    pass


def _fsync_dir(path: Path) -> None:
    # Directory fsync makes renames/creates durable on POSIX; not supported on Windows.
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, write_fn) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write_fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rank_file(rank: int) -> str:
    return f"rank_{rank:05d}.pt"


class CheckpointManager:
    def __init__(self, root: str | os.PathLike, rank: int, world_size: int, keep_last: int = 3, group=None):
        self.root = Path(root)
        self.rank = rank
        self.world_size = world_size
        self.keep_last = keep_last
        self.group = group
        if rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
        dist.barrier(group)

    # ------------------------------------------------------------------ save
    def save(self, step: int, rank_state: dict, meta: dict | None = None) -> Path:
        name = f"step_{step:08d}"
        final = self.root / name
        staging = self.root / f".staging_{name}"

        if self.rank == 0:
            for stale in self.root.glob(".staging_*"):
                shutil.rmtree(stale, ignore_errors=True)
            staging.mkdir()
        dist.barrier(self.group)

        t0 = time.perf_counter()
        fname = rank_file(self.rank)
        path = staging / fname
        _atomic_write_bytes(path, lambda f: torch.save(rank_state, f))
        info = {"file": fname, "rank": self.rank, "sha256": _sha256(path), "bytes": path.stat().st_size}
        faults.maybe_fire("after_shard_write", step=step, rank=self.rank)

        infos: list = [None] * self.world_size
        dist.all_gather_object(infos, info, group=self.group)

        if self.rank == 0:
            manifest = {
                "schema": SCHEMA,
                "step": step,
                "world_size": self.world_size,
                "files": sorted(infos, key=lambda i: i["rank"]),
                "meta": meta or {},
                "created_unix": time.time(),
                "write_seconds_rank0": round(time.perf_counter() - t0, 4),
            }
            _atomic_write_bytes(
                staging / "manifest.json",
                lambda f: f.write(json.dumps(manifest, indent=2).encode()),
            )
            _fsync_dir(staging)
            faults.maybe_fire("before_commit", step=step, rank=self.rank)
            if final.exists():  # re-saving a step after a resume
                trash = self.root / f".trash_{name}_{os.getpid()}"
                os.replace(final, trash)
                os.replace(staging, final)
                shutil.rmtree(trash, ignore_errors=True)
            else:
                os.replace(staging, final)  # <- commit point
            _fsync_dir(self.root)
            self._prune()
        dist.barrier(self.group)
        return final

    def _prune(self) -> None:
        committed = self.committed()
        for _, path in committed[self.keep_last :]:
            shutil.rmtree(path, ignore_errors=True)

    # ------------------------------------------------------------------ scan
    def committed(self) -> list[tuple[int, Path]]:
        """Committed checkpoints, newest first. Says nothing about integrity."""
        if not self.root.exists():
            return []
        out = []
        for p in self.root.iterdir():
            m = _STEP_RE.match(p.name)
            if m and p.is_dir():
                out.append((int(m.group(1)), p))
        return sorted(out, reverse=True)

    @staticmethod
    def verify(path: Path) -> dict:
        """Return the manifest if every file is present and matches its hash."""
        mpath = path / "manifest.json"
        if not mpath.is_file():
            raise CheckpointError(f"{path.name}: missing manifest.json")
        try:
            manifest = json.loads(mpath.read_text())
        except json.JSONDecodeError as e:
            raise CheckpointError(f"{path.name}: manifest is not valid JSON ({e})") from e
        if manifest.get("schema") != SCHEMA:
            raise CheckpointError(f"{path.name}: unknown schema {manifest.get('schema')!r}")
        files = manifest.get("files", [])
        if len(files) != manifest.get("world_size"):
            raise CheckpointError(f"{path.name}: manifest lists {len(files)} files for world_size {manifest.get('world_size')}")
        base = path.resolve()
        for entry in files:
            fpath = (path / entry["file"]).resolve()
            if fpath.parent != base:
                raise CheckpointError(f"{path.name}: file {entry['file']!r} escapes checkpoint directory")
            if not fpath.is_file():
                raise CheckpointError(f"{path.name}: missing {entry['file']}")
            if fpath.stat().st_size != entry["bytes"]:
                raise CheckpointError(f"{path.name}: {entry['file']} size mismatch")
            if _sha256(fpath) != entry["sha256"]:
                raise CheckpointError(f"{path.name}: {entry['file']} sha256 mismatch")
        return manifest

    def find_latest_valid(self, log=print) -> Path | None:
        """Rank 0 picks; everyone gets the same answer."""
        choice: list = [None]
        if self.rank == 0:
            for step, path in self.committed():
                try:
                    self.verify(path)
                except CheckpointError as e:
                    log(f"[ckpt] skipping step {step}: {e}")
                    continue
                choice[0] = str(path)
                break
        dist.broadcast_object_list(choice, src=0, group=self.group)
        return Path(choice[0]) if choice[0] else None

    # ------------------------------------------------------------------ load
    @staticmethod
    def read_manifest(path: Path) -> dict:
        return json.loads((path / "manifest.json").read_text())

    @staticmethod
    def load_rank_file(path: Path, rank: int, manifest: dict | None = None) -> dict:
        manifest = manifest or CheckpointManager.read_manifest(path)
        entry = next((e for e in manifest["files"] if e["rank"] == rank), None)
        if entry is None:
            raise CheckpointError(f"{path.name}: no file for rank {rank}")
        fpath = path / entry["file"]
        if _sha256(fpath) != entry["sha256"]:  # cheap re-check on the reader
            raise CheckpointError(f"{path.name}: {entry['file']} sha256 mismatch on read")
        return torch.load(fpath, map_location="cpu", weights_only=True)
