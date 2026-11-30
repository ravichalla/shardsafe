"""Fully sharded data parallel (ZeRO-3 style) written from collectives.

Each wrapped *unit* (for example one transformer/residual block) owns a single
flat parameter that holds 1/world_size of the unit's weights:

    unit params --flatten--> [ w0 | w1 | b1 | ... | pad ] --chunk--> rank r keeps chunk r

Forward:  all-gather the chunks into the full flat tensor, install views of it
          as the module's ``weight``/``bias`` attributes, run the module, drop
          the views.
Backward: autograd calls ``_GatherParams.backward`` with the gradient of the
          full flat tensor; it is reduce-scattered (sum then / world) so each
          rank receives the averaged gradient for exactly its own chunk.

With ``reshard_after_forward=True`` (the default for non-root units) the
gather+compute is wrapped in non-reentrant activation checkpointing. Autograd
then does not hold on to the gathered weights between forward and backward;
they are re-gathered during backward. That is the memory behaviour that makes
FSDP worthwhile: at most one unit is unsharded at a time. The cost is one extra
all-gather and one extra forward per unit, the same trade real FSDP makes.

The optimizer only ever sees the local shards, so its state (e.g. AdamW
moments) is sharded too.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from .collectives import all_gather_flat, reduce_scatter_mean


@dataclass(frozen=True)
class FlatMeta:
    names: tuple[str, ...]  # dotted names relative to the wrapped module
    shapes: tuple[torch.Size, ...]
    numel: int  # unpadded total
    padded_numel: int
    world_size: int

    @property
    def shard_numel(self) -> int:
        return self.padded_numel // self.world_size


class _GatherParams(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard: torch.Tensor, group) -> torch.Tensor:
        ctx.group = group
        return all_gather_flat(shard, group)

    @staticmethod
    def backward(ctx, grad_full: torch.Tensor):
        return reduce_scatter_mean(grad_full, ctx.group), None


def _owner(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    *path, leaf = dotted.split(".")
    mod = root
    for part in path:
        mod = getattr(mod, part)
    return mod, leaf


class FullyShardedUnit(nn.Module):
    def __init__(
        self,
        module: nn.Module,
        process_group=None,
        reshard_after_forward: bool = True,
    ):
        super().__init__()
        self.module = module
        self.group = process_group
        self.reshard_after_forward = reshard_after_forward
        world = dist.get_world_size(process_group)
        rank = dist.get_rank(process_group)

        # Parameters owned by nested units are theirs, not ours.
        nested = {
            id(p)
            for m in module.modules()
            if isinstance(m, FullyShardedUnit)
            for p in m.parameters()
        }
        named = [(n, p) for n, p in module.named_parameters() if id(p) not in nested]
        if not named:
            raise ValueError("FullyShardedUnit wraps a module with no parameters of its own")

        with torch.no_grad():
            flat = torch.cat([p.detach().reshape(-1) for _, p in named])
            # Make every rank start from rank 0's initialisation.
            dist.broadcast(flat, src=0, group=process_group)
            numel = flat.numel()
            padded = -(-numel // world) * world
            flat = torch.nn.functional.pad(flat, (0, padded - numel))
            shard = flat.view(world, -1)[rank].clone()

        self.meta = FlatMeta(
            names=tuple(n for n, _ in named),
            shapes=tuple(p.shape for _, p in named),
            numel=numel,
            padded_numel=padded,
            world_size=world,
        )
        # Deregister the originals; they come back as views during forward.
        for name, _ in named:
            owner, leaf = _owner(module, name)
            del owner._parameters[leaf]
        self.flat_shard = nn.Parameter(shard)

    # ---------------------------------------------------------------- forward
    def _install(self, full: torch.Tensor) -> None:
        offset = 0
        for name, shape in zip(self.meta.names, self.meta.shapes):
            n = shape.numel()
            owner, leaf = _owner(self.module, name)
            setattr(owner, leaf, full[offset : offset + n].view(shape))
            offset += n

    def _uninstall(self) -> None:
        for name in self.meta.names:
            owner, leaf = _owner(self.module, name)
            if leaf in owner.__dict__:
                delattr(owner, leaf)

    def _gather_and_run(self, shard: torch.Tensor, *args):
        full = _GatherParams.apply(shard, self.group)
        self._install(full)
        try:
            return self.module(*args)
        finally:
            self._uninstall()

    def forward(self, *args):
        if self.reshard_after_forward and torch.is_grad_enabled():
            return checkpoint(self._gather_and_run, self.flat_shard, *args, use_reentrant=False)
        return self._gather_and_run(self.flat_shard, *args)

    # ------------------------------------------------------------- utilities
    @torch.no_grad()
    def full_params(self) -> dict[str, torch.Tensor]:
        """Gather and return unsharded parameters (for export/eval)."""
        full = all_gather_flat(self.flat_shard.detach(), self.group)[: self.meta.numel]
        out, offset = {}, 0
        for name, shape in zip(self.meta.names, self.meta.shapes):
            n = shape.numel()
            out[name] = full[offset : offset + n].view(shape).clone()
            offset += n
        return out


def fully_shard(
    model: nn.Module,
    unit_types: tuple[type[nn.Module], ...],
    process_group=None,
) -> FullyShardedUnit:
    """Wrap every submodule of a type in ``unit_types`` as its own unit, then
    wrap the root (which picks up any remaining params such as embeddings and
    the output head). The root is not resharded after forward: it would only
    be re-gathered immediately for backward, as in upstream FSDP."""

    def _wrap_children(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, unit_types):
                setattr(parent, name, FullyShardedUnit(child, process_group, True))
            else:
                _wrap_children(child)

    _wrap_children(model)
    return FullyShardedUnit(model, process_group, reshard_after_forward=False)


def flat_units(model: nn.Module) -> list[FullyShardedUnit]:
    """Units in ``model.parameters()`` order, i.e. optimizer param-group order."""
    by_param = {id(m.flat_shard): m for m in model.modules() if isinstance(m, FullyShardedUnit)}
    return [by_param[id(p)] for p in model.parameters()]


# ------------------------------------------------------------------ resharding
def reshard_flat(old_shards: list[torch.Tensor], numel: int, new_world: int, new_rank: int) -> torch.Tensor:
    """Rebuild one rank's shard for a different world size.

    ``old_shards`` are every old rank's chunk in rank order. The padding at the
    end belongs to no parameter, so it is trimmed and re-applied for the new
    world size.
    """
    full = torch.cat([s.reshape(-1) for s in old_shards])[:numel]
    padded = -(-numel // new_world) * new_world
    full = torch.nn.functional.pad(full, (0, padded - numel))
    return full.view(new_world, -1)[new_rank].clone()


def full_state_dict(unit: FullyShardedUnit, prefix: str = "") -> dict[str, torch.Tensor]:
    """Unsharded parameters under their original (unwrapped) names, e.g. for
    exporting a single-file model or comparing against a reference. Every rank
    must call it (it all-gathers) and every rank gets the full result."""
    out = {prefix + n: t for n, t in unit.full_params().items()}

    def walk(mod: nn.Module, pre: str) -> None:
        for name, child in mod.named_children():
            if isinstance(child, FullyShardedUnit):
                out.update(full_state_dict(child, pre + name + "."))
            else:
                walk(child, pre + name + ".")

    walk(unit.module, prefix)
    return out
