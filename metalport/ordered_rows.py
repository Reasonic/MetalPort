"""Optional unsharded reduction order for explicitly selected row projections."""

from contextlib import contextmanager, ExitStack
from hashlib import sha256
from unittest.mock import patch

import torch
import torch.distributed as dist

from .collectives import _scope
from .runtime import Unsupported, record
from .sharding import _group


def _agree(signature, ok, world):
    # Match the identity and layout before moving variably sized payloads.
    digest = sha256(repr(signature).encode()).digest()
    local = torch.tensor([int(ok), *digest], dtype=torch.int64, device="cpu")
    peers = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(peers, local)
    if not ok or not all(torch.equal(local, peer) for peer in peers):
        raise Unsupported("Inconsistent or unsupported ordered row projection")


def _join(x, world, rank, owner):
    if owner is not None and rank != owner:
        dist.gather(x.contiguous(), dst=owner)
        return None
    parts = [
        torch.empty_like(x, memory_format=torch.contiguous_format) for _ in range(world)
    ]
    if owner is None:
        dist.all_gather(parts, x.contiguous())
    else:
        dist.gather(x.contiguous(), parts, dst=owner)
    return torch.cat(parts, dim=-1)


def _layout(t):
    return tuple(t.shape), t.dtype, t.device.type


@contextmanager
def ordered_row_projections(model, layer_type, *, max_bytes=256 << 20, balanced=False):
    """Replace explicit bias-free row-parallel linear layers for accuracy tests.

    Use in inference_mode inside staged_gloo on all ranks. The selected class
    must implement only linear(x, local_weight) followed by a sum across ranks.
    Shards must be equal contiguous feature ranges in rank order. Weights must
    stay fixed. By default every rank holds all full weights. With balanced=True
    one rank per layer gathers its inputs and broadcasts its GEMM result. This
    saves weight memory at the cost of another collective per call. max_bytes
    bounds the cached weights on each rank and separately the joined input per
    call. Existing shards and temporary communication buffers are additional.
    """
    gather = getattr(_scope, "gather", None)
    if gather is not dist.all_gather:
        raise Unsupported("Ordered row projections require staged_gloo on this thread")
    rank, world, _ = _group()
    ok = (
        torch.is_inference_mode_enabled()
        and isinstance(model, torch.nn.Module)
        and isinstance(layer_type, type)
        and issubclass(layer_type, torch.nn.Module)
        and type(max_bytes) is int
        and type(balanced) is bool
        and max_bytes > 0
    )
    layers = []
    used = 0
    if ok:
        for name, layer in model.named_modules():
            if type(layer) is not layer_type:
                continue
            w = getattr(layer, "weight", None)
            if (
                layer.training
                or getattr(layer, "bias", None) is not None
                or not isinstance(w, torch.Tensor)
                or w.ndim != 2
                or not w.is_mps
                or w.dtype != torch.float32
                or not w.is_contiguous()
                or w.is_neg()
                or not w.numel()
                or "forward" in vars(layer)
            ):
                ok = False
                break
            used += w.nbytes * world
            layers.append((name, layer, w))
    owners = {}
    if balanced is True:
        # Stable sort gives identical assignments on all ranks, including ties.
        loads = [0] * world
        for name, _, w in sorted(layers, key=lambda item: -item[2].nbytes):
            owner = loads.index(min(loads))
            owners[name] = owner
            loads[owner] += w.nbytes * world
        used = loads[rank]
    signature = [(name, _layout(w)) for name, _, w in layers]
    _agree(
        ("load", signature, max_bytes, balanced),
        ok and bool(layers) and used <= max_bytes,
        world,
    )

    active = True

    def projection(name, layer, w):
        owner = owners.get(name)
        full = _join(w.detach(), world, rank, owner)

        def forward(x):
            if not active or getattr(_scope, "gather", None) is not gather:
                raise Unsupported("Ordered row projection is out of scope")
            valid = (
                torch.is_inference_mode_enabled()
                and not layer.training
                and layer.weight is w
                and getattr(layer, "bias", None) is None
                and type(x) is torch.Tensor
                and x.layout == torch.strided
                and not x.is_nested
                and x.ndim >= 1
                and x.size(-1) == w.size(1)
                and x.device == w.device
                and x.dtype == w.dtype
                and not x.is_neg()
                and not x.requires_grad
                and 0 < x.nbytes * world <= max_bytes
            )
            _agree(("forward", name, _layout(x) if valid else None), valid, world)
            record("collectives/ordered_row")
            joined = _join(x, world, rank, owner)
            if owner is None:
                return torch.nn.functional.linear(joined, full)
            if rank == owner:
                result = torch.nn.functional.linear(joined, full).contiguous()
                record("collectives/ordered_owner")
            else:
                result = x.new_empty((*x.shape[:-1], w.size(0)))
            dist.broadcast(result, src=owner)
            return result

        return forward

    with ExitStack() as stack:
        for name, layer, w in layers:
            stack.enter_context(
                patch.object(layer, "forward", projection(name, layer, w))
            )
        try:
            yield used
        finally:
            active = False
