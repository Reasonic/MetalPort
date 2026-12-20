"""Scoped, rank-local inference weights with persistent model buffers."""

import math
from contextlib import ExitStack, contextmanager

import torch

from .fp8 import scaled_weight
from .runtime import Unsupported


def partition(shape, local, rank, world):
    """Return the single contiguous rank slice, or None for a replicated field."""
    if not (
        type(rank) is type(world) is int
        and 0 <= rank < world
        and len(shape) == len(local)
        and all(type(n) is int and n > 0 for n in (*shape, *local))
    ):
        raise Unsupported("Bad rank or tensor shape")
    axes = [i for i, n in enumerate(local) if n != shape[i]]
    if not axes:
        return None
    if len(axes) != 1 or shape[axes[0]] != world * local[axes[0]]:
        raise Unsupported("Expected a replicated or evenly partitioned tensor")
    axis = axes[0]
    return axis, rank * local[axis], local[axis]


def local_weight(weight, scale, target, rank, world, device):
    """Decode only this rank's rows or columns, retaining global scale alignment."""
    if torch.is_grad_enabled() or target.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise Unsupported("Expected an inference weight with a floating target dtype")
    if torch.device(device).type not in ("cpu", "mps"):
        raise Unsupported("Use a CPU or MPS destination")
    if (
        weight.device.type != "cpu"
        or not weight.is_contiguous()
        or not weight.is_floating_point()
    ):
        raise Unsupported("Expected contiguous CPU weights")
    part = partition(weight.shape, target.shape, rank, world)
    offset = [0, 0]
    if scale is not None:
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32
            or not scale.is_cpu
            or tuple(scale.shape) != tuple(math.ceil(n / 128) for n in weight.shape)
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise Unsupported("Expected finite positive 128x128 FP8 block scales")
    elif weight.element_size() == 1:
        raise Unsupported("Missing FP8 scales")
    if part:
        axis, start, width = part
        weight = weight.narrow(*part).contiguous()
        if scale is not None:
            offset[axis] = start % 128
            scale = scale.narrow(
                axis, start // 128, (offset[axis] + width + 127) // 128
            ).contiguous()
    if scale is None:
        result = weight.to(device=device, dtype=target.dtype, copy=True)
    else:
        raw = weight.view(torch.uint8).to(device).view(weight.dtype)
        result = scaled_weight(
            raw,
            scale.to(device),
            layout="block",
            dtype=target.dtype,
            block_offset=tuple(offset),
        )
    if not torch.isfinite(result).all():
        raise Unsupported("Nonfinite checkpoint tensor")
    return result


@contextmanager
def resident(module, fields, read, *, rank, world, device):
    """Temporarily replace named meta parameters. Leave persistent state intact."""
    if torch.is_grad_enabled() or module.training:
        raise Unsupported("Use inference with an eval module")
    if not fields or not callable(read):
        raise Unsupported("Expected named parameters and a checkpoint reader")
    prior = []
    try:
        for name, key in fields.items():
            owner, _, leaf = name.rpartition(".")
            parent = module.get_submodule(owner)
            old = parent.get_parameter(leaf)
            if parent.training or not old.is_meta:
                raise Unsupported("Cannot replace a live parameter")
            weight, scale = read(key)
            local = local_weight(weight, scale, old, rank, world, device)
            prior.append((parent, leaf, old))
            setattr(parent, leaf, torch.nn.Parameter(local, requires_grad=False))
        yield
    finally:
        for parent, leaf, old in reversed(prior):
            setattr(parent, leaf, old)


@contextmanager
def stream_parameters(module, fields, read, *, rank=0, world=1, device="mps"):
    """Bind meta weights only while an exclusively owned module is executing.

    Persistent caches stay installed. A parent and its routed children may
    hold disjoint parameters concurrently. Recursive calls are unsupported.
    """
    if not fields or not callable(read):
        raise Unsupported("Expected named parameters and a checkpoint reader")
    fields = dict(fields)
    active = []

    def before(mod, args):
        if active:
            active.append(None)
            raise Unsupported("Recursive streamed call")
        scope = resident(mod, fields, read, rank=rank, world=world, device=device)
        scope.__enter__()
        active.append(scope)

    def after(mod, args, output):
        if active:
            scope = active.pop()
            if scope is not None:
                scope.__exit__(None, None, None)

    pre = module.register_forward_pre_hook(before)
    try:
        post = module.register_forward_hook(after, always_call=True)
        try:
            yield
        finally:
            post.remove()
    finally:
        pre.remove()
        while active:
            after(module, None, None)


@contextmanager
def stream_groups(model, groups, read, *, device="mps"):
    """Stream disjoint subtrees and keep ungrouped parameters for the parent call.

    Choose boundaries at actual module calls. A fused parent can use a child's
    parameter directly, bypassing hooks on that child.
    """
    with ExitStack() as stack:
        remaining = dict(model.named_parameters(remove_duplicate=False))
        seen = set()
        for name in groups:
            if not name:
                raise Unsupported("Expected nonempty submodule paths")
            block = model.get_submodule(name)
            if block in seen:
                raise Unsupported("A module cannot be streamed twice per call plan")
            seen.add(block)
            fields = {}
            for key in dict(block.named_parameters(remove_duplicate=False)):
                full = f"{name}.{key}"
                if full not in remaining:
                    raise Unsupported("Overlapping groups")
                del remaining[full]
                fields[key] = full
            stack.enter_context(stream_parameters(block, fields, read, device=device))
        if remaining:
            stack.enter_context(
                stream_parameters(model, {k: k for k in remaining}, read, device=device)
            )
        yield
