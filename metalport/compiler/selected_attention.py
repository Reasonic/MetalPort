"""Lower a private top-k softmax and gathered value reduction to one Metal dispatch."""

from functools import lru_cache
import operator

import torch
from torch.fx import Node

from .ir import require
from ..runtime import record
from ..spatial import _base

aten = torch.ops.aten


@lru_cache(maxsize=1)
def _kernel():
    return torch.mps.compile_shader("""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
kernel void mix(device const float *scores, device const long *ids,
                device const float *bank, device float *out,
                constant uint &queries, constant uint &keys,
                constant uint &width, constant uint &count,
                uint row [[threadgroup_position_in_grid]],
                ushort lane [[thread_index_in_threadgroup]]) {
    threadgroup float weights[128];
    threadgroup uint offsets[128];
    float peak = -INFINITY;
    uint start = row*count;
    for (uint i=lane; i<count; i+=32)
        peak = max(peak, scores[start+i]);
    peak = simd_max(peak);
    float sum = 0.f;
    for (uint i=lane; i<count; i+=32) {
        float a = precise::exp(scores[start+i]-peak);
        weights[i] = a;
        sum += a;
        offsets[i] = ((row/queries)*keys+uint(ids[start+i]))*width;
    }
    float norm = 1.f/simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d=lane; d<width; d+=32) {
        float value = 0.f;
        for (uint i=0; i<count; ++i)
            value += (weights[i]*norm)*bank[offsets[i]+d];
        out[row*width+d] = value;
    }
}
""").mix


def _mix(scores, ids, bank, source, axis):
    # The matcher requires ids and scores from the same unmodified topk.
    # Check the source extent at replay. k alone cannot bound the indices.
    require(
        scores.is_mps
        and scores.dtype == bank.dtype == torch.float32
        and scores.device == ids.device == bank.device
        and ids.dtype == torch.long
        and not torch.is_autocast_enabled("mps")
        and scores.ndim >= 2
        and bank.ndim == ids.ndim == scores.ndim + 1
        and bank.shape[:-2] == scores.shape[:-1]
        and ids.shape[:-1] == scores.shape
        and bank.shape[-1] == ids.shape[-1]
        and bank.size(-2) >= source.size(-1)
        and (bank.stride(-3) == 0 or bank.size(-3) == 1)
        and (ids.stride(-1) == 0 or ids.size(-1) == 1)
        and not any(t.is_neg() or t.is_conj() for t in (bank, scores, ids)),
        "Invalid selected attention bank or index extent",
    )
    values = bank.select(-3, 0)
    queries, count = scores.shape[-2:]
    keys, width = values.shape[-2:]
    require(
        queries > 0
        and 0 < count <= 128
        and 0 < width <= 1024
        and 0 < values.numel() < 2**31
        and 0 < scores.numel() < 2**31
        and scores.numel() // count * max(width, 32) < 2**31,
        "Unsupported selected attention geometry",
    )
    result = scores.new_empty((*scores.shape[:-1], width))
    _kernel()(
        _base(scores),
        _base(ids.select(-1, 0)),
        _base(values),
        result,
        queries,
        keys,
        width,
        count,
        threads=32 * (scores.numel() // count),
        group_size=32,
    )
    record("compiler/selected_attention")
    record("compiler/fused_region")
    return result.unsqueeze(axis) if axis else result


def _is(node, target):
    return (
        isinstance(node, Node) and node.op == "call_function" and node.target == target
    )


def _unsqueeze(node, axis):
    return _is(node, aten.unsqueeze.default) and node.args[1] == axis


def _reduction(end):
    """Recover probability and value branches plus private intermediates."""
    axis = 0
    private = set()
    if _is(end, aten.einsum.default):
        if end.args[0] != "...k,...kd->...d" or len(end.args[1]) != 2:
            return
        return *end.args[1], axis, private
    if _is(end, aten.sum.dim_IntList):
        mul, dims, *keep = end.args
        if not _is(mul, aten.mul.Tensor) or end.kwargs or dims not in ([-1], [-2]):
            return
        private.add(mul)
        a, b = mul.args
        dim = dims[0]
        if keep and keep[0]:
            axis = dim
    elif _is(end, aten.linalg_vecdot.default) and end.kwargs == {"dim": -2}:
        a, b = end.args
        dim = -2
    elif _is(end, aten.matmul.default):
        a, b = end.args
        if _unsqueeze(a, -2):
            return a.args[0], b, -2, {a}
        if (
            _unsqueeze(b, -1)
            and _is(a, aten.transpose.int)
            and set(a.args[1:]) == {-1, -2}
        ):
            return b.args[0], a.args[0], -1, {a, b}
        return
    else:
        return
    weight_axis = -1 if dim == -2 else -2
    if _unsqueeze(b, weight_axis):
        a, b = b, a
    if not _unsqueeze(a, weight_axis):
        return
    private.add(a)
    if dim == -1:
        if not _is(b, aten.transpose.int) or set(b.args[1:]) != {-1, -2}:
            return
        private.add(b)
        b = b.args[0]
    return a.args[0], b, axis, private


def lower_selected(graph):
    count = 0
    for end in list(graph.nodes):
        match = _reduction(end)
        if not match:
            continue
        p, gather, axis, private = match
        if not (
            _is(p, aten.softmax.int)
            and p.args[1] == -1
            and _is(gather, aten.gather.default)
            and gather.args[1] == -2
            and not gather.kwargs
            and len(gather.args) == 3
        ):
            continue
        scores = p.args[0]
        bank, _, ids = gather.args
        if not (
            _is(scores, operator.getitem)
            and scores.args[1] == 0
            and _is(scores.args[0], aten.topk.default)
            and _is(bank, aten.expand.default)
            and _unsqueeze(bank.args[0], -3)
            and _is(ids, aten.expand.default)
            and _unsqueeze(ids.args[0], -1)
        ):
            continue
        top = scores.args[0]
        indices = ids.args[0].args[0]
        if not (
            _is(indices, operator.getitem)
            and indices.args == (top, 1)
            and (len(top.args) < 3 or top.args[2] == -1)
            and all(
                t.meta["val"].dtype == torch.float32 for t in (p, scores, bank, end)
            )
            and type(top.args[1]) is int
            and 1 <= top.args[1] <= 128
        ):
            continue
        private.update((p, gather))
        if not all(set(n.users) <= private | {end} for n in private):
            continue
        nodes = list(graph.nodes)
        if any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in nodes[nodes.index(top) : nodes.index(end)]
        ):
            continue
        with graph.inserting_before(end):
            result = graph.call_function(_mix, (scores, ids, bank, top.args[0], axis))
            result.meta.update(end.meta)
        end.replace_all_uses_with(result)
        graph.erase_node(end)
        for n in reversed(nodes):
            if n in private:
                graph.erase_node(n)
        count += 1
    return count
