"""Lower softmax and a dense or selected value reduction to one Metal dispatch."""

from functools import lru_cache
import operator

import torch
from torch.fx import Node

from .ir import require
from ..runtime import record
from ..spatial import _base

aten = torch.ops.aten


@lru_cache(maxsize=4)
def _kernel(selected, visible):
    flags = f"#define SELECTED {int(selected)}\n#define VISIBLE {int(visible)}\n"
    return torch.mps.compile_shader(
        flags
        + """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
kernel void mix(device const float *scores,
#if SELECTED
                device const long *ids,
#endif
#if VISIBLE
                device float *probs,
#endif
                device const float *bank, device float *out,
                constant uint &queries, constant uint &keys,
                constant uint &width, constant uint &count,
                uint row [[threadgroup_position_in_grid]],
                ushort lane [[thread_index_in_threadgroup]]) {
#if SELECTED
    threadgroup float weights[128];
    threadgroup uint offsets[128];
#else
    threadgroup float weights[4096];
#endif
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
#if SELECTED
        offsets[i] = ((row/queries)*keys+uint(ids[start+i]))*width;
#endif
    }
    float norm = 1.f/simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if VISIBLE
    for (uint i=lane; i<count; i+=32)
        probs[start+i] = weights[i]*norm;
#endif
    for (uint d=lane; d<width; d+=32) {
        float value = 0.f;
        for (uint i=0; i<count; ++i)
#if SELECTED
            value += (weights[i]*norm)*bank[offsets[i]+d];
#else
            value += (weights[i]*norm)*bank[((row/queries)*keys+i)*width+d];
#endif
        out[row*width+d] = value;
    }
}
"""
    ).mix


def _mix(scores, ids, bank, source, axis, visible=False):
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
    return _reduce(scores, values, axis, visible, ids.select(-1, 0))


def _reduce(scores, values, axis, visible, ids=None):
    selected = ids is not None
    queries, count = scores.shape[-2:]
    keys, width = values.shape[-2:]
    require(
        queries > 0
        and 0 < count <= (128 if selected else 4096)
        and 0 < width <= 1024
        and 0 < values.numel() < 2**31
        and 0 < scores.numel() < 2**31
        and scores.numel() // count * max(width, 32) < 2**31,
        "Unsupported selected attention geometry",
    )
    result = scores.new_empty((*scores.shape[:-1], width))
    extras = [_base(ids)] if selected else []
    if visible:
        probabilities = scores.new_empty(scores.shape)
        extras.append(probabilities)
    _kernel(selected, visible)(
        _base(scores),
        *extras,
        _base(values),
        result,
        queries,
        keys,
        width,
        count,
        threads=32 * (scores.numel() // count),
        group_size=32,
    )
    record("compiler/selected_attention" if selected else "compiler/weighted_attention")
    record("compiler/fused_region")
    if axis:
        result = result.unsqueeze(axis)
    if visible:
        record("compiler/attention_weights")
        return result, probabilities
    return result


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
        private.add(gather)
        visible = bool(set(p.users) - private - {end})
        if not visible:
            private.add(p)
        if not all(set(n.users) <= private | {end} for n in private):
            continue
        nodes = list(graph.nodes)
        if any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in nodes[nodes.index(top) : nodes.index(end)]
        ):
            continue
        if visible and any(
            nodes.index(u) < nodes.index(end) for u in set(p.users) - private - {end}
        ):
            continue
        with graph.inserting_before(end):
            result = graph.call_function(
                _mix, (scores, ids, bank, top.args[0], axis, visible)
            )
            if visible:
                weights = graph.call_function(operator.getitem, (result, 1))
                weights.meta.update(p.meta)
                for u in set(p.users) - private - {end}:
                    u.replace_input_with(p, weights)
                private.add(p)
                result = graph.call_function(operator.getitem, (result, 0))
            result.meta.update(end.meta)
        end.replace_all_uses_with(result)
        graph.erase_node(end)
        for n in reversed(nodes):
            if n in private:
                graph.erase_node(n)
        count += 1
    return count


def _weighted(scores, values, flat, visible):
    """Fuse over already computed scores when the row program needs ATen."""
    require(
        scores.is_mps
        and scores.device == values.device
        and scores.dtype == values.dtype == torch.float32
        and not torch.is_autocast_enabled("mps")
        and not scores.is_neg()
        and not values.is_neg()
        and 2 <= scores.ndim <= 6,
        "Expected FP32 attention scores and values",
    )
    if flat:
        require(
            scores.ndim == 4
            and values.ndim == 3
            and scores.size(0) * scores.size(1) == values.size(0)
        )
        values = values.unflatten(0, scores.shape[:2])
    require(
        scores.ndim == values.ndim and values.size(-2) == scores.size(-1),
        "Incompatible attention geometry",
    )
    target = (*scores.shape[:-2], *values.shape[-2:])
    require(torch.broadcast_shapes(values.shape, target) == target)
    result = _reduce(scores, values.expand(target), 0, visible)
    if not flat:
        return result
    return (result[0].flatten(0, 1), result[1]) if visible else result.flatten(0, 1)


def lower_weighted(graph, product, p, v, passthrough, flat):
    """Replace only the softmax and product, retaining the entire score program."""
    require(
        p.meta["val"].dtype
        == v.meta["val"].dtype
        == p.args[0].meta["val"].dtype
        == torch.float32
    )
    chain = {p, *passthrough}
    if flat:
        require(not (set(passthrough[0].users) - {product}))
    users = {node: set(node.users) - chain - {product} for node in chain}
    visible = any(users.values())
    nodes = list(graph.nodes)
    first = nodes.index(p)
    last = nodes.index(product)
    require(
        not any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in nodes[first:last]
        ),
        "Mutation between attention weights and product",
    )
    if nodes.index(v) < first:
        insert = p
    else:
        require(
            all(nodes.index(u) > last for targets in users.values() for u in targets),
            "Values unavailable before probability use",
        )
        insert = product
    if flat:
        original = passthrough[0].meta["val"].shape
        b, h, m, n = p.meta["val"].shape
        require(
            str(original) == str(torch.Size([b * h, m, n])),
            "Invalid flattened probability layout",
        )
    with graph.inserting_before(insert):
        result = graph.call_function(_weighted, (p.args[0], v, flat, visible))
        if visible:
            weights = graph.call_function(operator.getitem, (result, 1))
            weights.meta.update(p.meta)
            result = graph.call_function(operator.getitem, (result, 0))
            for node, targets in users.items():
                for u in targets:
                    u.replace_input_with(node, weights)
        result.meta.update(product.meta)
    product.replace_all_uses_with(result)
    graph.erase_node(product)
    for node in [*passthrough, p]:
        graph.erase_node(node)
