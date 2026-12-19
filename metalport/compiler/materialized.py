"""Bounded compiled FX score maps with native MPS reductions."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ..runtime import record
from ..spatial import _base
from .attention_grad import _reduce_capture
from .ir import require
from .masks import bind, needs_guard


@lru_cache(maxsize=1)
def _dot_shader():
    from .stable_score import SOURCE

    return torch.mps.compile_shader(
        "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp math_mode(safe)\n"
        + SOURCE
        + """
kernel void score_dot(device const float *q, device const float *k,
        device const float *bias, device float *scores, constant uint &width,
        constant uint &rows, constant uint &keys, constant float &scale,
        constant uint &has_bias, uint edge [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    uint row = edge / keys;
    uint key = (row / rows) * keys + edge % keys;
    float add = has_bias ? bias[edge] : 0.f;
    // Never feed infinities into the compensated summation.
    float s = mp_dot_score(q + row * width, k + key * width, width, 1,
                           lane, scale, isfinite(add) ? add : 0.f);
    if (lane == 0) scores[edge] = isfinite(add) ? s : s + add;
}
"""
    )


class _StableDot(torch.autograd.Function):
    """One rounding after scale and bias for discontinuous score programs."""

    @staticmethod
    def forward(ctx, q, k, bias, scale):
        # Query heads are folded into rows within each key group.
        ctx.save_for_backward(q, k)
        ctx.scale = scale
        scores = q.new_empty((*q.shape[:-1], k.size(2)))
        query = _base(q.resolve_neg())
        _dot_shader().score_dot(
            query,
            _base(k.resolve_neg()),
            _base(bias.resolve_neg()) if bias is not None else query,
            scores,
            q.size(3),
            q.size(2),
            k.size(2),
            float(scale),
            int(bias is not None),
            threads=scores.numel() * 32,
            group_size=32,
        )
        record("compiler/stable_score_dot")
        return scores

    @staticmethod
    def backward(ctx, grad):
        q, k = ctx.saved_tensors
        scaled = grad * ctx.scale
        # The expand outside this function reduces broadcast gradients.
        return (
            scaled @ k if ctx.needs_input_grad[0] else None,
            scaled.mT @ q if ctx.needs_input_grad[1] else None,
            grad if ctx.needs_input_grad[2] else None,
            None,
        )


def stable_dot(rows, k, bias, scale, shape):
    if bias is not None:
        if bias.dtype == torch.bool:
            bias = rows.new_zeros(bias.shape).masked_fill_(~bias, -torch.inf)
        bias = bias.expand(shape).reshape(*rows.shape[:-1], k.size(2))
    return _StableDot.apply(rows, k, bias, scale).view(shape)


@lru_cache(maxsize=48)
def _shader(program, backward=False, slot=-1, scatter=False, second=False):
    text = Path(__file__).parents[1].joinpath("score_map.metal").read_text()
    header = (
        f"#define MP_CAPTURE {slot}\n#define MP_BACKWARD {int(backward)}\n"
        f"#define MP_SCATTER {int(scatter)}\n#define MP_SECOND {int(second)}\n"
    )
    return torch.mps.compile_shader(header + text.replace("// MP_PROGRAM", program))


def _buffers(plan, scores):
    program, bindings = plan
    # bind() takes the logical query and key sizes from axis 2.
    args = bind(bindings, scores, scores.transpose(2, 3))
    fault = None
    if needs_guard(bindings):
        fault = scores.new_zeros(1, dtype=torch.int32)
        args.append(fault)
    return args, fault


def _derivatives(plan, grad, scores, directions=None):
    program, bindings = plan
    buffers, fault = _buffers(plan, scores)
    _, h, m, n = scores.shape
    grad = _base(grad.resolve_neg())
    second = directions is not None
    suffix = ()
    tangent = None
    if second:
        require(
            "#define MP_HAS_CURVATURE" in program, "Score map has no second derivative"
        )

        def vector(x, shape):
            if x is None:
                return scores.new_zeros(shape)
            return _base(x.resolve_neg().float())

        ds, *dt = directions
        seeds = [
            vector(t, b.dims).flatten()
            for t, b in zip(dt, bindings, strict=True)
            if b.trainable
        ]
        packed = torch.cat(seeds) if seeds else scores.new_zeros(1)
        tangent = torch.empty_like(scores)
        suffix = (vector(ds, scores.shape), packed, tangent)
    results = []
    for slot, item in enumerate((None, *bindings), start=-1):
        if item is not None and not item.trainable:
            results.append(None)
            continue
        scatter = item is not None and item.needs_scatter
        kernel = _shader(program, True, slot, scatter, second)
        edges = torch.empty_like(scores)
        indices = (torch.empty_like(edges, dtype=torch.int32),) if scatter else ()
        kernel.map_scores(
            scores,
            edges,
            h,
            m,
            n,
            grad,
            *indices,
            *suffix,
            *buffers,
            threads=scores.numel(),
            group_size=128,
        )
        if fault is not None:
            require(not fault.item(), "Score map derivative index out of bounds")
        if item is None:
            results.append(edges)
        elif scatter:
            summed = edges.new_zeros(item.tensor.numel())
            summed.scatter_add_(0, indices[0].flatten().long(), edges.flatten())
            results.append(summed.view(item.dims).to(item.dtype))
        else:
            results.append(_reduce_capture(edges, item))
    record(
        "compiler/score_map_double_backward"
        if second
        else "compiler/score_map_backward"
    )
    return tangent, tuple(results)


class _Grad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, grad, scores, *tables):
        ctx.plan = plan
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(grad, scores, *tables)
        return _derivatives(plan, grad, scores)[1]

    @staticmethod
    @once_differentiable
    def backward(ctx, *directions):
        grad, scores, *_ = ctx.saved_tensors
        tangent, results = _derivatives(ctx.plan, grad, scores, directions)
        return None, tangent, *results


class _Map(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, scores, *tables):
        ctx.plan = plan
        ctx.save_for_backward(scores, *tables)
        buffers, fault = _buffers(plan, scores)
        out = torch.empty_like(scores)
        _shader(plan[0]).map_scores(
            scores,
            out,
            *scores.shape[1:],
            *buffers,
            threads=scores.numel(),
            group_size=128,
        )
        if fault is not None:
            require(not fault.item(), "Score map index out of bounds")
        record("compiler/score_map")
        return out

    @staticmethod
    def backward(ctx, grad):
        return None, *_Grad.apply(ctx.plan, grad, *ctx.saved_tensors)


def attention(modifier, dual, bindings, scores, v, aux):
    """Keep the modifier compiled but use native softmax, GEMM and their adjoints."""
    require(
        sum(t.tensor.numel() for t in bindings if t.trainable) <= 2**24,
        "Attention direction scratch limit",
    )
    plan = (modifier + "\n" + dual, bindings)
    logits = _Map.apply(plan, _base(scores), *(t.tensor for t in bindings))
    empty = torch.isneginf(logits).all(-1, keepdim=True)
    safe = logits.masked_fill(empty, 0)
    probs = safe.softmax(-1).masked_fill(empty, 0)
    b, h, m, n = probs.shape
    out = (probs.reshape(b, v.size(1), -1, n) @ v).reshape(b, h, m, v.size(-1))
    if not aux:
        return out
    stats = torch.stack((safe.logsumexp(-1), safe.amax(-1)), -1)
    return out, stats.masked_fill(empty, -torch.inf)
