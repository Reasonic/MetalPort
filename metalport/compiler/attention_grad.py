"""First derivatives of checked scalar attention programs on Metal."""

from functools import lru_cache
import operator as op
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from .ir import require
from ..runtime import record
from ..spatial import _base


def tangent(fn, args, derivatives, result):
    """Forward-mode derivative of one validated FX node w.r.t. its input score."""
    a = args[0][0]
    d = derivatives[0]
    if fn is torch.where:
        return f"({a} ? {derivatives[1]} : {derivatives[2]})"
    if len(args) == 2:
        b = args[1][0]
        e = derivatives[1]
        if fn in (torch.maximum, torch.minimum):
            cmp = ">" if fn is torch.maximum else "<"
            return f"({a} == {b} ? 0.5f*({d}+{e}) : ({a} {cmp} {b} ? {d} : {e}))"
        if fn is op.add:
            return f"{d} + {e}"
        if fn is op.sub:
            return f"{d} - {e}"
        if fn is op.mul:
            return f"{d} * float({b}) + {e} * float({a})"
        if fn is op.truediv:
            return f"({d} - {result} * {e}) / float({b})"
    if fn is torch.expm1:
        return f"{d} * precise::exp({a})"
    if fn is torch.reciprocal:
        return f"-{d} * {result} * {result}"
    if fn is torch.asinh:
        return f"{d} * precise::rsqrt(1.f+({a})*({a}))"
    if fn is torch.atan:
        return f"{d} / (1.f+({a})*({a}))"
    if fn is torch.log10:
        return f"0.4342944819032518f * {d} / float({a})"
    if fn is torch.nn.functional.softsign:
        return f"{d} / (1.f+abs({a})) / (1.f+abs({a}))"
    if fn is torch.log1p:
        return f"{d} / (1.f+({a}))"
    functional = torch.nn.functional
    sig = f"(1.f/(1.f+precise::exp(-({a}))))"
    if fn is functional.silu:
        return f"{d}*({sig}+{result}*(1.f-{sig}))"
    if fn is functional.logsigmoid:
        return f"{d}/(1.f+precise::exp({a}))"
    if fn is functional.softplus:
        return f"{d}*({a}>20.f ? 1.f : {sig})"
    if fn is functional.mish:
        from .attention import _log1p

        tail = _log1p(f"precise::exp(-abs({a}))")
        t = f"precise::tanh(max(0.f,{a})+{tail})"
        return f"{d}*({t}+({a})*{sig}*(1.f-{t}*{t}))"
    if fn is torch.sigmoid:
        return f"{d} * {result} * (1.f - {result})"
    if fn is torch.square:
        return f"2.f * {d} * float({a})"
    if fn is torch.relu:
        return f"({a} > 0.f ? {d} : 0.f)"
    if fn is torch.sqrt:
        return f"0.5f * {d} / {result}"
    if fn is torch.rsqrt:
        return f"-0.5f * {d} * {result} * {result} * {result}"
    if fn is torch.log:
        return f"{d} / float({a})"
    if fn is torch.log2:
        return f"1.4426950408889634f * {d} / float({a})"
    if fn is torch.exp2:
        return f"0.6931471805599453f * {d} * {result}"
    if fn is torch.tanh:
        return f"{d} * (1.f - {result} * {result})"
    if fn is torch.exp:
        return f"{d} * {result}"
    if fn is torch.sin:
        return f"{d} * precise::cos(float({a}))"
    if fn is torch.cos:
        return f"-{d} * precise::sin(float({a}))"
    if fn in (op.abs, torch.abs):
        return f"{d} * sign(float({a}))"
    if fn is op.neg:
        return f"-{d}"
    require(False, "Unsupported score derivative")


@lru_cache(maxsize=32)
def _library(program, kind, bias_grad, slots, capture=-1, scatter=False, peak=False):
    header = f"#define MP_PEAK_GRAD {int(peak)}\n#define MP_SCATTER {int(scatter)}\n#define MP_CAPTURE {capture}\n#define SLOTS {slots}\n#define MASK {kind}\n#define BIAS_GRAD {int(bias_grad)}\n"
    shader = Path(__file__).parents[1].joinpath("attention_grad.metal").read_text()
    return torch.mps.compile_shader(header + shader.replace("// MP_PROGRAM", program))


def _reduce_capture(edges, binding):
    """Sum over missing axes, undo a permutation, and zero unused rows."""
    axes = binding.indices
    missing = tuple(i for i, name in enumerate("bhqk") if name not in axes)
    present = [name for name in "bhqk" if name in axes]
    total = edges.sum(missing) if missing else edges
    total = total.permute([present.index(name) for name in axes])
    if tuple(total.shape) != binding.dims:
        padded = total.new_zeros(binding.dims)
        padded[tuple(slice(n) for n in total.shape)].copy_(total)
        total = padded
    return total.to(binding.dtype)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, block, plan, *captures):
        from .attention import _run

        modifier, bindings, plain, dual, scale, aux = plan
        require(
            not any(t.is_inference() for t in captures),
            "Use ordinary captured tensors for backward",
        )
        # Use a full-precision accumulator and output for the softmax correction.
        # Only the public result is rounded to the input dtype.
        x, y, z = (_base(t.detach().float()) for t in (q, k, v))
        bias = mask.detach() if mask is not None else None
        if bias is not None:
            require(
                bias.dtype in (torch.bool, torch.float32, q.dtype),
                "Invalid attention mask dtype",
            )
            if bias.dtype != torch.bool:
                bias = bias.float()
        out, stats = _run(
            modifier,
            bindings,
            plain,
            None,
            x,
            y,
            z,
            scale=scale,
            mask=bias,
            block_data=block,
            aux=2,
        )
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.save_for_backward(q, k, v, mask, block, out, stats, *captures)
        record("compiler/attention_autograd")
        return (
            (out.to(q.dtype), stats[..., :2].contiguous()) if aux else out.to(q.dtype)
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, grad_stats=None):
        from .masks import bind, needs_guard

        q, k, v, mask, block, out, stats, *captures = ctx.saved_tensors
        modifier, bindings, _, dual, scale, _ = ctx.plan
        b, h, m, d = q.shape
        _, g, n, _ = k.shape
        dv = v.size(-1)
        needs_bias = ctx.needs_input_grad[3]
        peak = grad_stats is not None and bool(
            grad_stats[..., 1].count_nonzero().item()
        )
        dy = (
            torch.zeros_like(out) if grad is None else _base(grad.resolve_neg().float())
        )
        buffers = bind(bindings, q, k)
        if block is not None:
            buffers.append(block)
        fault = None
        if needs_guard(bindings):
            fault = q.new_zeros(1, dtype=torch.int32)
            buffers.append(fault)
        kind = 0
        strides = (0, 0, 0)
        if mask is not None:
            kind = 8 if mask.dtype == torch.bool else 32
            bias = mask if kind == 8 else mask.float()
            while bias.ndim < 4:
                bias = bias.unsqueeze(0)
            bias = _base(
                bias[
                    tuple(
                        slice(1) if s == 0 else slice(None) for s in bias.stride()[:3]
                    )
                ]
            )
            strides = tuple(
                0 if bias.size(i) == 1 else bias.stride(i) for i in range(3)
            )
            buffers.insert(0, bias)
        db = None
        if needs_bias:
            db = dy.new_empty((b, h, m, n))

        x, y, z = (_base(t.float()) for t in (q, k, v))
        dx, dk, dv_out = (torch.empty_like(t) for t in (x, y, z))
        lib = _library(
            modifier + "\n" + dual,
            kind,
            needs_bias,
            max(8, (max(d, dv) + 31) // 32),
            peak=peak,
        )
        delta = dy.new_empty((b, h, m))
        lib.row_dot(dy, _base(out), delta, dv, threads=b * h * m * 32, group_size=32)
        if grad_stats is not None:
            delta = delta - grad_stats[..., 0]
        common = (
            x,
            y,
            z,
            dy,
            stats,
            _base(delta),
            dx,
            dk,
            dv_out,
            h,
            g,
            m,
            n,
            d,
            dv,
            float(d**-0.5 if scale is None else scale),
            *strides,
        )
        extras = (*((db,) if needs_bias else ()), *buffers)
        if peak:
            # One scalar per row, independent of key count. Fully masked
            # rows have a constant sentinel maximum and no visible edges.
            counts = dy.new_empty((b, h, m))
            lib.peak_count(
                *common, counts, *extras, threads=b * h * m * 32, group_size=32
            )
            require(counts.min().item() > 0, "Attention maximum changed in backward")
            common = (*common, _base(grad_stats[..., 1] / counts))
            record("compiler/attention_peak_backward")
        args = (*common, *extras)
        if ctx.needs_input_grad[0] or needs_bias:
            lib.query_grad(*args, threads=b * h * m * 32, group_size=32)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            lib.kv_grad(*args, threads=b * g * n * 32, group_size=32)
        # Reuse the dense bias derivative output for one tangent seed at
        # a time. Capture-only passes never modify the Q/K/V gradients.
        table_grads = [None] * len(bindings)
        for slot, required in enumerate(ctx.needs_input_grad[6:]):
            if not required:
                continue
            require(bindings[slot].trainable, "Recompile after changing requires_grad")
            binding = bindings[slot]
            kernel = _library(
                modifier + "\n" + dual,
                kind,
                True,
                max(8, (max(d, dv) + 31) // 32),
                slot,
                binding.needs_scatter,
                peak=peak,
            )
            edges = dy.new_empty((b, h, m, n))
            locations = (
                (torch.empty_like(edges, dtype=torch.int32),)
                if binding.needs_scatter
                else ()
            )
            params = (*common, edges, *locations, *buffers)
            kernel.query_grad(*params, threads=b * h * m * 32, group_size=32)
            if locations:
                # Every index is checked in the same MSL program as the
                # forward lookup. Masked edges contribute zero to bin zero.
                result = edges.new_zeros(binding.tensor.numel())
                result.scatter_add_(0, locations[0].flatten().long(), edges.flatten())
                table_grads[slot] = result.view(binding.dims).to(binding.dtype)
            else:
                table_grads[slot] = _reduce_capture(edges, binding)
            record("compiler/score_capture_backward")
        if fault is not None:
            require(not fault.item(), "Backward capture index out of bounds")
        record("compiler/attention_backward")
        gradients = [
            t.to(q.dtype) if need else None
            for t, need in zip((dx, dk, dv_out), ctx.needs_input_grad[:3])
        ]
        return (
            *gradients,
            db.sum_to_size(mask.shape).to(mask.dtype) if needs_bias else None,
            None,
            None,
            *table_grads,
        )
