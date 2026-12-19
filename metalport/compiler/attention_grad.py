"""Compiled attention gradients and Hessian-vector products for supported score graphs."""

from functools import lru_cache
import operator as op
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from .ir import require
from ..runtime import record
from ..spatial import _base
from .score_unary import RULES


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
    if fn in RULES:
        slope = RULES[fn][1].format(x=f"({a})", y=f"({result})")
        return f"({d})*({slope})"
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


def curvature(fn, args, first, second, value, slope, seeds, direction):
    """Mixed derivative in a coordinate direction and a joint input direction.

    Reuse its ordinary tangent for J(x) x'' and add the quadratic term.
    A missing rule leaves the program first-order only.
    """
    a = args[0][0]
    d = first[0]
    linear = tangent(fn, args, second, value)
    if fn in (
        op.add,
        op.sub,
        op.neg,
        op.abs,
        torch.abs,
        torch.maximum,
        torch.minimum,
        torch.relu,
        torch.where,
    ):
        return linear
    if fn is op.mul:
        return f"({linear}) + {d}*{seeds[1]} + {seeds[0]}*{first[1]}"
    if fn is op.truediv:
        return f"({linear}) - ({slope}*{seeds[1]}+{direction}*{first[1]})/float({args[1][0]})"
    functional = torch.nn.functional
    sig = f"(1.f/(1.f+precise::exp(-({a}))))"
    if fn is torch.tanh:
        term = f"-2.f*{value}*(1.f-{value}*{value})"
    elif fn is torch.sigmoid:
        term = f"{value}*(1.f-{value})*(1.f-2.f*{value})"
    elif fn in RULES:
        term = RULES[fn][2].format(x=f"({a})", y=f"({value})")
    elif fn is torch.square:
        term = "2.f"
    elif fn is torch.reciprocal:
        term = f"2.f*{value}*{value}*{value}"
    elif fn is torch.sin or fn is torch.cos:
        term = f"-{value}"
    elif fn is torch.exp:
        term = value
    elif fn is torch.exp2:
        term = f"0.4804530139182014f*{value}"
    elif fn is torch.expm1:
        term = f"precise::exp({a})"
    elif fn in (torch.log, torch.log2, torch.log10, torch.log1p):
        factor = {torch.log2: 1.4426950408889634, torch.log10: 0.4342944819032518}.get(
            fn, 1.0
        )
        base = f"(1.f+({a}))" if fn is torch.log1p else f"float({a})"
        term = f"-{factor}f/({base}*{base})"
    elif fn is torch.sqrt:
        term = f"-0.25f/({value}*{value}*{value})"
    elif fn is torch.rsqrt:
        term = f"0.75f*{value}*{value}*{value}*{value}*{value}"
    elif fn is torch.atan:
        term = f"-2.f*({a})/((1.f+({a})*({a}))*(1.f+({a})*({a})))"
    elif fn is torch.asinh:
        term = f"-({a})*precise::rsqrt(1.f+({a})*({a}))/(1.f+({a})*({a}))"
    elif fn is functional.silu:
        term = f"{sig}*(1.f-{sig})*(2.f+({a})*(1.f-2.f*{sig}))"
    elif fn is functional.mish:
        from .attention import _log1p

        tail = _log1p(f"precise::exp(-abs({a}))")
        t = f"precise::tanh(max(0.f,{a})+{tail})"
        term = f"(1.f-{t}*{t})*{sig}*(2.f+({a})*(1.f-{sig}-2.f*{t}*{sig}))"
    elif fn is functional.softplus:
        term = f"(({a})>20.f ? 0.f : {sig}*(1.f-{sig}))"
    elif fn is functional.logsigmoid:
        term = f"-{sig}*(1.f-{sig})"
    elif fn is functional.softsign:
        term = f"-2.f*sign({a})/((1.f+abs({a}))*(1.f+abs({a}))*(1.f+abs({a})))"
    else:
        return None
    return f"({linear}) + ({term})*{d}*{seeds[0]}"


@lru_cache(maxsize=32)
def _library(
    program, kind, bias_grad, slots, capture=-1, scatter=False, peak=False, second=False
):
    header = f"#define MP_PEAK_GRAD {int(peak)}\n#define MP_SCATTER {int(scatter)}\n#define MP_CAPTURE {capture}\n#define SLOTS {slots}\n#define MASK {kind}\n#define BIAS_GRAD {int(bias_grad)}\n"
    header += f"#define MP_SECOND {int(second)}\n"
    shader = Path(__file__).parents[1].joinpath("attention_grad.metal").read_text()
    if second:
        shader += (
            "\n"
            + Path(__file__).parents[1].joinpath("attention_second.metal").read_text()
        )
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


def _mask_args(mask, buffers):
    kind = 0
    strides = (0, 0, 0)
    if mask is not None:
        kind = 8 if mask.dtype == torch.bool else 32
        bias = mask if kind == 8 else mask.float()
        while bias.ndim < 4:
            bias = bias.unsqueeze(0)
        bias = _base(
            bias[tuple(slice(1) if s == 0 else slice(None) for s in bias.stride()[:3])]
        )
        strides = tuple(0 if bias.size(i) == 1 else bias.stride(i) for i in range(3))
        buffers.insert(0, bias)
    return kind, strides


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
    def backward(ctx, grad, grad_stats=None):
        if not torch.is_grad_enabled() or "#define MP_HAS_CURVATURE" not in ctx.plan[3]:
            return Attention._first(ctx, grad, grad_stats)
        # Keep the first derivative bit-for-bit identical when creating a
        # graph. Only a subsequent VJP needs to launch the second kernels.
        q, k, v, mask, block, out, stats, *captures = ctx.saved_tensors
        with torch.no_grad():
            grads = Attention._first(ctx, grad, grad_stats)
        active = _Second.apply(
            q,
            k,
            v,
            mask,
            out,
            stats,
            grad,
            grad_stats,
            ctx.plan,
            block,
            *captures,
            *grads[:4],
            *grads[6:],
        )
        return (*active[:4], None, None, *active[4:])

    @staticmethod
    @once_differentiable
    def _first(ctx, grad, grad_stats):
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
        kind, strides = _mask_args(mask, buffers)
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


class _Second(torch.autograd.Function):
    """Differentiate the compiled VJP along a joint input and table direction."""

    @staticmethod
    def forward(ctx, q, k, v, mask, out, stats, grad, grad_stats, plan, block, *rest):
        ctx.set_materialize_grads(False)
        count = len(plan[1])
        ctx.save_for_backward(
            q, k, v, mask, out, stats, grad, grad_stats, block, *rest[:count]
        )
        ctx.plan = plan
        return rest[count:]

    @staticmethod
    @once_differentiable
    def backward(ctx, uq, uk, uv, ub, *directions):
        from .masks import bind, needs_guard

        q, k, v, mask, out, stats, grad, grad_stats, block, *captures = (
            ctx.saved_tensors
        )
        modifier, bindings, _, dual, scale, _ = ctx.plan
        b, h, m, d = q.shape
        _, g, n, _ = k.shape
        dv = v.size(-1)
        needs = ctx.needs_input_grad
        buffers = bind(bindings, q, k)
        if block is not None:
            buffers.append(block)
        fault = None
        if needs_guard(bindings):
            fault = q.new_zeros(1, dtype=torch.int32)
            buffers.append(fault)
        kind, strides = _mask_args(mask, buffers)
        slots = max(8, (max(d, dv) + 31) // 32)
        program = modifier + "\n" + dual
        library = _library(program, kind, needs[3], slots, second=True)

        def vector(value, ref):
            if value is None:
                return ref.new_zeros(ref.shape, dtype=torch.float32)
            return _base(value.resolve_neg().float())

        # Match the logical, contiguous indexing used by the forward binder.
        require(
            sum(
                t.numel()
                for t, entry in zip(captures, bindings, strict=True)
                if entry.trainable
            )
            <= 2**24,
            "Attention direction scratch limit",
        )
        seeds = [
            vector(u, t).reshape(-1)
            for t, u, entry in zip(captures, directions, bindings, strict=True)
            if entry.trainable
        ]
        packed = torch.cat(seeds) if seeds else q.new_zeros(1, dtype=torch.float32)
        x, y, z = (_base(t.float()) for t in (q, k, v))
        dx, dk, dz = (torch.empty_like(t) for t in (x, y, z))
        dy = vector(grad, out)
        out = _base(out)
        delta = dy.new_empty((b, h, m))
        rows = b * h * m * 32
        library.row_dot(dy, out, delta, dv, threads=rows, group_size=32)
        if grad_stats is not None:
            delta = delta - grad_stats[..., 0]
            dmax = _base(grad_stats[..., 1].resolve_neg().float())
        else:
            dmax = torch.zeros_like(delta)
        tangent = torch.empty_like(out)
        info = dy.new_empty((b, h, m, 4))
        db = (dy.new_empty((b, h, m, n)),) if needs[3] else ()
        dims = torch.tensor(
            (h, g, m, n, d, dv, *strides), dtype=torch.int32, device=q.device
        )
        common = (
            x,
            y,
            z,
            dy,
            stats,
            _base(delta),
            dx,
            dk,
            dz,
            dims,
            float(d**-0.5 if scale is None else scale),
        )
        tail = (
            *buffers,
            vector(uq, x),
            vector(uk, y),
            vector(uv, z),
            out,
            tangent,
            info,
            dmax,
            packed,
        )
        if needs[3]:
            tail += (vector(ub.expand_as(db[0]) if ub is not None else None, db[0]),)
        args = (*common, *db, *tail)
        library.row_tangent(*args, threads=rows, group_size=32)
        if grad_stats is not None:
            require(
                info[..., 2].min().item() > 0,
                "Attention maximum changed in double backward",
            )
        if needs[0] or needs[3]:
            library.second_query(*args, threads=rows, group_size=32)
        if needs[1] or needs[2]:
            library.second_kv(*args, threads=b * g * n * 32, group_size=32)
        results = [None] * len(bindings)
        if seeds and kind == 32 and not needs[3]:
            tail += (dy.new_zeros((b, h, m, n)),)
        for slot, binding in enumerate(bindings):
            if not binding.trainable:
                continue
            shader = _library(
                program, kind, True, slots, slot, binding.needs_scatter, second=True
            )
            edges = dy.new_empty((b, h, m, n))
            locations = (
                (torch.empty_like(edges, dtype=torch.int32),)
                if binding.needs_scatter
                else ()
            )
            shader.second_query(
                *common, edges, *locations, *tail, threads=rows, group_size=32
            )
            if locations:
                result = edges.new_zeros(binding.tensor.numel())
                result.scatter_add_(0, locations[0].flatten().long(), edges.flatten())
                results[slot] = result.view(binding.dims).to(binding.dtype)
            else:
                results[slot] = _reduce_capture(edges, binding)
            record("compiler/score_capture_double_backward")
        if fault is not None:
            require(not fault.item(), "Double backward capture index out of bounds")
        record("compiler/attention_double_backward")
        return (
            dx.to(q.dtype) if needs[0] else None,
            dk.to(k.dtype) if needs[1] else None,
            dz.to(v.dtype) if needs[2] else None,
            db[0].sum_to_size(mask.shape).to(mask.dtype) if needs[3] else None,
            None,
            None,
            tangent.to(grad.dtype) if needs[6] else None,
            info[..., :2].contiguous() if needs[7] else None,
            None,
            None,
            *results,
            *(None for _ in range(4 + len(bindings))),
        )
