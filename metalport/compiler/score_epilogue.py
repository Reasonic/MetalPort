"""Fuse pointwise score operations while retaining native softmax and GEMMs."""

from functools import lru_cache
import math
import torch

from ..graph_ops import require
from ..runtime import record
from ..spatial import _base

aten = torch.ops.aten
_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


@lru_cache(maxsize=10)
def _kernel(dtype, masked, output_dtype, batched=False):
    return torch.mps.compile_shader(
        f"#define T {_TYPES[dtype]}\n#define OUT {_TYPES[output_dtype]}\n#define MASKED {int(masked)}\n"
        + f"#define BATCHED {int(batched)}\n"
        + """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
inline uint offset(uint b,uint h,uint m,uint n,uint sb,uint sh,uint sm,uint sn){
    return b*sb+h*sh+m*sm+n*sn;
}
kernel void apply_score(device const T *x,device const T *bias,device OUT *out,
    constant uint &heads, constant uint &queries,constant uint &keys,
    constant uint &sb,constant uint &sh,constant uint &sm,constant uint &sn,
#if MASKED
    device const uchar *keep,device const T *fill,
    constant uint &kb,constant uint &kh,constant uint &km,constant uint &kn,
#else
    constant float &scale,
#if BATCHED == 2
    device const T *first,constant uint &fb,constant uint &fh,constant uint &fm,constant uint &fn,
#elif BATCHED
    device const float *first,constant uint &fb,constant uint &fm,constant uint &fn,
#endif
#endif
    uint i [[thread_position_in_grid]]){
    uint row=i/keys, bh=row/queries;
    uint b=bh/heads,h=bh%heads,m=row%queries,n=i%keys;
#if MASKED
    T value=keep[offset(b,h,m,n,kb,kh,km,kn)] ? x[i] : fill[0];
#else
    T value=T(float(x[i])*scale);
#if BATCHED == 2
    value=T(float(value)+float(first[offset(b,h,m,n,fb,fh,fm,fn)]));
#elif BATCHED
    value+=first[bh*fb+m*fm+n*fn];
#endif
#endif
    out[i]=OUT(T(float(value)+float(bias[offset(b,h,m,n,sb,sh,sm,sn)])));
}
"""
    ).apply_score


def _run(x, bias, scale, keep, fill, upcast, first=None, stacked=False):
    masked = keep is not None
    require(
        x.is_mps
        and x.dtype in _TYPES
        and not x.is_neg()
        and 2 <= x.ndim <= 4
        and 0 < x.numel() < 2**31
        and not torch.is_autocast_enabled("mps")
    )
    shape = (1,) * (4 - x.ndim) + tuple(x.shape)

    def operand(t, dtype):
        require(
            t.device == x.device
            and t.dtype == dtype
            and not t.is_neg()
            and torch.broadcast_shapes(x.shape, t.shape) == x.shape
        )
        t = _base(t)
        return t, t.expand(shape).stride()

    bias, strides = operand(bias, x.dtype)
    if masked:
        keep, step = operand(keep, torch.bool)
        require(
            fill.device == x.device
            and fill.dtype == x.dtype
            and not fill.is_neg()
            and fill.ndim == 0
        )
        extra = (keep, _base(fill), *step)
    else:
        extra = (float(scale),)
    if stacked:
        require(not masked and first is not None)
        first, steps = operand(first, x.dtype)
        extra += (first, *steps)
    elif first is not None:
        flat = (shape[0] * shape[1], *shape[2:])
        require(
            not masked
            and first.dtype == x.dtype == torch.float32
            and first.device == x.device
            and not first.is_neg()
            and torch.broadcast_shapes(flat, first.shape) == flat
        )
        first = _base(first)
        extra += (first, *first.expand(flat).stride())
    out = x.new_empty(x.shape, dtype=torch.float32 if upcast else x.dtype)
    _kernel(x.dtype, masked, out.dtype, 2 if stacked else int(first is not None))(
        _base(x), bias, out, *shape[1:], *strides, *extra, threads=x.numel()
    )
    record("compiler/score_epilogue")
    record("compiler/fused_region")
    return out


def _flat_product(view):
    """Recognize a private FP32 scaled product with folded batch and heads."""
    if view.target not in (aten.view.default, aten.reshape.default):
        return None
    dot = view.args[0]
    if (
        dot.target != aten.baddbmm.default
        or set(dot.users) != {view}
        or len(dot.args) != 3
        or dot.kwargs.get("beta", 1) != 1
        or any(arg.meta["val"].dtype != torch.float32 for arg in dot.args)
        or view.meta["val"].ndim != 4
        or str(view.meta["val"].shape[-2:]) != str(dot.meta["val"].shape[-2:])
    ):
        return None
    alpha = dot.kwargs.get("alpha", 1)
    # Exact binary scales avoid contraction differences. Zero alpha can
    # suppress nonfinite products, so leave it to the native operation.
    if (
        type(alpha) not in (int, float)
        or not 2**-126 <= alpha <= 2**127
        or math.frexp(alpha)[0] != 0.5
    ):
        return None
    return dot


def lower(program):
    """Only remove private intermediates. Do not move reads across writes."""
    graph = program.graph
    nodes = list(graph.nodes)
    positions = {n: i for i, n in enumerate(nodes)}
    count = 0
    for prob in nodes:
        if prob.target != aten.softmax.int or prob.args[1] not in (
            -1,
            prob.meta["val"].ndim - 1,
        ):
            continue
        add = prob.args[0]
        if (
            add.target != aten.add.Tensor
            or len(add.users) != 1
            or add.kwargs
            or len(add.args) != 2
        ):
            continue
        inner, bias = add.args
        if not isinstance(inner, torch.fx.Node) or not isinstance(bias, torch.fx.Node):
            continue
        # softmax(dtype=float32) first widens the rounded logits. Combine
        # that conversion with the bias, retaining the lower-precision add.
        upcast = prob.meta["val"].dtype == torch.float32 and add.meta["val"].dtype in (
            torch.float16,
            torch.bfloat16,
        )
        keep = fill = scale = None
        private = set(inner.users) == {add}
        dot = _flat_product(inner) if private else None
        first = None
        stacked = False
        product = None
        if private and inner.target == aten.mul.Tensor:
            x, scale = inner.args
            if type(scale) not in (float, int) or not math.isfinite(scale):
                continue
        elif private and inner.target == aten.where.self:
            keep, x, fill = inner.args
            if not isinstance(fill, torch.fx.Node) or fill.meta["val"].ndim != 0:
                continue
        elif dot is not None:
            x, scale, first = inner, dot.kwargs.get("alpha", 1), dot.args[0]
        elif (
            private
            and inner.target == aten.add.Tensor
            and not inner.kwargs
            and len(inner.args) == 2
        ):
            # Relative position bias followed by a separately broadcast
            # mask. Preserve both additions and their intermediate dtype.
            x, first = inner.args
            if not (
                isinstance(first, torch.fx.Node)
                and isinstance(x, torch.fx.Node)
                and first.meta["val"].dtype == x.meta["val"].dtype
                and str(inner.meta["val"].shape) == str(x.meta["val"].shape)
            ):
                continue
            stacked, scale = True, 1.0
            if (
                x.target == aten.mul.Tensor
                and set(x.users) == {inner}
                and not x.kwargs
                and len(x.args) == 2
                and isinstance(x.args[0], torch.fx.Node)
                and x.args[0].meta["val"].dtype == x.meta["val"].dtype
                and type(x.args[1]) in (float, int)
                and math.isfinite(x.args[1])
            ):
                product = x
                x, scale = product.args
        elif upcast:
            x, scale = inner, 1.0
        else:
            continue
        if not isinstance(x, torch.fx.Node):
            continue
        val = x.meta["val"]
        if (
            val.dtype not in _TYPES
            or not 2 <= val.ndim <= 4
            or any(n.meta["val"].dtype != val.dtype for n in (inner, bias, add))
            or (fill is not None and fill.meta["val"].dtype != val.dtype)
        ):
            continue
        if str(add.meta["val"].shape) != str(val.shape):
            continue
        if (x is not inner or dot is not None) and any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in nodes[
                positions[
                    product
                    if product is not None
                    else dot
                    if dot is not None
                    else inner
                ]
                + 1 : positions[add]
            ]
        ):
            continue
        if dot is not None:
            # Leave the reduction at its original position. Combine its
            # scale and two independently broadcast additions in Metal.
            dot.target = aten.bmm.default
            dot.args = dot.args[1:]
            dot.kwargs = {}
        with graph.inserting_before(add):
            result = graph.call_function(
                _run, (x, bias, scale, keep, fill, upcast, first, stacked)
            )
            result.meta.update(prob.meta if upcast else add.meta)
        add.replace_all_uses_with(result)
        graph.erase_node(add)
        if x is not inner:
            graph.erase_node(inner)
        if product is not None:
            graph.erase_node(product)
        count += 1
    if count:
        graph.lint()
        program.recompile()
    return count
