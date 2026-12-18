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
def _kernel(dtype, masked, output_dtype):
    return torch.mps.compile_shader(
        f"#define T {_TYPES[dtype]}\n#define OUT {_TYPES[output_dtype]}\n#define MASKED {int(masked)}\n"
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
#endif
    uint i [[thread_position_in_grid]]){
    uint row=i/keys, bh=row/queries;
    uint b=bh/heads,h=bh%heads,m=row%queries,n=i%keys;
#if MASKED
    T value=keep[offset(b,h,m,n,kb,kh,km,kn)] ? x[i] : fill[0];
#else
    T value=T(float(x[i])*scale);
#endif
    out[i]=OUT(T(float(value)+float(bias[offset(b,h,m,n,sb,sh,sm,sn)])));
}
"""
    ).apply_score


def _run(x, bias, scale, keep, fill, upcast):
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
    out = x.new_empty(x.shape, dtype=torch.float32 if upcast else x.dtype)
    _kernel(x.dtype, masked, out.dtype)(
        _base(x), bias, out, *shape[1:], *strides, *extra, threads=x.numel()
    )
    record("compiler/score_epilogue")
    record("compiler/fused_region")
    return out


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
        if private and inner.target == aten.mul.Tensor:
            x, scale = inner.args
            if type(scale) not in (float, int) or not math.isfinite(scale):
                continue
        elif private and inner.target == aten.where.self:
            keep, x, fill = inner.args
            if not isinstance(fill, torch.fx.Node) or fill.meta["val"].ndim != 0:
                continue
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
        if x is not inner and any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in nodes[positions[inner] + 1 : positions[add]]
        ):
            continue
        with graph.inserting_before(add):
            result = graph.call_function(_run, (x, bias, scale, keep, fill, upcast))
            result.meta.update(prob.meta if upcast else add.meta)
        add.replace_all_uses_with(result)
        graph.erase_node(add)
        if x is not inner:
            graph.erase_node(inner)
        count += 1
    if count:
        graph.lint()
        program.recompile()
    return count
