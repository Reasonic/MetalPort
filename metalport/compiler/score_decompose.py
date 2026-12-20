"""Lower composite FX score expressions before Metal codegen and differentiation."""

import math
import operator

import torch
from torch import fx
from torch.nn import functional as F

from .ir import require

_BINARY = {
    torch.add: operator.add,
    torch.sub: operator.sub,
    torch.mul: operator.mul,
    torch.div: operator.truediv,
    torch.true_divide: operator.truediv,
}
_METHODS = {
    f.__name__: f
    for f in (
        *_BINARY,
        torch.lerp,
        torch.addcmul,
        torch.addcdiv,
        torch.pow,
        torch.logaddexp,
        torch.logaddexp2,
    )
}
_COMPOSITE = {
    *_METHODS.values(),
    operator.pow,
    F.softplus,
    F.gelu,
    F.selu,
    F.celu,
    F.hardtanh,
    F.hardswish,
    F.hardsigmoid,
    F.threshold,
    F.softshrink,
    F.hardshrink,
    F.relu6,
}


def _scalar(value):
    require(
        type(value) in (float, int) and abs(value) < 3.4e38,
        "Expected a finite scalar score parameter",
    )
    return float(value)


def _expand(fn, args, opts):
    x = args[0]

    def take(key, default):
        if len(args) > 1:
            require(key not in opts, "Duplicate score argument")
            return args.pop(1)
        return opts.pop(key, default)

    if fn in _BINARY:
        y = take("other", None)
        require(y is not None)
        if fn in (torch.add, torch.sub) and "alpha" in opts:
            y = y * _scalar(opts.pop("alpha"))
        return _BINARY[fn](x, y)
    if fn in (torch.addcmul, torch.addcdiv):
        a, b = take("tensor1", None), take("tensor2", None)
        require(a is not None and b is not None)
        value = _scalar(opts.pop("value", 1))
        return x + (a * value * b if fn is torch.addcmul else a * value / b)
    if fn is torch.lerp:
        y, w = take("end", None), take("weight", None)
        require(y is not None and w is not None)
        # Mirror lerp's nearer endpoint expression, including extrapolation.
        a, b = x + w * (y - x), y - (1.0 - w) * (y - x)
        if type(w) in (int, float):
            return a if abs(w) < 0.5 else b
        return torch.where(torch.abs(w) < 0.5, a, b)
    if fn in (operator.pow, torch.pow):
        n = take("exponent", None)
        require(
            type(n) is int and 1 <= abs(n) <= 32,
            "Expected a small nonzero integer power",
        )
        if n < 0:
            x = torch.reciprocal(x)
        value = x
        for bit in bin(abs(n))[3:]:
            value = value * value
            if bit == "1":
                value = value * x
        return value
    if fn in (torch.logaddexp, torch.logaddexp2):
        y = take("other", None)
        require(y is not None)
        # Route both operands on ties. Differentiating max(x,y)-abs(x-y)
        # independently would lose the mixed curvature at x == y.
        left = x > y
        high = torch.where(left, x, y)
        delta = torch.where(left, y - x, x - y)
        if fn is torch.logaddexp:
            return high + torch.log1p(torch.exp(delta))
        return high + torch.log1p(torch.exp2(delta)) / math.log(2.0)
    if fn is F.softplus:
        beta = _scalar(take("beta", 1))
        threshold = _scalar(take("threshold", 20))
        require(beta > 0)
        z = x * beta
        pos = z > 0.0
        tail = torch.log1p(torch.exp(torch.where(pos, -z, z)))
        return torch.where(z > threshold, x, (torch.where(pos, z, 0.0) + tail) / beta)
    if fn is F.gelu:
        mode = opts.pop("approximate", "none")
        require(type(mode) is str and mode in ("none", "tanh"), "Invalid GELU mode")
        if mode == "none":
            return 0.5 * x * (1.0 + torch.erf(x * math.sqrt(0.5)))
        return (
            0.5
            * x
            * (1.0 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))
        )
    if fn in (F.softshrink, F.hardshrink):
        threshold = _scalar(take("lambd", 0.5))
        require(threshold >= 0)
        delta = threshold if fn is F.softshrink else 0.0
        return torch.where(
            x > threshold, x - delta, torch.where(x < -threshold, x + delta, 0.0)
        )

    require(opts.pop("inplace", False) is False, "In-place score operation")
    if fn in (F.hardswish, F.hardsigmoid):
        gate = torch.where(x <= -3.0, 0.0, torch.where(x >= 3.0, 1.0, (x + 3.0) / 6.0))
        return x * gate if fn is F.hardswish else gate
    if fn is F.threshold:
        threshold = _scalar(take("threshold", None))
        value = _scalar(take("value", None))
        return torch.where(x <= threshold, value, x)
    if fn in (F.hardtanh, F.relu6):
        lo, hi = (
            (0.0, 6.0)
            if fn is F.relu6
            else (_scalar(take("min_val", -1)), _scalar(take("max_val", 1)))
        )
        require(lo < hi)
        return torch.where(x <= lo, lo, torch.where(x >= hi, hi, x))
    if fn in (F.celu, F.selu):
        alpha = 1.6732632423543772 if fn is F.selu else _scalar(take("alpha", 1.0))
        require(alpha > 0)
        scale = 1.0507009873554805 if fn is F.selu else 1.0
        # Keep the unused exponent bounded, including in its adjoints.
        z = torch.where(x > 0.0, 0.0, x)
        return scale * torch.where(
            x > 0.0, x, alpha * torch.expm1(z if fn is F.selu else z / alpha)
        )
    require(False, "Unsupported score composition")


def decompose(graph):
    """Expand into the same typed scalar IR used for scores and both adjoints."""
    tracer = fx.proxy.GraphAppendingTracer(graph)

    def proxy(x):
        return fx.Proxy(x, tracer) if isinstance(x, fx.Node) else x

    for node in list(graph.nodes):
        if node.op not in ("call_method", "call_function"):
            continue
        fn = _METHODS.get(node.target) if node.op == "call_method" else node.target
        if fn not in _COMPOSITE or (
            fn is F.softplus and len(node.args) == 1 and not node.kwargs
        ):
            continue
        require(node.args and isinstance(node.args[0], fx.Node))
        args = [proxy(a) for a in node.args]
        opts = {key: proxy(value) for key, value in node.kwargs.items()}
        with graph.inserting_before(node):
            result = _expand(fn, args, opts)
        require(
            len(args) == 1 and not opts and isinstance(result, fx.Proxy),
            "Unexpected score arguments",
        )
        node.replace_all_uses_with(result.node)
        graph.erase_node(node)
        require(len(graph.nodes) <= 130, "Unsupported score graph")
