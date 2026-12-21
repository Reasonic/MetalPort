"""Fuse attention dataflow from an exported ATen graph into the Metal split-K kernel."""

import math
import operator
import torch
from torch.fx import Node

from .attention import _expression, _value
from .float_math import expm1
from .score_unary import RULES, helpers
from .ir import require
from .attention_layout import normalize, operand
from ..infer_paged import dense_decode
from ..runtime import Unsupported, check_inference, record

aten = torch.ops.aten
# Only typed ATen nodes and validated literals can contribute shader text.
_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
    "ne": operator.ne,
    "minimum": torch.minimum,
    "maximum": torch.maximum,
    "logical_and": operator.and_,
    "logical_or": operator.or_,
}
_UNARY = {
    name: getattr(torch, name)
    for name in "exp exp2 tanh sigmoid square relu log log2 log1p sin cos abs sqrt rsqrt atan asinh log10 reciprocal expm1".split()
}
_UNARY.update({fn.__name__: fn for fn in RULES})
_UNARY.update(
    neg=operator.neg,
    silu=torch.nn.functional.silu,
    softplus=torch.nn.functional.softplus,
    mish=torch.nn.functional.mish,
    logical_not=operator.invert,
    log_sigmoid=torch.nn.functional.logsigmoid,
)


def _is(node, *targets):
    return (
        isinstance(node, Node) and node.op == "call_function" and node.target in targets
    )


def _flat(node):
    return (
        _is(node, aten.view.default, aten.reshape.default)
        and _is(node.args[0], aten.baddbmm.default, aten.bmm.default)
        and node.meta["val"].ndim == 4
    )


def _dot(node):
    if _flat(node):
        return True
    if not _is(node, aten.matmul.default, aten.bmm.default) or len(node.args) != 2:
        return False
    q, kt = node.args
    rank = q.meta["val"].ndim
    return (
        _is(kt, aten.transpose.int)
        and len(kt.args) == 3
        and 2 <= rank <= 6
        and kt.meta["val"].ndim == rank
        and {i % rank for i in kt.args[1:]} == {rank - 2, rank - 1}
    )


def _depends(node, memo):
    if not isinstance(node, Node):
        return False
    if node not in memo:
        memo[node] = _dot(node) or (
            node.op == "call_function"
            and node.target
            not in (
                aten.matmul.default,
                aten.linear.default,
                aten.embedding.default,
                aten.softmax.int,
            )
            and any(_depends(n, memo) for n in node.all_input_nodes)
        )
    return memo[node]


def _activation(node, x):
    op = node.target
    params = node.args[1:]
    if op == aten.gelu.default:
        require(not params)
        if not node.kwargs or node.kwargs == {"approximate": "none"}:
            return f"(0.5f*{x}*(1.f+mp_erf(0.7071067812f*{x},false)))"
        require(node.kwargs == {"approximate": "tanh"})
        return (
            f"(0.5f*{x}*(1.f+precise::tanh(0.7978845608f*({x}+0.044715f*{x}*{x}*{x}))))"
        )
    if op in (aten.hardsigmoid.default, aten.hardswish.default):
        require(not params)
        gate = f"(clamp({x}+3.f,0.f,6.f)/6.f)"
        return gate if op == aten.hardsigmoid.default else f"{x}*{gate}"
    if op == aten.hardtanh.default:
        require(len(params) <= 2)
        lo, hi = params + (-1.0, 1.0)[len(params) :]
        a, b = _scalar(lo), _scalar(hi)
        require(lo <= hi)
        return f"clamp({x},{a},{b})"
    require(len(params) <= 1)
    if op == aten.leaky_relu.default:
        slope = _scalar(params[0] if params else 0.01)
        return f"({x}>0.f ? {x} : {x}*{slope})"
    threshold = params[0] if params else 0.5
    bound = _scalar(threshold)
    require(threshold >= 0)
    if op == aten.hardshrink.default:
        return f"(abs({x})<={bound} ? 0.f : {x})"
    require(op == aten.softshrink.default)
    return f"({x}>{bound} ? {x}-{bound} : ({x}<-{bound} ? {x}+{bound} : 0.f))"


def _scalar(value):
    require(
        type(value) in (float, int) and math.isfinite(value),
        "Expected finite score scalar",
    )
    return f"float({_value(value, {})[0]})"


class Score:
    def __init__(self):
        self.dot = None
        self.heads = 0
        self.flat_bias = -1
        self.deps = {}
        self.inputs = []
        self.lines = []
        self.values = {}

    def operand(self, node):
        if not isinstance(node, Node):
            return _value(node, {})
        if node in self.values:
            return self.values[node]
        val = node.meta.get("val")
        require(
            isinstance(val, torch.Tensor)
            and val.dtype in (torch.float32, torch.bool)
            and val.ndim <= 6,
            "Expected FP32 or boolean score tensors",
        )
        if _dot(node):
            require(self.dot is None, "Multiple query-key products in one score")
            self.dot = node
            self.values[node] = ("s", "float")
            if _flat(node):
                base = node.args[0]
                q, kt = base.args[-2:]
                qshape, shape = q.meta["val"].shape, val.shape
                self.heads = shape[1]
                require(
                    type(self.heads) is int
                    and len(qshape) == 3
                    and str(shape[0] * self.heads) == str(qshape[0])
                    and str(shape[-2:]) == str(base.meta["val"].shape[-2:])
                    and _is(kt, aten.transpose.int)
                    and set(kt.args[1:]) <= {1, 2, -1, -2}
                    and {i % 3 for i in kt.args[1:]} == {1, 2},
                    "Expected a batch/head split of QK",
                )
                if _is(base, aten.baddbmm.default):
                    bias = base.args[0]
                    require(
                        bias.meta["val"].dtype == torch.float32
                        and bias.meta["val"].ndim <= 3
                        and bias not in self.values
                    )
                    alpha = _value(float(base.kwargs.get("alpha", 1)), {})[0]
                    beta = float(base.kwargs.get("beta", 1))
                    code = f"s*{alpha}"
                    if beta:
                        require(not _depends(bias, self.deps))
                        x = self.operand(bias)[0]
                        self.flat_bias = self.inputs.index(bias)
                        code += f"+{x}*{_value(beta, {})[0]}"
                    self.lines.append(f"    float initial = {code};")
                    self.values[node] = ("initial", "float")
            return self.values[node]
        if _is(
            node, aten.to.dtype, aten.to.dtype_layout, aten.type_as.default
        ) and _depends(node, self.deps):
            require(
                val.dtype == node.args[0].meta["val"].dtype == torch.float32
                and val.is_mps
            )
            self.values[node] = self.operand(node.args[0])
            return self.values[node]
        if not _depends(node, self.deps):
            i = len(self.inputs)
            require(i < 5, "At most five broadcast operands per fused attention")
            self.inputs.append(node)
            index = "+".join(
                f"{axis}*step[{4 * i + j}]" for j, axis in enumerate("bhqk")
            )
            dtype = "bool" if val.dtype == torch.bool else "float"
            code = f"{dtype}(data{i}[{index}])"
        else:
            require(
                len(self.lines) < 128
                and (
                    not node.kwargs
                    or (
                        _is(node, aten.gelu.default)
                        and node.kwargs
                        in ({"approximate": "tanh"}, {"approximate": "none"})
                    )
                    or (
                        _is(node, aten.addcmul.default)
                        and set(node.kwargs) == {"value"}
                    )
                    or (
                        _is(node, aten.add.Tensor, aten.sub.Tensor)
                        and set(node.kwargs) == {"alpha"}
                    )
                )
                and hasattr(node.target, "_schema")
                and node.target._schema.name.startswith("aten::"),
                "Unsupported score program",
            )
            name = node.target._schema.name[6:]
            if name == "add_":
                # In-place addition to a private score temporary only.
                require(_dot(node.args[0]) and set(node.args[0].users) == {node})
                name = "add"
            clamp = _is(
                node, aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default
            )
            elu = _is(node, aten.elu.default)
            activation = _is(
                node,
                aten.gelu.default,
                aten.hardtanh.default,
                aten.hardsigmoid.default,
                aten.hardswish.default,
                aten.hardshrink.default,
                aten.softshrink.default,
                aten.leaky_relu.default,
            )
            args = [
                self.operand(a)
                for a in (node.args[:1] if clamp or elu or activation else node.args)
            ]
            if activation:
                require(args[0][1] == "float")
                code, dtype = _activation(node, args[0][0]), "float"
            elif _is(node, aten.addcmul.default):
                require(len(args) == 3 and all(t == "float" for _, t in args))
                a, b, c = (s for s, _ in args)
                factor = _scalar(node.kwargs.get("value", 1))
                code, dtype = f"({a}+{factor}*{b}*{c})", "float"
            elif clamp:
                require(args[0][1] == "float" and len(node.args) in (2, 3))
                bounds = node.args[1:]
                if name == "clamp_max":
                    bounds = (None, *bounds)
                require(any(x is not None for x in bounds))
                code, dtype = args[0]
                for op, bound in zip(("max", "min"), bounds):
                    if bound is not None:
                        code = f"{op}({code},{_scalar(bound)})"
            elif elu:
                require(args[0][1] == "float" and len(node.args) in (1, 2))
                alpha = _scalar(node.args[1] if len(node.args) == 2 else 1.0)
                x, dtype = args[0]
                code = f"({x}>0.f ? {x} : {alpha}*({expm1(x)}))"
            elif "alpha" in node.kwargs:
                require(len(args) == 2 and all(t == "float" for _, t in args))
                sign = "+" if name == "add" else "-"
                alpha = _scalar(node.kwargs["alpha"])
                code, dtype = f"{args[0][0]} {sign} ({alpha}*{args[1][0]})", "float"
            elif name == "masked_fill" and len(args) == 3:
                (a, ta), (m, tm), (x, tx) = args
                require(ta == "float" and tm == "bool" and tx != "bool")
                code, dtype = f"{m} ? float({x}) : {a}", "float"
            elif name == "where" and len(args) == 3:
                code, dtype = _expression(node, args, torch.where)
            elif name in _BINARY and len(args) == 2:
                code, dtype = _expression(node, args, _BINARY[name])
            elif name in _UNARY and len(args) == 1:
                code, dtype = _expression(node, args, _UNARY[name])
            elif (
                name == "pow"
                and len(args) == 2
                and type(node.args[1]) is int
                and 1 <= node.args[1] <= 8
            ):
                code, dtype = "*".join([args[0][0]] * node.args[1]), "float"
            else:
                raise Unsupported(f"Cannot fuse score operation {node.target}")
        require(
            (dtype == "bool") == (val.dtype == torch.bool), "Unexpected score dtype"
        )
        var = f"v{len(self.lines)}"
        self.lines.append(f"    {dtype} {var} = {code};")
        self.values[node] = (var, dtype)
        return var, dtype

    def compile(self, root):
        var, dtype = self.operand(root)
        require(
            self.dot is not None and dtype == "float", "Expected an attention score"
        )
        buffers = [
            ("uchar" if n.meta["val"].dtype == torch.bool else "float", f"data{i}")
            for i, n in enumerate(self.inputs)
        ]
        if buffers:
            buffers.append(("int", "step"))
        return "\n".join(
            [
                *helpers(self.lines),
                "#define MP_RAW_SOFTMAX 1",
                "#define MP_DECL "
                + "".join(f", device const {typ} *{name}" for typ, name in buffers),
                "#define MP_PASS " + "".join(f", {name}" for _, name in buffers),
                "inline bool mp_visible(int b,int h,int q,int k MP_DECL) {return true;}",
                "inline float mp_modify(float s,int b,int h,int q,int k MP_DECL) {",
                *self.lines,
                f"    return {var};",
                "}",
            ]
        )


def _plain_scale(expr, score):
    """Recognize a scaled product with at most one additive mask in the IR."""
    if score.heads or len(score.inputs) > 1:
        return None
    if score.inputs:
        if not (
            _is(expr, aten.add.Tensor)
            and not expr.kwargs
            and len(expr.args) == 2
            and expr.args[1] is score.inputs[0]
            and score.inputs[0].meta["val"].dtype == torch.float32
        ):
            return None
        expr = expr.args[0]
    if not (
        _is(expr, aten.mul.Tensor, aten.mul.Scalar)
        and not expr.kwargs
        and len(expr.args) == 2
        and expr.args[0] is score.dot
    ):
        return None
    scale = expr.args[1]
    if (
        type(scale) in (int, float)
        and math.isfinite(scale)
        and math.frexp(scale)[0] == 0.5
    ):
        return float(scale)
    return None


def _bounded_product(q, k, v, bias, scale, *, safe=False):
    """Fuse product, power-of-two scaling and optional bias in one ATen op.

    Preserve ATen softmax and value reduction order. Bound temporary matrices
    and avoid changing the layout of grouped or long attention.
    """
    if not (
        q.ndim == k.ndim == v.ndim == 4
        and q.shape[:2] == k.shape[:2] == v.shape[:2]
        and q.dtype == k.dtype == v.dtype == torch.float32
        and q.is_mps
        and k.is_mps
        and v.is_mps
        and q.size(-1) == k.size(-1)
        and k.size(-2) == v.size(-2)
        and q.numel()
        and k.numel()
        and v.numel()
        and max(
            q.numel(),
            k.numel(),
            v.numel(),
            q.size(0) * q.size(1) * q.size(2) * k.size(2),
        )
        <= 2**20
        and not torch.is_autocast_enabled("mps")
    ):
        return None
    shape = (*q.shape[:-1], k.size(2))
    if bias is not None:
        if not (
            bias.dtype == torch.float32
            and bias.is_mps
            and bias.ndim <= 4
            and torch.broadcast_shapes(shape, bias.shape) == shape
        ):
            return None
        base = bias.expand(shape).flatten(0, 1)
    else:
        base = q.new_zeros((1, 1, 1))
    scores = torch.baddbmm(
        base,
        q.flatten(0, 1),
        k.flatten(0, 1).transpose(1, 2),
        beta=int(bias is not None),
        alpha=scale,
    )
    record("compiler/fused_baddbmm")
    scores = scores.view(shape)
    probs = scores.softmax(-1)
    if safe:
        probs = probs.masked_fill((scores == -math.inf).all(-1, keepdim=True), 0)
    return probs @ v


def _run(q, k, v, source, heads, flat_bias, types, *operands, simple_scale=None):
    check_inference("fused attention", q)
    if simple_scale is not None:
        y = _bounded_product(q, k, v, operands[0] if operands else None, simple_scale)
        if y is not None:
            record("compiler/fused_region")
            return y
    if heads:
        require(all(t.ndim == 3 and t.size(0) % heads == 0 for t in (q, k, v)))
        q, k, v = (t.unflatten(0, (-1, heads)) for t in (q, k, v))
    (q, k, v), output = normalize(q, k, v)
    require(
        all(
            type(t) is torch.Tensor
            and t.is_mps
            and t.dtype == torch.float32
            and t.ndim == 4
            and t.layout == torch.strided
            for t in (q, k, v)
        )
        and q.shape[:2] == k.shape[:2] == v.shape[:2]
        and not torch.is_autocast_enabled("mps"),
        "Expected matching FP32 MPS heads",
    )
    target = (*q.shape[:3], k.size(2))
    strides = []
    buffers = []
    for i, (x, is_bool) in enumerate(zip(operands, types, strict=True)):
        require((x.dtype == torch.bool) == is_bool)
        if i == flat_bias and x.ndim == 3 and x.size(0) != 1:
            require(x.size(0) == q.size(0) * heads)
            x = x.unflatten(0, (-1, heads))
        x = operand(x, (*output[:-1], k.size(2)))
        require(
            x.is_mps
            and x.dtype in (torch.float32, torch.bool)
            and x.ndim <= 4
            and torch.broadcast_shapes(target, x.shape) == target
            and not x.is_neg()
            and not x.is_conj()
            and x.layout == torch.strided,
            "Invalid broadcast score operand",
        )
        # Collapse expanded axes without ever materializing a full score tensor.
        shape = (1,) * (4 - x.ndim) + tuple(x.shape)
        x = x.reshape(shape)
        for axis in range(4):
            if x.stride(axis) == 0:
                x = x.narrow(axis, 0, 1)
        require(0 < x.numel() < 2**31)
        x = (
            x.contiguous()
            if not x.storage_offset()
            else x.clone(memory_format=torch.contiguous_format)
        )
        strides.extend(0 if n == 1 else s for n, s in zip(x.shape, x.stride()))
        buffers.append(x)
    if buffers:
        buffers.append(torch.tensor(strides, device=q.device, dtype=torch.int32))
    result = dense_decode(q, k, v, None, 1.0, modifier=source, buffers=tuple(buffers))
    require(result is not None, "Unsupported fused attention geometry")
    record("compiler/fused_region")
    return result.flatten(0, 1) if heads else result.reshape(output)


def _sdpa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    from .hf_backend import _kernel

    require(
        dropout_p == 0
        and type(is_causal) is bool
        and not (is_causal and attn_mask is not None),
        "Unsupported SDPA options",
    )
    (query, key, value), output = normalize(query, key, value, gqa=enable_gqa)
    if attn_mask is not None:
        attn_mask = operand(attn_mask, (*output[:-1], key.size(2)))
    # Only this build passed the bounded product SDPA validation, including
    # independent generation. Decomposed matmul patterns are tested separately.
    validated = torch.version.git_version == "5811a8d7da873dd699ff6687092c225caffcf1bb"
    factor = query.size(-1) ** -0.5 if scale is None else scale
    out = None
    if (
        attn_mask is not None
        and validated
        and not enable_gqa
        and type(factor) in (float, int)
        and math.isfinite(factor)
        and math.frexp(factor)[0] == 0.5
    ):
        check_inference("fused attention", query)
        out = _bounded_product(query, key, value, attn_mask, factor, safe=True)
    if out is None and attn_mask is not None and not enable_gqa:
        from .wheel_attention import run

        check_inference("fused attention", query)
        out = run(query, key, value, attn_mask, factor)
    if out is None:
        out = _kernel(is_causal, 0)(query, key, value, mask=attn_mask, scale=scale)
    record("compiler/fused_region")
    return out.reshape(output)


def lower(program, *, sdpa_only=False):
    """Find the score subgraph between two matmuls, retaining live broadcast inputs."""
    from .selected_attention import lower_selected, lower_weighted

    graph = program.graph
    count = 0 if sdpa_only else lower_selected(graph)
    for product in list(graph.nodes):
        if _is(product, torch.ops.metalport.flash_inference.default):
            count += 1
            continue
        if _is(
            product,
            aten.scaled_dot_product_attention.default,
            torch.ops.metalport.symbolic_sdpa.default,
        ):
            require(
                len(product.args) < 5 or product.args[4] == 0,
                "Training dropout is not supported",
            )
            product.target = _sdpa
            count += 1
            continue
        if sdpa_only or not _is(product, aten.matmul.default, aten.bmm.default):
            continue
        p, v = product.args
        passthrough = []
        flat = _is(product, aten.bmm.default) and _is(
            p, aten.view.default, aten.reshape.default
        )
        if flat:
            passthrough.append(p)
            p = p.args[0]
        while _is(
            p,
            aten.dropout.default,
            aten.to.dtype,
            aten.to.dtype_layout,
            aten.type_as.default,
        ):
            if _is(p, aten.dropout.default):
                require(p.args[2] is False, "Training dropout is not supported")
            else:
                require(
                    p.meta["val"].dtype == p.args[0].meta["val"].dtype == torch.float32
                )
            passthrough.append(p)
            p = p.args[0]
        if not _is(p, aten.softmax.int):
            continue
        require(
            p.args[1] in (-1, p.meta["val"].ndim - 1)
            and 2 <= p.meta["val"].ndim <= 6
            and p.meta["val"].dtype == torch.float32,
            "Expected FP32 softmax over keys",
        )
        score = Score()
        try:
            source = score.compile(p.args[0])
        except Unsupported:
            lower_weighted(graph, product, p, v, passthrough, flat)
            count += 1
            continue
        require(flat == bool(score.heads), "Inconsistent batch/head layout")
        if flat:
            base = score.dot.args[0]
            require(
                str(passthrough[0].meta["val"].shape) == str(base.meta["val"].shape)
                and str(p.meta["val"].shape) == str(score.dot.meta["val"].shape)
            )
            passthrough.append(base)
        else:
            base = score.dot
        q, kt = base.args[-2:]
        k = kt.args[0]
        require(
            all(
                n.meta["val"].dtype == torch.float32
                and n.meta["val"].ndim == (3 if flat else p.meta["val"].ndim)
                for n in (q, k, v)
            )
        )
        removing = {p, *passthrough, *(set(score.values) - set(score.inputs))}
        # Export can insert metadata assertions before redundant dtype casts.
        # Only discharge assertions fully proved by the score contract.
        for n in list(removing):
            for check in n.users:
                if (
                    _is(check, aten._assert_tensor_metadata.default)
                    and not check.users
                    and len(check.args) == 1
                    and set(check.kwargs) <= {"dtype", "device", "layout"}
                    and all(
                        getattr(n.meta["val"], k) == v for k, v in check.kwargs.items()
                    )
                ):
                    removing.add(check)
        if not all(set(n.users) <= removing | {product} for n in removing):
            lower_weighted(
                graph, product, p, v, passthrough[:-1] if flat else passthrough, flat
            )
            count += 1
            continue
        with graph.inserting_before(product):
            types = tuple(n.meta["val"].dtype == torch.bool for n in score.inputs)
            result = graph.call_function(
                _run,
                (q, k, v, source, score.heads, score.flat_bias, types, *score.inputs),
                {"simple_scale": _plain_scale(p.args[0], score)},
            )
            result.meta.update(product.meta)
        product.replace_all_uses_with(result)
        graph.erase_node(product)
        for n in reversed(list(graph.nodes)):
            if n in removing:
                graph.erase_node(n)
        if not kt.users:
            graph.erase_node(kt)
        count += 1
    graph.lint()
    program.recompile()
    return count
